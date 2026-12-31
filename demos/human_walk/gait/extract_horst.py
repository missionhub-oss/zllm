import argparse
import collections
import csv
import glob
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import ezc3d
import numpy as np
from scipy.signal import butter, filtfilt

DATASET_DOI = "10.17632/svx74xcrjr.2"
DATASET_URL = "https://data.mendeley.com/datasets/svx74xcrjr/2"
MENDELEY_ZIP_API = "https://data.mendeley.com/public-api/zip/svx74xcrjr/download/2"
EXPECTED_SHA256 = {
    "Gait_rawdata_c3d.zip": "48abc1755ae3d7765b29222493ddeabe7e34adde56d11c782a93dd036f391eae",
    "Gait_subject_info.csv": "87e619d975526bef9999a8fb99aa051453789ee28dd3306fbc3f05f0ceb225a7",
}

JOINT_NAMES = (
    "hip_left",
    "hip_right",
    "knee_left",
    "knee_right",
    "ankle_left",
    "ankle_right",
    "shoulder_left",
    "shoulder_right",
    "trunk_pitch",
)

CANONICAL_CYCLE_CHANNELS = (
    "hip_ipsi",
    "hip_contra",
    "knee_ipsi",
    "knee_contra",
    "ankle_ipsi",
    "ankle_contra",
    "shoulder_ipsi",
    "shoulder_contra",
    "trunk_pitch",
)

PHASE_POINTS = 101


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(data_dir: Path, allow_download: bool) -> tuple[Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "Gait_subject_info.csv"
    c3d_zip = data_dir / "Gait_rawdata_c3d.zip"
    c3d_dir = data_dir / "c3d"
    bundle_zip = data_dir / "svx74xcrjr-2.zip"

    if not csv_path.exists() or not c3d_zip.exists():
        if not bundle_zip.exists():
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing dataset files in {data_dir}. Run with --download to fetch from {MENDELEY_ZIP_API}."
                )
            req = urllib.request.Request(
                MENDELEY_ZIP_API, headers={"User-Agent": "zllm-gait-extractor/1.0"}
            )
            with urllib.request.urlopen(req, timeout=300) as resp, bundle_zip.open("wb") as out:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            for member in ("Gait_subject_info.csv", "Gait_rawdata_c3d.zip"):
                if not (data_dir / member).exists():
                    zf.extract(member, data_dir)

    for fname, expected in EXPECTED_SHA256.items():
        actual = sha256_file(data_dir / fname)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")

    if not c3d_dir.exists() or len(list(c3d_dir.glob("*.c3d"))) < 1200:
        c3d_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(c3d_zip, "r") as zf:
            zf.extractall(c3d_dir)

    return csv_path, c3d_dir


def load_subject_info(csv_path: Path) -> dict[str, dict]:
    subjects = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        next(reader)
        for row in reader:
            if not row or not row[0].strip():
                continue
            sid = row[0].strip()
            subjects[sid] = {
                "subject_id": sid,
                "sex": "female" if int(row[1].strip()) == 1 else "male",
                "age_years": int(row[2].strip()),
                "body_mass_kg": float(row[3].strip().replace(",", ".")),
                "body_height_m": float(row[4].strip().replace(",", ".")),
            }
    return subjects


def make_stratified_split(
    subject_info: dict[str, dict], n_eval_per_sex: int = 6
) -> tuple[list[str], list[str]]:
    # Deterministic stratified split by sex and body height rank
    ref_ids = []
    eval_ids = []
    for sex in ("female", "male"):
        group = [v for v in subject_info.values() if v["sex"] == sex]
        group.sort(key=lambda x: (x["body_height_m"], x["body_mass_kg"], x["subject_id"]))
        n = len(group)
        # Pick evenly spaced indices across the height distribution for held out verification
        eval_indices = {round((k + 0.5) * n / n_eval_per_sex - 0.5) for k in range(n_eval_per_sex)}
        for i, item in enumerate(group):
            if i in eval_indices:
                eval_ids.append(item["subject_id"])
            else:
                ref_ids.append(item["subject_id"])
    ref_ids.sort()
    eval_ids.sort()
    return ref_ids, eval_ids


def lowpass_filter(data: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, data, axis=-1)


def detect_force_plate_events(
    c3d_obj, threshold_n: float = 20.0
) -> list[tuple[float, float] | None]:
    analogs = c3d_obj["data"]["analogs"][0]
    afs = float(c3d_obj["header"]["analogs"]["frame_rate"])
    fp_channels = c3d_obj["parameters"]["FORCE_PLATFORM"]["CHANNEL"]["value"]
    events = []
    for plate_idx in range(2):
        # Kistler Type 3 force plate vertical force is the sum of channels 5 through 8
        chs = fp_channels[:8, plate_idx] - 1
        fz = -(analogs[chs[4]] + analogs[chs[5]] + analogs[chs[6]] + analogs[chs[7]])
        if np.percentile(fz, 98) < np.abs(np.percentile(fz, 2)):
            fz = -fz
        q15 = np.percentile(fz, 15)
        unloaded = fz[fz <= q15 + 5.0]
        baseline = float(np.median(unloaded)) if len(unloaded) > 10 else float(q15)
        fz_corr = fz - baseline
        above = np.where(fz_corr > threshold_n)[0]
        if len(above) < 50:
            events.append(None)
            continue
        splits = np.where(np.diff(above) > 1)[0] + 1
        runs = np.split(above, splits)
        main_run = max(runs, key=len)
        events.append((float(main_run[0] / afs), float(main_run[-1] / afs)))
    return events


def fit_rotations_kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Batch SVD Kabsch alignment from static cluster (3, K) to dynamic frames (3, K, N)
    p = src - src.mean(axis=1, keepdims=True)
    q = dst - dst.mean(axis=1, keepdims=True)
    cov = np.einsum("ik,jkn->nij", p, q)
    u, _, vt = np.linalg.svd(cov)
    rot = np.einsum("nji,nkj->nik", vt, u)
    neg = np.linalg.det(rot) < 0.0
    if np.any(neg):
        vt[neg, -1, :] *= -1.0
        rot[neg] = np.einsum("nji,nkj->nik", vt[neg], u[neg])
    pred = np.einsum("nij,jk->ikn", rot, p)
    rmse = np.sqrt(np.mean(np.sum((pred - q) ** 2, axis=0), axis=0))
    return rot, rmse


def build_static_calibration(static_path: Path) -> dict:
    cs = ezc3d.c3d(str(static_path), extract_forceplat_data=False)
    spts = np.nanmean(cs["data"]["points"][:3], axis=2)
    slabels = [lbl.strip() for lbl in cs["parameters"]["POINT"]["LABELS"]["value"]]
    sidx = {lbl: i for i, lbl in enumerate(slabels)}

    # Define upright standing reference frame from lab vertical and pelvis mediolateral line
    s_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    s_lr = spts[:, sidx["L ILIAC"]] - spts[:, sidx["R ILIAC"]]
    s_lr[2] = 0.0
    s_lr /= np.linalg.norm(s_lr)
    s_fwd = np.cross(s_lr, s_up)
    s_fwd /= np.linalg.norm(s_fwd)
    mid_iliac = 0.5 * (spts[:, sidx["R ILIAC"]] + spts[:, sidx["L ILIAC"]])
    if np.dot(mid_iliac - spts[:, sidx["SACRUM"]], s_fwd) < 0.0:
        s_fwd = -s_fwd
        s_lr = -s_lr

    cal = {
        "s_up": s_up,
        "s_fwd": s_fwd,
        "pelvis": np.column_stack([spts[:, sidx[m]] for m in ("R ILIAC", "L ILIAC", "SACRUM")]),
        "trunk": np.column_stack([spts[:, sidx[m]] for m in ("C7", "STERNUM", "R BACK", "L BACK")]),
    }
    for side in ("R", "L"):
        th_m = (
            ("R THIGH  1", "R THIGH 2", "R THIGH 3", "R THIGH 4")
            if side == "R"
            else ("L THIGH 1", "L THIGH 2", "L THIGH 3", "L THIGH 4")
        )
        sh_m = tuple(f"{side} SHANK {k}" for k in (1, 2, 3, 4))
        ft_m = (f"{side} HEEL", f"{side} FOOT LAT", f"{side} FOOT MED")
        ua_m = (
            f"{side} HUM PROX",
            f"{side} HUM ANT",
            f"{side} HUM POST",
            f"{side} ELBOW LAT",
            f"{side} ELBOW MED",
        )
        cal[f"th_{side}"] = (th_m, np.column_stack([spts[:, sidx[m]] for m in th_m]))
        cal[f"sh_{side}"] = (sh_m, np.column_stack([spts[:, sidx[m]] for m in sh_m]))
        cal[f"ft_{side}"] = (ft_m, np.column_stack([spts[:, sidx[m]] for m in ft_m]))
        cal[f"ua_{side}"] = (ua_m, np.column_stack([spts[:, sidx[m]] for m in ua_m]))
    return cal


def parse_trial_id(path: Path) -> tuple[str, int]:
    parts = path.name.split("_")
    return parts[0], int(parts[1])


def process_gait_trial(gait_path: Path, cal: dict) -> tuple[dict | None, str | None]:
    c = ezc3d.c3d(str(gait_path), extract_forceplat_data=False)
    fs = float(c["header"]["points"]["frame_rate"])
    raw_pts = c["data"]["points"][:3]
    n_frames = raw_pts.shape[2]
    dur = n_frames / fs

    pts = lowpass_filter(raw_pts, fs, cutoff_hz=6.0)
    pts_ev = lowpass_filter(raw_pts, fs, cutoff_hz=12.0)
    labels = [lbl.strip() for lbl in c["parameters"]["POINT"]["LABELS"]["value"]]
    idx = {lbl: i for i, lbl in enumerate(labels)}

    fp_ev = detect_force_plate_events(c, threshold_n=20.0)
    if fp_ev[0] is None or fp_ev[1] is None:
        return None, "missing_force_plate_contact"
    r_hs1, r_to1 = fp_ev[0]
    l_hs1, l_to1 = fp_ev[1]
    if r_hs1 < 0.015 or l_hs1 <= r_hs1 + 0.25 or r_to1 <= r_hs1 + 0.25 or l_to1 <= l_hs1 + 0.25:
        return None, "clipped_force_plate_contact"

    # Walking direction check (subjects walk along +X)
    sac = pts_ev[:, idx["SACRUM"]]
    fwd_sign = 1.0 if (sac[0, -1] - sac[0, 0]) >= 0.0 else -1.0

    # Detect second right foot strike using foot velocity algorithm anchored to Zeni peak and calibrated to FP1
    rh = pts_ev[:, idx["R HEEL"]]
    rf = 0.5 * (pts_ev[:, idx["R FOOT LAT"]] + pts_ev[:, idx["R FOOT MED"]])
    foot_mid = 0.5 * (rh + rf)
    vz = np.gradient(foot_mid[2], 1.0 / fs)
    rel_x = fwd_sign * (rh[0] - sac[0])

    def detect_fva(t_est: float, lo_pad: float, hi_pad: float) -> float | None:
        i0 = max(1, int((t_est - lo_pad) * fs))
        i1 = min(n_frames - 2, int((t_est + hi_pad) * fs))
        if i1 <= i0 + 2:
            return None
        tz = (i0 + int(np.argmax(rel_x[i0:i1]))) / fs
        k0 = max(1, int((tz - 0.01) * fs))
        k1 = min(n_frames - 2, int((tz + 0.07) * fs))
        if k1 <= k0 + 1:
            return tz
        return (k0 + int(np.argmin(vz[k0:k1]))) / fs

    tf_r1 = detect_fva(r_hs1, 0.10, 0.06)
    est_rhs2 = r_hs1 + 2.0 * (l_hs1 - r_hs1)
    tf_r2 = detect_fva(est_rhs2, 0.18, 0.14)
    if tf_r1 is None or tf_r2 is None:
        return None, "missing_second_foot_strike"
    r_hs2 = tf_r2 + (r_hs1 - tf_r1)
    if r_hs2 >= dur - 0.004 or r_hs2 <= l_hs1 + 0.25:
        return None, "second_foot_strike_out_of_bounds"

    cycle_s = r_hs2 - r_hs1
    stance_ratio_r = (r_to1 - r_hs1) / cycle_s
    stance_ratio_l = (l_to1 - l_hs1) / cycle_s
    if not (
        0.65 <= cycle_s <= 1.60
        and 0.45 <= stance_ratio_r <= 0.75
        and 0.45 <= stance_ratio_l <= 0.75
    ):
        return None, "out_of_physiological_bounds"

    s_up = cal["s_up"]
    s_fwd = cal["s_fwd"]

    r_pelv, rmse_p = fit_rotations_kabsch(
        cal["pelvis"], np.stack([pts[:, idx[m]] for m in ("R ILIAC", "L ILIAC", "SACRUM")], axis=1)
    )
    r_trunk, rmse_tr = fit_rotations_kabsch(
        cal["trunk"],
        np.stack([pts[:, idx[m]] for m in ("C7", "STERNUM", "R BACK", "L BACK")], axis=1),
    )

    pelv_up = r_pelv @ s_up
    trunk_up = r_trunk @ s_up
    # Positive pitch corresponds to anterior tilt toward the walking direction
    pelvis_tilt = np.degrees(np.arctan2(fwd_sign * pelv_up[:, 0], pelv_up[:, 2]))
    trunk_pitch = np.degrees(np.arctan2(fwd_sign * trunk_up[:, 0], trunk_up[:, 2]))

    angles_full = {"trunk_pitch": trunk_pitch}
    cluster_rmse = {"pelvis": float(rmse_p.mean()), "trunk": float(rmse_tr.mean())}

    for side, side_name in (("R", "right"), ("L", "left")):
        th_m, s_th = cal[f"th_{side}"]
        sh_m, s_sh = cal[f"sh_{side}"]
        ft_m, s_ft = cal[f"ft_{side}"]
        ua_m, s_ua = cal[f"ua_{side}"]

        r_th, e_th = fit_rotations_kabsch(s_th, np.stack([pts[:, idx[m]] for m in th_m], axis=1))
        r_sh, e_sh = fit_rotations_kabsch(s_sh, np.stack([pts[:, idx[m]] for m in sh_m], axis=1))
        r_ft, e_ft = fit_rotations_kabsch(s_ft, np.stack([pts[:, idx[m]] for m in ft_m], axis=1))
        r_ua, e_ua = fit_rotations_kabsch(s_ua, np.stack([pts[:, idx[m]] for m in ua_m], axis=1))

        if e_th.mean() > 15.0 or e_sh.mean() > 15.0:
            return None, "high_cluster_rmse"

        cluster_rmse[f"thigh_{side_name}"] = float(e_th.mean())
        cluster_rmse[f"shank_{side_name}"] = float(e_sh.mean())
        cluster_rmse[f"foot_{side_name}"] = float(e_ft.mean())
        cluster_rmse[f"humerus_{side_name}"] = float(e_ua.mean())

        th_down = r_th @ (-s_up)
        sh_down = r_sh @ (-s_up)
        ft_fwd = r_ft @ s_fwd
        ua_down = r_ua @ (-s_up)

        thigh_pitch = np.degrees(np.arctan2(fwd_sign * th_down[:, 0], -th_down[:, 2]))
        shank_pitch = np.degrees(np.arctan2(fwd_sign * sh_down[:, 0], -sh_down[:, 2]))
        foot_pitch = np.degrees(np.arctan2(ft_fwd[:, 2], fwd_sign * ft_fwd[:, 0]))
        ua_pitch = np.degrees(np.arctan2(fwd_sign * ua_down[:, 0], -ua_down[:, 2]))

        # Sagittal joint angles (zero defined at quiet upright standing)
        angles_full[f"hip_{side_name}"] = thigh_pitch + pelvis_tilt
        angles_full[f"knee_{side_name}"] = thigh_pitch - shank_pitch
        angles_full[f"ankle_{side_name}"] = foot_pitch - shank_pitch
        angles_full[f"shoulder_{side_name}"] = ua_pitch + trunk_pitch

    # Resample from right foot strike to next right foot strike onto 101 phase samples
    t_all = np.arange(n_frames, dtype=np.float64) / fs
    phase = np.linspace(0.0, 1.0, PHASE_POINTS)
    t_grid = r_hs1 + phase * cycle_s
    curves = {k: np.interp(t_grid, t_all, angles_full[k]) for k in JOINT_NAMES}

    # Forward walking speed over the gait cycle from pelvis SACRUM displacement
    sac_x_start = float(np.interp(r_hs1, t_all, fwd_sign * sac[0]))
    sac_x_end = float(np.interp(r_hs2, t_all, fwd_sign * sac[0]))
    speed_mps = (sac_x_end - sac_x_start) / 1000.0 / cycle_s

    contra_r = float(np.corrcoef(curves["hip_right"], curves["shoulder_left"])[0, 1])
    ipsi_r = float(np.corrcoef(curves["hip_right"], curves["shoulder_right"])[0, 1])
    # Also compute contralateral correlation using left hip and right shoulder
    contra_l = float(np.corrcoef(curves["hip_left"], curves["shoulder_right"])[0, 1])
    ipsi_l = float(np.corrcoef(curves["hip_left"], curves["shoulder_left"])[0, 1])

    # Left versus right phase shifted symmetry across the bilateral cycle
    half = PHASE_POINTS // 2
    sym_diffs = []
    for base in ("hip", "knee", "ankle", "shoulder"):
        right_c = curves[f"{base}_right"]
        left_shifted = np.roll(curves[f"{base}_left"][:-1], -half)
        left_shifted = np.append(left_shifted, left_shifted[0])
        sym_diffs.append(float(np.sqrt(np.mean((right_c - left_shifted) ** 2))))

    return {
        "trial_name": gait_path.name,
        "fs_hz": fs,
        "duration_s": dur,
        "r_hs1_s": r_hs1,
        "r_to1_s": r_to1,
        "l_hs1_s": l_hs1,
        "l_to1_s": l_to1,
        "r_hs2_s": r_hs2,
        "cycle_duration_s": cycle_s,
        "stance_ratio_right": stance_ratio_r,
        "stance_ratio_left": stance_ratio_l,
        "stance_ratio_mean": 0.5 * (stance_ratio_r + stance_ratio_l),
        "stance_asymmetry": abs(stance_ratio_r - stance_ratio_l),
        "walking_speed_mps": speed_mps,
        "contralateral_arm_leg_corr": 0.5 * (contra_r + contra_l),
        "ipsilateral_arm_leg_corr": 0.5 * (ipsi_r + ipsi_l),
        "arm_swing_rom_deg": 0.5
        * (float(np.ptp(curves["shoulder_right"])) + float(np.ptp(curves["shoulder_left"]))),
        "left_right_symmetry_deg": float(np.mean(sym_diffs)),
        "cluster_rmse_mm": cluster_rmse,
        "curves_deg": curves,
        "full_timestamps": t_all,
        "full_angles_deg": angles_full,
    }, None


def map_to_canonical(curves_deg: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # Right foot strike cycle maps right side to ipsilateral and left side to contralateral
    return {
        "hip_ipsi": curves_deg["hip_right"],
        "hip_contra": curves_deg["hip_left"],
        "knee_ipsi": curves_deg["knee_right"],
        "knee_contra": curves_deg["knee_left"],
        "ankle_ipsi": curves_deg["ankle_right"],
        "ankle_contra": curves_deg["ankle_left"],
        "shoulder_ipsi": curves_deg["shoulder_right"],
        "shoulder_contra": curves_deg["shoulder_left"],
        "trunk_pitch": curves_deg["trunk_pitch"],
    }


def summarize_scalar(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "min": round(float(np.min(arr)), 4),
        "p5": round(float(np.percentile(arr, 5)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def compute_leave_one_out_calibration(
    ref_subject_curves: dict[str, np.ndarray],
    ref_subject_scalars: dict[str, np.ndarray],
) -> tuple[dict, dict]:
    # Calibrate offline robot evaluation thresholds from leave one subject out human variation
    n_subj = ref_subject_scalars["cycle_duration_s"].shape[0]
    joint_loo_rmse = {
        ch: [] for ch in ("hip_ipsi", "knee_ipsi", "ankle_ipsi", "shoulder_ipsi", "trunk_pitch")
    }
    joint_loo_corr = {ch: [] for ch in ("hip_ipsi", "knee_ipsi", "ankle_ipsi", "shoulder_ipsi")}
    joint_rom = {
        ch: [] for ch in ("hip_ipsi", "knee_ipsi", "ankle_ipsi", "shoulder_ipsi", "trunk_pitch")
    }
    trunk_means = []

    for i in range(n_subj):
        mask = np.ones(n_subj, dtype=bool)
        mask[i] = False
        trunk_means.append(float(np.mean(ref_subject_curves["trunk_pitch"][i])))
        for ch, rmse_values in joint_loo_rmse.items():
            subj_curve = ref_subject_curves[ch][i]
            other_mean = ref_subject_curves[ch][mask].mean(axis=0)
            rmse = float(np.sqrt(np.mean((subj_curve - other_mean) ** 2)))
            rmse_values.append(rmse)
            joint_rom[ch].append(float(np.ptp(subj_curve)))
            if ch in joint_loo_corr:
                joint_loo_corr[ch].append(float(np.corrcoef(subj_curve, other_mean)[0, 1]))

    loo_stats = {
        "rmse_deg": {ch: summarize_scalar(v) for ch, v in joint_loo_rmse.items()},
        "corr": {ch: summarize_scalar(v) for ch, v in joint_loo_corr.items()},
        "rom_deg": {ch: summarize_scalar(v) for ch, v in joint_rom.items()},
        "trunk_mean_deg": summarize_scalar(trunk_means),
    }

    # Thresholds derived from 45 reference subjects (leave one subject out p95/p5 plus small boundary margin)
    cyc = ref_subject_scalars["cycle_duration_s"]
    st = ref_subject_scalars["stance_ratio_mean"]
    contra = ref_subject_scalars["contralateral_arm_leg_corr"]
    ipsi = ref_subject_scalars["ipsilateral_arm_leg_corr"]
    arm_rom = ref_subject_scalars["arm_swing_rom_deg"]
    sym = ref_subject_scalars["left_right_symmetry_deg"]
    st_asym = ref_subject_scalars["stance_asymmetry"]

    thresholds = {
        "cycle_duration_s_min": round(float(np.percentile(cyc, 2.5) - 0.08), 3),
        "cycle_duration_s_max": round(float(np.percentile(cyc, 97.5) + 0.12), 3),
        "stance_ratio_min": round(float(np.percentile(st, 2.5) - 0.03), 3),
        "stance_ratio_max": round(float(np.percentile(st, 97.5) + 0.04), 3),
        "stance_asymmetry_max": round(float(max(0.05, np.percentile(st_asym, 97.5) + 0.02)), 3),
        "hip_rmse_deg_max": round(float(np.percentile(joint_loo_rmse["hip_ipsi"], 95) + 3.0), 2),
        "knee_rmse_deg_max": round(float(np.percentile(joint_loo_rmse["knee_ipsi"], 95) + 3.5), 2),
        "ankle_rmse_deg_max": round(
            float(np.percentile(joint_loo_rmse["ankle_ipsi"], 95) + 3.0), 2
        ),
        "shoulder_rmse_deg_max": round(
            float(np.percentile(joint_loo_rmse["shoulder_ipsi"], 95) + 4.0), 2
        ),
        "trunk_pitch_rmse_deg_max": round(
            float(np.percentile(joint_loo_rmse["trunk_pitch"], 95) + 2.5), 2
        ),
        "hip_corr_min": round(
            float(min(0.90, np.percentile(joint_loo_corr["hip_ipsi"], 5) - 0.05)), 3
        ),
        "knee_corr_min": round(
            float(min(0.90, np.percentile(joint_loo_corr["knee_ipsi"], 5) - 0.05)), 3
        ),
        "ankle_corr_min": round(
            float(min(0.75, np.percentile(joint_loo_corr["ankle_ipsi"], 5) - 0.08)), 3
        ),
        "shoulder_corr_min": round(
            float(min(0.75, max(0.55, np.percentile(joint_loo_corr["shoulder_ipsi"], 5) - 0.15))), 3
        ),
        "hip_rom_deg_min": round(float(np.percentile(joint_rom["hip_ipsi"], 2.5) - 4.0), 2),
        "hip_rom_deg_max": round(float(np.percentile(joint_rom["hip_ipsi"], 97.5) + 6.0), 2),
        "knee_rom_deg_min": round(float(np.percentile(joint_rom["knee_ipsi"], 2.5) - 6.0), 2),
        "knee_rom_deg_max": round(float(np.percentile(joint_rom["knee_ipsi"], 97.5) + 8.0), 2),
        "ankle_rom_deg_min": round(float(np.percentile(joint_rom["ankle_ipsi"], 2.5) - 4.0), 2),
        "ankle_rom_deg_max": round(float(np.percentile(joint_rom["ankle_ipsi"], 97.5) + 6.0), 2),
        "shoulder_rom_deg_min": round(
            float(max(6.0, np.percentile(joint_rom["shoulder_ipsi"], 2.5) - 3.0)), 2
        ),
        "shoulder_rom_deg_max": round(float(np.percentile(arm_rom, 97.5) + 10.0), 2),
        "trunk_pitch_mean_deg_min": round(float(np.percentile(trunk_means, 2.5) - 2.0), 2),
        "trunk_pitch_mean_deg_max": round(float(np.percentile(trunk_means, 97.5) + 3.0), 2),
        "trunk_pitch_rom_deg_max": round(
            float(np.percentile(joint_rom["trunk_pitch"], 97.5) + 3.0), 2
        ),
        "contralateral_arm_leg_corr_min": round(
            float(min(0.70, max(0.55, np.percentile(contra, 5) - 0.15))), 3
        ),
        "ipsilateral_arm_leg_corr_max": round(
            float(max(-0.70, min(-0.55, np.percentile(ipsi, 95) + 0.15))), 3
        ),
        "left_right_symmetry_deg_max": round(float(np.percentile(sym, 97.5) + 2.5), 2),
    }
    return loo_stats, thresholds


def extract_dataset(data_dir: Path, out_dir: Path, allow_download: bool = False) -> dict:
    csv_path, c3d_dir = ensure_dataset(data_dir, allow_download=allow_download)
    subject_info = load_subject_info(csv_path)
    ref_ids, eval_ids = make_stratified_split(subject_info, n_eval_per_sex=6)

    c3d_files = sorted(Path(p) for p in glob.glob(str(c3d_dir / "*.c3d")))
    by_subj = collections.defaultdict(lambda: {"static": [], "gait": []})
    for f in c3d_files:
        sid, num = parse_trial_id(f)
        if "static" in f.name.lower():
            by_subj[sid]["static"].append((num, f))
        elif "gait" in f.name.lower():
            by_subj[sid]["gait"].append((num, f))

    static_cache = {}
    for sid, entry in sorted(by_subj.items()):
        entry["static"].sort()
        entry["gait"].sort()
        for _, sf in entry["static"]:
            static_cache[sf] = build_static_calibration(sf)

    per_subj_trials = collections.defaultdict(list)
    rejected = []
    all_cluster_rmse = collections.defaultdict(list)

    for sid in sorted(subject_info.keys()):
        entry = by_subj[sid]
        statics = entry["static"]
        for gnum, gf in entry["gait"]:
            chosen_sf = statics[0][1]
            for snum, sf in statics:
                if snum <= gnum:
                    chosen_sf = sf
            trial, err = process_gait_trial(gf, static_cache[chosen_sf])
            if err is not None:
                rejected.append({"trial": gf.name, "reason": err})
                continue
            per_subj_trials[sid].append(trial)
            for seg_name, rmse_val in trial["cluster_rmse_mm"].items():
                all_cluster_rmse[seg_name].append(rmse_val)

    # Aggregate subject balanced mean curves and scalar metrics
    scalar_keys = (
        "cycle_duration_s",
        "stance_ratio_right",
        "stance_ratio_left",
        "stance_ratio_mean",
        "stance_asymmetry",
        "walking_speed_mps",
        "contralateral_arm_leg_corr",
        "ipsilateral_arm_leg_corr",
        "arm_swing_rom_deg",
        "left_right_symmetry_deg",
    )

    def aggregate_cohort(
        sids: list[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int]:
        canon_curves = {ch: [] for ch in CANONICAL_CYCLE_CHANNELS}
        joint_curves = {ch: [] for ch in JOINT_NAMES}
        scalars = {k: [] for k in scalar_keys}
        n_trials = 0
        for sid in sids:
            trials = per_subj_trials[sid]
            n_trials += len(trials)
            for ch in JOINT_NAMES:
                joint_curves[ch].append(np.mean([tr["curves_deg"][ch] for tr in trials], axis=0))
            for ch in CANONICAL_CYCLE_CHANNELS:
                canon_curves[ch].append(
                    np.mean([map_to_canonical(tr["curves_deg"])[ch] for tr in trials], axis=0)
                )
            for k in scalar_keys:
                scalars[k].append(float(np.mean([tr[k] for tr in trials])))
        return (
            {k: np.asarray(v, dtype=np.float64) for k, v in canon_curves.items()},
            {k: np.asarray(v, dtype=np.float64) for k, v in joint_curves.items()},
            {k: np.asarray(v, dtype=np.float64) for k, v in scalars.items()},
            n_trials,
        )

    ref_canon, ref_joint, ref_scalars, n_ref_trials = aggregate_cohort(ref_ids)
    eval_canon, eval_joint, eval_scalars, n_eval_trials = aggregate_cohort(eval_ids)

    loo_stats, thresholds = compute_leave_one_out_calibration(ref_canon, ref_scalars)

    # Save compact reusable reference NPZ (strictly computed from 45 reference subjects, plus held out subject means for offline audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase = np.linspace(0.0, 1.0, PHASE_POINTS, dtype=np.float64)
    npz_payload = {
        "phase": phase,
        "joint_names": np.asarray(JOINT_NAMES),
        "canonical_channels": np.asarray(CANONICAL_CYCLE_CHANNELS),
        "reference_subject_ids": np.asarray(ref_ids),
        "heldout_subject_ids": np.asarray(eval_ids),
    }

    canonical_waveform_summary = {}
    for ch in CANONICAL_CYCLE_CHANNELS:
        mat = ref_canon[ch]  # (45, 101)
        mean_c = mat.mean(axis=0)
        std_c = mat.std(axis=0, ddof=1)
        p5_c = np.percentile(mat, 5, axis=0)
        p95_c = np.percentile(mat, 95, axis=0)
        npz_payload[f"ref_canon_{ch}_mean"] = mean_c.astype(np.float32)
        npz_payload[f"ref_canon_{ch}_std"] = std_c.astype(np.float32)
        npz_payload[f"ref_canon_{ch}_p5"] = p5_c.astype(np.float32)
        npz_payload[f"ref_canon_{ch}_p95"] = p95_c.astype(np.float32)
        npz_payload[f"heldout_canon_{ch}_subjects"] = eval_canon[ch].astype(np.float32)
        canonical_waveform_summary[ch] = {
            "at_0pct_deg": round(float(mean_c[0]), 2),
            "at_50pct_deg": round(float(mean_c[50]), 2),
            "min_deg": round(float(mean_c.min()), 2),
            "min_phase_pct": int(np.argmin(mean_c)),
            "max_deg": round(float(mean_c.max()), 2),
            "max_phase_pct": int(np.argmax(mean_c)),
            "rom_deg": round(float(mean_c.max() - mean_c.min()), 2),
            "mean_std_deg": round(float(std_c.mean()), 2),
        }

    for ch in JOINT_NAMES:
        mat = ref_joint[ch]
        npz_payload[f"ref_joint_{ch}_mean"] = mat.mean(axis=0).astype(np.float32)
        npz_payload[f"ref_joint_{ch}_std"] = mat.std(axis=0, ddof=1).astype(np.float32)
        npz_payload[f"heldout_joint_{ch}_subjects"] = eval_joint[ch].astype(np.float32)

    for k in scalar_keys:
        npz_payload[f"ref_scalar_{k}"] = ref_scalars[k].astype(np.float32)
        npz_payload[f"heldout_scalar_{k}"] = eval_scalars[k].astype(np.float32)

    npz_path = out_dir / "reference_gait.npz"
    np.savez_compressed(npz_path, **npz_payload)

    def cohort_demographics(sids: list[str]) -> dict:
        items = [subject_info[s] for s in sids]
        return {
            "n_subjects": len(items),
            "female": sum(1 for x in items if x["sex"] == "female"),
            "male": sum(1 for x in items if x["sex"] == "male"),
            "age_years": summarize_scalar([x["age_years"] for x in items]),
            "body_mass_kg": summarize_scalar([x["body_mass_kg"] for x in items]),
            "body_height_m": summarize_scalar([x["body_height_m"] for x in items]),
            "subject_ids": sids,
        }

    summary = {
        "dataset": {
            "title": "A public dataset of overground walking kinetics and full-body kinematics in healthy adult individuals",
            "authors": "Horst, F., Lapuschkin, S., Samek, W., Mueller, K.-R., & Schoellhorn, W. I. (2019)",
            "doi": DATASET_DOI,
            "landing_url": DATASET_URL,
            "public_api_zip_url": MENDELEY_ZIP_API,
            "license": "CC BY 4.0",
            "verified_sha256": EXPECTED_SHA256,
            "marker_rate_hz": 250.0,
            "force_plate_rate_hz": 1000.0,
            "total_subjects": len(subject_info),
            "total_gait_trials": sum(len(v["gait"]) for v in by_subj.values()),
            "valid_gait_trials": n_ref_trials + n_eval_trials,
            "rejected_gait_trials": len(rejected),
            "rejection_reasons": dict(collections.Counter(r["reason"] for r in rejected)),
        },
        "processing": {
            "lowpass_kinematics_hz": 6.0,
            "lowpass_events_hz": 12.0,
            "butterworth_order": 4,
            "force_plate_threshold_n": 20.0,
            "cycle_definition": "ipsilateral foot strike (0%) to next ipsilateral foot strike (100%)",
            "second_strike_method": "within trial foot velocity algorithm anchored to Zeni heel peak and calibrated to force plate 1",
            "segment_tracking": "CAST static standing rigid body Kabsch SVD alignment per segment",
            "mean_cluster_rmse_mm": {
                k: round(float(np.mean(v)), 3) for k, v in sorted(all_cluster_rmse.items())
            },
        },
        "sign_conventions": {
            "zero_reference": "quiet upright standing posture in each subject static calibration trial",
            "hip_left_and_right": "positive = flexion (thigh forward relative to pelvis), negative = extension",
            "knee_left_and_right": "positive = flexion (shank backward relative to thigh), negative = hyperextension",
            "ankle_left_and_right": "positive = dorsiflexion (foot upward / shin forward over foot), negative = plantarflexion",
            "shoulder_left_and_right": "positive = flexion (upper arm forward relative to trunk), negative = extension",
            "trunk_pitch": "positive = forward lean toward walking direction relative to global vertical, negative = backward lean",
        },
        "splits": {
            "method": "deterministic stratification by sex and body height rank (45 reference / 12 held out)",
            "reference": {**cohort_demographics(ref_ids), "valid_trials": n_ref_trials},
            "heldout": {**cohort_demographics(eval_ids), "valid_trials": n_eval_trials},
        },
        "reference_statistics": {
            "spatiotemporal_and_coordination": {
                k: summarize_scalar(ref_scalars[k]) for k in scalar_keys
            },
            "canonical_waveforms_deg": canonical_waveform_summary,
            "leave_one_subject_out_variation": loo_stats,
        },
        "heldout_statistics": {
            "spatiotemporal_and_coordination": {
                k: summarize_scalar(eval_scalars[k]) for k in scalar_keys
            },
        },
        "evaluation_thresholds": thresholds,
    }

    summary_path = out_dir / "reference_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract human walking gait reference statistics from Horst et al. (2019) C3D data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(".walk-work/data/horst"),
        help="Directory holding raw Horst dataset archive and extracted C3D files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for reference_gait.npz and reference_summary.json",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download svx74xcrjr-2.zip via Mendeley public API if missing",
    )
    args = parser.parse_args()
    summary = extract_dataset(args.data_dir, args.out_dir, allow_download=args.download)
    ds = summary["dataset"]
    print(
        f"Extracted {ds['valid_gait_trials']}/{ds['total_gait_trials']} valid trials "
        f"across {ds['total_subjects']} subjects "
        f"(ref={summary['splits']['reference']['n_subjects']}, "
        f"heldout={summary['splits']['heldout']['n_subjects']})."
    )
    print(
        f"Wrote {args.out_dir / 'reference_gait.npz'} and {args.out_dir / 'reference_summary.json'}."
    )


if __name__ == "__main__":
    main()
