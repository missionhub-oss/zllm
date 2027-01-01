import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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

_DEFAULT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GaitReference:
    phase: np.ndarray
    canonical_mean_deg: dict[str, np.ndarray]
    canonical_std_deg: dict[str, np.ndarray]
    canonical_p5_deg: dict[str, np.ndarray]
    canonical_p95_deg: dict[str, np.ndarray]
    thresholds: dict[str, float]
    summary: dict[str, Any]
    reference_subject_ids: tuple[str, ...]
    heldout_subject_ids: tuple[str, ...]


@dataclass(frozen=True)
class GaitCycleSegment:
    side: str
    start_idx: int
    toe_off_idx: int
    end_idx: int
    start_s: float
    toe_off_s: float
    end_s: float
    duration_s: float
    stance_ratio: float


@dataclass(frozen=True)
class JointMetric:
    joint: str
    rmse_deg: float
    nrmse: float
    corr: float
    rom_deg: float
    ref_rom_deg: float
    rom_ratio: float
    mean_deg: float
    min_deg: float
    max_deg: float
    within_2sd_ratio: float
    within_p5_p95_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint": self.joint,
            "rmse_deg": round(self.rmse_deg, 4),
            "nrmse": round(self.nrmse, 4),
            "corr": round(self.corr, 4),
            "rom_deg": round(self.rom_deg, 4),
            "ref_rom_deg": round(self.ref_rom_deg, 4),
            "rom_ratio": round(self.rom_ratio, 4),
            "mean_deg": round(self.mean_deg, 4),
            "min_deg": round(self.min_deg, 4),
            "max_deg": round(self.max_deg, 4),
            "within_2sd_ratio": round(self.within_2sd_ratio, 4),
            "within_p5_p95_ratio": round(self.within_p5_p95_ratio, 4),
        }


@dataclass(frozen=True)
class MetricCheck:
    name: str
    value: float
    passed: bool
    unit: str
    min_threshold: float | None = None
    max_threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": round(self.value, 4) if np.isfinite(self.value) else None,
            "passed": self.passed,
            "unit": self.unit,
            "min_threshold": self.min_threshold,
            "max_threshold": self.max_threshold,
        }


@dataclass(frozen=True)
class GaitEvaluationResult:
    passed: bool
    score: float
    n_cycles_left: int
    n_cycles_right: int
    n_cycles_total: int
    checks: dict[str, MetricCheck]
    failed_checks: tuple[str, ...]
    joint_metrics: dict[str, JointMetric]
    spatiotemporal: dict[str, float]
    arm_swing: dict[str, float]
    mean_cycles_deg: dict[str, np.ndarray]
    cycles: tuple[GaitCycleSegment, ...]

    def to_dict(self, include_curves: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "passed": self.passed,
            "score": round(self.score, 2),
            "n_cycles_left": self.n_cycles_left,
            "n_cycles_right": self.n_cycles_right,
            "n_cycles_total": self.n_cycles_total,
            "failed_checks": list(self.failed_checks),
            "spatiotemporal": {
                k: (round(float(v), 4) if np.isfinite(v) else None)
                for k, v in self.spatiotemporal.items()
            },
            "arm_swing": {
                k: (round(float(v), 4) if np.isfinite(v) else None)
                for k, v in self.arm_swing.items()
            },
            "joint_metrics": {k: v.to_dict() for k, v in self.joint_metrics.items()},
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
        }
        if include_curves:
            out["mean_cycles_deg"] = {
                k: [round(float(x), 3) for x in arr] for k, arr in self.mean_cycles_deg.items()
            }
        return out


def load_reference(
    npz_path: str | os.PathLike[str] | None = None,
    summary_path: str | os.PathLike[str] | None = None,
) -> GaitReference:
    npz_file = Path(npz_path) if npz_path is not None else _DEFAULT_DIR / "reference_gait.npz"
    json_file = (
        Path(summary_path) if summary_path is not None else _DEFAULT_DIR / "reference_summary.json"
    )

    with np.load(npz_file, allow_pickle=False) as data:
        phase = np.asarray(data["phase"], dtype=np.float64)
        canon_mean = {
            ch: np.asarray(data[f"ref_canon_{ch}_mean"], dtype=np.float64)
            for ch in CANONICAL_CYCLE_CHANNELS
        }
        canon_std = {
            ch: np.asarray(data[f"ref_canon_{ch}_std"], dtype=np.float64)
            for ch in CANONICAL_CYCLE_CHANNELS
        }
        canon_p5 = {
            ch: np.asarray(data[f"ref_canon_{ch}_p5"], dtype=np.float64)
            for ch in CANONICAL_CYCLE_CHANNELS
        }
        canon_p95 = {
            ch: np.asarray(data[f"ref_canon_{ch}_p95"], dtype=np.float64)
            for ch in CANONICAL_CYCLE_CHANNELS
        }
        ref_ids = tuple(str(x) for x in data["reference_subject_ids"].tolist())
        eval_ids = tuple(str(x) for x in data["heldout_subject_ids"].tolist())

    with json_file.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    thresholds = {k: float(v) for k, v in summary["evaluation_thresholds"].items()}

    return GaitReference(
        phase=phase,
        canonical_mean_deg=canon_mean,
        canonical_std_deg=canon_std,
        canonical_p5_deg=canon_p5,
        canonical_p95_deg=canon_p95,
        thresholds=thresholds,
        summary=summary,
        reference_subject_ids=ref_ids,
        heldout_subject_ids=eval_ids,
    )


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(a0 * b0) / denom, -1.0, 1.0))


def _normalize_angles_input(
    angles: dict[str, np.ndarray] | np.ndarray,
    expected_len: int | None,
    angle_unit: str,
) -> dict[str, np.ndarray]:
    if angle_unit not in ("rad", "deg"):
        raise ValueError(f"angle_unit must be 'rad' or 'deg', got {angle_unit!r}")
    scale = 180.0 / np.pi if angle_unit == "rad" else 1.0

    out: dict[str, np.ndarray] = {}
    if isinstance(angles, np.ndarray):
        arr = np.asarray(angles, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(JOINT_NAMES):
            raise ValueError(
                f"2D angles array must have shape (T, {len(JOINT_NAMES)}), got {arr.shape}"
            )
        if expected_len is not None and arr.shape[0] != expected_len:
            raise ValueError(
                f"angles length {arr.shape[0]} does not match timestamps length {expected_len}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("angles contains NaN or infinite values")
        for i, name in enumerate(JOINT_NAMES):
            out[name] = arr[:, i] * scale
        return out

    if not isinstance(angles, dict):
        raise TypeError("angles must be a dict[str, np.ndarray] or a 2D np.ndarray of shape (T, 9)")

    missing = [name for name in JOINT_NAMES if name not in angles]
    if missing:
        raise KeyError(f"Missing required joint channels: {missing}")

    ref_len = expected_len
    for name in JOINT_NAMES:
        col = np.asarray(angles[name], dtype=np.float64).reshape(-1)
        if ref_len is None:
            ref_len = col.shape[0]
        elif col.shape[0] != ref_len:
            raise ValueError(
                f"Channel {name!r} length {col.shape[0]} does not match expected length {ref_len}"
            )
        if not np.all(np.isfinite(col)):
            raise ValueError(f"Channel {name!r} contains NaN or infinite values")
        out[name] = col * scale
    return out


def _debounce_contact(
    timestamps: np.ndarray,
    state: np.ndarray,
    min_stance_s: float,
    min_swing_s: float,
) -> np.ndarray:
    cleaned = state.astype(bool).copy()
    n = cleaned.shape[0]
    if n < 3:
        return cleaned

    # Fill brief false gaps inside stance to suppress contact bounce
    i = 0
    while i < n:
        if not cleaned[i]:
            j = i
            while j < n and not cleaned[j]:
                j += 1
            if i > 0 and j < n:
                gap_s = float(timestamps[j] - timestamps[i - 1])
                if gap_s < min_swing_s:
                    cleaned[i:j] = True
            i = j
        else:
            i += 1

    # Remove brief interior true spikes during swing while preserving terminal landing
    i = 0
    while i < n:
        if cleaned[i]:
            j = i
            while j < n and cleaned[j]:
                j += 1
            if i > 0 and j < n:
                dur_s = float(timestamps[j - 1] - timestamps[i])
                if dur_s < min_stance_s:
                    cleaned[i:j] = False
            i = j
        else:
            i += 1

    return cleaned


def detect_gait_cycles(
    timestamps: np.ndarray,
    contact: np.ndarray,
    *,
    side: str = "right",
    contact_threshold: float = 0.5,
    min_stance_s: float = 0.12,
    min_swing_s: float = 0.12,
    min_cycle_s: float = 0.40,
    max_cycle_s: float = 2.50,
) -> list[GaitCycleSegment]:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(contact).reshape(-1)
    if t.shape[0] != c_arr.shape[0]:
        raise ValueError(
            f"timestamps length {t.shape[0]} does not match contact length {c_arr.shape[0]}"
        )
    if t.shape[0] < 4:
        return []
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")

    raw_state = (
        c_arr.astype(bool)
        if c_arr.dtype == np.bool_
        else (c_arr.astype(np.float64) > contact_threshold)
    )
    state = _debounce_contact(t, raw_state, min_stance_s=min_stance_s, min_swing_s=min_swing_s)

    # Extract contiguous contact intervals
    padded = np.concatenate(([False], state, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1

    cycles: list[GaitCycleSegment] = []
    for k in range(len(starts) - 1):
        s0 = int(starts[k])
        to0 = int(ends[k])
        s1 = int(starts[k + 1])
        # Skip cycles whose initial foot strike was already active at frame 0
        if s0 == 0:
            continue
        t_start = float(t[s0])
        t_to = float(t[to0])
        t_end = float(t[s1])
        dur = t_end - t_start
        stance_s = t_to - t_start
        if dur < min_cycle_s or dur > max_cycle_s or stance_s < min_stance_s or t_to >= t_end:
            continue
        cycles.append(
            GaitCycleSegment(
                side=side,
                start_idx=s0,
                toe_off_idx=to0,
                end_idx=s1,
                start_s=t_start,
                toe_off_s=t_to,
                end_s=t_end,
                duration_s=dur,
                stance_ratio=stance_s / dur,
            )
        )
    return cycles


def _compute_joint_metric(
    joint_name: str,
    curve_deg: np.ndarray,
    ref_mean_deg: np.ndarray,
    ref_std_deg: np.ndarray,
    ref_p5_deg: np.ndarray,
    ref_p95_deg: np.ndarray,
) -> JointMetric:
    diff = curve_deg - ref_mean_deg
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ref_rom = float(np.ptp(ref_mean_deg))
    obs_rom = float(np.ptp(curve_deg))
    nrmse = rmse / ref_rom if ref_rom > 1e-6 else float("nan")
    rom_ratio = obs_rom / ref_rom if ref_rom > 1e-6 else float("nan")
    corr = _safe_pearson(curve_deg, ref_mean_deg)
    within_2sd = float(np.mean(np.abs(diff) <= 2.0 * ref_std_deg))
    within_p5_p95 = float(np.mean((curve_deg >= ref_p5_deg) & (curve_deg <= ref_p95_deg)))
    return JointMetric(
        joint=joint_name,
        rmse_deg=rmse,
        nrmse=nrmse,
        corr=corr,
        rom_deg=obs_rom,
        ref_rom_deg=ref_rom,
        rom_ratio=rom_ratio,
        mean_deg=float(np.mean(curve_deg)),
        min_deg=float(np.min(curve_deg)),
        max_deg=float(np.max(curve_deg)),
        within_2sd_ratio=within_2sd,
        within_p5_p95_ratio=within_p5_p95,
    )


def _phase_shift_half(curve: np.ndarray) -> np.ndarray:
    half = (len(curve) - 1) // 2
    shifted = np.roll(curve[:-1], -half)
    return np.append(shifted, shifted[0])


def _make_check(
    name: str,
    value: float,
    unit: str,
    min_threshold: float | None = None,
    max_threshold: float | None = None,
) -> MetricCheck:
    passed = bool(np.isfinite(value))
    if passed and min_threshold is not None and value < min_threshold:
        passed = False
    if passed and max_threshold is not None and value > max_threshold:
        passed = False
    return MetricCheck(
        name=name,
        value=float(value),
        passed=passed,
        unit=unit,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
    )


def _score_range(value: float, lo: float, hi: float, pad: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if lo <= value <= hi:
        return 1.0
    dist = (lo - value) if value < lo else (value - hi)
    return float(np.clip(1.0 - dist / max(pad, 1e-6), 0.0, 1.0))


def _score_upper(value: float, target: float, limit: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if value <= target:
        return 1.0
    return float(np.clip(1.0 - (value - target) / max(limit - target, 1e-6), 0.0, 1.0))


def _score_lower(value: float, floor: float, target: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if value >= target:
        return 1.0
    return float(np.clip((value - floor) / max(target - floor, 1e-6), 0.0, 1.0))


def _evaluate_resampled_cycles(
    left_cycle_curves: list[dict[str, np.ndarray]],
    right_cycle_curves: list[dict[str, np.ndarray]],
    left_segments: list[GaitCycleSegment],
    right_segments: list[GaitCycleSegment],
    reference: GaitReference,
    override_stance_asymmetry: float | None = None,
) -> GaitEvaluationResult:
    n_left = len(left_cycle_curves)
    n_right = len(right_cycle_curves)
    n_total = n_left + n_right

    if n_total == 0:
        check = MetricCheck(
            name="min_gait_cycles",
            value=0.0,
            passed=False,
            unit="count",
            min_threshold=1.0,
            max_threshold=None,
        )
        return GaitEvaluationResult(
            passed=False,
            score=0.0,
            n_cycles_left=0,
            n_cycles_right=0,
            n_cycles_total=0,
            checks={"min_gait_cycles": check},
            failed_checks=("min_gait_cycles",),
            joint_metrics={},
            spatiotemporal={
                "cycle_duration_s": float("nan"),
                "cycle_duration_std_s": float("nan"),
                "cycle_duration_left_s": float("nan"),
                "cycle_duration_right_s": float("nan"),
                "stance_ratio": float("nan"),
                "stance_ratio_std": float("nan"),
                "stance_ratio_left": float("nan"),
                "stance_ratio_right": float("nan"),
                "stance_asymmetry": float("nan"),
                "cadence_spm": float("nan"),
            },
            arm_swing={
                "contralateral_arm_leg_corr": float("nan"),
                "ipsilateral_arm_leg_corr": float("nan"),
                "arm_swing_rom_deg": float("nan"),
                "left_right_symmetry_deg": float("nan"),
            },
            mean_cycles_deg={},
            cycles=(),
        )

    all_segments = left_segments + right_segments
    durs_all = np.asarray([s.duration_s for s in all_segments], dtype=np.float64)
    st_all = np.asarray([s.stance_ratio for s in all_segments], dtype=np.float64)
    durs_l = (
        np.asarray([s.duration_s for s in left_segments], dtype=np.float64)
        if n_left
        else np.array([])
    )
    durs_r = (
        np.asarray([s.duration_s for s in right_segments], dtype=np.float64)
        if n_right
        else np.array([])
    )
    st_l = (
        np.asarray([s.stance_ratio for s in left_segments], dtype=np.float64)
        if n_left
        else np.array([])
    )
    st_r = (
        np.asarray([s.stance_ratio for s in right_segments], dtype=np.float64)
        if n_right
        else np.array([])
    )

    mean_dur = float(np.mean(durs_all))
    mean_st = float(np.mean(st_all))
    mean_st_l = float(np.mean(st_l)) if n_left else float("nan")
    mean_st_r = float(np.mean(st_r)) if n_right else float("nan")
    if override_stance_asymmetry is not None:
        st_asym = float(override_stance_asymmetry)
    elif n_left > 0 and n_right > 0:
        st_asym = abs(mean_st_l - mean_st_r)
    else:
        st_asym = 0.0

    spatiotemporal = {
        "cycle_duration_s": mean_dur,
        "cycle_duration_std_s": float(np.std(durs_all, ddof=1)) if n_total > 1 else 0.0,
        "cycle_duration_left_s": float(np.mean(durs_l)) if n_left else float("nan"),
        "cycle_duration_right_s": float(np.mean(durs_r)) if n_right else float("nan"),
        "stance_ratio": mean_st,
        "stance_ratio_std": float(np.std(st_all, ddof=1)) if n_total > 1 else 0.0,
        "stance_ratio_left": mean_st_l,
        "stance_ratio_right": mean_st_r,
        "stance_asymmetry": st_asym,
        "cadence_spm": 120.0 / mean_dur if mean_dur > 1e-6 else float("nan"),
    }

    mean_left = (
        {j: np.mean([c[j] for c in left_cycle_curves], axis=0) for j in JOINT_NAMES}
        if n_left > 0
        else None
    )
    mean_right = (
        {j: np.mean([c[j] for c in right_cycle_curves], axis=0) for j in JOINT_NAMES}
        if n_right > 0
        else None
    )

    # Evaluate each of the 9 anatomical channels against the phase matched canonical human reference
    joint_metrics: dict[str, JointMetric] = {}
    mean_cycles_deg: dict[str, np.ndarray] = {}

    for base in ("hip", "knee", "ankle", "shoulder"):
        # Left side joint
        j_l = f"{base}_left"
        if mean_left is not None:
            curve_l = mean_left[j_l]
            ref_key_l = f"{base}_ipsi"
        else:
            curve_l = mean_right[j_l]
            ref_key_l = f"{base}_contra"
        mean_cycles_deg[j_l] = curve_l
        joint_metrics[j_l] = _compute_joint_metric(
            j_l,
            curve_l,
            reference.canonical_mean_deg[ref_key_l],
            reference.canonical_std_deg[ref_key_l],
            reference.canonical_p5_deg[ref_key_l],
            reference.canonical_p95_deg[ref_key_l],
        )

        # Right side joint
        j_r = f"{base}_right"
        if mean_right is not None:
            curve_r = mean_right[j_r]
            ref_key_r = f"{base}_ipsi"
        else:
            curve_r = mean_left[j_r]
            ref_key_r = f"{base}_contra"
        mean_cycles_deg[j_r] = curve_r
        joint_metrics[j_r] = _compute_joint_metric(
            j_r,
            curve_r,
            reference.canonical_mean_deg[ref_key_r],
            reference.canonical_std_deg[ref_key_r],
            reference.canonical_p5_deg[ref_key_r],
            reference.canonical_p95_deg[ref_key_r],
        )

    # Trunk pitch across all cycles
    all_trunk = [c["trunk_pitch"] for c in (left_cycle_curves + right_cycle_curves)]
    mean_trunk = np.mean(all_trunk, axis=0)
    mean_cycles_deg["trunk_pitch"] = mean_trunk
    joint_metrics["trunk_pitch"] = _compute_joint_metric(
        "trunk_pitch",
        mean_trunk,
        reference.canonical_mean_deg["trunk_pitch"],
        reference.canonical_std_deg["trunk_pitch"],
        reference.canonical_p5_deg["trunk_pitch"],
        reference.canonical_p95_deg["trunk_pitch"],
    )

    # Arm leg coordination across all cycles
    contra_corrs = []
    ipsi_corrs = []
    arm_roms = []
    for c in left_cycle_curves + right_cycle_curves:
        contra_corrs.append(
            0.5
            * (
                _safe_pearson(c["hip_right"], c["shoulder_left"])
                + _safe_pearson(c["hip_left"], c["shoulder_right"])
            )
        )
        ipsi_corrs.append(
            0.5
            * (
                _safe_pearson(c["hip_right"], c["shoulder_right"])
                + _safe_pearson(c["hip_left"], c["shoulder_left"])
            )
        )
        arm_roms.append(
            0.5 * (float(np.ptp(c["shoulder_left"])) + float(np.ptp(c["shoulder_right"])))
        )

    # Left versus right bilateral symmetry RMSE
    sym_diffs = []
    for base in ("hip", "knee", "ankle", "shoulder"):
        if mean_left is not None and mean_right is not None:
            diff_lr = mean_left[f"{base}_left"] - mean_right[f"{base}_right"]
        elif mean_right is not None:
            diff_lr = mean_right[f"{base}_right"] - _phase_shift_half(mean_right[f"{base}_left"])
        else:
            diff_lr = mean_left[f"{base}_left"] - _phase_shift_half(mean_left[f"{base}_right"])
        sym_diffs.append(float(np.sqrt(np.mean(diff_lr * diff_lr))))

    arm_swing = {
        "contralateral_arm_leg_corr": float(np.mean(contra_corrs)),
        "ipsilateral_arm_leg_corr": float(np.mean(ipsi_corrs)),
        "arm_swing_rom_deg": float(np.mean(arm_roms)),
        "left_right_symmetry_deg": float(np.mean(sym_diffs)),
    }

    # Bilateral aggregated joint metrics for threshold checking (worst side guards asymmetry)
    th = reference.thresholds
    hip_rmse_max = max(joint_metrics["hip_left"].rmse_deg, joint_metrics["hip_right"].rmse_deg)
    knee_rmse_max = max(joint_metrics["knee_left"].rmse_deg, joint_metrics["knee_right"].rmse_deg)
    ankle_rmse_max = max(
        joint_metrics["ankle_left"].rmse_deg, joint_metrics["ankle_right"].rmse_deg
    )
    shoulder_rmse_max = max(
        joint_metrics["shoulder_left"].rmse_deg, joint_metrics["shoulder_right"].rmse_deg
    )

    hip_corr_min = min(joint_metrics["hip_left"].corr, joint_metrics["hip_right"].corr)
    knee_corr_min = min(joint_metrics["knee_left"].corr, joint_metrics["knee_right"].corr)
    ankle_corr_min = min(joint_metrics["ankle_left"].corr, joint_metrics["ankle_right"].corr)
    shoulder_corr_min = min(
        joint_metrics["shoulder_left"].corr, joint_metrics["shoulder_right"].corr
    )

    hip_rom_mean = 0.5 * (joint_metrics["hip_left"].rom_deg + joint_metrics["hip_right"].rom_deg)
    knee_rom_mean = 0.5 * (joint_metrics["knee_left"].rom_deg + joint_metrics["knee_right"].rom_deg)
    ankle_rom_mean = 0.5 * (
        joint_metrics["ankle_left"].rom_deg + joint_metrics["ankle_right"].rom_deg
    )
    trunk_m = joint_metrics["trunk_pitch"]

    checks: dict[str, MetricCheck] = {
        "cycle_duration_s": _make_check(
            "cycle_duration_s",
            mean_dur,
            "s",
            th["cycle_duration_s_min"],
            th["cycle_duration_s_max"],
        ),
        "stance_ratio": _make_check(
            "stance_ratio", mean_st, "ratio", th["stance_ratio_min"], th["stance_ratio_max"]
        ),
        "stance_asymmetry": _make_check(
            "stance_asymmetry", st_asym, "ratio", None, th["stance_asymmetry_max"]
        ),
        "hip_rmse_deg": _make_check(
            "hip_rmse_deg", hip_rmse_max, "deg", None, th["hip_rmse_deg_max"]
        ),
        "knee_rmse_deg": _make_check(
            "knee_rmse_deg", knee_rmse_max, "deg", None, th["knee_rmse_deg_max"]
        ),
        "ankle_rmse_deg": _make_check(
            "ankle_rmse_deg", ankle_rmse_max, "deg", None, th["ankle_rmse_deg_max"]
        ),
        "shoulder_rmse_deg": _make_check(
            "shoulder_rmse_deg", shoulder_rmse_max, "deg", None, th["shoulder_rmse_deg_max"]
        ),
        "trunk_pitch_rmse_deg": _make_check(
            "trunk_pitch_rmse_deg", trunk_m.rmse_deg, "deg", None, th["trunk_pitch_rmse_deg_max"]
        ),
        "hip_corr": _make_check("hip_corr", hip_corr_min, "r", th["hip_corr_min"], None),
        "knee_corr": _make_check("knee_corr", knee_corr_min, "r", th["knee_corr_min"], None),
        "ankle_corr": _make_check("ankle_corr", ankle_corr_min, "r", th["ankle_corr_min"], None),
        "shoulder_corr": _make_check(
            "shoulder_corr", shoulder_corr_min, "r", th["shoulder_corr_min"], None
        ),
        "hip_rom_deg": _make_check(
            "hip_rom_deg", hip_rom_mean, "deg", th["hip_rom_deg_min"], th["hip_rom_deg_max"]
        ),
        "knee_rom_deg": _make_check(
            "knee_rom_deg", knee_rom_mean, "deg", th["knee_rom_deg_min"], th["knee_rom_deg_max"]
        ),
        "ankle_rom_deg": _make_check(
            "ankle_rom_deg", ankle_rom_mean, "deg", th["ankle_rom_deg_min"], th["ankle_rom_deg_max"]
        ),
        "shoulder_rom_deg": _make_check(
            "shoulder_rom_deg",
            arm_swing["arm_swing_rom_deg"],
            "deg",
            th["shoulder_rom_deg_min"],
            th["shoulder_rom_deg_max"],
        ),
        "trunk_pitch_mean_deg": _make_check(
            "trunk_pitch_mean_deg",
            trunk_m.mean_deg,
            "deg",
            th["trunk_pitch_mean_deg_min"],
            th["trunk_pitch_mean_deg_max"],
        ),
        "trunk_pitch_rom_deg": _make_check(
            "trunk_pitch_rom_deg", trunk_m.rom_deg, "deg", None, th["trunk_pitch_rom_deg_max"]
        ),
        "contralateral_arm_leg_corr": _make_check(
            "contralateral_arm_leg_corr",
            arm_swing["contralateral_arm_leg_corr"],
            "r",
            th["contralateral_arm_leg_corr_min"],
            None,
        ),
        "ipsilateral_arm_leg_corr": _make_check(
            "ipsilateral_arm_leg_corr",
            arm_swing["ipsilateral_arm_leg_corr"],
            "r",
            None,
            th["ipsilateral_arm_leg_corr_max"],
        ),
        "left_right_symmetry_deg": _make_check(
            "left_right_symmetry_deg",
            arm_swing["left_right_symmetry_deg"],
            "deg",
            None,
            th["left_right_symmetry_deg_max"],
        ),
    }

    failed = tuple(name for name, ck in checks.items() if not ck.passed)

    # Analytical composite score (0 to 100) weighted across legs, timing, arm swing, trunk, and symmetry
    leg_rmse_s = (
        _score_upper(hip_rmse_max, 3.5, th["hip_rmse_deg_max"] * 1.6)
        + _score_upper(knee_rmse_max, 4.5, th["knee_rmse_deg_max"] * 1.6)
        + _score_upper(ankle_rmse_max, 3.5, th["ankle_rmse_deg_max"] * 1.6)
    ) / 3.0
    leg_corr_s = (
        _score_lower(hip_corr_min, 0.50, 0.96)
        + _score_lower(knee_corr_min, 0.50, 0.95)
        + _score_lower(ankle_corr_min, 0.30, 0.88)
    ) / 3.0
    timing_s = 0.5 * _score_range(
        mean_dur, th["cycle_duration_s_min"], th["cycle_duration_s_max"], 0.30
    ) + 0.5 * _score_range(mean_st, th["stance_ratio_min"], th["stance_ratio_max"], 0.10)
    arm_s = (
        _score_lower(arm_swing["contralateral_arm_leg_corr"], 0.0, 0.85)
        + _score_upper(arm_swing["ipsilateral_arm_leg_corr"], -0.85, 0.0)
        + _score_range(
            arm_swing["arm_swing_rom_deg"],
            th["shoulder_rom_deg_min"],
            th["shoulder_rom_deg_max"],
            12.0,
        )
    ) / 3.0
    trunk_s = 0.5 * _score_upper(
        trunk_m.rmse_deg, 2.5, th["trunk_pitch_rmse_deg_max"] * 1.6
    ) + 0.5 * _score_range(
        trunk_m.mean_deg, th["trunk_pitch_mean_deg_min"], th["trunk_pitch_mean_deg_max"], 8.0
    )
    sym_s = _score_upper(
        arm_swing["left_right_symmetry_deg"], 3.5, th["left_right_symmetry_deg_max"] * 1.6
    )

    score = 100.0 * (
        0.28 * leg_rmse_s
        + 0.22 * leg_corr_s
        + 0.16 * timing_s
        + 0.16 * arm_s
        + 0.10 * trunk_s
        + 0.08 * sym_s
    )

    return GaitEvaluationResult(
        passed=(len(failed) == 0),
        score=float(np.clip(score, 0.0, 100.0)),
        n_cycles_left=n_left,
        n_cycles_right=n_right,
        n_cycles_total=n_total,
        checks=checks,
        failed_checks=failed,
        joint_metrics=joint_metrics,
        spatiotemporal=spatiotemporal,
        arm_swing=arm_swing,
        mean_cycles_deg=mean_cycles_deg,
        cycles=tuple(all_segments),
    )


def evaluate_gait(
    timestamps: np.ndarray,
    angles: dict[str, np.ndarray] | np.ndarray,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    *,
    angle_unit: str = "rad",
    contact_threshold: float = 0.5,
    reference: GaitReference | None = None,
    min_stance_s: float = 0.12,
    min_swing_s: float = 0.12,
    min_cycle_s: float = 0.40,
    max_cycle_s: float = 2.50,
    drop_first_cycle: bool = False,
) -> GaitEvaluationResult:
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if t.shape[0] < 4:
        raise ValueError("timestamps must contain at least 4 samples")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")

    angles_deg = _normalize_angles_input(angles, expected_len=t.shape[0], angle_unit=angle_unit)
    ref = reference if reference is not None else load_reference()

    left_segs = detect_gait_cycles(
        t,
        left_contact,
        side="left",
        contact_threshold=contact_threshold,
        min_stance_s=min_stance_s,
        min_swing_s=min_swing_s,
        min_cycle_s=min_cycle_s,
        max_cycle_s=max_cycle_s,
    )
    right_segs = detect_gait_cycles(
        t,
        right_contact,
        side="right",
        contact_threshold=contact_threshold,
        min_stance_s=min_stance_s,
        min_swing_s=min_swing_s,
        min_cycle_s=min_cycle_s,
        max_cycle_s=max_cycle_s,
    )

    if drop_first_cycle:
        if len(left_segs) > 1:
            left_segs = left_segs[1:]
        if len(right_segs) > 1:
            right_segs = right_segs[1:]

    phase = ref.phase
    left_curves: list[dict[str, np.ndarray]] = []
    for seg in left_segs:
        t_grid = seg.start_s + phase * seg.duration_s
        left_curves.append({j: np.interp(t_grid, t, angles_deg[j]) for j in JOINT_NAMES})

    right_curves: list[dict[str, np.ndarray]] = []
    for seg in right_segs:
        t_grid = seg.start_s + phase * seg.duration_s
        right_curves.append({j: np.interp(t_grid, t, angles_deg[j]) for j in JOINT_NAMES})

    return _evaluate_resampled_cycles(
        left_cycle_curves=left_curves,
        right_cycle_curves=right_curves,
        left_segments=left_segs,
        right_segments=right_segs,
        reference=ref,
    )


def evaluate_single_cycle(
    phase_angles: dict[str, np.ndarray] | np.ndarray,
    cycle_duration_s: float,
    stance_ratio: float,
    *,
    side: str = "right",
    contralateral_stance_ratio: float | None = None,
    angle_unit: str = "rad",
    reference: GaitReference | None = None,
) -> GaitEvaluationResult:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if cycle_duration_s <= 0.0:
        raise ValueError("cycle_duration_s must be positive")
    if not (0.0 < stance_ratio < 1.0):
        raise ValueError("stance_ratio must be strictly inside (0, 1)")

    angles_deg = _normalize_angles_input(phase_angles, expected_len=None, angle_unit=angle_unit)
    ref = reference if reference is not None else load_reference()

    src_len = next(iter(angles_deg.values())).shape[0]
    if src_len < 10:
        raise ValueError("phase_angles must contain at least 10 samples over one gait cycle")
    src_phase = np.linspace(0.0, 1.0, src_len, dtype=np.float64)
    resampled = {j: np.interp(ref.phase, src_phase, angles_deg[j]) for j in JOINT_NAMES}

    seg = GaitCycleSegment(
        side=side,
        start_idx=0,
        toe_off_idx=round(stance_ratio * (src_len - 1)),
        end_idx=src_len - 1,
        start_s=0.0,
        toe_off_s=stance_ratio * cycle_duration_s,
        end_s=cycle_duration_s,
        duration_s=float(cycle_duration_s),
        stance_ratio=float(stance_ratio),
    )
    st_asym = (
        abs(float(stance_ratio) - float(contralateral_stance_ratio))
        if contralateral_stance_ratio is not None
        else 0.0
    )

    if side == "left":
        return _evaluate_resampled_cycles(
            left_cycle_curves=[resampled],
            right_cycle_curves=[],
            left_segments=[seg],
            right_segments=[],
            reference=ref,
            override_stance_asymmetry=st_asym,
        )
    return _evaluate_resampled_cycles(
        left_cycle_curves=[],
        right_cycle_curves=[resampled],
        left_segments=[],
        right_segments=[seg],
        reference=ref,
        override_stance_asymmetry=st_asym,
    )
