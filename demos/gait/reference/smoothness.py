import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from .evaluator import detect_gait_cycles, load_reference


def _cycle(time, hip, head, lean, yaw, start, end, stance, direction=1.0):
    points = np.linspace(start, end, 101)

    def sample(data):
        return np.interp(points, time, data)

    def range_across(path):
        y = sample(path[:, 1])
        return np.ptp(y - np.linspace(y[0], y[-1], len(y)))

    speed = direction * sample(np.gradient(hip[:, 0], time))
    height = sample(hip[:, 2])
    lateral = sample(lean)
    if speed.mean() <= 0.05 or height.mean() <= 0:
        return None
    return {
        "period_s": end - start,
        "stance_fraction": stance,
        "speed_m_s": speed.mean(),
        "speed_cv": speed.std() / speed.mean(),
        "roll_range_deg": np.ptp(lateral),
        "yaw_range_deg": np.ptp(sample(yaw)),
        "hip_lateral_fraction": range_across(hip) / height.mean(),
        "head_lateral_fraction": range_across(head) / height.mean(),
        "hip_vertical_fraction": np.ptp(height) / height.mean(),
        "roll_rate_deg_per_cycle_p95": np.percentile(abs(np.gradient(lateral) * 100), 95),
    }


def _summary(records):
    if not records:
        return {}
    return {k: float(np.median([r[k] for r in records])) for k in records[0]}


def _subject(arg):
    import ezc3d

    from .extract_horst import (
        build_static_calibration,
        fit_rotations_kabsch,
        lowpass_filter,
        process_gait_trial,
    )

    folder, subject = arg
    static = min(folder.glob(f"{subject}_*_Static.c3d"))
    calibration = build_static_calibration(static)
    records = []
    for path in sorted(folder.glob(f"{subject}_*_Gait.c3d")):
        trial, error = process_gait_trial(path, calibration)
        if error:
            continue
        captured = ezc3d.c3d(str(path))
        labels = [s.strip() for s in captured["parameters"]["POINT"]["LABELS"]["value"]]
        rate = trial["fs_hz"]
        markers = lowpass_filter(captured["data"]["points"][:3], rate, 6.0)
        time = np.arange(markers.shape[2]) / rate

        def group(*names, markers=markers, labels=labels):
            return markers[:, [labels.index(k) for k in names], :]

        rotation, _ = fit_rotations_kabsch(
            calibration["trunk"], group("C7", "STERNUM", "R BACK", "L BACK")
        )
        vertical = rotation @ calibration["s_up"]
        hip = group("R GTROCH", "L GTROCH").mean(axis=1).T / 1000
        head = group("R HEAD", "L HEAD").mean(axis=1).T / 1000
        start = trial["r_hs1_s"]
        end = start + trial["cycle_duration_s"]
        direction = np.sign(np.diff(np.interp([start, end], time, hip[:, 0]))[0])
        lean = np.degrees(np.arctan2(direction * vertical[:, 1], vertical[:, 2]))
        yaw = np.degrees(np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])))
        metrics = _cycle(
            time, hip, head, lean, yaw, start, end, trial["stance_ratio_mean"], direction
        )
        if metrics and all(np.isfinite(v) for v in metrics.values()):
            records.append(metrics)
    if not records:
        raise ValueError(f"No valid walking trials for {subject}")
    return len(records), _summary(records)


def human_summary(folder, jobs):
    subjects = load_reference().reference_subject_ids
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(_subject, ((folder, s) for s in subjects)))
    return {
        "source": "Horst et al. (2019), 10.17632/svx74xcrjr.2",
        "subjects": len(subjects),
        "trials": sum(n for n, _ in results),
        "percentiles": [5, 50, 95],
        "reference": {
            key: np.percentile([stats[key] for _, stats in results], [5, 50, 95])
            .round(6)
            .tolist()
            for key in results[0][1]
        },
    }


def walking_metrics(trace, scale, *, automatic=False):
    time = trace["time"]
    q = trace["qpos"]
    if len(time) < 32:
        return {"cycles": 0}
    fs = 1.0 / float(np.median(np.diff(time)))
    b, a = butter(4, min(0.9, 12 * scale / fs))
    attitude = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    vertical = attitude.apply([0.0, 0.0, 1.0])
    forward = attitude.apply([1.0, 0.0, 0.0])
    head = q[:, :3] + attitude.apply([0.033, 0, 0.404])
    head = filtfilt(b, a, head, axis=0)
    hip = q[:, :3].copy()
    hip[:, 2] -= trace.get("ground_z", 0)
    hip = filtfilt(b, a, hip, axis=0)
    lean = filtfilt(b, a, np.degrees(np.arctan2(vertical[:, 1], vertical[:, 2])))
    yaw = filtfilt(b, a, np.degrees(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))))
    walking = np.ones(len(time), dtype=bool)
    if automatic:
        nav = trace["navigation"]
        walking = (nav[:, 3] == 0) & (nav[:, 5] == 0)
    records = []
    for side, contact in zip(("left", "right"), trace["contacts"].T):
        for seg in detect_gait_cycles(time * scale, contact, side=side):
            i, j = seg.start_idx, seg.end_idx
            if not walking[i : j + 1].all() or time[i] < 2.0:
                continue
            data = _cycle(time, hip, head, lean, yaw, time[i], time[j], seg.stance_ratio)
            if data:
                records.append(data)
    return {"cycles": len(records), "median": _summary(records)}


def main():
    parser = argparse.ArgumentParser(description="Measure walking rhythm and trunk motion")
    parser.add_argument("--c3d", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("runs", nargs="*", type=Path)
    args = parser.parse_args()
    if args.c3d and args.runs:
        parser.error("Choose human markers or robot recordings")
    if args.c3d:
        result = human_summary(args.c3d, args.jobs)
    else:
        from build import CONFIG

        if not args.runs:
            parser.error("Provide a recording folder or the C3D directory")
        task = CONFIG["task"]
        scale = np.sqrt(task["human_leg_m"] / task["robot_leg_m"])
        result = {}
        for folder in args.runs:
            mode = json.loads((folder / "config.json").read_text())["mode"]
            if mode not in ("walk", "track_walk", "auto", "circuit"):
                parser.error(f"No walking phase for {mode}")
            with np.load(folder / "trace.npz") as trace:
                result[str(folder)] = walking_metrics(
                    trace, scale, automatic=mode in ("auto", "circuit")
                )
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
