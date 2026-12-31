import argparse
import json
from pathlib import Path

import numpy as np
from build import CONFIG
from reference import evaluate_gait, evaluate_single_cycle, load_reference


def angles(qpos):
    w, x, y, z = qpos[:, 3:7].T
    pitch = np.arcsin(np.clip(2 * (w * y - x * z), -1, 1))
    # The two shoulder axes have opposite signs in the Berkeley MJCF.
    return np.column_stack(
        (
            -qpos[:, 19],
            -qpos[:, 25],
            qpos[:, 20],
            qpos[:, 26],
            -qpos[:, 21],
            -qpos[:, 27],
            -qpos[:, 7],
            qpos[:, 12],
            pitch,
        )
    )


def evaluate(trace, task):
    t = trace["time"]
    qpos = trace["qpos"]
    velocity = trace["qvel"]
    path = qpos[:, :3] - qpos[0, :3]
    speed = np.linalg.norm(velocity[:, :3], axis=1)
    stop = t >= t[-1] - task["stop_s"]
    initial = t < task["standing_s"]
    reached = np.flatnonzero(path[:, 0] >= task["distance_m"])
    arrival = float(t[reached[0]]) if len(reached) else None
    tilt = np.rad2deg(2 * np.arcsin(np.minimum(1.0, np.linalg.norm(qpos[:, 4:6], axis=1))))
    lateral = float(np.max(np.abs(path[:, 1])))
    checks = {
        "stand": t[-1] > task["standing_s"] and np.max(np.abs(path[initial, :2])) <= 0.03,
        "distance": path[-1, 0] >= task["distance_m"],
        "arrival": arrival is not None and arrival <= task["standing_s"] + task["walking_s"],
        "lateral": lateral <= task["max_lateral_m"],
        "upright": np.min(qpos[:, 2] - trace.get("ground_z", 0)) >= task["min_hip_height_m"]
        and np.max(tilt) <= task["max_tilt_deg"],
        "unsupported": not np.any(trace["nonfoot_contact"]),
        "stopped": arrival is not None
        and t[-1] >= arrival + task["stop_s"]
        and np.max(speed[stop]) <= task["stop_speed_m_s"],
        "thermal": "temperature" not in trace or np.max(trace["temperature"]) < 135,
    }
    course = {}
    if "ground_contacts" in trace and trace["ground_contacts"].shape[2] > 1:
        contacts = trace["ground_contacts"]
        seconds = np.einsum("i,ijk->jk", np.diff(t, prepend=0.0), contacts)
        checks["course"] = np.all(seconds >= 0.05) and np.all(contacts[-1, :, -1])
        ground = trace["ground_z"]
        course = {
            "min_hip_clearance_m": float(np.min(qpos[:, 2] - ground)),
            "max_ground_m": float(np.max(ground)),
            "min_ground_m": float(np.min(ground)),
            "left_contact_s": seconds[0].tolist(),
            "right_contact_s": seconds[1].tolist(),
        }
    result = {
        "distance_m": float(path[-1, 0]),
        "peak_lateral_m": lateral,
        "arrival_s": arrival,
        "simulation_s": float(t[-1]),
        "max_tilt_deg": float(np.max(tilt)),
        "stop_speed_m_s": float(np.max(speed[stop])),
        "motion_pass": all(checks.values()),
        "motion_checks": {key: bool(ok) for key, ok in checks.items()},
    }
    if course:
        result["course"] = course
    if "energy" in trace:
        result.update(
            energy_j=float(trace["energy"][-1]),
            min_bus_v=float(min(trace["voltage"])),
            peak_current_a=float(np.max(abs(trace["current"]))),
            peak_temp_c=float(np.max(trace["temperature"])),
            saturation_s=float(trace["saturation_s"][-1]),
        )
    # Compare equal dimensionless periods T*sqrt(g/L). Preserve the raw times in the trace.
    scale = np.sqrt(task["human_leg_m"] / task["robot_leg_m"])
    reference = load_reference()
    observed = angles(qpos)
    evaluation = evaluate_gait(t * scale, observed, *trace["contacts"].T, reference=reference)
    individual = []
    for seg in evaluation.cycles:
        cycle = observed[seg.start_idx : seg.end_idx + 1]
        side = int(seg.side == "right")
        support = cycle[round(0.35 * len(cycle)) : round(0.45 * len(cycle))]
        score = evaluate_single_cycle(
            cycle, seg.duration_s, seg.stance_ratio, side=seg.side, reference=reference
        )
        individual.append(
            {
                "foot": seg.side,
                "start_s": seg.start_s / scale,
                "duration_s": seg.duration_s / scale,
                "passed": score.passed,
                "support_knee_deg": float(np.degrees(support[:, 2 + side].mean())),
                "support_hip_deg": float(np.degrees(support[:, side].mean())),
                "score": round(score.score, 3),
                "failed": list(score.failed_checks),
            }
        )
    fraction = sum(c["passed"] for c in individual) / len(individual) if individual else 0.0
    result["gait_score"] = round(evaluation.score, 2)
    result["gait_cycle_pass_ratio"] = fraction
    result["gait_pass"] = bool(
        evaluation.passed
        and fraction >= task["min_gait_pass_ratio"]
        and min(evaluation.n_cycles_left, evaluation.n_cycles_right)
        >= task["min_cycles_each_side"]
    )
    rest = (t < 1.0) | (t >= t[-1] - 1.0)
    result["standing_knee_deg"] = float(np.degrees(np.percentile(observed[rest, 2:4], 95)))
    for key in ("support_knee_deg", "support_hip_deg"):
        result[key] = float(np.median([c[key] for c in individual])) if individual else None
    result["posture_pass"] = bool(
        individual
        and result["standing_knee_deg"] <= task["max_standing_knee_deg"]
        and result["support_knee_deg"] <= task["max_support_knee_deg"]
        and result["support_hip_deg"] <= task["max_support_hip_flexion_deg"]
    )
    result["success"] = result["motion_pass"] and result["gait_pass"] and result["posture_pass"]
    detail = evaluation.to_dict(include_curves=True)
    detail.update(cycles=individual, time_scale=scale)
    return result, detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute motion and gait checks")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with np.load(args.run / "trace.npz") as data:
        metrics, details = evaluate(dict(data), CONFIG["task"])
    print(json.dumps(metrics, indent=2, allow_nan=False))
    print("Failed gait checks", details["failed_checks"])
