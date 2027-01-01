import argparse
import json
from pathlib import Path

import numpy as np

from build import CONFIG
from reference import evaluate_gait, evaluate_single_cycle, load_reference
from simulation.contacts import FEATURES
from simulation.terrain import load_course
from simulation.track import FINISH_M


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


def criteria(task, mode):
    if mode.startswith("track_"):
        course = CONFIG["track"]
        task = {
            **task,
            "distance_m": FINISH_M,
            "walking_s": course["walking_s"],
            "max_lateral_m": course["max_lateral_m"],
        }
    if mode.endswith("run"):
        task = {**task, "walking_s": task["distance_m"] / CONFIG["running"]["min_speed_m_s"]}
    return task


def track_metrics(trace, stations):
    q = trace["qpos"]
    metrics = {}
    for j, (start, name, _) in enumerate(stations):
        end = stations[j + 1][0] if j + 1 < len(stations) else FINISH_M
        use = (q[:, 0] >= max(start, 0)) & (q[:, 0] < end)
        times = trace["time"][use]
        observations = trace["ground_contacts"][:, :, j] & (trace["normal_n"] >= 20)
        speed = trace["slip_m_s"][observations]
        metrics[name] = {
            "entry_s": float(times[0]) if len(times) else None,
            "median_mu": float(np.median(trace["friction"][observations]))
            if len(speed)
            else None,
            "slip_p95_m_s": float(np.percentile(speed, 95)) if len(speed) else None,
            "flight_count": int(np.count_nonzero(trace["flight_ms"][use])),
        }
    hits = trace["feature_contacts"]
    return {
        "sections": metrics,
        "peak_center_m": float(np.max(abs(q[:, 1]))),
        "mean_center_m": float(np.mean(abs(q[:, 1]))),
        "touched": {name: bool((hits & (1 << i)).any()) for i, name in enumerate(FEATURES)},
        "mud_sink_m": float(-np.min(q[:, 29:37])),
        "pebble_shift_m": np.linalg.norm(
            (q[-1, 37:] - q[0, 37:]).reshape(-1, 7)[:, :2], axis=1
        ).tolist(),
    }


def visual_metrics(trace, terrain):
    # Only evaluate ground truth after the complete trial.
    views = trace["camera"]
    fresh = views[np.diff(views[:, 0], prepend=0) > 0]
    ticks = np.searchsorted(trace["sample_ns"] // 1000, fresh[:, 1])
    q = trace["qpos"][np.maximum(ticks - 1, 0)]
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    valid = (fresh[:, 4] >= 5) & (np.abs(yaw) < 0.40)
    error = abs(fresh[valid, 2] + 1000 * q[valid, 1] / np.cos(yaw[valid]))
    seen = fresh[:, 6] == 1
    hit = np.zeros(len(fresh), bool)
    errors = []
    counts = []
    for _, position, skew, _ in terrain.bars:
        slope = skew / (terrain.half_width - 0.07)
        denom = np.cos(yaw) - slope * np.sin(yaw)
        distance = (position + slope * q[:, 1] - q[:, 0]) / np.maximum(denom, 0.1)
        delta = abs(distance - fresh[:, 7] / 1000)
        match = seen & (delta <= CONFIG["vision"]["bar_tolerance_m"])
        counts.append(int(match.sum()))
        hit |= match
        errors.extend(delta[match])
    return {
        "lane_error_mm_p50": float(np.median(error)) if len(error) else None,
        "lane_error_mm_p95": float(np.percentile(error, 95)) if len(error) else None,
        "bar_frames_per_obstacle": counts,
        "unmatched_bar_frames": int((seen & ~hit).sum()),
        "matched_bar_error_mm_p50": float(np.median(errors) * 1000) if errors else None,
    }


def evaluate(trace, task, mode="walk", terrain=None):
    task = criteria(task, mode)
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
        checks["course"] = np.all(seconds >= CONFIG["track"]["min_contact_s"]) and np.all(
            contacts[-1, :, -1]
        )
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
    if mode.startswith("track_"):
        result["track"] = track_metrics(trace, terrain.stations)
        if "camera" in trace:
            result["vision_metrics"] = visual_metrics(trace, terrain)
    if "energy" in trace:
        result.update(
            energy_j=float(trace["energy"][-1]),
            min_bus_v=float(min(trace["voltage"])),
            peak_current_a=float(np.max(abs(trace["current"]))),
            peak_temp_c=float(np.max(trace["temperature"])),
            saturation_s=float(trace["saturation_s"][-1]),
        )
    if mode.endswith("run"):
        limits = CONFIG["running"]
        distance = task["distance_m"]
        finish = arrival or float(t[-1])
        mean_speed = min(distance, float(path[-1, 0])) / max(0.001, finish - task["standing_s"])
        flights = trace["flight_ms"][(t >= task["standing_s"]) & (t <= finish)]
        periods = flights[flights != 0]
        left, right = int(np.sum(periods > 0)), int(np.sum(periods < 0))
        needed = (
            limits["track_landings_per_side"]
            if mode.startswith("track_")
            else limits["min_landings_per_side"]
        )
        running = min(left, right) >= needed and mean_speed >= limits["min_speed_m_s"]
        if "track" in result:
            running &= all(
                part["flight_count"] > 0 for part in result["track"]["sections"].values()
            )
        knees = np.degrees(angles(qpos)[:, 2:4])
        rest = (t < 1.0) | (t >= t[-1] - 1.0)
        standing = float(np.percentile(knees[rest], 95))
        posture = (
            standing <= task["max_standing_knee_deg"] and np.max(tilt) <= limits["max_tilt_deg"]
        )
        result.update(
            mean_speed_m_s=mean_speed,
            flight_count=len(periods),
            left_landings=left,
            right_landings=right,
            median_flight_ms=float(np.median(np.abs(periods))) if len(periods) else 0.0,
            standing_knee_deg=standing,
            posture_pass=bool(posture),
            running_pass=bool(result["motion_pass"] and running),
            success=bool(result["motion_pass"] and running and posture),
        )
        return result, {"landing_ms": periods.tolist(), "minimum_landings_per_side": needed}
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
        info = json.loads((args.run / "config.json").read_text())
        terrain = load_course(info["terrain"]) if "terrain" in info else None
        metrics, details = evaluate(
            dict(data), CONFIG["task"], info.get("mode", "walk"), terrain
        )
    print(json.dumps(metrics, indent=2, allow_nan=False))
    if "failed_checks" in details:
        print("Failed gait checks", details["failed_checks"])
