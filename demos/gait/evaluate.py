import argparse
import json
from pathlib import Path

import numpy as np

from build import CONFIG
from reference import evaluate_gait, evaluate_single_cycle, load_reference
from simulation.contacts import FEATURES, TRACK_FEATURES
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
    if mode == "auto":
        return {**task, "distance_m": 32.0, "walking_s": 70.0, "max_lateral_m": 0.65}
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
        "touched": {
            name: bool((hits & (1 << i)).any()) for i, name in enumerate(TRACK_FEATURES)
        },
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
    if mode == "circuit":
        return evaluate_circuit(trace, task, terrain)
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
    if mode == "roll":
        w, x, y, z = qpos[:, 3:7].T
        angle = np.unwrap(np.arctan2(2 * (w * y + x * z), 1 - 2 * (x * x + y * y)))
        turn = np.degrees(angle[0] - angle)
        contacts = trace["body_contact_count"]
        durations = dict(
            zip(
                ("head", "torso", "arms", "legs", "feet"),
                (contacts.sum(axis=0) * 0.0005).tolist(),
            )
        )
        wall_time = float(trace["wall_contact_count"].sum() * 0.0005)
        checks = {
            "start": np.max(tilt[initial]) < 8 and np.max(np.abs(path[initial, :2])) < 0.03,
            "turn": 345.0 <= float(turn.max()) <= 390.0 and abs(float(turn[-1]) - 360) < 8,
            "axis": float(np.min(1 - 2 * (x * x + z * z))) > 0.70,
            "ground_roll": durations["torso"] > 0.005 and durations["arms"] > 0.005,
            "head_clear": durations["head"] == 0,
            "wall_clear": wall_time == 0,
            "recovered": np.min(qpos[stop, 2]) > 0.38
            and np.max(tilt[stop]) < 10
            and np.all(trace["contacts"][stop]),
            "stopped": t[-1] >= 11.9 and np.max(speed[stop]) <= task["stop_speed_m_s"],
            "thermal": "temperature" not in trace or np.max(trace["temperature"]) < 135,
        }
        passed = all(checks.values())
        return {
            "distance_m": float(path[-1, 0]),
            "simulation_s": float(t[-1]),
            "peak_lateral_m": lateral,
            "max_tilt_deg": float(np.max(tilt)),
            "stop_speed_m_s": float(np.max(speed[stop])),
            "rotation_deg": float(turn[-1]),
            "peak_rotation_deg": float(turn.max()),
            "body_contact_s": durations,
            "head_clear": checks["head_clear"],
            "roll_completed": all(v for k, v in checks.items() if k != "head_clear"),
            "head_peak_force_n": float(np.max(trace["head_force_n"])),
            "head_impulse_ns": float(np.sum(trace["head_impulse_ns"])),
            "wall_contact_s": wall_time,
            "motion_pass": passed,
            "motion_checks": {k: bool(v) for k, v in checks.items()},
            "success": passed,
        }, {"body_contact_s": durations, "rotation_deg": float(turn[-1])}
    if mode == "step":
        span = trace["foot_span"]
        lo, hi = terrain.center - terrain.depth / 2, terrain.center + terrain.depth / 2
        crossing = (span[:, :, 0] <= hi) & (span[:, :, 1] >= lo)
        margins = [
            float(np.min(trace["foot_bottom"][crossing[:, i], i]) - terrain.height)
            if crossing[:, i].any()
            else None
            for i in range(2)
        ]
        contacts = int(
            np.sum((trace["feature_contacts"] & (1 << FEATURES.index("hurdle"))) != 0)
        )
        measured = int(trace["navigation"][-1, 10])
        checks = {
            "start": np.all(span[initial, :, 1] < lo),
            "detected": abs(measured - terrain.height * 1000) <= 10,
            "cleared": all(x is not None and x > 0 for x in margins) and contacts == 0,
            "finish": np.all(span[stop, :, 0] > hi) and np.all(trace["contacts"][stop]),
            "upright": np.max(tilt) <= 30 and not np.any(trace["nonfoot_contact"]),
            "stopped": t[-1] >= 8.9 and np.max(speed[stop]) <= task["stop_speed_m_s"],
            "thermal": "temperature" not in trace or np.max(trace["temperature"]) < 135,
        }
        passed = all(checks.values())
        return {
            "distance_m": float(path[-1, 0]),
            "simulation_s": float(t[-1]),
            "peak_lateral_m": lateral,
            "max_tilt_deg": float(np.max(tilt)),
            "stop_speed_m_s": float(np.max(speed[stop])),
            "hurdle_height_m": terrain.height,
            "measured_height_mm": measured,
            "foot_margin_m": margins,
            "bar_contact_ticks": contacts,
            "motion_pass": passed,
            "motion_checks": {k: bool(v) for k, v in checks.items()},
            "success": passed,
        }, {}
    if mode == "jump":
        bottom = np.min(trace["foot_bottom"], axis=1)
        airborne = ~np.any(trace["contacts"], axis=1) & (bottom > 0.001)
        boundaries = np.flatnonzero(np.diff(np.r_[False, airborne, False].astype(np.int8)))
        spans = boundaries.reshape(-1, 2)
        lengths = [float(t[b - 1] - t[a]) for a, b in spans]
        flight = max(lengths, default=0.0)
        rise = float(np.max(qpos[:, 2]) - np.median(qpos[initial, 2]))
        clearance = float(bottom.max())
        checks = {
            "takeoff": flight >= 0.12 and clearance >= 0.05 and rise >= 0.015,
            "stand": np.max(np.abs(path[initial, :2])) <= 0.03,
            "upright": np.max(tilt) <= 30 and not np.any(trace["nonfoot_contact"]),
            "landing": np.all(trace["contacts"][stop]) and np.min(qpos[stop, 2]) > 0.38,
            "stopped": t[-1] >= 7.9 and np.max(speed[stop]) <= task["stop_speed_m_s"],
            "drift": np.linalg.norm(path[-1, :2]) < 0.20,
            "thermal": "temperature" not in trace or np.max(trace["temperature"]) < 135,
        }
        passed = all(checks.values())
        return {
            "distance_m": float(path[-1, 0]),
            "simulation_s": float(t[-1]),
            "peak_lateral_m": lateral,
            "max_tilt_deg": float(np.max(tilt)),
            "stop_speed_m_s": float(np.max(speed[stop])),
            "flight_s": flight,
            "clearance_m": clearance,
            "hip_rise_m": rise,
            "motion_pass": passed,
            "motion_checks": {k: bool(v) for k, v in checks.items()},
            "success": passed,
        }, {"airborne_s": lengths}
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
    if mode == "auto":
        return evaluate_route(trace, result, terrain)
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


def evaluate_route(trace, result, terrain):
    nav = trace["navigation"]
    t = trace["time"]
    x = trace["qpos"][:, 0]
    active = nav[:, 3]
    changes = np.flatnonzero(np.diff(active)) + 1
    switches = [
        {"time_s": float(t[i]), "x_m": float(x[i]), "to": "run" if active[i] else "walk"}
        for i in changes
    ]
    before = t < (result["arrival_s"] or t[-1])
    cruise = (nav[:, 5] == 0) & before & (t >= 2.0)
    run = cruise & (active == 1)
    walk = cruise & (active == 0)
    flights = trace["flight_ms"][run]
    left, right = int(np.sum(flights > 0)), int(np.sum(flights < 0))
    strikes = np.diff(trace["contacts"].astype(int), axis=0, prepend=1) == 1
    count = [int(k) for k in strikes[walk].sum(axis=0)]
    dx = np.diff(x, prepend=x[0])
    dt = np.diff(t, prepend=0.0)

    def speed(sel):
        return float(dx[sel].sum() / max(1e-6, dt[sel].sum()))

    segments = []
    for first, stop in zip(np.r_[0, changes], np.r_[changes, len(t)]):
        use = (np.arange(len(t)) >= first) & (np.arange(len(t)) < stop) & cruise
        if use.any():
            segments.append(
                {
                    "mode": "run" if active[first] else "walk",
                    "start_s": float(t[first]),
                    "distance_m": float(dx[use].sum()),
                    "speed_m_s": speed(use),
                    "flights": int(np.count_nonzero(trace["flight_ms"][use])),
                }
            )
    alternating = len(changes[before[changes]]) >= 2 and active[0] == 0
    switching = bool(
        alternating
        and min(count) >= 4
        and min(left, right) >= 4
        and speed(run) >= 0.56
        and speed(run) > speed(walk)
        and dx[walk].sum() >= 2.0
    )
    result.update(
        switches=switches,
        walk_m_s=speed(walk),
        run_m_s=speed(run),
        flight_landings=[left, right],
        walking_contacts=count,
        transition_pass=switching,
        success=bool(result["motion_pass"] and switching),
    )
    return result, {"segments": segments, "switches": switches, "route": terrain.family}


def evaluate_circuit(trace, task, terrain):
    t = trace["time"]
    active = trace["navigation"][:, 3]
    phases = (("step", 6), ("auto", None), ("jump", 5), ("roll", 7))
    stages = {}
    checks = {}
    cursor = 0
    for mode, action in phases:
        mask = (active == action) if action is not None else np.isin(active, (0, 1))
        positions = np.flatnonzero(mask)
        if len(positions) < 2 or positions[0] != cursor or np.any(np.diff(positions) != 1):
            checks[mode] = False
            continue
        end = positions[-1] + 1
        part = {key: v[cursor:end] for key, v in trace.items()}
        part["time"] = part["time"] - (t[cursor - 1] if cursor else 0)
        metrics, detail = evaluate(
            part, task, mode, terrain.hurdle if mode == "step" else terrain
        )
        stages[mode] = {
            "start_s": float(t[cursor]),
            "end_s": float(t[end - 1]),
            "metrics": metrics,
            "detail": detail,
        }
        checks[mode] = metrics["success"]
        cursor = end
    checks["continuous"] = bool(cursor == len(t) and t[-1] >= 107.0)
    checks["thermal"] = bool("temperature" not in trace or np.max(trace["temperature"]) < 135)
    success = all(checks.values())
    return {
        "distance_m": float(trace["qpos"][-1, 0] - trace["qpos"][0, 0]),
        "simulation_s": float(t[-1]),
        "motion_pass": success,
        "motion_checks": checks,
        "success": success,
        "stages": stages,
    }, stages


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
