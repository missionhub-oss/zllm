import argparse
import json
import os
import random
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from build import CONFIG, WORK, digest
from challenge import identity
from run import course_for_seed, trial, write_json
from simulation.route import ROUTES, Route
from simulation.terrain import FLAT, Hurdle
from verify import audit

ROUTE_TASKS = ("route", "circuit")
TASKS = (*ROUTE_TASKS, "jump", "step", "roll")
FAMILIES = (*ROUTES, *ROUTES, "mountain", "journey")


def cases_for(tasks, replay):
    count = CONFIG["vision"]["final_trials"]
    if count != len(FAMILIES):
        raise ValueError("Unexpected number of route trials")
    if replay:
        cases = json.loads(replay.read_text())["cases"]
    else:
        rng = random.SystemRandom()
        seeds = iter(rng.sample(range(1_000_000, 1 << 30), len(tasks) * count))
        families = list(FAMILIES)
        rng.shuffle(families)
        cases = [
            {
                "task": task,
                "seed": next(seeds),
                "terrain": families[i]
                if task in ROUTE_TASKS
                else ("hurdle" if task == "step" else "flat"),
            }
            for task in tasks
            for i in range(count)
        ]
    if Counter(row["task"] for row in cases) != {task: count for task in tasks}:
        raise ValueError("Draw does not match the selected tasks")
    if not all(type(item["seed"]) is int and 0 < item["seed"] < 1 << 30 for item in cases):
        raise ValueError("Invalid trial seed")
    if len({row["seed"] for row in cases}) != len(cases):
        raise ValueError("Repeated seed")
    for task in ROUTE_TASKS:
        if task in tasks and Counter(
            row["terrain"] for row in cases if row["task"] == task
        ) != Counter(FAMILIES):
            raise ValueError("Unexpected route families")
    for case in cases:
        terrain = course_for_seed(course(case), case["seed"])
        geometry = asdict(terrain)
        if replay and case["geometry"] != geometry:
            raise ValueError("The course generator has changed")
        case["geometry"] = geometry
        if terrain.kind == "route":
            layout = {
                "sections": [
                    {**asdict(s), "points": [list(p) for p in s.points]}
                    for s in terrain.sections
                ],
                "threshold": list(terrain.threshold),
                "hurdle": asdict(terrain.hurdle) if terrain.circuit else None,
                "magnetic_heading": terrain.magnetic_heading,
                "illumination": terrain.illumination,
            }
            if replay and case["layout"] != layout:
                raise ValueError("The route layout differs from the draw")
            case["layout"] = layout
    return cases


def course(case):
    if case["task"] in ROUTE_TASKS:
        return Route(case["terrain"], case["seed"], circuit=case["task"] == "circuit")
    if case["task"] == "step":
        if case["terrain"] != "hurdle":
            raise ValueError("Expected a physical hurdle")
        return Hurdle()
    if case["terrain"] != "flat":
        raise ValueError("Expected a level surface")
    return FLAT


def run_case(out, binary, frozen, entry):
    number, case = entry
    task, seed = case["task"], case["seed"]
    directory = out / f"{number:02d}-{task}-{seed}"
    row = {
        "number": number,
        "task": task,
        "seed": seed,
        "terrain": case["terrain"],
        "directory": directory.name,
        "success": False,
    }
    try:
        if identity(binary) != frozen:
            raise ValueError("The frozen configuration changed before this trial")
        trial(
            directory,
            "qemu",
            seed,
            qemu=binary,
            terrain=course(case),
            gait="auto" if task == "route" else task,
            camera="assist" if task in ROUTE_TASKS else "monitor",
            impair_camera=True,
        )
        result = audit(directory, physics=True)
        if (
            any(result[k] != v for k, v in frozen.items())
            or result["terrain"] != case["geometry"]
        ):
            raise ValueError("The run did not match the draw")
        if (
            result["mode"] != ("auto" if task == "route" else task)
            or result["camera"] != ("assist" if task in ROUTE_TASKS else "monitor")
            or result["camera_seed"] != seed
            or result["seed"] != seed
            or result["plant"] != "electric"
            or result["engine"] != "icount"
            or result["camera_hz"] != 25
        ):
            raise ValueError("Unexpected motion, seed or simulation settings")
        camera = result["video"]
        timing = not (
            result["missed_deadlines"]
            or result["tx_phase_overruns"]
            or camera["dma_errors"]
            or camera["dma_drops"]
            or camera["latency_ms_p99"] > CONFIG["vision"]["max_latency_ms"]
        )
        row.update(
            success=bool(result["success"] and timing),
            timing_pass=timing,
            checks=result["motion_checks"],
            record=digest(directory / "result.json"),
            physics_replay=True,
            camera_latency_p99_ms=camera["latency_ms_p99"],
            processed_images=camera["processed"],
            started_utc=result["started_utc"],
        )
        if task == "circuit":
            row["stages"] = {name: part["metrics"] for name, part in result["stages"].items()}
        for k in (
            "motion_pass",
            "transition_pass",
            "distance_m",
            "control_frames",
            "control_us_p99",
            "wall_s",
            "loop_wall_s",
            "missed_deadlines",
            "tx_phase_overruns",
            "max_clock_error_us",
            "simulation_s",
            "switches",
            "flight_landings",
            "run_m_s",
            "walk_m_s",
            "hurdle_height_m",
            "foot_margin_m",
            "bar_contact_ticks",
            "flight_s",
            "hip_rise_m",
            "clearance_m",
            "rotation_deg",
            "body_contact_s",
            "roll_completed",
            "head_clear",
            "head_peak_force_n",
            "head_impulse_ns",
            "measured_height_mm",
            "wall_contact_s",
        ):
            if k in result:
                row[k] = result[k]
    except (
        AssertionError,
        ValueError,
        RuntimeError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        row.update(error=f"{type(exc).__name__} {exc}")
    write_json(out / f"trial-{number:02d}.json", row)
    return row


def evaluate_suite(out, binary, tasks, jobs, replay=None):
    out.mkdir(parents=True, exist_ok=False)
    frozen = identity(binary)
    threshold = CONFIG["vision"]["minimum_completions"]
    write_json(
        out / "frozen.json",
        {
            **frozen,
            "time_utc": datetime.now(UTC).isoformat(),
            "tasks": tasks,
            "trials_per_task": CONFIG["vision"]["final_trials"],
            "required": threshold,
            "workers": jobs,
            "camera_hz": 25,
            "engine": "icount",
            "impair_camera": True,
            "max_camera_latency_ms": CONFIG["vision"]["max_latency_ms"],
            "require_physics_replay": True,
            "allow_head_contact": False,
        },
    )
    cases = cases_for(tasks, replay)
    write_json(
        out / "draw.json",
        {
            "time_utc": datetime.now(UTC).isoformat(),
            "frozen": digest(out / "frozen.json"),
            "replay": digest(replay) if replay else None,
            "cases": cases,
        },
    )
    rows = []
    with ProcessPoolExecutor(jobs) as pool, (out / "trials.jsonl").open("x") as log:
        futures = [
            pool.submit(run_case, out, binary, frozen, item) for item in enumerate(cases, 1)
        ]
        for number, future in enumerate(futures, 1):
            row = future.result()
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
            print(number, row["task"], row["terrain"], row["success"], flush=True)
    scores = {}
    for task in tasks:
        part = [r for r in rows if r["task"] == task]
        passed = sum(r["success"] for r in part)
        errors = sum("error" in r for r in part)
        scores[task] = {
            "total": len(part),
            "success": passed,
            "errors": errors,
            "accepted": passed >= threshold and not errors,
        }
    if identity(binary) != frozen:
        raise ValueError("The configuration changed during the suite")
    summary = {
        "git": frozen["git"],
        "policy_id": frozen["policy_id"],
        "elf": frozen["build"]["elf"],
        "draw": digest(out / "draw.json"),
        "results": digest(out / "trials.jsonl"),
        "scores": scores,
        "accepted": all(v["accepted"] for v in scores.values()),
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate independently drawn locomotion tasks"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--draw", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Select each task at most once")
    binary = Path(os.getenv("WALK_QEMU", WORK / "build-qemu/qemu-system-aarch64")).resolve()
    summary = evaluate_suite(args.out.resolve(), binary, args.tasks, args.jobs, args.draw)
    print(json.dumps(summary, indent=2))
    if not summary["accepted"]:
        raise SystemExit(1)
