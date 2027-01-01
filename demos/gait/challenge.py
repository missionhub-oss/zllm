import argparse
import json
import os
import random
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from build import CONFIG, HERE, ROOT, WORK, digest, runner_sources
from evaluate import criteria
from run import course_for_seed, trial, write_json
from simulation.track import Track
from verify import audit


def identity(binary):
    build = json.loads((WORK / "build.json").read_text())
    protocol = digest(HERE / "experiment.toml")
    if build["experiment"] != protocol or build["elf"] != digest(
        WORK / "firmware/zephyr/zephyr.elf"
    ):
        raise ValueError("Rebuild the firmware for this protocol")
    for kind, key in (("patch", "qemu_patch"), ("camera_patch", "camera_patch")):
        if build[key] != digest(HERE / CONFIG["qemu"][kind]):
            raise ValueError("Rebuild QEMU for the current peripheral patches")
    for name, expected in build["sources"].items():
        path = (
            WORK / name
            if name.endswith(".bin") or name == "inertia.h"
            else HERE / "policy" / name
        )
        if digest(path) != expected:
            raise ValueError(f"Rebuild the modified policy file {name}")
    for name, fingerprint in build["firmware_sources"].items():
        if digest(HERE / name) != fingerprint:
            raise ValueError(f"Rebuild the modified firmware file {name}")
    for name, fingerprint in build["platform_sources"].items():
        if digest(ROOT / name) != fingerprint:
            raise ValueError(f"Rebuild the modified platform file {name}")
    return {
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "demo_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", HERE.relative_to(ROOT)], cwd=ROOT
            )
        ),
        "qemu_binary": digest(binary),
        "policy_id": build["policy_id"],
        "build": build,
        "protocol": protocol,
        "runner": runner_sources(),
    }


def draw_cases(count, replay):
    if replay:
        cases = json.loads(replay.read_text())["cases"]
        seeds = [case["seed"] for case in cases]
        if len(set(seeds)) != count or len(seeds) != count:
            raise ValueError("Invalid draw")
    else:
        seeds = random.SystemRandom().sample(range(1_000_000, 1 << 30), count)
    drawn = [
        {
            "seed": seed,
            "gait": ("walk", "run")[i % 2],
            "course": asdict(course_for_seed(Track.field(seed), seed)),
        }
        for i, seed in enumerate(seeds)
    ]
    if replay and drawn != cases:
        raise ValueError("The course generator differs from the original draw")
    return drawn


def score(result):
    sensor = result["video"]
    timing = (
        not result["missed_deadlines"]
        and not result["tx_phase_overruns"]
        and sensor["latency_ms_p99"] <= CONFIG["vision"]["max_latency_ms"]
        and not sensor["dma_errors"]
        and not sensor["dma_drops"]
    )
    locomotion = result.get("running_pass", result["motion_pass"])
    return {
        "completed": bool(timing and locomotion and result["posture_pass"]),
        "success": bool(timing and result["success"]),
        "timing_pass": bool(timing),
        "motion_pass": result["motion_pass"],
        "posture_pass": result["posture_pass"],
        "gait_pass": result.get("gait_pass", result.get("running_pass")),
        "checks": result["motion_checks"],
        "distance_m": result["distance_m"],
        "peak_center_m": result["track"]["peak_center_m"],
        "simulation_s": result["simulation_s"],
        "control_us_p99": result["control_us_p99"],
        "missed_deadlines": result["missed_deadlines"],
        "tx_phase_overruns": result["tx_phase_overruns"],
        "vision": result["vision_metrics"],
        "camera": sensor,
    }


def challenge(out, qemu=None, replay=None):
    binary = (qemu or WORK / "build-qemu/qemu-system-aarch64").resolve()
    frozen = identity(binary)
    protocol = CONFIG["vision"]
    out.mkdir(parents=True, exist_ok=False)
    stamp = datetime.now(UTC).isoformat()
    write_json(
        out / "frozen.json",
        {
            **frozen,
            "frozen_utc": stamp,
            "vision": protocol,
            "camera": "assist",
            "terrain": "field",
            "walk": criteria(CONFIG["task"], "track_walk"),
            "run": criteria(CONFIG["task"], "track_run"),
            "running": CONFIG["running"],
            "completion_requires": [
                "motion_pass",
                "posture_pass",
                "timing_pass",
                "running_pass if running",
            ],
            "success_requires": ["completed", "gait_pass if walking"],
        },
    )
    cases = draw_cases(protocol["final_trials"], replay)
    write_json(
        out / "draw.json",
        {
            "frozen": digest(out / "frozen.json"),
            "drawn_utc": datetime.now(UTC).isoformat(),
            "replay": digest(replay) if replay else None,
            "cases": cases,
        },
    )
    rows = []
    with (out / "trials.jsonl").open("x") as log:
        for number, case in enumerate(cases, 1):
            seed, gait = case["seed"], case["gait"]
            directory = out / f"{number:02d}-{gait}-{seed}"
            row = {"number": number, "seed": seed, "gait": gait, "directory": directory.name}
            if identity(binary) != frozen:
                raise RuntimeError("Frozen sources or binaries changed")
            try:
                trial(
                    directory,
                    "qemu",
                    seed,
                    qemu=qemu,
                    terrain=Track.field(seed),
                    gait=gait,
                    camera="assist",
                )
                result = audit(directory, physics=True)
                if (
                    any(result[k] != v for k, v in frozen.items())
                    or result["terrain"] != case["course"]
                ):
                    raise RuntimeError("Trial differs from the draw")
                row.update(score(result), record=digest(directory / "result.json"))
            except (
                AssertionError,
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                row.update(completed=False, success=False, error=repr(error))
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    count = sum(r["completed"] for r in rows)
    success = sum(r["success"] for r in rows)
    summary = {
        "git": frozen["git"],
        "policy_id": frozen["policy_id"],
        "elf": frozen["build"]["elf"],
        "draw": digest(out / "draw.json"),
        "results": digest(out / "trials.jsonl"),
        "total": len(rows),
        "completed": count,
        "success": success,
        "completion_accepted": count >= protocol["minimum_completions"],
        "accepted": success >= protocol["minimum_completions"],
        "errors": sum("error" in r for r in rows),
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Freeze one firmware and run ten independent trials"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qemu", type=Path, default=os.getenv("WALK_QEMU"))
    parser.add_argument("--draw", type=Path)
    args = parser.parse_args()
    summary = challenge(args.out.resolve(), args.qemu, args.draw)
    print(json.dumps(summary, indent=2))
    if summary["errors"] or not summary["completion_accepted"]:
        raise SystemExit(1)
