import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from build import CONFIG, HERE, ROOT, WORK, digest
from run import trial, write_json
from terrain import FLAT, Terrain, add_arguments, from_args, mixed_course
from verify import audit


def run_one(out, seed, frozen, qemu):
    try:
        course = frozen["courses"][str(seed)]
        trial(out, "qemu", seed, qemu=qemu, terrain=Terrain(**course))
        data = audit(out)
        if (
            data["policy_id"] != frozen["policy_id"]
            or data["git"] != frozen["git"]
            or data["build"]["elf"] != frozen["elf"]
            or data["qemu_binary"] != frozen["qemu"]
            or data["protocol"] != frozen["protocol"]
            or data["runner"] != frozen["runner"]
            or data["gait_reference"] != frozen["gait_reference"]
            or data["gait_limits"] != frozen["gait_limits"]
            or data["terrain"] != course
        ):
            raise RuntimeError("Build or setup changed within a frozen batch")
        return {
            key: data[key]
            for key in (
                "seed",
                "terrain",
                "distance_m",
                "peak_lateral_m",
                "simulation_s",
                "gait_score",
                "standing_knee_deg",
                "support_knee_deg",
                "support_hip_deg",
                "motion_pass",
                "posture_pass",
                "gait_pass",
                "gait_cycle_pass_ratio",
                "energy_j",
                "missed_deadlines",
                "wall_s",
                "success",
            )
        } | {"record": digest(out / "result.json")}
    except (
        AssertionError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        out.mkdir(parents=True, exist_ok=True)
        failure = {"seed": seed, "success": False, "error": repr(error)}
        write_json(out / "failure.json", failure)
        return failure


def batch(out, suite, jobs, qemu, terrain=FLAT):
    protocol = CONFIG["evaluation"]
    seeds = (
        list(
            range(
                protocol["first_test_seed"],
                protocol["first_test_seed"] + protocol["test_count"],
            )
        )
        if suite == "test"
        else protocol[suite]
    )
    out.mkdir(parents=True, exist_ok=False)
    build = json.loads((WORK / "build.json").read_text())
    binary = (qemu or WORK / "build-qemu/qemu-system-aarch64").resolve()
    if not binary.is_file() or build.get("elf") != digest(WORK / "firmware/zephyr/zephyr.elf"):
        raise ValueError("Build QEMU and the Zephyr firmware first")
    frozen = {
        "suite": suite,
        "seeds": seeds,
        "courses": {str(seed): asdict(terrain or mixed_course(seed)) for seed in seeds},
        "policy_id": build["policy_id"],
        "elf": build["elf"],
        "qemu": digest(binary),
        "task": CONFIG["task"],
        "protocol": digest(HERE / "experiment.toml"),
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "runner": {file.name: digest(file) for file in sorted(HERE.glob("*.py"))},
        "gait_reference": digest(HERE / "reference/reference_gait.npz"),
        "gait_limits": digest(HERE / "reference/reference_summary.json"),
    }
    write_json(out / "frozen.json", frozen)
    start = time.monotonic()
    reports = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(run_one, out / str(seed), seed, frozen, qemu) for seed in seeds]
        with (out / "trials.jsonl").open("x") as log:
            for pending_trial in as_completed(pending):
                record = pending_trial.result()
                reports.append(record)
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
    counts = {
        field: sum(r.get(field, False) for r in reports)
        for field in ("motion_pass", "posture_pass", "gait_pass", "success")
    }
    counts["errors"] = sum("error" in r for r in reports)
    result = {**frozen, **counts, "trials": len(reports), "wall_s": time.monotonic() - start}
    if suite == "test":
        result["motion_accepted"] = (
            counts["motion_pass"] >= protocol["minimum_success"] and not counts["errors"]
        )
        result["accepted"] = (
            counts["success"] >= protocol["minimum_success"] and not counts["errors"]
        )
    write_json(out / "summary.json", result)
    print(json.dumps(counts))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run independent AX650 trials with one frozen policy"
    )
    parser.add_argument("suite", choices=("development", "validation", "test"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--qemu", type=Path, default=os.getenv("WALK_QEMU"))
    add_arguments(parser, batch=True)
    args = parser.parse_args()
    summary = batch(args.out.resolve(), args.suite, args.jobs, args.qemu, from_args(args))
    if summary["errors"] or not summary.get("accepted", True):
        raise SystemExit(1)
