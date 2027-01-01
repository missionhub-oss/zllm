import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from build import CONFIG, HERE, ROOT, WORK, digest
from evaluate import criteria
from run import camera_options, course_for_seed, trial, write_json
from terrain import FLAT, add_arguments, from_args, load_course, mixed_course
from verify import audit


def run_one(out, seed, frozen, qemu):
    try:
        course = frozen["courses"][str(seed)]
        trial(
            out,
            "qemu",
            seed,
            qemu=qemu,
            terrain=load_course(course),
            gait=frozen["gait"],
            tx_phase_us=frozen["tx_phase_us"],
            camera=frozen["camera"],
            impair_camera=frozen["impair_camera"],
        )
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
            or data["mode"] != frozen["mode"]
            or data["settings"]["tx_phase_us"] != frozen["tx_phase_us"]
            or data["camera"] != frozen["camera"]
            or data["camera_seed"] != (seed if frozen["impair_camera"] else None)
        ):
            raise RuntimeError("Build or setup changed within a frozen batch")
        return {
            key: data[key]
            for key in (
                "seed",
                "terrain",
                "mode",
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
                "tx_phase_overruns",
                "wall_s",
                "success",
                "flight_count",
                "median_flight_ms",
                "mean_speed_m_s",
                "running_pass",
                "video",
                "vision_metrics",
                "motion_checks",
                "control_us_p99",
            )
            if key in data
        } | {
            "record": digest(out / "result.json"),
            "peak_center_m": data.get("track", {}).get("peak_center_m"),
            "mean_center_m": data.get("track", {}).get("mean_center_m"),
        }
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


def batch(
    out,
    suite,
    jobs,
    qemu,
    terrain=FLAT,
    gait="walk",
    tx_phase_us=None,
    camera=None,
    impair_camera=False,
):
    protocol = CONFIG["evaluation"]
    long_route = terrain and terrain.kind == "track"
    first = CONFIG["track"]["first_test_seed"] if long_route else protocol["first_test_seed"]
    if getattr(terrain, "variation", None) is not None:
        first = CONFIG["vision"]["first_test_seed"]
    seeds = (
        list(range(first, first + protocol["test_count"]))
        if suite == "test"
        else protocol[suite]
    )
    out.mkdir(parents=True, exist_ok=False)
    build = json.loads((WORK / "build.json").read_text())
    camera, impair_camera = camera_options(terrain, build, camera, impair_camera)
    binary = (qemu or WORK / "build-qemu/qemu-system-aarch64").resolve()
    if not binary.is_file() or build.get("elf") != digest(WORK / "firmware/zephyr/zephyr.elf"):
        raise ValueError("Build QEMU and the Zephyr firmware first")
    mode = "track_" + gait if long_route else gait
    frozen = {
        "suite": suite,
        "gait": gait,
        "camera": camera,
        "impair_camera": impair_camera,
        "tx_phase_us": CONFIG["gateway"]["tx_phase_us"] if tx_phase_us is None else tx_phase_us,
        "mode": mode,
        "seeds": seeds,
        "courses": {
            str(seed): asdict(course_for_seed(terrain or mixed_course(seed), seed))
            for seed in seeds
        },
        "policy_id": build["policy_id"],
        "elf": build["elf"],
        "qemu": digest(binary),
        "task": criteria(CONFIG["task"], mode),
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
        for field in (
            "motion_pass",
            "posture_pass",
            "gait_pass" if gait == "walk" else "running_pass",
            "success",
        )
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
    summary = batch(
        args.out.resolve(),
        args.suite,
        args.jobs,
        args.qemu,
        from_args(args),
        args.gait,
        args.tx_phase_us,
        args.camera,
        args.impair_camera,
    )
    if summary["errors"] or not summary.get("accepted", True):
        raise SystemExit(1)
