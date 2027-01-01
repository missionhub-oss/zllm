import argparse
import json
import os
from pathlib import Path
from statistics import median

from batch import batch
from build import CONFIG, digest
from run import write_json
from simulation.track import Track


def read_trials(folder):
    summary = json.loads((folder / "summary.json").read_text())
    records = {}
    for line in (folder / "trials.jsonl").read_text().splitlines():
        trial = json.loads(line)
        seed = trial["seed"]
        if seed in records:
            raise ValueError(f"Repeated seed {seed} in {folder}")
        if "error" in trial:
            raise ValueError(f"Unverified trial {folder}/{seed}: {trial['error']}")
        path = folder / str(seed) / "result.json"
        if digest(path) != trial["record"]:
            raise ValueError(f"Trial changed at {path}")
        records[seed] = json.loads(path.read_text())
    if sorted(records) != sorted(summary["seeds"]):
        raise ValueError(f"Missing trial in {folder}")
    return records


def summarize(records):
    group = list(records.values())
    cameras = [r["video"] for r in group]
    limit = CONFIG["vision"]["max_latency_ms"]
    return {
        "trials": len(group),
        "motion_pass": sum(r["motion_pass"] for r in group),
        "posture_pass": sum(r["posture_pass"] for r in group),
        "success": sum(r["success"] for r in group),
        "failed_motion_seeds": sorted(r["seed"] for r in group if not r["motion_pass"]),
        "median_peak_center_m": median(r["track"]["peak_center_m"] for r in group),
        "median_mean_center_m": median(r["track"]["mean_center_m"] for r in group),
        "missed_deadlines": sum(r["missed_deadlines"] for r in group),
        "tx_phase_overruns": sum(r["tx_phase_overruns"] for r in group),
        "control_us_p99_max": max(r["control_us_p99"] for r in group),
        "images": sum(c["processed"] for c in cameras),
        "sensor_losses": sum(c["sensor_losses"] for c in cameras),
        "dma_errors": sum(c["dma_errors"] for c in cameras),
        "dma_drops": sum(c["dma_drops"] for c in cameras),
        "compute_us_max": max(c["compute_us_max"] for c in cameras),
        "latency_ms_p99_max": max(c["latency_ms_p99"] for c in cameras),
        "latency_pass": all(c["latency_ms_p99"] <= limit for c in cameras),
        "both_bars_seen": sum(
            all(r["vision_metrics"]["bar_frames_per_obstacle"]) for r in group
        ),
        "unmatched_bar_frames": sum(r["vision_metrics"]["unmatched_bar_frames"] for r in group),
    }


def compare(folder):
    baseline, assisted = (read_trials(folder / name) for name in ("monitor", "assist"))
    if baseline.keys() != assisted.keys():
        raise ValueError("Camera groups use different seeds")
    passed, lost = [], []
    for seed, a in baseline.items():
        b = assisted[seed]
        same = (
            "git",
            "policy_id",
            "mode",
            "settings",
            "terrain",
            "qemu_binary",
            "camera_seed",
            "protocol",
            "runner",
            "build",
            "plant",
        )
        if (
            any(a[k] != b[k] for k in same)
            or a["evidence"]["scene.xml"] != b["evidence"]["scene.xml"]
            or (a["camera"], b["camera"]) != ("monitor", "assist")
        ):
            raise ValueError(f"Different configuration for seed {seed}")
        if a["motion_pass"] != b["motion_pass"]:
            (passed if b["motion_pass"] else lost).append(seed)
    return {
        "monitor": summarize(baseline),
        "assist": summarize(assisted),
        "recovered": sorted(passed),
        "regressed": sorted(lost),
        "smaller_peak_center": sum(
            assisted[s]["track"]["peak_center_m"] < baseline[s]["track"]["peak_center_m"]
            for s in baseline
        ),
    }


def paired(out, suite, jobs, qemu):
    out.mkdir(parents=True, exist_ok=False)
    identity = None
    report = {}
    for gait in ("walk", "run"):
        for camera in ("monitor", "assist"):
            result = batch(
                out / gait / camera, suite, jobs, qemu, Track.field(0), gait, camera=camera
            )
            current = {
                key: result[key]
                for key in ("git", "policy_id", "elf", "protocol", "qemu", "seeds")
            }
            if identity and identity != current:
                raise ValueError("Firmware or experiment changed between groups")
            identity = current
            if result["errors"]:
                raise RuntimeError(f"Inspect {out / gait / camera / 'trials.jsonl'}")
        report[gait] = compare(out / gait)
        write_json(out / "comparison.json", {**identity, **report})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare camera feedback on paired trails")
    parser.add_argument("suite", choices=("development", "validation", "test"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--qemu", type=Path, default=os.getenv("WALK_QEMU"))
    args = parser.parse_args()
    data = paired(args.out.resolve(), args.suite, args.jobs, args.qemu)
    print(json.dumps(data, indent=2))
