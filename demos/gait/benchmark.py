import argparse
import json
import os
import platform
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from build import CONFIG, WORK, digest, reference_path
from communication.bridge import ENGINES, PERIOD_NS, Board
from run import write_json
from simulation.camera import FIELDS, HEIGHT, WIDTH
from timing import compile_probe, plugin_argument


def distribution(values):
    if not len(values):
        return None
    return dict(
        zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist())
    )


class Recording:
    def __init__(self, folder, limit):
        result = json.loads((folder / "result.json").read_text())
        build = json.loads((WORK / "build.json").read_text())
        self.elf = WORK / "firmware/zephyr/zephyr.elf"
        self.mode, self.camera = result["mode"], result["camera"]
        if result["backend"] != "qemu" or self.camera == "off":
            raise ValueError("Use a QEMU recording with the head camera enabled")
        if build["policy_id"] != result["policy_id"] or build["elf"] != digest(self.elf):
            raise ValueError("Rebuild the recorded policy before benchmarking")
        if digest(WORK / "transport.so") != build["binaries"]["transport.so"]:
            raise ValueError("The transport library has changed")
        self.frames = reference_path(self.mode).stat().st_size // (70 * 4)
        self.policy_id = build["policy_id"]
        for name in ("trace.npz", "camera.npz"):
            if digest(folder / name) != result["evidence"][name]:
                raise ValueError(f"Recording mismatch in {name}")
        with np.load(folder / "trace.npz") as archive:
            self.times = archive["sample_ns"][:limit]
            self.rx = archive["report"][:limit]
            self.tx = archive["can_tx"][:limit]
            self.input = archive["input"][:limit]
            self.camera_log = archive["camera"][:limit]
            self.known = {int(frame[0]): frame[:10] for frame in archive["camera"] if frame[0]}
        self.n = len(self.times)
        with np.load(folder / "camera.npz") as archive:
            self.rgb = archive["rgb"]
            self.exposure = archive["exposure"]
            self.delivery = archive["delivery"]
        if self.rgb.shape != (len(self.exposure), HEIGHT, WIDTH, 3):
            raise ValueError("Unexpected recorded RGB shape")
        self.schedule = {
            int(tick): i for i, tick in enumerate(self.delivery) if 0 <= tick < self.n
        }
        if not self.schedule or len(self.schedule) != np.count_nonzero(
            (self.delivery >= 0) & (self.delivery < self.n)
        ):
            raise ValueError("Expected distinct camera delivery ticks")
        self.description = {
            "seed": result["seed"],
            "recording": digest(folder / "result.json"),
            "policy": self.policy_id,
            "elf": build["elf"],
            "same_elf_as_recording": result["build"]["elf"] == build["elf"],
            "mode": self.mode,
            "camera": self.camera,
            "samples": self.n,
            "frames_delivered": len(self.schedule),
            "camera_hz": result.get("camera_hz", 25),
            "recorded_virtual_ns": int(
                result["clocks"]["virtual_stop_ns"] - result["clocks"]["virtual_start_ns"]
            ),
        }


def summarize(trace, source, start, stop):
    log = trace["camera"]
    indices = np.flatnonzero(np.diff(log[:, 0], prepend=0) > 0)
    if not len(indices):
        raise ValueError("No camera frames consumed")
    sequences = log[indices, 0] - 1
    exposure = source.exposure[sequences]
    delivery = source.delivery[sequences]
    if np.any(delivery < 0) or np.any(delivery > indices) or np.any(np.diff(sequences) <= 0):
        raise ValueError("Invalid camera sequence or exposure order")
    np.testing.assert_array_equal(log[indices, 1], source.times[exposure] // 1000)
    for tick in indices:
        expected = source.known.get(int(log[tick, 0]))
        if expected is not None:
            np.testing.assert_array_equal(log[tick, :10], expected)
    np.testing.assert_array_equal(trace["input"].view("<u4"), source.input.view("<u4"))
    np.testing.assert_array_equal(log[:, 15], 0)
    np.testing.assert_array_equal(log[indices, 12], 1)
    virtual = trace["clock_ns"]
    reply = trace["response_ns"]
    boundaries = np.r_[0, virtual[:-1]]
    wall = trace["host_ns"]
    offset = virtual % PERIOD_NS
    seconds = (stop - start) * 1e-9
    valid = log[:, 0] > 0
    age = trace["input"].view("<u4")[valid, 77].astype(np.int64) - log[valid, 1]
    return {
        "wall_s": seconds,
        "virtual_s": float(virtual[-1]) * 1e-9,
        "ticks_per_wall_s": source.n / seconds,
        "frames_per_wall_s": len(indices) / seconds,
        "replay_duration_s": source.n * PERIOD_NS * 1e-9,
        "camera_frames": len(indices),
        "control_cpu": np.unique(log[:, 15]).tolist(),
        "vision_cpu": np.unique(log[indices, 12]).tolist(),
        "dma_errors": int(log[:, 14].max()),
        "dma_drops": int(log[:, 13].max()),
        "vision_late_ticks": int(np.count_nonzero(indices > delivery + 1)),
        "actuation_differences": int(
            np.count_nonzero(np.any(trace["can_tx"] != source.tx, axis=(1, 2)))
        ),
        "different_visual_samples": int(np.count_nonzero(log[:, 0] != source.camera_log[:, 0])),
        "tx_overruns": int(np.count_nonzero(reply > CONFIG["gateway"]["tx_phase_us"] * 1000)),
        "missed_periods": int(virtual[-1] // PERIOD_NS - source.n),
        "control_over_4ms": int(np.count_nonzero(reply > PERIOD_NS)),
        "control_response_virtual_us": distribution(reply / 1e3),
        "boundary_lateness_virtual_us": distribution(offset / 1e3),
        "camera_age_input_ms": distribution(age / 1e3),
        "exposure_to_control_virtual_ms": distribution(
            (boundaries[indices] - boundaries[exposure]) / 1e6
        ),
        "exposure_to_control_host_ms": distribution((wall[indices] - wall[exposure]) / 1e6),
        "delivery_to_control_host_ms": distribution((wall[indices] - wall[delivery]) / 1e6),
        "vision_guest_us": distribution(log[indices, 11]),
    }


def replay(source, binary, engine, folder, plugin=None):
    folder.mkdir(parents=True, exist_ok=False)
    trace = {
        "input": np.zeros_like(source.input),
        "can_tx": np.empty_like(source.tx),
        "camera": np.zeros((source.n, len(FIELDS)), "<i4"),
        "host_ns": np.empty(source.n, np.int64),
        "clock_ns": np.empty(source.n, np.int64),
        "control_us": np.empty(source.n),
        "guest_cycles": np.empty(source.n, np.uint64),
        "response_ns": np.empty(source.n, np.int64),
    }
    events = folder / "events.csv"
    probe = plugin_argument(plugin, source.elf, events) if plugin else None
    with ExitStack() as stack:
        board = Board(
            stack,
            WORK,
            folder,
            binary,
            source.frames,
            source.policy_id,
            source.mode,
            source.camera,
            engine=engine,
            probe=probe,
        )
        start = time.monotonic_ns()
        for i, rx in enumerate(source.rx):
            trace["host_ns"][i] = time.monotonic_ns()
            j = source.schedule.get(i)
            if j is not None:
                stamp = int(source.times[source.exposure[j]] // 1000)
                board.publish_frame(j + 1, stamp, source.rgb[j])
            us, cycles, delay = board.exchange(i, rx, trace["can_tx"][i], trace["input"][i])
            trace["clock_ns"][i] = board.elapsed_ns
            trace["control_us"][i] = us
            trace["guest_cycles"][i] = cycles
            trace["response_ns"][i] = delay
            board.camera_report(trace["camera"][i], trace["camera"][i - 1, 0], source.rgb)
        stop = time.monotonic_ns()
        board.finish(source.n)
    np.savez_compressed(folder / "timing.npz", **trace)
    result = {"engine": engine, "clocks": board.clocks, **summarize(trace, source, start, stop)}
    if plugin:
        from timing import analyze

        result["profile"] = analyze(events, source, trace)
    write_json(folder / "metrics.json", result)
    return result


def benchmark(path, out, binary, engines, repeats, limit, profile):
    source = Recording(path, limit)
    out.mkdir(parents=True, exist_ok=False)
    lib = compile_probe(WORK, out) if profile else None
    metadata = {
        **source.description,
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "qemu": digest(binary),
        "engines": engines,
        "repeats": repeats,
        "profile": profile,
    }
    write_json(out / "setup.json", metadata)
    entries = []
    with (out / "results.jsonl").open("x") as log:
        for i in range(repeats):
            for engine in engines if i % 2 == 0 else reversed(engines):
                folder = out / f"{i + 1:02d}-{engine}"
                try:
                    result = replay(source, binary, engine, folder, lib)
                    print(
                        folder.name,
                        round(result["wall_s"], 3),
                        result["camera_frames"],
                        result["tx_overruns"],
                        result["missed_periods"],
                        flush=True,
                    )
                except (OSError, ValueError, RuntimeError, AssertionError) as exc:
                    result = {"engine": engine, "error": str(exc)}
                    write_json(folder / "failure.json", result)
                    print(folder.name, result, flush=True)
                entries.append({"trial": i + 1, **result})
                print(json.dumps(entries[-1], allow_nan=False), file=log, flush=True)
    errors = sum("error" in item for item in entries)
    medians = {}
    for engine in engines:
        successful = [r for r in entries if r["engine"] == engine and "error" not in r]
        if successful:
            medians[engine] = float(np.median([r["wall_s"] for r in successful]))
    print("Median replay seconds", json.dumps(medians))
    write_json(
        out / "summary.json",
        {**metadata, "errors": errors, "median_wall_s": medians, "trials": entries},
    )
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay captured sensor inputs in AX650 QEMU")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--qemu",
        type=Path,
        default=os.getenv("WALK_QEMU", WORK / "build-qemu/qemu-system-aarch64"),
    )
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["icount", "mttcg"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or (args.ticks is not None and args.ticks < 1):
        parser.error("Use a positive number of ticks and repetitions")
    if len(set(args.engines)) != len(args.engines):
        parser.error("Use --repeats to run multiple trials of an engine")
    raise SystemExit(
        bool(
            benchmark(
                args.recording.resolve(),
                args.out.resolve(),
                args.qemu.resolve(),
                args.engines,
                args.repeats,
                args.ticks,
                args.profile,
            )
        )
    )
