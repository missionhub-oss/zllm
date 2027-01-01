import argparse
import json
import mmap
import os
import select
import struct
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build import CONFIG, HERE, WORK, digest
from communication.bridge import ENGINES
from run import write_json
from simulation.camera import HEIGHT, WIDTH

OFFSET = 0x20000000
LAYOUT = np.dtype(
    [
        ("sequence", "<u4"),
        ("input", "<f4", 81),
        ("pixels", "u1", (HEIGHT, WIDTH, 3)),
        ("result", "<i4", 10),
    ]
)


def capture(recording):
    info = json.loads((recording / "result.json").read_text())
    for name in ("camera.npz", "trace.npz"):
        if digest(recording / name) != info["evidence"][name]:
            raise ValueError(f"Recording mismatch in {name}")
    for name in ("walk.h", "vision.c", "vision.h"):
        if digest(HERE / "policy" / name) != info["build"]["sources"][name]:
            raise ValueError("Use the vision code from the recording")
    with np.load(recording / "trace.npz") as trace, np.load(recording / "camera.npz") as video:
        log = trace["camera"]
        changed = np.flatnonzero(np.diff(log[:, 0], prepend=0) > 0)
        if not 1 <= len(changed) <= 4096:
            raise ValueError("Expected 1 to 4096 images from an AX650 recording")
        seq = log[changed, 0]
        frames = np.zeros(len(seq), LAYOUT)
        frames["sequence"] = seq
        frames["input"] = trace["input"][video["exposure"][seq - 1]]
        frames["pixels"] = video["rgb"][seq - 1]
        return frames, log[changed, :10]


def measure(binary, elf, engine, frames, expected, repeats, folder):
    command = [
        str(binary),
        "-object",
        "memory-backend-file,id=dram,size=2G,mem-path=ram,share=on",
        "-machine",
        "ax650x-pyramid,memory-backend=dram",
        "-cpu",
        "cortex-a55",
        "-smp",
        "8",
        "-m",
        "2G",
        *ENGINES[engine],
        "-display",
        "none",
        "-nic",
        "none",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-no-reboot",
        "-kernel",
        str(elf),
    ]
    results = []
    with (
        TemporaryDirectory(dir=WORK) as tmp,
        (folder / f"{engine}.log").open("wb") as log,
        (Path(tmp) / "ram").open("w+b") as ram,
    ):
        ram.truncate(2 << 30)
        with mmap.mmap(ram.fileno(), frames.nbytes + 8, offset=OFFSET) as mapping:
            struct.pack_into("<II", mapping, 0, len(frames), repeats)
            mapping[8:] = memoryview(frames).cast("B")
            proc = subprocess.Popen(
                command,
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                bufsize=0,
                env={**os.environ, "TMPDIR": tmp},
            )
            try:
                start = None
                while True:
                    if not select.select([proc.stdout], [], [], 20)[0]:
                        raise TimeoutError(f"Vision benchmark timed out, see {log.name}")
                    line = proc.stdout.readline()
                    stamp = time.monotonic_ns()
                    log.write(line)
                    if not line or line.startswith(b"ERROR"):
                        raise RuntimeError(f"Vision benchmark failed, see {log.name}")
                    if line.startswith(b"BEGIN "):
                        workers = int(line.split()[1])
                        start = stamp
                    if line.startswith(b"END "):
                        if start is None or int(line.split()[1]) != workers:
                            raise RuntimeError("Unexpected batch boundary")
                        results.append((workers, (stamp - start) / 1e9))
                        start = None
                    if line.strip() == b"COMPLETE":
                        break
            finally:
                proc.terminate()
                try:
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
            actual = np.ndarray(len(frames), LAYOUT, buffer=mapping, offset=8)["result"].copy()
            np.testing.assert_array_equal(actual, expected)
    if len(results) != 2 + 4 * repeats or [item[0] for item in results[:2]] != [4, 0]:
        raise ValueError("Missing warmup or benchmark passes")
    summary = {}
    for n in (1, 2, 4, 0):
        times = [elapsed for workers, elapsed in results[2:] if workers == n]
        if len(times) != repeats:
            raise ValueError("Unexpected worker count")
        summary[str(n) if n else "split"] = {
            "wall_s": times,
            "fps": len(frames) / float(np.median(times)),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure saturated Zephyr vision throughput")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument(
        "--qemu",
        type=Path,
        default=os.getenv("WALK_QEMU", WORK / "build-qemu/qemu-system-aarch64"),
    )
    parser.add_argument("--zephyr-base", type=Path, default=os.getenv("ZEPHYR_BASE"))
    parser.add_argument("--elf", type=Path, help="Existing ELF for timing/vision")
    args = parser.parse_args()
    if args.repeats < 1 or (args.elf is None and not args.zephyr_base):
        parser.error("Set ZEPHYR_BASE or supply --elf and use a positive repetition count")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    if args.elf:
        elf = args.elf.resolve()
    else:
        subprocess.run(
            [
                "west",
                "build",
                "-b",
                CONFIG["zephyr"]["board"],
                "-s",
                HERE / "timing/vision",
                "-d",
                folder / "firmware",
            ],
            cwd=args.zephyr_base,
            env={**os.environ, "TMPDIR": str(folder)},
            check=True,
        )
        elf = folder / "firmware/zephyr/zephyr.elf"
    frames, expected = capture(args.recording)
    data = {
        "elf": digest(elf),
        "qemu": digest(args.qemu),
        "frames": len(frames),
        "repeats": args.repeats,
        "record": digest(args.recording / "result.json"),
    }
    for engine in ("icount", "mttcg"):
        data[engine] = measure(
            args.qemu.resolve(), elf, engine, frames, expected, args.repeats, folder
        )
        print(engine, {k: round(v["fps"]) for k, v in data[engine].items()}, flush=True)
    write_json(folder / "summary.json", data)
