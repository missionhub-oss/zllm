import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from elftools.elf.elffile import ELFFile


def compile_probe(work, out):
    source = Path(__file__).with_name("probe.c")
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "glib-2.0"], text=True)
    command = ["cc", "-O2", "-shared", "-fPIC", "-fvisibility=hidden", "-Wall"]
    if sys.platform == "darwin":
        command += ["-Wl,-undefined,dynamic_lookup"]
    header = work / "src/qemu/include/plugins"
    lib = out / "gait-profile.so"
    subprocess.run([*command, "-I", header, source, *shlex.split(flags), "-o", lib], check=True)
    return lib


def addresses(elf):
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        if image.get_machine_arch() != "AArch64" or not image.little_endian:
            raise ValueError("Expected a little endian AArch64 ELF")
        syms = image.get_section_by_name(".symtab")
        markers = []
        for name in ("hw_control", "hw_see", "frame_isr", "perception_sample", "sample_isr"):
            (symbol,) = syms.get_symbol_by_name(name)
            addr = symbol["st_value"]
            markers.append(addr)
            if name in ("hw_control", "hw_see"):
                section = image.get_section(symbol["st_shndx"])
                base = addr - section["sh_addr"]
                code = section.data()[base : base + symbol["st_size"]]
                # The firmware has a single AArch64 RET in each timed routine.
                offsets = [
                    i for i in range(0, len(code), 4) if code[i : i + 4] == b"\xc0\x03\x5f\xd6"
                ]
                if len(offsets) != 1:
                    raise ValueError(f"Expected one return instruction in {name}")
                markers.append(addr + offsets[0])
        return markers


def plugin_argument(lib, elf, path):
    if "," in str(lib) + str(path):
        raise ValueError("QEMU plugin paths cannot contain commas")
    return ",".join([str(lib), "out=" + str(path), *(f"pc={v:#x}" for v in addresses(elf))])


def analyze(path, source, trace):
    events = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)

    def marker(code, expected_cpu):
        rows = events[events[:, 3] == code]
        if expected_cpu is not None:
            np.testing.assert_array_equal(rows[:, 1], expected_cpu)
        return np.sort(rows[:, 0])

    def timing(ns):
        return dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(ns / 1e3, [50, 95, 99, 100]).tolist(),
            )
        )

    def thread(code):
        (tid,) = np.unique(events[events[:, 3] == code, 2])
        return int(tid)

    motor_start, motor_end = marker(0, 0), marker(1, 0)
    image_start, image_end = marker(2, 1), marker(3, 1)
    irq, sample = marker(4, None), marker(5, 0)
    if len(motor_start) != source.n or len(motor_end) != source.n or len(sample) != source.n:
        raise ValueError("Missing control measurements")
    if not 0 < len(image_start) == len(image_end) == len(irq):
        raise ValueError("Incomplete image processing measurements")
    if (
        np.any(image_end <= image_start)
        or np.any(motor_end <= motor_start)
        or np.any(irq > image_start)
    ):
        raise ValueError("Unexpected event order")
    overlap = np.zeros_like(image_start)
    for i, (begin, end) in enumerate(zip(image_start, image_end)):
        first = np.searchsorted(motor_end, begin, side="right")
        last = np.searchsorted(motor_start, end)
        overlap[i] = (
            np.minimum(motor_end[first:last], end) - np.maximum(motor_start[first:last], begin)
        ).sum()
    changed = np.flatnonzero(np.diff(trace["camera"][:, 0], prepend=0) > 0)
    seq = trace["camera"][changed, 0] - 1
    before = trace["host_ns"]
    offsets = sample[changed] - before[source.exposure[seq]]
    if np.any(offsets < 0) or np.any(sample < before):
        raise ValueError("Profiler clock does not match the host clock")
    workers = [thread(0), thread(2)]
    return {
        "host_threads": workers,
        "distinct_threads": workers[0] != workers[1],
        "vision_calls": len(image_end),
        "control_calls": len(motor_end),
        "control_host_us": timing(motor_end - motor_start),
        "vision_host_us": timing(image_end - image_start),
        "irq_to_vision_host_us": timing(image_start - irq),
        "sample_to_control_host_us": timing(sample - before),
        "exposure_to_sample_host_us": timing(offsets),
        "delivery_to_sample_host_us": timing(sample[changed] - before[source.delivery[seq]]),
        "overlapping_calls": int(np.count_nonzero(overlap)),
        "overlap_us": float(overlap.sum() / 1000),
        "vision_overlap_fraction": float(overlap.sum() / (image_end - image_start).sum()),
    }
