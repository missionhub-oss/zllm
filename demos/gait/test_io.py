import argparse
import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from build import WORK, reference_path
from communication.bridge import HEADER, Board
from simulation.camera import FIELDS
from simulation.sensors import PORT_FRAMES


def exercise_camera(run, folder, qemu, build, frames, mode):
    folder.mkdir(parents=True)
    with np.load(run / "trace.npz") as trace, np.load(run / "camera.npz") as video:
        reports = trace["report"][:70]
        times = trace["sample_ns"][:70] // 1000
        # Feed the same seven exposure instants at either acquisition rate.
        exposure = video["exposure"]
        slots = np.searchsorted(exposure, np.arange(0, 70, 10))
        if slots[-1] >= len(exposure):
            raise ValueError("Record at least 280 ms of video first")
        pixels = video["rgb"][slots]
        exposure = exposure[slots]
    if len(pixels) != 7 or len(reports) != 70:
        raise ValueError("Record at least 280 ms of video first")
    command = np.empty((PORT_FRAMES, 3), np.uint32)
    observed = np.zeros(81, np.float32)
    logs = np.zeros((len(reports), len(FIELDS)), "<i4")
    with ExitStack() as stack:
        board = Board(
            stack, WORK, folder, qemu.resolve(), frames, build["policy_id"], mode, "assist"
        )
        for tick, packet in enumerate(reports):
            if tick in (2, 12, 22, 32, 62):
                i = tick // 10
                sequence = 3 if tick == 32 else i + 1
                rgb = pixels[i, :-1] if tick == 12 else pixels[i]
                board.publish_frame(sequence, int(times[exposure[i]]), rgb)
            board.exchange(tick, packet, command, observed)
            board.camera_report(logs[tick], logs[tick - 1, 0], pixels)
        board.finish(len(reports))
    np.testing.assert_array_equal(logs[3:13, 0], 1)
    np.testing.assert_array_equal(logs[13:23, 0], 0)
    np.testing.assert_array_equal(logs[23:63, 0], 3)
    np.testing.assert_array_equal(logs[23:63, 19], logs[23, 19])
    np.testing.assert_array_equal(logs[63:, 0], 7)
    np.testing.assert_array_equal(logs[13:, 14], 1)
    np.testing.assert_array_equal(logs[[3, 13, 23, 63], 18], [0, 1, 0, 1])
    np.testing.assert_array_equal(logs[3:, 12], 1)
    np.testing.assert_array_equal(logs[:, 15], 0)
    print("Camera rejected a short frame, ignored a duplicate and resumed DMA")


def exercise(run, out, qemu):
    with np.load(run / "trace.npz") as trace:
        captured = trace["report"][:12]
    build = json.loads((WORK / "build.json").read_text())
    result = json.loads((run / "result.json").read_text())
    if result["policy_id"] != build["policy_id"]:
        raise RuntimeError("Select a recording of the current policy")
    mode = result.get("mode", "walk")
    frames = reference_path(mode).stat().st_size // (70 * 4)
    if result.get("camera", "off") != "off":
        exercise_camera(run, out / "camera", qemu, build, frames, mode)
    faults = ["imu_frozen", "can_dropped"]
    if build.get("range_enabled"):
        faults.append("range_frozen")
    for fault in faults:
        folder = out / fault
        folder.mkdir(parents=True)
        with ExitStack() as stack:
            board = Board(stack, WORK, folder, qemu.resolve(), frames, build["policy_id"], mode)
            command = np.empty((PORT_FRAMES, 3), np.uint32)
            observation = np.zeros(81, np.float32)
            for i, sample in enumerate(captured):
                report = sample.copy()
                if fault == "imu_frozen" and i > 2:
                    report[:12] = captured[2, :12]
                if fault == "range_frozen":
                    report[13:16] = captured[0, 13:16]
                if fault == "can_dropped" and i == 3:
                    report = report[:-3]
                expected = (
                    len(report) != len(sample)
                    or report[12] - report[11] > 15000
                    or report[12] - report[15] > 30000
                )
                try:
                    board.exchange(i, report, command, observation)
                except RuntimeError:
                    _, status, request, reply, *_ = HEADER.unpack_from(board.mapping)
                    sent = struct.unpack_from(
                        "<I", board.mapping, board.port - board.pointer + 4
                    )[0]
                    if not expected or (status, request, reply, sent) != (4, i + 1, i, 0):
                        raise
                    print(f"{fault} rejected at cycle {request}, no actuator commands")
                    break
                if expected:
                    raise AssertionError("Invalid sample was accepted")
            else:
                raise AssertionError("No fault was observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exercise sensor timeouts and CAN loss in AX650 QEMU"
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--qemu",
        type=Path,
        default=os.getenv("WALK_QEMU", WORK / "build-qemu/qemu-system-aarch64"),
    )
    args = parser.parse_args()
    exercise(args.run, args.out, args.qemu)
