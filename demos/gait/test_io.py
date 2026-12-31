import argparse
import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from bridge import HEADER, Board
from build import WORK, reference_path
from sensors import PORT_FRAMES


def exercise(run, out, qemu):
    with np.load(run / "trace.npz") as trace:
        captured = trace["report"][:12]
    build = json.loads((WORK / "build.json").read_text())
    result = json.loads((run / "result.json").read_text())
    if result["policy_id"] != build["policy_id"]:
        raise RuntimeError("Select a recording of the current policy")
    mode = result.get("mode", "walk")
    frames = reference_path(mode).stat().st_size // (70 * 4)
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
