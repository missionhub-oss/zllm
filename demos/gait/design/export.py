import argparse
from pathlib import Path

import numpy as np

AXES = [
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("hip_roll", "hip_yaw", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
] + ["left_shoulder", "right_shoulder"]
FIELDS = [f"{unit}_{axis}" for unit in ("rad", "Nm") for axis in AXES]
FIELDS.extend(["left_load", "pitch_rad", "roll_rad", "yaw_rad"])
STAGES = ("level", "uphill", "downhill", "start", "stop")


def samples(path, transition, count=None):
    with np.load(path) as data:
        if np.max(np.abs(data["residual"])) > 0.001:
            raise ValueError(f"Unbalanced motion in {path}")
        w = data["u"]
        q = data["q"] if transition else data["full"]
        torque = data["tau"] if transition else data["effort"][6:]
        n = w.shape[1]
        if n != (count or (40 if transition else 25)):
            raise ValueError(f"Unexpected sample count in {path}")
        left = w[2] / (w[2] + w[8])
        return np.column_stack((q[6:20, :n].T, torque.T, left, q[4, :n], q[3, :n], q[5, :n]))


def export(paths, out):
    segments = [samples(p, i >= 3) for i, p in enumerate(paths)]
    write_table(STAGES, segments, out)


def write_table(stages, segments, out):
    with out.open("w", encoding="ascii") as stream:
        print("stage,knot," + ",".join(FIELDS), file=stream)
        for label, values in zip(stages, segments, strict=True):
            for index, row in enumerate(values):
                print(label, index, *map(repr, row.tolist()), sep=",", file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export physical gait knots")
    for name in STAGES:
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export([getattr(args, name) for name in STAGES], args.out)
