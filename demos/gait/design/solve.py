import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build import HERE

from .dynamics import check_dynamics
from .export import STAGES, export
from .periodic import solve_cycle
from .transition import solve_transition

INITIAL = Path(__file__).with_name("initial.npz")


def solve_stage(stage, out):
    with np.load(INITIAL) as seed:
        if stage == "level":
            data = solve_cycle(seed, 0)
        else:
            with np.load(out / "level.npz") as level:
                if stage in ("uphill", "downhill"):
                    data = solve_cycle(level, 8 if stage == "uphill" else -8)
                else:
                    data = solve_transition(level, seed, stage == "start")
    residual = float(np.max(np.abs(data["residual"])))
    if not np.isfinite(residual) or residual > 0.001:
        raise ValueError(f"{stage} has an unresolved base force or moment")
    np.savez_compressed(out / f"{stage}.npz", **data)
    print(
        f"{stage}    objective {float(data['cost']):.6f}    residual {residual:.3g}", flush=True
    )


def generate(out, jobs):
    out.mkdir(parents=True, exist_ok=False)
    check_dynamics()
    solve_stage("level", out)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(solve_stage, stage, out) for stage in STAGES[1:]]
        for item in work:
            item.result()
    result = out / "stride.csv"
    export([out / f"{name}.npz" for name in STAGES], result)
    print("SHA256", hashlib.sha256(result.read_bytes()).hexdigest(), result)
    reference = HERE / "policy/stride.csv"
    if result.read_bytes() == reference.read_bytes():
        print("The generated and frozen tables are identical.")
    else:
        cols = range(2, 34)
        arrays = [
            np.loadtxt(p, delimiter=",", skiprows=1, usecols=cols) for p in (result, reference)
        ]
        print(
            "Different table. Maximum absolute difference", np.max(abs(arrays[0] - arrays[1]))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the walking profile with IPOPT")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    options = parser.parse_args()
    generate(options.out.resolve(), options.jobs)
