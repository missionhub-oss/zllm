import argparse
import json
import os
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import mujoco as mj
import numpy as np
from bridge import PERIOD_NS, Board, Native
from build import CONFIG, HERE, ROOT, WORK, digest, reference_path
from evaluate import evaluate
from observe import record
from robot import JOINTS, SIDES, fetch, make_scene
from scipy.spatial.transform import Rotation
from sensors import Instruments
from terrain import FLAT, add_arguments, from_args


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def conditions(seed):
    params = {
        "tx_phase_us": CONFIG["gateway"]["tx_phase_us"],
        "initial_roll_deg": 0,
        "initial_pitch_deg": 0,
        "initial_yaw_deg": 0,
        "encoder_bias_deg": [0] * 22,
        "friction": 0.85,
        "voltage": 22.2,
        "resistance_scale": 1.0,
        "bus_delay_us": 800,
        "payload_kg": 0,
    }
    if seed:
        rng = np.random.default_rng(seed)
        for key, bounds in CONFIG["random"].items():
            params[key] = (
                rng.uniform(*bounds, size=22).tolist()
                if key == "encoder_bias_deg"
                else rng.uniform(*bounds)
            )
    return params


def initialize(assets, params, ref, terrain=FLAT):
    xml = make_scene(assets, visual=False, friction=params["friction"], terrain=terrain)
    model = mj.MjModel.from_xml_string(xml)
    model.body("base").mass[0] += params["payload_kg"]
    data = mj.MjData(model)
    mj.mj_setConst(model, data)
    mj.mj_resetData(model, data)
    idx = np.array([model.actuator(name).id for name in JOINTS])
    data.qpos[7 + idx] = ref[0, :22]
    initial = np.radians(
        [params["initial_roll_deg"], params["initial_pitch_deg"], params["initial_yaw_deg"]]
    )
    initial[1] += ref[0, 67]
    data.qpos[3:7] = Rotation.from_euler("xyz", initial).as_quat(scalar_first=True)
    mj.mj_forward(model, data)
    bottom = []
    for side in SIDES:
        geom = data.geom(side + "_foot")
        extent = abs(geom.xmat.reshape(3, 3)[2]) @ model.geom_size[geom.id]
        bottom.append(geom.xpos[2] - extent)
    data.qpos[2] -= min(bottom)
    mj.mj_forward(model, data)
    return model, data, idx


def course_for_seed(terrain, seed):
    if terrain.kind == "track":
        return replace(terrain, friction_scale=conditions(seed)["friction"] / 0.85)
    return terrain


def trial(
    out,
    backend,
    seed,
    plant_name="electric",
    qemu=None,
    terrain=FLAT,
    gait="walk",
    tx_phase_us=None,
):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    assets = fetch(WORK / "src/berkeley")
    params = conditions(seed)
    if tx_phase_us is not None:
        params["tx_phase_us"] = tx_phase_us
    build = json.loads((WORK / "build.json").read_text())
    binary = (qemu or WORK / "build-qemu/qemu-system-aarch64").resolve()
    terrain = course_for_seed(terrain, seed)
    mode = "track_" + gait if terrain.kind == "track" else gait
    path = reference_path(mode)
    if path.name not in build["sources"]:
        raise RuntimeError(
            f"Firmware does not include {mode}. Rebuild with the current policy."
        )
    reference = np.fromfile(path, "<f4").reshape(-1, 70)
    if digest(path) != build["sources"][path.name]:
        raise RuntimeError("Reference was modified after the build")
    for name, checksum in build["binaries"].items():
        if digest(WORK / name) != checksum:
            raise RuntimeError(f"Rebuild the modified library {name}")
    if backend == "qemu" and build.get("elf") != digest(WORK / "firmware/zephyr/zephyr.elf"):
        raise RuntimeError("Rebuild the walking firmware first")
    model, data, idx = initialize(assets, params, reference, terrain)
    (out / "scene.xml").write_text(
        make_scene(assets, friction=params["friction"], terrain=terrain)
    )
    compass = mode in build.get("compass_modes", [])
    plant = Instruments(
        params, model, data, idx, plant_name == "electric", seed, reference, compass
    )
    info = {
        "backend": backend,
        "seed": seed,
        "policy_id": build["policy_id"],
        "plant": plant_name,
        "build": build,
        "settings": params,
        "terrain": asdict(terrain),
        "mode": mode,
        "compass": compass,
        "started_utc": datetime.now(UTC).isoformat(),
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "demo_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", HERE.relative_to(ROOT)], cwd=ROOT
            )
        ),
        "runner": {file.name: digest(file) for file in sorted(HERE.glob("*.py"))},
        "protocol": digest(HERE / "experiment.toml"),
        "gait_reference": digest(HERE / "reference/reference_gait.npz"),
        "gait_limits": digest(HERE / "reference/reference_summary.json"),
    }
    if backend == "qemu":
        info["qemu_binary"] = digest(binary)
        info["qemu_source"] = CONFIG["qemu"]["revision"] if not qemu else None
    write_json(out / "config.json", info)
    with ExitStack() as stack:
        if backend == "qemu":
            ctl = Board(stack, WORK, out, binary, len(reference), build["policy_id"], mode)
        else:
            ctl = Native(WORK, reference, mode)
        trace, support = record(ctl, plant, len(reference), terrain)
        info["clocks"] = ctl.clocks
    info["wall_s"] = time.monotonic() - started
    info["control_frames"] = len(trace["time"])
    info["missed_deadlines"] = int(trace["clock_ns"][-1] // PERIOD_NS - len(trace["time"]))
    info["mechanical_steps"] = plant.steps
    info["control_us_p99"] = float(np.percentile(trace["control_us"], 99))
    if params["tx_phase_us"]:
        info["tx_phase_overruns"] = int(
            np.sum(trace["response_ns"] > params["tx_phase_us"] * 1000)
        )
    info["sensor_age_ms_p99"] = float(
        np.percentile((trace["sample_ns"][:, None, None] - trace["motor_sample_ns"]) / 1e6, 99)
    )
    info["max_clock_error_us"] = float(
        np.max(abs(trace["clock_ns"] / 1000 - trace["time"] * 1e6))
    )
    np.savez_compressed(out / "trace.npz", **trace)
    plant.save(out, support)
    metrics, gait = evaluate(trace, CONFIG["task"], mode, terrain)
    info.update(metrics)
    write_json(out / "gait.json", gait)
    info["evidence"] = {
        name: digest(out / name)
        for name in (
            "config.json",
            "trace.npz",
            "samples.npz",
            "scene.xml",
            "gait.json",
            "zephyr.tlg",
            "uart.log",
        )
        if (out / name).exists()
    }
    write_json(out / "result.json", info)
    print(out, json.dumps(metrics), flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a single closed loop MuJoCo experiment")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("qemu", "native"), default="qemu")
    parser.add_argument("--plant", choices=("electric", "ideal"), default="electric")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--qemu", type=Path, default=os.getenv("WALK_QEMU"))
    add_arguments(parser)
    args = parser.parse_args()
    trial(
        args.out.resolve(),
        args.backend,
        args.seed,
        args.plant,
        args.qemu,
        from_args(args),
        args.gait,
        args.tx_phase_us,
    )
