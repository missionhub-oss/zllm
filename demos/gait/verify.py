import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from bridge import PERIOD_NS, SHELL_NS, START_NS, Native
from build import CONFIG, HERE, WORK, digest
from evaluate import evaluate
from sensors import DT_NS
from terrain import Terrain


def check_ground(directory, result, arrays):
    configured = json.loads((directory / "config.json").read_text()).get("terrain")
    if configured != result.get("terrain"):
        raise ValueError("Terrain differs from the launch configuration")
    if configured is None and "ground_z" not in arrays:
        return
    terrain = Terrain(**configured)
    world = ET.parse(directory / "scene.xml").find("worldbody")
    for expected in terrain.add_ground(ET.Element("worldbody")):
        actual = world.find(f"geom[@name='{expected.get('name')}']")
        if actual is None or any(actual.get(k) != v for k, v in expected.attrib.items()):
            raise ValueError("Recorded ground geometry differs from the course")
    xs, zs = np.array(terrain.points).T
    elevation = np.interp(arrays["qpos"][:, 0], xs, zs)
    np.testing.assert_allclose(elevation, arrays["ground_z"], rtol=0, atol=1e-10)
    contacts = arrays["ground_contacts"]
    if contacts.shape != (len(elevation), 2, len(xs) - 1):
        raise ValueError("Unexpected number of terrain segments")
    np.testing.assert_array_equal(contacts.any(axis=2), arrays["contacts"])


def check_measurements(directory, arrays):
    report = arrays["report"]
    rx = report[:, 16:].reshape(-1, 48, 3)
    tx = arrays["can_tx"]
    timing = arrays["sample_ns"]
    np.testing.assert_array_equal(report[:, 0], 0x001C6575)
    np.testing.assert_array_equal(report[:, 12], timing // 1000)
    if np.any(report[:, 11] > report[:, 12]) or np.any(report[:, 12] - report[:, 11] > 15000):
        raise ValueError("Missing or future IMU readings")
    np.testing.assert_array_equal(report[:, 1:11].view("<f4"), arrays["input"][:, 66:76])
    port = np.repeat(np.arange(4), [6, 6, 5, 5])
    devices = np.array([1, 3, 5, 7, 11, 13, 2, 4, 6, 8, 12, 14, 1, 3, 5, 7, 9, 2, 4, 6, 8, 10])
    base = devices | (8 << 16) | (port << 24)
    sign = np.ones(22, dtype=np.float32)
    sign[[0, 2, 3, 4, 6]] = -1
    for frames, f2, f3 in ((rx, 5, 7), (tx, 6, 8)):
        for channel, func in ((0, f2), (1, f3)):
            actual = frames[:, channel:44:2, 0]
            np.testing.assert_array_equal(
                actual, np.broadcast_to(base | (func << 7), actual.shape)
            )
    np.testing.assert_array_equal(tx[:, 44:, 1], 0x010040)
    np.testing.assert_array_equal(rx[:, :44:2, 1].view("<f4") * sign, arrays["input"][:, :22])
    np.testing.assert_array_equal(rx[:, :44:2, 2].view("<f4") * sign, arrays["input"][:, 22:44])
    gain = np.array([0.0919] * 4 + [0.1176] * 2, dtype=np.float32)
    gain = 15 * np.r_[gain, gain, np.tile(np.r_[gain[:1], gain[-2:], gain[-2:]], 2)]
    measured = rx[:, 1:44:2, 2].view("<f4") * sign / gain
    np.testing.assert_allclose(measured, arrays["input"][:, 44:66], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        rx[:, 44:, 1].view("<f4").mean(axis=1), arrays["input"][:, 76], rtol=1e-6
    )
    np.testing.assert_array_equal(tx[:, :44:2, 1].view("<f4") * sign, arrays["command"][:, :22])
    np.testing.assert_array_equal(
        tx[:, :44:2, 2].view("<f4") * sign, arrays["command"][:, 22:44]
    )
    np.testing.assert_array_equal(
        tx[:, 1:44:2, 2].view("<f4") * sign, arrays["command"][:, 44:]
    )
    if (
        np.any(arrays["motor_sample_ns"] > arrays["can_arrival_ns"])
        or np.any(arrays["can_arrival_ns"] > timing[:, None, None])
        or np.any(arrays["command_due_ns"] <= (timing + arrays["response_ns"])[:, None, None])
    ):
        raise ValueError("Noncausal CAN transmission")
    with np.load(directory / "samples.npz") as raw:
        steps = int(arrays["clock_ns"][-1] // DT_NS)
        motor, imu = raw["motor"], raw["imu"]
        if motor.shape != (steps, 22, 6) or imu.shape != (steps // 2, 6):
            raise ValueError("Unexpected sensor sampling rate")
        if motor.max() > 4095 or not np.ptp(motor[:, :, :3]):
            raise ValueError("Invalid ADC capture")
        index = (arrays["motor_sample_ns"][:, :, 0] // DT_NS).astype(int) - 1
        reported = (
            np.rint(arrays["input"][:, :22] * (15 * 4096 / (2 * np.pi))).astype(int) % 4096
        )
        axis = np.broadcast_to(np.arange(22), index.shape)
        valid = index >= 0
        np.testing.assert_array_equal(reported[valid], motor[index[valid], axis[valid], 5])
        acquired = (report[:, 11] // 1000).astype(int) - 1
        valid = acquired >= 0
        scale = np.repeat([512, 256], 3)
        np.testing.assert_array_equal(
            arrays["input"][valid, 70:76] * scale, imu[acquired[valid]]
        )


def audit(directory, *, replay=True):
    result = json.loads((directory / "result.json").read_text())
    if result["backend"] != "qemu" or result["clocks"]["source"] != "QEMU_CLOCK_VIRTUAL":
        raise ValueError("This verifier requires a QEMU run")
    clocks = result["clocks"]
    if not {"-S", "-icount", "shift=4,align=off,sleep=off", "tcg,thread=single"}.issubset(
        clocks["command"]
    ):
        raise ValueError("Unexpected virtual clock configuration")
    for field, expected in (("shell_ready_ns", SHELL_NS), ("virtual_start_ns", START_NS)):
        if not expected <= clocks[field] < expected + DT_NS:
            raise ValueError(f"Invalid virtual start time for {field}")
    for name, checksum in result["evidence"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Recording mismatch in {name}")
    if result["protocol"] != digest(HERE / "experiment.toml"):
        raise ValueError("Evaluation protocol differs from recording")
    with np.load(directory / "trace.npz") as archive:
        arrays = dict(archive)
    ticks = arrays["clock_ns"]
    times = arrays["sample_ns"]
    n = len(ticks)
    if not all(len(v) == n and np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Incomplete or nonfinite samples")
    np.testing.assert_array_equal(times, np.r_[0, ticks[:-1]])
    if not np.all((ticks > times) & (ticks % PERIOD_NS < DT_NS)):
        raise ValueError("Virtual deadline or physical synchronization error")
    np.testing.assert_allclose(arrays["time"], ticks // DT_NS * DT_NS * 1e-9, rtol=0, atol=1e-9)
    if ticks[-1] != result["clocks"]["virtual_stop_ns"] - result["clocks"]["virtual_start_ns"]:
        raise ValueError("QMP time range differs from trace")
    np.testing.assert_array_equal(times // 1000, arrays["input"].view("<u4")[:, 77])
    check_measurements(directory, arrays)
    check_ground(directory, result, arrays)
    entries = np.fromfile(
        directory / "zephyr.tlg", dtype="<u4", offset=32, count=n * 8
    ).reshape(-1, 8)
    np.testing.assert_array_equal(entries[:, 2], np.arange(n))
    np.testing.assert_array_equal(entries[:, 4], np.arange(1, n + 1))
    np.testing.assert_array_equal(entries[:, 6], times // 1000)
    np.testing.assert_array_equal(entries[:, 3] & 0xFFFF, 9)
    uart = (directory / "uart.log").read_text()
    if f"policy={result['policy_id']}" not in uart or "zllm gait start" not in uart:
        raise ValueError("Missing firmware identity or start event")
    if replay:
        build = json.loads((WORK / "build.json").read_text())
        if (
            build["policy_id"] != result["policy_id"]
            or digest(WORK / "control.so") != build["binaries"]["control.so"]
        ):
            raise ValueError("Rebuild the recorded policy before replay")
        plan = np.fromfile(WORK / "reference.bin", "<f4").reshape(-1, 70)
        controller = Native(WORK, plan)
        commands = np.empty_like(arrays["command"])
        for sample, command in zip(arrays["input"], commands):
            controller.apply(sample, command)
        np.testing.assert_allclose(commands, arrays["command"], atol=3e-5, rtol=1e-5)
    metrics, _ = evaluate(arrays, CONFIG["task"])
    if any(result[key] != value for key, value in metrics.items()):
        raise ValueError("Recorded metrics do not match offline evaluation")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify evidence and replay the C controller")
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    record = audit(args.run)
    if args.compare:
        other = audit(args.compare)
        if any(record.get(k) != other.get(k) for k in ("settings", "plant", "terrain")):
            raise ValueError("Initial conditions differ")
        with (
            np.load(args.run / "trace.npz") as left,
            np.load(args.compare / "trace.npz") as right,
        ):
            for key in (
                "input",
                "command",
                "clock_ns",
                "response_ns",
                "applied_ns",
                "can_tx",
                "report",
                "qpos",
                "qvel",
                "torque",
                "contacts",
                "ground_z",
                "ground_contacts",
                "current",
                "energy",
            ):
                if key in left:
                    np.testing.assert_array_equal(left[key], right[key], err_msg=key)
        with (
            np.load(args.run / "samples.npz") as left,
            np.load(args.compare / "samples.npz") as right,
        ):
            for key in ("motor", "imu"):
                np.testing.assert_array_equal(left[key], right[key], err_msg=key)
    print(f"Verified {record['control_frames']} frames for {record['policy_id']}")
