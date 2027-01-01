import time

import numpy as np

from build import CONFIG
from communication.bridge import NAVIGATION_FIELDS, PERIOD_NS, Board
from simulation.camera import FIELDS
from simulation.contacts import GroundLog
from simulation.sensors import PORT_FRAMES, REPORT_WORDS
from simulation.terrain import FLAT


def record(controller, plant, n, terrain=FLAT, camera=None, viewer=None):
    m, d = plant.model, plant.data
    trace = {
        key: np.empty((n, width))
        for key, width in {
            "qpos": m.nq,
            "qvel": m.nv,
            "sole": 6,
            "requested": 22,
            "torque": 22,
            "encoder": 22,
            "measured_dq": 22,
            "measured_iq": 22,
            "measured_bus": 22,
            "board_temp": 22,
        }.items()
    }
    trace.update(
        foot_bottom=np.empty((n, 2)),
        foot_span=np.empty((n, 2, 2)),
        time=np.empty(n),
        sample_ns=np.empty(n, np.int64),
        clock_ns=np.empty(n, np.int64),
        guest_cycles=np.empty(n, np.uint64),
        control_us=np.empty(n),
        response_ns=np.empty(n, np.uint64),
        wall_ns=np.empty(n, np.uint64),
        input=np.zeros((n, controller.words), np.float32),
        command=np.empty((n, 66), np.float32),
        ground_z=np.empty(n),
        report=np.empty((n, REPORT_WORDS), np.uint32),
        can_tx=np.empty((n, PORT_FRAMES, 3), np.uint32),
        can_arrival_ns=np.empty((n, 22, 2), np.uint64),
        motor_sample_ns=np.empty((n, 22, 2), np.uint64),
        command_due_ns=np.empty((n, 22, 2), np.uint64),
        applied_ns=np.empty((n, 22, 2), np.uint64),
    )
    if camera is not None:
        columns = len(FIELDS) if isinstance(controller, Board) else 10
        trace["camera"] = np.zeros((n, columns), "<i4")
    if controller.motion_log:
        trace["navigation"] = np.empty((n, len(NAVIGATION_FIELDS)), "<i4")
    if plant.electric:
        trace.update(
            current=np.empty((n, 22)),
            temperature=np.empty((n, 22)),
            voltage=np.empty(n),
            power=np.empty(n),
            energy=np.empty(n),
            saturation_s=np.empty(n),
        )
    ground = GroundLog(m, d, terrain, n)
    xs, zs = np.array(terrain.points).T
    soles = [d.site(side + "_sole").xpos for side in ("left", "right")]
    feet = [m.geom(side + "_foot").id for side in ("left", "right")]
    start = time.monotonic_ns()
    roll_start = None
    for i in range(n):
        now = controller.elapsed_ns
        trace["sample_ns"][i] = now
        if camera is not None:
            camera.capture(controller, trace, i, d.qpos)
        rx, tx = trace["report"][i], trace["can_tx"][i]
        obs, command = trace["input"][i], trace["command"][i]
        plant.measure(now, rx)
        telemetry = plant.telemetry
        trace["can_arrival_ns"][i] = telemetry["arrival"]
        trace["motor_sample_ns"][i] = telemetry["sample"]
        us, ticks, delay = controller.exchange(i, rx, tx, obs)
        if controller.motion_log:
            controller.navigation_report(trace["navigation"][i])
        if camera is not None:
            camera.observe(controller, trace, i)
        plant.dispatch(tx, command, now, delay, trace["command_due_ns"][i])
        if not np.isfinite(command).all():
            raise RuntimeError("Nonfinite control output")
        try:
            plant.advance(controller.elapsed_ns, ground)
        except RuntimeError as error:
            error.add_note(
                f"Tick {i + 1}: sample {now} ns, stop {controller.elapsed_ns} ns, "
                f"command response {delay} ns, mechanical step {plant.steps}"
            )
            raise
        ground.measure(i)
        trace["time"][i] = d.time
        trace["clock_ns"][i] = controller.elapsed_ns
        trace["wall_ns"][i] = time.monotonic_ns() - start
        trace["guest_cycles"][i] = ticks
        trace["response_ns"][i] = delay
        trace["control_us"][i] = us
        trace["qpos"][i], trace["qvel"][i] = d.qpos, d.qvel
        trace["sole"][i, :3], trace["sole"][i, 3:] = soles
        for leg, gid in enumerate(feet):
            trace["foot_bottom"][i, leg] = (
                d.geom_xpos[gid, 2] - abs(d.geom_xmat[gid, 6:9]) @ m.geom_size[gid]
            )
            center = d.geom_xpos[gid, 0]
            half = abs(d.geom_xmat[gid, :3]) @ m.geom_size[gid]
            trace["foot_span"][i, leg] = center - half, center + half
        trace["requested"][i], trace["torque"][i] = telemetry["torque"], telemetry["actual"]
        trace["applied_ns"][i] = telemetry["applied"]
        trace["encoder"][i] = telemetry["angle"]
        trace["measured_dq"][i] = telemetry["velocity"]
        trace["measured_iq"][i] = telemetry["iq"]
        trace["measured_bus"][i] = telemetry["bus"]
        trace["board_temp"][i] = telemetry["temperature"]
        trace["ground_z"][i] = np.interp(d.qpos[0], xs, zs)
        if viewer is not None:
            viewer.publish(i, trace, camera)
        if plant.electric:
            trace["current"][i] = telemetry["current"]
            trace["temperature"][i] = telemetry["winding"]
            trace["voltage"][i], trace["power"][i], trace["energy"][i] = telemetry["stats"][:3]
            trace["saturation_s"][i] = plant.saturated * 0.0005
        fallen = d.qpos[2] - trace["ground_z"][i] < CONFIG["task"][
            "min_hip_height_m"
        ] or np.linalg.norm(d.qpos[4:6]) > np.sin(
            np.deg2rad(CONFIG["task"]["max_tilt_deg"]) / 2
        )
        rolling = False
        if controller.motion_log and trace["navigation"][i, 3] == 7:
            if roll_start is None:
                roll_start = now
            rolling = 2_000_000_000 <= now - roll_start <= 7_000_000_000
        if (fallen and not rolling) or controller.elapsed_ns >= n * PERIOD_NS:
            break
    count = i + 1
    if isinstance(controller, Board):
        controller.finish(count)
    trace = {key: array[:count] for key, array in trace.items()}
    return trace, ground.finish(trace)
