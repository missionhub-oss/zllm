import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from build import WORK
from communication.bridge import MOTION_LOG_MODES, NAVIGATION_FIELDS, PERIOD_NS
from render import (
    aim_shot,
    camera_panel,
    follow_positions,
    playback_model,
    pose_at,
    setup_shot,
)
from run import trial
from simulation.camera import FIELDS, HEIGHT, RATES, WIDTH
from simulation.terrain import add_arguments, from_args
from verify import audit


class WindowClosed(Exception):
    pass


class Feed:
    def __init__(self, ctx, ticks, nq, frames, automatic):
        self.ticks, self.nq = ticks, nq
        self.ready = ctx.Event()
        self.done = ctx.Event()
        self.stop = ctx.Event()
        self.count = ctx.Value("i", 0)
        self.rows = ctx.RawArray("d", ticks * (nq + 2))
        self.clock = ctx.RawArray("q", ticks)
        self.logs = ctx.RawArray("i", ticks * len(FIELDS))
        self.navigation = (
            ctx.RawArray("i", ticks * len(NAVIGATION_FIELDS)) if automatic else None
        )
        self.pixels = ctx.RawArray("B", frames * HEIGHT * WIDTH * 3) if frames else None

    def arrays(self):
        rows = np.frombuffer(self.rows, np.float64).reshape(self.ticks, self.nq + 2)
        data = {
            "time": rows[:, 0],
            "ground_z": rows[:, 1],
            "qpos": rows[:, 2:],
            "sample_ns": np.frombuffer(self.clock, np.int64),
            "camera": np.frombuffer(self.logs, np.int32).reshape(self.ticks, -1),
        }
        if self.pixels is not None:
            data["rgb"] = np.frombuffer(self.pixels, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
        if self.navigation is not None:
            data["navigation"] = np.frombuffer(self.navigation, np.int32).reshape(
                self.ticks, -1
            )
        return data


class LiveWindow:
    def __init__(self, once, snapshot):
        self.once = once
        self.snapshot = snapshot
        self.process = None

    def start(self, folder, ticks, nq, frames):
        ctx = mp.get_context("spawn")
        automatic = json.loads((folder / "config.json").read_text())["mode"] in MOTION_LOG_MODES
        self.feed = Feed(ctx, ticks, nq, frames, automatic)
        self.data = self.feed.arrays()
        self.process = ctx.Process(
            target=display, args=(folder, self.feed, self.once, self.snapshot)
        )
        self.process.start()
        until = time.monotonic() + 30
        while not self.feed.ready.wait(0.05):
            if not self.process.is_alive() or time.monotonic() >= until:
                raise RuntimeError("The MuJoCo window could not start")

    def publish(self, i, trace, camera):
        if self.feed.stop.is_set():
            raise WindowClosed
        if not self.process.is_alive():
            raise RuntimeError("The MuJoCo window exited unexpectedly")
        for name in ("time", "sample_ns", "qpos", "ground_z"):
            self.data[name][i] = trace[name][i]
        if "navigation" in self.data:
            self.data["navigation"][i] = trace["navigation"][i]
        if camera is not None:
            self.data["camera"][i] = trace["camera"][i]
            seq = int(trace["camera"][i, 0])
            if seq and (not i or seq != trace["camera"][i - 1, 0]):
                self.data["rgb"][seq - 1] = camera.pixels[seq - 1]
        # The consumer only reads the completed prefix of these arrays.
        self.feed.count.value = i + 1

    def complete(self):
        self.feed.done.set()

    def close(self):
        if self.process is None:
            return
        if not self.feed.done.is_set():
            self.feed.stop.set()
            self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
        self.process.join()
        if self.process.exitcode and self.feed.done.is_set():
            raise RuntimeError("Live display failed")


def display(folder, feed, once, snapshot):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    try:
        width, height = 1280, 720
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(width, height, "zLLM Gait", None, None)
        if window is None:
            raise RuntimeError("OpenGL window unavailable")
        glfw.set_window_aspect_ratio(window, 16, 9)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        scene = playback_model(folder / "scene.xml")
        shot = setup_shot(scene, width, height)
        context = mj.MjrContext(scene, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            show(folder, feed, once, snapshot, window, scene, shot, context, width, height)
        finally:
            context.free()
            glfw.destroy_window(window)
    finally:
        glfw.terminate()


def show(folder, feed, once, snapshot, window, model, shot, context, width, height):
    from OpenGL import GL

    state = mj.MjData(model)
    velocity = np.empty(model.nv)
    scene = mj.MjvScene(model, maxgeom=10000)
    source = mj.MjrRect(0, 0, width, height)
    arrays = feed.arrays()
    rgb = arrays.pop("rgb", None)
    mode = json.loads((folder / "config.json").read_text())["mode"]
    label = {
        "auto": "自动走跑",
        "jump": "跳跃",
        "step": "跨栏",
        "roll": "后滚翻",
        "circuit": "连续动作",
    }.get(mode, "跑步" if mode.endswith("run") else "步行")
    t, paused, shown, previous, frames = 0.0, False, False, None, 0
    last_title = None

    def key(win, code, scan, action, mods):
        nonlocal t, paused, previous
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if code == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif code == glfw.KEY_SPACE and action == glfw.PRESS:
            paused = not paused
        elif code in (glfw.KEY_R, glfw.KEY_HOME):
            t, paused = 0, False
        elif code in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            t = max(0, t + (2 if code == glfw.KEY_RIGHT else -2))
            paused = True
        previous = None

    glfw.set_key_callback(window, key)
    feed.ready.set()
    last = time.monotonic()
    while not glfw.window_should_close(window) and not feed.stop.is_set():
        glfw.poll_events()
        now = time.monotonic()
        n = feed.count.value
        if n < 2:
            glfw.wait_events_timeout(0.01)
            last = now
            continue
        done = feed.done.is_set()
        trace = {key: array[:n] for key, array in arrays.items()}
        if rgb is not None:
            trace["rgb"] = rgb
        times = trace["time"]
        # The video smoother uses 100 neighbouring samples on each side.
        until = times[-1] if done else times[max(0, n - 101)]
        duration = times[-1] if done else feed.ticks * PERIOD_NS * 1e-9
        t = min(until, t + (0.0 if paused else now - last))
        last = now
        if snapshot is not None and t >= snapshot:
            t = snapshot
        at_end = done and t >= duration
        title = (
            "完成 · R 重播" if at_end else ("暂停" if paused else ("回放" if done else "实时"))
        )
        if title != last_title:
            glfw.set_window_title(window, f"zLLM Gait · {label} · {title}")
            last_title = title
        framebuffer = glfw.get_framebuffer_size(window)
        if min(framebuffer) < 1 or previous == (t, framebuffer):
            glfw.wait_events_timeout(0.04)
            continue
        previous = t, framebuffer
        lower = pose_at(model, state, velocity, times, trace["qpos"], t)
        region = slice(max(0, lower - 100), min(n, lower + 101))
        motion = trace["navigation"][region] if "navigation" in trace else None
        position = follow_positions(trace["qpos"][region], trace["ground_z"][region], motion)[
            lower - region.start
        ]
        aim_shot(model, state, shot, t, duration, position)
        mj.mjv_updateScene(model, state, shot[1], None, shot[0], mj.mjtCatBit.mjCAT_ALL, scene)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        mj.mjr_render(source, scene, context)
        panel = camera_panel(trace, t, width, height) if rgb is not None else None
        if panel is not None:
            margin, picture = panel
            h, w = picture.shape[:2]
            bounds = mj.MjrRect(margin, height - margin - h, w, h)
            GL.glDisable(GL.GL_DEPTH_TEST)
            mj.mjr_drawPixels(
                np.ascontiguousarray(picture[::-1]).ravel(), None, bounds, context
            )
        if snapshot is not None and t == snapshot:
            pixels = np.empty((height, width, 3), np.uint8)
            mj.mjr_readPixels(pixels, None, source, context)
            Image.fromarray(pixels[::-1]).save(folder / "window.png")
            snapshot = None
        mj.mjr_blitBuffer(source, mj.MjrRect(0, 0, *framebuffer), 1, 0, context)
        glfw.swap_buffers(window)
        if not shown:
            glfw.show_window(window)
            shown = True
        frames += 1
        if at_end:
            if once:
                break
            paused = True
    if not feed.done.is_set():
        feed.stop.set()
    print(f"MuJoCo window displayed {frames} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Watch the AX650 Gait simulation")
    add_arguments(parser)
    parser.set_defaults(terrain="field", camera="assist")
    parser.add_argument("--seed", type=int, default=104)
    parser.add_argument("--camera-hz", type=int, choices=RATES, default=50)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--once", action="store_true", default=os.getenv("GAIT_ONCE") == "1")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--snapshot-at", type=float)
    args = parser.parse_args()
    out = args.out.resolve() if args.out else WORK / "runs" / f"live-{time.time_ns()}"
    if args.snapshot_at is not None and args.snapshot_at < 0:
        parser.error("Choose a nonnegative snapshot time")
    viewer = None if args.no_window else LiveWindow(args.once, args.snapshot_at)
    print(f"Recording in {out}", flush=True)
    try:
        trial(
            out,
            "qemu",
            args.seed,
            terrain=from_args(args),
            gait=args.gait,
            camera=args.camera,
            impair_camera=args.impair_camera,
            camera_hz=args.camera_hz if args.camera != "off" else 25,
            pipeline=args.camera != "off",
            viewer=viewer,
        )
        result = audit(out)
        print(
            f"Verified {result['control_frames']} cycles, {result['distance_m']:.2f} m",
            flush=True,
        )
    except WindowClosed:
        print("Simulation stopped by the viewer", flush=True)
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
