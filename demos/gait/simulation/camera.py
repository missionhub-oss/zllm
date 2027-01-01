import atexit
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from build import WORK
from communication.bridge import PERIOD_NS as CONTROL_NS
from communication.bridge import Board
from simulation.robot import fetch
from simulation.surfaces import apply_textures

WIDTH = 160
HEIGHT = 120
RATES = (25, 50)
READOUT_NS = 8_000_000
FIELDS = (
    "sequence",
    "captured_us",
    "center_mm",
    "direction_mrad",
    "pairs",
    "surface",
    "hazard",
    "range_mm",
    "row",
    "votes",
    "sample_us",
    "compute_us",
    "worker_cpu",
    "dropped",
    "errors",
    "control_cpu",
    "steer_mrad",
    "lift_um",
    "slot",
    "completed_cycles",
)


def schedule(ticks, seed, hz=25):
    if hz not in RATES:
        raise ValueError(f"Unsupported camera frequency {hz}")
    due = np.arange(0, ticks * CONTROL_NS, 1_000_000_000 // hz, dtype=np.int64)
    readout = np.full(len(due), READOUT_NS, dtype=np.int64)
    lost = np.zeros(len(due), bool)
    if seed is not None:
        # Preserve the original readout times, losses and 240 ms outage at both rates.
        stride = hz // 25
        rng = np.random.default_rng([seed, 650, 25])
        count = len(due[::stride])
        readout[::stride] += rng.integers(0, 3, size=count) * CONTROL_NS
        lost[::stride] = rng.random(count) < 0.02
        blackout = int(rng.integers(120, 520)) * stride
        if stride == 2:
            count = len(due[1::2])
            readout[1::2] += rng.integers(0, 3, size=count) * CONTROL_NS
            lost[1::2] = rng.random(count) < 0.02
        lost[blackout : blackout + 6 * stride] = True
    return due, due + readout, lost


class HeadCamera:
    def __init__(self, scene):
        root = ET.parse(scene).getroot()
        compiler = root.find("compiler")
        if not Path(compiler.get("meshdir")).is_dir():
            compiler.set("meshdir", str(fetch(WORK / "src/berkeley") / "meshes"))
        root.find("visual/global").set("offwidth", str(WIDTH))
        root.find("visual/global").set("offheight", str(HEIGHT))
        ET.SubElement(root.find("visual"), "quality", offsamples="0")
        self.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        if not np.array_equal(
            self.model.cam_resolution[self.model.camera("front").id], [WIDTH, HEIGHT]
        ):
            raise ValueError("Sensor resolution differs from the mounted optics")
        apply_textures(self.model)
        self.data = mj.MjData(self.model)
        self.option = mj.MjvOption()
        self.option.geomgroup[3:] = 0
        self.option.sitegroup[:] = 0
        self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.mesh = np.flatnonzero(self.model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        self.boxes = self.model.geom_aabb[self.mesh]
        self.camera = self.data.camera("front")
        tangent = np.tan(np.deg2rad(self.model.camera("front").fovy[0] / 2))
        horizontal = tangent * WIDTH / HEIGHT
        self.planes = np.array(
            [
                [1, 0, -horizontal],
                [-1, 0, -horizontal],
                [0, 1, -tangent],
                [0, -1, -tangent],
            ]
        )

    def cull_meshes(self):
        # Skip the detailed robot meshes only when their entire bounding box
        # is outside a plane of the optical frustum.
        planes = self.planes @ self.camera.xmat.reshape(3, 3).T
        delta = self.data.geom_xpos[self.mesh] - self.camera.xpos
        local = planes @ self.data.geom_xmat[self.mesh].reshape(-1, 3, 3)
        farthest = (local * self.boxes[:, None, :3] + abs(local) * self.boxes[:, None, 3:]).sum(
            axis=2
        )
        visible = (delta @ planes.T + farthest >= 0).all(axis=1)
        self.model.geom_group[self.mesh] = np.where(visible, 2, 5)

    def expose(self, qpos, pixels):
        self.data.qpos[:] = qpos
        mj.mj_fwdPosition(self.model, self.data)
        self.cull_meshes()
        self.renderer.update_scene(self.data, camera="front", scene_option=self.option)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.renderer.render(out=pixels)

    def close(self):
        self.renderer.close()


def _open_optics(scene):
    global _optics
    _optics = HeadCamera(scene)
    atexit.register(_optics.close)


def _render_snapshot(qpos):
    pixels = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    _optics.expose(qpos, pixels)
    return pixels


class PipelinedCamera:
    """Render one exposure during the simulated readout interval."""

    def __init__(self, scene):
        self.worker = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        try:
            self.worker.submit(_open_optics, scene).result()
        except BaseException:
            self.worker.shutdown()
            raise
        self.job = None

    def collect(self):
        if self.job is not None:
            job, self.job = self.job, None
            self.destination[:] = job.result()

    def expose(self, qpos, pixels):
        # Keep even the exposures intentionally lost by the sensor.
        self.collect()
        self.destination = pixels
        self.job = self.worker.submit(_render_snapshot, qpos.copy())

    def close(self):
        try:
            self.collect()
        finally:
            self.worker.shutdown()


class CameraStream:
    def __init__(self, scene, ticks, seed=None, hz=25, *, replay_frames=None, pipeline=False):
        self.due, self.ready, self.lost = schedule(ticks, seed, hz)
        self.camera = PipelinedCamera(scene) if pipeline else HeadCamera(scene)
        self.replay_frames = replay_frames
        self.pixels = np.empty((len(self.due), HEIGHT, WIDTH, 3), np.uint8)
        self.exposure = np.full(len(self.due), -1, np.int32)
        self.delivery = np.full(len(self.due), -1, np.int32)
        self.count = 0
        self.pending = None

    def capture(self, ctl, trace, tick, qpos):
        now = ctl.elapsed_ns
        self.arrived = None
        i = self.pending
        if i is not None and now >= self.ready[i]:
            if isinstance(self.camera, PipelinedCamera):
                self.camera.collect()
            self.delivery[i] = tick
            self.arrived = i
            if isinstance(ctl, Board):
                stamp = int(trace["sample_ns"][self.exposure[i]] // 1000)
                ctl.publish_frame(i + 1, stamp, self.pixels[i])
            self.pending = None
        if self.count < len(self.due) and now >= self.due[self.count]:
            i = self.count
            self.camera.expose(qpos, self.pixels[i])
            self.exposure[i] = tick
            if not self.lost[i]:
                self.pending = i
            self.count += 1
        if self.replay_frames is not None:
            seq = int(self.replay_frames[tick])
            if seq != ctl.view[0]:
                if not 0 < seq <= self.count or self.delivery[seq - 1] < 0:
                    raise ValueError("Frame selected before delivery")
                self._process(ctl, trace, seq - 1)

    def _process(self, ctl, trace, i):
        exposure = self.exposure[i]
        stamp = int(trace["sample_ns"][exposure] // 1000)
        ctl.see(i + 1, stamp, self.pixels[i], trace["input"][exposure])

    def observe(self, ctl, trace, tick):
        log = trace["camera"][tick]
        if isinstance(ctl, Board):
            previous = trace["camera"][tick - 1, 0] if tick else 0
            ctl.camera_report(log, previous, self.pixels[: self.count])
        else:
            log[:10] = ctl.view
            if self.arrived is not None and self.replay_frames is None:
                self._process(ctl, trace, self.arrived)

    def save(self, directory, trace):
        np.savez_compressed(
            directory / "camera.npz",
            rgb=self.pixels[: self.count],
            exposure=self.exposure[: self.count],
            delivery=self.delivery[: self.count],
        )
        return statistics(trace, self.count, int(self.lost[: self.count].sum()))


def feedback_timing(trace):
    log = trace["camera"]
    valid = log[:, 0] > 0
    updates = np.diff(log[:, 0], prepend=0) > 0
    if not updates.any():
        raise ValueError("No valid visual feedback")
    command_ns = trace["sample_ns"] + trace["response_ns"].astype(np.int64)
    age_ms = (command_ns - log[:, 1].astype(np.int64) * 1000) / 1e6
    return {
        "age_at_command_ms_p50": float(np.median(age_ms[valid])),
        "age_at_command_ms_p95": float(np.percentile(age_ms[valid], 95)),
        "first_command_ms_p50": float(np.median(age_ms[updates])),
        "first_command_ms_p99": float(np.percentile(age_ms[updates], 99)),
    }


def statistics(trace, exposures, lost):
    log = trace["camera"]
    changed = np.flatnonzero(np.diff(log[:, 0], prepend=0) > 0)
    if not len(changed):
        raise RuntimeError("No images reached the controller")
    frames = log[changed]
    latency = trace["sample_ns"][changed] / 1e6 - frames[:, 1] / 1e3
    age = trace["sample_ns"] // 1000 - log[:, 1]
    features = {
        "exposures": exposures,
        "sensor_losses": lost,
        "processed": len(frames),
        "latency_ms_p99": float(np.percentile(latency, 99)),
        "stale_ticks": int(np.sum((log[:, 0] != 0) & (age > 120000))),
        "lane_frames": int(np.sum(frames[:, 4] >= 5)),
        "textured_frames": int(np.sum(frames[:, 5] == 2)),
        "rough_frames": int(np.sum(frames[:, 5] == 3)),
        "ridge_frames": int(np.sum(frames[:, 6] == 1)),
        "boundary_frames": int(np.sum(frames[:, 6] == 2)),
    }
    if log.shape[1] == 10:
        return features
    return {
        **features,
        "control_cpu": np.unique(log[:, 15]).tolist(),
        "worker_cpu": np.unique(frames[:, 12]).tolist(),
        "slots": np.unique(frames[:, 18]).tolist(),
        "dma_errors": int(log[:, 14].max()),
        "dma_drops": int(log[:, 13].max()),
        "compute_us_p99": float(np.percentile(frames[:, 11], 99)),
        "compute_us_max": int(frames[:, 11].max()),
        "max_steer_mrad": int(abs(log[:, 16]).max()),
        "max_lift_um": int(log[:, 17].max()),
    }
