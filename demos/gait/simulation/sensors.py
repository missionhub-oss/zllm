import ctypes as ct

import mujoco as mj
import numpy as np
from vqf import VQF

from build import WORK

DT_NS = 500_000
PORT_FRAMES = 48
IMU_WORDS = 16
REPORT_WORDS = IMU_WORDS + PORT_FRAMES * 3
TELEMETRY = np.dtype(
    [
        ("torque", "<f8", 22),
        ("actual", "<f8", 22),
        ("current", "<f8", 22),
        ("winding", "<f8", 22),
        ("stats", "<f8", 4),
        ("angle", "<f8", 22),
        ("velocity", "<f8", 22),
        ("iq", "<f8", 22),
        ("bus", "<f8", 22),
        ("temperature", "<f8", 22),
        ("codes", "<u2", (22, 6)),
        ("sample", "<u8", (22, 2)),
        ("arrival", "<u8", (22, 2)),
        ("applied", "<u8", (22, 2)),
    ],
    align=True,
)


class Imu:
    def __init__(self, data, seed, duration, compass):
        self.gyro = data.sensor("imu_gyro").data
        self.acc = data.sensor("imu_acc").data
        self.compass = compass
        self.ahrs = VQF(0.001, magTs=0.020, tauAcc=3.0)
        self.mag = data.sensor("imu_mag").data
        self.mag_raw = np.empty((duration // 40 + 1, 3), np.int16)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 11, 73]))
        self.mag_bias = rng.normal(0, 0.04, 3)
        self.mag_noise = self.mag_bias + rng.normal(0, 0.12, self.mag_raw.shape)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 85]))
        self.bias = self.rng.uniform(-1, 1, size=6) * np.repeat([0.001, 0.025], 3)
        self.noise = self.rng.normal(size=(duration // 2 + 1, 6)) * np.repeat([0.002, 0.03], 3)
        self.scale = np.array([512.0] * 3 + [256.0] * 3)
        self.raw = np.empty(self.noise.shape, dtype=np.int16)
        self.value = np.zeros(10, np.float32)
        self.value[:4] = self.ahrs.getQuat6D()
        self.report = self.value.copy()
        self.sample_us = 0

    def sample(self, step):
        # The IMU is independent of the motor and controller clocks.
        if step % 2 == 0:
            n = step // 2 - 1
            reading = np.concatenate((self.gyro, self.acc)) + self.bias + self.noise[n]
            self.raw[n] = np.clip(np.rint(reading * self.scale), -32768, 32767)
            sample = self.raw[n] / self.scale
            self.ahrs.update(sample[:3], sample[3:])
            if step % 40 == 0:
                k = step // 40 - 1
                reading = self.mag * 1e6 + self.mag_noise[k]
                self.mag_raw[k] = np.clip(np.rint(reading * 20), -32768, 32767)
                if self.compass:
                    self.ahrs.updateMag(self.mag_raw[k] / 20.0)
            if step % 10 == 0:
                q = self.ahrs.getQuat9D() if self.compass else self.ahrs.getQuat6D()
                self.value[:4] = np.rint(q * 16384) / 16384
                self.value[4:] = sample
        elif step % 10 == 1 and step > 1:
            self.report[:] = self.value
            self.sample_us = (step - 1) * 500


class Ranger:
    # Four downward beams on a rigid bracket at the front of the torso.
    def __init__(self, model, data, seed, duration):
        self.model, self.data = model, data
        self.base = data.body("base")
        self.mount = np.array([0.105, 0.0, 0.18])
        angles = np.radians([-4, 9, 22, 35])
        self.beams = np.column_stack((np.sin(angles), np.zeros(4), -np.cos(angles)))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 650, 4]))
        self.noise = rng.normal(0.0, 1.5, size=(duration // 40 + 1, 4))
        self.raw = np.zeros_like(self.noise, dtype=np.uint16)
        self.ready = self.count = 0

    def sample(self, step):
        if step % 40 == 0:
            rotation = self.base.xmat.reshape(3, 3)
            origin = self.base.xpos + rotation @ self.mount
            for j, beam in enumerate(self.beams):
                distance = mj.mj_ray(
                    self.model,
                    self.data,
                    origin,
                    rotation @ beam,
                    None,
                    True,
                    self.base.id,
                    None,
                )
                if 0.04 <= distance <= 1.5:
                    self.raw[self.count, j] = np.clip(
                        np.rint(distance * 1000 + self.noise[self.count, j]), 40, 1500
                    )
            self.count += 1
        elif step % 40 == 8:
            self.ready = self.count

    def report(self, packet):
        if self.ready:
            packet[13:15].view("<u2")[:] = self.raw[self.ready - 1]
            packet[15] = self.ready * 20000


class LoadCells:
    def __init__(self, model, data, seed, steps):
        self.model, self.data = model, data
        self.channels = {}
        self.soles = []
        for side, name in enumerate(("left", "right")):
            self.soles.append(data.site(name + "_sole"))
            self.channels[model.geom(name + "_foot").id] = side * 2
            for j in range(model.ngeom):
                body = model.body(model.geom_bodyid[j]).name
                if body == f"arm_{name}_shoulder_yaw":
                    self.channels[j] = 4 + side * 2
                elif body == f"arm_{name}_elbow_roll":
                    self.channels[j] = 5 + side * 2
        rng = np.random.default_rng([seed, 650, 5])
        self.analog = np.zeros(8)
        self.force = np.empty(6)
        self.codes = np.zeros((steps // 4 + 1, 8), np.uint16)
        self.noise = rng.normal(0, 0.8, self.codes.shape)
        self.gain = rng.uniform(0.987, 1.013, 8)
        self.count = 0

    def sample(self):
        # A pair of cells balances the moment about each sole centre.
        reading = np.zeros(8)
        for j, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if self.model.geom_bodyid[a] and self.model.geom_bodyid[b]:
                continue
            idx = self.channels.get(b if self.model.geom_bodyid[a] == 0 else a)
            if idx is None:
                continue
            mj.mj_contactForce(self.model, self.data, j, self.force)
            normal = max(0.0, self.force[0])
            if idx < 4:
                sole = self.soles[idx // 2]
                forward = (contact.pos - sole.xpos) @ sole.xmat[::3]
                toe = min(1.0, max(0.0, 0.5 + forward / 0.22))
                reading[idx] += normal * (1.0 - toe)
                reading[idx + 1] += normal * toe
            else:
                reading[idx] += normal
        self.analog += 0.52 * (reading - self.analog)
        row = self.codes[self.count]
        row[:] = np.clip(
            np.rint(4 * self.gain * self.analog + 32 + self.noise[self.count]), 0, 4095
        )
        self.count += 1
        return row


class Instruments:
    def __init__(self, params, model, data, idx, electric, seed, reference, compass=False):
        frames = len(reference)
        lib = self.lib = ct.CDLL(str(WORK / "plant.so"))
        ptr, ns = ct.c_void_p, ct.c_uint64
        for fn in (lib.hw_drive_size, lib.hw_network_size, lib.hw_telemetry_size):
            fn.restype = ct.c_size_t
        if lib.hw_telemetry_size() != TELEMETRY.itemsize:
            raise RuntimeError("Unexpected electrical telemetry layout")
        lib.hw_drive_init.argtypes = [ptr, ct.c_double, ct.c_double]
        lib.hw_drive_init.restype = None
        lib.hw_drive_home.argtypes = [ptr, ptr]
        lib.hw_drive_home.restype = None
        lib.hw_network_init.argtypes = [ptr] * 5
        lib.hw_network_init.restype = None
        lib.hw_network_dispatch.argtypes = [ptr, ptr, ns, ns, ptr]
        lib.hw_network_step.argtypes = [ptr] * 6 + [ct.c_int]
        lib.hw_network_measure.argtypes = [ptr, ptr, ptr, ct.c_uint32, ct.c_uint32, ptr]
        lib.hw_unpack_commands.argtypes = [ptr, ptr]
        self.drive = ct.create_string_buffer(lib.hw_drive_size())
        self.network = ct.create_string_buffer(lib.hw_network_size())
        lib.hw_drive_init(self.drive, params["voltage"], params["resistance_scale"])
        home = reference.home if hasattr(reference, "home") else reference[0]
        lib.hw_drive_home(self.drive, home[:22].ctypes.data)
        self.model, self.data, self.idx = model, data, idx
        self.qidx, self.vidx = 7 + idx, 6 + idx
        self.bias = np.radians(params["encoder_bias_deg"])
        self.delay = round(params["bus_delay_us"] * 1000)
        self.tx_phase = params["tx_phase_us"] * 1000
        self.electric = electric
        self.telemetry = np.zeros((), dtype=TELEMETRY)
        self.port = self.telemetry.ctypes.data
        self.q, self.dq = data.qpos[self.qidx].copy(), np.empty(22)
        self.mechanics = (
            self.network,
            self.drive,
            self.q.ctypes.data,
            self.dq.ctypes.data,
            self.bias.ctypes.data,
            self.port,
            self.electric,
        )
        lib.hw_network_init(
            self.network, self.drive, self.q.ctypes.data, self.bias.ctypes.data, self.port
        )
        self.steps = self.saturated = 0
        self.codes = np.empty((frames * 8 + 64, 22, 6), dtype=np.uint16)
        self.imu = Imu(data, seed, len(self.codes), compass)
        self.ranger = Ranger(model, data, seed, len(self.codes))
        self.pads = None
        if hasattr(lib, "hw_pressure_sample"):
            lib.hw_pressure_sample.argtypes = [ptr, ptr]
            lib.hw_pressure_sample.restype = None
            self.pads = LoadCells(model, data, seed, len(self.codes))

    def measure(self, t, packet):
        if self.lib.hw_network_measure(
            self.network,
            self.port,
            self.imu.report.ctypes.data,
            self.imu.sample_us,
            t // 1000,
            packet.ctypes.data,
        ):
            raise RuntimeError("Expired actuator report")
        self.ranger.report(packet)
        if self.imu.compass:
            packet[0] |= 0x80000000

    def dispatch(self, tx, command, sample, response, timestamps):
        if self.lib.hw_unpack_commands(tx.ctypes.data, command.ctypes.data):
            raise RuntimeError("Malformed actuator command")
        # The gateway opens a transmit slot each cycle. Late commands retain
        # their measured completion time and all frames still queue on the bus.
        release = sample + max(response, self.tx_phase) + self.delay
        if self.lib.hw_network_dispatch(
            self.network,
            tx.ctypes.data,
            sample,
            release,
            timestamps.ctypes.data,
        ):
            raise RuntimeError("Actuator queue overflow")

    def advance(self, stop, capture=None):
        last = stop // DT_NS
        if not self.steps < last <= self.steps + 64:
            raise RuntimeError(
                f"Invalid virtual time {stop} after {self.steps} mechanical steps"
            )
        while self.steps < last:
            # The plant uses true joint motion solely as a physical transducer input.
            self.q[:] = self.data.qpos[self.qidx]
            self.dq[:] = self.data.qvel[self.vidx]
            if self.lib.hw_network_step(*self.mechanics):
                raise RuntimeError("Drive watchdog expired")
            self.data.ctrl[self.idx] = self.telemetry["actual"]
            self.saturated += self.telemetry["stats"][3] > 0
            self.codes[self.steps] = self.telemetry["codes"]
            mj.mj_step(self.model, self.data)
            if capture is not None:
                capture.sample()
            self.steps += 1
            self.imu.sample(self.steps)
            self.ranger.sample(self.steps)
            if self.pads is not None and not self.steps % 4:
                self.lib.hw_pressure_sample(self.network, self.pads.sample().ctypes.data)

    def save(self, out, support):
        extra = {}
        if self.pads is not None:
            extra["pressure_adc"] = self.pads.codes[: self.pads.count]
            extra["pressure_gain"] = self.pads.gain
        np.savez_compressed(
            out / "samples.npz",
            **extra,
            motor=self.codes[: self.steps],
            imu=self.imu.raw[: self.steps // 2],
            imu_bias=self.imu.bias,
            magnetometer=self.imu.mag_raw[: self.steps // 40],
            mag_bias=self.imu.mag_bias,
            support=support & 7,
            feature_contacts=support >> 3,
            range_mm=self.ranger.raw[: self.ranger.count],
        )
