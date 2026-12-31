import ctypes as ct

import mujoco as mj
import numpy as np
from build import WORK
from vqf import VQF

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
    def __init__(self, data, seed, duration):
        self.gyro = data.sensor("imu_gyro").data
        self.acc = data.sensor("imu_acc").data
        self.ahrs = VQF(0.001, tauAcc=3.0)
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
            if step % 10 == 0:
                self.value[:4] = np.rint(self.ahrs.getQuat6D() * 16384) / 16384
                self.value[4:] = sample
        elif step % 10 == 1 and step > 1:
            self.report[:] = self.value
            self.sample_us = (step - 1) * 500


class Instruments:
    def __init__(self, params, model, data, idx, electric, seed, reference):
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
        lib.hw_drive_home(self.drive, reference[0, :22].ctypes.data)
        self.model, self.data, self.idx = model, data, idx
        self.qidx, self.vidx = 7 + idx, 6 + idx
        self.bias = np.radians(params["encoder_bias_deg"])
        self.delay = round(params["bus_delay_us"] * 1000)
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
        self.imu = Imu(data, seed, len(self.codes))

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

    def dispatch(self, tx, command, sample, response, timestamps):
        if self.lib.hw_unpack_commands(tx.ctypes.data, command.ctypes.data):
            raise RuntimeError("Malformed actuator command")
        if self.lib.hw_network_dispatch(
            self.network,
            tx.ctypes.data,
            sample,
            sample + response + self.delay,
            timestamps.ctypes.data,
        ):
            raise RuntimeError("Actuator queue overflow")

    def advance(self, stop):
        last = stop // DT_NS
        if not self.steps < last <= self.steps + 64:
            raise RuntimeError(f"Invalid virtual time {stop} after {self.steps} mechanical steps")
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
            self.steps += 1
            self.imu.sample(self.steps)

    def save(self, out):
        np.savez_compressed(
            out / "samples.npz",
            motor=self.codes[: self.steps],
            imu=self.imu.raw[: self.steps // 2],
            imu_bias=self.imu.bias,
        )
