import ctypes as ct
import json
import mmap
import os
import socket
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from build import MOTIONS, Motion

ABI = 0x574C4B34
LEGACY_ABI = 0x574C4B33
PAGE_OFFSET = 0x10000000
IO_SIZE = 1 << 20
CAMERA_PORT = 0x102000
CAMERA_DMA = 0x200000
CAMERA_SLOT = 0x10000
OBSERVATION = 108
NAVIGATION_FIELDS = (
    "width_mm",
    "filtered_mm",
    "grade_mrad",
    "motion",
    "requested_run",
    "stage",
    "reason",
    "switches",
    "reference_sample",
    "bearing_mrad",
    "obstacle_mm",
)
MOTION_LOG_MODES = ("auto", "circuit", "jump", "roll", "step")
TRACE_OFFSET = 4096
HEADER = struct.Struct("<6I2Q65s")
PERIOD_NS = 4_000_000
SHELL_NS = 250_000_000
START_NS = 500_000_000
ENGINES = {
    "icount": ["-accel", "tcg,thread=single", "-icount", "shift=4,align=off,sleep=off"],
    "tcg": ["-accel", "tcg,thread=single"],
    "mttcg": ["-accel", "tcg,thread=multi"],
}


class Native:
    def __init__(self, work, reference, mode="walk", *, timing=None, camera="off"):
        self.transport = work / "transport.so"
        self.frames = ct.CDLL(str(self.transport))
        self.frames.hw_sensors.argtypes = [ct.c_void_p] * 2
        self.frames.hw_commands.argtypes = [ct.c_void_p] * 2
        self.frames.hw_commands.restype = None
        self.words = (
            self.frames.hw_sensor_words() if hasattr(self.frames, "hw_sensor_words") else 81
        )
        self.library = ct.CDLL(str(work / "control.so"))
        self.online = isinstance(reference, Motion) and reference.recorded is None
        self.library.hw_control.argtypes = [ct.c_void_p] * (3 if self.online else 4)
        self.library.hw_control.restype = None
        self.library.hw_state_size.restype = ct.c_size_t
        self.state = ct.create_string_buffer(self.library.hw_state_size())
        self.automatic = mode in ("auto", "circuit")
        self.motion_log = mode in MOTION_LOG_MODES
        self.width_mm = 0
        self.bearing_mrad = 0
        if self.automatic:
            self.library.hw_set_corridor.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32]
            self.library.hw_set_corridor.restype = None
            self.library.hw_corridor.argtypes = [ct.c_void_p] * 3
            self.library.hw_corridor.restype = ct.c_int32
        if self.motion_log:
            self.library.hw_motion_report.argtypes = [ct.c_void_p, ct.c_void_p]
            self.library.hw_motion_report.restype = None
        self.compass = hasattr(self.library, "hw_use_compass") and bool(
            self.library.hw_use_compass(MOTIONS.index(mode))
        )
        if mode != "walk" or hasattr(self.library, "hw_initial"):
            self.library.hw_set_mode.argtypes = [ct.c_void_p, ct.c_uint32]
            self.library.hw_set_mode.restype = ct.c_uint32
            if self.library.hw_set_mode(self.state, MOTIONS.index(mode)) != len(reference):
                raise ValueError("Unexpected motion length")
        self.reference = reference
        source = reference.recorded if isinstance(reference, Motion) else reference
        self.reference_data = source.ctypes.data if source is not None else None
        self.timing = timing
        self.clocks = {"source": "offline fixed step"}
        self.elapsed_ns = 0
        self.camera = camera
        self.view = np.zeros(10, "<i4")
        if camera != "off":
            self.library.hw_set_view.argtypes = [ct.c_void_p] * 2
            self.library.hw_set_view.restype = None
            self.library.hw_see.argtypes = [ct.c_void_p] * 3
            self.library.hw_see.restype = None

    def see(self, sequence, captured_us, pixels, sample):
        if (
            sample.dtype != np.float32
            or sample.shape != (self.words,)
            or not sample.flags.c_contiguous
        ):
            raise ValueError("Expected one complete device observation")
        self.view[:2] = sequence, captured_us
        self.library.hw_see(pixels.ctypes.data, sample.ctypes.data, self.view.ctypes.data)
        if self.automatic:
            bearing = ct.c_int32()
            self.width_mm = self.library.hw_corridor(
                pixels.ctypes.data, sample.ctypes.data, ct.byref(bearing)
            )
            self.bearing_mrad = bearing.value

    def navigation_report(self, row):
        self.library.hw_motion_report(self.state, row.ctypes.data)

    def exchange(self, index, report, tx, obs):
        if int(report[0]) >> 31 != self.compass:
            raise RuntimeError("Unexpected IMU report mode")
        if self.compass:
            report = report.copy()
            report[0] &= 0x7FFFFFFF
        if self.frames.hw_sensors(report.ctypes.data, obs.ctypes.data):
            raise RuntimeError("Malformed sensor packet")
        out = np.empty(66, np.float32)
        before = time.monotonic_ns()
        self.apply(obs, out)
        self.frames.hw_commands(out.ctypes.data, tx.ctypes.data)
        if self.timing is not None:
            deadlines, latency = self.timing
            self.elapsed_ns = int(deadlines[index])
            return (time.monotonic_ns() - before) / 1000, 0, int(latency[index])
        self.elapsed_ns += PERIOD_NS
        return (time.monotonic_ns() - before) / 1000, 0, 0

    def apply(self, obs, out):
        if self.camera == "assist":
            self.library.hw_set_view(self.state, self.view.ctypes.data)
            if self.automatic:
                self.library.hw_set_corridor(self.state, self.width_mm, self.bearing_mrad)
        if self.online:
            self.library.hw_control(self.state, obs.ctypes.data, out.ctypes.data)
        else:
            self.library.hw_control(
                self.state, self.reference_data, obs.ctypes.data, out.ctypes.data
            )


class Board:
    def __init__(
        self,
        stack: ExitStack,
        work,
        run,
        binary,
        frames,
        policy_id,
        mode="walk",
        camera="off",
        *,
        engine="icount",
        probe=None,
    ):
        self.io = ct.CDLL(str(work / "transport.so"))
        self.words = self.io.hw_sensor_words() if hasattr(self.io, "hw_sensor_words") else 81
        self.camera_offset = OBSERVATION + self.words * 4
        common = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
        self.io.hw_submit.argtypes = common + [ct.c_uint32]
        self.io.hw_receive.argtypes = common + [ct.c_void_p]
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=work)))
        self.run = run
        self.automatic = mode in ("auto", "circuit")
        self.motion_log = mode in MOTION_LOG_MODES
        self.engine = engine
        self.clocks = {"source": "QEMU_CLOCK_VIRTUAL", "engine": engine}
        self.stops = 0
        with (tmp / "ram").open("w+b") as ram:
            ram.truncate(2 << 30)
            self.mapping = stack.enter_context(
                mmap.mmap(ram.fileno(), CAMERA_DMA + 2 * CAMERA_SLOT, offset=PAGE_OFFSET)
            )
        self.pointer = ct.addressof(ct.c_char.from_buffer(self.mapping))
        self.port = self.pointer + IO_SIZE
        log = stack.enter_context((run / "uart.log").open("wb"))
        command = [
            str(binary),
            "-S",
            "-object",
            "memory-backend-file,id=dram,size=2G,mem-path=ram,share=on",
            "-machine",
            "ax650x-pyramid,memory-backend=dram",
            "-cpu",
            "cortex-a55",
            "-smp",
            "8",
            "-m",
            "2G",
            *ENGINES[engine],
            "-nic",
            "none",
            "-display",
            "none",
            "-monitor",
            "none",
            "-qmp",
            "unix:qmp,server=on,wait=off",
            "-serial",
            "stdio",
            "-no-reboot",
            "-kernel",
            str(work / "firmware/zephyr/zephyr.elf"),
        ]
        for bus in range(4):
            command.extend(["-object", f"can-bus,id=walkcan{bus}"])
        if probe is not None:
            command.extend(["-plugin", probe])
        self.clocks["command"] = [
            Path(arg).name if Path(arg).is_absolute() else arg for arg in command
        ]
        self.started = time.monotonic_ns()
        self.proc = subprocess.Popen(
            command,
            cwd=tmp,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "TMPDIR": str(tmp)},
        )
        stack.callback(self._stop)
        self.qmp = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        self.qmp.settimeout(10 if engine == "tcg" else 5)
        until = time.monotonic() + 15
        while True:
            try:
                self.qmp.connect(str(tmp / "qmp"))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if self.proc.poll() is not None or time.monotonic() > until:
                    raise RuntimeError(
                        f"QMP unavailable, see {self.run / 'uart.log'}"
                    ) from None
                time.sleep(0.005)
        self.reader = stack.enter_context(self.qmp.makefile("rb"))
        if "QMP" not in json.loads(self.reader.readline()):
            raise RuntimeError("No QMP greeting")
        self.query("qmp_capabilities")
        # Arm a virtual deadline before the first instruction, including the idle boot interval.
        # Let all eight CPUs complete the serial TCG boot before the first pause.
        ready = self.advance_to(4_000_000_000 if engine == "tcg" else SHELL_NS)
        if engine != "icount":
            while not HEADER.unpack_from(self.mapping)[1] and ready < 12_000_000_000:
                ready = self.advance_to(ready + 250_000_000)
        self.clocks["shell_ready_ns"] = ready
        self._expect(1)
        abi, _, _, _, n, hz, _, _, identifier = HEADER.unpack_from(self.mapping)
        expected_abi = ABI if self.words == 85 else LEGACY_ABI
        if abi != expected_abi or not n or identifier.rstrip(b"\0").decode() != policy_id:
            raise RuntimeError("Firmware and host builds differ")
        self.hz = hz
        # QEMU ARM gt_get_countervalue() divides by an integer nanosecond period.
        self.tick_ns = 1_000_000_000 // hz
        self.clocks["tick_ns"] = self.tick_ns
        self.clocks["boot_wall_ns"] = time.monotonic_ns() - self.started
        self.clocks["timer_hz"] = hz
        # Give the UART an event loop turn for each byte before the idle CPUs
        # can advance the virtual clock directly to the first sensor deadline.
        command = "zllm gait start" + ("" if mode == "walk" else " " + mode)
        if camera != "off":
            command = f"zllm gait start {mode} {camera}"
        for n, byte in enumerate((command + "\r").encode("ascii"), 1):
            self.proc.stdin.write(bytes([byte]))
            self.proc.stdin.flush()
            deadline = SHELL_NS + n * PERIOD_NS if engine == "icount" else ready + PERIOD_NS
            ready = self.advance_to(deadline)
        self.origin = self.advance_to(max(START_NS, ready + 50_000_000))
        if engine != "icount":
            limit = self.origin + 2_000_000_000
            while HEADER.unpack_from(self.mapping)[1] == 1 and self.origin < limit:
                self.origin = self.advance_to(self.origin + 250_000_000)
        self._expect(2)
        if HEADER.unpack_from(self.mapping)[4] != frames:
            raise RuntimeError("Firmware selected the wrong motion")
        if engine == "icount":
            self.clocks["start_icount"] = self.query("query-replay")["icount"]
        self.clocks["virtual_start_ns"] = self.origin
        self.elapsed_ns = 0

    def publish_frame(self, number, captured_us, pixels):
        height, width, channels = pixels.shape
        if channels != 3 or pixels.dtype != np.uint8 or pixels.nbytes > CAMERA_SLOT - 20:
            raise ValueError("Expected packed RGB888")
        start = CAMERA_PORT + 20
        self.mapping[start : start + pixels.nbytes] = memoryview(pixels).cast("B")
        struct.pack_into(
            "<4I", self.mapping, CAMERA_PORT + 4, captured_us, width, height, pixels.nbytes
        )
        struct.pack_into("<I", self.mapping, CAMERA_PORT, number)

    def navigation_report(self, row):
        row[:] = np.frombuffer(
            self.mapping, "<i4", len(NAVIGATION_FIELDS), self.camera_offset + 88
        )

    def camera_report(self, log, previous, frames):
        log[:] = np.frombuffer(self.mapping, "<i4", 20, self.camera_offset)
        sequence, slot = int(log[0]), int(log[18])
        if sequence and sequence != previous:
            if not 1 <= sequence <= len(frames) or slot not in (0, 1):
                raise RuntimeError("Invalid DMA completion")
            start = CAMERA_DMA + slot * CAMERA_SLOT
            pixels = frames[sequence - 1]
            if self.mapping[start : start + pixels.nbytes] != memoryview(pixels).cast("B"):
                raise RuntimeError(f"Camera DMA mismatch at frame {sequence}")

    def _stop(self):
        self.proc.stdin.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def _expect(self, state):
        if struct.unpack_from("<I", self.mapping, 4)[0] != state:
            raise RuntimeError(f"Missing firmware state {state}, see {self.run / 'uart.log'}")

    def _read(self):
        response = json.loads(self.reader.readline())
        if response.get("event") == "STOP":
            self.stops += 1
        if "error" in response:
            raise RuntimeError(f"QEMU needs the AX650 clock patch: {response['error']}")
        return response

    def query(self, name, **kwargs):
        command = {"execute": name, "arguments": kwargs}
        self.qmp.sendall(json.dumps(command).encode() + b"\n")
        while True:
            response = self._read()
            if "event" not in response:
                return response.get("return")

    def clock(self):
        return self.query("qom-get", path="/machine", property="virtual-clock-ns")

    def advance_to(self, deadline):
        self.query("qom-set", path="/machine", property="sync-deadline-ns", value=deadline)
        before = self.stops
        self.query("cont")
        while self.stops == before:
            self._read()
        now = self.clock()
        if now < deadline or now - deadline >= PERIOD_NS * 4:
            raise RuntimeError(f"Unexpected virtual stop at {now}, deadline {deadline}")
        return now

    def exchange(self, index, report, tx, obs):
        seq = index + 1
        count, remainder = divmod(len(report) - 16, 3)
        if (
            remainder
            or report.dtype != np.uint32
            or not report.flags.c_contiguous
            or self.io.hw_submit(self.pointer, self.port, seq, report.ctypes.data, count)
        ):
            raise RuntimeError(f"Unexpected input sequence {seq}")
        sample = self.origin + self.elapsed_ns
        for _ in range(4):
            deadline = self.origin + (1 + self.elapsed_ns // PERIOD_NS) * PERIOD_NS
            self.elapsed_ns = self.advance_to(deadline) - self.origin
            ret = self.io.hw_receive(
                self.pointer, self.port, seq, obs.ctypes.data, tx.ctypes.data
            )
            if ret < 0:
                raise RuntimeError(
                    f"AX650 peripheral error at {seq}, see {self.run / 'uart.log'}"
                )
            if ret == 1:
                start, end = struct.unpack_from("<QQ", self.mapping, 24)
                latency = end * self.tick_ns - sample
                if not -50 <= latency <= self.origin + self.elapsed_ns - sample + 50:
                    raise RuntimeError(
                        f"Inconsistent clocks: sample={sample} guest={start}:{end}"
                        f" virtual={self.origin + self.elapsed_ns} latency={latency} ns"
                    )
                return (end - start) * self.tick_ns / 1000, start, max(0, latency)
        raise RuntimeError(f"Control timeout at {seq}, see {self.run / 'uart.log'}")

    def finish(self, count):
        if HEADER.unpack_from(self.mapping)[4] == count:
            self._expect(3)
        self.clocks["virtual_stop_ns"] = self.clock()
        if self.engine == "icount":
            self.clocks["stop_icount"] = self.query("query-replay")["icount"]
        self.clocks["wall_total_ns"] = time.monotonic_ns() - self.started
        magic, version, size, capacity, head, total, dropped = struct.unpack_from(
            "<4sHHIIQQ", self.mapping, TRACE_OFFSET
        )
        if (
            (magic, version, size, total, dropped) != (b"TLG1", 1, 32, count, 0)
            or not capacity
            or head != count % capacity
        ):
            raise RuntimeError("Incomplete Zephyr telemetry")
        data = self.mapping[TRACE_OFFSET : TRACE_OFFSET + 32 + size * capacity]
        actual = np.ndarray(count, dtype="<u4", buffer=data, offset=48, strides=(size,))
        if not np.array_equal(actual, np.arange(1, count + 1)):
            raise RuntimeError("TLG1 sequence mismatch")
        (self.run / "zephyr.tlg").write_bytes(data)
