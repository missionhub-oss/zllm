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
from build import MOTIONS

ABI = 0x574C4B32
PAGE_OFFSET = 0x10000000
IO_SIZE = 1 << 20
TRACE_OFFSET = 4096
HEADER = struct.Struct("<6I2Q65s")
PERIOD_NS = 4_000_000
SHELL_NS = 250_000_000
START_NS = 500_000_000


class Native:
    def __init__(self, work, reference, mode="walk", *, timing=None):
        self.transport = work / "transport.so"
        self.library = ct.CDLL(str(work / "control.so"))
        self.library.hw_control.argtypes = [ct.c_void_p] * 4
        self.library.hw_control.restype = None
        self.library.hw_state_size.restype = ct.c_size_t
        self.state = ct.create_string_buffer(self.library.hw_state_size())
        self.compass = hasattr(self.library, "hw_use_compass") and bool(
            self.library.hw_use_compass(MOTIONS.index(mode))
        )
        if mode != "walk":
            self.library.hw_set_mode.argtypes = [ct.c_void_p, ct.c_uint32]
            self.library.hw_set_mode.restype = ct.c_uint32
            if self.library.hw_set_mode(self.state, MOTIONS.index(mode)) != len(reference):
                raise ValueError("Unexpected motion length")
        self.reference = reference
        self.timing = timing
        self.clocks = {"source": "offline fixed step"}
        self.elapsed_ns = 0

    def exchange(self, index, report, tx, obs):
        if not hasattr(self, "frames"):
            self.frames = ct.CDLL(str(self.transport))
            self.frames.hw_sensors.argtypes = [ct.c_void_p] * 2
            self.frames.hw_commands.argtypes = [ct.c_void_p] * 2
            self.frames.hw_commands.restype = None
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
        self.library.hw_control(
            self.state, self.reference.ctypes.data, obs.ctypes.data, out.ctypes.data
        )


class Board:
    def __init__(self, stack: ExitStack, work, run, binary, frames, policy_id, mode="walk"):
        self.io = ct.CDLL(str(work / "transport.so"))
        common = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
        self.io.hw_submit.argtypes = common + [ct.c_uint32]
        self.io.hw_receive.argtypes = common + [ct.c_void_p]
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=work)))
        self.run = run
        self.clocks = {"source": "QEMU_CLOCK_VIRTUAL"}
        self.stops = 0
        with (tmp / "ram").open("w+b") as ram:
            ram.truncate(2 << 30)
            self.mapping = stack.enter_context(
                mmap.mmap(ram.fileno(), IO_SIZE + 4096, offset=PAGE_OFFSET)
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
            "-accel",
            "tcg,thread=single",
            "-icount",
            "shift=4,align=off,sleep=off",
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
        self.qmp.settimeout(5)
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
        self.clocks["shell_ready_ns"] = self.advance_to(SHELL_NS)
        self._expect(1)
        abi, _, _, _, n, hz, _, _, identifier = HEADER.unpack_from(self.mapping)
        if abi != ABI or not n or identifier.rstrip(b"\0").decode() != policy_id:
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
        for n, byte in enumerate((command + "\r").encode("ascii"), 1):
            self.proc.stdin.write(bytes([byte]))
            self.proc.stdin.flush()
            self.advance_to(SHELL_NS + n * PERIOD_NS)
        self.origin = self.advance_to(START_NS)
        self._expect(2)
        if HEADER.unpack_from(self.mapping)[4] != frames:
            raise RuntimeError("Firmware selected the wrong motion")
        self.clocks["start_icount"] = self.query("query-replay")["icount"]
        self.clocks["virtual_start_ns"] = self.origin
        self.elapsed_ns = 0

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
