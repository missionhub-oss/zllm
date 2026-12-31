# SPDX-License-Identifier: Apache-2.0

import json
import re
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from tools.rknpu_profile.parser import STATS_RE

TICKS_PER_US = 24
TRACKS = dict(enumerate(("VM0_CPU", "IPC", "VM1_CPU", "CMM_DMA", "AX_NPU", "HW_SNAP")))
OPS = dict(enumerate((
    "step_begin", "step_end", "vm0_tokenize", "vm0_draft", "rpc_tx_bell",
    "rpc_vm1_wake", "rpc_rx_bell", "embed_lookup", "mask_idx_prep", "npu_layer",
    "kv_copy", "cmm_flush", "cmm_inv", "npu_post", "sample_logits", "spec_verify",
    "hw_pmu_snap",
), 1))
ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
RECORD = re.compile(r"\b(PROF_META|PROF_HW|PROF_END|TR)(?:\s+|$)")
RATE = re.compile(
    r"\b(?:Generation|tg\d+|tg_tps|decode_tps)\s*[:=]\s*([\d.]+)", re.I
)
BENCH = re.compile(r"\[bench pp(\d+)/tg(\d+)\]")
GEN_COUNT = re.compile(r"\|\s*(\d+) tok,")
TOKEN_LINE = re.compile(
    r"(?:\b(?:gen_tokens|generated[ _]tokens|(?:generated[ _])?token[ _]ids)"
    r"|^\s*tokens)\s*[:=]\s*(.*)", re.I
)


@dataclass(frozen=True)
class ProfMeta:
    model: str
    layers: int
    hidden: int
    vocab: int
    kv_dim: int
    layer_bytes: tuple[int, ...]
    post_bytes: int
    kv_pos: int = 0

    def __post_init__(self):
        if self.layers <= 0 or len(self.layer_bytes) != self.layers:
            raise ValueError("layer_bytes count must equal layers")
        if min(self.hidden, self.vocab, self.kv_dim, self.kv_pos,
               self.post_bytes, *self.layer_bytes) < 0:
            raise ValueError("negative model field")


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    track: int
    op: str
    layer: int
    aux0: int
    aux1: int


@dataclass
class Step:
    step: int
    start: int
    end: int
    kv_pos: int
    events: list[Event]
    token_count: int = 1


@dataclass(frozen=True)
class ProfHW:
    step: int
    cycles: int
    inst: int
    l1d_refill: int
    l2d_refill: int
    cmm_kib: int
    npu_irqs: int
    ipc_irqs: int
    npu_freq_mhz: float | None = None
    npu_util_pct: float | None = None
    ddr_rd_bytes: int | None = None
    ddr_wr_bytes: int | None = None
    spec_rounds: int | None = None
    spec_accepted: int | None = None
    spec_drafted: int | None = None

    def __post_init__(self):
        if self.npu_freq_mhz is not None and not isfinite(self.npu_freq_mhz):
            raise ValueError("invalid NPU frequency")
        if self.npu_util_pct is not None and not 0 <= self.npu_util_pct <= 100:
            raise ValueError("invalid NPU utilization")
        if (self.spec_accepted is not None and self.spec_drafted is not None
                and self.spec_accepted > self.spec_drafted):
            raise ValueError("accepted count exceeds drafted count")

    @property
    def spec_acceptance_pct(self) -> float | None:
        if self.spec_accepted is None or not self.spec_drafted:
            return None
        return 100 * self.spec_accepted / self.spec_drafted


@dataclass(frozen=True)
class ProfEnd:
    vm0_events: int
    vm1_events: int
    overwritten: int


@dataclass
class ParsedLog:
    source: str
    meta: ProfMeta | None = None
    events: list[Event] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    hw: list[ProfHW] = field(default_factory=list)
    end: ProfEnd | None = None
    decode_tps: float | None = None
    tokens: list[int] | None = None
    workload: dict[str, int] = field(default_factory=dict)


def strip_ansi(line: str) -> str:
    return ANSI.sub("", line).rstrip("\r\n")


def token_ids(value) -> list[int]:
    if isinstance(value, str):
        if value.startswith("["):
            value = json.loads(value)
        else:
            value = [int(v) for v in value.replace(",", " ").split()]
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError("expected a list of token IDs")
    return value


def split_steps(events: list[Event], meta: ProfMeta | None) -> list[Step]:
    # VM rings can be dumped separately. Keep wire order for simultaneous markers.
    markers = [e for e in events if e.op in ("step_begin", "step_end")]
    steps = []
    begin = None
    pos = meta.kv_pos if meta else 0
    tx = None
    envelopes = []
    for event in events:
        if event.op == "rpc_tx_bell" and event.start == event.end:
            tx = event
        elif (event.op == "rpc_rx_bell" and event.start == event.end
              and tx and event.aux1 == tx.aux1):
            envelopes.append((tx.end, event.start))
            tx = None
    for event in markers:
        if event.op == "step_begin":
            begin = event
        elif begin is not None:
            if event.end > begin.start and begin.aux0 == event.aux0:
                count = event.aux1 or begin.aux1 or 1
                steps.append(Step(begin.aux0, begin.start, event.end, pos, [], count))
                pos += count
            begin = None

    # A batch has one pair of bells. Only its outer waits are IPC.
    index = 0
    for start, end in envelopes:
        while index < len(steps) and steps[index].start < start:
            index += 1
        first = index
        while index < len(steps) and steps[index].end <= end:
            if index > first:
                steps[index].start = steps[index - 1].end
            index += 1
        if first < index:
            head, tail = steps[first], steps[index - 1]
            head.events.append(Event(start, head.start, 1, "rpc_tx_bell", -1, 0, 0))
            tail.events.append(Event(tail.end, end, 1, "rpc_rx_bell", -1, 0, 0))
            head.start, tail.end = start, end

    index = 0
    for event in events:
        if event.op in ("step_begin", "step_end"):
            continue
        while index < len(steps) and steps[index].end <= event.start:
            index += 1
        for i in range(index, len(steps)):
            step = steps[i]
            if step.start >= event.end:
                break
            step.events.append(event)
    return steps


def _record(parsed: ParsedLog, kind: str, body: str):
    if kind == "TR":
        start, end, track, op, layer, aux0, aux1 = map(int, body.split())
        if (start < 0 or end < start or track not in TRACKS or op not in OPS
                or layer < -1 or min(aux0, aux1) < 0):
            raise ValueError("invalid trace record")
        parsed.events.append(Event(start, end, track, OPS[op], layer, aux0, aux1))
        return

    fields = dict(part.split("=", 1) for part in body.split())
    if kind == "PROF_META":
        if parsed.meta is not None:
            raise ValueError("multiple profiles in one capture")
        parsed.meta = ProfMeta(
            model=fields.pop("model"),
            layer_bytes=tuple(map(int, fields.pop("layer_bytes").split(","))),
            **{k: int(v) for k, v in fields.items()},
        )
    else:
        values = {k: float(v) if k in ("npu_freq_mhz", "npu_util_pct") else int(v)
                  for k, v in fields.items()}
        if any(v < 0 for v in values.values()):
            raise ValueError("negative counter")
        if kind == "PROF_HW":
            parsed.hw.append(ProfHW(**values))
        else:
            parsed.end = ProfEnd(**values)


def parse_log(path: Path) -> ParsedLog:
    parsed = ParsedLog(str(path))
    pending_tokens = None
    keyed_rate = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, raw in enumerate(stream, 1):
            line = strip_ansi(raw)
            try:
                if match := RECORD.search(line):
                    _record(parsed, match[1], line[match.end():])
                elif match := TOKEN_LINE.search(line):
                    if keyed_rate:
                        parsed.tokens = token_ids(match[1])
                        keyed_rate = False
                    else:
                        pending_tokens = token_ids(match[1])
                elif (stats := STATS_RE.search(line)) or (match := RATE.search(line)):
                    parsed.workload.clear()
                    if stats:
                        parsed.decode_tps = float(stats[8])
                        parsed.workload.update(pp=int(stats[2]), generated_count=int(stats[5]))
                    else:
                        parsed.decode_tps = float(match[1])
                        if bench := BENCH.search(line):
                            parsed.workload.update(pp=int(bench[1]), tg=int(bench[2]))
                        elif count := GEN_COUNT.search(line):
                            parsed.workload["generated_count"] = int(count[1])
                    parsed.tokens, pending_tokens = pending_tokens, None
                    keyed_rate = parsed.tokens is None and "_tps" in line.lower()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if pending_tokens is not None and parsed.decode_tps is None:
        parsed.tokens = pending_tokens
    parsed.events.sort(key=lambda e: e.start)
    parsed.steps = split_steps(parsed.events, parsed.meta)
    return parsed
