# SPDX-License-Identifier: Apache-2.0

from collections import Counter, defaultdict
from heapq import nlargest

from .parser import TICKS_PER_US, Event, ParsedLog, Step
from .roofline import roofline

# Prefer the specific inner operation over an enclosing RPC wait.
GAP_OPS = ("cmm_inv", "kv_copy", "cmm_flush", "mask_idx_prep",
           "sample_logits", "embed_lookup", "ipc", "unattributed")


def _layer(event: Event) -> str:
    return "post" if event.op == "npu_post" else f"L{event.layer}"


def _us(counts: dict) -> dict:
    return {k: v / TICKS_PER_US for k, v in counts.items()}


def analyze_step(step: Step, layers: int) -> dict:
    edges = defaultdict(list)
    edges[step.start] = []
    edges[step.end] = []
    for i, event in enumerate(step.events):
        start, end = max(step.start, event.start), min(step.end, event.end)
        if start < end:
            edges[start].append((i, True))
            edges[end].append((i, False))

    busy = dict.fromkeys([f"L{i}" for i in range(layers)] + ["post"], 0)
    gaps = []
    totals = dict.fromkeys(GAP_OPS, 0)
    covered = Counter()
    running = Counter()
    npu = {}
    cpu = overlap = 0
    previous = None
    last = step.start
    for now, changes in sorted(edges.items()):
        duration = now - last
        if npu:
            # Charge overlapping NPU spans only once.
            previous = next(iter(npu.values()))
            busy[previous] += duration
            if cpu:
                overlap += duration
        elif duration:
            owner = next((op for op in GAP_OPS if running[op]), "unattributed")
            covered[owner] += duration
            totals[owner] += duration
        for i, entering in changes:
            event = step.events[i]
            delta = 1 if entering else -1
            if event.track == 4 and event.op in ("npu_layer", "npu_post"):
                if entering:
                    name = _layer(event)
                    if name not in busy:
                        raise ValueError(f"invalid NPU layer {name}")
                    npu[i] = name
                else:
                    del npu[i]
            else:
                if event.track in (0, 2):
                    cpu += delta
                op = "ipc" if event.track == 1 or event.op.startswith("rpc_") else event.op
                running[op] += delta
        if npu and covered:
            if previous is not None:
                ticks = sum(covered.values())
                gaps.append(dict(step=step.step, left=previous, right=next(iter(npu.values())),
                                 at_us=(now - ticks) / TICKS_PER_US, duration_us=ticks / TICKS_PER_US,
                                 gap_us=_us(covered)))
            covered.clear()
        last = now

    span = step.end - step.start
    active = sum(busy.values())
    return dict(
        step=step.step, kv_pos=step.kv_pos, token_count=step.token_count,
        total_us=span / TICKS_PER_US,
        npu_active_us=active / TICKS_PER_US,
        npu_layers_us=(active - busy["post"]) / TICKS_PER_US,
        npu_post_us=busy["post"] / TICKS_PER_US,
        bubble_us=(span - active) / TICKS_PER_US, bubble_pct=100 * (span - active) / span,
        cpu_overlap_us=overlap / TICKS_PER_US, gap_us=_us(totals),
        per_layer_us=_us(busy), top_gaps=gaps,
    )


def analyze(parsed: ParsedLog, top_n: int = 5, official_tps: float | None = None) -> dict:
    if not parsed.steps or not parsed.meta:
        raise ValueError("profile requires PROF_META and a complete step")
    if top_n < 0:
        raise ValueError("top must be nonnegative")
    steps = [analyze_step(step, parsed.meta.layers) for step in parsed.steps]
    snapshots = {hw.step: hw for hw in parsed.hw}
    gaps = []
    for step in steps:
        hw = snapshots.get(step["step"])
        step["roofline"] = roofline(parsed.meta, step["total_us"], step["per_layer_us"],
                                    step["kv_pos"], official_tps, hw=hw)
        if hw is not None:
            if hw.npu_freq_mhz is not None:
                step["npu_freq_mhz"] = hw.npu_freq_mhz
            if hw.npu_util_pct is not None:
                step["npu_util_pct"] = hw.npu_util_pct
            if hw.spec_drafted is not None and hw.spec_accepted is not None:
                step["spec_verify"] = dict(rounds=hw.spec_rounds, accepted=hw.spec_accepted,
                                           drafted=hw.spec_drafted, acceptance_pct=hw.spec_acceptance_pct)
        step["top_gaps"] = nlargest(top_n, step["top_gaps"], key=lambda g: g["duration_us"])
        gaps.extend(step["top_gaps"])
    total = sum(s["total_us"] for s in steps)
    decode = [s for s in steps if s["step"] > 0 or s["token_count"] == 1]
    decode_tokens = sum(s["token_count"] for s in decode)
    tps = parsed.decode_tps
    if tps is None and decode and decode_tokens:
        tps = decode_tokens * 1e6 / sum(s["total_us"] for s in decode)
    return dict(
        source=parsed.source, meta=parsed.meta, model=parsed.meta.model,
        total_events=len(parsed.events), hw=parsed.hw, end=parsed.end, tokens=parsed.tokens,
        decode_tps=tps, decode_steps=len(decode),
        throughput_source="serial" if parsed.decode_tps is not None else "trace",
        steps=steps, top_gaps=nlargest(top_n, gaps, key=lambda g: g["duration_us"]),
        mean_step_ms=total / len(steps) / 1000,
        bubble_pct=100 * sum(s["bubble_us"] for s in steps) / total,
        **parsed.workload,
    )
