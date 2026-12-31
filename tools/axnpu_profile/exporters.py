# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from html import escape

from .parser import TICKS_PER_US, TRACKS, ParsedLog, Step
from .roofline import roofline


def to_chrome_trace(parsed: ParsedLog) -> dict:
    rows = [
        dict(ph="M", name="thread_name", pid=1, tid=i, args={"name": name})
        for i, name in TRACKS.items()
    ]
    for event in parsed.events:
        row = dict(name=event.op, pid=1, tid=event.track, ts=event.start / TICKS_PER_US,
                   args=dict(layer=event.layer, aux0=event.aux0, aux1=event.aux1))
        if event.end == event.start:
            row.update(ph="i", s="t")
        else:
            row.update(ph="X", dur=(event.end - event.start) / TICKS_PER_US)
        rows.append(row)

    snapshots = {hw.step: hw for hw in parsed.hw}
    for step in parsed.steps:
        counters = {}
        hw = snapshots.get(step.step)
        if parsed.meta:
            duration = (step.end - step.start) / TICKS_PER_US
            roof = roofline(parsed.meta, duration, {}, step.kv_pos, hw=hw)
            counters["DDR_GBps"] = roof["eff_gbps"]
            counters["DDR_read_GBps"] = roof.get("ddr_rd_gbps")
            counters["DDR_write_GBps"] = roof.get("ddr_wr_gbps")
            counters["DDR_read_amplification"] = roof.get("ddr_read_amplification")
        if hw:
            counters["CMM_MiB"] = hw.cmm_kib / 1024
            counters["IPC_L1D_refill"] = hw.l1d_refill
            counters["NPU_MHz"] = hw.npu_freq_mhz
            counters["NPU_util_pct"] = hw.npu_util_pct
            counters["spec_verify_acceptance_pct"] = hw.spec_acceptance_pct
        for name, value in counters.items():
            if value is None:
                continue
            rows.append(dict(ph="C", pid=1, tid=5, name=name, ts=step.end / TICKS_PER_US,
                             args={"value": value}))
    return {"traceEvents": rows, "displayTimeUnit": "ms"}


def to_json_report(analysis: dict) -> dict:
    report = dict(analysis)
    report["meta"] = asdict(analysis["meta"])
    report["hw"] = [{k: v for k, v in asdict(hw).items() if v is not None}
                    for hw in analysis["hw"]]
    if analysis["end"]:
        report["end"] = asdict(analysis["end"])
    return report


def _timeline(step: Step) -> str:
    lanes = [[] for _ in TRACKS]
    for event in step.events:
        start, end = max(step.start, event.start), min(step.end, event.end)
        left = 100 * (start - step.start) / (step.end - step.start)
        width = 100 * (end - start) / (step.end - step.start)
        title = f"{event.op} · {event.layer} · {(end - start) / TICKS_PER_US:.3f} µs"
        lanes[event.track].append(
            f'<i title="{title}" style="left:{left:.6f}%;width:{width:.6f}%"></i>'
        )
    return "".join(
        f'<div class="lane"><b>{name}</b><div>{"".join(lanes[i])}</div></div>'
        for i, name in TRACKS.items()
    )


def _acceptance_text(spec: dict) -> str:
    rate = spec["acceptance_pct"]
    return f"{rate:.2f}%" if rate is not None else "N/A"


def step_metrics_text(row: dict) -> str:
    roof = row["roofline"]
    nominal = "nominal " if "ddr_rd_gbps" in roof else ""
    lines = [f"  {nominal}eff_gbps={roof['eff_gbps']:.3f} "
             f"utilization_pct={roof['utilization_pct']:.2f} "
             f"lower_bound_ms={roof['lower_bound_ms']:.3f}"]
    measured = []
    if "ddr_rd_gbps" in roof:
        measured.append(f"ddr_rd_gbps={roof['ddr_rd_gbps']:.3f}")
        ratio = roof["ddr_read_amplification"]
        factor = f"{ratio:.3f}x" if ratio is not None else "N/A"
        measured.append(f"ddr_read_amplification={factor}")
    if "ddr_wr_gbps" in roof:
        measured.append(f"ddr_wr_gbps={roof['ddr_wr_gbps']:.3f}")
    for name in ("npu_freq_mhz", "npu_util_pct"):
        if name in row:
            measured.append(f"{name}={row[name]:g}")
    if measured:
        lines.append("  measured " + " ".join(measured))
    if spec := row.get("spec_verify"):
        rounds = f" rounds={spec['rounds']}" if spec["rounds"] is not None else ""
        lines.append(f"  spec_verify acceptance={_acceptance_text(spec)} "
                     f"accepted={spec['accepted']} drafted={spec['drafted']}{rounds}")
    return "\n".join(lines)


def _hardware_html(row: dict) -> str:
    roof = row["roofline"]
    metrics = []
    if "ddr_rd_gbps" in roof:
        metrics.append(f"DDR read {roof['ddr_rd_bytes']:,} bytes ({roof['ddr_rd_gbps']:.3f} GB/s)")
        ratio = roof["ddr_read_amplification"]
        metrics.append("Read amplification " + (f"{ratio:.3f}×" if ratio is not None else "N/A"))
    if "ddr_wr_gbps" in roof:
        metrics.append(f"DDR write {roof['ddr_wr_bytes']:,} bytes ({roof['ddr_wr_gbps']:.3f} GB/s)")
    if "npu_freq_mhz" in row:
        metrics.append(f"NPU clock {row['npu_freq_mhz']:g} MHz")
    if "npu_util_pct" in row:
        metrics.append(f"NPU utilization {row['npu_util_pct']:.2f}%")
    if spec := row.get("spec_verify"):
        rounds = f", {spec['rounds']} rounds" if spec["rounds"] is not None else ""
        metrics.append(f"spec_verify acceptance {_acceptance_text(spec)} "
                       f"({spec['accepted']}/{spec['drafted']}{rounds})")
    return "<p>" + " · ".join(metrics) + "</p>" if metrics else ""


def to_html_report(parsed: ParsedLog, analysis: dict) -> str:
    model = escape(parsed.meta.model)
    tps = analysis["decode_tps"]
    html = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AX650 · {model}</title>
<style>
body{{font:15px system-ui;color:#183044;background:#f2f6fa;margin:3% auto;width:94%;max-width:1150px}}
details{{background:white;border:1px solid #cedce9;padding:1.3em;margin:1em 0;border-radius:10px;overflow:auto}}
summary{{cursor:pointer;font-weight:650}}h3{{color:#16665f}}
.lane{{display:grid;grid-template-columns:100px 1fr;font:13px monospace;margin:4px 0}}
.lane div{{position:relative;background:#edf2f6}}i{{position:absolute;min-width:1px;height:100%;background:#466dab}}
.lane:nth-child(5) i{{background:#008779}}table{{width:100%;border-collapse:collapse;text-align:right}}
td,th{{padding:.5em;border-bottom:1px solid #edf2f6;font-variant-numeric:tabular-nums}}
th:first-child{{text-align:left}}progress{{width:100%;accent-color:#008779}}
</style><body><h1>AX650 · {model}</h1>
<p>{f'{tps:.3f} tok/s' if tps else 'No decode steps'} · {analysis['mean_step_ms']:.3f} ms/step ·
{analysis['bubble_pct']:.2f}% idle</p>"""]
    if "speedup" in analysis:
        html.append(f"<p>Speedup {analysis['speedup']:.3f}× · "
                    f"Time to save for 2× {analysis['budget_to_2x_ms']:+.3f} ms</p>")
    for index, (step, row) in enumerate(zip(parsed.steps, analysis["steps"])):
        roof = row["roofline"]
        maximum = max(row["per_layer_us"].values()) or 1
        html.append(f"""<details{' open' if index == 0 else ''}>
<summary>Step {step.step} · {row['total_us']:.3f} µs · {row['bubble_pct']:.2f}% idle</summary>
<h3>Timeline</h3><section>{_timeline(step)}</section>
<h3>Roofline</h3><p>Nominal read {roof['read_bytes']:,} bytes · {roof['eff_gbps']:.3f} GB/s ·
{roof['utilization_pct']:.2f}% of {roof['sustained_gbps']} GB/s ·
Minimum {roof['lower_bound_ms']:.3f} ms</p>
{_hardware_html(row)}
<table><thead><tr><th>Layer</th><th>Time</th><th>µs</th><th>Read bytes</th>
<th>GB/s</th><th>Utilization</th></tr></thead><tbody>""")
        for name, item in roof["per_layer"].items():
            duration = item["duration_us"]
            bw = f"{item['eff_gbps']:.3f}" if duration else "N/A"
            util = f"{item['utilization_pct']:.2f}%" if duration else "N/A"
            html.append(f'<tr><th>{name}</th><td><progress max="{maximum}" value="{duration}">'
                        f'</progress></td><td>{duration:.3f}</td><td>{item["read_bytes"]:,}</td>'
                        f'<td>{bw}</td><td>{util}</td></tr>')
        html.append("</tbody></table></details>")
    html.append("</body></html>")
    return "\n".join(html)
