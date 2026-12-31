# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import math
from pathlib import Path

from .bubbles import analyze
from .exporters import step_metrics_text, to_chrome_trace, to_html_report, to_json_report
from .parser import parse_log, token_ids


def read_run(path: Path, case: str | None = None) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if "runs" in run:
        runs = run.pop("runs")
        if isinstance(runs, dict):
            if not all(isinstance(row, dict) for row in runs.values()):
                raise ValueError(f"{path}: invalid runs")
            runs = [dict(row, name=name) for name, row in runs.items()]
        if not isinstance(runs, list) or not all(isinstance(row, dict) for row in runs):
            raise ValueError(f"{path}: invalid runs")
        if case is not None:
            runs = [row for row in runs if row.get("name") == case]
        if len(runs) != 1:
            raise ValueError(f"{path}: select a single run with --case")
        run.update(runs[0])
        if "name" in runs[0]:
            run["case"] = runs[0]["name"]
    if case is not None and run.get("case", case) != case:
        raise ValueError(f"{path}: mismatched case")
    return run


def throughput(run: dict) -> float:
    for key in ("decode_tps", "tg_tps", "zllm_tg_tps"):
        value = run.get(key)
        if type(value) in (int, float) and math.isfinite(value) and value > 0:
            return value
    raise ValueError("expected positive decode_tps or tg_tps")


def _tokens(run: dict) -> list[int]:
    if run.get("greedy") is False or run.get("temperature", 0) != 0:
        return []
    for key in ("tokens", "token_ids", "generated_tokens", "generated_token_ids"):
        value = run.get(key)
        if value is not None and not isinstance(value, int):
            ids = token_ids(value)
            if run.get("generated_count", len(ids)) != len(ids):
                return []
            return ids
    return []


def compare(run: dict, official: dict | None, previous: dict | None = None) -> dict:
    if official is None and previous is None:
        return {}
    tps = throughput(run)
    result = {"zllm_tg_tps": tps}
    for reference in (official, previous):
        if reference is None:
            continue
        for key in ("model", "board", "case", "prompt", "prompt_id", "pp", "tg",
                    "context_length", "temperature", "greedy"):
            if key in reference and key in run and reference[key] != run[key]:
                raise ValueError(f"mismatched {key} in comparison")
    if official is not None:
        base = throughput(official)
        expected, actual = _tokens(official), _tokens(run)
        match = None
        if expected and actual:
            equal = sum(a == b for a, b in zip(expected, actual))
            match = 100 * equal / max(len(expected), len(actual))
        target = 1000 / (2 * base)
        result.update(official_tg_tps=base, speedup=tps / base, speedup_ratio=tps / base,
                      token_exact_match=match, target_2x_ms=target,
                      budget_to_2x_ms=1000 / tps - target)
    if previous is not None:
        prev = throughput(previous)
        result.update(delta_vs_prev=tps - prev, delta_vs_prev_pct=100 * (tps - prev) / prev)
    return result


def check_paths(inputs, outputs):
    seen = {path.resolve() for path in inputs if path}
    for path in outputs:
        if not path:
            continue
        target = path.resolve()
        if target in seen or (path.exists() and any(path.samefile(p) for p in seen if p.exists())):
            raise ValueError(f"output path must be distinct: {path}")
        seen.add(target)


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def speedup_limit(value: str) -> float:
    limit = float(value)
    if not math.isfinite(limit) or limit <= 0:
        raise argparse.ArgumentTypeError("speedup must be finite and positive")
    return limit


def comparison_text(metrics: dict) -> str:
    fields = []
    if "speedup" in metrics:
        match = metrics["token_exact_match"]
        tokens = "N/A" if match is None else f"{match:.4f}%"
        fields.extend([f"official_tg_tps={metrics['official_tg_tps']:.3f}",
                       f"zllm_tg_tps={metrics['zllm_tg_tps']:.3f}",
                       f"speedup={metrics['speedup']:.4f}x",
                       f"budget_to_2x_ms={metrics['budget_to_2x_ms']:+.4f}",
                       f"token_exact_match={tokens}"])
    if "delta_vs_prev" in metrics:
        fields.append(f"delta_vs_prev={metrics['delta_vs_prev']:+.3f} tok/s "
                      f"({metrics['delta_vs_prev_pct']:+.2f}%)")
    return " ".join(fields)


def _print_report(report: dict, per_layer: bool):
    tps = report["decode_tps"]
    print(f"AX650 {report['model']}", f"{tps:.3f} tok/s" if tps else "No decode steps")
    if report["end"] and report["end"].overwritten:
        print(f"Warning: overwritten={report['end'].overwritten}")
    for row in report["steps"]:
        roof = row["roofline"]
        print(f"step={row['step']} total_us={row['total_us']:.3f} "
              f"npu_active_us={row['npu_active_us']:.3f} bubble_us={row['bubble_us']:.3f} "
              f"bubble_pct={row['bubble_pct']:.2f} cpu_overlap_us={row['cpu_overlap_us']:.3f}")
        print("  gap_us", " ".join(f"{k}={v:.3f}" for k, v in row["gap_us"].items() if v))
        print(step_metrics_text(row))
        if per_layer:
            for name, layer in roof["per_layer"].items():
                print(f"  {name} npu_us={layer['duration_us']:.3f} read_bytes={layer['read_bytes']}")
    for gap in report["top_gaps"]:
        print(f"gap step={gap['step']} {gap['left']} to {gap['right']} "
              f"duration_us={gap['duration_us']:.3f}")
    if summary := comparison_text(report):
        print(summary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze AX650 profiler captures")
    parser.add_argument("log", type=Path)
    parser.add_argument("--official-baseline", type=Path)
    parser.add_argument("--prev-report", type=Path)
    parser.add_argument("--case", help="Select a named entry from runs in a baseline or report")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--per-layer", action="store_true")
    parser.add_argument("--chrome-out", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--html-out", type=Path)
    parser.add_argument("--require-speedup", type=speedup_limit)
    args = parser.parse_args(argv)
    if args.require_speedup is not None and not args.official_baseline:
        parser.error("--require-speedup requires --official-baseline")
    try:
        check_paths([args.log, args.official_baseline, args.prev_report],
                    [args.chrome_out, args.json_out, args.html_out])
        parsed = parse_log(args.log)
        base = read_run(args.official_baseline, args.case) if args.official_baseline else None
        prev = read_run(args.prev_report, args.case) if args.prev_report else None
        report = analyze(parsed, args.top, throughput(base) if base is not None else None)
        if args.case:
            report["case"] = args.case
        report.update(compare(report, base, prev))
        if args.chrome_out:
            write_json(args.chrome_out, to_chrome_trace(parsed))
        if args.json_out:
            write_json(args.json_out, to_json_report(report))
        if args.html_out:
            args.html_out.write_text(to_html_report(parsed, report), encoding="utf-8")
        _print_report(report, args.per_layer)
        if args.require_speedup is not None:
            passed = report["speedup"] >= args.require_speedup
            print("PASS" if passed else "FAIL", f"required={args.require_speedup:.3f}x")
            return int(not passed)
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
