# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.axnpu_profile.bubbles import analyze
from tools.axnpu_profile.cli import (
    check_paths, compare, comparison_text, read_run, speedup_limit, throughput, write_json,
)
from tools.axnpu_profile.parser import TOKEN_LINE, parse_log, strip_ansi, token_ids

NUMBER = r"(\d+(?:\.\d+)?)"
RATE = r"(?:[ _](?:speed|tps|rate|throughput))?(?:\s*[:=]\s*|\s+)" + NUMBER
PREFILL = re.compile(r"\b(?:prefill|pp\d*)" + RATE, re.I)
DECODE = re.compile(r"\b(?:decode|generation|tg\d*|avg(?=\s+[\d.]+\s*(?:token|tok|t)s?/s))" + RATE, re.I)
TTFT = re.compile(r"\b(?:ttft|time to first token)(?:_ms)?\s*[:=]?\s*" + NUMBER + r"\s*(ms|s)?", re.I)
CMM = re.compile(r"\bcmm(?:[ _](?:usage|used|mib))?\s*[:=]?\s*" + NUMBER + r"\s*(KiB|MiB|GiB|MB|GB)?", re.I)
INPUT = re.compile(r"\binput (?:token num|tokens)\s*[:=]\s*(\d+)", re.I)
TEXT = re.compile(r"\b(?:generated[ _]text|output|response)\s*[:=]\s*(.*)", re.I)


def parse_official_log(path: Path, model: str | None = None) -> dict:
    result = dict(model=model or path.stem, prefill_tps=None, decode_tps=None,
                  ttft_ms=None, cmm_mib=None, generated_text=None, tokens=None)
    output = []
    collecting = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = strip_ansi(raw)
            if match := TOKEN_LINE.search(line):
                result["tokens"] = token_ids(match[1])
                continue
            if match := TEXT.search(line):
                result["generated_text"] = match[1]
                continue
            if match := INPUT.search(line):
                result["pp"] = int(match[1])
            if match := PREFILL.search(line):
                result["prefill_tps"] = float(match[1])
            if match := CMM.search(line):
                unit = (match[2] or "MiB").lower()
                factor = {"kib": 1 / 1024, "gib": 1024, "mb": 1e6 / 2**20, "gb": 1e9 / 2**20}
                result["cmm_mib"] = float(match[1]) * factor.get(unit, 1)
            if match := TTFT.search(line):
                seconds = (match[2] or "").lower() == "s"
                result["ttft_ms"] = float(match[1]) * (1000 if seconds else 1)
                collecting = True
            if match := DECODE.search(line):
                if result["decode_tps"] is not None:
                    raise ValueError("expected a single official run per log")
                result["decode_tps"] = float(match[1])
                collecting = False
            elif collecting and not (TTFT.search(line) or CMM.search(line) or PREFILL.search(line)):
                output.append(line)
    throughput(result)
    if result["generated_text"] is None:
        result["generated_text"] = "\n".join(output).strip("\n") or None
    if result["prefill_tps"] is None and result.get("pp") and result["ttft_ms"]:
        result["prefill_tps"] = 1000 * result["pp"] / result["ttft_ms"]
        result["prefill_source"] = "input_tokens_over_ttft"
    return result


def serial_run(path: Path) -> dict:
    parsed = parse_log(path)
    if parsed.decode_tps is None:
        return analyze(parsed)
    result = dict(decode_tps=parsed.decode_tps, tokens=parsed.tokens, **parsed.workload)
    if parsed.meta:
        result["model"] = parsed.meta.model
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare AX650 greedy decode with official ax-llm")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parse-official-log", type=Path)
    mode.add_argument("--zllm-log", type=Path)
    mode.add_argument("--zllm-json", type=Path)
    parser.add_argument("--model", help="Model name for baseline lookup or import")
    parser.add_argument("--case", help="Select a named entry from runs")
    parser.add_argument("--official-baseline", "--official-json", "--official", type=Path)
    parser.add_argument("--prev-json", type=Path)
    parser.add_argument("--require-exact-tokens", action="store_true")
    parser.add_argument("--require-speedup", type=speedup_limit, default=2.0,
                        help="Minimum decode speedup (default 2.0)")
    parser.add_argument("--json-out", "--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.parse_official_log:
            check_paths([args.parse_official_log], [args.json_out])
            baseline = parse_official_log(args.parse_official_log, args.model)
            if args.case:
                baseline["case"] = args.case
            if args.json_out:
                write_json(args.json_out, baseline)
            else:
                print(json.dumps(baseline, indent=2, ensure_ascii=False, allow_nan=False))
            return 0

        run = serial_run(args.zllm_log) if args.zllm_log else read_run(args.zllm_json, args.case)
        path = args.official_baseline
        if not path:
            model = args.model or run.get("model")
            if not isinstance(model, str) or not model or Path(model).name != model:
                parser.error("specify --official-baseline or --model")
            path = ROOT / "baselines" / "ax650_official" / f"{model}.json"
        check_paths([path, args.zllm_json, args.zllm_log, args.prev_json], [args.json_out])
        previous = read_run(args.prev_json, args.case) if args.prev_json else None
        metrics = compare(run, read_run(path, args.case), previous)
        failures = []
        if metrics["speedup"] < args.require_speedup:
            failures.append(f"required speedup {args.require_speedup:g}x")
        if args.require_exact_tokens and metrics["token_exact_match"] != 100:
            failures.append("complete matching token IDs required")
        verdict = "FAIL" if failures else "PASS"
        metrics.update(verdict=verdict, failures=failures)
        if args.json_out:
            write_json(args.json_out, metrics)
        print(f"**{verdict}**", comparison_text(metrics), *failures)
        return int(bool(failures))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
