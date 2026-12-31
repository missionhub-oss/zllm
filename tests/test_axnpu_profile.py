# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.axnpu_profile import analyze, parse_log
from tools.axnpu_profile.cli import compare
from tools.axnpu_profile.exporters import to_chrome_trace, to_html_report, to_json_report
from tools.axnpu_profile.parser import OPS, TRACKS, ProfMeta
from tools.axnpu_profile.roofline import roofline
from tools.axnpu_profile.spec_model import estimate, expected_tokens, optimize

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts/profile/analyze_ax650_profile.py"
BENCH = ROOT / "scripts/profile/bench_ax650_vs_official.py"

# Deterministic interval boundaries in ticks for conservation tests.
META = "PROF_META model=AX layers=2 hidden=8 vocab=16 kv_dim=4 layer_bytes=12000,24000 post_bytes=6000\n"
TRACE = META + """TR 0 0 2 1 65535 7 1
TR 0 24 2 8 65535 1 16
TR 24 48 2 9 65535 1 16
TR 48 120 4 10 0 0 0
TR 120 144 3 13 0 0 0
TR 144 192 2 11 0 0 0
TR 192 216 3 12 0 0 0
TR 240 336 4 10 1 0 0
TR 360 408 4 14 65535 0 0
TR 408 432 2 15 65535 0 0
TR 432 432 2 2 65535 7 1
TR 72 168 0 4 65535 0 0
TR 120 216 1 6 65535 0 0
TR 336 360 1 7 65535 0 0
PROF_HW step=7 cycles=96 inst=72 l1d_refill=12 l2d_refill=3 cmm_kib=1536 npu_irqs=3 ipc_irqs=2
PROF_END vm0_events=3 vm1_events=11 overwritten=0
"""

# Qwen3 0.6B AX8850 serial capture.
TOKENS = [
    32, 13940, 6500, 374, 264, 2613, 3311, 315, 4938, 1483, 311, 3553, 13814, 1483,
    821, 323, 11221, 311, 7949, 279, 1372, 315, 3039, 279, 13940, 702, 311, 7807,
    1105, 504, 1887, 4938, 13, 1084, 8609, 4628, 705, 8692, 553, 27572, 821, 429,
    374, 24758, 6157, 13,
]
SERIAL = ("GEN_TOKENS: " + " ".join(map(str, TOKENS)) +
          "\n[ AX8850 NPU | Prompt: 287.2 t/s (87.1 ms) | Generation: 20.0 t/s "
          "(2303.5 ms) | 46 tok, kv=73/2048, stop=eos ]\n")


class CaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def write(self, name, content):
        path = self.folder / name
        path.write_text(content if isinstance(content, str) else json.dumps(content),
                        encoding="utf-8")
        return path

    def parse(self, content=TRACE):
        return parse_log(self.write("serial.log", content))

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout if code != 2 else result.stderr


class ParserTests(CaptureTest):
    def test_wire_format(self):
        parsed = self.parse("\x1b[32muart:~$ " + TRACE.replace("model=", "\x1b[0mmodel="))
        self.assertEqual(parsed.meta.layer_bytes, (12000, 24000))
        self.assertEqual(parsed.hw[0].l2d_refill, 3)
        self.assertIsNone(parsed.hw[0].ddr_rd_bytes)
        self.assertIsNone(parsed.hw[0].npu_util_pct)
        self.assertIsNone(parsed.hw[0].spec_acceptance_pct)
        self.assertEqual(parsed.end.vm1_events, 11)
        self.assertEqual(parsed.events[0].op, "step_begin")
        self.assertEqual(parsed.events[4].start, 72)
        self.assertEqual(len(parsed.steps), 1)
        self.assertEqual(parsed.steps[0].step, 7)
        self.assertEqual(list(OPS), list(range(1, 18)))
        self.assertEqual(list(TRACKS.values()),
                         ["VM0_CPU", "IPC", "VM1_CPU", "CMM_DMA", "AX_NPU", "HW_SNAP"])

    def test_bad_records(self):
        for bad in ["TR 0 1 4 10", "TR 10 9 4 10 0 0 0", "TR 0 1 6 10 0 0 0",
                    "TR 0 1 0 18 0 0 0", META.replace("layers=2", "layers=3"),
                    "PROF_HW step=8", "PROF_END vm0_events=1 vm1_events=1 overwritten=-1"]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "serial.log:2"):
                self.parse("uart\n" + bad)

    def test_invalid_hardware_fields(self):
        for field in ("npu_freq_mhz=nan", "npu_util_pct=101", "ddr_rd_bytes=-1",
                      "ddr_wr_bytes=1.5", "spec_accepted=3 spec_drafted=2"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "serial.log:"):
                self.parse(TRACE.replace("ipc_irqs=2", f"ipc_irqs=2 {field}"))

    def test_incomplete_steps(self):
        parsed = self.parse(META + "TR 12 12 2 2 0 0 1\nTR 24 24 2 1 0 1 1\n")
        with self.assertRaisesRegex(ValueError, "complete step"):
            analyze(parsed)

    def test_prefill_history_and_decode(self):
        parsed = self.parse(META + """TR 0 0 2 1 65535 0 34
TR 2400 2400 2 2 65535 0 34
TR 2400 2400 2 1 65535 1 1
TR 2640 2640 2 2 65535 1 1
""")
        report = analyze(parsed)
        self.assertEqual(report["steps"][1]["roofline"]["kv_read_bytes"], 34 * 4 * 4 * 2)
        self.assertEqual(report["decode_steps"], 1)
        self.assertEqual(report["decode_tps"], 100000)

    def test_serial_formats(self):
        parsed = self.parse(SERIAL)
        self.assertEqual(parsed.tokens, TOKENS)
        self.assertEqual(parsed.decode_tps, 20.0)
        bench = "[bench pp34/tg64] threads= 8 | pp34: 75.22 tok/s (452.03 ms) | tg64: 17.19 tok/s"
        latest = self.parse(SERIAL + bench)
        self.assertEqual(latest.decode_tps, 17.19)
        self.assertIsNone(latest.tokens)
        stats = "[stats] threads=4 prompt=2 tok (5.00 ms, 400.00 tok/s) | decode=3 tok (3 steps, 30.00 ms, 100.00 tok/s)"
        self.assertEqual(self.parse(stats).decode_tps, 100)


class BubbleTests(CaptureTest):
    def test_conservation_and_priority(self):
        row = analyze(self.parse())["steps"][0]
        self.assertEqual(row["total_us"], 18)
        self.assertEqual(row["npu_active_us"], 9)
        self.assertEqual(row["npu_layers_us"], 7)
        self.assertEqual(row["npu_post_us"], 2)
        self.assertEqual(row["bubble_us"], 9)
        self.assertEqual(row["bubble_pct"], 50)
        self.assertEqual(row["cpu_overlap_us"], 2)
        self.assertEqual(row["per_layer_us"], {"L0": 3, "L1": 4, "post": 2})
        self.assertEqual(row["gap_us"], dict(cmm_inv=1, kv_copy=2, cmm_flush=1,
                                             mask_idx_prep=1, sample_logits=1,
                                             embed_lookup=1, ipc=1, unattributed=1))

    def test_top_gaps(self):
        gaps = analyze(self.parse(), top_n=1)["top_gaps"]
        self.assertEqual(len(gaps), 1)
        self.assertEqual((gaps[0]["left"], gaps[0]["right"]), ("L0", "L1"))
        self.assertEqual(gaps[0]["duration_us"], 5)
        self.assertEqual(sum(gaps[0]["gap_us"].values()), 5)
        self.assertEqual(analyze(self.parse(), top_n=0)["top_gaps"], [])

    def test_nested_spans_and_clipping(self):
        parsed = self.parse(META + """TR 12 12 2 1 0 1 1
TR 0 84 4 10 0 0 0
TR 36 108 4 10 1 0 0
TR 12 132 0 4 0 0 0
TR 48 72 2 11 0 0 0
TR 96 96 2 2 0 1 1
""")
        row = analyze(parsed)["steps"][0]
        self.assertEqual(row["cpu_overlap_us"], 3.5)
        self.assertEqual(row["npu_active_us"], 3.5)
        self.assertEqual(row["bubble_us"], 0)
        self.assertEqual(sum(row["per_layer_us"].values()), 3.5)

    def test_instant_rpc_bells(self):
        parsed = self.parse(META + """TR 0 0 1 5 65535 1 21
TR 144 144 1 7 65535 1 21
TR 24 24 2 1 65535 0 1
TR 24 96 4 10 0 0 0
TR 96 96 2 2 65535 0 1
""")
        row = analyze(parsed)["steps"][0]
        self.assertEqual(row["total_us"], 6)
        self.assertEqual(row["gap_us"]["ipc"], 3)
        self.assertFalse(row["top_gaps"])

    def test_batch_charges_only_outer_waits_to_ipc(self):
        # Two decode steps captured from the host RPC loopback.
        parsed = self.parse(META + """TR 1751091149267724 1751091149267724 1 5 65535 2 6
TR 1751091149532157 1751091149532157 1 7 65535 2 6
TR 1751091149281391 1751091149281391 1 6 65535 1 6
TR 1751091149281391 1751091149281391 2 1 65535 0 1
TR 1751091149281433 1751091149281433 2 2 65535 0 1
TR 1751091149281474 1751091149281474 2 1 65535 1 1
TR 1751091149281516 1751091149281516 2 2 65535 1 1
""")
        first, last = analyze(parsed)["steps"]
        self.assertEqual(first["gap_us"]["ipc"], 13667 / 24)
        self.assertEqual(last["gap_us"]["ipc"], 250641 / 24)
        self.assertEqual(parsed.steps[0].end, parsed.steps[1].start)
        self.assertAlmostEqual(first["total_us"] + last["total_us"], 264433 / 24)


class ModelTests(unittest.TestCase):
    def test_bandwidth(self):
        meta = ProfMeta("AX", 2, 8, 16, 4, (11984, 11984), 4000, kv_pos=1)
        row = roofline(meta, 2, {"L0": 0.5, "L1": 1, "post": 0.25}, official_tps=500000)
        self.assertEqual(row["read_bytes"], 28000)
        self.assertEqual(row["kv_read_bytes"], 32)
        self.assertEqual(row["per_layer"]["post"]["kv_read_bytes"], 0)
        self.assertEqual(row["per_layer"]["L0"]["eff_gbps"], 24)
        self.assertEqual(row["eff_gbps"], 14)
        self.assertEqual(row["utilization_pct"], 50)
        self.assertEqual(row["lower_bound_ms"], 0.001)
        self.assertEqual(row["max_tps"], 1e6)
        self.assertEqual(row["bandwidth_multiplier"], 2)
        self.assertEqual(row["required_vs_sustained"], 1)
        self.assertAlmostEqual(row["peak_lower_bound_ms"], 0.028 / 34.1)

    def test_speculation(self):
        self.assertEqual(expected_tokens(0, 0.7), 1)
        self.assertEqual(expected_tokens(16, 1), 17)
        self.assertEqual(expected_tokens(16, 0), 1)
        row = estimate(2, 3, 6, 1, 0.5, overlap=1)
        self.assertEqual(row["expected_tokens"], 1.75)
        self.assertEqual(row["tok_s"], 250)
        self.assertEqual(row["overlap_efficiency"], 0.3)
        self.assertEqual(estimate(2, 3, 6, 1, 0.5)["tok_s"], 175)

    def test_sweep_and_sensitivity(self):
        report = optimize(range(17), lambda k: 10, 0, 0.5)
        self.assertEqual(report["optimal_k"], 2)
        self.assertEqual(len(report["estimates"]), 17)
        self.assertEqual([r["alpha"] for r in report["sensitivity"]], [0.5, 0.6, 0.7, 0.8, 0.9])
        self.assertGreater(report["sensitivity"][-1]["k"], 2)

    def test_invalid_measurements(self):
        with self.assertRaises(ValueError):
            optimize([0], [1], 0, 0.5)
        with self.assertRaises(ValueError):
            estimate(2, 0, 0, 0, 0.5)
        with self.assertRaises(ValueError):
            expected_tokens(1, 1.1)
        with self.assertRaises(ValueError):
            compare({"decode_tps": 1}, {"tg_tps": float("nan")})


class ExportTests(CaptureTest):
    def test_ax650_hardware_reports(self):
        capture = TRACE.replace("ipc_irqs=2", "ipc_irqs=2 npu_freq_mhz=466.67 npu_util_pct=87.5 "
                                "ddr_rd_bytes=63000 ddr_wr_bytes=9000 "
                                "spec_rounds=2 spec_accepted=3 spec_drafted=4")
        log = self.write("capture.log", capture)
        report, html = self.folder / "report.json", self.folder / "report.html"
        out = self.cli(ANALYZER, log, "--json-out", report, "--html-out", html)
        data = json.loads(report.read_text())
        hw = data["hw"][0]
        self.assertEqual(hw["cycles"], 96)
        self.assertEqual(hw["ddr_rd_bytes"], 63000)
        self.assertEqual(hw["ddr_wr_bytes"], 9000)
        step = data["steps"][0]
        self.assertEqual(step["npu_freq_mhz"], 466.67)
        self.assertEqual(step["npu_util_pct"], 87.5)
        self.assertEqual(step["spec_verify"], dict(rounds=2, accepted=3, drafted=4, acceptance_pct=75))
        roof = step["roofline"]
        self.assertAlmostEqual(roof["eff_gbps"], 42 / 18)
        self.assertEqual(roof["ddr_rd_gbps"], 3.5)
        self.assertEqual(roof["ddr_wr_gbps"], 0.5)
        self.assertEqual(roof["ddr_read_amplification"], 1.5)
        self.assertNotIn("ddr_rd_gbps", roof["per_layer"]["L0"])
        for label in ("nominal eff_gbps=2.333", "ddr_rd_gbps=3.500", "ddr_wr_gbps=0.500",
                      "ddr_read_amplification=1.500x", "npu_freq_mhz=466.67", "npu_util_pct=87.5",
                      "spec_verify acceptance=75.00%"):
            self.assertIn(label, out)
        page = html.read_text()
        for label in ("Nominal read 42,000 bytes", "2.333 GB/s", "DDR read 63,000 bytes",
                      "3.500 GB/s", "Read amplification 1.500×", "DDR write 9,000 bytes",
                      "466.67 MHz", "NPU utilization 87.50%", "spec_verify acceptance 75.00%"):
            self.assertIn(label, page)
        counters = {r["name"]: r["args"]["value"] for r in to_chrome_trace(parse_log(log))["traceEvents"]
                    if r["ph"] == "C"}
        self.assertEqual(counters["DDR_read_GBps"], 3.5)
        self.assertEqual(counters["spec_verify_acceptance_pct"], 75)

    def test_sparse_hardware_by_step(self):
        capture = TRACE.replace("ipc_irqs=2", "ipc_irqs=2 ddr_rd_bytes=0 npu_util_pct=0 "
                                "spec_accepted=0 spec_drafted=0")
        capture = capture.replace("PROF_HW", "TR 432 432 2 1 65535 8 1\n"
                                  "TR 456 456 2 2 65535 8 1\nPROF_HW")
        first, second = analyze(self.parse(capture))["steps"]
        self.assertEqual(first["roofline"]["ddr_rd_gbps"], 0)
        self.assertEqual(first["roofline"]["ddr_read_amplification"], 0)
        self.assertNotIn("ddr_wr_gbps", first["roofline"])
        self.assertEqual(first["npu_util_pct"], 0)
        self.assertIsNone(first["spec_verify"]["acceptance_pct"])
        self.assertNotIn("npu_util_pct", second)
        self.assertNotIn("spec_verify", second)
        self.assertNotIn("ddr_rd_gbps", second["roofline"])

    def test_zero_nominal_and_large_counter(self):
        capture = TRACE.replace("12000,24000 post_bytes=6000", "0,0 post_bytes=0")
        parsed = self.parse(capture.replace("ipc_irqs=2", "ipc_irqs=2 ddr_rd_bytes=9007199254740993"))
        row = analyze(parsed)["steps"][0]["roofline"]
        self.assertEqual(row["ddr_rd_bytes"], 9007199254740993)
        self.assertIsNone(row["ddr_read_amplification"])

    def test_chrome_counters(self):
        rows = to_chrome_trace(self.parse())["traceEvents"]
        self.assertEqual([r["args"]["name"] for r in rows if r["ph"] == "M"],
                         list(TRACKS.values()))
        counters = {r["name"]: r["args"]["value"] for r in rows if r["ph"] == "C"}
        self.assertEqual(counters["CMM_MiB"], 1.5)
        self.assertEqual(counters["IPC_L1D_refill"], 12)
        self.assertAlmostEqual(counters["DDR_GBps"], 42 / 18)
        layer = next(r for r in rows if r["name"] == "npu_layer")
        self.assertEqual((layer["ts"], layer["dur"], layer["tid"]), (2, 3, 4))

    def test_json_and_html(self):
        parsed = self.parse(TRACE.replace("model=AX", "model=<script>"))
        analysis = analyze(parsed)
        report = json.loads(json.dumps(to_json_report(analysis)))
        self.assertEqual(report["meta"]["layer_bytes"], [12000, 24000])
        self.assertEqual(report["hw"][0]["inst"], 72)
        self.assertNotIn("ddr_rd_bytes", report["hw"][0])
        self.assertNotIn("ddr_rd_gbps", report["steps"][0]["roofline"])
        self.assertNotIn("spec_verify", report["steps"][0])
        self.assertEqual(report["end"]["overwritten"], 0)
        self.assertNotIn("budget_to_2x_ms", report)
        html = to_html_report(parsed, analysis)
        self.assertNotIn("<script>", html)
        self.assertNotIn("https://", html)
        for label in ("Timeline", "Roofline", "<progress", "L0", "post", *TRACKS.values()):
            self.assertIn(label, html)

    def test_analyzer_outputs(self):
        log = self.write("capture.log", SERIAL + TRACE)
        base = self.write("base.json", {"decode_tps": 10, "tokens": TOKENS})
        prev = self.write("prev.json", {"decode_tps": 25})
        report, html, chrome = [self.folder / f for f in ("report.json", "report.html", "trace.json")]
        args = [log, "--official-baseline", base, "--prev-report", prev, "--top", "1",
                "--json-out", report, "--html-out", html, "--chrome-out", chrome, "--per-layer"]
        out = self.cli(ANALYZER, *args, "--require-speedup", "2")
        self.assertIn("PASS", out)
        self.assertIn("L0 npu_us=", out)
        self.assertIn("FAIL", self.cli("-m", "tools.axnpu_profile", *args,
                                       "--require-speedup", "2.1", code=1))
        result = json.loads(report.read_text())
        self.assertEqual(result["budget_to_2x_ms"], 0)
        self.assertEqual(result["delta_vs_prev"], -5)
        self.assertEqual(result["token_exact_match"], 100)
        self.assertEqual(len(result["top_gaps"]), 1)
        self.assertIn("Roofline", html.read_text())
        self.assertIn("traceEvents", json.loads(chrome.read_text()))

    def test_reject_invalid_paths_and_thresholds(self):
        log = self.write("log", TRACE)
        self.cli(ANALYZER, log, "--json-out", log, code=2)
        self.cli(ANALYZER, log, "--require-speedup", "2", code=2)
        self.cli(ANALYZER, log, "--top", "-1", code=2)
        self.assertEqual(log.read_text(), TRACE)


class GateTests(CaptureTest):
    def test_exact_and_delta(self):
        base = self.write("base.json", {"tg_tps": 8, "token_ids": TOKENS})
        log = self.write("log", SERIAL)
        prev = self.write("prev.json", {"zllm_tg_tps": 25})
        report = self.folder / "gate.json"
        out = self.cli(BENCH, "--official-baseline", base, "--zllm-log", log,
                       "--prev-json", prev, "--require-exact-tokens", "--json-out", report)
        self.assertIn("PASS", out)
        metrics = json.loads(report.read_text())
        self.assertEqual(metrics["speedup"], 2.5)
        self.assertEqual(metrics["budget_to_2x_ms"], -12.5)
        self.assertEqual(metrics["delta_vs_prev_pct"], -20)
        self.assertEqual(metrics["token_exact_match"], 100)

    def test_fail_on_missing_different_or_truncated_tokens(self):
        base = self.write("base.json", {"tg_tps": 10, "tokens": TOKENS})
        for tokens in (None, [], TOKENS[:-1], TOKENS + [13], list(reversed(TOKENS))):
            with self.subTest(tokens=tokens):
                run = self.write("run.json", {"tg_tps": 20, "tokens": tokens})
                out = self.cli(BENCH, "--official", base, "--zllm-json", run,
                               "--require-exact-tokens", code=1)
                self.assertIn("FAIL", out)

    def test_speed_gate(self):
        base = self.write("base.json", {"decode_tps": 20})
        run = self.write("run.json", {"decode_tps": 25})
        args = [BENCH, "--official", base, "--zllm-json", run]
        self.assertIn("budget_to_2x_ms=+15.0000", self.cli(*args, code=1))
        self.assertIn("PASS", self.cli(*args, "--require-speedup", "1.25"))
        self.cli(*args, "--require-speedup", "nan", code=2)

    def test_official_console(self):
        log = self.write("official.log", """[I][Run][412]: input token num : 27, prefill_split_num : 1
[I][Run][474]: ttft: 177.20 ms
Hello, Allen. How can I assist you today?

[N][Run][554]: hit eos,avg 26.19 token/s
""")
        result = json.loads(self.cli(BENCH, "--parse-official-log", log))
        self.assertAlmostEqual(result["prefill_tps"], 27000 / 177.2)
        self.assertEqual(result["decode_tps"], 26.19)
        self.assertEqual(result["generated_text"], "Hello, Allen. How can I assist you today?")
        self.assertIsNone(result["tokens"])

    def test_import_roundtrip(self):
        log = self.write("official.log", "prefill_tps=287.2 decode_tps=20.0 ttft_ms=87.1 cmm_mib=1536\n"
                         "generated_text=AX\n" + SERIAL.splitlines()[0])
        base = self.folder / "official.json"
        self.cli(BENCH, "--parse-official-log", log, "--model", "Qwen3", "--json-out", base)
        result = json.loads(base.read_text())
        self.assertEqual(result["tokens"], TOKENS)
        self.assertEqual(result["model"], "Qwen3")
        self.assertEqual(result["ttft_ms"], 87.1)
        self.assertEqual(result["prefill_tps"], 287.2)
        self.assertEqual(result["cmm_mib"], 1536)
        run = self.write("log", SERIAL)
        self.assertIn("PASS", self.cli(BENCH, "--official", base, "--zllm-log", run,
                                       "--require-exact-tokens", "--require-speedup", "1"))

    def test_reject_different_workloads(self):
        with self.assertRaisesRegex(ValueError, "mismatched pp"):
            compare({"tg_tps": 20, "pp": 34}, {"tg_tps": 10, "pp": 128})

    def test_sampling_cannot_certify_greedy_tokens(self):
        reference = {"tg_tps": 20, "tokens": TOKENS}
        run = dict(reference, temperature=0.7)
        self.assertIsNone(compare(run, reference)["token_exact_match"])

    def test_named_runs(self):
        base = self.write("base.json", {"runs": [
            {"name": "bench_p34", "decode_tps": 10},
            {"name": "bench_p128", "decode_tps": 20},
        ]})
        run = self.write("run.json", {"runs": {"bench_p34": {"tg_tps": 20}}})
        args = [BENCH, "--official", base, "--zllm-json", run]
        self.cli(*args, code=2)
        self.assertIn("PASS", self.cli(*args, "--case", "bench_p34"))
        self.cli(*args, "--case", "bench_p128", code=2)

    def test_incomplete_serial_tokens(self):
        base = self.write("base.json", {"tg_tps": 10, "tokens": TOKENS[:-1]})
        log = self.write("log", SERIAL.replace("6157 13\n", "6157\n"))
        self.cli(BENCH, "--official", base, "--zllm-log", log, "--require-exact-tokens", code=1)

    def test_official_decode_average(self):
        log = self.write("official.log", "input tokens: 27\nTTFT: 0.1772 s\n"
                         "hit eos,decode avg 26.19 token/s\n")
        result = json.loads(self.cli(BENCH, "--parse-official-log", log))
        self.assertEqual(result["decode_tps"], 26.19)
        self.assertIsNone(result["tokens"])
        self.assertAlmostEqual(result["ttft_ms"], 177.2)


if __name__ == "__main__":
    unittest.main()
