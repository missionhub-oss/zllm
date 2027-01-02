# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def load_module(rel_path: str):
    path = SCRIPTS_DIR / f"{rel_path}.py"
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


check_decode = load_module("profile/check_decode")
check_npu_profile = load_module("profile/check_npu_profile")
analyze_pipeline_trace = load_module("profile/analyze_pipeline_trace")
run_qemu_ci = load_module("qemu/run_qemu_ci")
pack_zaxb = load_module("ax8850/pack_zaxb")


class TestCheckDecode(unittest.TestCase):
    def test_matching_q8_and_spec_logs_pass(self):
        log_text = "\n".join([
            "decode=q8, context cleared",
            "PROMPT_TOKENS: 151644 872 198 100 200",
            "GEN_TOKENS: 11 22 33 44",
            "[stats] threads=4 prompt=5 tok (12.50 ms, 400.00 tok/s) | "
            "decode=4 tok (4 steps, 40.00 ms, 100.00 tok/s) | kv=9/2048 | stop=eos",
            "decode=spec, context cleared",
            "PROMPT_TOKENS: 151644 872 198 100 200",
            "GEN_TOKENS: 11 22 33 44",
            "[stats] threads=4 prompt=5 tok (12.00 ms, 416.67 tok/s) | "
            "decode=4 tok (4 steps, 25.00 ms, 160.00 tok/s) | kv=9/2048 | stop=eos",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "decode.log"
            log_path.write_text(log_text, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                check_decode.compare(log_path)
            out = buf.getvalue()
            self.assertIn("Q8 tok/s", out)
            self.assertIn("100.00", out)
            self.assertIn("160.00", out)

    def test_mismatched_tokens_raise(self):
        log_text = "\n".join([
            "decode=q8, context cleared",
            "PROMPT_TOKENS: 10 20",
            "GEN_TOKENS: 1 2 3",
            "[stats] threads=4 prompt=2 tok (5.00 ms, 400.00 tok/s) | "
            "decode=3 tok (3 steps, 30.00 ms, 100.00 tok/s) | kv=5/2048 | stop=eos",
            "decode=spec, context cleared",
            "PROMPT_TOKENS: 10 20",
            "GEN_TOKENS: 1 9 3",
            "[stats] threads=4 prompt=2 tok (5.00 ms, 400.00 tok/s) | "
            "decode=3 tok (3 steps, 20.00 ms, 150.00 tok/s) | kv=5/2048 | stop=eos",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "mismatch.log"
            log_path.write_text(log_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Output mismatch"):
                check_decode.compare(log_path)


class TestCheckNpuProfile(unittest.TestCase):
    def test_valid_npu_profile_and_uart_prompt_boundary(self):
        log_text = "\n".join([
            "[profile] round=1/1",
            "[bench pp34/tg64] threads= 4 | pp34:  180.00 tok/s (188.89 ms) | "
            "tg64:   42.50 tok/s (1505.88 ms)",
            "[profile] prefill+decode=1694.77 ms, final token=1234",
            "[rknpu] config mode=w8a8 clock_mhz=1000 core_mask=0x7",
            "[rknpu] core0 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] core1 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] core2 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] clean calls=50 bytes=102400 time_us=500 errors=0",
            "[rknpu] invalidate calls=50 bytes=102400 time_us=400 errors=0",
            "[rknpu] dense linear: mode=w8a8 submits=100 chained_tasks=600 error=0 "
            "(CPU fallback disabled)",
            "uart:~$ ",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "npu.log"
            log_path.write_text(log_text, encoding="utf-8")
            recs = list(check_npu_profile.records(log_path))
            self.assertEqual(len(recs), 1)
            row = check_npu_profile.summarize(recs[0][1])
            self.assertEqual(row["token"], 1234)
            self.assertEqual(row["core_mask"], 0x7)
            self.assertEqual(row["submits"], 100)
            self.assertEqual(row["tasks"], 600)
            self.assertEqual(row["timeouts"], 0)
            self.assertEqual(row["dma_errors"], 0)

    def test_out_of_sequence_round_raises(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "bad_round.log"
            log_path.write_text("[profile] round=2/2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "out-of-sequence"):
                list(check_npu_profile.records(log_path))


class TestAnalyzePipelineTrace(unittest.TestCase):
    def test_trace_bubble_analysis_and_perfetto_export(self):
        trace_lines = "\n".join([
            "TR 0.000 0.000 1 16 0 1",
            "TR 10.000 20.000 0 2 0 64",
            "TR 30.000 5.000 1 0 0 1",
            "TR 35.000 15.000 0 6 0 64",
            "TR 50.000 0.000 1 17 0 1",
        ])
        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "trace.log"
            trace_path.write_text(trace_lines, encoding="utf-8")
            events = list(analyze_pipeline_trace.read_events(trace_path))
            self.assertEqual(len(events), 5)
            segs = list(analyze_pipeline_trace.segments(events))
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0][0], "1")
            buf = io.StringIO()
            with redirect_stdout(buf):
                gaps = analyze_pipeline_trace.analyze(segs[0][0], segs[0][1])
            out = buf.getvalue()
            self.assertIn("npu_active_us=35.000", out)
            self.assertIn("bubble_us=5.000", out)
            self.assertIn("rmsnorm=5.000", out)
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0][0], 5 * analyze_pipeline_trace.TICKS_PER_US)

            payload = analyze_pipeline_trace.chrome_trace(events)
            self.assertIn("traceEvents", payload)
            self.assertGreaterEqual(len(payload["traceEvents"]), 5)


class TestRunQemuCi(unittest.TestCase):
    def test_verify_output_accepts_full_npu_and_subsystems_pass(self):
        lines = [
            "SUITE PASS - 100.00% [zllm_cpu_operators]: pass = 6, fail = 0, skip = 0, total = 6",
            "SUITE PASS - 100.00% [zllm_rknpu_operators]: pass = 9, fail = 0, skip = 0, total = 9",
            "SUITE PASS - 100.00% [zllm_subsystems]: pass = 9, fail = 0, skip = 0, total = 9",
        ]
        lines.extend(
            f" - PASS - [zllm_rknpu_operators.{name}] duration = 0.010 seconds"
            for name in run_qemu_ci.REQUIRED_NPU_TESTS
        )
        lines.extend(
            f" - PASS - [zllm_subsystems.{name}] duration = 0.010 seconds"
            for name in run_qemu_ci.REQUIRED_SUBSYSTEM_TESTS
        )
        lines.append("PROJECT EXECUTION SUCCESSFUL")
        run_qemu_ci.verify_output("\n".join(lines), expect_passed=24, require_npu=True)

    def test_verify_output_rejects_missing_npu_case(self):
        output = "\n".join([
            "SUITE PASS - 100.00% [zllm_cpu_operators]: pass = 6, fail = 0, skip = 0, total = 6",
            " - PASS - [zllm_cpu_operators.test_cpu_rmsnorm] duration = 0.004 seconds",
            "PROJECT EXECUTION SUCCESSFUL",
        ])
        with self.assertRaisesRegex(RuntimeError, "Missing required NPU"):
            run_qemu_ci.verify_output(output, expect_passed=6, require_npu=True, require_subsystems=False)

    def test_verify_output_rejects_fail_marker(self):
        output = (
            "SUITE FAIL -  50.00% [zllm_cpu_operators]: pass = 3, fail = 3, skip = 0, total = 6\n"
            "PROJECT EXECUTION FAILED\n"
        )
        with self.assertRaisesRegex(RuntimeError, "PROJECT EXECUTION FAILED"):
            run_qemu_ci.verify_output(output, expect_passed=6, require_npu=False, require_subsystems=False)

    def test_build_qemu_cmd_ax650x_pyramid(self):
        with tempfile.TemporaryDirectory() as td:
            elf = Path(td) / "zephyr.elf"
            cmd = run_qemu_ci.build_qemu_cmd("qemu-system-aarch64", "ax650x-pyramid", elf, Path(td))
            self.assertIn("ax650x-pyramid", cmd)
            self.assertIn("cortex-a55", cmd)
            self.assertIn("8", cmd)
            self.assertIn("2G", cmd)
            self.assertIn(str(elf), cmd)

    def test_build_qemu_cmd_virt_riscv64_rva23(self):
        with tempfile.TemporaryDirectory() as td:
            elf = Path(td) / "zephyr.elf"
            cmd = run_qemu_ci.build_qemu_cmd(
                "qemu-system-riscv64",
                "virt-riscv64-rva23",
                elf,
                Path(td),
                cpu="rva23s64,pmp=on,vlen=256",
            )
            self.assertIn("virt", cmd)
            self.assertIn("rva23s64,pmp=on,vlen=256", cmd)
            self.assertIn("-bios", cmd)
            self.assertIn("none", cmd)
            self.assertIn("4", cmd)
            self.assertIn(str(elf), cmd)

    def test_verify_output_checks_required_cpu_tests(self):
        lines = [
            "SUITE PASS - 100.00% [zllm_cpu_operators]: pass = 11, fail = 0, skip = 0, total = 11",
            "SUITE PASS - 100.00% [zllm_subsystems]: pass = 9, fail = 0, skip = 0, total = 9",
        ]
        lines.extend(
            f" - PASS - [zllm_cpu_operators.{name}] duration = 0.010 seconds"
            for name in run_qemu_ci.REQUIRED_CPU_TESTS
        )
        lines.extend(
            f" - PASS - [zllm_subsystems.{name}] duration = 0.010 seconds"
            for name in run_qemu_ci.REQUIRED_SUBSYSTEM_TESTS
        )
        lines.append("PROJECT EXECUTION SUCCESSFUL")
        run_qemu_ci.verify_output(
            "\n".join(lines), expect_passed=20, require_npu=False, require_cpu_tests=True
        )


class TestPackZaxb(unittest.TestCase):
    def test_build_tokenizer_section_bpe_roundtrip(self):
        import struct

        tok_json = {
            "decoder": {"type": "ByteLevel"},
            "model": {
                "vocab": {"H": 0, "i": 1, "Ġ": 2, "Hi": 3, "ĠHi": 4},
                "merges": ["H i", "Ġ Hi"],
            },
            "added_tokens": [
                {"id": 5, "content": "<|im_start|>"},
                {"id": 6, "content": "<|im_end|>"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tokenizer.json"
            p.write_text(json.dumps(tok_json), encoding="utf-8")
            blob, vocab, specials = pack_zaxb.build_tokenizer_section(str(p), 7)

        self.assertEqual(vocab, 7)
        self.assertEqual(specials["<|im_start|>"], 5)
        self.assertEqual(specials["<|im_end|>"], 6)
        off_b2t, off_offs, off_bytes, off_ht = struct.unpack_from("<QQQQ", blob, 0)
        b2t = struct.unpack_from("<256I", blob, off_b2t)
        self.assertEqual(b2t[ord("H")], 0)
        self.assertEqual(b2t[ord("i")], 1)
        self.assertEqual(b2t[ord(" ")], 2)
        key = (0 << 32) | 1
        slot = ((key * pack_zaxb.FIB_MULT_64) & 0xFFFFFFFFFFFFFFFF) >> pack_zaxb.HT_SHIFT
        k, merged, rank = struct.unpack_from("<QII", blob, off_ht + slot * 16)
        self.assertEqual((k, merged, rank), (key, 3, 0))

    def test_detect_embed_dtype_distinguishes_bfloat16_from_float16(self):
        self.assertEqual(
            pack_zaxb.detect_embed_dtype("model.embed_tokens.weight.bfloat16.bin"),
            pack_zaxb.DTYPE_BF16,
        )
        self.assertEqual(
            pack_zaxb.detect_embed_dtype("embed.bf16.bin"),
            pack_zaxb.DTYPE_BF16,
        )
        self.assertEqual(
            pack_zaxb.detect_embed_dtype("embed.float16.bin"),
            pack_zaxb.DTYPE_FP16,
        )
        self.assertEqual(
            pack_zaxb.detect_embed_dtype("embed.fp32.bin"),
            pack_zaxb.DTYPE_FP32,
        )


if __name__ == "__main__":
    unittest.main()
