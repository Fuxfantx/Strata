#!/usr/bin/env python3
"""Tests for the quantization quality harness: parsing and comparison only, no GPU, no model, no engine process.

    python -m unittest discover -s port/tests -p "test_*.py"
    python -m pytest port/tests/test_quant_harness.py

The fixtures are synthetic: logit dumps are struct-packed floats, engine output is the text the engine's own printf
calls produce, and the integration case replaces the subprocess runner with a stub that writes those dumps.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "port" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import layout_kernel_report as L  # noqa: E402
import quant_quality as QQ  # noqa: E402
import quant_runtime as R  # noqa: E402


def write_f32(path, values):
    path.write_bytes(struct.pack("<%df" % len(values), *values))
    return path


def write_text(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
    return path


class QuantQualityMetrics(unittest.TestCase):
    def test_identical_vectors(self):
        values = [3.0, 1.0, 4.0, 1.5, 5.0, 9.0]
        m = QQ.row_metrics(values, values, k=3)
        self.assertAlmostEqual(m["pearson"], 1.0, places=12)
        self.assertEqual(m["rms"], 0.0)
        self.assertEqual(m["max_abs_diff"], 0.0)
        self.assertTrue(m["same_argmax"])
        self.assertEqual(m["argmax_ref"], 5)
        self.assertEqual(m["topk_overlap"], 3)
        self.assertEqual(m["topk_ratio"], 1.0)
        self.assertAlmostEqual(m["cosine"], 1.0, places=12)

    def test_known_shift(self):
        ref = [0.0, 1.0, 2.0, 3.0]
        cand = [0.0, 1.0, 2.0, 2.5]
        m = QQ.row_metrics(ref, cand, k=2)
        self.assertAlmostEqual(m["rms"], (0.25 / 4.0) ** 0.5, places=12)
        self.assertEqual(m["max_abs_diff"], 0.5)
        self.assertEqual(m["max_abs_index"], 3)
        # argmax is 3 for both, so a 0.5 shift in the last value still keeps the decision.
        self.assertTrue(m["same_argmax"])
        self.assertEqual(m["topk_overlap"], 2)

    def test_partial_topk_and_argmax_change(self):
        ref = [9.0, 8.0, 7.0, 6.0, 5.0]
        cand = [9.0, 8.0, 0.0, 0.0, 10.0]
        m = QQ.row_metrics(ref, cand, k=3)
        self.assertEqual(m["argmax_ref"], 0)
        self.assertEqual(m["argmax_cand"], 4)
        self.assertFalse(m["same_argmax"])
        self.assertEqual(m["topk_overlap"], 2)

    def test_nan_is_reported_not_averaged(self):
        m = QQ.row_metrics([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(m["nan_inf_ref"], 1)
        self.assertIsNone(m["pearson"])
        self.assertIsNone(m["rms"])
        self.assertIsNone(m["same_argmax"])

    def test_rows_and_row_count(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_f32(d / "a.bin", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            write_f32(d / "b.bin", [1.0, 2.0, 3.0, 4.0, 4.5, 6.0])
            report = QQ.compare_dumps(d / "a.bin", d / "b.bin", vocab=3, k=2, label="rows")
            self.assertEqual(len(report["rows"]), 2)
            self.assertEqual(report["reference"]["vocab"], 3)
            self.assertTrue(report["multi_row"])
            self.assertEqual(report["rows"][0]["pearson"], 1.0)
            self.assertLess(report["rows"][1]["pearson"], 1.0)
            with self.assertRaises(ValueError):
                QQ.compare_dumps(d / "a.bin", d / "b.bin", vocab=3, rows=3)

    def test_malformed_dump_and_length_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "bad.bin").write_bytes(b"\x00\x00\x00")
            write_f32(d / "two.bin", [1.0, 2.0])
            with self.assertRaises(ValueError):
                QQ.load_values(d / "bad.bin")
            with self.assertRaises(ValueError):
                QQ.compare_dumps(d / "two.bin", d / "bad.bin")

    def test_reuses_logit_agree_pearson(self):
        ref, cand = [0.0, 1.0, 2.0, 3.5], [0.1, 1.2, 1.9, 3.0]
        agree = QQ._logit_agree()
        self.assertAlmostEqual(QQ.row_metrics(ref, cand)["pearson"], agree.pearson(ref, cand), places=12)
        self.assertEqual(QQ.row_metrics(ref, cand)["topk_ref"], [[i, ref[i]] for i in agree.topk(ref, 5)])

    def test_gate_fails_on_low_pearson_and_render_keeps_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_f32(d / "a.bin", [0.0, 1.0, 2.0, 3.0, 4.0])
            write_f32(d / "b.bin", [4.0, 3.0, 2.0, 1.0, 0.0])
            report = QQ.compare_dumps(d / "a.bin", d / "b.bin", k=2, label="inverted")
            self.assertIs(report["summary"]["pass"], False)
            self.assertEqual(report["rows"][0]["gate"]["pearson"], False)
            text = QQ.render_markdown(report)
            self.assertIn("inverted", text)
            self.assertIn("FAIL", text)
            self.assertIn("%.8f" % report["rows"][0]["pearson"], text)

    def test_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_f32(d / "a.bin", [1.0, 2.0, 3.0, 4.0])
            write_f32(d / "b.bin", [1.0, 2.0, 3.0, 4.0])
            with contextlib.redirect_stdout(io.StringIO()):
                code = QQ.main([str(d / "a.bin"), str(d / "b.bin"), "--json", str(d / "r.json"),
                                "--markdown", str(d / "r.md"), "--min-pearson", "none"])
            self.assertEqual(code, 0)
            report = json.loads((d / "r.json").read_text(encoding="utf-8"))
            self.assertEqual(report["tool"], "quant_quality")
            self.assertTrue((d / "r.md").read_text(encoding="utf-8").startswith("# Quantization quality"))


class QuantRuntimeParsing(unittest.TestCase):
    PPL_TEXT = "\n".join([
        "ppl: read 3072 bytes",
        "ppl: 812 tokens",
        "ppl: chunk 16, ctx 1024, nv 120832",
        "ppl: chunk 0 clear",
        "ppl: chunk 0 cleared",
        "ppl: chunk 0 decode 16 rows",
        "ppl 7.5000 over 60 tokens in 4 chunks of 16",
    ])

    def test_parse_ppl(self):
        parsed = R.parse_ppl(self.PPL_TEXT)
        self.assertEqual(parsed["ppl"], 7.5)
        self.assertEqual(parsed["tokens_scored"], 60)
        self.assertEqual(parsed["chunks"], 4)
        self.assertEqual(parsed["chunk"], 16)
        self.assertEqual(parsed["corpus_tokens"], 812)
        self.assertEqual(parsed["corpus_bytes"], 3072)
        self.assertIsNone(R.parse_ppl("no ppl here")["ppl"])

    def test_parse_generated_tokens(self):
        self.assertEqual(R.parse_generated_tokens("15548,\n123.4 tok/s decode\n"), [15548])
        self.assertEqual(R.parse_generated_tokens("\n9707, 15548,\n99.0 tok/s decode\n"), [9707, 15548])
        self.assertEqual(R.parse_generated_tokens("no tokens\n"), [])

    def test_parse_ledger_with_and_without_optional_components(self):
        with_optional = "\n".join([
            "[mem-audit] ===== phase load | ctx 262144 | kv q4_0 -> q4_0 | load mmap =====",
            "[mem-audit]   runtime.hy4c-scales           -     1149.6     1149.6  device scale planes",
            "[mem-audit] total: weights 34568.3 + kv 512.0 + context 50.5 + compute 700.0 + runtime 110.4 + "
            "draft 0.0 = 40941.2 MiB (39.98 GiB)",
        ])
        led = R.parse_ledger(with_optional)
        self.assertEqual(led["total_mib"], 40941.2)
        self.assertEqual(led["total_gib"], 39.98)
        self.assertEqual(led["components"]["kv"], 512.0)
        self.assertEqual(led["components"]["context"], 50.5)
        self.assertEqual(led["hy4c_scale_planes_mib"], 1149.6)
        self.assertEqual(led["phases"], ["load"])
        older = R.parse_ledger("[mem-audit] total: weights 34568.3 + kv 0.0 + runtime 1157.1 = 36576.4 MiB "
                               "(35.72 GiB)")
        self.assertEqual(older["components"], {"weights": 34568.3, "kv": 0.0, "runtime": 1157.1})
        self.assertEqual(R.parse_ledger("nothing")["lines"], [])

    def test_build_engine_command(self):
        cmd = R.build_engine_command("strata-vk.exe", "pack.gguf", "logits", tokens="9707", dump="out/ref.bin",
                                     load_mode="mmap", candidate_args=("--compat", "companion.gguf"))
        self.assertEqual(cmd[0], "strata-vk.exe")
        self.assertIn("--dump-logits", cmd)
        self.assertEqual(cmd[cmd.index("--dump-logits") + 1], "out/ref.bin")
        self.assertEqual(cmd[cmd.index("--load-mode") + 1], "mmap")
        self.assertEqual(cmd[cmd.index("--compat") + 1], "companion.gguf")
        self.assertNotIn("--quant-plan", cmd)
        self.assertIn("--mem-audit", cmd)
        ppl = R.build_engine_command("e.exe", "p.gguf", "ppl", corpus="c.txt", ppl_chunk=16, ppl_chunks=4)
        self.assertEqual(ppl[ppl.index("--ppl-chunk") + 1], "16")
        self.assertEqual(ppl[ppl.index("--ppl-chunks") + 1], "4")
        self.assertEqual(ppl[ppl.index("--ppl") + 1], "c.txt")
        with self.assertRaises(ValueError):
            R.build_engine_command("e.exe", "p.gguf", "logits")

    def test_engine_flag_detection_and_tasklist(self):
        help_text = "  --mem-audit              print the ledger\n  --quant-plan FILE        per-tensor plan\n"
        self.assertTrue(R.engine_supports_flag(help_text, "--quant-plan"))
        self.assertFalse(R.engine_supports_flag(help_text, "--expert-plan"))
        self.assertTrue(R.parse_tasklist("strata-vk.exe   1234 Console  1  100 K\n"))
        self.assertFalse(R.parse_tasklist("INFO: No tasks are running which match the specified criteria."))

    def test_pack_facts_over_shards(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf"):
                (d / name).write_bytes(name.encode("ascii"))
            facts = R.pack_facts(d / "m-00001-of-00002.gguf")
            self.assertEqual(len(facts["shards"]), 2)
            self.assertEqual(facts["bytes"], sum(len(n.encode("ascii")) for n in
                                                 ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf")))
            self.assertEqual(len(facts["sha256"]), 64)
            self.assertIsNone(R.pack_facts(d / "m-00001-of-00002.gguf", hash_pack=False)["sha256"])
            (d / "m-00002-of-00002.gguf").unlink()
            with self.assertRaises(FileNotFoundError):
                R.pack_facts(d / "m-00001-of-00002.gguf")


class QuantRuntimeIntegration(unittest.TestCase):
    """`main()` with the subprocess layer replaced: the record, quality files and gates are still the real code path."""

    def _fake_run_phase(self, dumps, ppl_values, ledger_mib):
        ref = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0]

        def run_phase(name, cmd, env, log_path, timeout=None):
            cmd = [str(x) for x in cmd]
            stdout = ""
            if "--dump-logits" in cmd:
                dump = pathlib.Path(cmd[cmd.index("--dump-logits") + 1])
                candidate = "candidate" in dump.name
                values = [v + (0.0001 if candidate else 0.0) for v in ref]
                write_f32(dump, values)
                dumps.append(dump)
                stdout = "15548,\n120.0 tok/s decode (steady 120.0 over 1), first step 40 ms, prompt 12 ms\n"
            elif "--ppl" in cmd:
                ppl = ppl_values[1] if "candidate" in str(log_path.name) else ppl_values[0]
                stdout = "\n".join([
                    "ppl: read 3072 bytes", "ppl: 812 tokens",
                    "ppl: chunk 16, ctx 1024, nv 120832",
                    "ppl 7.5000 over 60 tokens in 4 chunks of 16",
                ]).replace("7.5000", "%.4f" % ppl)
            stderr = "\n".join([
                "[mem-audit] ===== phase load | ctx 1024 | kv f16 -> f16 | load direct =====",
                "[mem-audit]   runtime.hy4c-scales           -     1149.6     1149.6  device scale planes",
                "[mem-audit] total: weights 34568.3 + kv 0.0 + runtime %0.1f = %0.1f MiB (35.72 GiB)"
                % (ledger_mib - 34568.3, ledger_mib),
            ])
            return {"phase": name, "command": cmd, "command_line": " ".join(cmd), "exit_code": 0,
                    "timed_out": False, "seconds": 0.01, "stdout": stdout, "stderr": stderr,
                    "log": str(log_path)}
        return run_phase

    def test_full_record(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf"):
                (d / name).write_bytes(b"pack-" + name.encode("ascii"))
            engine = d / "strata-vk.exe"
            engine.write_bytes(b"fake")
            corpus = write_text(d / "corpus.txt", "English.\n\nChinese.\n\n{\"tool\": \"read\"}\n")
            plan = write_text(d / "plan.json", '{"version": 1, "entries": [{"match": "blk.20.attn_q_a"}]}\n')
            companion = write_text(d / "companion.gguf", "fake companion\n")
            out = d / "out"
            dumps = []
            original = (R.run_phase, R.probe_engine_help, R.slot_busy)
            R.run_phase = self._fake_run_phase(dumps, (7.5, 7.51), 36576.4)
            R.probe_engine_help = lambda engine, timeout=30: (
                "  --compat FILE            companion pack\n  --expert-order FILE      expert permutation\n", 0)
            R.slot_busy = lambda image="strata-vk.exe": False
            try:
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    code = R.main(["--pack", str(d / "m-00001-of-00002.gguf"), "--engine", str(engine),
                                   "--corpus", str(corpus), "--out", str(out), "--plan", str(plan),
                                   "--compat", str(companion),
                                   "--expect-token", "15548", "--expect-ledger-mib", "36576.4",
                                   "--ledger-tolerance-mib", "0.5"])
            finally:
                R.run_phase, R.probe_engine_help, R.slot_busy = original
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(len(dumps), 2)
            record = json.loads((out / "record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["plan"]["sha256"], R.sha256_file(plan))
            self.assertTrue(record["plan"]["recorded_only"])
            self.assertFalse(record["engine"]["help_lists_quant_plan"])
            self.assertEqual(record["settings"]["candidate_args"], ["--compat", str(companion)])
            self.assertEqual(record["settings"]["compat"], str(companion))
            self.assertIn("--compat", record["candidate"]["logits"]["command_line"])
            self.assertNotIn("--compat", record["reference"]["logits"]["command_line"])
            self.assertNotIn("--quant-plan", record["candidate"]["logits"]["command_line"])
            self.assertEqual(len(record["pack"]["shards"]), 2)
            self.assertEqual(len(record["pack"]["sha256"]), 64)
            self.assertEqual(record["corpus"]["sha256"], R.sha256_file(corpus))
            self.assertEqual(record["reference"]["logits"]["token"], 15548)
            self.assertEqual(record["candidate"]["logits"]["token"], 15548)
            self.assertEqual(record["reference"]["ppl"]["ppl"], 7.5)
            self.assertEqual(record["candidate"]["ppl"]["ppl"], 7.51)
            self.assertAlmostEqual(record["comparison"]["ppl"]["delta"], 0.01, places=6)
            self.assertEqual(record["comparison"]["ledger"]["delta_mib"], 0.0)
            self.assertEqual(record["gates"]["checks"]["ledger"]["pass"], True)
            self.assertIs(record["gates"]["pass"], True)
            self.assertTrue((out / "quality.json").is_file())
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("Quantization run:", report)
            self.assertIn("--compat", report)
            self.assertIn("does not list --quant-plan", report)

    def test_failed_phase_still_writes_a_record(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "m.gguf").write_bytes(b"pack")
            engine = d / "strata-vk.exe"
            engine.write_bytes(b"fake")
            corpus = write_text(d / "corpus.txt", "text\n")
            original = (R.run_phase, R.probe_engine_help, R.slot_busy)

            def failing(name, cmd, env, log_path, timeout=None):
                return {"phase": name, "command": [str(x) for x in cmd], "command_line": " ".join(str(x) for x in cmd),
                        "exit_code": 1, "timed_out": False, "seconds": 0.01, "stdout": "", "stderr": "boom",
                        "log": str(log_path)}
            R.run_phase = failing
            R.probe_engine_help = lambda engine, timeout=30: ("--help\n", 0)
            R.slot_busy = lambda image="strata-vk.exe": False
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = R.main(["--pack", str(d / "m.gguf"), "--engine", str(engine), "--corpus", str(corpus),
                                   "--out", str(d / "out")])
            finally:
                R.run_phase, R.probe_engine_help, R.slot_busy = original
            self.assertEqual(code, 1)
            record = json.loads((d / "out" / "record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "failed")
            self.assertIs(record["gates"]["pass"], False)
            self.assertIn("no divergence was computed",
                          (d / "out" / "report.md").read_text(encoding="utf-8"))


HY4C_METRIC = ("csq8     k=3072 m=1024 n=1 batch=1 backend=Vulkan0: nmse 1.145e-12  max_abs 2.098e-05  "
               "max_rel 5.657e-04  nan/inf 0")
HY4C_BENCH = ("  bench csq8 k=3072 m=1024 n=1 batch=1: 300 x MUL_MAT in 12.34 ms = 41.133 us/op")
HY4C_IDS = ("csq4     ids k=1536 m=1536 experts=160 tokens=1 use=16 act=1 backend=Vulkan0: nmse 1.736e-13  "
            "max_abs 5.782e-06  max_rel 1.978e-01  nan/inf 0")
HY4C_IDS_BENCH = ("  bench csq4 ids k=1536 m=1536 experts=160 tokens=1 use=16 act=1: 300 x MUL_MAT_ID in 20.0 ms "
                  "= 66.667 us/op")
ATTN_LOG = "\n".join([
    "== prefill64: n_kv 256, n_tokens 64, n_head 32, d 576, dv 512, live 0, limit 64 (host 191 ms)",
    "   tiled vs device dense: max |diff| 2.484e-04 (rel 2.79e-04), 137 of 1048576 outside 2e-4, |dense| max 8.900e-01",
    "   tiled vs host: max |diff| 1.624e-07 (rel 1.82e-07), 0 of 1048576 outside 2e-4, |ref| max 8.900e-01",
    "   dispatch: first 87.84 ms, 1.45 ms over 10 evals",
    "   PASS",
    "",
    "== long16: n_kv 2048, n_tokens 16, n_head 64, d 576, dv 512, live 24, limit 2048 (host 395 ms)",
    "   tiled vs host: max |diff| 4.945e-01 (rel 9.34e-01), 523487 of 524288 outside 2e-4, |ref| max 5.295e-01",
    "   dispatch: first 13.96 ms, 14.02 ms over 10 evals",
    "   FAIL",
    "FAILURES",
])
CONV_LOG = "\n".join([
    "debug Vulkan0: in [8 8 16 1] kernel [1 1 16 64] out [8 8 64 1]",
    "  mm           107.4 us/op     1.22 GFLOP/s  | vs cpu: max_abs 9.537e-07  nmse 9.154e-15  cos 1.0000000  nan 0",
    "  f16          114.9 us/op     1.14 GFLOP/s  | vs cpu: max_abs 5.087e-03  nmse 5.041e-07  cos 0.9999997  nan 0",
    "  x290f16 vs mm: max_abs 5.087e-03 nmse 5.041e-07 cos 0.9999997 nan 0",
])


class LayoutKernelParsing(unittest.TestCase):
    def test_hy4c_metric_and_bench_pairing(self):
        cases = L.parse_hy4c(HY4C_METRIC + "\n" + HY4C_BENCH)
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case["type"], "csq8")
        self.assertFalse(case["ids"])
        self.assertEqual(case["k"], 3072)
        self.assertEqual(case["nmse"], 1.145e-12)
        self.assertEqual(case["nan"], 0)
        self.assertIsNone(case["cos"])
        self.assertEqual(case["time"]["us_per_op"], 41.133)
        self.assertIs(case["pass"], True)

    def test_hy4c_ids_and_failure_condition(self):
        cases = L.parse_hy4c(HY4C_IDS + "\n" + HY4C_IDS_BENCH)
        self.assertEqual(cases[0]["ids"], True)
        self.assertEqual(cases[0]["experts"], 160)
        self.assertEqual(cases[0]["use"], 16)
        self.assertIs(cases[0]["pass"], True)
        bad = L.parse_hy4c(HY4C_METRIC.replace("nan/inf 0", "nan/inf 2"))
        self.assertIs(bad[0]["pass"], False)

    def test_attention_verdicts_and_time(self):
        cases = L.parse_attention(ATTN_LOG)
        self.assertEqual([c["name"] for c in cases], ["prefill64", "long16"])
        self.assertIs(cases[0]["pass"], True)
        self.assertEqual(cases[0]["n_head"], 32)
        self.assertEqual(cases[0]["max_abs_vs_host"], 1.624e-07)
        self.assertEqual(cases[0]["time"], {"first_ms": 87.84, "ms_per_eval": 1.45, "evals": 10})
        self.assertIs(cases[1]["pass"], False)

    def test_conv_variants_with_cos_and_double_spaces(self):
        cases = L.parse_conv(CONV_LOG)
        self.assertEqual(len(cases), 1)
        variants = {v["variant"]: v for v in cases[0]["variants"]}
        self.assertEqual(set(variants), {"mm", "f16", "x290f16 vs mm"})
        self.assertEqual(variants["mm"]["cos"], 1.0)
        self.assertEqual(variants["mm"]["us_per_op"], 107.4)
        self.assertEqual(variants["f16"]["nmse"], 5.041e-07)

    def test_read_text_handles_utf16_crlf_and_bom(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            p = d / "probe.log"
            p.write_bytes(("\ufeff" + ATTN_LOG.replace("\n", "\r\n")).encode("utf-16-le"))
            text = L.read_text(p)
            self.assertNotIn("\r", text)
            self.assertFalse(text.startswith("\ufeff"))
            self.assertIs(L.parse_attention(text)[0]["pass"], True)

    def test_tensor_case_resolution_and_refusal(self):
        table = {"data_offset": 1000, "tensors": {
            "w.weight": {"dims": [1024, 8], "type": 151, "offset": 200},
            "w.weight.scale": {"dims": [2, 8], "type": 0, "offset": 200 + 2 * 192 * 8},
        }}
        resolved = L.resolve_tensor_case({"name": "w", "type": "csq8", "tensor": "w.weight"}, table, "pack.gguf")
        self.assertEqual((resolved["k"], resolved["m"]), (1024, 8))
        self.assertEqual(resolved["codes_offset"], 1200)
        self.assertEqual(resolved["codes_bytes"], 192 * 2 * 8)
        self.assertEqual(resolved["scales_offset"], 1200 + 192 * 2 * 8)
        with self.assertRaises(ValueError):
            L.resolve_tensor_case({"name": "w", "type": "csq4", "tensor": "w.weight"}, table, "pack.gguf")
        broken = json.loads(json.dumps(table))
        broken["tensors"]["w.weight.scale"]["offset"] += 4
        with self.assertRaises(ValueError):
            L.resolve_tensor_case({"name": "w", "type": "csq8", "tensor": "w.weight"}, broken, "pack.gguf")

    def test_build_commands(self):
        tensor_cmd = L.build_hy4c_command("probe.exe", {"type": "csq8", "tensor": "w.weight", "n": 1},
                                          {"data_offset": 0, "tensors": {
                                              "w.weight": {"dims": [512, 2], "type": 151, "offset": 0},
                                              "w.weight.scale": {"dims": [1, 2], "type": 0, "offset": 2 * 192}}},
                                          "pack.gguf")
        self.assertEqual(tensor_cmd[tensor_cmd.index("--from-file") + 1], "pack.gguf")
        self.assertEqual(tensor_cmd[tensor_cmd.index("--codes-offset") + 1], "0")
        ids_cmd = L.build_hy4c_command("probe.exe", {"type": "csq4", "ids": True, "k": 1536, "m": 1536,
                                                     "experts": 160, "use": 16, "act_rows": 1, "n": 1,
                                                     "repeat": 300})
        self.assertIn("--ids", ids_cmd)
        self.assertEqual(ids_cmd[ids_cmd.index("--experts") + 1], "160")
        attn_cmd = L.build_attention_command("attn.exe", {"args": ["--case", "all", "--kv", "f16"]})
        self.assertEqual(attn_cmd[attn_cmd.index("--bench") + 1], "20")
        self.assertEqual(attn_cmd[attn_cmd.index("--kv") + 1], "f16")

    def test_report_and_summary(self):
        cases = L.parse_hy4c(HY4C_METRIC + "\n" + HY4C_BENCH) + L.parse_attention(ATTN_LOG)
        report = L.build_report(["synthetic"], cases, pack="pack.gguf")
        self.assertEqual(report["summary"]["hy4c"]["cases"], 1)
        self.assertEqual(report["summary"]["attention"]["failed"], 1)
        text = L.render_markdown(report)
        self.assertIn("Layout/kernel probe report", text)
        self.assertIn("1.145e-12", text)
        self.assertIn("FAIL", text)

    def test_strict_and_run_failures(self):
        report = L.build_report(["synthetic"], L.parse_attention(ATTN_LOG), runs=[
            {"probe": "hy4c", "name": "missing probe", "ok": False, "exit_code": 1, "error": "cannot start"}])
        self.assertEqual(report["summary"]["run_failures"], 1)
        self.assertIn("Probe runs that produced no case", L.render_markdown(report))
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            log = write_text(d / "probe.log", ATTN_LOG)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = L.main(["--log", str(log), "--out", str(d / "out"), "--strict"])
            self.assertEqual(code, 1)

    def test_main_parses_a_log_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            log = write_text(d / "probe.log", HY4C_METRIC + "\n" + HY4C_BENCH + "\n" + ATTN_LOG)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = L.main(["--log", str(log), "--out", str(d / "out")])
            self.assertEqual(code, 0)
            payload = json.loads((d / "out" / "layout-kernel.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["tool"], "layout_kernel_report")
            self.assertEqual(len(payload["cases"]), 3)
            self.assertIn("attention", (d / "out" / "layout-kernel.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
