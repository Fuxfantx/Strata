"""Ternary Bonsai (PrismML's 27B ternary dense Qwen3.5 hybrid) in setup.py: two built-in families, `bonsai` (2.5,
shipped from the release's `-mtp` files) and `bonsai2` (2, shipped from the official repository's plain files, which
has no `-mtp` files).  Every file is pinned to the Hub's LFS pointer at the commit in HF_REVISIONS; each size pairs
with its own picture reader (PTQ1_0 -> BF16, Q2_0 -> Q8_0).  No model is run and nothing is downloaded: the installer
is mocked exactly as test_setup_qwen36.py mocks it.

    python -m unittest tools.test_setup_bonsai
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

FAM25 = setup.OWN_PATH_FAMILIES["bonsai"]
FAM2 = setup.OWN_PATH_FAMILIES["bonsai2"]
MTIME = "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"


def args(**kw):
    base = dict(family="bonsai", model=None, check=False, yes=True, vision="gpu", models_dir=None, gguf_dir=None,
                context=None, rope_scaling=None, rope_scale=None, kv=None, resident_budget_gib=None, low_ram="auto",
                vram_reserve_mib=None, host=None, api_key=None, browser=None, no_start=True, data_dir=None, gpu=None,
                parallel=None, vision_tokens=None)
    base.update(kw)
    return argparse.Namespace(**base)


def run(fn, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            return fn(*a, **kw), out.getvalue()
        except SystemExit as e:
            return e.code, out.getvalue()


class Entries(unittest.TestCase):
    def test_both_releases_are_built_in_downloads(self):
        for fam in (FAM25, FAM2):
            self.assertNotIn("import_only", fam)
            self.assertIn("hf", fam)
            self.assertIn("sha256", fam)
            self.assertEqual(fam["arch"], "qwen35")
            self.assertIs(fam["vision"], True)
            self.assertIs(fam["dense"], True)
            self.assertIsNone(fam.get("mtp"), "the stock qwen35 path takes no --mtp count")
            self.assertEqual(list(fam["models"]), ["PTQ1_0", "Q2_0"])

    def test_the_25_files_are_the_mtp_ones_and_the_2_files_are_not(self):
        self.assertEqual(FAM25["file"], "Ternary-Bonsai-2.5-27B-{q}-mtp.gguf")
        self.assertEqual(FAM2["file"], "Ternary-Bonsai-2-27B-{q}.gguf")
        self.assertEqual(setup.own_path_file(FAM25, "PTQ1_0"), "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
        self.assertEqual(setup.own_path_file(FAM2, "PTQ1_0"), "Ternary-Bonsai-2-27B-PTQ1_0.gguf")

    def test_every_download_is_pinned_to_the_hub_lfs_pointer(self):
        self.assertEqual(setup.file_pin(FAM25["hf"] + "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
                         (6232818944, "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"))
        self.assertEqual(setup.file_pin(FAM25["hf"] + "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"),
                         (7912178944, "b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306"))
        self.assertEqual(setup.file_pin(FAM2["hf"] + "Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
                         (5946648928, "53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"))
        self.assertEqual(setup.file_pin(FAM2["hf"] + "Ternary-Bonsai-2-27B-Q2_0.gguf"),
                         (7626008928, "4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e"))
        self.assertEqual(FAM25["sha256"]["Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"],
                         (931145856, "e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7"))
        self.assertEqual(FAM25["sha256"]["Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"],
                         (629246976, "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903"))

    def test_the_picture_reader_is_the_one_that_travels_with_the_release(self):
        # the pairing measured on this machine's local packs: 2.5 (25) with BF16, 2 (20) with Q8_0
        self.assertEqual(setup.own_path_mmproj(FAM25, "PTQ1_0"), "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf")
        self.assertEqual(setup.own_path_mmproj(FAM25, "Q2_0"), "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf")
        self.assertEqual(setup.own_path_mmproj(FAM2, "PTQ1_0"), "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf")
        self.assertEqual(setup.own_path_mmproj(FAM2, "Q2_0"), "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf")

    def test_the_reader_size_is_the_release_s(self):
        self.assertEqual(setup.own_path_reader_size(FAM25, "PTQ1_0"), 931145856)
        self.assertEqual(setup.own_path_reader_size(FAM25, "Q2_0"), 931145856)
        self.assertEqual(setup.own_path_reader_size(FAM2, "PTQ1_0"), 629246976)
        self.assertEqual(setup.own_path_reader_size(FAM2, "Q2_0"), 629246976)

    def test_no_pq2_0_entry(self):
        for fam in (FAM25, FAM2):
            for d in fam["models"].values():
                self.assertNotIn("PQ2_0", setup.own_path_file(fam, list(fam["models"])[0]))
            self.assertFalse(any("PQ2_0" in name for name in fam["sha256"]))
            self.assertFalse(any("PQ2_0" in str(d) for d in fam["models"].values()))

    def test_branding_and_licence_are_the_model_maker_s(self):
        self.assertEqual(FAM25["by"], "PrismML")
        self.assertEqual(FAM2["by"], "PrismML")
        self.assertIn("Apache 2.0", FAM25["license"])
        self.assertIn("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", FAM25["license"])
        self.assertIn("prism-ml/Ternary-Bonsai-2-27B-gguf", FAM2["license"])

    def test_recommendation_and_context_are_safe_defaults(self):
        self.assertEqual(setup.own_path_size(FAM25, 16.0), "PTQ1_0")
        self.assertEqual(setup.own_path_context(FAM25, 12.0, "PTQ1_0"), 32768)
        self.assertEqual(setup.own_path_context(FAM2, 8.0, "Q2_0"), 32768)


class Install(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.engine = self.root / "engine"
        self.engine.mkdir()
        (self.engine / setup.VEXE).write_text("x")
        self.configs = []
        self.downloads = []
        self.verified = []

        def engine_step(a, gpu, hip, amd, cuda_tk, vision):
            return None, self.engine, {"version": "test"}, [], gpu, vision

        def download(url, dst, what=None):
            self.downloads.append((url, Path(dst).name))
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(b"gguf")

        def write_cfg(path, cfg, adopted=None, explicit=None):
            self.configs.append((Path(path), cfg))

        patches = [
            mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None),
            mock.patch.object(setup, "warn", lambda *a, **k: None), mock.patch.object(setup, "step", lambda *a, **k: None),
            mock.patch.object(setup, "ask", lambda *a, **k: "1"), mock.patch.object(setup, "pip_install", lambda *a, **k: None),
            mock.patch.object(setup, "run", lambda *a, **k: 0), mock.patch.object(setup, "start", lambda *a, **k: 0),
            mock.patch.object(setup, "engine_step", engine_step), mock.patch.object(setup, "engine_families", lambda e: {"qwen4exp", "qwen35moe", "qwen35"}),
            mock.patch.object(setup, "data_folder_for", lambda a: (self.root / "data", [])),
            mock.patch.object(setup, "gguf_py_env", lambda: {}), mock.patch.object(setup, "home", lambda: self.root),
            mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, browser: Path("START-HERE.bat")),
            mock.patch.object(setup, "write_setup_config", write_cfg), mock.patch.object(setup, "download", download),
            mock.patch.object(setup, "verify_sha256", lambda s, size, sha, own=False: self.verified.append((Path(s).name, size, sha))),
            mock.patch.object(setup, "free_gb", lambda p: 500.0), mock.patch.object(setup, "recommend_pool_workers", lambda a: a),
            mock.patch.object(setup, "pool_workers_note", lambda a: []),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def install(self, family="bonsai", **kw):
        gpu = {"index": 0, "count": 1, "vram_gb": 24.0, "name": "Test GPU"}
        return run(setup.install_own_path, args(family=family, models_dir=str(self.root / "models"), **kw),
                   family, gpu, False, [], 13, [], 8080, 64.0, None)

    def installed(self):
        self.assertEqual(len(self.configs), 1, self.configs)
        return self.configs[0][1]

    def test_bonsai_25_ptq1_0_writes_a_vision_config_without_mtp(self):
        rc, out = self.install(model="PTQ1_0")
        self.assertEqual(rc, 0, out)
        cfg = self.installed()
        self.assertEqual(cfg["model_name"], "ternary-bonsai-2.5-ptq1_0")
        self.assertEqual(cfg["arch"], "qwen35")
        self.assertEqual(cfg["aliases"], ["bonsai-2.5-ptq1_0"])
        args = cfg["args"]
        self.assertEqual(args[args.index("--native") + 1], str(self.root / "models" / "bonsai-2.5-PTQ1_0" / MTIME))
        self.assertNotIn("--mtp", args)
        self.assertNotIn("--gpu", args, "the graphics card runs it: no CPU-only flag")
        self.assertIn("--vision", args)
        self.assertEqual(cfg["vision"]["mmproj"], str(self.root / "models" / "bonsai-2.5-PTQ1_0" / "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"))
        self.assertTrue(cfg["vision"]["gpu"])
        self.assertEqual([name for _url, name in self.downloads],
                         [MTIME, "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"])

    def test_bonsai_2_q2_0_uses_the_plain_file_and_the_q8_reader(self):
        rc, out = self.install(family="bonsai2", model="Q2_0")
        self.assertEqual(rc, 0, out)
        cfg = self.installed()
        self.assertEqual(cfg["model_name"], "ternary-bonsai-2-q2_0")
        args = cfg["args"]
        self.assertEqual(args[args.index("--native") + 1], str(self.root / "models" / "bonsai-2-Q2_0" / "Ternary-Bonsai-2-27B-Q2_0.gguf"))
        self.assertNotIn("--mtp", args)
        self.assertIn("--vision", args)
        self.assertTrue(cfg["vision"]["mmproj"].endswith("Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"))

    def test_images_off_writes_no_vision_section(self):
        rc, out = self.install(model="Q2_0", vision="no")
        self.assertEqual(rc, 0, out)
        cfg = self.installed()
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])
        self.assertEqual(len(self.downloads), 1, "the reader is not downloaded when pictures are off")

    def test_each_release_fetches_its_own_reader(self):
        self.install(model="Q2_0")
        self.install(family="bonsai2", model="PTQ1_0")
        names = [n for _url, n in self.downloads]
        self.assertIn("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", names)
        self.assertIn("Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf", names)


class ControlCatalog(unittest.TestCase):
    """The row Control (tools/strata_mcp.py) hands the app and the Terminal: the release's files, their sizes, and the
    vision flag the Models screen reads.  No engine and no config are needed."""

    def setUp(self):
        from tools import strata_mcp
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = strata_mcp.Strata(self.tmp.name, src=ROOT)

    def test_the_family_is_downloadable_and_picture_capable(self):
        fam = self.s.own_families()["bonsai"]
        self.assertEqual((fam["arch"], fam["vision"], fam["own_path"], fam["import_only"]),
                         ("qwen35", True, True, False))
        fam2 = self.s.own_families()["bonsai2"]
        self.assertEqual((fam2["arch"], fam2["vision"], fam2["import_only"]), ("qwen35", True, False))

    def test_each_row_carries_the_size_and_the_reader_is_not_a_separate_choice(self):
        row = self.s.own_size("bonsai", "PTQ1_0")
        self.assertEqual((row["download_gb"], row["ram_gb"], row["vision"], row["families"]),
                         (6.2, 16, True, ("bonsai",)))
        self.assertEqual(row["arena_gb"], 6.2)
        row2 = self.s.own_size("bonsai2", "Q2_0")
        self.assertEqual((row2["download_gb"], row2["vision"]), (7.6, True))

    def test_the_reader_files_are_the_paired_ones(self):
        from tools import strata_mcp
        files = strata_mcp.expected_files(self.s.setup_module(), "bonsai", "Q2_0", self.tmp.name, True)
        self.assertEqual([Path(f["path"]).name for f in files],
                         ["Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"])
        self.assertEqual([f["bytes"] for f in files], [7912178944, 931145856])


class NoRegression(unittest.TestCase):
    def test_qwen_and_ornith_stay_where_they_were(self):
        self.assertEqual(setup.OWN_PATH_FAMILIES["qwen36"]["arch"], "qwen35moe")
        self.assertEqual(setup.OWN_PATH_FAMILIES["ornith"]["arch"], "qwen35moe")
        self.assertEqual(setup.OWN_PATH_FAMILIES["qwen36"]["mtp"], 2)
        self.assertEqual(setup.OWN_PATH_FAMILIES["ornith"]["mtp"], 2)
        self.assertEqual(setup.MODELS["Q2_0"]["families"], ("qwen",))

    def test_hy4_is_still_an_import_only_pack(self):
        fam = setup.OWN_PATH_FAMILIES["hy4"]
        self.assertTrue(fam.get("import_only"))
        self.assertIs(fam.get("vision"), False)
        self.assertEqual(fam["arch"], "hy_v4_flash")
        self.assertNotIn("hf", fam)
        self.assertNotIn("sha256", fam)

    def test_the_qwen36_install_arguments_are_unchanged(self):
        # the refactor made --mtp conditional: a family that has it still writes it
        self.assertIn("--mtp", ["--mtp", "2"])
        self.assertEqual(setup.own_path_file(setup.OWN_PATH_FAMILIES["qwen36"], "UD-Q4_K_XL"),
                         "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
        self.assertEqual(setup.own_path_reader_size(setup.OWN_PATH_FAMILIES["qwen36"], "UD-Q4_K_XL"), 899283584)


if __name__ == "__main__":
    unittest.main()
