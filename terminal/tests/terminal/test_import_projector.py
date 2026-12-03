"""Importing a model together with its picture reader (mmproj), and the plain words when a model type is not ours."""

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from unittest import mock

import setup
from strata_cli.cli import main
from strata_control import models
from tests.terminal.sparse import make_sparse
from tests.terminal.test_models import gguf_fixture


def projector_fixture(projector_type="qwen3vl_merger", architecture="clip", tensors=1) -> bytes:
    """A minimal clip reader. `tensors` 2 is for a sparse file given the pinned size: the preflight rejects a one-tensor
    GGUF whose size is mostly trailing bytes as unexplained."""
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    pairs = [("general.architecture", 8, string(architecture)), ("clip.projector_type", 8, string(projector_type))]
    header = (b"GGUF" + struct.pack("<IQQ", 3, tensors, len(pairs)) +
              b"".join(string(key) + struct.pack("<I", kind) + value for key, kind, value in pairs))
    for index in range(tensors):
        header += string(f"v.blk.{index}.attn_q.weight") + struct.pack("<IQIQ", 1, 64, 1, 128 * index)
    return header + b"\x00" * (-len(header) % 32) + b"\x00" * (128 * tensors)


class ImportProjectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "model"
        self.source.mkdir()

    def plan(self, path):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["models", "import", str(path), "--plan", "--output", "json"])
        return json.loads(output.getvalue())["plan"]

    def model(self, **kwargs):
        first = self.source / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00001.gguf"
        first.write_bytes(gguf_fixture(**kwargs))
        return first

    def test_pinned_projector_next_to_a_model_means_pictures(self):
        self.model()
        file = self.source / "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        file.write_bytes(projector_fixture())
        with mock.patch.dict(models.PINNED_PROJECTORS, {file.name.lower(): file.stat().st_size}):
            plan = self.plan(self.source)
        self.assertTrue(plan["reads_pictures"])
        self.assertEqual(plan["projectors"][0]["status"], "ok")
        self.assertIn("pictures will work", plan["messages"][0])

    def sparse_reader(self, path: Path, size: int) -> None:
        """A reader with a real header and the pinned size, without writing its bytes (as other tests do)."""
        make_sparse(path, size, head=projector_fixture(tensors=2))

    def test_swift_and_ornith_official_readers_are_pinned(self):
        """Each family's own reader - setup.py's SWIFT_FILES and ORNITH_FILES pins - is the file the preview calls official."""
        cases = (("Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00001.gguf",
                  "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf", setup.SWIFT_FILES),
                 ("Ornith-1.5-35B-Q4_K_M.gguf", "mmproj-Ornith-1.5-35B-BF16.gguf", setup.ORNITH_FILES))
        for model_name, reader, pins in cases:
            with self.subTest(reader=reader):
                folder = Path(self.temp.name) / reader[:-len(".gguf")]
                folder.mkdir()
                (folder / model_name).write_bytes(gguf_fixture())       # any valid model file: the reader's pin is what this checks
                self.sparse_reader(folder / reader, pins[reader][0])
                plan = self.plan(folder)
                self.assertTrue(plan["reads_pictures"])
                self.assertEqual(plan["projectors"][0]["status"], "ok")
                self.assertTrue(any("pictures will work" in message for message in plan["messages"]))

    def test_same_name_but_another_size_is_not_called_official(self):
        self.model()
        (self.source / "mmproj-Qwen3.8-Flash-Next-BF16.gguf").write_bytes(projector_fixture())
        plan = self.plan(self.source)
        self.assertEqual(plan["projectors"][0]["status"], "other_name")

    def test_projector_beside_a_chosen_model_file_is_found(self):
        first = self.model()
        (self.source / "mmproj-F16.gguf").write_bytes(projector_fixture())
        plan = self.plan(first)
        self.assertEqual([p["name"] for p in plan["projectors"]], ["mmproj-F16.gguf"])
        self.assertTrue(plan["reads_pictures"])

    def test_projector_of_another_kind_is_not_used(self):
        self.model()
        (self.source / "mmproj-other.gguf").write_bytes(projector_fixture("mlp"))
        plan = self.plan(self.source)
        self.assertFalse(plan["reads_pictures"])
        self.assertEqual(plan["projectors"][0]["status"], "unsupported")
        self.assertIn("Custom model API", plan["projectors"][0]["plain"])

    def test_other_name_projector_of_our_kind_is_explained(self):
        self.model()
        (self.source / "mmproj-mine.gguf").write_bytes(projector_fixture())
        plan = self.plan(self.source)
        self.assertEqual(plan["projectors"][0]["status"], "other_name")
        self.assertTrue(plan["reads_pictures"])

    def test_unsupported_model_type_says_custom_api(self):
        first = self.source / "SmolVLM-256M-Q8_0.gguf"
        first.write_bytes(gguf_fixture(architecture="llama"))
        (self.source / "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf").write_bytes(projector_fixture("idefics3"))
        plan = self.plan(self.source)
        self.assertEqual(plan["file_set_status"], "invalid_or_incomplete")
        self.assertFalse(plan["reads_pictures"])
        self.assertEqual(plan["messages"], ["This model type isn't supported by the Strata engine. "
                                            "Add it as a Custom model API (llama-server) instead."])

    def test_choosing_the_projector_itself_says_so(self):
        projector = self.source / "mmproj-F16.gguf"
        projector.write_bytes(projector_fixture())
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["models", "import", str(projector), "--plan", "--output", "json"])
        self.assertEqual(code, 5)
        self.assertIn("picture reader", json.dumps(json.loads(output.getvalue())))


if __name__ == "__main__":
    unittest.main()
