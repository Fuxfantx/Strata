#!/usr/bin/env python3
"""The H9RT router-trace format: the engine writes whole records or stops, and the reader says which it found.

The writer is STRATA_VK_ROUTER_TRACE in port/engine/vk-engine-load.cpp, the reader is
port/tools/expert-frequency.py.  The fixtures are synthetic bytes: no engine, no model, no GPU.

    python -m unittest discover -s port/tests -p "test_*.py"
"""
import importlib.util
import pathlib
import struct
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "port" / "tools" / "expert-frequency.py"

_spec = importlib.util.spec_from_file_location("expert_frequency", TOOL)
EF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EF)

HEADER = b"H9RT" + struct.pack("<I", 1)


def record(layer, top_k, ids):
    """One H9RT v1 record: u32 layer, u32 top_k, u32 n_tokens, i32 ids[top_k * n_tokens]."""
    assert top_k > 0 and len(ids) % top_k == 0
    return struct.pack("<III", layer, top_k, len(ids) // top_k) + struct.pack("<%di" % len(ids), *ids)


class RouterTrace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="h9rt-")
        self.addCleanup(self.tmp.cleanup)

    def write(self, data):
        path = pathlib.Path(self.tmp.name) / "trace.bin"
        path.write_bytes(data)
        return str(path)

    def test_reads_layers_ids_and_token_counts(self):
        path = self.write(HEADER + record(0, 2, [3, 1, 4, 1]) + record(7, 1, [9]))
        counts, tokens, records = EF.load_trace(path)
        self.assertEqual([r[0] for r in records], [0, 7])
        self.assertEqual(tokens, {0: 2, 7: 1})
        self.assertEqual(counts[0][1], 2)   # the id appears twice in the two token rows
        self.assertEqual(counts[0][3], 1)
        self.assertEqual(counts[7][9], 1)

    def test_truncated_ids_block_is_reported(self):
        # The final record claims 2x2 ids and carries 3: a short write, which the engine's writer now stops on.
        path = self.write(HEADER + record(0, 2, [3, 1, 4, 1])[:-4])
        with self.assertRaises(SystemExit) as caught:
            EF.load_trace(path)
        message = str(caught.exception)
        self.assertIn("truncated record for layer 0", message)
        self.assertIn("3 of 4 id(s)", message)

    def test_truncated_record_header_is_reported(self):
        path = self.write(HEADER + struct.pack("<III", 0, 2, 2)[:7])
        with self.assertRaises(SystemExit) as caught:
            EF.load_trace(path)
        self.assertIn("truncated record header", str(caught.exception))

    def test_wrong_magic_or_version_is_refused(self):
        bad_magic = self.write(b"NOPE" + struct.pack("<I", 1))
        with self.assertRaises(SystemExit) as caught:
            EF.load_trace(bad_magic)
        self.assertIn("not an H9RT router trace", str(caught.exception))

        bad_version = self.write(b"H9RT" + struct.pack("<I", 2))
        with self.assertRaises(SystemExit) as caught:
            EF.load_trace(bad_version)
        self.assertIn("this tool reads version 1", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
