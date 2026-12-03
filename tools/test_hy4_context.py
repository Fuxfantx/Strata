#!/usr/bin/env python3
"""Every Hy4 cache must follow the context type, not just the attention cache.

The pack carries one nextn block after the trunk.  `hparams.n_layer()` counts the trunk,
`hparams.n_layer_all` counts trunk + nextn, and a decoder context must never reserve a cache
row for the nextn block.  The MLA and SWA filters already branch on the context type; the
indexer cache is a third cache and has to branch the same way.  This is a source contract
test: it needs no model, no GPU and no engine process.

    python -m pytest tools/test_hy4_context.py -q
"""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = (ROOT / "port" / "llama-overlay-vanilla" / "src" / "llama-model.cpp").read_text(encoding="utf-8")
CREATE_MEMORY = MODEL.index("llama_memory_i * llama_model::create_memory")
HY4_START = MODEL.index("case LLM_ARCH_HY_V4:", CREATE_MEMORY)
HY4_END = MODEL.index("case LLM_ARCH_DOTS3NOTE:", HY4_START)
HY4 = MODEL[HY4_START:HY4_END]
HPARAMS = (ROOT / "port" / "llama-overlay-vanilla" / "src" / "llama-hparams.cpp").read_text(encoding="utf-8")
GRAPH_H = (ROOT / "port" / "llama-overlay-vanilla" / "src" / "llama-graph.h").read_text(encoding="utf-8")
GRAPH = (ROOT / "port" / "llama-overlay-vanilla" / "src" / "llama-graph.cpp").read_text(encoding="utf-8")


def body_after(text, marker):
    """Return the brace-balanced body of the first `marker` definition."""
    start = text.index(marker)
    start = text.index("{", start + len(marker))
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError("unbalanced braces after " + marker)


class Hy4FilterTest(unittest.TestCase):
    def test_n_layer_is_the_trunk(self):
        self.assertIn("return n_layer_all - n_layer_nextn;", HPARAMS)

    def test_mla_filter_splits_decoder_and_mtp(self):
        body = body_after(HY4, "llama_kv_cache::layer_filter_cb filter_mla")
        self.assertIn("LLAMA_CONTEXT_TYPE_MTP", body)
        self.assertIn("il >= hparams.n_layer()", body)
        self.assertIn("il <  hparams.n_layer()", body)

    def test_indexer_filter_splits_decoder_and_mtp(self):
        body = body_after(HY4, "llama_kv_cache::layer_filter_cb filter_lid_full")
        self.assertIn("LLAMA_CONTEXT_TYPE_MTP", body)
        self.assertIn("il >= hparams.n_layer()", body)
        self.assertIn("il <  hparams.n_layer()", body)
        self.assertIn("is_indexer_full(il)", body)

    def test_decoder_graph_loops_the_trunk(self):
        self.assertRegex(GRAPH, r"n_layer\s+\(hparams\.n_layer\(\)\)")
        self.assertIn("const int64_t n_layer;", GRAPH_H)
        self.assertNotIn("n_layer (hparams.n_layer_all)", GRAPH)

    def test_dsa_iswa_cache_has_no_layer_debug_prints(self):
        # The layer 42 prints were temporary diagnosis; the filters decide silently.
        iswa = (ROOT / "port" / "llama-overlay-vanilla" / "src" / "llama-kv-cache-dsa-iswa.cpp").read_text(
            encoding="utf-8")
        self.assertNotIn("rejected by mla", iswa)
        self.assertIsNone(re.search(r"fprintf\(\s*stderr", iswa))


if __name__ == "__main__":
    unittest.main()
