"""serve/test_bonsai_config.py - what the server hands the Ternary Bonsai engine (arch qwen35): the config's pictures
("vision" section -> --vision), the family's model name, and the Qwen picture markers its template writes.

    python -m unittest serve.test_bonsai_config
"""
from __future__ import annotations

import unittest

from serve.server import ByteTokenizer, engine_args, model_card_sampling
from serve.server_parts.base import IMAGE_PAD, VISION_START, expand_images, image_markers
from serve.server_parts.http_api import FAMILY_MODEL_NAMES, default_model_name


def cfg(**kw):
    base = {"arch": "qwen35", "exe": "strata",
            "args": ["--native", "/m/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "--max-context", "32768", "--prefill", "auto"]}
    base.update(kw)
    return base


class BonsaiConfig(unittest.TestCase):
    def test_the_family_name(self):
        self.assertEqual(default_model_name({"arch": "qwen35"}), "ternary-bonsai")
        self.assertEqual(FAMILY_MODEL_NAMES["qwen35"], "ternary-bonsai")
        # a written model_name still wins, as for every family
        self.assertEqual(default_model_name({"arch": "qwen35", "model_name": "ternary-bonsai-2.5-ptq1_0"}),
                         "ternary-bonsai-2.5-ptq1_0")

    def test_a_vision_section_starts_the_engine_with_pictures_and_no_mtp_count(self):
        v = {"exe": "strata-vision", "mmproj": "/m/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
             "model": "/m/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "gpu": True, "max_tokens": 1024}
        a = engine_args(cfg(vision=v))
        self.assertIn("--vision", a)
        self.assertNotIn("--mtp", a)

    def test_the_model_card_sampling_is_the_bonsai_one(self):
        self.assertEqual(model_card_sampling("qwen35", True),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual(model_card_sampling("qwen35", False),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5})


class QwenMarkers(unittest.TestCase):
    """Bonsai's chat template writes Qwen's `<|vision_start|><|image_pad|><|vision_end|>` (its GGUF carries the same
    control tokens as the Qwen tokenizer), so the server's marker selection and expansion are the Qwen ones."""

    def test_the_qwen_pair_is_selected_and_expanded(self):
        tok = ByteTokenizer()
        start = tok.encode(VISION_START, parse_special=True)[0]
        pad = tok.encode(IMAGE_PAD, parse_special=True)[0]
        end = tok.encode("<|vision_end|>", parse_special=True)[0]
        pad_text, got_pad, got_start = image_markers(tok, [start, pad, end])
        self.assertEqual((pad_text, got_pad, got_start), (IMAGE_PAD, pad, start))
        head = tok.encode("look: ")
        ids = head + [start, pad, end] + tok.encode(" answer")
        out = expand_images(ids, pad, start, tok.encode(IMAGE_PAD, parse_special=False), [6])
        self.assertEqual(out[len(head):len(head) + 8], [start] + [pad] * 6 + [end])
        self.assertEqual(out.count(pad), 6)


if __name__ == "__main__":
    unittest.main()
