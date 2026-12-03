#!/usr/bin/env python3
"""The Hy4 gate must send the pack's chat turn, not a hand-wrapped prompt.

The expected ids are the tokenization of the rendered turn on the reference pack
(`Hy4-flash-Uncensored-Compact`): `test-chat-template` renders `tokenizer/chat_template.jinja`
for one user message with `add_generation_prompt`, and `llama-tokenize` turns that text into
the ids below.  A change to the prompt, or a regression to the old bare turn, fails here
without needing a model or a GPU.
"""
import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hy4_gate", ROOT / "port" / "tools" / "hy4-gate.py")
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)

CHAT_IDS = [120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121, 120025,
            120000, 3717, 120001, 16, 803, 220, 16, 416, 120025, 120000, 611, 10372, 120001, 120029, 120030]
CHAT_THINK_IDS = [120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 19369, 120025,
                  120000, 3717, 120001, 16, 803, 220, 16, 416, 120025, 120000, 611, 10372, 120001, 120029]
BARE_IDS = [120000, 3717, 120001, 16, 10, 16, 28, 120025, 120000, 611, 10372, 120001]


class PromptTest(unittest.TestCase):
    def test_chat_mode_is_the_template_no_think_turn(self):
        self.assertEqual(GATE.MODES["chat"]["ids"], CHAT_IDS)
        text = GATE.MODES["chat"]["text"]
        self.assertTrue(text.startswith(GATE.S + "system" + GATE.M))
        self.assertIn(GATE.R + "reasoning_effort:no_think" + GATE.E, text)
        self.assertTrue(text.endswith(GATE.S + "assistant" + GATE.M + GATE.THINK + GATE.THINK_END))

    def test_chat_think_mode_is_the_template_default_turn(self):
        self.assertEqual(GATE.MODES["chat-think"]["ids"], CHAT_THINK_IDS)
        text = GATE.MODES["chat-think"]["text"]
        self.assertIn(GATE.R + "reasoning_effort:high" + GATE.E, text)
        self.assertTrue(text.endswith(GATE.S + "assistant" + GATE.M + GATE.THINK))
        self.assertNotIn(GATE.THINK_END, text)

    def test_bare_mode_keeps_the_old_prompt(self):
        # The old prompt is kept for comparison only: it has neither the synthetic system turn nor
        # the think block the template writes.
        self.assertEqual(GATE.MODES["bare"]["ids"], BARE_IDS)
        text = GATE.MODES["bare"]["text"]
        self.assertNotIn(GATE.R, text)
        self.assertNotIn(GATE.THINK, text)
        self.assertTrue(text.startswith(GATE.S + "user" + GATE.M))

    def test_completion_mode_is_plain_text(self):
        self.assertEqual(GATE.MODES["completion"]["ids"], [16, 803, 220, 16, 416])
        self.assertEqual(GATE.MODES["completion"]["text"], "1 + 1 =")

    def test_answer_check(self):
        self.assertTrue(GATE.gate_pass("2"))
        self.assertTrue(GATE.gate_pass(" 2\n"))
        self.assertFalse(GATE.gate_pass("中小"))
        self.assertFalse(GATE.gate_pass(""))

    def test_prompt_ids_are_read_back_from_the_engine_log(self):
        log = "[strata-vk] prompt ids: 120000,3717,120001\n"
        self.assertEqual(GATE.prompt_ids_from_log(log), [120000, 3717, 120001])


if __name__ == "__main__":
    unittest.main()
