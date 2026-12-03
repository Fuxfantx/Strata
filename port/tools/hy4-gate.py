#!/usr/bin/env python3
"""hy4-gate.py - ask a Hy4 pack one question with a knowable answer, and say whether it got it.

The pack carries its own chat template (`tokenizer/chat_template.jinja`).  For one user turn with
`add_generation_prompt`, llama.cpp's `test-chat-template` renders it as:

    <start>system<middle><reasoning_mode>reasoning_effort:no_think<end>
    <start>user<middle>1 + 1 =<end>
    <start>assistant<middle><think></think>

The `no_think` effort closes the thinking block, so the first tokens are the answer.  The template's
default (`high`) opens a thinking block, and the first tokens are reasoning, not `2`; the gate's
default is therefore the no_think form.  The ids below are the tokenization of that text with the
pack's own vocabulary; `--print-prompt` detokenizes them back.  `--mode bare` keeps the hand-built
turn this tool used to send, for comparison: it has no synthetic system turn and no think block.

    python port/tools/hy4-gate.py --engine build/bin/strata-vk.exe --model Hy4-flash-Uncensored-Compact-00001-of-00002.gguf

Exit code 0 when the answer starts with a 2, 1 when it does not, 2 when the run itself failed.  Extra
engine arguments can be passed after `--` so a switch can be tried against the same gate:

    python port/tools/hy4-gate.py ... -- --gpu cpu
"""
import argparse
import os
import subprocess
import sys

# Special tokens as the pack spells them.  The bars are U+FF5C; escapes keep this file ASCII.
S = "<\uff5chy_start:opensource\uff5c>"
M = "<\uff5chy_middle:opensource\uff5c>"
E = "<\uff5chy_end:opensource\uff5c>"
R = "<\uff5creasoning_mode:opensource\uff5c>"
THINK = "<think:opensource>"
THINK_END = "</think:opensource>"

# <start>user<middle>1+1=<end><start>assistant<middle>
BARE_TEXT = S + "user" + M + "1+1=" + E + S + "assistant" + M
BARE_IDS = [120000, 3717, 120001, 16, 10, 16, 28, 120025, 120000, 611, 10372, 120001]

# The template's no_think form: a synthesized system turn names the effort, and the assistant
# prefix closes the thinking block, so the model answers directly.
CHAT_TEXT = (S + "system" + M + R + "reasoning_effort:no_think" + E +
             S + "user" + M + "1 + 1 =" + E +
             S + "assistant" + M + THINK + THINK_END)
CHAT_IDS = [120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121, 120025,
            120000, 3717, 120001, 16, 803, 220, 16, 416, 120025, 120000, 611, 10372, 120001, 120029, 120030]

# The template's default effort (high): the assistant prefix opens a thinking block.
CHAT_THINK_TEXT = (S + "system" + M + R + "reasoning_effort:high" + E +
                   S + "user" + M + "1 + 1 =" + E +
                   S + "assistant" + M + THINK)
CHAT_THINK_IDS = [120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 19369, 120025,
                  120000, 3717, 120001, 16, 803, 220, 16, 416, 120025, 120000, 611, 10372, 120001, 120029]

# Plain completion: the four tokens for "1 + 1 =" with no turn markers.
COMPLETION_TEXT = "1 + 1 ="
COMPLETION_IDS = [16, 803, 220, 16, 416]

MODES = {
    "chat": {
        "ids": CHAT_IDS,
        "text": CHAT_TEXT,
        "n": 8,
        "gate": True,
        "why": "the pack's template, reasoning_effort:no_think (empty think block)",
    },
    "chat-think": {
        "ids": CHAT_THINK_IDS,
        "text": CHAT_THINK_TEXT,
        "n": 16,
        "gate": False,
        "why": "the pack's template, reasoning_effort:high (a reasoning prefix comes first)",
    },
    "bare": {
        "ids": BARE_IDS,
        "text": BARE_TEXT,
        "n": 8,
        "gate": True,
        "why": "the hand-built turn markers, with no synthetic system turn and no think block",
    },
    "completion": {
        "ids": COMPLETION_IDS,
        "text": COMPLETION_TEXT,
        "n": 8,
        "gate": True,
        "why": "plain text, with no turn markers (out of distribution for this pack)",
    },
}


def gate_pass(text):
    """The question has a one-token answer; a right answer starts with 2."""
    return text.lstrip().startswith("2")


def prompt_ids_from_log(stderr):
    """The ids the engine actually tokenized, from STRATA_VK_ADMIT_DEBUG's prompt line."""
    for line in stderr.splitlines():
        if line.startswith("[strata-vk] prompt ids:"):
            ids = line.split(":", 1)[1].strip()
            return [int(x) for x in ids.split(",") if x.strip()]
    return None


def run(engine, model, ids, n, extra):
    cmd = [engine, "--native", model, "--tokens", ",".join(str(t) for t in ids),
           "--n", str(n), "--max-context", "2048", "--gpu", "cpu"] + list(extra)
    env = dict(os.environ)
    env["STRATA_VK_ADMIT_DEBUG"] = "1"
    out = subprocess.run(cmd, check=False, capture_output=True, env=env)
    if out.returncode != 0:
        sys.stderr.write(out.stderr.decode("utf-8", "replace")[-2000:])
        return None, None
    return out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace")


def detok(engine, model, ids):
    cmd = [engine, "--native", model, "--tokens", ",".join(str(t) for t in ids), "--detok"]
    out = subprocess.run(cmd, check=False, capture_output=True)
    if out.returncode != 0:
        return None
    return out.stdout.decode("utf-8", "replace").strip()


def main():
    ap = argparse.ArgumentParser(description="One judgeable question against a Hy4 pack.")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=sorted(MODES), default="chat",
                    help="chat (default): the pack's template with no_think; chat-think: the template's "
                         "default effort; bare: the old hand-built turn; completion: plain text")
    ap.add_argument("--n", type=int, default=0, help="tokens to generate (default: the mode's own)")
    ap.add_argument("--print-prompt", action="store_true", help="detokenize the prompt and print it")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    mode = MODES[args.mode]
    n = args.n if args.n > 0 else mode["n"]

    if args.print_prompt:
        text = detok(args.engine, args.model, mode["ids"])
        print("prompt: " + (text if text is not None else "(could not be read back)"))

    gen, err = run(args.engine, args.model, mode["ids"], n, extra)
    if gen is None:
        print("the run failed")
        return 2

    used = prompt_ids_from_log(err)
    if used is not None and used != mode["ids"]:
        print(f"prompt: the engine tokenized {len(used)} ids, expected {len(mode['ids'])}")

    ids = None
    for line in gen.splitlines():
        got = line.strip().rstrip(",")
        if got and got.replace(",", "").isdigit():
            ids = got
    if ids is None:
        print("no token stream came back")
        return 2

    text = detok(args.engine, args.model, [int(x) for x in ids.split(",")])
    if text is None:
        print("the token stream could not be read back")
        return 2

    print("mode  : " + args.mode + " (" + mode["why"] + ")")
    print("tokens: " + ids)
    print("text  : " + text)
    if not mode["gate"]:
        print("gate  : n/a (inspect the text; this mode opens a thinking block)")
        return 0
    ok = gate_pass(text)
    print("gate  : " + ("pass" if ok else "fail") + " (1+1 should continue with 2)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
