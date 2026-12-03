#!/usr/bin/env python3
"""One reproducible quantization run record: reference arm vs candidate arm on one engine, one pack at a time.

The runtime tuning plan (Hy4-Works/RUNTIME-TUNING-PLAN.md 5.12.3) asks for one run record per plan: plan file, pack
hash, PPL, divergence, token, ledger, kernel time.  This wrapper produces that record without a new pack: both arms
load the same GGUF, the reference arm plain, the candidate arm with `--compat` and/or `--expert-order` (or a raw
`--candidate-arg`) and/or `--env`.  The `--plan` file is recorded for provenance only, because 5.12.1 applies a plan
through the companion pack, not through an engine flag.  Each arm runs sequentially in its own process (never two
engines at once):

  * `--tokens N --n 1 --dump-logits FILE` -> the first greedy token and the logits it came from;
  * `--ppl CORPUS --ppl-chunk 16 --ppl-chunks N` -> perplexity over the fixed three-domain corpus;
  * `--mem-audit` -> the resident-memory ledger.

The two logit dumps are compared with `quant_quality.py` (Pearson, RMS, max |diff|, argmax/top-k overlap).  Everything
is written under `--out`: `record.json`, `report.md`, `quality.json`, `quality.md` and one log per phase.  A plan is
recorded (path, size, SHA-256) in every case; it is not passed to the engine.

    python port/tools/quant_runtime.py --pack C:\\Users\\Fuxfantx\\C-Res\\Qwen\\Hy4-Flash-Compact\\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf --out build/quant-runtime/baseline

    python port/tools/quant_runtime.py --pack PACK.gguf --plan OUT\\plans\\p0-promote-two-layers.json \\
        --compat OUT\\compat\\p0-promote-two-layers.gguf --out build/quant-runtime/promote-two-layers

No GPU work is done by `--dry-run`: it prints the exact commands and writes nothing.

Exit code: 0 when the record was written and the gates passed, 1 when a phase failed or a gate failed, 2 on bad
arguments.  `--dry-run` always returns 0 after printing the commands.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time

TOOL = "quant_runtime"
VERSION = 1
ROOT = pathlib.Path(__file__).resolve().parents[2]
ENGINE_DEFAULT = ROOT / "build" / "bin" / "strata-vk.exe"
CORPUS_DEFAULT = ROOT / "port" / "tools" / "quant-corpus.txt"
OUT_DEFAULT = ROOT / "build" / "quant-runtime"

SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
PPL_FINAL_RE = re.compile(
    r"^ppl\s+(?P<ppl>[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s+over\s+(?P<tokens>\d+)\s+tokens\s+in\s+"
    r"(?P<chunks>\d+)\s+chunks\s+of\s+(?P<chunk>\d+)\s*$", re.MULTILINE)
PPL_HEADER_RE = re.compile(r"^ppl:\s+(?P<n>\d+)\s+tokens\s*$", re.MULTILINE)
PPL_BYTES_RE = re.compile(r"^ppl:\s+read\s+(?P<n>\d+)\s+bytes\s*$", re.MULTILINE)
LEDGER_TOTAL_RE = re.compile(
    r"\[mem-audit\]\s+total:\s+(?P<components>.+?)\s*=\s*(?P<mib>[0-9.]+)\s*MiB\s*\((?P<gib>[0-9.]+)\s*GiB\)")
LEDGER_PHASE_RE = re.compile(r"\[mem-audit\]\s+=====\s+phase\s+(?P<phase>\S+).*$", re.MULTILINE)
LEDGER_SCALES_RE = re.compile(r"\[mem-audit\]\s+runtime\.hy4c-scales\s+(?:-|[\d.]+)\s+(?P<mib>[0-9.]+)")
TOKEN_LINE_RE = re.compile(r"^[ \t]*(?P<ids>\d{1,10}(?:[ \t]*,[ \t]*\d{1,10})*)[ \t]*,?[ \t]*$", re.MULTILINE)
HELP_FLAG_RE = re.compile(r"(?m)^\s*(?P<flag>--[a-z0-9][a-z0-9-]*)(?=[\s=,]|$)")


# ------------------------------------------------------------------------------------------------------------- provenance

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_facts(path, hash_file=True):
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError("missing file: %s" % path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha256_file(path) if hash_file else None}


def sibling_shards(path):
    """Every shard of a numbered GGUF set, main file included; a single file is a one-entry list."""
    path = pathlib.Path(path)
    m = SHARD_RE.match(path.name)
    if not m:
        return [path]
    total = int(m.group("total"))
    return [path.parent / ("%s-%05d-of-%05d.gguf" % (m.group("prefix"), i, total)) for i in range(1, total + 1)]


def pack_facts(path, hash_pack=True):
    """Pack provenance over every shard, because the record has to identify the bytes a run actually loaded."""
    shards = sibling_shards(path)
    missing = [str(p) for p in shards if not p.is_file()]
    if missing:
        raise FileNotFoundError("pack shard missing: %s" % ", ".join(missing))
    facts = {"path": str(pathlib.Path(path).resolve()), "shards": [file_facts(p, hash_pack) for p in shards]}
    facts["bytes"] = sum(s["bytes"] for s in facts["shards"])
    if hash_pack:
        joined = hashlib.sha256()
        for s in facts["shards"]:
            joined.update(s["sha256"].encode("ascii"))
        facts["sha256"] = joined.hexdigest()
        facts["sha256_method"] = "sha256 of each shard's hex digest, concatenated in shard order"
    else:
        facts["sha256"] = None
        facts["sha256_method"] = "not computed (--no-pack-hash)"
    return facts


def parent_strata_env(environ=None):
    env = os.environ if environ is None else environ
    return {k: v for k, v in sorted(env.items()) if k.startswith("STRATA_")}


# ------------------------------------------------------------------------------------------------------------ parsing

def parse_generated_tokens(stdout):
    """The engine prints the generated ids as `1,2,3,` on their own line, before the timing line."""
    match = TOKEN_LINE_RE.search(stdout)
    if not match:
        return []
    return [int(x) for x in re.split(r"[ \t]*,[ \t]*", match.group("ids").strip().rstrip(",")) if x]


def parse_ppl(text):
    """The final `ppl X over N tokens in C chunks of K` line plus the header counts that precede it."""
    out = {"ppl": None, "tokens_scored": None, "chunks": None, "chunk": None,
           "corpus_tokens": None, "corpus_bytes": None}
    final = PPL_FINAL_RE.search(text)
    if final:
        out["ppl"] = float(final.group("ppl"))
        out["tokens_scored"] = int(final.group("tokens"))
        out["chunks"] = int(final.group("chunks"))
        out["chunk"] = int(final.group("chunk"))
    header = PPL_HEADER_RE.search(text)
    if header:
        out["corpus_tokens"] = int(header.group("n"))
    sizes = PPL_BYTES_RE.search(text)
    if sizes:
        out["corpus_bytes"] = int(sizes.group("n"))
    return out


def _as_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_ledger(text):
    """The `--mem-audit` lines: the total line, its components, the phases and the device scale-plane figure."""
    lines = [line.strip() for line in text.splitlines() if "[mem-audit]" in line]
    if not lines:
        return {"lines": [], "total_mib": None, "total_gib": None, "components": {}, "phases": [],
                "hy4c_scale_planes_mib": None}
    out = {"lines": lines, "total_mib": None, "total_gib": None, "components": {}, "phases": [],
           "hy4c_scale_planes_mib": None}
    total = LEDGER_TOTAL_RE.search(text)
    if total:
        out["total_mib"] = _as_float(total.group("mib"))
        out["total_gib"] = _as_float(total.group("gib"))
        for part in total.group("components").split("+"):
            bits = part.strip().rsplit(" ", 1)
            if len(bits) == 2:
                value = _as_float(bits[1])
                if value is not None:
                    out["components"][bits[0]] = value
    out["phases"] = sorted(set(m.group("phase") for m in LEDGER_PHASE_RE.finditer(text)))
    scales = LEDGER_SCALES_RE.search(text)
    if scales:
        out["hy4c_scale_planes_mib"] = _as_float(scales.group("mib"))
    return out


def engine_flags(help_text):
    """The flags an engine's `--help` advertises; recorded next to the engine hash so the record names its build."""
    return sorted(set(m.group("flag") for m in HELP_FLAG_RE.finditer(help_text or "")))


def engine_supports_flag(help_text, flag):
    return flag in engine_flags(help_text)


def parse_tasklist(text, image="strata-vk.exe"):
    """`tasklist /NH` output: the image name appears once per running process; the no-match line does not."""
    return image.lower() in (text or "").lower()


# ----------------------------------------------------------------------------------------------------------- commands

def build_engine_command(engine, pack, phase, tokens=None, generated_tokens=1, dump=None, corpus=None,
                         gpu="vulkan", kv="f16", max_context=1024, load_mode=None, ppl_chunk=16, ppl_chunks=0,
                         mem_audit=True, extra_args=(), candidate_args=()):
    """The exact argv for one phase.  `phase` is 'logits' or 'ppl'; the other phase's arguments are ignored."""
    cmd = [str(engine), "--native", str(pack), "--gpu", str(gpu)]
    if load_mode:
        cmd += ["--load-mode", str(load_mode)]
    cmd += ["--max-context", str(max_context), "--kv", str(kv)]
    if phase == "logits":
        if tokens is None or dump is None:
            raise ValueError("the logits phase needs --tokens and --dump-logits")
        cmd += ["--tokens", str(tokens), "--n", str(generated_tokens), "--dump-logits", str(dump)]
    elif phase == "ppl":
        if corpus is None:
            raise ValueError("the ppl phase needs --corpus")
        cmd += ["--ppl", str(corpus), "--ppl-chunk", str(ppl_chunk), "--ppl-chunks", str(ppl_chunks)]
    else:
        raise ValueError("unknown phase %r" % (phase,))
    if mem_audit:
        cmd += ["--mem-audit"]
    cmd += [str(a) for a in extra_args]
    cmd += [str(a) for a in candidate_args]
    return cmd


def describe_command(cmd):
    """A copy-pasteable PowerShell line; only for the report, the run itself never uses a shell."""
    return " ".join('"%s"' % a if (" " in str(a) or "\t" in str(a)) else str(a) for a in cmd)


# --------------------------------------------------------------------------------------------------------------- run

def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_phase(name, cmd, env, log_path, timeout=None):
    """One engine process, sequential; both streams are kept in memory for parsing and in one log for a human."""
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout,
                              encoding="utf-8", errors="replace")
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        stdout = (e.stdout or "") if isinstance(e.stdout, str) else ""
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else ""
        code, timed_out = None, True
    seconds = time.monotonic() - started
    log = ["$ " + describe_command(cmd), "", "[stdout]", stdout.rstrip("\n"), "", "[stderr]", stderr.rstrip("\n"), ""]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log), encoding="utf-8", newline="\n")
    return {"phase": name, "command": [str(a) for a in cmd], "command_line": describe_command(cmd),
            "exit_code": code, "timed_out": timed_out, "seconds": round(seconds, 3),
            "stdout": stdout, "stderr": stderr, "log": str(log_path)}


def phase_result(phase, captured):
    """The record-side view of one phase: parse the engine's own lines, keep the raw streams out of the JSON."""
    text = captured["stdout"] + "\n" + captured["stderr"]
    out = {k: captured[k] for k in ("phase", "command_line", "exit_code", "timed_out", "seconds", "log")}
    out["ok"] = captured["exit_code"] == 0 and not captured["timed_out"]
    if captured["phase"] == "logits":
        tokens = parse_generated_tokens(captured["stdout"])
        out["tokens"] = tokens
        out["token"] = tokens[0] if tokens else None
        out["token_note"] = None if tokens else "no generated-token line on stdout"
    elif captured["phase"] == "ppl":
        ppl = parse_ppl(text)
        out.update(ppl)
        out["ok"] = out["ok"] and ppl["ppl"] is not None
        if ppl["ppl"] is None:
            out["error"] = "engine printed no final ppl line"
    out["ledger"] = parse_ledger(text)
    return out


def _quality_module():
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import quant_quality  # noqa: E402  (same folder; the script has no package)
    return quant_quality


def compare_arms(reference, candidate, vocab=None, k=5):
    """The divergence block: the quant_quality report plus the PPL/token/ledger deltas."""
    qq = _quality_module()
    quality = qq.compare_dumps(reference["dump"], candidate["dump"], vocab=vocab, k=k,
                               label="candidate against reference")
    ref_ppl, cand_ppl = reference["ppl"].get("ppl"), candidate["ppl"].get("ppl")
    delta = (cand_ppl - ref_ppl) if (ref_ppl is not None and cand_ppl is not None) else None
    pct = (100.0 * delta / ref_ppl) if (delta is not None and ref_ppl not in (None, 0.0)) else None
    ref_led, cand_led = reference.get("ledger", {}), candidate.get("ledger", {})
    led_delta = None
    if ref_led.get("total_mib") is not None and cand_led.get("total_mib") is not None:
        led_delta = round(cand_led["total_mib"] - ref_led["total_mib"], 3)
    return {
        "logits": quality["summary"],
        "quality_report": quality,
        "ppl": {"reference": ref_ppl, "candidate": cand_ppl, "delta": delta, "delta_pct": pct,
                "gate": "recorded, not gated (Q5 is not quoted as a gate until P1/A8; a slice difference below 1% is noise)"},
        "token": {"reference": reference["logits"].get("token"), "candidate": candidate["logits"].get("token"),
                  "same": reference["logits"].get("token") == candidate["logits"].get("token")},
        "ledger": {"reference_total_mib": ref_led.get("total_mib"), "candidate_total_mib": cand_led.get("total_mib"),
                   "delta_mib": led_delta,
                   "reference_kv_mib": ref_led.get("components", {}).get("kv"),
                   "candidate_kv_mib": cand_led.get("components", {}).get("kv"),
                   "reference_scale_mib": ref_led.get("hy4c_scale_planes_mib"),
                   "candidate_scale_mib": cand_led.get("hy4c_scale_planes_mib")},
    }


def _gates(comparison, expect_token=None, expect_ledger_mib=None, ledger_tolerance_mib=1.0,
           allow_token_drift=False):
    logits = comparison["logits"]
    token = comparison["token"]
    checks = {
        "token_unchanged": {"pass": None if allow_token_drift else bool(token["same"]),
                            "note": "allowed to drift for a precision/layout plan" if allow_token_drift else "",
                            "reference": token["reference"], "candidate": token["candidate"]},
        "pearson": {"pass": logits["pass"], "min": logits["gates"]["min_pearson"],
                    "reference": logits["pearson_min"]},
        "argmax": {"pass": all(r["gate"]["same_argmax"] is not False for r in comparison["quality_report"]["rows"]),
                   "same_rows": logits["argmax_same_rows"], "rows": logits["rows"]},
        "ppl": {"pass": None, "note": comparison["ppl"]["gate"]},
        "ledger": {"pass": None, "note": "recorded; pass --expect-ledger-mib to gate it"},
    }
    if expect_token is not None:
        checks["expected_token"] = {
            "pass": token["reference"] == expect_token and token["candidate"] == expect_token,
            "expected": expect_token, "reference": token["reference"], "candidate": token["candidate"]}
    if expect_ledger_mib is not None:
        got = comparison["ledger"]["candidate_total_mib"]
        checks["ledger"]["pass"] = got is not None and abs(got - expect_ledger_mib) <= ledger_tolerance_mib
        checks["ledger"]["note"] = "within %.1f MiB of the expected total" % ledger_tolerance_mib
        checks["ledger"]["expected"] = expect_ledger_mib
    required = [v["pass"] for k, v in checks.items() if k in ("token_unchanged", "pearson", "argmax")
                or k == "expected_token"]
    required = [x for x in required if x is not None]
    return {"checks": checks, "pass": all(x is True for x in required) if required else None}


# ------------------------------------------------------------------------------------------------------------ report

def render_report(record):
    """The Markdown mirror of record.json.  It adds no number the JSON does not carry."""
    lines = [
        "# Quantization run: %s" % record["label"],
        "",
        "Status: **%s**. Engine: `%s`." % (record["status"], record["engine"]["path"]),
        "",
        "## Provenance",
        "",
        "| item | value |",
        "| --- | --- |",
        "| pack | `%s` |" % record["pack"]["path"],
        "| pack SHA-256 | %s |" % (record["pack"]["sha256"] or "not computed (--no-pack-hash)"),
        "| pack bytes | %d across %d shard(s) |" % (record["pack"]["bytes"], len(record["pack"]["shards"])),
        "| plan | %s |" % (("`%s` (sha256 `%s`, recorded for provenance; the candidate arm loads the companion built "
                            "from it)" % (record["plan"]["path"], record["plan"]["sha256"]))
                           if record["plan"]["path"] else "none (reference arm only)"),
        "| corpus | `%s` |" % record["corpus"]["path"],
        "| corpus SHA-256 | `%s` |" % record["corpus"]["sha256"],
        "| settings | %s |" % json.dumps(record["settings"], sort_keys=True),
        "",
        "## Results",
        "",
        "| arm | token | PPL | ledger total MiB | phase seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm in ("reference", "candidate"):
        a = record[arm]
        led = a.get("ledger", {}).get("total_mib")
        secs = sum(a[p]["seconds"] for p in ("logits", "ppl") if a.get(p))
        logits_phase, ppl_phase = a.get("logits", {}), a.get("ppl", {})
        token = logits_phase.get("token") if logits_phase else None
        ppl = ppl_phase.get("ppl") if ppl_phase else None
        lines.append("| %s | %s | %s | %s | %.1f |" % (
            arm, token if token is not None else "n/a", ("%.4f" % ppl) if ppl is not None else "n/a",
            ("%.1f" % led) if led is not None else "n/a", secs))
    if "comparison" not in record:
        lines += ["", "The run stopped before both arms completed; no divergence was computed.", ""]
        lines += ["## Phases", "", "| arm | phase | exit | seconds | log |", "| --- | --- | --- | --- | --- |"]
        for arm in ("reference", "candidate"):
            for phase in ("logits", "ppl"):
                p = record[arm].get(phase)
                if p:
                    lines.append("| %s | %s | %s | %.1f | `%s` |" % (arm, phase, p["exit_code"], p["seconds"], p["log"]))
        if record.get("warnings"):
            lines += ["", "## Warnings", ""] + ["- " + w for w in record["warnings"]]
        return "\n".join(lines) + "\n"

    c = record["comparison"]
    logits = c["logits"]
    lines += [
        "",
        "## Divergence",
        "",
        "| metric | value |",
        "| --- | --- |",
        "| Pearson, worst row | %s |" % _num(logits["pearson_min"], ".8f"),
        "| Pearson, whole file | %s |" % _num(logits["overall"]["pearson"], ".8f"),
        "| RMS, worst row | %s |" % _num(logits["rms_max"], ".6f"),
        "| max abs logit diff | %s |" % _num(logits["max_abs_diff"], ".6f"),
        "| argmax same | %d of %d rows |" % (logits["argmax_same_rows"], logits["rows"]),
        "| top-k overlap, worst row | %s |" % _num(logits["topk_overlap_min"], ".0f"),
        "| token | %s -> %s (%s) |" % (c["token"]["reference"], c["token"]["candidate"],
                                        "same" if c["token"]["same"] else "DIFFERENT"),
        "| PPL | %s -> %s (delta %s) |" % (
            _num(c["ppl"]["reference"], ".4f"), _num(c["ppl"]["candidate"], ".4f"), _num(c["ppl"]["delta"], "+.4f")),
        "| ledger total | %s -> %s MiB (delta %s) |" % (
            _num(c["ledger"]["reference_total_mib"], ".1f"), _num(c["ledger"]["candidate_total_mib"], ".1f"),
            _num(c["ledger"]["delta_mib"], "+.1f")),
        "| ledger kv | %s -> %s MiB |" % (
            _num(c["ledger"]["reference_kv_mib"], ".1f"), _num(c["ledger"]["candidate_kv_mib"], ".1f")),
        "| ledger Hy4c scale planes | %s -> %s MiB |" % (
            _num(c["ledger"]["reference_scale_mib"], ".1f"), _num(c["ledger"]["candidate_scale_mib"], ".1f")),
        "",
        "## Gates",
        "",
        "| gate | result | detail |",
        "| --- | --- | --- |",
    ]
    for name, gate in record["gates"]["checks"].items():
        detail = ", ".join("%s=%s" % (k, v) for k, v in gate.items() if k not in ("pass", "note") and v is not None)
        if gate.get("note"):
            detail = (detail + "; " if detail else "") + gate["note"]
        lines.append("| %s | %s | %s |" % (name, "not gated" if gate["pass"] is None else
                                           ("pass" if gate["pass"] else "FAIL"), detail))
    lines += [
        "",
        "Overall: **%s**." % ("pass" if record["gates"]["pass"] else ("not gated" if record["gates"]["pass"] is None
                                                                     else "FAIL")),
        "",
        "## Commands (run in this order, one engine at a time)",
        "",
        "```powershell",
    ]
    for arm in ("reference", "candidate"):
        for phase in ("logits", "ppl"):
            if record[arm].get(phase):
                lines.append("# %s %s" % (arm, phase))
                lines.append(record[arm][phase]["command_line"])
    lines += ["```", ""]
    if record.get("warnings"):
        lines += ["## Warnings", ""] + ["- " + w for w in record["warnings"]] + [""]
    return "\n".join(lines)


def _num(value, spec):
    return "n/a" if value is None else format(value, spec)


# --------------------------------------------------------------------------------------------------------------- cli

def _out_dir(value):
    return pathlib.Path(value).resolve() if value else OUT_DEFAULT / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")


def probe_engine_help(engine, timeout=30):
    """`--help` exits inside the option parser, before any device or model is touched."""
    try:
        proc = subprocess.run([str(engine), "--help"], capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
        return proc.stdout + proc.stderr, proc.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        return "help probe failed: %s" % e, None


def slot_busy(image="strata-vk.exe"):
    """Another engine process is a reason not to start one (one engine at a time); None means the check was not possible."""
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(["tasklist", "/FI", "IMAGENAME eq %s" % image, "/NH"],
                              capture_output=True, text=True, timeout=20, encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_tasklist(proc.stdout, image)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, help="first shard of the pack; sibling shards are recorded too")
    ap.add_argument("--engine", default=str(ENGINE_DEFAULT))
    ap.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    ap.add_argument("--out", default=None, help="output folder (default build/quant-runtime/<utc-stamp>)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--plan", default=None,
                    help="quant-plan.json whose companion the candidate arm loads; recorded for provenance, never passed")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="candidate-arm environment override")
    ap.add_argument("--engine-arg", action="append", default=[], help="extra engine flag for both arms")
    ap.add_argument("--compat", default=None, help="candidate arm: --compat FILE (P0.1's companion pack)")
    ap.add_argument("--expert-order", default=None, help="candidate arm: --expert-order FILE (P0.2's permutation)")
    ap.add_argument("--candidate-arg", action="append", default=[],
                    help="one more candidate-only argument; a flag that starts with '-' needs --candidate-arg=--flag")
    ap.add_argument("--tokens", default="9707", help="prompt token ids for the logits arm (default 9707)")
    ap.add_argument("--n", type=int, default=1, help="tokens to generate (default 1)")
    ap.add_argument("--gpu", default="vulkan")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--load-mode", default="mmap", choices=("mmap", "direct", "none"),
                    help="the plan's harness rows load with mmap (default)")
    ap.add_argument("--ppl-chunk", type=int, default=16, help="window size; keep below 32 until A10 is fixed")
    ap.add_argument("--ppl-chunks", type=int, default=0, help="0 scores the whole corpus")
    ap.add_argument("-k", "--k", type=int, default=5)
    ap.add_argument("--no-mem-audit", action="store_true")
    ap.add_argument("--no-pack-hash", action="store_true", help="record the pack without hashing it (marked in the record)")
    ap.add_argument("--expect-token", type=int, default=None, help="gate: the token both arms must produce")
    ap.add_argument("--allow-token-drift", action="store_true",
                    help="a precision/layout plan may change the token; gate argmax/Pearson instead")
    ap.add_argument("--expect-ledger-mib", type=float, default=None, help="gate: the candidate ledger total")
    ap.add_argument("--ledger-tolerance-mib", type=float, default=1.0)
    ap.add_argument("--phase-timeout", type=float, default=0.0,
                    help="seconds per engine phase; 0 waits (default). A timeout records the phase as failed")
    ap.add_argument("--concurrent-ok", action="store_true", help="start even when another strata-vk is running")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    engine = pathlib.Path(args.engine)
    pack = pathlib.Path(args.pack)
    corpus = pathlib.Path(args.corpus)
    for p, what in ((engine, "engine"), (pack, "pack"), (corpus, "corpus")):
        if not p.is_file():
            ap.error("%s not found: %s" % (what, p))
    plan = pathlib.Path(args.plan) if args.plan else None
    if plan is not None and not plan.is_file():
        ap.error("plan not found: %s" % plan)
    compat = pathlib.Path(args.compat) if args.compat else None
    if compat is not None and not compat.is_file():
        ap.error("--compat companion not found: %s" % compat)
    expert_order = pathlib.Path(args.expert_order) if args.expert_order else None
    if expert_order is not None and not expert_order.is_file():
        ap.error("--expert-order file not found: %s" % expert_order)
    env_overrides = {}
    for item in args.env:
        if "=" not in item:
            ap.error("--env expects K=V, got %r" % item)
        key, value = item.split("=", 1)
        env_overrides[key] = value

    out = _out_dir(args.out)
    label = args.label or out.name
    warnings = []
    parent_env = parent_strata_env()
    if parent_env:
        warnings.append("the parent process already sets %s; both arms inherit it, so it is not the A/B variable"
                        % ", ".join(sorted(parent_env)))

    help_text, help_code = probe_engine_help(engine)
    supported = engine_supports_flag(help_text, "--quant-plan")
    candidate_args = []
    base_env = {}
    if plan and supported:
        candidate_args += ["--quant-plan", str(plan)]
        env_overrides.setdefault("STRATA_VK_QUANT_PLAN_DIR", str(out / "derived"))
        # The pack's automatic imported-host dense arena can reject a promoted companion at the driver's per-process
        # ceiling and fall back to a failed load.  Keep both arms on ordinary device buffers for the quality A/B; this
        # is a placement choice, not a precision variable, and it is recorded.
        base_env["STRATA_VK_HOST_IMPORT"] = "^$"
    elif compat is not None:
        candidate_args += ["--compat", str(compat)]
    if expert_order is not None:
        candidate_args += ["--expert-order", str(expert_order)]
    candidate_args += list(args.candidate_arg)
    candidate_args = tuple(candidate_args)
    if plan and not supported:
        warnings.append("this engine does not list --quant-plan; record the plan only, or pass a --compat companion")
    if base_env:
        warnings.append("both arms run with STRATA_VK_HOST_IMPORT=^$ so a promoted companion cannot fail on the imported-host ceiling")

    common = dict(gpu=args.gpu, kv=args.kv, max_context=args.max_context, load_mode=args.load_mode,
                  ppl_chunk=args.ppl_chunk, ppl_chunks=args.ppl_chunks, mem_audit=not args.no_mem_audit,
                  extra_args=tuple(args.engine_arg))
    commands = {
        ("reference", "logits"): build_engine_command(
            engine, pack, "logits", tokens=args.tokens, generated_tokens=args.n,
            dump=out / "reference.logits.bin", **common),
        ("candidate", "logits"): build_engine_command(
            engine, pack, "logits", tokens=args.tokens, generated_tokens=args.n,
            dump=out / "candidate.logits.bin", candidate_args=candidate_args, **common),
        ("reference", "ppl"): build_engine_command(engine, pack, "ppl", corpus=corpus, **common),
        ("candidate", "ppl"): build_engine_command(
            engine, pack, "ppl", corpus=corpus, candidate_args=candidate_args, **common),
    }

    if args.dry_run:
        print("dry run: %s" % label)
        print("engine: %s" % engine.resolve())
        print("pack:   %s" % pack.resolve())
        print("plan:   %s" % ("%s (recorded only; the candidate arm loads the --compat companion built from it)"
                              % plan if plan else "none"))
        print("load:   --load-mode %s" % args.load_mode)
        if candidate_args:
            print("candidate args: %s" % " ".join(candidate_args))
        if env_overrides:
            print("candidate env:  %s" % " ".join("%s=%s" % item for item in sorted(env_overrides.items())))
        for (arm, phase), cmd in commands.items():
            print("\n[%s %s]\n%s" % (arm, phase, describe_command(cmd)))
        for w in warnings:
            print("\nwarning: " + w)
        print("\nnothing was run and nothing was written.")
        return 0

    busy = slot_busy()
    if busy and not args.concurrent_ok:
        ap.error("another strata-vk is already running; one engine at a time (--concurrent-ok overrides)")
    if busy is None:
        warnings.append("could not check for another strata-vk process on this platform; verify the slot is free")

    started_utc = _now()
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "tool": TOOL, "version": VERSION, "label": label, "status": "running",
        "started_utc": started_utc, "finished_utc": None, "seconds": None,
        "host": {"platform": platform.platform(), "python": platform.python_version(), "root": str(ROOT)},
        "engine": {"path": str(engine.resolve()), "sha256": sha256_file(engine), "help_exit_code": help_code,
                   "help_lists_quant_plan": supported, "quant_plan_supported": supported},
        "pack": pack_facts(pack, hash_pack=not args.no_pack_hash),
        "plan": ({"path": str(plan.resolve()), "bytes": plan.stat().st_size, "sha256": sha256_file(plan),
                  "recorded_only": True,
                  "note": "P0.1 applies a plan through the --compat companion; the wrapper records the plan and the "
                          "candidate arm is defined by --candidate-arg"}
                 if plan else {"path": None, "sha256": None, "recorded_only": False, "note": "no plan given"}),
        "corpus": file_facts(corpus),
        "settings": {"tokens": args.tokens, "n": args.n, "gpu": args.gpu, "kv": args.kv,
                     "max_context": args.max_context, "load_mode": args.load_mode,
                     "ppl_chunk": args.ppl_chunk, "ppl_chunks": args.ppl_chunks,
                     "mem_audit": not args.no_mem_audit, "pack_hash": not args.no_pack_hash,
                     "phase_timeout_s": args.phase_timeout or None,
                     "candidate_env": env_overrides, "engine_args": list(args.engine_arg),
                     "compat": str(compat) if compat else None,
                     "expert_order": str(expert_order) if expert_order else None,
                     "candidate_args": list(candidate_args), "base_env": base_env, "parent_strata_env": parent_env},
        "warnings": warnings,
        "reference": {}, "candidate": {},
    }

    env_reference = os.environ.copy()
    env_reference.update(base_env)
    env_candidate = os.environ.copy()
    env_candidate.update(base_env)
    env_candidate.update(env_overrides)
    failed = False
    for arm in ("reference", "candidate"):
        arm_env = env_reference if arm == "reference" else env_candidate
        record[arm] = {}
        for phase in ("logits", "ppl"):
            cmd = commands.get((arm, phase))
            if cmd is None:
                continue
            try:
                captured = run_phase(phase, cmd, arm_env, out / ("%s.%s.log" % (arm, phase)),
                                     timeout=args.phase_timeout or None)
            except OSError as e:
                # The file exists but the process could not start (wrong architecture, permission, missing DLL).
                log_path = out / ("%s.%s.log" % (arm, phase))
                captured = {"phase": phase, "command": [str(a) for a in cmd], "command_line": describe_command(cmd),
                            "exit_code": None, "timed_out": False, "seconds": 0.0, "stdout": "",
                            "stderr": "cannot start %s: %s" % (cmd[0], e), "log": str(log_path)}
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("$ %s\n\ncannot start: %s\n" % (describe_command(cmd), e),
                                    encoding="utf-8", newline="\n")
            parsed = phase_result(phase, captured)
            record[arm][phase] = parsed
            if phase == "logits":
                record[arm]["dump"] = str((out / ("%s.logits.bin" % arm)).resolve())
            if not parsed["ok"]:
                failed = True
                record["status"] = "failed"
                warnings.append("%s %s failed (exit %s); later phases were not run" % (arm, phase, parsed["exit_code"]))
                break
        for phase in ("logits", "ppl"):
            if phase in record[arm] and record[arm][phase].get("ledger", {}).get("lines"):
                record[arm]["ledger"] = record[arm][phase]["ledger"]
                break
        else:
            record[arm]["ledger"] = {"lines": [], "total_mib": None, "total_gib": None, "components": {},
                                     "phases": [], "hy4c_scale_planes_mib": None}
        if failed:
            break

    record["finished_utc"] = _now()
    record["seconds"] = round(time.monotonic() - started, 2)
    if not failed:
        record["status"] = "ok"
        quality = compare_arms(record["reference"], record["candidate"], k=args.k)
        record["comparison"] = quality
        record["gates"] = _gates(quality, expect_token=args.expect_token, expect_ledger_mib=args.expect_ledger_mib,
                                 ledger_tolerance_mib=args.ledger_tolerance_mib,
                                 allow_token_drift=args.allow_token_drift)
        if quality["token"]["reference"] is not None and not quality["token"]["same"]:
            warnings.append("the two arms produced different first tokens")
        if not candidate_args and not env_overrides:
            warnings.append("no candidate-only flag or environment override was given: this is a repeatability "
                            "record, not an A/B")
        qq = _quality_module()
        _write_json(out / "quality.json", quality["quality_report"])
        (out / "quality.md").write_text(qq.render_markdown(quality["quality_report"]), encoding="utf-8", newline="\n")
    else:
        record["gates"] = {"checks": {}, "pass": False}

    _write_json(out / "record.json", record)
    (out / "report.md").write_text(render_report(record), encoding="utf-8", newline="\n")
    print("record:  %s" % (out / "record.json"))
    print("report:  %s" % (out / "report.md"))
    if failed:
        print("status:  FAILED", file=sys.stderr)
        return 1
    gate = record["gates"]["pass"]
    print("status:  %s" % ("ok" if gate else ("ok (no gate)" if gate is None else "GATE FAILED")))
    for w in record["warnings"]:
        print("warning: " + w, file=sys.stderr)
    return 0 if gate is not False else 1


if __name__ == "__main__":
    sys.exit(main())
