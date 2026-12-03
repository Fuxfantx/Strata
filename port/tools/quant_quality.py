#!/usr/bin/env python3
"""Logit-dump quality report: Pearson, RMS, max |diff|, argmax/top-k overlap, per row, as JSON + Markdown.

The engine writes one raw `n_vocab` f32 vector per `--dump-logits` run.  A quality comparison needs the numbers a
weight or layout change is judged by before the decision-side ones (`logit-diff.py` reports top-1/KL): how far the
distribution moved (Pearson, RMS against the base logit std), where it moved (max |diff| and its index), and whether
the decision survived (argmax and top-k overlap).  A dump can hold several runners concatenated (one fixed prompt per
row): pass `--vocab N` and the file is read as `rows x N`, with every metric per row as well as over the whole file.

    python port/tools/quant_quality.py reference.bin candidate.bin
    python port/tools/quant_quality.py reference.bin candidate.bin --vocab 120832 --k 10 \
        --json build/quant/quality.json --markdown build/quant/quality.md

`pearson()` and `topk()` come from `logit-agree.py`; this tool adds rows, the report and the gate, so the two tools
cannot disagree about the same two vectors.  Exit code is 0 when the report was written (the gate result is in it), 2
on a malformed input; add `--strict` to exit 1 when a gate fails.

The dump has no header: bytes are little-endian f32, the engine's `n_vocab` values for one prompt.  `--vocab` is how a
multi-row file is split; without it the whole file is one row.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import pathlib
import struct
import sys

TOOL = "quant_quality"
VERSION = 1
DEFAULT_K = 5
DEFAULT_MIN_PEARSON = 0.9995          # Hy4-Works/RUNTIME-TUNING-PLAN.md 5.4 Q4
DEFAULT_REQUIRE_SAME_ARGMAX = True


@functools.lru_cache(maxsize=1)
def _logit_agree():
    """`logit-agree.py` is a script, not a package module: load it by path so its metrics are reused verbatim."""
    path = pathlib.Path(__file__).with_name("logit-agree.py")
    spec = importlib.util.spec_from_file_location("quant_quality_logit_agree", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_values(path):
    """The whole dump as a tuple of floats; a byte length that is not a multiple of 4 is a dump defect, not a warning."""
    data = pathlib.Path(path).read_bytes()
    if len(data) % 4 != 0:
        raise ValueError("%s: %d bytes is not a multiple of 4 (one f32 per vocabulary entry)" % (path, len(data)))
    return struct.unpack("<%df" % (len(data) // 4), data)


def split_rows(values, vocab, rows=None):
    """Split one flat dump into `vocab`-sized rows and validate the row count the caller expected."""
    if vocab is None or vocab <= 0:
        return [list(values)]
    if len(values) % vocab != 0:
        raise ValueError("dump has %d values, which is not a whole number of %d-entry rows" % (len(values), vocab))
    actual = len(values) // vocab
    if rows is not None and rows != actual:
        raise ValueError("dump holds %d rows of %d values, but --rows %d was given" % (actual, vocab, rows))
    return [list(values[i * vocab:(i + 1) * vocab]) for i in range(actual)]


def _finite(values):
    return all(math.isfinite(v) for v in values)


def row_metrics(ref, cand, k=DEFAULT_K):
    """Every number for one pair of equally sized logit vectors.  Non-finite values are counted, not silently averaged."""
    if len(ref) != len(cand):
        raise ValueError("row lengths differ: %d against %d" % (len(ref), len(cand)))
    n = len(ref)
    if n == 0:
        raise ValueError("empty logit row")
    agree = _logit_agree()
    nan_ref = sum(1 for v in ref if not math.isfinite(v))
    nan_cand = sum(1 for v in cand if not math.isfinite(v))
    out = {"values": n, "nan_inf_ref": nan_ref, "nan_inf_cand": nan_cand}
    if nan_ref or nan_cand:
        # A nan anywhere makes Pearson/KL undefined; saying so is more useful than a nan that looks like a number.
        out.update({"pearson": None, "rms": None, "max_abs_diff": None, "cosine": None,
                    "same_argmax": None, "argmax_ref": None, "argmax_cand": None,
                    "topk_overlap": None, "topk_ratio": None, "topk_ref": [], "topk_cand": [],
                    "std_ref": None, "rms_pct_of_std": None, "max_abs_index": None,
                    "ref_at_max": None, "cand_at_max": None})
        return out

    diffs = [ref[i] - cand[i] for i in range(n)]
    rms = math.sqrt(sum(d * d for d in diffs) / n)
    mean = sum(ref) / n
    std_ref = math.sqrt(sum((v - mean) ** 2 for v in ref) / n)
    max_abs = max(abs(d) for d in diffs)
    max_index = max(range(n), key=lambda i: abs(diffs[i]))

    top_ref = agree.topk(ref, min(k, n))
    top_cand = agree.topk(cand, min(k, n))
    overlap = len(set(top_ref) & set(top_cand))
    denom = max(1, min(k, n))

    dot = sum(ref[i] * cand[i] for i in range(n))
    norm_ref = math.sqrt(sum(v * v for v in ref))
    norm_cand = math.sqrt(sum(v * v for v in cand))
    cosine = dot / (norm_ref * norm_cand) if norm_ref > 0.0 and norm_cand > 0.0 else None

    pearson = agree.pearson(ref, cand) if n >= 2 else None
    out.update({
        "pearson": pearson,
        "rms": rms,
        "rms_pct_of_std": (100.0 * rms / std_ref) if std_ref > 0.0 else None,
        "std_ref": std_ref,
        "max_abs_diff": max_abs,
        "max_abs_index": max_index,
        "ref_at_max": ref[max_index],
        "cand_at_max": cand[max_index],
        "cosine": cosine,
        "same_argmax": top_ref[0] == top_cand[0],
        "argmax_ref": top_ref[0],
        "argmax_cand": top_cand[0],
        "topk_overlap": overlap,
        "topk_ratio": overlap / denom,
        "topk_ref": [[i, ref[i]] for i in top_ref],
        "topk_cand": [[i, cand[i]] for i in top_cand],
    })
    return out


def _gate(metrics, min_pearson, require_same_argmax, min_topk):
    """One row's gate result.  A metric that the row could not compute is a fail, not a pass."""
    pearson_ok = None
    if min_pearson is not None:
        pearson_ok = metrics["pearson"] is not None and metrics["pearson"] >= min_pearson
    argmax_ok = None
    if require_same_argmax:
        argmax_ok = metrics["same_argmax"] is True
    topk_ok = None
    if min_topk is not None:
        topk_ok = metrics["topk_overlap"] is not None and metrics["topk_overlap"] >= min_topk
    checks = [x for x in (pearson_ok, argmax_ok, topk_ok) if x is not None]
    return {"pearson": pearson_ok, "same_argmax": argmax_ok, "topk": topk_ok,
            "pass": all(checks) if checks else None}


def _summary(rows, overall, gates):
    per = list(rows)
    pearsons = [r["pearson"] for r in per if r["pearson"] is not None]
    rms_values = [r["rms"] for r in per if r["rms"] is not None]
    overlap = [r["topk_overlap"] for r in per if r["topk_overlap"] is not None]
    passing = [r for r in per if r["gate"]["pass"] is True]
    failing = [r["row"] for r in per if r["gate"]["pass"] is False]
    return {
        "rows": len(per),
        "argmax_same_rows": sum(1 for r in per if r["same_argmax"] is True),
        "pearson_min": min(pearsons) if pearsons else None,
        "pearson_mean": (sum(pearsons) / len(pearsons)) if pearsons else None,
        "rms_max": max(rms_values) if rms_values else None,
        "max_abs_diff": max((r["max_abs_diff"] for r in per if r["max_abs_diff"] is not None), default=None),
        "topk_overlap_min": min(overlap) if overlap else None,
        "rows_passing_gate": len(passing),
        "rows_failing_gate": failing,
        "pass": (len(failing) == 0) if per and any(r["gate"]["pass"] is not None for r in per) else None,
        "overall": overall,
        "gates": gates,
    }


def compare_dumps(ref_path, cand_path, vocab=None, rows=None, k=DEFAULT_K, label=None,
                  min_pearson=DEFAULT_MIN_PEARSON, require_same_argmax=DEFAULT_REQUIRE_SAME_ARGMAX,
                  min_topk=None):
    """Build the whole report dict from two dump paths.  This is the function a wrapper should call."""
    if k <= 0:
        raise ValueError("--k must be positive")
    ref_values = load_values(ref_path)
    cand_values = load_values(cand_path)
    if len(ref_values) != len(cand_values):
        raise ValueError("dumps differ in length: %d against %d values" % (len(ref_values), len(cand_values)))
    ref_rows = split_rows(ref_values, vocab, rows)
    cand_rows = split_rows(cand_values, vocab, rows)
    if len(ref_rows) != len(cand_rows):
        raise ValueError("dumps split into different row counts")
    if not ref_rows:
        raise ValueError("dump is empty")

    gates = {"min_pearson": min_pearson, "require_same_argmax": require_same_argmax, "min_topk": min_topk}
    row_reports = []
    for index, (a, b) in enumerate(zip(ref_rows, cand_rows)):
        metrics = row_metrics(a, b, k)
        metrics["row"] = index
        metrics["gate"] = _gate(metrics, min_pearson, require_same_argmax, min_topk)
        row_reports.append(metrics)

    overall = row_metrics(list(ref_values), list(cand_values), k)
    overall.pop("row", None)
    overall["gate"] = _gate(overall, min_pearson, require_same_argmax, min_topk)

    if label is None:
        label = pathlib.Path(cand_path).stem
    report = {
        "tool": TOOL,
        "version": VERSION,
        "label": label,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": {"path": str(pathlib.Path(ref_path)), "sha256": sha256_file(ref_path),
                      "bytes": pathlib.Path(ref_path).stat().st_size, "rows": len(ref_rows),
                      "vocab": (len(ref_rows[0]) if vocab else len(ref_values))},
        "candidate": {"path": str(pathlib.Path(cand_path)), "sha256": sha256_file(cand_path),
                      "bytes": pathlib.Path(cand_path).stat().st_size, "rows": len(cand_rows),
                      "vocab": (len(cand_rows[0]) if vocab else len(cand_values))},
        "k": k,
        "multi_row": vocab is not None,
        "rows": row_reports,
        "summary": _summary(row_reports, overall, gates),
        "reading": [
            "Pearson and the argmax are the decision numbers; RMS is quoted against the reference logit std.",
            "A top-k overlap below k means the tail of the distribution moved even when the argmax did not.",
        ],
    }
    return report


def _fmt(value, spec):
    return "n/a" if value is None else format(value, spec)


def render_markdown(report):
    """The Markdown mirror of the JSON.  Every metric row is also in the JSON; nothing is computed here."""
    ref, cand, s = report["reference"], report["candidate"], report["summary"]
    lines = [
        "# Quantization quality: %s" % report["label"],
        "",
        "| | reference | candidate |",
        "| --- | --- | --- |",
        "| path | `%s` | `%s` |" % (ref["path"], cand["path"]),
        "| sha256 | `%s` | `%s` |" % (ref["sha256"], cand["sha256"]),
        "| bytes | %d | %d |" % (ref["bytes"], cand["bytes"]),
        "| layout | %d row(s) x %d | %d row(s) x %d |" % (ref["rows"], ref["vocab"], cand["rows"], cand["vocab"]),
        "",
        "## Summary (worst row and whole-file figures)",
        "",
        "| metric | value |",
        "| --- | --- |",
        "| rows | %d |" % s["rows"],
        "| Pearson, min over rows | %s |" % _fmt(s["pearson_min"], ".8f"),
        "| Pearson, mean over rows | %s |" % _fmt(s["pearson_mean"], ".8f"),
        "| Pearson, whole file | %s |" % _fmt(s["overall"]["pearson"], ".8f"),
        "| RMS, worst row | %s |" % _fmt(s["rms_max"], ".6f"),
        "| max abs diff, any row | %s |" % _fmt(s["max_abs_diff"], ".6f"),
        "| same argmax | %d of %d rows |" % (s["argmax_same_rows"], s["rows"]),
        "| top-k overlap, worst row | %s |" % _fmt(s["topk_overlap_min"], ".0f"),
        "| rows failing the gate | %s |" % (
            "none" if not s["rows_failing_gate"] else ", ".join(str(x) for x in s["rows_failing_gate"])),
        "",
        "## Per row",
        "",
        "| row | Pearson | RMS | RMS %% of std | max abs diff | argmax ref / cand | top-k overlap | nan/inf | gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["rows"]:
        gate = r["gate"]["pass"]
        lines.append("| %d | %s | %s | %s | %s | %s / %s | %s / %d | %d / %d | %s |" % (
            r["row"], _fmt(r["pearson"], ".8f"), _fmt(r["rms"], ".6f"), _fmt(r["rms_pct_of_std"], ".3f"),
            _fmt(r["max_abs_diff"], ".6f"), _fmt(r["argmax_ref"], "d"), _fmt(r["argmax_cand"], "d"),
            _fmt(r["topk_overlap"], "d"), report["k"], r["nan_inf_ref"], r["nan_inf_cand"],
            "n/a" if gate is None else ("pass" if gate else "FAIL")))
    g = report["summary"]["gates"]
    pearson_gate = None
    if g["min_pearson"] is not None:
        pearson_gate = s["pearson_min"] is not None and s["pearson_min"] >= g["min_pearson"]
    argmax_gate = None if not g["require_same_argmax"] else s["argmax_same_rows"] == s["rows"]
    topk_gate = None
    if g["min_topk"] is not None:
        topk_gate = s["topk_overlap_min"] is not None and s["topk_overlap_min"] >= g["min_topk"]

    def state(value):
        return "not gated" if value is None else ("PASS" if value else "FAIL")

    lines += [
        "",
        "## Gate",
        "",
        "- Pearson >= %s: %s (min over rows %s)" % (
            _fmt(g["min_pearson"], ".6f"), state(pearson_gate), _fmt(s["pearson_min"], ".8f")),
        "- same argmax: %s (%d of %d rows)" % (
            "not required" if not g["require_same_argmax"] else state(argmax_gate),
            s["argmax_same_rows"], s["rows"]),
        "- top-k overlap >= %s: %s (min %s of %d)" % (
            _fmt(g["min_topk"], "d"), state(topk_gate), _fmt(s["topk_overlap_min"], ".0f"), report["k"]),
        "",
        "## Reading",
        "",
    ]
    lines += ["- " + x for x in report["reading"]]
    return "\n".join(lines) + "\n"


def _print_summary(report):
    s = report["summary"]
    print("reference  %s" % report["reference"]["path"])
    print("candidate  %s" % report["candidate"]["path"])
    print("layout     %d row(s) x %d values, k=%d" % (s["rows"], report["reference"]["vocab"], report["k"]))
    print("pearson    min %s  mean %s  whole file %s" % (
        _fmt(s["pearson_min"], ".8f"), _fmt(s["pearson_mean"], ".8f"), _fmt(s["overall"]["pearson"], ".8f")))
    print("rms        worst row %s, max |diff| %s" % (_fmt(s["rms_max"], ".6f"), _fmt(s["max_abs_diff"], ".6f")))
    print("argmax     same on %d of %d rows" % (s["argmax_same_rows"], s["rows"]))
    print("top-k      overlap min %s of %d" % (_fmt(s["topk_overlap_min"], ".0f"), report["k"]))
    if s["pass"] is None:
        print("gate       not gated")
    else:
        print("gate       %s" % ("pass" if s["pass"] else
                                 "FAIL: rows " + ", ".join(str(x) for x in s["rows_failing_gate"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--vocab", type=int, default=None,
                    help="values per row; without it the whole dump is one row")
    ap.add_argument("--rows", type=int, default=None, help="expected row count (checked against the file size)")
    ap.add_argument("-k", "--k", type=int, default=DEFAULT_K, help="top-k width (default %d)" % DEFAULT_K)
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", default=None, help="write the JSON report here; '-' is stdout")
    ap.add_argument("--markdown", default=None, help="write the Markdown report here")
    ap.add_argument("--min-pearson", default=str(DEFAULT_MIN_PEARSON),
                    help="gate threshold (default %.4f, plan 5.4 Q4); 'none' disables it" % DEFAULT_MIN_PEARSON)
    ap.add_argument("--no-require-same-argmax", action="store_true")
    ap.add_argument("--min-topk", type=int, default=None, help="require at least this many of the top k in common")
    ap.add_argument("--strict", action="store_true", help="exit 1 when the gate fails")
    args = ap.parse_args(argv)

    try:
        min_pearson = None if str(args.min_pearson).lower() == "none" else float(args.min_pearson)
    except ValueError:
        ap.error("--min-pearson must be a number or 'none'")
    try:
        report = compare_dumps(args.reference, args.candidate, vocab=args.vocab, rows=args.rows, k=args.k,
                               label=args.label, min_pearson=min_pearson,
                               require_same_argmax=not args.no_require_same_argmax,
                               min_topk=args.min_topk)
    except (OSError, ValueError, struct.error) as e:
        print("quant_quality: %s" % e, file=sys.stderr)
        return 2

    if args.markdown:
        path = pathlib.Path(args.markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    if args.json:
        text = json.dumps(report, indent=2, sort_keys=False) + "\n"
        if args.json == "-":
            sys.stdout.write(text)
        else:
            path = pathlib.Path(args.json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    if not args.json or args.json != "-":
        _print_summary(report)
    if not args.json and not args.markdown:
        print("(no report written; pass --json FILE and/or --markdown FILE)")
    return 1 if args.strict and report["summary"]["pass"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
