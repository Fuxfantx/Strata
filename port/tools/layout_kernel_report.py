#!/usr/bin/env python3
"""Layout/kernel probe report: run `hy4c-probe` and `attn-tiled-probe` on real pack tensors, or parse their logs.

The runtime tuning plan (Hy4-Works/RUNTIME-TUNING-PLAN.md 5.12) asks for a layout/kernel probe on a handful of real
tensors before a full model run.  This wrapper keeps that probe reproducible:

  * `--run` executes the cases in `--cases` (default `port/tools/layout-probe-cases.json`) one process at a time and
    saves each log under `--out`;
  * `--log FILE` parses existing probe output instead, which needs no device;
  * both paths produce the same JSON + Markdown report: nmse, cos, max |diff|, nan count and time per case.

`hy4c-probe` reports nmse/max_abs/max_rel, cos and, with `--repeat`, ms and us/op; older logs without the cos
column leave it null.  `conv-probe` prints cos; `attn-tiled-probe` prints max |diff| against host and device and the dispatch
time.  A field the probe did not print is null in the report, never invented.

Tensor cases name a real tensor in the pack.  Its codes and `<name>.scale` plane offsets come from the GGUF header,
so the case file carries names, not one machine's byte offsets.  `--ids` (routed-expert) cases read synthetic codes
because the probe itself refuses `--from-file` in that mode; their shapes are the pack's real expert geometry.

    python port/tools/layout_kernel_report.py --log build/probe-all.log --out build/layout-kernel/attention
    python port/tools/layout_kernel_report.py --run --dry-run --pack PACK.gguf
    python port/tools/layout_kernel_report.py --run --pack PACK.gguf --out build/layout-kernel/real-tensors

Exit code: 0 when the report was written (whether a case passed is in it), 1 with `--strict` when a parsed case failed,
2 on bad arguments or a case that cannot be resolved.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import pathlib
import platform
import re
import subprocess
import sys
import time

TOOL = "layout_kernel_report"
VERSION = 1
ROOT = pathlib.Path(__file__).resolve().parents[2]
PROBE_DEFAULT = ROOT / "build" / "bin" / "hy4c-probe.exe"
ATTN_DEFAULT = ROOT / "build" / "bin" / "attn-tiled-probe.exe"
CASES_DEFAULT = ROOT / "port" / "tools" / "layout-probe-cases.json"
HY4C_NMSE_LIMIT = 1e-6          # hy4c-probe's own return condition (nans == 0 && nmse < 1e-6)
TYPE_IDS = {"csq8": 151, "csq4": 152, "vq4_128": 153, "vq4_64": 154}
BLOCK_BYTES = {"csq8": 192, "csq4": 128, "vq4_128": 112, "vq4_64": 96}
QK = 512

# hy4c-probe:  csq8     k=3072 m=1024 n=1 batch=1 backend=Vulkan0: nmse 1.145e-12  max_abs ...
HY4C_METRIC_RE = re.compile(
    r"^[ \t]*(?P<q8>q8[ \t]+)?(?P<type>\w+)[ \t]+(?P<ids>ids[ \t]+)?k=(?P<k>\d+)[ \t]+m=(?P<m>\d+)"
    r"(?:[ \t]+experts=(?P<experts>\d+)[ \t]+tokens=(?P<tokens>\d+)[ \t]+use=(?P<use>\d+)[ \t]+act=(?P<act>\d+))?"
    r"(?:[ \t]+n=(?P<n>\d+))?(?:[ \t]+batch=(?P<batch>\d+))?[ \t]+backend=(?P<backend>[^:]+):[ \t]+"
    r"nmse[ \t]+(?P<nmse>\S+)[ \t]+max_abs[ \t]+(?P<max_abs>\S+)[ \t]+max_rel[ \t]+(?P<max_rel>\S+)[ \t]+"
    r"nan/inf[ \t]+(?P<nan>\d+)(?:[ \t]+cos[ \t]+(?P<cos>\S+))?", re.MULTILINE)
HY4C_BENCH_RE = re.compile(
    r"^[ \t]*bench[ \t]+(?P<q8>q8[ \t]+)?(?P<type>\w+)(?P<ids>[ \t]+ids)?[ \t]+k=(?P<k>\d+)[ \t]+m=(?P<m>\d+)"
    r"[^\n]*?:[ \t]*(?P<ops>\d+)[ \t]+x[ \t]+MUL_MAT(?:_ID)?[ \t]+in[ \t]+(?P<ms>[\d.]+)[ \t]+ms"
    r"[ \t]*=[ \t]*(?P<us>[\d.]+)[ \t]+us/op", re.MULTILINE)
CODES_FROM_RE = re.compile(
    r"^codes from (?P<path>.+?) @(?P<codes>\d+) \((?P<codes_bytes>\d+) B\), scales @(?P<scales>\d+) "
    r"\((?P<scales_bytes>\d+) B\)", re.MULTILINE)
FIRST_BAD_RE = re.compile(r"^[ \t]+first bad at .+$", re.MULTILINE)

ATTN_BLOCK_RE = re.compile(r"^== (?P<name>\w+): .*$", re.MULTILINE)
ATTN_HEADER_RE = re.compile(
    r"n_kv (?P<n_kv>\d+), n_tokens (?P<n_tokens>\d+), n_head (?P<n_head>\d+), d (?P<d>\d+), "
    r"dv (?P<dv>\d+), live (?P<live>-?\d+), limit (?P<limit>\d+) \(host (?P<host_ms>[\d.]+) ms\)")
ATTN_HOST_RE = re.compile(
    r"tiled vs host: max \|diff\| (?P<max>[\d.eE+-]+) \(rel (?P<rel>[\d.eE+-]+)\), "
    r"(?P<outside>\d+) of (?P<total>\d+) outside 2e-4, \|ref\| max (?P<ref>[\d.eE+-]+)")
ATTN_DEVICE_RE = re.compile(
    r"tiled vs device dense: max \|diff\| (?P<max>[\d.eE+-]+) \(rel (?P<rel>[\d.eE+-]+)\), "
    r"(?P<outside>\d+) of (?P<total>\d+) outside 2e-4, \|dense\| max (?P<ref>[\d.eE+-]+)")
ATTN_DISPATCH_RE = re.compile(
    r"dispatch: first (?P<first>[\d.]+) ms, (?P<per>[\d.]+) ms over (?P<evals>\d+) evals")

CONV_HEADER_RE = re.compile(r"^(?P<label>[A-Za-z][\w.-]*) (?P<backend>\w+): in \[(?P<in>[^\]]+)\] "
                            r"kernel \[(?P<kernel>[^\]]+)\] out \[(?P<out>[^\]]+)\]", re.MULTILINE)
CONV_VARIANT_RE = re.compile(
    r"^[ \t]+(?P<variant>\w+)[ \t]+(?P<us>[\d.]+) us/op[ \t]+(?P<gflops>[\d.]+) GFLOP/s[ \t]+\|[ \t]+vs cpu:"
    r"[ \t]+max_abs[ \t]+(?P<max_abs>\S+)[ \t]+nmse[ \t]+(?P<nmse>\S+)[ \t]+cos[ \t]+(?P<cos>\S+)"
    r"[ \t]+nan[ \t]+(?P<nan>\d+)", re.MULTILINE)
CONV_VS_RE = re.compile(
    r"^[ \t]+(?P<a>\w+) vs (?P<b>\w+): max_abs (?P<max_abs>\S+) nmse (?P<nmse>\S+) cos (?P<cos>\S+) "
    r"nan (?P<nan>\d+)", re.MULTILINE)


# -------------------------------------------------------------------------------------------------------------- input

def read_text(path):
    """Probe logs written by PowerShell redirection are UTF-16LE; the C++ probes write UTF-8."""
    raw = pathlib.Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16").lstrip("\ufeff")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8").lstrip("\ufeff")
        except UnicodeDecodeError:
            text = raw.decode("latin-1").lstrip("\ufeff")
    # PowerShell redirection writes CRLF (UTF-16), the C++ probes write LF; `$`-anchored verdict lines need one form.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _int(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------------------ parsing

def parse_hy4c(text):
    """One entry per nmse line; a matching `bench` line (same type and shape) is attached when the log carries one."""
    benches = []
    for m in HY4C_BENCH_RE.finditer(text):
        benches.append({
            "q8": bool(m.group("q8")), "type": m.group("type"), "ids": bool(m.group("ids")),
            "k": _int(m.group("k")), "m": _int(m.group("m")),
            "ops": _int(m.group("ops")), "total_ms": _float(m.group("ms")), "us_per_op": _float(m.group("us")),
        })
    used = set()
    cases = []
    for m in HY4C_METRIC_RE.finditer(text):
        case = {
            "probe": "hy4c", "type": m.group("type"), "q8": bool(m.group("q8")), "ids": bool(m.group("ids")),
            "k": _int(m.group("k")), "m": _int(m.group("m")), "backend": m.group("backend").strip(),
            "nmse": _float(m.group("nmse")), "max_abs": _float(m.group("max_abs")),
            "max_rel": _float(m.group("max_rel")), "nan": _int(m.group("nan")),
            "experts": _int(m.group("experts")), "tokens": _int(m.group("tokens")),
            "use": _int(m.group("use")), "act_rows": _int(m.group("act")),
            "n": _int(m.group("n")), "batch": _int(m.group("batch")),
            "cos": _float(m.group("cos")), "time": None,
        }
        for i, bench in enumerate(benches):
            if i in used:
                continue
            if (bench["type"], bench["ids"], bench["k"], bench["m"], bench["q8"]) != (
                    case["type"], case["ids"], case["k"], case["m"], case["q8"]):
                continue
            used.add(i)
            case["time"] = {k: bench[k] for k in ("ops", "total_ms", "us_per_op")}
            break
        case["pass"] = case["nan"] == 0 and case["nmse"] is not None and case["nmse"] < HY4C_NMSE_LIMIT
        cases.append(case)

    codes = CODES_FROM_RE.search(text)
    if codes:
        info = {"path": codes.group("path"), "codes_offset": _int(codes.group("codes")),
                "codes_bytes": _int(codes.group("codes_bytes")), "scales_offset": _int(codes.group("scales")),
                "scales_bytes": _int(codes.group("scales_bytes"))}
        for case in cases:
            case["codes_from"] = info
    first_bad = FIRST_BAD_RE.search(text)
    if first_bad and cases:
        cases[-1]["first_bad"] = first_bad.group(0).strip()
    return cases


def parse_attention(text):
    """One entry per `== case:` block; the pass/fail verdict is the probe's own PASS/FAIL line."""
    starts = [m.start() for m in ATTN_BLOCK_RE.finditer(text)] + [len(text)]
    cases = []
    for begin, end in zip(starts, starts[1:]):
        block = text[begin:end]
        header = ATTN_BLOCK_RE.match(text, begin)
        if not header:
            continue
        name = header.group("name")
        body = block[header.end():]
        shape = ATTN_HEADER_RE.search(block)
        vs_host = ATTN_HOST_RE.search(block)
        vs_device = ATTN_DEVICE_RE.search(block)
        dispatch = ATTN_DISPATCH_RE.search(block)
        verdicts = re.findall(r"^[ \t]*(PASS|FAIL)[ \t]*$", block, re.MULTILINE)
        case = {
            "probe": "attention", "name": name,
            "n_kv": _int(shape.group("n_kv")) if shape else None,
            "n_tokens": _int(shape.group("n_tokens")) if shape else None,
            "n_head": _int(shape.group("n_head")) if shape else None,
            "d": _int(shape.group("d")) if shape else None,
            "dv": _int(shape.group("dv")) if shape else None,
            "live": _int(shape.group("live")) if shape else None,
            "limit": _int(shape.group("limit")) if shape else None,
            "host_ms": _float(shape.group("host_ms")) if shape else None,
            "nmse": None, "cos": None,
            "max_abs_vs_host": _float(vs_host.group("max")) if vs_host else None,
            "outside_vs_host": _int(vs_host.group("outside")) if vs_host else None,
            "elements": _int(vs_host.group("total")) if vs_host else None,
            "ref_max": _float(vs_host.group("ref")) if vs_host else None,
            "max_abs_vs_device": _float(vs_device.group("max")) if vs_device else None,
            "time": None,
            "verdicts": verdicts,
        }
        if dispatch:
            case["time"] = {"first_ms": _float(dispatch.group("first")),
                            "ms_per_eval": _float(dispatch.group("per")), "evals": _int(dispatch.group("evals"))}
        case["pass"] = (verdicts == ["PASS"]) if verdicts else None
        cases.append(case)
    return cases


def parse_conv(text):
    """conv-probe: one block per case, then one line per kernel variant; the cos column lives only here."""
    starts = [m.start() for m in CONV_HEADER_RE.finditer(text)] + [len(text)]
    cases = []
    for begin, end in zip(starts, starts[1:]):
        block = text[begin:end]
        header = CONV_HEADER_RE.match(text, begin)
        if not header:
            continue
        variants = []
        for m in CONV_VARIANT_RE.finditer(block):
            variants.append({"variant": m.group("variant"), "us_per_op": _float(m.group("us")),
                             "gflops": _float(m.group("gflops")), "max_abs": _float(m.group("max_abs")),
                             "nmse": _float(m.group("nmse")), "cos": _float(m.group("cos")),
                             "nan": _int(m.group("nan"))})
        for m in CONV_VS_RE.finditer(block):
            variants.append({"variant": "%s vs %s" % (m.group("a"), m.group("b")), "us_per_op": None,
                             "gflops": None, "max_abs": _float(m.group("max_abs")),
                             "nmse": _float(m.group("nmse")), "cos": _float(m.group("cos")),
                             "nan": _int(m.group("nan"))})
        cases.append({"probe": "conv", "label": header.group("label"), "backend": header.group("backend"),
                      "shape_in": header.group("in").strip(), "kernel": header.group("kernel").strip(),
                      "shape_out": header.group("out").strip(), "variants": variants})
    return cases


def parse_probe_text(text):
    hy4c, attention, conv = parse_hy4c(text), parse_attention(text), parse_conv(text)
    if not (hy4c or attention or conv):
        return []
    return hy4c + attention + conv


def summarize(cases):
    """The report's one-line answer per probe: how many cases passed, and the worst numeric each printed."""
    hy4c = [c for c in cases if c["probe"] == "hy4c"]
    attention = [c for c in cases if c["probe"] == "attention"]
    conv = [c for c in cases if c["probe"] == "conv"]
    hy4c_fail = [c for c in hy4c if c.get("pass") is False]
    attn_fail = [c for c in attention if c.get("pass") is False]
    return {
        "cases": len(cases),
        "hy4c": {"cases": len(hy4c), "failed": len(hy4c_fail),
                 "worst_nmse": max((c["nmse"] for c in hy4c if c["nmse"] is not None), default=None),
                 "timed": sum(1 for c in hy4c if c.get("time")),
                 "best_us_per_op": min((c["time"]["us_per_op"] for c in hy4c
                                        if c.get("time") and c["time"]["us_per_op"] is not None), default=None)},
        "attention": {"cases": len(attention), "failed": len(attn_fail),
                      "worst_max_abs_vs_host": max((c["max_abs_vs_host"] for c in attention
                                                    if c["max_abs_vs_host"] is not None), default=None),
                      "worst_ms_per_eval": max((c["time"]["ms_per_eval"] for c in attention
                                                if c.get("time") and c["time"]["ms_per_eval"] is not None),
                                               default=None)},
        "conv": {"cases": len(conv),
                 "variants": sum(len(c["variants"]) for c in conv)},
    }


# ----------------------------------------------------------------------------------------------------------------- run

def _hy4_affine_module():
    """`hy4-affine-fit.py` already reads the GGUF tensor table; reuse it instead of a second parser."""
    path = pathlib.Path(__file__).resolve().parent / "hy4-affine-fit.py"
    here = str(path.parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("layout_kernel_hy4_affine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack_tensor_table(pack):
    module = _hy4_affine_module()
    reader = module.Reader(str(pack))
    try:
        return {"data_offset": int(reader.data_offset),
                "tensors": {name: {"dims": [int(x) for x in dims], "type": int(ttype), "offset": int(offset)}
                            for name, (dims, ttype, offset) in reader.tensors.items()}}
    finally:
        reader.f.close()


def resolve_tensor_case(case, table, pack):
    """Turn a tensor name into the two absolute offsets hy4c-probe reads, and check the shape before the run."""
    name = case["tensor"]
    if name not in table["tensors"]:
        raise ValueError("tensor %s is not in %s" % (name, pack))
    tensor = table["tensors"][name]
    expected_type = TYPE_IDS.get(case["type"])
    if expected_type is None:
        raise ValueError("unknown Hy4c type %r in case %r" % (case["type"], case.get("name")))
    if tensor["type"] != expected_type:
        raise ValueError("tensor %s has type id %d, not %d (%s)" % (name, tensor["type"], expected_type, case["type"]))
    if len(tensor["dims"]) != 2:
        raise ValueError("tensor %s is %d-D; the probe's --from-file form reads one dense 2-D tensor. Routed-expert "
                         "cases use --ids with synthetic codes, which the probe itself requires."
                         % (name, len(tensor["dims"])))
    k, m = tensor["dims"][0], tensor["dims"][1]
    if case.get("k") is not None and int(case["k"]) != k:
        raise ValueError("case %r says k=%s but %s has k=%d" % (case.get("name"), case["k"], name, k))
    if case.get("m") is not None and int(case["m"]) != m:
        raise ValueError("case %r says m=%s but %s has m=%d" % (case.get("name"), case["m"], name, m))
    scale_name = name + ".scale"
    if scale_name not in table["tensors"]:
        raise ValueError("tensor %s has no %s plane in the pack" % (name, scale_name))
    block = BLOCK_BYTES[case["type"]]
    codes_offset = table["data_offset"] + tensor["offset"]
    codes_bytes = block * (k // QK) * m
    scales = table["tensors"][scale_name]
    scales_offset = table["data_offset"] + scales["offset"]
    scales_bytes = (k // QK) * m * 4
    if scales_offset != codes_offset + codes_bytes:
        raise ValueError("%s: scale plane at %d does not follow the codes (%d + %d); refusing to probe a guessed layout"
                         % (name, scales_offset, codes_offset, codes_bytes))
    if _product(scales["dims"]) * 4 != scales_bytes:
        raise ValueError("%s: scale plane is %d floats, expected %d" % (name, _product(scales["dims"]), scales_bytes // 4))
    return {"k": k, "m": m, "codes_offset": codes_offset, "codes_bytes": codes_bytes,
            "scales_offset": scales_offset, "scales_bytes": scales_bytes}


def _product(values):
    out = 1
    for v in values:
        out *= v
    return out


def build_hy4c_command(probe, case, table=None, pack=None):
    """The exact argv for one hy4c case; tensor cases are resolved against the pack header first."""
    args = [str(probe), "--type", case["type"]]
    if case.get("tensor"):
        resolved = resolve_tensor_case(case, table, pack)
        args += ["--k", str(resolved["k"]), "--m", str(resolved["m"]), "--n", str(case.get("n", 1)),
                 "--from-file", str(pack), "--codes-offset", str(resolved["codes_offset"]),
                 "--scales-offset", str(resolved["scales_offset"])]
    else:
        args += ["--k", str(case["k"]), "--m", str(case["m"]), "--n", str(case.get("n", 1))]
        if case.get("ids"):
            args += ["--ids", "--experts", str(case["experts"]), "--use", str(case["use"]),
                     "--act-rows", str(case.get("act_rows", 1))]
    if case.get("repeat"):
        args += ["--repeat", str(case["repeat"])]
    if case.get("q8"):
        args += ["--q8"]
    if case.get("affine"):
        flag = "--affine-csq8" if case["type"] == "csq8" else "--affine-csq4"
        args += [flag, str(case["affine"][0]), str(case["affine"][1])]
    return args


def build_attention_command(probe, case, backend="Vulkan0", bench=20):
    args = [str(probe), "--backend", backend] + [str(x) for x in case.get("args", [])]
    if "--bench" not in args:
        args += ["--bench", str(bench)]
    return args


def run_command(cmd, log_path, timeout=None):
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                              errors="replace")
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except OSError as e:
        stdout, stderr, code = "", "cannot start %s: %s" % (cmd[0], e), None
    seconds = time.monotonic() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("$ %s\n\n[stdout]\n%s\n\n[stderr]\n%s\n" % (" ".join(cmd), stdout.rstrip("\n"),
                                                                   stderr.rstrip("\n")),
                        encoding="utf-8", newline="\n")
    return {"exit_code": code, "seconds": round(seconds, 3), "stdout": stdout, "stderr": stderr,
            "log": str(log_path), "command": [str(a) for a in cmd]}


def _slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "case"


def run_cases(cases, pack, probe, attn_probe, out, backend="Vulkan0", bench=20, timeout=None, dry_run=False):
    """Run every case sequentially.  A missing probe is a recorded skip, not a crash."""
    results = []
    table = pack_tensor_table(pack) if (pack and any(c.get("tensor") for c in cases.get("hy4c", []))) else None
    planned = []
    for case in cases.get("hy4c", []):
        try:
            cmd = build_hy4c_command(probe, case, table, pack)
        except (OSError, ValueError) as e:
            planned.append({"probe": "hy4c", "name": case.get("name"), "command": None, "error": str(e)})
            continue
        planned.append({"probe": "hy4c", "name": case.get("name"), "command": cmd, "error": None})
    for case in cases.get("attention", []):
        planned.append({"probe": "attention", "name": case.get("name"),
                        "command": build_attention_command(attn_probe, case, backend=backend, bench=bench),
                        "error": None})

    if dry_run:
        return {"planned": planned, "cases": [], "dry_run": True}
    for item in planned:
        if item["error"]:
            results.append(dict(item, ok=False, parsed=[]))
            continue
        if item["probe"] == "hy4c" and not pathlib.Path(item["command"][0]).is_file():
            results.append(dict(item, ok=False, parsed=[], error="hy4c-probe not found: %s" % item["command"][0]))
            continue
        if item["probe"] == "attention" and not pathlib.Path(item["command"][0]).is_file():
            results.append(dict(item, ok=False, parsed=[], error="attn-tiled-probe not found: %s" % item["command"][0]))
            continue
        captured = run_command(item["command"], out / "cases" / ("%s-%s.log" % (item["probe"], _slug(item["name"]))),
                              timeout=timeout)
        parsed = parse_probe_text(captured["stdout"])
        for case in parsed:
            case["name"] = item["name"]
        results.append(dict(item, ok=captured["exit_code"] == 0, parsed=parsed,
                            exit_code=captured["exit_code"], seconds=captured["seconds"],
                            log=captured["log"], stderr_tail=captured["stderr"][-800:]))
    return {"planned": planned, "cases": results, "dry_run": False}


# --------------------------------------------------------------------------------------------------------------- report

def run_failures(runs):
    """A probe process that started but produced no case, or did not start at all; the report names it instead of hiding it."""
    out = []
    for run in runs or []:
        if run.get("ok"):
            continue
        out.append({"probe": run.get("probe"), "name": run.get("name"), "exit_code": run.get("exit_code"),
                    "error": run.get("error"), "stderr_tail": run.get("stderr_tail"),
                    "log": run.get("log")})
    return out


def build_report(sources, cases, runs=None, pack=None):
    summary = summarize(cases)
    failures = run_failures(runs)
    summary["run_failures"] = len(failures)
    return {
        "tool": TOOL, "version": VERSION,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "pack": str(pack) if pack else None,
        "sources": [str(s) for s in sources],
        "limits": {
            "hy4c_nmse_pass": HY4C_NMSE_LIMIT,
            "cos": "only conv-probe prints cos; hy4c rows carry cos=null",
            "routed_experts": "hy4c --ids cases use synthetic codes (the probe refuses --from-file with --ids)",
        },
        "summary": summary,
        "run_failures": failures,
        "cases": cases,
        "runs": runs,
    }


def render_markdown(report):
    s = report["summary"]
    lines = [
        "# Layout/kernel probe report",
        "",
        "Generated %s. Pack: %s." % (report["generated_utc"], ("`%s`" % report["pack"]) if report["pack"] else "n/a"),
        "",
        "## Summary",
        "",
        "| probe | cases | failed | worst figure | time |",
        "| --- | --- | --- | --- | --- |",
        "| hy4c | %d | %d | nmse %s | best %s us/op, %d timed |" % (
            s["hy4c"]["cases"], s["hy4c"]["failed"], _fmt(s["hy4c"]["worst_nmse"], ".3e"),
            _fmt(s["hy4c"]["best_us_per_op"], ".3f"), s["hy4c"]["timed"]),
        "| attention | %d | %d | max abs vs host %s | worst %s ms/eval |" % (
            s["attention"]["cases"], s["attention"]["failed"],
            _fmt(s["attention"]["worst_max_abs_vs_host"], ".3e"), _fmt(s["attention"]["worst_ms_per_eval"], ".2f")),
        "| conv | %d | - | - | %d variants |" % (s["conv"]["cases"], s["conv"]["variants"]),
        "",
        "## hy4c",
        "",
        "| case | type | mode | shape | nmse | max abs | max rel | nan | cos | us/op | ms | result |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in (x for x in report["cases"] if x["probe"] == "hy4c"):
        shape = ("k=%d m=%d n=%s" % (c["k"], c["m"], c.get("n") if c.get("n") is not None else "-")
                 if not c["ids"] else "k=%d m=%d experts=%s tokens=%s use=%s" % (
                     c["k"], c["m"], c.get("experts"), c.get("tokens"), c.get("use")))
        time_us = c["time"]["us_per_op"] if c.get("time") else None
        time_ms = c["time"]["total_ms"] if c.get("time") else None
        name = c.get("name") or ("%s %s" % (c["type"], "ids" if c["ids"] else "dense"))
        lines.append("| %s | %s%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, c["type"], " q8" if c["q8"] else "", "ids" if c["ids"] else "dense", shape,
            _fmt(c["nmse"], ".3e"), _fmt(c["max_abs"], ".3e"), _fmt(c["max_rel"], ".3e"), c["nan"],
            _fmt(c["cos"], ".7f"), _fmt(time_us, ".3f"), _fmt(time_ms, ".2f"),
            "n/a" if c.get("pass") is None else ("pass" if c["pass"] else "FAIL")))

    lines += ["", "## attention", "",
              "| case | n_kv | tokens | heads | max abs vs host | outside | dispatch first ms | ms/eval | verdict |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in (x for x in report["cases"] if x["probe"] == "attention"):
        t = c.get("time") or {}
        lines.append("| %s | %s | %s | %s | %s | %s of %s | %s | %s | %s |" % (
            c.get("name", c.get("name")), c.get("n_kv"), c.get("n_tokens"), c.get("n_head"),
            _fmt(c.get("max_abs_vs_host"), ".3e"), c.get("outside_vs_host"), c.get("elements"),
            _fmt(t.get("first_ms"), ".2f"), _fmt(t.get("ms_per_eval"), ".2f"),
            "n/a" if c.get("pass") is None else ("PASS" if c["pass"] else "FAIL")))

    if s["conv"]["variants"]:
        lines += ["", "## conv", "", "| case | variant | nmse | cos | us/op | nan |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for c in (x for x in report["cases"] if x["probe"] == "conv"):
            for v in c["variants"]:
                lines.append("| %s %s | %s | %s | %s | %s | %s |" % (
                    c["label"], c["shape_in"], v["variant"], _fmt(v["nmse"], ".3e"),
                    _fmt(v["cos"], ".7f"), _fmt(v["us_per_op"], ".3f"), v["nan"]))
    if report.get("run_failures"):
        lines += ["", "## Probe runs that produced no case", "",
                  "| probe | case | exit | detail | log |", "| --- | --- | --- | --- | --- |"]
        for failure in report["run_failures"]:
            detail = (failure.get("error") or failure.get("stderr_tail") or "").strip().replace("\n", " ")
            lines.append("| %s | %s | %s | %s | %s |" % (
                failure.get("probe"), failure.get("name"), failure.get("exit_code"),
                detail[:160] or "no output", failure.get("log") or "n/a"))
    lines += ["", "## Limits of this report", ""]
    lines += ["- %s: %s" % (key, value) for key, value in report["limits"].items()]
    lines += ["- A `FAIL` is the probe's own verdict or the probe's nmse/nan condition; this wrapper does not lower "
              "or raise either threshold.", ""]
    return "\n".join(lines)


def _fmt(value, spec):
    return "n/a" if value is None else format(value, spec)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", action="append", default=[], help="probe log to parse; repeatable")
    ap.add_argument("--run", action="store_true", help="execute the cases instead of parsing logs")
    ap.add_argument("--dry-run", action="store_true", help="with --run: print the commands, execute nothing")
    ap.add_argument("--cases", default=str(CASES_DEFAULT))
    ap.add_argument("--pack", default=None, help="pack the tensor cases name; required for tensor and --run cases")
    ap.add_argument("--probe", default=str(PROBE_DEFAULT))
    ap.add_argument("--attn-probe", default=str(ATTN_DEFAULT))
    ap.add_argument("--backend", default="Vulkan0")
    ap.add_argument("--bench", type=int, default=20, help="attention evals (default 20)")
    ap.add_argument("--timeout", type=float, default=None, help="seconds per probe process")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--strict", action="store_true", help="exit 1 when a parsed case failed")
    args = ap.parse_args(argv)
    if not args.log and not args.run:
        ap.error("pass --log FILE to parse existing output, or --run to execute the cases")
    if args.dry_run and not args.run:
        ap.error("--dry-run is only meaningful with --run")

    sources, cases, runs = [], [], None
    if args.log:
        for path in args.log:
            p = pathlib.Path(path)
            if not p.is_file():
                ap.error("log not found: %s" % p)
            parsed = parse_probe_text(read_text(p))
            if not parsed:
                print("warning: %s has no hy4c/attention/conv case lines" % p, file=sys.stderr)
            for case in parsed:
                case["source"] = str(p)
            cases += parsed
            sources.append(p)

    if args.run:
        cases_path = pathlib.Path(args.cases)
        if not cases_path.is_file():
            ap.error("cases file not found: %s" % cases_path)
        spec = json.loads(cases_path.read_text(encoding="utf-8"))
        needs_pack = any(c.get("tensor") for c in spec.get("hy4c", []))
        if needs_pack and not args.pack:
            ap.error("the cases file names real tensors; pass --pack")
        pack = pathlib.Path(args.pack) if args.pack else None
        if pack is not None and not pack.is_file():
            ap.error("pack not found: %s" % pack)
        out = pathlib.Path(args.out) if args.out else ROOT / "build" / "layout-kernel"
        result = run_cases(spec, pack, pathlib.Path(args.probe), pathlib.Path(args.attn_probe), out,
                           backend=args.backend, bench=args.bench, timeout=args.timeout, dry_run=args.dry_run)
        if args.dry_run:
            print("dry run: %d case(s) from %s" % (len(result["planned"]), cases_path))
            for item in result["planned"]:
                print("\n[%s %s]" % (item["probe"], item["name"]))
                print(" ".join(item["command"]) if item["command"] else "ERROR: %s" % item["error"])
            print("\nnothing was run and nothing was written.")
            return 0
        runs = result["cases"]
        for item in runs:
            for case in item["parsed"]:
                case["source"] = item.get("log")
            cases += item["parsed"]
        if not cases:
            for item in runs:
                print("warning: %s %s produced no parsed case (%s)" % (item["probe"], item["name"],
                                                                       item.get("error") or "no output"),
                      file=sys.stderr)
        sources.append(cases_path)

    report = build_report(sources, cases, runs=runs, pack=args.pack)
    report["label"] = args.label or (pathlib.Path(args.out).name if args.out else "probe")
    text = render_markdown(report)
    payload = json.dumps(report, indent=2) + "\n"
    if args.out:
        out = pathlib.Path(args.out)
        _write(out / "layout-kernel.json", payload)
        _write(out / "layout-kernel.md", text)
        print("report: %s" % (out / "layout-kernel.json"))
        print("report: %s" % (out / "layout-kernel.md"))
    else:
        sys.stdout.write(text)
    failed = [c for c in cases if c.get("pass") is False]
    process_failures = run_failures(runs)
    if failed:
        print("%d case(s) failed; see the report" % len(failed), file=sys.stderr)
    if process_failures:
        print("%d probe run(s) produced no case; see the report" % len(process_failures), file=sys.stderr)
    return 1 if (args.strict and (failed or process_failures)) else 0


if __name__ == "__main__":
    sys.exit(main())
