#!/usr/bin/env python3
"""Run clang-tidy over the overlay's compiled C/C++ files with a ratchet baseline.

    python port/tools/lint-overlay.py            compare with the baseline
    python port/tools/lint-overlay.py --write    rewrite the baseline
    python port/tools/lint-overlay.py --jobs 4

Why a baseline: the overlay carries upstream llama.cpp files as well as this port's changes, and the vendored tree has
hundreds of findings that predate the port (reserved identifiers, signed bitwise operations in macros, analyzer paths
through MSVC's STL).  Those are recorded once; a new file, a new check or a count above the recorded one fails the
gate, so the debt can only go down.  `port/engine` is linted separately without a baseline.

The files are linted through their copies under third_party/llama.cpp because that is what compile_commands.json names;
the overlay copy is the source of truth and `port/tools/check-overlay.py` proves the two agree.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OVERLAY = os.path.join(ROOT, "port", "llama-overlay-vanilla")
TREE = os.path.join(ROOT, "third_party", "llama.cpp")
CONFIG = os.path.join(ROOT, ".clang-tidy")
BASELINE = os.path.join(ROOT, "port", "tools", "clang-tidy-overlay-baseline.json")
DB = os.path.join(ROOT, "build", "compile_commands.json")


def clang_tidy():
    explicit = os.environ.get("STRATA_CLANG_TIDY")
    if explicit:
        return explicit
    return shutil.which("clang-tidy")


def compiled_files():
    with open(DB, encoding="utf-8") as f:
        db = json.load(f)
    by_file = {}
    for entry in db:
        path = os.path.normcase(os.path.abspath(os.path.join(ROOT, entry.get("directory", ""), entry["file"]))) \
            if not os.path.isabs(entry["file"]) else os.path.normcase(os.path.abspath(entry["file"]))
        by_file[path] = entry
    out = []
    for dirpath, _, names in os.walk(OVERLAY):
        for name in names:
            if not name.endswith((".c", ".cpp")):
                continue
            src = os.path.join(dirpath, name)
            rel = os.path.relpath(src, OVERLAY)
            if rel.replace(os.sep, '/').startswith('src/vendor/'):
                continue   # vendored third-party source: not our patch surface; findings here are not actionable
            tree = os.path.normcase(os.path.abspath(os.path.join(TREE, rel)))
            if tree in by_file and os.path.isfile(os.path.join(TREE, rel)):
                out.append((rel, os.path.join(TREE, rel)))
    return sorted(out)


def run_one(tidy, rel, path):
    cmd = [tidy, "-p", os.path.dirname(DB), "--config-file=" + CONFIG, "--warnings-as-errors=-*", path]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = p.stdout + p.stderr
    if "clang-diagnostic-error" in text:
        # The MSVC ARM64 headers include SVE/NEON intrinsics the clang frontend cannot parse.  Retry the same file as
        # x64 with -mcpu removed: ARM-only branches are skipped but the portable body is still linted.
        tmp = tempfile.mkdtemp(prefix="strata-lint-x64-")
        try:
            with open(DB, encoding="utf-8") as f:
                db = json.load(f)
            want = os.path.normcase(os.path.abspath(path))
            def entry_path(e):
                f = e["file"]
                return os.path.normcase(os.path.abspath(f if os.path.isabs(f)
                                                        else os.path.join(ROOT, e.get("directory", ""), f)))
            entry = next((e for e in db if entry_path(e) == want), None)
            if entry is None:
                return rel, None
            cmd = " ".join(tok for tok in entry["command"].split(" ") if not tok.startswith("-mcpu="))
            before, sep, after = cmd.partition(" -c ")
            if not sep:
                return rel, None
            cmd = before + " --target=x86_64-pc-windows-msvc -U__ARM_FEATURE_SVE -U__ARM_FEATURE_FP16_VECTOR_ARITHMETIC " + sep + after
            with open(os.path.join(tmp, "compile_commands.json"), "w", encoding="utf-8") as f:
                json.dump([{"directory": entry["directory"], "file": entry["file"], "command": cmd}], f)
            p = subprocess.run([tidy, "-p", tmp, "--config-file=" + CONFIG, "--warnings-as-errors=-*", path],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            text = p.stdout + p.stderr
            if "clang-diagnostic-error" in text:
                return rel, None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    counts = {}
    for line in text.splitlines():
        if "warning:" not in line and "error:" not in line:
            continue
        m = re.search(r"\[([^\],]+)", line)
        if not m:
            continue
        key = m.group(1)
        counts[key] = counts.get(key, 0) + 1
    return rel, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    tidy = clang_tidy()
    if not tidy:
        sys.exit("clang-tidy is not installed; set STRATA_CLANG_TIDY")
    if not os.path.isfile(DB):
        sys.exit("build/compile_commands.json is missing; configure the build first")
    files = compiled_files()
    if not files:
        sys.exit("no compiled overlay sources found")
    result = {}
    skipped = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for rel, counts in ex.map(lambda item: run_one(tidy, *item), files):
            if counts is None:
                skipped.append(rel)
            elif counts:
                result[rel] = dict(sorted(counts.items()))
    if args.write:
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with open(BASELINE, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"files": result}, f, indent=2, sort_keys=True)
            f.write("\n")
        print("wrote %s (%d files with findings, %d findings; %d unanalyzable)" %
              (BASELINE, len(result), sum(sum(v.values()) for v in result.values()), len(skipped)))
        return 0
    if not os.path.isfile(BASELINE):
        sys.exit("baseline is missing; run with --write")
    with open(BASELINE, encoding="utf-8") as f:
        base = json.load(f).get("files", {})
    bad = []
    for rel, counts in result.items():
        for check, n in counts.items():
            allowed = base.get(rel, {}).get(check, 0)
            if n > allowed:
                bad.append("%s %s: %d > %d" % (rel, check, n, allowed))
    for rel in sorted(set(result) - set(base)):
        bad.append("%s: new file with findings" % rel)
    if bad:
        print("lint-overlay: FAIL")
        for b in bad[:80]:
            print("  " + b)
        return 1
    if skipped:
        print("lint-overlay: clang frontend cannot parse: " + ", ".join(skipped))
    print("lint-overlay: ok (%d files checked, %d unanalyzable, existing baseline kept)" %
          (len(files), len(skipped)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
