#!/usr/bin/env python3
"""Dump and characterise the Hy4 pack's four codebooks (the `prism.*.codebook` metadata arrays).

This is the H21 int8-level feasibility check: a codebook can feed an i8 x i8 cooperative matrix only if its
levels are integers in [-127, 127] (the `int8_codebook` invariant in `vk-quant-plan.cpp`), or a lossy conversion is
explicitly accepted.  For CSQ the table is one float per code (4 / 8 values).  For VQ it is `CB_N` vec4 entries
(128 / 64 codes of four weights each), so an int8 form is a different shape: either one scalar per code (a code
scale plane) or a single table-wide scale.

Reads metadata only, so it is instant on a 30+ GB pack.

    python port/tools/hy4-codebook-stats.py PACK.gguf [--json out.json]
"""
from __future__ import annotations

import json
import math
import struct
import sys


def read_header(path: str):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rd_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rd_val(t: int):
            if t in (0, 1, 7):
                return f.read(1)
            if t in (2, 3):
                return f.read(2)
            if t in (4, 5, 6):
                return f.read(4)
            if t in (10, 11, 12):
                return f.read(8)
            if t == 8:
                return rd_str()
            if t == 9:
                elem = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if elem == 6:
                    return list(struct.unpack(f"<{n}f", f.read(4 * n)))
                return [rd_val(elem) for _ in range(n)]
            raise ValueError(f"bad kv type {t}")

        meta = {}
        for _ in range(n_kv):
            key = rd_str()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[key] = rd_val(vt)
        # metadata only; tensor infos are not needed for the codebooks
    return meta


def gcd_all(values):
    g = 0
    for v in values:
        g = math.gcd(g, abs(int(round(v))))
    return g


def level_report(name: str, cb) -> dict:
    """Statistics for a scalar level table (CSQ)."""
    ints = [v for v in cb if float(v).is_integer()]
    out = {
        "name": name,
        "n": len(cb),
        "values": cb,
        "integral": len(ints) == len(cb),
        "min": min(cb),
        "max": max(cb),
        "gcd": gcd_all(cb) if len(ints) == len(cb) else None,
    }
    if out["integral"]:
        out["in_range"] = all(-127 <= v <= 127 for v in cb)
        out["quantum"] = out["gcd"]
    return out


def vq_report(name: str, table) -> dict:
    """Statistics for a vec4 codebook (VQ): the four per-code component ranges, integrality and the shared quantum."""
    codes = [table[i:i + 4] for i in range(0, len(table), 4)]
    comp_min = [min(c[i] for c in codes) for i in range(4)]
    comp_max = [max(c[i] for c in codes) for i in range(4)]
    # A single scale for the whole table gives weight = s * level, so level = w / s; the largest s for which every
    # entry is integral in [-127, 127] is the table's quantum.  Only an exact quantum is a lossless int8 form.
    absvals = [abs(v) for c in codes for v in c]
    finite = all(math.isfinite(v) for v in absvals)
    quantum = None
    exact = False
    if finite:
        # candidate: the smallest absolute non-zero value; then verify every entry is an integer multiple and the
        # resulting levels fit int8.
        nz = [v for v in absvals if v != 0.0]
        if nz:
            cand = min(nz)
            ok = True
            for v in absvals:
                q = v / cand
                if abs(q - round(q)) > 1e-6:
                    ok = False
                    break
            if ok:
                quantum = cand
                # scale is folded out of the levels into the per-block scale; levels are the quantised table
                exact = max(abs(v / cand) for v in absvals) <= 127.0
    out = {
        "name": name,
        "n_codes": len(codes),
        "components": 4,
        "min": min(absvals) if absvals else None,
        "max": max(absvals) if absvals else None,
        "component_min": comp_min,
        "component_max": comp_max,
        "integral": all(float(v).is_integer() for v in table),
        "candidate_quantum": quantum,
        "exact_single_scale": exact,
        "levels": round(max(absvals) / quantum, 6) if quantum else None,
    }
    return out, codes


def main(argv) -> int:
    if not argv:
        print(__doc__.strip())
        return 2
    path = argv[0]
    out_path = None
    if len(argv) >= 3 and argv[1] == "--json":
        out_path = argv[2]
    meta = read_header(path)
    report = {}
    for key in ("prism.csq8.codebook", "prism.csq4.codebook",
                "prism.vq4_128.codebook", "prism.vq4_64.codebook"):
        if key not in meta:
            print(f"{key}: missing")
            continue
        cb = meta[key]
        if "vq4" in key:
            r, codes = vq_report(key, cb)
            report[key] = r
            print(f"{key}: {r['n_codes']} codes of 4 components, |v| in [{r['min']:.9g}, {r['max']:.9g}]")
            print(f"  integral {r['integral']}, exact single-scale int8 {r['exact_single_scale']}"
                  f" (quantum {r['candidate_quantum']}, levels {r['levels']})")
            print(f"  first codes: {codes[:3]}")
        else:
            r = level_report(key, cb)
            report[key] = r
            print(f"{key}: {r['n']} levels, values {r['values']}")
            print(f"  integral {r['integral']}, range [{r['min']}, {r['max']}], gcd {r['gcd']}")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
