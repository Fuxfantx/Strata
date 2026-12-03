#!/usr/bin/env python3
"""H9: measure per-layer expert routing frequency and write a reversible expert-order plan.

The engine's routed experts are split hot/warm/cold per block (160/160/192 on the current Hy4 pack).  Which global
expert sits in which tier is a pack-level choice; at run time the engine reads it from `hy4f.expert_split.*`.  This
tool (a) measures how often each expert is actually selected, (b) says what the current tiers capture and what an
order built from the measurement would capture, and (c) writes the `--expert-order` document that expresses that
order to the loader without copying a weight.

Three sources of per-layer frequency are accepted:

  --profile FILE   a routing profile: lines `<kind> <layer> <expert> <count>`, kind D (decode), P (prefill) or T.
                   `--kind DP` sums the two, which is the ranking the current pack's split was built from.
  --trace FILE     the engine's own capture, STRATA_VK_ROUTER_TRACE=<path>; the H9RT v1 binary this tool defines.
  --from-pack      no measurement: the pack's own split, which produces an identity plan (a no-op control).

Commands (run from the repo root; the current pack's first shard is enough, it carries all metadata):

  python port/tools/expert-frequency.py report --pack PACK --profile PROFILE [--kind DP] [--csv out.csv]
  python port/tools/expert-frequency.py plan   --pack PACK --profile PROFILE --kind DP --out plan.json
  python port/tools/expert-frequency.py plan   --pack PACK --from-pack --out identity.json
  python port/tools/expert-frequency.py plan   --pack PACK --trace TRACE --out plan-trace.json

Byte accounting sums the routed expert tensors' codes and their F32 `.scale` companion; a selection reads all three
of gate/up/down for that expert.  Placement: production = hot+warm on the device, cold in host memory; tiered = hot on
the device, warm+cold in host memory (the pre-H7 split).  The number this tool reports is host bytes per token, which
is the only part a tier reorder can move.

The trace format (native little-endian u32/i32) is written by the engine patch in port/engine/vk-engine-load.cpp:

    "H9RT" u32 version=1
    u32 layer, u32 top_k, u32 n_tokens, i32 ids[top_k * n_tokens]      (repeating)

A trace run is read-only but not a timing run: an observed router node becomes its own scheduler split.
"""
import argparse
import json
import struct
import sys

TIERS = ("hot", "warm", "cold")
PLACEMENTS = {
    # name: tiers whose expert bytes come from host memory at that placement
    "production": (2,),        # hot+warm device, cold host (the 262144 default)
    "tiered": (1, 2),          # hot device, warm+cold host (--expert-placement tiered)
    "device": (),
}
# GGML type id -> bytes per 512 weights, for the tensors a routed selection reads.  The CSQ/VQ block types hold 512
# weights per block; F32 carries a scale per block.  Anything else is refused rather than guessed at.
TYPE_BYTES_PER_512 = {
    144: 196, 145: 132, 146: 116, 147: 100,   # retired V1 CSQ/VQ types (kept so an old pack reports, not crashes)
    151: 192, 152: 128, 153: 112, 154: 96,    # CSQ8, CSQ4, VQ4_128, VQ4_64 of the current pack
}
FIXED = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
         6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


# ------------------------------------------------------------------------------------------------------------------
# GGUF: metadata (the tier split) and tensor infos (the expert byte sizes)
# ------------------------------------------------------------------------------------------------------------------

def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _read_val(f, t):
    if t in FIXED:
        fmt, size = FIXED[t]
        return struct.unpack(fmt, f.read(size))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        at, n = struct.unpack("<IQ", f.read(12))
        if at == 8:
            return [_read_str(f) for _ in range(n)]
        fmt, size = FIXED[at]
        return list(struct.unpack("<" + fmt[1] * n, f.read(size * n)))
    raise SystemExit("GGUF: unsupported metadata value type %d" % t)


def read_gguf(path, want_tensors=True):
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747:
            raise SystemExit("%s: not a GGUF file" % path)
        if version != 3:
            raise SystemExit("%s: GGUF version %d, this tool reads version 3" % (path, version))
        kv = {}
        for _ in range(n_kv):
            key = _read_str(f)
            kv[key] = _read_val(f, struct.unpack("<I", f.read(4))[0])
        tensors = {}
        if want_tensors:
            for _ in range(n_tensors):
                name = _read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
                ttype = struct.unpack("<I", f.read(4))[0]
                struct.unpack("<Q", f.read(8))[0]   # data offset, not needed here
                tensors[name] = (list(dims), ttype)
    return kv, tensors


def tensor_nbytes(dims, ttype):
    n = 1
    for d in dims:
        n *= d
    if ttype == 0:
        return n * 4
    if ttype == 1:
        return n * 2
    if ttype not in TYPE_BYTES_PER_512:
        raise SystemExit("tensor type %d has no byte size in this tool (add it to TYPE_BYTES_PER_512)" % ttype)
    if n % 512:
        raise SystemExit("tensor of type %d has %d weights, not a whole number of 512-blocks" % (ttype, n))
    return n // 512 * TYPE_BYTES_PER_512[ttype]


def pack_tiers(kv):
    """{block: {tier: [global ids in physical slot order]}} for the 42 blocks that carry experts."""
    raw = {}
    for t in TIERS:
        off = kv.get("hy4f.expert_split.%s_offsets" % t)
        ids = kv.get("hy4f.expert_split.%s_ids" % t)
        if not off or not ids:
            raise SystemExit("pack has no hy4f.expert_split.%s_* metadata" % t)
        raw[t] = (off, ids)
    layers = {}
    # The released form has one leading dense entry: block b (1..42) is off[b]..off[b+1] of the 44-entry list.
    n_blocks = len(raw["hot"][0]) - 2
    for b in range(1, n_blocks + 1):
        layers[b] = {}
        for t in TIERS:
            off, ids = raw[t]
            layers[b][t] = [int(x) for x in ids[off[b]:off[b + 1]]]
    widths = {t: len(layers[1][t]) for t in TIERS}
    return layers, widths


def expert_bytes(tensors, block, tiers):
    """{tier: bytes one selected expert of that tier reads for gate+up+down, codes and scale companions}."""
    out = {t: 0 for t in TIERS}
    for proj in ("ffn_gate", "ffn_up", "ffn_down"):
        for t in TIERS:
            name = "blk.%d.%s_exps_%s.weight" % (block, proj, t)
            if name not in tensors:
                raise SystemExit("pack has no %s" % name)
            dims, ttype = tensors[name]
            if len(dims) != 3 or dims[2] == 0:
                raise SystemExit("%s is not a [row, row, expert] tensor" % name)
            n_experts = dims[2]
            out[t] += tensor_nbytes(dims, ttype) // n_experts
            scale = name + ".scale"
            if scale in tensors:
                out[t] += tensor_nbytes(tensors[scale][0], tensors[scale][1]) // n_experts
    return out


# ------------------------------------------------------------------------------------------------------------------
# Frequency sources
# ------------------------------------------------------------------------------------------------------------------

def load_profile(path, kind):
    if kind == "DP":
        kinds = ("D", "P")
    elif kind == "DPT":
        kinds = ("D", "P", "T")
    else:
        kinds = (kind,)
    counts, line_kinds = {}, {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            q = line.split()
            if len(q) != 4:
                continue
            k, layer, expert, c = q[0], int(q[1]), int(q[2]), float(q[3])
            line_kinds[k] = line_kinds.get(k, 0) + 1
            if k not in kinds or not (0 <= expert < 512):
                continue
            counts.setdefault(layer, [0.0] * 512)[expert] += c
    if not counts:
        raise SystemExit("%s: no %s lines" % (path, kind))
    return counts, line_kinds


def load_trace(path):
    records = []
    with open(path, "rb") as f:
        hdr = f.read(8)
        if len(hdr) != 8 or hdr[:4] != b"H9RT":
            raise SystemExit("%s: not an H9RT router trace" % path)
        version = struct.unpack("<I", hdr[4:])[0]
        if version != 1:
            raise SystemExit("%s: H9RT version %d, this tool reads version 1" % (path, version))
        while True:
            rec = f.read(12)
            if not rec:
                break
            if len(rec) != 12:
                raise SystemExit("%s: truncated record header" % path)
            layer, top_k, n_tokens = struct.unpack("<III", rec)
            n = top_k * n_tokens
            raw = f.read(4 * n)
            if len(raw) != 4 * n:
                # A short ids block is a writer that stopped mid-record (the engine stops the capture after a short
                # write instead of appending more records); say where the file ends instead of raising from struct.
                raise SystemExit("%s: truncated record for layer %d: %d of %d id(s)" % (path, layer, len(raw) // 4, n))
            ids = struct.unpack("<%di" % n, raw)
            records.append((layer, top_k, n_tokens, list(ids)))
    if not records:
        raise SystemExit("%s: no records" % path)
    counts, tokens = {}, {}
    for layer, top_k, n_tokens, ids in records:
        c = counts.setdefault(layer, [0] * 512)
        for g in ids:
            if 0 <= g < 512:
                c[g] += 1
        tokens[layer] = tokens.get(layer, 0) + n_tokens
    return counts, tokens, records


# ------------------------------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------------------------------

def tier_membership(layer_ids):
    """global id -> tier index (0 hot, 1 warm, 2 cold)."""
    where = {}
    for tier, tid in enumerate(TIERS):
        for g in layer_ids[tid]:
            where[g] = tier
    return where


def shares(counts, ids):
    total = float(sum(counts))
    if total <= 0:
        return [0.0, 0.0, 0.0]
    return [sum(counts[g] for g in ids[t]) / total for t in TIERS]


def top_order(counts):
    return sorted(range(len(counts)), key=lambda g: (-counts[g], g))


def plan_layers(counts, widths):
    order = top_order(counts)
    return {"hot": order[:widths["hot"]],
            "warm": order[widths["hot"]:widths["hot"] + widths["warm"]],
            "cold": order[widths["hot"] + widths["warm"]:]}


def bytes_per_token(counts, tokens, member, ebytes, host_tiers):
    """Bytes read from host memory per decode token for this distribution and tier assignment."""
    host = 0
    for layer, c in counts.items():
        if layer not in member or layer not in ebytes:
            continue
        for g, n in enumerate(c):
            if n and member[layer][g] in host_tiers:
                host += n * ebytes[layer][TIERS[member[layer][g]]]
    # Every token runs every layer, so the layer with the most observed tokens is the trace's token count.
    n_tokens = max([tokens[l] for l in counts if l in tokens] or [0])
    return host / n_tokens if n_tokens else 0.0


def random_expected_bytes(counts, tokens, widths, ebytes, host_tiers):
    """Expected host bytes/token if the tier assignment were independent of the distribution (the H9 premise).

    Each selection lands in a host tier with probability width/512, so only that tier's per-expert bytes count.
    """
    total = 0.0
    for layer, c in counts.items():
        if layer not in ebytes:
            continue
        mean = sum(widths[TIERS[i]] * ebytes[layer][TIERS[i]] for i in host_tiers) / 512.0
        total += sum(c) * mean
    n_tokens = max([tokens[l] for l in counts if l in tokens] or [0])
    return total / n_tokens if n_tokens else 0.0


def fmt_mib(x):
    return "%.1f MiB" % (x / (1024.0 * 1024.0))


# ------------------------------------------------------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------------------------------------------------------

def cmd_report(args):
    kv, tensors = read_gguf(args.pack)
    pack, widths = pack_tiers(kv)
    layers = [b for b in sorted(pack) if b >= 1 and (args.layers is None or b in args.layers) and b != 42]
    ebytes = {b: expert_bytes(tensors, b, TIERS) for b in layers}
    if args.trace:
        counts, tokens, records = load_trace(args.trace)
        source = "trace %s (%d records)" % (args.trace, len(records))
    else:
        counts, line_kinds = load_profile(args.profile, args.kind)
        source = "profile %s kind %s (%d lines)" % (args.profile, args.kind, sum(line_kinds.values()))
        tokens = {b: sum(counts[b]) / 16.0 for b in counts if sum(counts[b]) > 0}
    counts = {b: c for b, c in counts.items() if b in layers}
    tokens = {b: t for b, t in tokens.items() if b in layers}

    cur = {b: tier_membership(pack[b]) for b in layers}
    want = {b: plan_layers(counts[b], widths) for b in layers}
    plan_member = {b: tier_membership(want[b]) for b in layers}
    rows = []
    for b in layers:
        s_cur = shares(counts[b], pack[b])
        s_plan = shares(counts[b], want[b])
        rows.append({
            "layer": b,
            "picks": int(sum(counts[b])),
            "tokens": tokens.get(b, 0),
            "hot_now": s_cur[0], "warm_now": s_cur[1], "cold_now": s_cur[2],
            "hot_plan": s_plan[0], "warm_plan": s_plan[1], "cold_plan": s_plan[2],
            "overlap_hot_top160": len(set(pack[b]["hot"]) & set(want[b]["hot"])),
            "order_matches": pack[b]["hot"] == want[b]["hot"],
        })

    def agg(key):
        vals = [r[key] for r in rows]
        return min(vals), sum(vals) / len(vals), max(vals)

    print("H9 expert-frequency report")
    print("  pack    %s" % args.pack)
    print("  source  %s" % source)
    print("  layers  %d trunk blocks, widths %d/%d/%d" % (len(layers), widths["hot"], widths["warm"], widths["cold"]))
    print("  tokens  %.0f per layer" % (sum(r["tokens"] for r in rows) / max(1, len(rows))))
    print()
    print("  tier shares of the measured selections (min / mean / max over layers)")
    for name, key in (("hot", "hot"), ("warm", "warm"), ("cold", "cold")):
        mn, mean, mx = agg(key + "_now")
        print("    current  %-4s %6.2f%% / %6.2f%% / %6.2f%%" % (name, mn * 100, mean * 100, mx * 100))
    for name, key in (("hot", "hot"), ("warm", "warm"), ("cold", "cold")):
        mn, mean, mx = agg(key + "_plan")
        print("    measured %-4s %6.2f%% / %6.2f%% / %6.2f%%" % (name, mn * 100, mean * 100, mx * 100))
    print("    random   hot 31.25% / warm 31.25% / cold 37.50% (widths / 512, independent of the distribution)")
    mn, mean, mx = agg("overlap_hot_top160")
    print()
    print("  current hot set vs the measured top-160: %.1f / 160 mean (min %d, max %d); exact order in %d/%d layers"
          % (mean, mn, mx, sum(1 for r in rows if r["order_matches"]), len(rows)))
    print()
    print("  expert read bytes per selected expert (gate+up+down, codes and scale)")
    b1 = ebytes[layers[0]]
    print("    hot %s  warm %s  cold %s per expert" % (fmt_mib(b1["hot"]), fmt_mib(b1["warm"]), fmt_mib(b1["cold"])))
    for placement, host_tiers in PLACEMENTS.items():
        if not host_tiers:
            continue
        now = bytes_per_token(counts, {b: tokens.get(b, 1) for b in layers}, cur, ebytes, host_tiers)
        plan = bytes_per_token(counts, {b: tokens.get(b, 1) for b in layers}, plan_member, ebytes, host_tiers)
        rand = random_expected_bytes({b: counts[b] for b in layers}, {b: tokens.get(b, 1) for b in layers},
                                     widths, ebytes, host_tiers)
        print("    %-10s host bytes/token: current %-10s measured-order %-10s random tiers %-10s"
              % (placement, fmt_mib(now), fmt_mib(plan), fmt_mib(rand)))
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            cols = ["layer", "picks", "tokens", "hot_now", "warm_now", "cold_now", "hot_plan", "warm_plan",
                    "cold_plan", "overlap_hot_top160", "order_matches"]
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(("%.6f" % r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
        print("\n  wrote %s" % args.csv)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"pack": args.pack, "source": source, "widths": widths, "rows": rows}, f, indent=1)
        print("  wrote %s" % args.json)
    return 0


def plan_document(pack, rows, description):
    doc = {"version": 1, "description": description, "experts": []}
    for b in sorted(rows):
        doc["experts"].append({"layer": b, "mode": "retier",
                               "hot": rows[b]["hot"], "warm": rows[b]["warm"], "cold": rows[b]["cold"]})
    return doc


def validate_plan(doc, pack, widths):
    problems = []
    seen = set()
    for e in doc.get("experts", []):
        b = e.get("layer")
        if e.get("mode") != "retier":
            problems.append("layer %s: mode %r is not retier" % (b, e.get("mode")))
            continue
        if b in seen:
            problems.append("layer %s listed twice" % b)
        seen.add(b)
        if b not in pack:
            problems.append("layer %s is not a block of this pack" % b)
            continue
        lists = [e.get(t) for t in TIERS]
        for t, v in zip(TIERS, lists):
            if not isinstance(v, list) or len(v) != widths[t]:
                problems.append("layer %s: %s has %s ids, pack width is %d"
                                % (b, t, len(v) if isinstance(v, list) else v, widths[t]))
        flat = [g for v in lists if isinstance(v, list) for g in v]
        if len(flat) != len(set(flat)):
            problems.append("layer %s: an id appears in more than one tier" % b)
        if set(flat) != set(range(512)):
            problems.append("layer %s: the three lists do not partition 0..511" % b)
    return problems


def cmd_plan(args):
    kv, tensors = read_gguf(args.pack, want_tensors=False)
    pack, widths = pack_tiers(kv)
    layers = [b for b in sorted(pack) if b >= 1 and b != 42 and (args.layers is None or b in args.layers)]
    if args.from_pack:
        rows = {b: {t: list(pack[b][t]) for t in TIERS} for b in layers}
        desc = "identity: the pack's own split, in physical slot order (no-op control)"
    else:
        if args.trace:
            counts, tokens, records = load_trace(args.trace)
        else:
            counts, _ = load_profile(args.profile, args.kind)
        missing = [b for b in layers if b not in counts or not sum(counts[b])]
        if missing:
            raise SystemExit("no measurements for layer(s) %s in %s" % (missing[:5], args.trace or args.profile))
        rows = {b: plan_layers(counts[b], widths) for b in layers}
        desc = "frequency order from %s%s" % (args.trace and "trace " + args.trace or "profile " + args.profile,
                                              "" if args.trace else " kind " + args.kind)
    doc = plan_document(pack, rows, desc)
    problems = validate_plan(doc, pack, widths)
    if problems:
        for p in problems[:10]:
            print("  invalid: %s" % p, file=sys.stderr)
        raise SystemExit("plan does not validate; nothing written")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    # Report how far the plan is from the pack's own order: 0 means a no-op control.
    moved = sum(len(set(pack[b]["hot"]) - set(rows[b]["hot"])) for b in layers)
    print("wrote %s: %d layers, %d/%d experts moved into hot, widths %d/%d/%d, validates"
          % (args.out, len(layers), moved, len(layers) * widths["hot"], widths["hot"], widths["warm"], widths["cold"]))
    return 0


def parse_layers(s):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="tier hit rates and expert bytes/token for a measured distribution")
    r.add_argument("--pack", required=True)
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--profile")
    src.add_argument("--trace")
    r.add_argument("--kind", default="DP", choices=["D", "P", "T", "DP", "DPT"])
    r.add_argument("--layers")
    r.add_argument("--csv")
    r.add_argument("--json")
    r.set_defaults(func=cmd_report)

    p = sub.add_parser("plan", help="write the --expert-order retier document")
    p.add_argument("--pack", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--profile")
    src.add_argument("--trace")
    src.add_argument("--from-pack", action="store_true")
    p.add_argument("--kind", default="DP", choices=["D", "P", "T", "DP", "DPT"])
    p.add_argument("--layers")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_plan)

    args = ap.parse_args(argv)
    args.layers = parse_layers(args.layers)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
