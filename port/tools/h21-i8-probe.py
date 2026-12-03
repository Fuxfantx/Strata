#!/usr/bin/env python3
"""H21 numerical probe: can the Hy4 CSQ/VQ codebooks feed an i8 x i8 -> i32 cooperative-matrix GEMM?

No GPU and no engine: this reads the pack's four process-wide codebooks (and, for the CSQ types, real code
blocks and their `<name>.scale` planes) and answers the questions the kernel design depends on:

  1. level conversion - fit an integral, gcd-1 int8 level table to each CSQ codebook and report the error that
     the current pack's f32 table pays when it is re-expressed as int8 levels + a folded block scale;
  2. activation quantisation - reproduce ggml's per-32 q8_1 staging (d = amax/127 rounded to f16, q = round,
     dequant d_f16 * q) and report its error on synthetic rows;
  3. the end-to-end int8 GEMM - decode real code blocks to the int8-level weights, run the i32 dot / f32 epilogue
     the cooperative matrix would run, and compare it with the current f32-codebook scalar reference;
  4. VQ feasibility - whether the 128/64 vec4 f32 codebooks can be an int8-level table in the current format.

The layout assumptions are read from the shaders/generator, not invented:
  block = 512 weights, code bytes = 48 (CSQ8) / 32 (CSQ4) 32-bit words, scale = one f32 per block per row in the
  `<name>.scale` companion; K is a multiple of 512; VQ codes are 7/6-bit indices, 4 components each.

    python port/tools/h21-i8-probe.py PACK.gguf [--json out.json] [--rows N] [--cols N]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
QK = 512
BLOCK_BYTES = {"csq8": 192, "csq4": 128, "vq4_128": 112, "vq4_64": 96}
CODE_BITS = {"csq8": 3, "csq4": 2, "vq4_128": 7, "vq4_64": 6}
CODEBOOK_KEY = {
    "csq8": "prism.csq8.codebook",
    "csq4": "prism.csq4.codebook",
    "vq4_128": "prism.vq4_128.codebook",
    "vq4_64": "prism.vq4_64.codebook",
}
# The pack writes file ids 151..154 and gguf.cpp maps them to these ggml types; the names are what the H21 probe
# needs, not the enum values.
FILE_TYPE = {151: "csq8", 152: "csq4", 153: "vq4_128", 154: "vq4_64"}

DENSE_TENSOR = "blk.0.attn_q_a.weight"      # csq8, k=3072 m=1024
EXPERT_TENSOR = "blk.1.ffn_gate_exps_hot.weight"  # csq4, k=1536 m=1536 experts=160


# --------------------------------------------------------------------------------------------------------------
# GGUF reader: metadata and tensor infos only.

class Reader:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", self.f.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        self.version, self.n_tensors, self.n_kv = version, n_tensors, n_kv
        self.kv = {}
        for _ in range(n_kv):
            key = self._str()
            self.kv[key] = self._value(struct.unpack("<I", self.f.read(4))[0])
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", self.f.read(8 * nd))
            ttype = struct.unpack("<I", self.f.read(4))[0]
            off = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = (dims, ttype, off)
        align = self.kv.get("general.alignment", 32)
        pos = self.f.tell()
        self.data_offset = (pos + align - 1) // align * align

    def _str(self) -> str:
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _value(self, vt: int):
        if vt == 8:
            return self._str()
        if vt == 9:
            st = struct.unpack("<I", self.f.read(4))[0]
            n = struct.unpack("<Q", self.f.read(8))[0]
            return [self._value(st) for _ in range(n)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[vt]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def read(self, name: str, nbytes: int, rel_off: int = 0) -> bytes:
        _, _, off = self.tensors[name]
        self.f.seek(self.data_offset + off + rel_off)
        return self.f.read(nbytes)


# --------------------------------------------------------------------------------------------------------------
# Layout primitives, matching hy4c_unpack() / the Vulkan shaders.

def unpack_codes(payload: bytes, count: int, bits: int) -> np.ndarray:
    """LSB-first bit stream inside little-endian 32-bit words; equivalent to hy4c_unpack()."""
    acc = int.from_bytes(payload, "little")
    mask = (1 << bits) - 1
    out = np.empty(count, dtype=np.int64)
    for i in range(count):
        out[i] = (acc >> (i * bits)) & mask
    return out


def int8_levels(codebook: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """Fit an integral, gcd-1 level table: level = round(c / q), and fold q into the per-block scale.

    The kernel computes weight = level * (block_scale * q), so q belongs to the block scale, exactly like the
    planned P0.5 int8-level pack; only the level table has to be int8.  The fit iterates the least-squares q
    for the current integer levels (a 1-D Lloyd step), which is the best uniform q for the table.
    """
    c = np.asarray(codebook, dtype=np.float64)
    q = float(np.max(np.abs(c)) / 127.0)
    if q == 0.0:
        return np.zeros_like(c, dtype=np.int8), 1.0, {"note": "all-zero codebook"}
    for _ in range(32):
        lv = np.round(c / q).astype(np.int64)
        denom = float(lv @ lv)
        if denom == 0.0:
            break
        q2 = float(c @ lv) / denom
        if q2 == q or q2 == 0.0:
            break
        q = q2
    lv = np.round(c / q).astype(np.int64)
    # Keep the loader invariant: |level| <= 127 and gcd(levels) = 1 (factor a common gcd back into q).
    while np.max(np.abs(lv)) > 127:
        q *= 2.0
        lv = np.round(c / q).astype(np.int64)
    g = 0
    for v in lv:
        g = math.gcd(g, int(abs(v)))
    if g > 1:
        lv //= g
        q *= g
    back = lv.astype(np.float64) * q
    err = back - c
    info = {
        "levels": lv.astype(int).tolist(),
        "q": q,
        "gcd": g,
        "max_abs_level": int(np.max(np.abs(lv))),
        "in_range": bool(np.max(np.abs(lv)) <= 127),
        "max_abs_level_error": float(np.max(np.abs(err))),
        "max_rel_level_error": float(np.max(np.abs(err) / np.maximum(np.abs(c), 1e-12))),
        "codebook_nmse": float(np.sum(err * err) / np.sum(c * c)),
        "codebook_cos": float(np.dot(back, c) / (np.linalg.norm(back) * np.linalg.norm(c))),
        "distinct_levels": int(len(np.unique(lv))),
    }
    return lv.astype(np.int8), q, info


def q8_1(x: np.ndarray) -> np.ndarray:
    """ggml's per-32 q8_1: d = amax/127, q = round(x/d), the stored d is f16; return the dequantised values."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d = (amax / 127.0).astype(np.float32)
    id_ = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
    q = np.rint(x * id_[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127)
    d16 = d.astype(np.float16).astype(np.float32)
    return q, d16, (q.astype(np.float32) * d16[:, None]).reshape(-1)


def q8_1_parts(x: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantise each column of x [K, N] with one f16 scale per `group` values; return (q [K/group, N, group],
    d [K/group, N]) exactly as ggml stages it (d = amax/127, q = round(x/d), stored d is f16)."""
    k, ncol = np.asarray(x, dtype=np.float32).shape
    if k % group != 0:
        raise ValueError(f"K={k} is not a multiple of group={group}")
    g = k // group
    xg = np.asarray(x, dtype=np.float32).reshape(g, group, ncol).transpose(0, 2, 1)  # [G, N, group]
    amax = np.max(np.abs(xg), axis=2)
    d = (amax / 127.0).astype(np.float32)
    id_ = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(xg * id_[:, :, None]).astype(np.int32), -127, 127)
    d16 = d.astype(np.float16).astype(np.float32)
    return q, d16


def q8_group_rows(x: np.ndarray, group: int) -> np.ndarray:
    """Dequantised per-group staging for rows of activations: x is [rows, K], the result has the same shape."""
    q, d = q8_1_parts(np.asarray(x, dtype=np.float32).T, group)  # q [G, rows, group], d [G, rows]
    return (q.astype(np.float32) * d[:, :, None]).transpose(1, 0, 2).reshape(x.shape)


def metrics(ref: np.ndarray, got: np.ndarray) -> dict:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    diff = got - ref
    # A near-zero output has no meaningful relative error; floor the denominator at 0.1% of the reference peak so
    # max_rel describes the signal and not the cancellation noise.
    floor = max(np.max(np.abs(ref)), 1e-300) * 1e-3
    denom = np.maximum(np.abs(ref), floor)
    return {
        "nmse": float(np.sum(diff * diff) / max(np.sum(ref * ref), 1e-300)),
        "cos": float(np.dot(ref, got) / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-300)),
        "max_abs": float(np.max(np.abs(diff))),
        "max_rel": float(np.max(np.abs(diff) / denom)),
        "n": int(ref.size),
    }


# --------------------------------------------------------------------------------------------------------------
# Real blocks.

def read_codes(kind: str, r: Reader, name: str, row_start: int, rows: int, blocks: int) -> bytes:
    """Read `rows` full rows of `blocks` 512-weight blocks, from `row_start` (one expert stack starts at row 0)."""
    nbytes = rows * blocks * BLOCK_BYTES[kind]
    return r.read(name, nbytes, row_start * blocks * BLOCK_BYTES[kind])


def read_scales(r: Reader, name: str, row_start: int, rows: int, blocks: int) -> np.ndarray:
    """The companion is [blocks, rows] f32, row-major with nb_row = blocks per row."""
    nbytes = rows * blocks * 4
    raw = r.read(name, nbytes, row_start * blocks * 4)
    return np.frombuffer(raw, dtype="<f4").reshape(rows, blocks)


def dequant_rows(kind: str, codes: bytes, scales: np.ndarray, codebook: np.ndarray, rows: int, blocks: int):
    """Return (codes_idx[rows, blocks*512], weights_f32) for the f32-codebook path."""
    if kind in ("csq8", "csq4"):
        n = rows * blocks * QK
        idx = unpack_codes(codes, n, CODE_BITS[kind]).reshape(rows, blocks, QK)
        w = idx.astype(np.float64) * 0.0
        for b in range(blocks):
            w[:, b, :] = codebook[idx[:, b, :]]
        w *= scales[:, :, None]
        return idx.reshape(rows, blocks * QK), w.reshape(rows, blocks * QK)
    # VQ: 4 components per code, one block scale for all of them
    n = rows * blocks * (QK // 4)
    idx = unpack_codes(codes, n, CODE_BITS[kind]).reshape(rows, blocks, QK // 4)
    w = codebook[idx.reshape(-1, 1)]  # not used for the expert probe; kept for completeness
    return idx.reshape(rows, -1), w


# --------------------------------------------------------------------------------------------------------------
# The end-to-end int8 GEMM simulation (the arithmetic the cooperative-matrix kernel would perform).

def sim_int8(w_f32: np.ndarray, w_levels: np.ndarray, w_scale_q: np.ndarray, x: np.ndarray, use_q8: bool,
             q8_group: int = 32):
    """w_f32 [M,K], w_levels [M,K] int8, w_scale_q [M,K/512] = block_scale*q, x [K,N].

    int32 dot per 32-weight group, then * (block_scale * q) * f16(act_d), f32 accumulate - the cm1 epilogue.
    `q8_group` is the activation scale group; 32 is q8_1, 512 is the variant that keeps C in the matrix core.
    """
    m, k = w_f32.shape
    blocks = k // QK
    ref = w_f32 @ x.astype(np.float64)
    if use_q8:
        q, d = q8_1_parts(x.astype(np.float32), q8_group)  # q [G, N, group], d [G, N]
    acc = np.zeros((m, x.shape[1]), dtype=np.float64)
    for b in range(blocks):
        s = w_scale_q[:, b]
        for g in range(16):
            k0 = b * QK + g * 32
            a = w_levels[:, k0:k0 + 32].astype(np.int64)
            if use_q8:
                gi = (b * QK + g * 32) // q8_group
                off = (b * QK + g * 32) % q8_group
                qg = q[gi][:, off:off + 32]                    # [N, 32]
                dot = a @ qg.T                                  # int32 dot: [M, N]
                acc += np.outer(s, d[gi]) * dot                 # scale_a * scale_b
            else:
                # no integer dot for f32 activations: this arm isolates the level error only.
                acc += np.outer(s, np.ones(x.shape[1])) * (a.astype(np.float64) @ x[k0:k0 + 32, :])
    return ref, acc


# --------------------------------------------------------------------------------------------------------------
# VQ feasibility.

def vq_report(kind: str, cb: np.ndarray) -> dict:
    table = np.asarray(cb, dtype=np.float64).reshape(-1, 4)
    # The only int8 form that keeps the per-32 epilogue is one table-wide quantum q: weight = level * (d*q).
    flat = table.reshape(-1)
    q = float(np.max(np.abs(flat)) / 127.0)
    for _ in range(32):
        lv = np.round(flat / q).astype(np.int64)
        denom = float(lv @ lv)
        if denom == 0.0:
            break
        q2 = float(flat @ lv) / denom
        if q2 == q or q2 == 0.0:
            break
        q = q2
    lv = np.round(flat / q).astype(np.int64)
    while np.max(np.abs(lv)) > 127:
        q *= 2.0
        lv = np.round(flat / q).astype(np.int64)
    g = 0
    for v in lv:
        g = math.gcd(g, int(abs(v)))
    if g > 1:
        lv //= g
        q *= g
    back = lv.astype(np.float64) * q
    err = back - flat
    # Per-code scale: the exact form the current shape cannot carry.  Each of the 128/64 vec4 entries would need
    # its own quantum; a per-32 epilogue cannot apply it because 8 codes share one i32 dot.
    per_code_q = np.max(np.abs(table), axis=1) / 127.0
    per_code_exact = all(np.allclose(np.round(table[i] / per_code_q[i]) * per_code_q[i], table[i],
                                     rtol=0, atol=1e-7) for i in range(len(table)))
    return {
        "n_codes": int(len(table)),
        "components": 4,
        "single_scale_q": q,
        "single_scale_levels_max": int(np.max(np.abs(lv))),
        "single_scale_nmse": float(np.sum(err * err) / np.sum(flat * flat)),
        "single_scale_cos": float(np.dot(back, flat) / (np.linalg.norm(back) * np.linalg.norm(flat))),
        "single_scale_max_abs": float(np.max(np.abs(err))),
        "per_code_exact": bool(per_code_exact),
        "per_code_scales_needed": int(len(table)),
        "note": "one quantum for the whole vec4 table is a lossy codebook rewrite; per-code scales are a new "
                "format and cannot fold into the per-32 i32-dot epilogue because 8 codes share each dot.",
    }


# --------------------------------------------------------------------------------------------------------------

def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pack")
    ap.add_argument("--json", default=None)
    ap.add_argument("--rows", type=int, default=64, help="output rows sampled from each real tensor")
    ap.add_argument("--cols", type=int, default=64, help="activation columns in the GEMM simulation")
    args = ap.parse_args(argv)

    r = Reader(args.pack)
    report: dict = {"pack": str(Path(args.pack).name), "codebooks": {}, "activation": {}, "gemm": {},
                    "vq": {}, "notes": []}

    print(f"pack {Path(args.pack).name}: gguf v{r.version}, {r.n_tensors} tensors, {r.n_kv} kv, "
          f"data @{r.data_offset}")
    cbs = {}
    for kind, key in CODEBOOK_KEY.items():
        cb = np.array(r.kv[key], dtype=np.float64)
        cbs[kind] = cb
        print(f"  {key}: {len(cb)} f32 values")

    # 1. CSQ level fit.
    for kind in ("csq8", "csq4"):
        cb = cbs[kind]
        lv, q, info = int8_levels(cb)
        report["codebooks"][kind] = info
        print(f"\n[{kind}] f32 levels {np.array2string(cb, precision=7)}")
        print(f"  int8 levels {lv.tolist()}  q={q:.9g}  gcd={info['gcd']}  distinct={info['distinct_levels']}")
        print(f"  max level error {info['max_abs_level_error']:.6g} "
              f"({info['max_rel_level_error']*100:.3f}% of |c|), codebook nmse {info['codebook_nmse']:.3e}, "
              f"cos {info['codebook_cos']:.9f}")

    # 2. Activation q8_1 error on synthetic rows.
    rng = np.random.default_rng(7)
    act_cases = {
        "gaussian(1)": rng.normal(0.0, 1.0, size=(64, 512)),
        "heavy-tail(t3)": rng.standard_t(3, size=(64, 512)),
        "outlier rows": rng.normal(0.0, 1.0, size=(64, 512)) * np.where(
            rng.random((64, 1)) < 0.1, 20.0, 1.0),
    }
    for name, x in act_cases.items():
        _, _, deq = q8_1(x.reshape(-1, 32).astype(np.float32))
        m = metrics(x, deq.reshape(x.shape))
        m["by_group"] = {}
        for group in (32, 128, 512):
            dg = q8_group_rows(x.astype(np.float32), group)
            gm = metrics(x, dg)
            m["by_group"][str(group)] = gm
        report["activation"][name] = m
        print(f"\n[q8_1] {name}: per-32 nmse {m['nmse']:.3e}  cos {m['cos']:.9f}  max_abs {m['max_abs']:.3e}  "
              f"max_rel {m['max_rel']:.3f}")
        print("       one scale per group: " + ", ".join(
            f"{g}: nmse {m['by_group'][str(g)]['nmse']:.3e} cos {m['by_group'][str(g)]['cos']:.9f}"
            for g in (32, 128, 512)))

    # 3. End-to-end GEMM on real dense CSQ8 and real expert CSQ4 blocks.
    for kind, tensor, row_start, rows in (
        ("csq8", DENSE_TENSOR, 0, args.rows),
        ("csq4", EXPERT_TENSOR, 0, max(8, args.rows // 4)),
    ):
        if tensor not in r.tensors:
            report["notes"].append(f"{tensor}: missing")
            continue
        dims, ftype, _ = r.tensors[tensor]
        base_kind = FILE_TYPE.get(ftype)
        if base_kind != kind:
            report["notes"].append(f"{tensor}: file type {ftype} -> {base_kind}, expected {kind}")
        k = int(dims[0])
        blocks = k // QK
        rows = min(rows, int(dims[1]) if len(dims) > 1 else rows)
        codes = read_codes(kind, r, tensor, row_start, rows, blocks)
        scales = read_scales(r, tensor + ".scale", row_start, rows, blocks)
        idx, w_f32 = dequant_rows(kind, codes, scales, cbs[kind], rows, blocks)

        # int8 levels of this codebook and the block scale with q folded in.
        lv, q, level_info = int8_levels(cbs[kind])
        w_levels = lv[idx]
        w_scale_q = scales.astype(np.float64) * q

        x = rng.normal(0.0, 1.0, size=(k, args.cols)).astype(np.float64)
        x *= np.linspace(0.5, 1.5, args.cols)[None, :]

        ref_lvl, out_lvl = sim_int8(w_f32, w_levels, w_scale_q, x, use_q8=False)
        ref_int8, out_int8 = sim_int8(w_f32, w_levels, w_scale_q, x, use_q8=True, q8_group=32)
        ref_blk, out_blk = sim_int8(w_f32, w_levels, w_scale_q, x, use_q8=True, q8_group=512)
        m_lvl = metrics(ref_lvl, out_lvl)
        m_int8 = metrics(ref_int8, out_int8)
        m_blk = metrics(ref_blk, out_blk)
        # activity error alone: f32 levels, q8_1 activations is not expressible through sim_int8; derive it from
        # the two error sources on the same matrices (level error only is m_lvl; both is m_int8).
        report["gemm"][kind] = {
            "tensor": tensor, "k": k, "rows": rows, "cols": args.cols, "blocks": blocks,
            "levels": level_info,
            "level_only": m_lvl,
            "levels_plus_q8_1": m_int8,
            "levels_plus_q8_512": m_blk,
            "weight_nmse": float(np.sum((w_levels.astype(np.float64) * w_scale_q.repeat(QK, axis=1) - w_f32) ** 2)
                                 / np.sum(w_f32 * w_f32)),
        }
        print(f"\n[gemm {kind}] {tensor} k={k} rows={rows} cols={args.cols}")
        print(f"  weight nmse (int8 levels vs f32 codebook): {report['gemm'][kind]['weight_nmse']:.3e}")
        print(f"  level error only : nmse {m_lvl['nmse']:.3e}  cos {m_lvl['cos']:.9f}  max_rel {m_lvl['max_rel']:.3f}")
        print(f"  levels + q8_1    : nmse {m_int8['nmse']:.3e}  cos {m_int8['cos']:.9f}  max_rel {m_int8['max_rel']:.3f}")
        print(f"  levels + q8_512  : nmse {m_blk['nmse']:.3e}  cos {m_blk['cos']:.9f}  max_rel {m_blk['max_rel']:.3f}")

    # 4. VQ feasibility.
    for kind in ("vq4_128", "vq4_64"):
        rep = vq_report(kind, cbs[kind])
        report["vq"][kind] = rep
        print(f"\n[vq {kind}] one table-wide quantum q={rep['single_scale_q']:.6g}: "
              f"nmse {rep['single_scale_nmse']:.3e}, cos {rep['single_scale_cos']:.9f}, "
              f"max_abs {rep['single_scale_max_abs']:.3e}, per-code-exact {rep['per_code_exact']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
