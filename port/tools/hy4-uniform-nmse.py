"""Measure the error a global uniform (affine) codebook adds to the Hy4c CSQ weights.

The proposed byte-neutral re-encoding keeps the 2-bit / 3-bit code payload exactly as it is and replaces the pack's
fitted codebook with a straight line `level(k) = A + S*k` (one pair for the whole type).  A block still dequantises as
`d * level(k)`, so the weight bytes do not move; the repack only re-picks each code to the nearest line level.

This script reads real blocks out of the released pack and reports, per type:

  * the fit (A, S) the probe should install (`--affine-csq4 A S` / `--affine-csq8 A S`),
  * the nmse of `d * (A + S*k)` against the pack's own `d * codebook[c]`, i.e. the error the change adds to the
    existing dequantiser (the current dequant is the reference, not the original bf16 weights),
  * the same number when the codes are *not* re-picked (codebook replacement only), for reference,
  * a per-tensor affine fit as an oracle: it says whether a single global pair is leaving much on the table.

The fit minimises `sum_blocks d^2 * (codebook[c] - A - S*k)^2` because a block's reconstruction error is scaled by its
own d; it iterates re-encode -> refit twice.

    python port/tools/hy4-uniform-nmse.py
    python port/tools/hy4-uniform-nmse.py --pack D:\\models\\pack.gguf --blocks 16
"""
import argparse
import math
import struct
import sys

from devmodels import pack

DEFAULT_PACK = 'Qwen/Hy4-Flash-Compact/Hy4-flash-Uncensored-Compact-00001-of-00002.gguf'

GGUF_MAGIC = 0x46554747
# The released pack writes its own backbone ids (151..154); these two are the scalar-codebook types this probe targets.
FILE_TYPE = {151: 'csq8', 152: 'csq4'}
TYPE_INFO = {
    # bits, codebook key, block payload bytes
    'csq8': (3, 'prism.csq8.codebook', 192),
    'csq4': (2, 'prism.csq4.codebook', 128),
}


class Reader:
    """Minimal GGUF reader: key-values, tensor table and the data-section offset (honours general.alignment)."""

    def __init__(self, path):
        self.f = open(path, 'rb')
        magic, version, n_tensors, n_kv = struct.unpack('<IIQQ', self.f.read(24))
        if magic != GGUF_MAGIC:
            raise SystemExit('%s: not a GGUF file (magic %#x)' % (path, magic))
        self.version, self.n_tensors, self.n_kv = version, n_tensors, n_kv
        self.kv = {}
        for _ in range(n_kv):
            key, vtype = self._str(), struct.unpack('<I', self.f.read(4))[0]
            self.kv[key] = self._value(vtype)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            n_dims = struct.unpack('<I', self.f.read(4))[0]
            dims = struct.unpack('<%dQ' % n_dims, self.f.read(8 * n_dims))
            ttype = struct.unpack('<I', self.f.read(4))[0]
            offset = struct.unpack('<Q', self.f.read(8))[0]
            self.tensors[name] = (dims, ttype, offset)
        align = int(self.kv.get('general.alignment', 32))
        pos = self.f.tell()
        self.data_offset = (pos + align - 1) // align * align

    def _str(self):
        n = struct.unpack('<Q', self.f.read(8))[0]
        return self.f.read(n).decode('utf-8', errors='replace')

    def _value(self, vtype):
        if vtype == 8:
            return self._str()
        if vtype == 9:
            subtype = struct.unpack('<I', self.f.read(4))[0]
            n = struct.unpack('<Q', self.f.read(8))[0]
            return [self._value(subtype) for _ in range(n)]
        fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<B',
               10: '<Q', 11: '<q', 12: '<d'}[vtype]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def read_at(self, tensor, byte_off, nbytes):
        _, _, offset = self.tensors[tensor]
        self.f.seek(self.data_offset + offset + byte_off)
        return self.f.read(nbytes)


def unpack_codes(payload, bits, n):
    """LSB-first packing into little-endian 32-bit words, as the pack's encoder writes it."""
    out = []
    acc = 0
    have = 0
    pos = 0
    mask = (1 << bits) - 1
    for _ in range(n):
        while have < bits:
            acc |= int.from_bytes(payload[pos:pos + 4], 'little') << have
            pos += 4
            have += 32
        out.append(acc & mask)
        acc >>= bits
        have -= bits
    return out


def block_codes(payload, bits):
    if bits == 2:
        out = []
        for byte in payload:
            out += [byte & 3, (byte >> 2) & 3, (byte >> 4) & 3, (byte >> 6) & 3]
        return out
    return unpack_codes(payload, bits, 512)


def ls_fit(pairs):
    """Weighted least squares for level(k) = A + S*k over (weight, k, codebook[c]) triples."""
    sw = sx = sy = sxx = sxy = 0.0
    for w, k, y in pairs:
        sw += w
        sx += w * k
        sy += w * y
        sxx += w * k * k
        sxy += w * k * y
    den = sw * sxx - sx * sx
    if abs(den) < 1e-30:
        return 0.0, 0.0
    s = (sw * sxy - sx * sy) / den
    a = (sy - s * sx) / sw
    return a, s


def encode(c, codebook, a, s, levels):
    k = int(round((codebook[c] - a) / s)) if s != 0.0 else 0
    return min(max(k, 0), levels - 1)


def sample_blocks(r, name, blocks, rng_state):
    """Deterministic spread of block indices over a tensor's rows, so experts far apart are covered."""
    dims, _, _ = r.tensors[name]
    if len(dims) < 2 or dims[0] % 512 != 0:
        return []
    nb_row = dims[0] // 512
    rows = 1
    for d in dims[1:]:
        rows *= d
    nblk = rows * nb_row
    if nblk <= blocks:
        return list(range(nblk))
    # a stride co-prime with nblk keeps the sample spread; the state advances per tensor so the sample differs
    step = max(1, nblk // blocks)
    start = (rng_state * 2654435761) % nblk
    return [int((start + i * step) % nblk) for i in range(blocks)]


def collect(r, kind, tensors, blocks, seed):
    bits, cb_key, blk_bytes = TYPE_INFO[kind]
    codebook = [float(v) for v in r.kv[cb_key]]
    levels = 1 << bits
    samples = []   # (tensor, [(d, codes), ...])
    for ti, name in enumerate(tensors):
        sname = name + '.scale'
        if sname not in r.tensors:
            continue
        got = []
        for bi, idx in enumerate(sample_blocks(r, name, blocks, seed + ti)):
            raw = r.read_at(name, idx * blk_bytes, blk_bytes)
            d = struct.unpack('<f', r.read_at(sname, idx * 4, 4))[0]
            if len(raw) != blk_bytes or not (d == d) or math.isinf(d):
                continue
            got.append((d, block_codes(raw, bits)))
        if got:
            samples.append((name, got))
    return codebook, levels, samples


def fit_global(codebook, samples, levels):
    pairs = []
    for _, blocks in samples:
        for d, codes in blocks:
            w = d * d
            for c in codes:
                pairs.append((w, c, codebook[c]))
    a, s = ls_fit(pairs)
    if s == 0.0:
        raise SystemExit('degenerate fit (S = 0)')
    for _ in range(2):
        pairs = []
        for _, blocks in samples:
            for d, codes in blocks:
                w = d * d
                for c in codes:
                    pairs.append((w, encode(c, codebook, a, s, levels), codebook[c]))
        a, s = ls_fit(pairs)
    return a, s


def score(codebook, samples, levels, a, s, reencode):
    sse = ref = sse_nore = 0.0
    for _, blocks in samples:
        for d, codes in blocks:
            for c in codes:
                cur = d * codebook[c]
                k = encode(c, codebook, a, s, levels) if reencode else c
                uni = d * (a + s * k)
                sse += (uni - cur) ** 2
                if not reencode:
                    sse_nore += (uni - cur) ** 2
                ref += cur * cur
    return sse / ref if ref > 0.0 else 0.0, (sse_nore / ref if not reencode else 0.0)


def score_per_tensor(codebook, samples, levels):
    """Oracle: one (A, S) per tensor, then re-encode.  Not the proposed format; an upper bound on what fitting buys."""
    sse = ref = 0.0
    worst = (0.0, '')
    for name, blocks in samples:
        pairs = []
        for d, codes in blocks:
            w = d * d
            for c in codes:
                pairs.append((w, c, codebook[c]))
        a, s = ls_fit(pairs)
        if s == 0.0:
            continue
        for _ in range(2):
            pairs = []
            for d, codes in blocks:
                w = d * d
                for c in codes:
                    pairs.append((w, encode(c, codebook, a, s, levels), codebook[c]))
            a, s = ls_fit(pairs)
        t_sse = t_ref = 0.0
        for d, codes in blocks:
            for c in codes:
                cur = d * codebook[c]
                uni = d * (a + s * encode(c, codebook, a, s, levels))
                t_sse += (uni - cur) ** 2
                t_ref += cur * cur
        sse += t_sse
        ref += t_ref
        if t_ref > 0.0 and t_sse / t_ref > worst[0]:
            worst = (t_sse / t_ref, name)
    return sse / ref if ref > 0.0 else 0.0, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--pack', default=pack(DEFAULT_PACK))
    ap.add_argument('--blocks', type=int, default=8, help='blocks sampled per tensor (default 8)')
    ap.add_argument('--tensors', type=int, default=0, help='tensors per type (default: all)')
    args = ap.parse_args()

    r = Reader(args.pack)
    print('pack %s' % args.pack)
    print('tensors %d, data offset %d (alignment %s)' % (r.n_tensors, r.data_offset, r.kv.get('general.alignment')))
    print()

    for kind in ('csq4', 'csq8'):
        tensors = [n for n, (_, t, _) in r.tensors.items() if FILE_TYPE.get(t) == kind]
        tensors.sort()
        if args.tensors > 0:
            tensors = tensors[:args.tensors]
        codebook, levels, samples = collect(r, kind, tensors, args.blocks, 1 if kind == 'csq4' else 7)
        if not samples:
            print('%s: no blocks found' % kind)
            continue
        a, s = fit_global(codebook, samples, levels)
        nmse, _ = score(codebook, samples, levels, a, s, True)
        nmse_nore, _ = score(codebook, samples, levels, a, s, False)
        oracle, worst = score_per_tensor(codebook, samples, levels)
        nblk = sum(len(blocks) for _, blocks in samples)
        print('%s: %d tensors, %d sampled blocks, %d values' % (kind, len(samples), nblk, nblk * 512))
        print('  codebook  %s' % ', '.join('%.6f' % v for v in codebook))
        print('  affine    A = %.6f  S = %.6f   levels %s' % (
            a, s, ', '.join('%.6f' % (a + s * k) for k in range(levels))))
        print('  added nmse (re-encoded codes)     %.4e   rmse/ref-rms %.4f' % (nmse, math.sqrt(nmse)))
        print('  added nmse (codes left as they are) %.4e   rmse/ref-rms %.4f' % (nmse_nore, math.sqrt(nmse_nore)))
        print('  per-tensor affine (oracle, not the format) %.4e   worst %.4e (%s)' % (oracle, worst[0], worst[1]))
        print('  probe: --affine-%s %.6f %.6f' % (kind, a, s))
        print()
    print('nmse is against the pack\'s own dequant, not against the original bf16 weights.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
