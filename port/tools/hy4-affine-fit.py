"""Fit and score the uniform (affine) codebook variants for the Hy4c CSQ weights, and report what each correction
would cost.

The format being considered keeps the 2-bit / 3-bit code payload and makes the dequantiser a line, `level(k) = A + S*k`.
There are two places to put that line, and they are not equivalent:

  codebook space, global / per-tensor / per-row   value = d_block * (A + S*k)
      The existing f32 scale d stays.  A global pair is what the probe installs today.  A finer pair only changes which
      code histogram the line is fitted to; the block magnitude is already factored out by d.

  value space, per-block                          value = A_block + S_block*k
      The pair replaces the f32 scale, so the metadata is byte-neutral (2 x f16 = 4 B, exactly what the scale uses).
      This is the only granularity where a finer fit can absorb a per-block offset.

Everything is fitted against the pack's own dequant (not the original bf16 weights), with the codes re-picked to the
fitted line, and scored by nmse.  Two optional analyses:

  --outliers        per-row residual correction: store the N largest affine errors of a row as f16 delta + u16 K index
                    and report the nmse left after correcting them, against the extra bytes.
  --importance F    activation-calibrated fit: JSON {"tensors": {NAME: {"ne0": K, "energy": [K floats]}}} weights each
                    K dimension by its activation energy, so the fit minimises the matvec error instead of the weight
                    error.  Without the file the fit is isotropic (all ones), which is the current setting; a real
                    energy vector needs one forward pass on the calibration data, which is a GPU step.

    python port/tools/hy4-affine-fit.py
    python port/tools/hy4-affine-fit.py --rows 16 --types csq4,csq8 --outliers
    python port/tools/hy4-affine-fit.py --emit-dir build\\affine --granularity block --types csq4 --max-tensors 4

The emitted sidecar is a little-endian f16 (A, S) stream plus a JSON manifest:

    affine-<type>-<granularity>.bin    records in row-major order, 4 B each
    affine-<type>-<granularity>.json   {"records": [{"name", "ne0", "rows", "nb_row", "offset", "records"}, ...]}

`offset` is in records, not bytes.  A per-block pair replaces the pack's `<name>.scale` plane in place (same 4 B).
"""
import argparse
import json
import pathlib
import struct
import sys

import numpy as np

from devmodels import pack

DEFAULT_PACK = 'Qwen/Hy4-Flash-Compact/Hy4-flash-Uncensored-Compact-00001-of-00002.gguf'

GGUF_MAGIC = 0x46554747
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
        self.n_tensors = n_tensors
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


def codes_from_payload(payload, bits, blocks):
    """(blocks, 512) uint8 code indices, LSB-first over little-endian 32-bit words, as the pack's encoder writes."""
    raw = np.frombuffer(payload, dtype=np.uint8)
    if bits == 2:
        out = np.empty((raw.size, 4), dtype=np.uint8)
        out[:, 0] = raw & 3
        out[:, 1] = (raw >> 2) & 3
        out[:, 2] = (raw >> 4) & 3
        out[:, 3] = (raw >> 6) & 3
        return out.reshape(blocks, 512)
    bits_le = np.unpackbits(raw, bitorder='little')
    return (bits_le[: bits * blocks * 512].reshape(-1, 3) * np.array([1, 2, 4], dtype=np.uint8)).sum(axis=1).reshape(blocks, 512)


def wls_line(w, x, y):
    """Weighted least squares y ~= A + S*x along the last axis."""
    sw = w.sum(axis=-1)
    sx = (w * x).sum(axis=-1)
    sy = (w * y).sum(axis=-1)
    sxx = (w * x * x).sum(axis=-1)
    sxy = (w * x * y).sum(axis=-1)
    den = sw * sxx - sx * sx
    s = (sw * sxy - sx * sy) / np.maximum(np.abs(den), 1e-30) * np.sign(den)
    a = (sy - s * sx) / np.maximum(sw, 1e-30)
    return a, s


def line(values, code, levels, w=None, rounds=2):
    """Fit level(k) = A + S*k to values; the initial k is the original code, then values are re-encoded each round."""
    x = code.astype(np.float32)
    if w is None:
        w = np.ones_like(values)
    a, s = wls_line(w, x, values)
    for _ in range(rounds):
        safe = np.where(np.abs(s) < 1e-12, 1.0, s)
        x = np.clip(np.rint((values - a[..., None]) / safe[..., None]), 0, levels - 1).astype(np.float32)
        a, s = wls_line(w, x, values)
    safe = np.where(np.abs(s) < 1e-12, 1.0, s)
    x = np.clip(np.rint((values - a[..., None]) / safe[..., None]), 0, levels - 1).astype(np.float32)
    return a, s, x


def codebook_fit(code, d, cb, levels, grouping, imp=None):
    """Fit in codebook space: value = d * (A + S*k).  grouping is global, tensor or row."""
    x = code.astype(np.float32)
    y = cb[code]
    w = np.broadcast_to((d * d)[..., None], code.shape).copy()
    if imp is not None:
        w = w * imp
    if grouping == 'global' or grouping == 'tensor':
        xf, yf, wf = x.reshape(1, -1), y.reshape(1, -1), w.reshape(1, -1)
    else:  # row
        xf, yf, wf = x.reshape(x.shape[0], -1), y.reshape(y.shape[0], -1), w.reshape(w.shape[0], -1)
    a, s = wls_line(wf, xf, yf)
    for _ in range(2):
        safe = np.where(np.abs(s) < 1e-12, 1.0, s)
        xf = np.clip(np.rint((yf - a[..., None]) / safe[..., None]), 0, levels - 1).astype(np.float32)
        a, s = wls_line(wf, xf, yf)
    safe = np.where(np.abs(s) < 1e-12, 1.0, s)
    xf = np.clip(np.rint((yf - a[..., None]) / safe[..., None]), 0, levels - 1).astype(np.float32)
    # reconstruct values from the fit, compare to the pack's dequant
    if grouping == 'global' or grouping == 'tensor':
        recon = a[0] + s[0] * xf
        target = yf
    else:
        recon = a[..., None] + s[..., None] * xf
        target = yf
    return float(((recon - target) ** 2).sum()), float((target ** 2).sum())


def block_fit(code, d, cb, levels, imp=None):
    """Fit in value space per 512 block: value = A + S*k; replaces d."""
    value = (d[:, :, None] * cb[code]).reshape(-1, 512)
    c = code.reshape(-1, 512)
    w = None if imp is None else np.broadcast_to(imp, value.shape)
    a, s, k = line(value, c, levels, w)
    recon = a[:, None] + s[:, None] * k
    return float(((recon - value) ** 2).sum()), float((value ** 2).sum())


def sample_tensor(r, name, rows_want, bits, cb, blk_bytes):
    """Read `rows_want` whole rows of one tensor: code (rows, nb, 512), d (rows, nb), value (rows, nb, 512)."""
    dims, _, _ = r.tensors[name]
    if len(dims) < 2 or dims[0] % 512 != 0:
        return None
    nb_row = dims[0] // 512
    rows_total = 1
    for d in dims[1:]:
        rows_total *= d
    rows = min(rows_want, rows_total)
    step = max(1, rows_total // rows)
    picks = [(i * step) % rows_total for i in range(rows)]
    per_row = nb_row * blk_bytes
    code = np.empty((len(picks), nb_row, 512), dtype=np.uint8)
    d = np.empty((len(picks), nb_row), dtype=np.float32)
    for i, row in enumerate(picks):
        raw = r.read_at(name, row * per_row, per_row)
        sraw = r.read_at(name + '.scale', row * nb_row * 4, nb_row * 4)
        code[i] = codes_from_payload(raw, bits, nb_row)
        d[i] = np.frombuffer(sraw, dtype='<f4')
    return code, d


def outliers(code, d, cb, levels, imp=None, ns=(1, 2, 4, 8, 16, 32)):
    """Per-row residual: correct the N worst affine-error weights of each row, as f16 delta + u16 index."""
    out = {}
    value = d[:, :, None] * cb[code]
    v = value.reshape(-1, 512)
    a, s, k = line(v, code.reshape(-1, 512), levels)
    recon = a[:, None] + s[:, None] * k
    err = v - recon
    rank = np.argsort(-np.abs(err), axis=1)
    total_ref = float((v ** 2).sum())
    for n in ns:
        if n >= v.shape[1]:
            out[n] = (0.0, n * 4)
            continue
        idx = rank[:, :n]
        rows = np.arange(v.shape[0])[:, None]
        corrected = recon.copy()
        corrected[rows, idx] = v[rows, idx]
        out[n] = (float(((corrected - v) ** 2).sum()) / total_ref, n * 4)
    base = float(((recon - v) ** 2).sum()) / total_ref
    return base, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--pack', default=pack(DEFAULT_PACK))
    ap.add_argument('--rows', type=int, default=24, help='rows sampled per tensor (default 24)')
    ap.add_argument('--types', default='csq4,csq8')
    ap.add_argument('--outliers', action='store_true', help='per-row residual/outlier curve')
    ap.add_argument('--fallback-threshold', type=float, default=5e-3,
                    help='per-tensor corrected nmse above which the tensor should stay f32 (default 5e-3)')
    ap.add_argument('--importance', default='', help='activation energy JSON (see the docstring)')
    ap.add_argument('--emit-engine', default='', help='write the STRATA_HY4C_AFFINE text file for the engine A/B')
    ap.add_argument('--emit-dir', default='')
    ap.add_argument('--granularity', default='block', choices=('row', 'block'))
    ap.add_argument('--max-tensors', type=int, default=0)
    args = ap.parse_args()

    r = Reader(args.pack)
    print('pack %s' % args.pack)
    print('tensors %d, data offset %d (alignment %s)' % (r.n_tensors, r.data_offset, r.kv.get('general.alignment')))
    energy = {}
    if args.importance:
        doc = json.loads(pathlib.Path(args.importance).read_text(encoding='utf-8'))
        energy = {k: np.asarray(v['energy'], dtype=np.float32) for k, v in doc.get('tensors', {}).items()}
        print('importance: %d tensors from %s' % (len(energy), args.importance))
    else:
        print('importance: none (isotropic fit; a real vector needs one calibration pass)')

    out_dir = pathlib.Path(args.emit_dir) if args.emit_dir else None
    engine_lines = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for kind in args.types.split(','):
        kind = kind.strip()
        if kind not in TYPE_INFO:
            continue
        bits, cb_key, blk_bytes = TYPE_INFO[kind]
        levels = 1 << bits
        cb = np.asarray(r.kv[cb_key], dtype=np.float32)
        names = sorted(n for n, (_, t, _) in r.tensors.items() if FILE_TYPE.get(t) == kind)
        print()
        print('%s: %d tensors, codebook %s' % (kind, len(names), ', '.join('%.6f' % v for v in cb)))
        acc = {g: [0.0, 0.0] for g in ('global', 'tensor', 'row', 'block')}
        gsum = [0.0, 0.0, 0.0, 0.0, 0.0]   # sw, sx, sy, sxx, sxy of the codebook-space global fit
        per_tensor = []
        out_curve = {}
        nblocks = nrows = 0
        payload = bytearray() if out_dir is not None else None
        emitted = []
        offset = 0
        for name in names:
            got = sample_tensor(r, name, args.rows, bits, cb, blk_bytes)
            if got is None:
                continue
            code, d = got
            nrows += code.shape[0]
            nblocks += code.shape[0] * code.shape[1]
            cw = np.broadcast_to((d * d)[..., None], code.shape)
            cx = code.astype(np.float32)
            cy = cb[code]
            gsum[0] += float(cw.sum()); gsum[1] += float((cw * cx).sum()); gsum[2] += float((cw * cy).sum())
            gsum[3] += float((cw * cx * cx).sum()); gsum[4] += float((cw * cx * cy).sum())
            imp = energy.get(name)
            if imp is not None and imp.shape[0] != code.shape[-1]:
                imp = None
            sse, ref = codebook_fit(code, d, cb, levels, 'global', imp)
            acc['global'][0] += sse
            acc['global'][1] += ref
            sse, ref = codebook_fit(code, d, cb, levels, 'tensor', imp)
            acc['tensor'][0] += sse
            acc['tensor'][1] += ref
            sse, ref = codebook_fit(code, d, cb, levels, 'row', imp)
            acc['row'][0] += sse
            acc['row'][1] += ref
            sse, ref = block_fit(code, d, cb, levels, imp)
            acc['block'][0] += sse
            acc['block'][1] += ref
            t_nmse = sse / ref if ref > 0 else 0.0
            per_tensor.append((t_nmse, name))
            if args.outliers:
                base, curve = outliers(code, d, cb, levels, imp)
                out_curve.setdefault('base', []).append((base, code.shape[0] * code.shape[1]))
                for n, (nm, cost) in curve.items():
                    out_curve.setdefault(n, []).append((nm, code.shape[0] * code.shape[1], cost))
            if out_dir is not None:
                emitted, offset = emit_tensor(r, name, code, d, cb, levels, bits, blk_bytes, args,
                                              payload, emitted, offset)

        if nblocks == 0:
            continue
        sw, sx, sy, sxx, sxy = gsum
        gden = sw * sxx - sx * sx
        gs = (sw * sxy - sx * sy) / gden if abs(gden) > 1e-30 else 0.0
        ga = (sy - gs * sx) / sw if sw > 0 else 0.0
        engine_lines.append('%s %.9g %.9g' % (kind, ga, gs))
        for g, label, cost in (('global', 'codebook global', '8 B/type'),
                               ('tensor', 'codebook per-tensor', '8 B/tensor'),
                               ('row', 'codebook per-row', '4 B/row (on top of d)'),
                               ('block', 'value per-block', '4 B/block (replaces d)')):
            sse, ref = acc[g]
            nmse = sse / ref if ref > 0 else 0.0
            print('  %-22s added nmse %.4e   rmse/ref %.4f   %s' % (label, nmse, nmse ** 0.5, cost))
        per_tensor.sort(reverse=True)
        print('  worst tensors: %s' % ', '.join('%s %.2e' % (n.replace('.weight', ''), v) for v, n in per_tensor[:3]))
        bad = [n for v, n in per_tensor if v > args.fallback_threshold]
        print('  fallback (nmse > %.1e): %d of %d tensors%s' % (
            args.fallback_threshold, len(bad), len(per_tensor), (': ' + ', '.join(b.replace('.weight', '') for b in bad[:6])) if bad else ''))
        if args.outliers:
            print('  per-row residual (f16 delta + u16 index = 4 B/outlier/row):')
            for n in sorted(k for k in out_curve if isinstance(k, int)):
                entries = out_curve[n]
                tot_nm = sum(nm * blocks for nm, blocks, _ in entries) / sum(blocks for _, blocks, _ in entries)
                print('    N=%-2d  nmse %.4e   rmse/ref %.4f   +%d B/row' % (n, tot_nm, tot_nm ** 0.5, n * 4))
        if out_dir is not None:
            stem = 'affine-%s-%s' % (kind, args.granularity)
            (out_dir / (stem + '.bin')).write_bytes(bytes(payload))
            manifest = {'pack': str(args.pack), 'type': kind, 'granularity': args.granularity,
                        'dtype': 'f16 pair (A, S)', 'record_bytes': 4, 'records': emitted}
            (out_dir / (stem + '.json')).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            print('  emitted %s.bin (%d B) + %s.json (%d tensors)' % (stem, len(payload), stem, len(emitted)))
    if args.emit_engine and engine_lines:
        text = '# STRATA_HY4C_AFFINE: uniform codebook level(k) = A + S*k, fitted on the pack code histogram\n'
        text += '# generated by port/tools/hy4-affine-fit.py; empty/unset means the pack\'s own codebook\n'
        text += '\n'.join(engine_lines) + '\n'
        pathlib.Path(args.emit_engine).write_text(text, encoding='utf-8')
        print()
        print('engine sidecar: %s' % args.emit_engine)
        for line in engine_lines:
            print('  %s' % line)
    print()
    print('nmse is against the pack\'s own dequant, not the original bf16 weights.  A per-block pair uses the same 4 B')
    print('the f32 scale uses and can replace it; a per-row pair is 4 B/row on top of the block scale.')
    return 0


def emit_tensor(r, name, code, d, cb, levels, bits, blk_bytes, args, payload, emitted, offset):
    """Fit every record of a tensor and append the f16 pairs; returns (emitted, next offset)."""
    dims = r.tensors[name][0]
    nb_row = dims[0] // 512
    rows_total = 1
    for ddim in dims[1:]:
        rows_total *= ddim
    if args.granularity == 'block':
        a_out = np.empty(rows_total * nb_row, dtype=np.float32)
        s_out = np.empty(rows_total * nb_row, dtype=np.float32)
        chunk = max(1, 2048 // max(1, nb_row))
        for row0 in range(0, rows_total, chunk):
            rows = min(chunk, rows_total - row0)
            c = np.empty((rows, nb_row, 512), dtype=np.uint8)
            dd = np.empty((rows, nb_row), dtype=np.float32)
            per_row = nb_row * blk_bytes
            for i in range(rows):
                raw = r.read_at(name, (row0 + i) * per_row, per_row)
                sraw = r.read_at(name + '.scale', (row0 + i) * nb_row * 4, nb_row * 4)
                c[i] = codes_from_payload(raw, bits, nb_row)
                dd[i] = np.frombuffer(sraw, dtype='<f4')
            value = (dd[:, :, None] * cb[c]).reshape(-1, 512)
            a, s, _ = line(value, c.reshape(-1, 512), levels)
            a_out[(row0) * nb_row:(row0 + rows) * nb_row] = a
            s_out[(row0) * nb_row:(row0 + rows) * nb_row] = s
        recs = a_out.size
        payload += np.ascontiguousarray(a_out, dtype='<f2').tobytes()
        payload += np.ascontiguousarray(s_out, dtype='<f2').tobytes()
    else:
        a_out = np.empty(rows_total, dtype=np.float32)
        s_out = np.empty(rows_total, dtype=np.float32)
        chunk = 256
        for row0 in range(0, rows_total, chunk):
            rows = min(chunk, rows_total - row0)
            c = np.empty((rows, nb_row * 512), dtype=np.uint8)
            dd = np.empty((rows, nb_row), dtype=np.float32)
            per_row = nb_row * blk_bytes
            for i in range(rows):
                raw = r.read_at(name, (row0 + i) * per_row, per_row)
                sraw = r.read_at(name + '.scale', (row0 + i) * nb_row * 4, nb_row * 4)
                c[i] = codes_from_payload(raw, bits, nb_row).reshape(-1)
                dd[i] = np.frombuffer(sraw, dtype='<f4')
            value = (dd[:, :, None] * cb[c.reshape(rows, nb_row, 512)]).reshape(rows, -1)
            w = (dd * dd)[:, :, None].repeat(512, axis=1).reshape(rows, -1)
            x = c.astype(np.float32)
            y = cb[c].astype(np.float32)
            a, s = wls_line(w, x, y)
            for _ in range(2):
                safe = np.where(np.abs(s) < 1e-12, 1.0, s)
                x2 = np.clip(np.rint((y - a[:, None]) / safe[:, None]), 0, levels - 1).astype(np.float32)
                a, s = wls_line(w, x2, y)
            a_out[row0:row0 + rows] = a
            s_out[row0:row0 + rows] = s
        recs = rows_total
        payload += np.ascontiguousarray(a_out, dtype='<f2').tobytes()
        payload += np.ascontiguousarray(s_out, dtype='<f2').tobytes()
    emitted.append({'name': name, 'ne0': int(dims[0]), 'rows': int(rows_total), 'nb_row': int(nb_row),
                    'offset': int(offset), 'records': int(recs)})
    return emitted, offset + recs


if __name__ == '__main__':
    sys.exit(main())
