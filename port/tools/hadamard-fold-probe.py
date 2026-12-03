"""Measure the Hadamard fold of a Hy4 pack: the transform, the fold round trip, and what one dispatch buys.

The pack stores each folded weight as ``W_f = W * D * H`` (a +1/-1 diagonal on the input axis, then a normalized
512-point Sylvester-Walsh-Hadamard per 512-value block of that axis), so the graph has to apply the inverse
``H * D`` to the activation before ``W_f`` can read it.  `llama-model.cpp` builds that H as an explicit 512x512
matrix named ``prism.hadamard.512`` and `llama-graph.cpp` emits ``mul(x, signs)`` followed by a hinted MUL_MAT
against it.  On Vulkan the hinted MUL_MAT becomes `fwht.comp` (`ggml_vk_can_use_fwht`); on the CPU it stays a real
matrix product.

This probe answers, on the CPU and with no model, no GPU and no pack:

  1. transform: is the butterfly (what `fwht.comp` computes, scale applied on load) the same transform as the
     512x512 matrix the CPU path multiplies by?  Per block: nmse, cos, max abs error, bit-identical fraction.
  2. fold round trip: does ``W_f * fwht(D x)`` reproduce the primal ``W x``?  This is the unit test the Hy4 notes
     asked for ("a unit test of one rotation is the next thing worth doing ... it needs no engine run") and it is
     the check that the offline fold and the runtime inverse cancel in float32, not just on paper.
  3. the sign fold: one pass that multiplies by D and transforms, against today's two nodes.  The claim being
     checked is that doing both in one op changes nothing, which is what makes it a pure dispatch saving.
  4. cost: the analytic flop ratio, the dispatch budget for a token's rotation set at the dispatch costs recorded
     in port/docs, and a numpy wall time that is explicitly not a measurement of the shader.

Scope: the weight here is exact float32, so the error reported is the fold and transform arithmetic only.  A real
pack's ``W_f`` is a quantized approximation of ``W D H``; that error is not measured here (no quantization work).

    python port/tools/hadamard-fold-probe.py
    python port/tools/hadamard-fold-probe.py --widths 512,1024,1536,3072,8192 --rows 1,32
    python port/tools/hadamard-fold-probe.py --rotations 422 --dispatch-us 8,18

For the next gate on a machine that holds the pack, feed the probe a real block instead of the synthetic one:

    python port/tools/hadamard-fold-probe.py --weights w.f32 --signs d.f32

``--weights`` is raw little-endian float32 in ggml order ([width, out], width fastest) and ``--signs`` is the
pack's ``prism.hadamard.sign_values`` for that width, one float32 per element.
"""
import argparse
import math
import sys
import time

import numpy as np

BLOCK = 512  # prism.hadamard.block_size: also the size of the rotation tensor and of a Hy4c code block


def rotation(n):
    """The normalized Sylvester-Walsh-Hadamard matrix, built the way llama-model.cpp builds prism.hadamard.<n>."""
    idx = np.arange(n, dtype=np.uint32)
    m = np.bitwise_and(idx[:, None], idx[None, :])
    try:
        parity = np.bitwise_count(m)
    except AttributeError:  # numpy < 2.0
        parity = np.zeros(m.shape, dtype=np.uint8)
        v = m.copy()
        while v.any():
            parity ^= (v & 1).astype(np.uint8)
            v >>= 1
    scale = np.float32(1.0 / math.sqrt(n))
    return np.where(np.asarray(parity) & 1, -scale, scale).astype(np.float32)


def fwht(x):
    """In-place radix-2 Walsh-Hadamard butterfly along the last axis of a 2-D float32 array, h = 1, 2, 4, ...

    This is the arithmetic order of fwht.comp: the same pairs at every stage (values differing in bit h), the
    same a+b / a-b, the same stage order, so a row of this is bit-identical to what the shader's two phases
    (subgroup XOR while h < BLOCK_SIZE, register butterflies after) produce.
    """
    if x.ndim != 2:
        raise ValueError(f'fwht takes a 2-D [rows, n] array, got shape {x.shape}')
    n = x.shape[1]
    if n & (n - 1):
        raise ValueError(f'fwht needs a power-of-two width, got {n}')
    h = 1
    while h < n:
        v = x.reshape(-1, n // (2 * h), 2 * h)
        a = v[:, :, :h].copy()
        b = v[:, :, h:].copy()
        v[:, :, :h] = a + b
        v[:, :, h:] = a - b
        h *= 2
    return x


def rotate_blocks(x, d, block=BLOCK, signs=True, shader=True):
    """The runtime sequence on an activation: block-reshape, optional sign multiply, one 512-point transform.

    x is [width, rows] in ggml order (width fastest), d is the pack's sign vector of that width.  ``shader``
    picks the butterfly (scale on load, as fwht.comp does) or the explicit matrix product (as ggml-cpu does).
    """
    width, rows = x.shape
    if width % block:
        raise ValueError(f'width {width} is not a multiple of {block}')
    nblk = width // block
    # (rows, width) with row r = x[:, r], split into (rows, nblk, block)
    f3 = np.ascontiguousarray(x, dtype=np.float32).T.reshape(rows, nblk, block)
    if signs:
        f3 = f3 * d.reshape(1, nblk, block)
    flat = np.ascontiguousarray(f3).reshape(rows * nblk, block)
    if shader:
        out = fwht(flat * np.float32(1.0 / math.sqrt(block)))
    else:
        out = np.ascontiguousarray(rotation(block) @ flat.T).T
    # (rows, nblk, block) -> (nblk, block, rows) -> [width, rows]
    return np.ascontiguousarray(out.reshape(rows, nblk, block)).transpose(1, 2, 0).reshape(width, rows)


def matmul_inorder(rot, x):
    """rot @ x with the reduction in j order and one rounding per element, i.e. a plain F32 matrix product."""
    out = np.zeros((rot.shape[0], x.shape[1]), dtype=np.float32)
    for j in range(rot.shape[1]):
        out += rot[:, j][:, None] * x[j][None, :]
    return out


def metrics(y, ref):
    """nmse, cos and max error of y against a float64 reference, relative to the reference scale."""
    y = np.asarray(y, dtype=np.float64)
    err = y - ref
    den = float((ref * ref).sum())
    nmse = float((err * err).sum() / den) if den else float('nan')
    ny = float(np.sqrt((y * y).sum()))
    nr = float(np.sqrt((ref * ref).sum()))
    cos = float((y * ref).sum() / (ny * nr)) if ny and nr else float('nan')
    mx = float(np.abs(err).max() / np.abs(ref).max()) if np.abs(ref).max() else float('nan')
    return nmse, cos, mx


def exact_fraction(a, b):
    return float((np.asarray(a, np.float32) == np.asarray(b, np.float32)).mean())


def sign_vector(width, seed=1234):
    """A deterministic +1/-1 vector of the width. Any D works: the identity needs only D*D = I."""
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=width) == 0, np.float32(-1.0), np.float32(1.0))


def fold(w, d, block=BLOCK):
    """The offline fold the pack performs: W_f = W * D * H, block by block on the input (column) axis."""
    wf = np.array(w, dtype=np.float32, copy=True)
    rot = rotation(block)
    for b in range(w.shape[1] // block):
        cols = slice(b * block, (b + 1) * block)
        wf[:, cols] = (wf[:, cols] * d[cols]) @ rot
    return wf


def make_weight(out, width, seed=7, heavy=False):
    """A synthetic weight with real-model structure: log-normal per-input-column scale and, optionally, a few
    outlier columns per row (the heavy tail a Hadamard rotation is used to flatten)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((out, width), dtype=np.float32)
    w *= np.exp(rng.standard_normal(width, dtype=np.float32) * 0.5)[None, :]
    if heavy:
        for r in range(out):
            w[r, rng.integers(0, width)] *= np.float32(40.0)
    return w


def self_check(rot):
    """The transform must be exactly R @ (D x) column by column: check it independently of the fold code."""
    rng = np.random.default_rng(99)
    for width, rows in ((BLOCK, 1), (BLOCK, 7), (3 * BLOCK, 4)):
        d = sign_vector(width, 5)
        x = rng.standard_normal((width, rows), dtype=np.float32)
        got = rotate_blocks(x, d, signs=True, shader=False)
        want = (rot @ (x * d[:, None])[:BLOCK].astype(np.float32)) if width == BLOCK else None
        if want is not None:
            bad = float(np.abs(got - want).max())
            if bad > 1e-5:
                sys.exit(f'self check failed at width {width} rows {rows}: max diff {bad:.2e}')
        # the transform is an involution: applying it twice must return its own input, which was D x
        back = rotate_blocks(got, np.ones(width, np.float32), signs=False, shader=False)
        err = float(np.abs(back - x * d[:, None]).max() / np.abs(x).max())
        if err > 1e-5:
            sys.exit(f'self check R*R failed at width {width}: {err:.2e}')
    return True


def timing(width, rows, iters):
    """numpy wall time of one rotation over [width, rows]: matrix product against butterfly (indicative only)."""
    nblk = width // BLOCK
    x = np.random.default_rng(3).standard_normal((rows * nblk, BLOCK), dtype=np.float32)
    d = sign_vector(width)
    xd = x * np.tile(d.reshape(nblk, BLOCK), (rows, 1))
    rot = rotation(BLOCK)
    t0 = time.perf_counter()
    for _ in range(iters):
        (rot @ xd.T).T
    t_mat = (time.perf_counter() - t0) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fwht(xd * np.float32(1.0 / math.sqrt(BLOCK)))
    t_fw = (time.perf_counter() - t0) / iters
    return t_mat, t_fw


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--widths', default='512,1024,1536,3072,8192',
                    help='input widths of the folded weights to check (comma separated, multiples of 512)')
    ap.add_argument('--rows', default='1,32',
                    help='left-hand side row counts: 1 is a decode token, 32 is the attn_v_b broadcast')
    ap.add_argument('--out', type=int, default=64, help='output rows of the synthetic weight')
    ap.add_argument('--seed', type=int, default=20261201)
    ap.add_argument('--blocks-verbose', type=int, default=0,
                    help='if > 0, print one line per 512-value block for that width')
    ap.add_argument('--weights', help='raw float32 [width, out] weight block (ggml order) instead of synthetic')
    ap.add_argument('--signs', help='raw float32 sign vector of the width instead of a deterministic +1/-1 one')
    ap.add_argument('--rotations', type=int, default=422,
                    help='rotation nodes per token to budget (422 is the number recorded in port/docs)')
    ap.add_argument('--dispatch-us', default='8,18',
                    help='marginal cost of one dispatch in microseconds, low,high (the recorded H7-era range)')
    ap.add_argument('--avg-dispatch-us', type=float, default=37.0,
                    help='average cost per dispatch of the whole step (recorded), for the upper bound')
    args = ap.parse_args()

    widths = [int(w) for w in args.widths.split(',') if w]
    rows_list = [int(r) for r in args.rows.split(',') if r]
    rot = rotation(BLOCK)
    self_check(rot)
    print(f'rotation: {BLOCK}x{BLOCK} normalized Sylvester WHT, F32, max|R*R - I| = '
          f'{float(np.abs(rot @ rot - np.eye(BLOCK, dtype=np.float32)).max()):.2e}, self check passed')
    print()

    # ---- 1. the transform, per block -------------------------------------------------------------------------
    print('1. transform: butterfly (fwht.comp order, scale on load) vs the 512x512 matrix (ggml-cpu\'s product)')
    print(f'   {"width":>6} {"rows":>5} {"blocks":>6} {"nmse":>10} {"cos":>12} {"max|e|/max|y|":>14} {"bit-eq":>8}')
    rng = np.random.default_rng(args.seed)
    worst = (0.0, 0, 0)
    for width in widths:
        for rows in rows_list:
            d = sign_vector(width, args.seed)
            x = rng.standard_normal((width, rows), dtype=np.float32)
            a = rotate_blocks(x, d, shader=True)
            b = rotate_blocks(x, d, shader=False)
            nmse, cos, mx = metrics(a, b.astype(np.float64))
            print(f'   {width:6d} {rows:5d} {width // BLOCK:6d} {nmse:10.2e} {cos:12.9f} {mx:14.2e} '
                  f'{exact_fraction(a, b):8.3f}')
            if nmse > worst[0]:
                worst = (nmse, width, rows)
            if args.blocks_verbose and width == args.blocks_verbose:
                for blk in range(width // BLOCK):
                    sl = slice(blk * BLOCK, (blk + 1) * BLOCK)
                    n2, c2, m2 = metrics(a[sl], b[sl].astype(np.float64))
                    print(f'        block {blk:2d}  nmse {n2:10.2e}  cos {c2:12.9f}  max {m2:10.2e}')
    print(f'   worst: width {worst[1]} rows {worst[2]} nmse {worst[0]:.2e}')
    # how much of that is the reduction order rather than the transform: one block against an in-order F32 sum
    d = sign_vector(BLOCK, args.seed)
    x = rng.standard_normal((BLOCK, 1), dtype=np.float32) * d[:, None]
    a = rotate_blocks(x, np.ones(BLOCK, np.float32), signs=False, shader=True)
    ref_blas = (rot @ x).astype(np.float64)
    ref_order = matmul_inorder(rot, x).astype(np.float64)
    n2, c2, m2 = metrics(a, ref_order)
    n3, _, m3 = metrics(ref_blas, ref_order)
    print(f'   one block, in-order F32 reduction as the reference: butterfly nmse {n2:.2e} cos {c2:.11f} '
          f'max {m2:.2e}; the BLAS matrix product against the same reference: nmse {n3:.2e} max {m3:.2e}')
    print()

    # ---- 2. the fold round trip ------------------------------------------------------------------------------
    print('2. fold round trip: W_f = fold(W) offline, then W_f * (H D x) against the primal W x (float64 reference)')
    if args.weights:
        raw = np.fromfile(args.weights, dtype='<f4')
        d = np.fromfile(args.signs, dtype='<f4') if args.signs else sign_vector(BLOCK, args.seed)
        if raw.size % d.size:
            sys.exit(f'{args.weights}: {raw.size} floats is not a whole number of {d.size}-wide rows')
        w = raw.reshape(-1, d.size).T.copy()  # ggml order: width fastest, then output row
        print(f'   real weight {args.weights}: width {d.size}, out {w.shape[0]}, '
              f'signs {"from " + args.signs if args.signs else "synthetic"}')
        cases = [(w, 'real      ')]
    else:
        d = sign_vector(BLOCK, args.seed)
        cases = [(make_weight(args.out, BLOCK, args.seed, heavy=heavy), tag)
                 for heavy, tag in ((False, 'gaussian  '), (True, 'heavy-tail'))]
    width2 = d.size
    for ww, tag in cases:
        wf = fold(ww, d, BLOCK)
        for rows in rows_list:
            x = rng.standard_normal((width2, rows), dtype=np.float32)
            y_ref = ww.astype(np.float64) @ x.astype(np.float64)
            rot_s = rotate_blocks(x, d, shader=True)
            rot_m = rotate_blocks(x, d, shader=False)
            y_run = (wf @ rot_s).astype(np.float64)
            y_mat = (wf @ rot_m).astype(np.float64)
            n_run, c_run, m_run = metrics(y_run, y_ref)
            n_mat, c_mat, m_mat = metrics(y_mat, y_ref)
            print(f'   {tag} width {width2:5d} rows {rows:3d}  runtime(fwht) nmse {n_run:.2e} cos {c_run:.9f} '
                  f'max {m_run:.2e}   runtime(matrix) nmse {n_mat:.2e} cos {c_mat:.9f} max {m_mat:.2e}'
                  f'   matrix-vs-fwht nmse {metrics(y_mat, y_run)[0]:.2e}')
    print()

    # ---- 3. the sign fold: one pass instead of two -----------------------------------------------------------
    print('3. the sign fold: one op that does mul(D) and the transform against today\'s two nodes (mul, then fwht)')
    for width in widths:
        d = sign_vector(width, args.seed)
        x = rng.standard_normal((width, 3), dtype=np.float32)
        one = rotate_blocks(x, d, shader=True)                       # signs inside the transform
        xd = np.ascontiguousarray(x * d[:, None])                    # the sign node
        two = rotate_blocks(xd, np.ones(width, np.float32), signs=False, shader=True)  # the transform node
        same = int((one == two).sum())
        print(f'   width {width:6d}: bit-identical {exact_fraction(one, two):.3f}  ({same}/{one.size} elements)')
    print()

    # ---- 4. cost ---------------------------------------------------------------------------------------------
    print('4. cost: the analytic flop count per rotation, and a numpy wall time that is not the shader')
    lg = BLOCK.bit_length() - 1
    print(f'   per 512-value block-row: matrix {BLOCK * BLOCK} MACs, butterfly {BLOCK * lg} flops = '
          f'{BLOCK * BLOCK / (BLOCK * lg):.1f}x fewer')
    for width in widths:
        if width not in (512, 1536, 3072, 8192):
            continue
        for rows in rows_list:
            t_mat, t_fw = timing(width, rows, 200)
            nblk = width // BLOCK
            print(f'   width {width:6d} rows {rows:3d}: {nblk:2d} block-row sets  matrix {t_mat * 1e6:8.2f} us  '
                  f'butterfly {t_fw * 1e6:8.2f} us  (numpy, BLAS is threaded; neither side is the shader)')
    print('   the flop ratio is not the lever at decode: a token rotates one row per node, so the rotation is bound by')
    print('   the dispatch and by the activation round trip, not by arithmetic. The Vulkan backend already uses the')
    print('   butterfly (ggml_vk_can_use_fwht); what a token still pays is one dispatch per rotation plus the sign')
    print('   multiply, which is why section 5 counts dispatches rather than flops.')
    print()

    lo, hi = (float(v) for v in args.dispatch_us.split(','))
    n = args.rotations
    print(f'5. dispatch budget for {n} rotation nodes per token (derived from recorded costs, not measured here)')
    print(f'   today: 2 dispatches per rotation (sign MUL + FWHT) = {2 * n} dispatches;'
          f' signs folded into the transform = {n}')
    print(f'   saving {n} dispatches = {n * lo / 1000:.1f}-{n * hi / 1000:.1f} ms/token at the {lo:g}-{hi:g} us'
          f' marginal cost, {n * args.avg_dispatch_us / 1000:.1f} ms at the {args.avg_dispatch_us:g} us average')
    print('   the average is the mean over the whole step and overstates a tiny node; the marginal figure is the'
          ' honest one')
    print(f'   bytes: the rotation tensor is {BLOCK * BLOCK * 4 / 1048576:.1f} MiB and is not read on the fwht path;'
          f' each rotation reads and writes its activation instead')
    return 0


if __name__ == '__main__':
    sys.exit(main())
