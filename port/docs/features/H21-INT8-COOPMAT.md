# H21: int8 levels and the int8 cooperative matrix

Status: **closed (2026-12-02) - no int8 cooperative-matrix kernel will be built.**  The numeric probe was run on the
CPU against the real Hy4 pack; the decision rests on prior GPU measurements on this Adreno: the int8 cooperative matrix
is 0.51-0.57x the dp4a rate, and VQ has no integer representation without a format change.  This page is the evidence
for that closure, not a plan.  It is not a claim that an int8 cooperative-matrix path is faster; it is the case that it
is not, and the layout it would need.

## 1. What the current code actually provides

| piece | where | what it says |
| --- | --- | --- |
| codes-only types | `ggml-common.h` `block_csq8/4`, `block_vq4_128/64` | a 512-weight block is 192 / 128 / 112 / 96 code bytes; the f32 scale is **not** in the block, it is one `<name>.scale` plane `[K/512, M]` f32 per tensor |
| level table | `ggml_hy4c_set_codebooks`, `ggml-quants.c` | one process-wide f32 table per type: CSQ8 has 8 levels, CSQ4 has 4, VQ4_128 has 128 vec4 entries, VQ4_64 has 64 |
| scalar dp4a | `mul_mat_vec_hy4c.comp` `HY4C_DP4A` | probe-only integer dot, **CSQ scalar types only** (`#error` for `VECTOR`), and it reads `level(k) = a + s*k` from two floats; it cannot read the pack's arbitrary table |
| q8_1 staging | `quantize_q8_1.comp`, `block_q8_1_x4_packed128` | 36 words per 128 activations: 4 words of `(d, s)` f16 pairs (one pair per 32 values) + 32 int8 words |
| int8 cooperative matrix | `mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl` | int8 A staged in shared as `uint32_t buf_a_qs[BM*QPITCH]`, B is q8_1, `coopMatMulAdd` to int32, epilogue multiplies each 32-value group by `scale_a * scale_b` |
| device | `ADRENO.md`, `STRATA_VK_COOPMAT_LOG=1` | the only int8 shape is **64x64x32**; there is no f32-accumulate f16 matrix and no bf16 |

The existing int8 cm1 shader is written for AMD's 16-wide fragments: `TM/TN/TK` default to 16/16/16 and the
accumulator element mapping (`cm_elem_row`) is the RDNA 16x16x16 order.  With this device's only int8 shape
(64x64x32) that mapping is wrong, and the int8 tile configs the fork builds in the non-coopmat2 branch put `WN=32`
against `TN=64`, so `cms_per_col = WN/TN` truncates to zero.  Enabling the gate as it stands would not produce a
working 64-wide kernel.

## 2. The layout an int8-level path would need

* **A (weights)**: one int8 byte per weight, expanded from the packed code at tile-staging time.  CSQ8 is 3-bit
  codes LSB-first in little-endian 32-bit words (48 words per 512 weights); CSQ4 is 2-bit (32 words).  A 64x32
  int8 fragment is loaded from a shared row-major tile with the cm1 pitch `QPITCH = BK_STEP*(BK/4)+4` words.
* **Level table**: per type, 8 (CSQ8) or 4 (CSQ4) int8 levels, integral, `gcd(levels) = 1`, `|level| <= 127`.  The
  level quantum `q` is folded into the block scale: `weight = level * (block_scale * q)`.
* **Per-block scale**: the existing f32 `[K/512, M]` plane, unchanged.  A 512-weight block shares it.
* **B (activations)**: the existing q8_1 packed128 layout: one f16 `d` per 32 values, one int8 per value.  The
  probe reproduces ggml's staging exactly (`d = amax/127` rounded to f16, `q = round(x/d)`).
* **MMA**: `coopmat<int8_t, subgroup, 64, 32, A> x coopmat<int8_t, subgroup, 32, 64, B> -> coopmat<int32_t,
  subgroup, 64, 64, C>`; K step 32.
* **Epilogue**: `acc_f32[r][c] += float(C[r][c]) * (block_scale[r, b] * q) * float(act_d[c, g])`, f32 accumulate,
  then `D[col*stride_d + row] = acc_f32` (D is f32, column-major, as the existing matmul contract).

The cost is in the epilogue, not the MMA.  The activation scale changes every **32** values, so C has to leave the
matrix core every 32 K; the portable form of that read is a 64x64 int32 store to shared (16 KiB) plus a read back per
32-weight group.  A scalar dp4a kernel applies the same per-32 scale in registers and never materialises C.  This is
the structural reason the earlier int8 cooperative measurement was slower than dp4a, and it is not removed by a
better tile or a better q8_1 pack.

The one variant that changes the cost is a **wider activation scale**.  With one q8_1 scale per 512-value block, the
int32 C stays in the cooperative matrix for all 16 K-groups of a block and is read once per 512 weights instead of
16 times.  The probe measured the quality cost (section 3): the end-to-end nmse goes from 5.5e-5 to 9.0e-5 on the
dense block and from 3.2e-5 to 6.4e-5 on the expert block, and the activation term alone grows 1.9x on Gaussian rows
and 5.7x on heavy tails.  That is the only form in which the per-32 readback disappears; it is a change to the
activation quantisation contract, not a free optimisation.

## 3. Probe numbers (CPU, real Hy4 pack)

`port/tools/h21-i8-probe.py` reads the four codebooks and real code blocks from the pack and runs the arithmetic
above in float64.  Pack `Hy4-flash-Uncensored-Compact-00001-of-00002.gguf`, 2026-12-02:

| item | result |
| --- | --- |
| CSQ8 f32 table | `[-2.6749678, -1.6663911, -0.9345680, -0.3000565, 0.3090295, 0.9419363, 1.6768889, 2.6878531]` |
| CSQ8 int8 fit | `[-126, -79, -44, -14, 15, 44, 79, 127]`, q=0.0211956711, gcd 1, 8 distinct levels |
| CSQ8 level error | max abs 0.009327 (2.88% of that level), codebook nmse **1.31e-5**, cos 0.9999935 |
| CSQ4 f32 table | `[-1.8092612, -0.4454212, 0.6450114, 1.9413474]` |
| CSQ4 int8 fit | `[-118, -29, 42, 127]`, q=0.0153117653, gcd 1 |
| CSQ4 level error | max abs 0.003247 (0.31%), codebook nmse **2.90e-6**, cos 0.9999985 |
| q8_1 per-32 (Gaussian) | nmse 2.89e-5, cos 0.9999855 |
| q8_1 per-32 (t3 heavy tail) | nmse 6.89e-5, cos 0.9999655 |
| q8_1 per-512 (Gaussian) | nmse 5.42e-5, cos 0.9999729 |
| q8_1 per-512 (t3 heavy tail) | nmse 3.93e-4, cos 0.9998035 |
| real CSQ8 dense block, level-only GEMM | k=3072, m=64, n=64: nmse 2.77e-5, cos 0.9999862 |
| real CSQ8 dense block, levels + per-32 q8_1 | nmse **5.48e-5**, cos **0.9999727** |
| real CSQ8 dense block, levels + per-512 q8_1 | nmse 8.96e-5, cos 0.9999552 |
| real CSQ4 expert block, levels + per-32 q8_1 | k=1536, m=16, n=64: nmse **3.19e-5**, cos **0.9999841** |
| real CSQ4 expert block, levels + per-512 q8_1 | nmse 6.43e-5, cos 0.9999678 |
| VQ4_128, one table-wide quantum | codebook nmse 2.70e-5, cos 0.9999865, per-code-exact **false** |
| VQ4_64, one table-wide quantum | codebook nmse 2.42e-5, cos 0.9999879, per-code-exact **false** |

Interpretation:

* The current CSQ tables are **not integral**: an int8 level table is a lossy re-expression of the table this pack
  carries.  P0.5 would fit the levels from BF16 and fold the scale into the block scales, so the numbers above are
  the conversion penalty of *this* table, not a bound on the P0.5 pack.  They are still the right size to judge
  the kernel: 1.3e-5 codebook nmse, and 5.5e-5 end-to-end for CSQ8.
* The fitted table is in the form the kernel needs: integral, gcd 1, in range, and `level * (block_scale * q)`
  reproduces the f32 weight to the stated error.
* The activation side is the larger term for CSQ4 (3.19e-5 total, 3.4e-6 from the levels).
* The per-512 activation scale, which is what removes the readback, costs 1.6x the end-to-end nmse on the dense
  block (8.96e-5 against 5.48e-5) and 2.0x on the expert block (6.43e-5 against 3.19e-5); cos stays above
  0.99995.  That is the quality price of the only epilogue that can keep the int32 accumulator in the matrix core.

## 4. VQ: no int8-level form without a format change

The VQ codebooks are not level tables.  They are 128 (VQ4_128) or 64 (VQ4_64) vec4 entries of arbitrary f32, one
per 4 weights; the block scale is one f32 per 512 weights.  There is no integer grid: the smallest |entry| in the two
tables is 1.87e-4 and 9.51e-3, and no common quantum reproduces the tables exactly.  A single table-wide
quantum is a lossy codebook rewrite (nmse 2.7e-5 / 2.4e-5 above), not a representation, and each code would need
its own scale to be exact.  A per-code scale is a new plane in the codebook format, and it cannot be folded into
this epilogue: eight different codes share one int32 dot in each 32-weight group, so `sum(q_code * level * act)`
is not `q * sum(level * act)` for a single q.  The loader's own invariant makes the same point: `int8_codebook()`
in `vk-quant-plan.cpp` accepts only 4 or 8 levels and rejects every other size.

So the CSQ part is the only part that can be implemented without a VQ format change and a new VQ fitter.  This page
does not add a single-quantum VQ conversion; that would be the workaround the task excludes.

## 5. Why no kernel was added (the route is closed)

The prior measurements on this device already answer the question the kernel would ask:

* kernel level, same round, q4_0/q8_0: int8 cooperative matrix **512 / 581 / 575 GFLOP/s** against dp4a
  **902 / 1144 / 1142 GFLOP/s** (`PERFORMANCE-LOG.md`, "Tried and ruled out"), i.e. about **0.5x** dp4a;
* model level, 27B pp512: int8 cooperative **83.3 tok/s** against dp4a **152.6** and f16-accumulate cooperative
  **175.4** (same section), about **0.55x** and **0.47x**;
* an earlier Qualcomm pp1024 experiment on the experimental build measured **30.08 tok/s** against **95.81**
  default (about **3.2x slower**, `PERFORMANCE-LOG.md` §5.5.182); the switch was later recorded as a no-op because
  the pipeline is not created in the current tree (§4.1).

The per-shape projection from the kernel-level rates (not a new measurement):

| shape | FLOPs | scalar dp4a at the measured rate | int8 coop at 0.51-0.57x | projected |
| --- | --- | --- | --- | --- |
| dense Hy4 `blk.0.attn_q_a.weight` k=3072 m=1024 n=512 | 3.22e9 | 2.8 ms at 1144 GFLOP/s | 5.0-5.5 ms | **-43% to -49%** vs dp4a |
| expert Hy4 `blk.1.ffn_gate_exps_hot.weight` k=1536 m=1536, 16 slots x 512 tokens | 3.87e10 | 42.9 ms at 902 GFLOP/s | 75-85 ms | **-43% to -49%** vs dp4a |

Those are projections from another kernel's measured rate, labelled as such; the per-shape probe was not run.  The
current CSQ prefill does not use dp4a at all: it takes `matmul_hy4c_2dtile` (f32 codebook, f32 activation) and the
expert path takes `matmul_hy4c_id`/`mul_mat_vec_hy4c_id`, so the real model baseline is not in this table either.  No
scalar int8-LUT dp4a kernel exists either: that engine-side row was dropped before implementation.

Adding a 64-wide int8 kernel that the device's history says is 2-3x slower than the incumbent would be a probe with
a known answer, so the route is closed.  The only variant that changes the cost is a **per-512 (or per-128) activation
scale**, which removes the per-32 int32 readback; section 3 says it costs 1.6-2.0x the end-to-end nmse (and 1.9-5.7x
the activation term alone).  That trade would have to be accepted before a kernel were worth writing, and this branch
does not queue it.

## 6. What a reopened attempt would build (not planned)

Nothing in this section is queued; it is kept so a future reopening starts from the same contract instead of
rediscovering it.

1. If the wider activation scale is accepted, write one 64x64x32 shader: int8 levels staged in shared from the
   packed codes, q8_1 B with one `d` per 512 (or 128), int32 C accumulated across the whole scale block, one
   `coopMatStore` to a 16 KiB shared stage, then the f32 scale epilogue.  `BM=BN=64`, `BK_STEP=2` keeps A+B+C
   inside 32 KiB.
2. Probe it with the two recorded shapes:
   `mm-probe -b Vulkan0 -t q8_0 -m 1024 -n 512 -k 3072` for dense and
   `mm-probe -b Vulkan0 -t q8_0 -m 1536 -n 512 -k 1536 --n-as 160 --n-used 16` for the expert stack; q8_0's A
   bytes are the expanded int8 levels (it carries one f16 scale per 32 where the CSQ block has one f32 per 512, so
   the timing is the same GEMM plus q8_0 staging, not the CSQ epilogue).
3. Quality gate: `test-backend-ops -o MUL_MAT` and `-o MUL_MAT_ID` in the precision mode being claimed, plus the
   level-conversion nmse from this tool on the pack that P0.5 produces; do not quote a model token from a probe.

## 7. Files

* `port/tools/h21-i8-probe.py` - the numeric probe on this page (kept as the closure evidence).
* `port/tools/hy4-codebook-stats.py` - the four pack codebooks, integrality and quantum.
* no shader or host gate was added, and none is planned.
