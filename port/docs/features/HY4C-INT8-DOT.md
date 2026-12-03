# Hy4c integer dot (CSQ/VQ, CPU prototype)

*Status: prototype, opt-in.  The default CPU traits are unchanged; the gate exists so the path can be measured
against the Vulkan DP4A probe before it becomes the default.*

## What it adds

The Vulkan backend already has an integer probe for the uniform-codebook scalar types
(`HY4C_DP4A` in `mul_mat_vec_hy4c.comp`).  The CPU side had only a float-activation dot, which meant host-resident
experts could not use the cheap int8 path.  This change adds four `vec_dot` functions and a runtime trait swap:

| type | function | activation |
| --- | --- | --- |
| CSQ8 | `ggml_vec_dot_csq8_q8_1` | `block_q8_1` |
| CSQ4 | `ggml_vec_dot_csq4_q8_1` | `block_q8_1` |
| VQ4_128 | `ggml_vec_dot_vq4_128_q8_1` | `block_q8_1` |
| VQ4_64 | `ggml_vec_dot_vq4_64_q8_1` | `block_q8_1` |

`STRATA_HY4C_INT8_DOT=1` swaps the four CPU type traits from the f32 dot to these functions in `ggml_cpu_init()`.
Unset (the default) leaves the existing path untouched.

## Arithmetic

A 32-value group's inner product is int32; the scales are applied afterwards in float.

- **CSQ8/CSQ4** use the affine identity of the Vulkan probe:
  `x_scale * (a * y.s + (b - a) * y.d * Σ(code[j] * q[j]))`, with `a = cb[0]`, `b = cb[1]`.
  This is exact for an affine codebook; a fitted non-affine codebook is an approximation.
- **VQ4** uses an int8 table derived by normalising the float table's maximum absolute entry to 127:
  `x_scale * y.d * codebook_scale * Σ(level[code][k] * q[k])`.
- `ggml_hy4c_set_int_codebooks()` overrides either table and its scale for tests or a future loader that carries
  integer codebooks directly.

## Test

`build\bin\csq-int-dot-probe.exe --int8-dot` (CPU MUL_MAT through the gate, k=1024, m=4, n=2):

```
[matmul] csq8    max rel=3.036e-02 norm rel=5.607e-04 max abs=5.811e-04  (f32 ref rel=1.538e+01)  PASS
[matmul] csq4    max rel=1.912e-02 norm rel=1.680e-03 max abs=6.973e-04  (f32 ref rel=9.908e-02)  PASS
[matmul] vq4_128 max rel=4.041e-07 norm rel=9.714e-08 max abs=2.304e-07  (f32 ref rel=1.027e-02)  PASS
[matmul] vq4_64  max rel=1.914e-07 norm rel=1.080e-07 max abs=3.157e-07  (f32 ref rel=9.382e-03)  PASS
result: PASS (0 failures)
```

The scalar `max rel` is a near-zero element; the normwise error and the absolute error are the meaningful gates
(5.6e-4 / 5.8e-4 for CSQ8).  The direct tests (no graph) pass at 2.4e-4 for CSQ8 and 5.3e-4 for CSQ4, and at 1e-8
for the two VQ types.  The VQ rows matching the Q8_1 reference to 1e-7 while differing from the f32-activation
reference by ~1e-2 are the evidence that the integer activation path is live.

## Limits

- Gate is opt-in and runtime; no default change until the path is measured on a model.
- Scalar CSQ is exact only for an affine codebook.  Real CSQ codebooks that are not affine require an explicit
  integer table in the pack (the setter is ready) or the float path stays authoritative.
- No performance was measured here; this is a correctness/compilation prototype.
