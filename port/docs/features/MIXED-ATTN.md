# Mixed attention: CPU layers on the original flash kernel, Vulkan layers on the tiled analogue

*Status: **built and measured on 2026-12-01.** The mixed path runs, keeps the q4 canonical token at every share, and
does not show a reproducible speedup over the same-placement control; one split run collapsed and is recorded as such.
Keep the path (it is the only correct routing for a CPU layer with the block-quantised cache), prune nothing (§7).*

H13 asks for the smallest correct way to give whole attention layers to the CPU while the rest of the graph stays on
Vulkan, with the production Q4_0 KV cache. This page records the contracts that decide the shape of the change, the
change itself, and what the measurement has to show before anything is pruned.

## 1. Why the obvious switches do not work

`--cpu-moe` / `--n-cpu-moe` move expert tensors only; they never change which device owns a block or its attention
(`port/docs/features/EXPERT-CACHE.md`, `port/engine/vk-engine-load.cpp`: the override patterns name `*_exps*`). The
layer split is `--split-cpu` (`--tensor-split` with the CPU as the second device builds the same list): it appends the
CPU backend to the model's device list and hands it a share of the blocks (`port/engine/vk-engine-load.cpp`,
`plan_devices`). That is the only existing mechanism that moves a whole attention layer, and it moves the layer's KV
cache with it.

## 2. The contracts, checked against this tree

### 2.1 `llama_context_params.flash_attn_type` is context-global

`cparams.flash_attn` is one bool for the whole context (`src/llama-context.cpp`, `llama_context` constructor). Three
graph decisions read it, and all three conflict with a mixed graph:

| decision | with `flash_attn = false` (production) | with `flash_attn = true` |
| --- | --- | --- |
| KQ mask type (`build_attn_inp_kq_mask`) | f32 | f16 |
| DSA decode gather (`src/llama-graph.cpp`, `build_attn` DSA overload) | selected: one token attends only the top-k cells | disabled: every layer scans the full cache |
| KV cache `v_trans` (`src/llama-model.cpp`, memory creation) | transposed V view | FA layout |

(The hy4 caches are K-only — `V (f16): 0.00 MiB` in the cache log — so `v_trans` does not change their tensors; for a
pack with a stored V it would.)

`attn_tiled` requires an f32 mask (its graph guard asserts `kq_mask->type == GGML_TYPE_F32`, and the shader reads
floats). The CPU flash kernel reads the mask as `ggml_fp16_t` unconditionally (`ggml/src/ggml-cpu/ops.cpp`,
`ggml_compute_forward_flash_attn_ext_f16_one_chunk`: `const ggml_fp16_t * mp = ...`). So no single value of the global
flag gives each side the mask it needs. Turning it on would also switch the DSA decode path back to full-cache scans,
which is the production path's largest win at long context.

**Decision:** keep `flash_attn = false` for the graph and select flash per layer in `build_attn_mha`; the CPU layer
narrows its own f32 mask to f16 with one `ggml_cast` (the mask holds 0 and -inf only, both exact in f16).

### 2.2 Per-device `supports_op` is already the arbiter

After the 2026-12-01 prune, Vulkan reports `FLASH_ATTN_EXT` unsupported and CPU supports it
(`test-backend-ops -b CPU -o FLASH_ATTN_EXT` is 6003/6003). The graph can therefore choose by layer device without
consulting the backend: `model.dev_layer(il)` is the CPU device for a block the split assigned to the CPU. The
scheduler then places the node on the CPU backend because its neighbours (the layer's projections and the mask chain)
are CPU nodes; `FLASH_ATTN_EXT` is excluded from the usual "backend of the weights" rule, so it inherits the
surrounding split. The node is deliberately **not** pinned to `llama_context`'s `backend_cpu`: that is a second CPU
backend instance appended after the model's own devices (§5), and pinning to it would copy between two host backends.

### 2.3 The KV cache is already per layer

`llama_kv_cache` creates each layer's K/V tensors in `ggml_backend_dev_buffer_type(model.dev_layer(il))` when
`offload_kqv` is set (`src/llama-kv-cache.cpp`). With `--split-cpu` the MLA, indexer and SWA caches therefore allocate
one buffer per backend and no mirror is needed. For `hy_v4_flash` the V tensor is not stored at all: every attention
path passes a view of the first `n_embd_v` values of the K row (`src/models/hy-v4.cpp`, `Vcur = kv_cmpr`), so the cache
layout the tiled op reads is also the layout the CPU flash kernel reads — `[dv, 1, n_kv]` after the graph's permute,
with V as a 512-wide view of the quantised K row.

### 2.4 DSA mask, top-k and SWA on the CPU

The DSA inputs, the fused top-k mask and the SWA mask are per-cache host tensors; the mask chain
(`ggml_fill` → `ggml_set_rows` → `ggml_add`, or the fused `ggml_top_k_mask`) and the indexer
(`ggml_lightning_indexer`, `ggml_top_k`) are built per layer, so a CPU block's chain is assigned to the CPU. The CPU
backend implements all of them, including quantised K reads:

| op | CPU support |
| --- | --- |
| `LIGHTNING_INDEXER` | `ggml/src/ggml-cpu/ops.cpp`: mask must be f16 (the graph always builds the indexer mask f16), K dequantised through `to_float` (q8_0 covered) |
| `TOP_K` | f32 scores, i32 indices |
| `TOP_K_MASK` | f16 and f32 masks (`ggml_compute_forward_top_k_mask`) |
| `GET_ROWS` (DSA decode gather) | quantised source rows dequantised to f32 |
| `SET_ROWS` (cache store) | quantised destination through `from_float` (q8_0, q5_1 covered) |

The decode gather path stays selected because `cparams.flash_attn` is false, so a full-attention CPU layer's decode
flash call is over the top-k cells, not the full cache. The SWA layers have no gather and keep reading their windowed
cache through the f32 mask, as before.

### 2.5 Sinks and bias

`hy_v4_flash` passes attention sinks on every layer and no bias (`src/models/hy-v4.cpp`,
`build_attn(..., layer.attn_sinks, layer.wv_b, ...)`). The CPU flash kernel applies sinks per head
(`ggml_compute_forward_flash_attn_ext_one_chunk`, the `sinks` correction). A dense bias would still take the dense path
(unchanged); indexed bias stays on the flash path in both cases.

## 3. The change

One file: `port/llama-overlay-vanilla/src/llama-graph.cpp`, `llm_graph_context::build_attn_mha`.

1. Derive `layer_on_cpu` from `model.dev_layer(il)` and `cpu_flash_attn` from `layer_on_cpu &&
   !cparams.flash_attn && model.arch == LLM_ARCH_HY_V4_FLASH && llama_kv_nonflash_q4()` (the existing marker the engine
   sets only for the gated hy_v4_flash block-quantised path).
2. `use_flash_attn = (cparams.flash_attn || cpu_flash_attn) && (!bias || bias_idxs)`. The block-quantised branch is
   skipped for a CPU layer because `cpu_flash_attn` makes `use_flash_attn` true; a Vulkan layer still takes the tiled
   branch, unchanged.
3. In the flash branch, cast the f32 mask to f16 for the CPU layer and emit one warning line naming the first such
   layer. No other behaviour changes: `n_kv_max`, sinks, `v_mla`, the gather path and the tiled op are untouched.

Why the condition is safe: `--split-cpu` alone does not trigger it (a f16 cache leaves `llama_kv_nonflash_q4()` false
and the layer keeps the dense path as before), and a Vulkan layer can never satisfy `layer_on_cpu`. The engine still
refuses `--flash-attn on` on Vulkan.

## 4. What is *not* changed

- Vulkan layers: the same `ggml_attn_tiled` node with the same q4_0/q5_1/q8_0 cache; the change does not touch it.
- The cache types: `mla:q8_0,lid:q8_0,swa:q5_1` under `--kv q4_0` stay what the engine commits.
- The DSA indexer, the fused top-k mask resolution, SWA sizing and expert placement are untouched.
- No new user-facing flag and no new environment switch. `--split-cpu` + `--kv q4_0` is the whole interface.

## 5. Risks and open items

- **Two CPU backends.** `llama_context` initialises one backend per model device and then appends `backend_cpu`
  unconditionally (`src/llama-context.cpp`). With the CPU device in the model list there are two CPU backend instances;
  the scheduler treats the model's one (not the last backend) as a higher-priority backend and expands it into
  weightless neighbours. It is the existing `--split-cpu` behaviour, not new, but it is why this change does not pin
  the flash node, and it can drag boundary norms onto the CPU.
- **The output head follows the last share.** The engine appends the CPU last, so the output layer lands on the CPU
  with a CPU share > 0. At one-token decode this is one matmul; at prefill it is the full vocabulary projection on the
  CPU. The A/B must keep this in mind: it is part of the split's cost, not of CPU attention.
- **Expert tiers ignore the layer device.** The H7 overrides match expert tensor names, not layers, so with the auto
  placement a CPU layer's hot/warm experts stay in device buffers and its MoE ops copy across the boundary. The
  measurement uses `--expert-placement host` to keep the comparison about attention; a run with the auto placement is
  recorded separately.
- **Mask cast cost.** One f32→f16 cast per CPU layer, sized `n_kv x n_tokens`. It is negligible at decode (one row)
  and proportional to the prompt chunk at prefill.
- **MTP.** `STRATA_VK_KV_NONFLASH_Q4` is process-wide, and the MTP draft context forces flash off; if its single layer
  falls on a CPU device it would take this path with an f16 cache. MTP is off by default and not part of this matrix.

## 6. Measurement matrix (to run when a build slot is granted)

Binary: `build/bin/strata-vk.exe`, pack `Hy4-Flash-Compact-00001-of-00002.gguf`, prompt `--tokens 9707 --n 1`,
context 262144, greedy. Reference baseline token at 262144/q4 is **15176** (`build/prune-final-canonical.txt`) and at
1024/f16 **15548** (`build/prune-canonical.txt`); the 100×9707 run is **71597**. CPU FA has never been run in a split,
so the token must be recorded whatever it is.

The pack marks 12 of the 42 trunk blocks as full attention and 30 as SWA (`hy_v4_flash.attention.sliding_window_pattern`;
the caches confirm it: 12 MLA + 30 SWA layers). The split divides 44 units — the 42 trunk blocks, the nextn block and
the head — so a share names the tail blocks above. The nextn block is loaded but not graphed while MTP is off, so it
only costs the CPU buffer for its weights at these shares.

| # | run | command tail | what it decides |
| --- | --- | --- | --- |
| 1 | q4 control | `--gpu vulkan --max-context 262144 --kv q4_0 --expert-placement host` | token + prompt ms + decode tok/s with every layer on Vulkan |
| 2 | q4 split 0.10 | row 1 + `--split-cpu 0.10` | 4 of 44 units on the CPU: trunk blocks 40 (SWA) and 41 (full MLA), the nextn block and the head; does the mixed path run and what is the token |
| 3 | q4 split 0.15 | row 1 + `--split-cpu 0.15` | 6 units: blocks 38-40 (SWA) and 41 (full), the nextn block and the head; the candidate production share |
| 4 | q4 split 0.30 | row 1 + `--split-cpu 0.30` | 13 units: blocks 31-41, i.e. 9 SWA and 3 full layers, plus the nextn block and the head; where the crossing cost starts to dominate |
| 5 | q4 split 0.15, auto tiers | row 3 without `--expert-placement host` | the interaction with H7's device-resident hot/warm experts |
| 6 | f16 split control | `--max-context 1024 --kv f16 --expert-placement host` with and without `--split-cpu 0.15` | the split's cost without mixed attention (CPU layers take the dense path); separates boundary cost from CPU FA |
| 7 | decode | row 1/3 + `--bench-tg 16` | paired decode tok/s and prompt ms, two runs each (run-to-run spread 4% decode, 12-16% prefill) |

### Measured, 2026-12-01, this machine

Built from this tree with the patch (the build also carries the other uncommitted conv/vision changes); the run log names
are `build/h13-*.out`. `--tokens 9707 --n 1`, 262144 unless stated, greedy. `--expert-placement host` on both sides of a
pair so the comparison is about the split, not the expert tier placement.

| run | token | prompt (ms, single-token run) | decode (`--bench-tg 16`, tok/s) |
| --- | ---: | ---: | --- |
| q4 control (all layers Vulkan, host experts) | **15176** | 2054 / 2301 | 0.76, 1.02, 0.96, 0.88, 1.26, 1.48, **1.45** |
| q4 `--split-cpu 0.10` (blocks 40-41) | **15176** | 935 | not run |
| q4 `--split-cpu 0.15` (blocks 38-41) | **15176** | 1006 | 0.85, 1.14, 1.46, 1.47, 0.19, 0.01, **1.51** |
| q4 `--split-cpu 0.30` (blocks 31-41) | **15176** | 1130 | not run |
| q4 `--split-cpu 0.15`, auto expert tiers | **15176** | 1620 | not run (process wall 76 s vs 25-30 s host) |
| q4 auto placement, no split (production) | **15176** | 1887 (under lint load) | 0.57 (under lint load) |
| 1024/f16 control | **15548** | 1883 | not run |
| 1024/f16 `--split-cpu 0.15` | 87754 | 1223 | not run |

The mixed path fired: `build_attn_mha: layer 40/38/31 is on the CPU backend with a block-quantised cache: running the
CPU flash kernel` for the three shares, matching the expected block numbers, and the split logs 15% of the blocks on the
CPU. No assert, no fallback, no crash.

What the numbers say, and what they do not:

- **Token: preserved.** 15176 at every q4 share, including with the auto expert tiers. The f16 split's 87754 is the
  pre-existing `--split-cpu` text change through the dense CPU path (not the mixed path), and is why the split stays
  opt-in.
- **Decode: parity, not a win.** The last clean back-to-back pair (14:12-14:14) is control **1.45** vs split **1.51**
  tok/s and 678 vs 660 ms prompt; the whole session's samples scatter from 0.76 to 1.48 tok/s for the *same* control
  configuration. Run order matters more than the split: the first run of a batch pays for the pack's page cache, so
  every earlier "split faster" pair was also the second run. The honest reading is no measurable decode win.
- **One split run collapsed**: 16 tokens in 1624 s (0.01 tok/s, 267 s CPU, prompt 4295 ms) and its neighbour 0.19 tok/s,
  while the control paired with them ran 1.26-1.48 tok/s. Cause not identified (I/O/page-cache vs external load); it is
  recorded, not explained, and it is the reason the split must not be offered as a performance option on this evidence.
- **TTFT**: the split's prompt is 0.94-1.13 s on the canonical runs, the same range as the recorded production
  baseline (0.96 s, `PERFORMANCE.md`); the host-placement control's 2.05-2.30 s is the host-expert cost, not an
  attention cost. Twice the prefill time is not claimed as a split win either.
- **Auto expert tiers + split is clearly worse** (76 s process wall, 1620 ms prompt): the H7 overrides keep a CPU
  layer's hot/warm experts in device buffers, so its MoE copies across the boundary. `--expert-placement host` is the
  supported pairing.

The matrix's repeat counts are too small to put a number on the split's effect, and the machine's spread is larger than
the effect. A quiet-machine ABBA (control/split/split/control, pack pre-warmed, no other load) is the measurement that
would settle it; it was not available in this slot.

Per-layer time, if the whole-run split is ambiguous: the exact comparison is the same case run through both kernels —
`port/probe/attn-tiled-probe.cpp` already times the tiled op at the model shapes (`long16`: 2048 cells, 16 tokens,
576/512, sinks) and could gain a CPU `FLASH_ATTN_EXT` timing mode over the same host tensors; `test-backend-ops perf -o
FLASH_ATTN_EXT -b CPU` gives CPU FA times, but only at the harness's own shapes, not the pack's 576/512. Do not use
`STRATA_VK_EVAL` deltas for throughput: the per-node readback synchronises, so it is a correctness oracle, not a timer.

Gates after the build: `python port/tools/check-overlay.py`, `check-fork-features.py`,
`node port/tests/serve_contract.mjs`, `check-encoding.py`, `audit-docs.py`, `test-backend-ops -b CPU -o FLASH_ATTN_EXT`
(6003/6003), then the canonical rows and the new token.

## 7. Pruning and the recommendation

**Keep the change; prune nothing.** The measurement did not produce a speed win to advertise, but it did produce the
correct routing for `--split-cpu` with the production cache, the canonical token at every share, and no dead path: the
tiled op and the CPU flash kernel are both selected per layer and both are exercised by the same run.

Paths that stay, for the record:

- `attn_tiled` (Vulkan) and the CPU flash kernel are both selected per layer and both are needed.
- The block-quantised branch's "not on the CPU" assert stays as a guard: a CPU layer reaches it only if a dense bias
  ever makes `cpu_flash_attn` and `use_flash_attn` disagree, which is a graph bug, not a dead path.
- The generic `STRATA_DSA_TILED_ATTN` f16 path stays: it is still reachable for f16 caches and is what the probe
  target exercises.
- Re-adding a Vulkan flash path is not a pruning question: the kernel is driver-blocked (KNOWN-ISSUES), and the prune
  is recorded in UPSTREAM-PATCHES.

If the split proves slower *and* the token changes, the honest outcome is the recorded negative result in
`PERFORMANCE.md`/`HYBRID.md` and keeping the change behind `--split-cpu`, not deleting either attention kernel.
