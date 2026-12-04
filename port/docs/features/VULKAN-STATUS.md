# The Vulkan backend, per model family

This page says one thing once, so later reports can quote it instead of re-deriving it: for each model family this
branch runs, which parts of the Vulkan backend are present, and what is missing. It describes the tree after the
Hy4 inline-scale types were removed; the codes-only `_B` types are the only Hy4 block types left.

## How support is graded on this page

The backend decides per operation. If no pipeline exists for a weight type, the operation is not refused - it is placed
on the CPU instead, and the transfer is paid. So "no support" here means "silently runs on the CPU", not "fails".

| level | meaning |
|---|---|
| **L0** | no pipeline for the type. Every matmul on it runs on the CPU. |
| **L1** | a dequantise plus a generic mat-vec (`mul_mat_vec` through a `dequant_<type>` shader). |
| **L2** | a quantised integer-dot matmul (`matmul_<type>_q8_1`), including the subgroup variant and the per-expert `mul_mat_id` variants. This is the fast path. |

The type whitelist is in `ggml-vulkan.cpp`: `non_lut_quant_types`, the LUT family and the trellis family. A type that is
in none of those lists has no pipeline.

## Qwen3.8-Flash-Next, Q2_0 weights

**L2.** Complete.

- `dequant_q2_0` shader present.
- `mul_mat_vec` pipelines for Q2_0 in the f32, f16 and q8_1 variants.
- `mul_mat_vec_id` pipelines for Q2_0, so the per-expert path is covered.
- Quantised matmul pipelines `matmul_q2_0_q8_1`, plus `matmul_id_subgroup_q2_0_q8_1` and `matmul_id_q2_0_q8_1`.

There is no `mul_mat_vec_q2_0.comp` file, and none is needed: the pipeline is built from the dequant shader plus the
generic mat-vec, and the integer-dot path is the one that matters for speed.

## Ternary Bonsai 2.5, PTQ1_0 weights

**L2.** The `matmul_ptq1_0_q8_1`, `matmul_id_ptq1_0_q8_1` and `matmul_id_subgroup_ptq1_0_q8_1` pipelines were
added on top of the existing dequant and `mul_mat_vec` paths. The dot expands the five-trit bytes in the MMQ shader;
the 128-value block is split into the four 32-value segments the MMQ loop consumes, which is where the first version
was wrong (the n=9 and m=1 cases caught it).

Measured on this machine:

| run | result |
| --- | --- |
| `test-backend-ops -o MUL_MAT -b Vulkan0 -p ptq1_0` | 12/12 passed |
| `test-backend-ops -o MUL_MAT_ID -b Vulkan0 -p ptq1_0` | 1/1 passed |
| `strata-vk --native Ternary-Bonsai-25-PTQ1_0.gguf --tokens 9707 --n 1 --max-context 1024 --kv f16` | exit 0, token `6253` |

## Qwen3.6-35B-A3B, Q4_0 weights (historical; qwen35moe removed)

This section is kept as the measurement record of a pack this build no longer loads; Qwen4-35B-A3B has not been measured here.

**L2.** Q4_0 is in `non_lut_quant_types` and has the quantised matmul and per-expert pipelines. The 35A3 pack loads and
decodes on the Vulkan device; see the measurement section below for the exact run.

## Edge0, Q3_K and the dense layers

**L2 for the standard types.** Q3_K has `mul_mat_vec_q3_k` and is in the quantised matmul list. Q4_0 and Q8_0 are both
in `non_lut_quant_types` and both have quantised matmul pipelines.

**The latent block is wired for Q3_K + IQ4_NL.** `GGML_OP_LATENT_MOE` has the staged Vulkan kernel
(`latent_moe_f32q8.comp`), and `supports_op` accepts both the typed form (F32 gate/up/down, Q8_0 D/U) and the blob form
(`q3k_at` for Q3_K gate/up and `iq4nl_at` for IQ4_NL down, with the scale/row geometry in the push constants). It is
not measured here because the Edge0 pack is not on this machine, so the claim is read from the code and the shader.

**The PLE tensor type remains a pack-side decision.** The objective asks for the PLE tensors at Q4_0 quality through
affine and GSQ-RCO. If the pack writes them as Q4_0, they are L2 like the rest; if it writes a type of its own, they
are L0 until that type has a shader.

## Hy4c, the backbone block types and the Engram rows

**L2 for the four backbone types: the dense matmul, the decode matvec, the routed-expert `MUL_MAT_ID` and the 2D
prefill tile all run on Vulkan.**

The target deployment on this machine is one 262144-token context with a single q4_0 KV cache, and the Engram tables
streamed from SSD. That fixes the scope: L2 is wanted for the four backbone types (`CSQ8`, `CSQ4`, `VQ4_128`, `VQ4_64`),
which carry attention, the dense layers and the routed experts. The four Engram row types are not a Vulkan target in this
configuration; they stay on the host and are read from the SSD. The backbone types use the codebook buffer and the
per-tensor `<name>.weight.scale` plane that the CPU decoder already uses.

What exists:

- `dequant_hy4c.comp` (L1), `matmul_hy4c.comp` (direct dense matmul, now only the fallback) and
  `mul_mat_vec_hy4c.comp` (decode). The prefill matmuls all take `matmul_hy4c_2dtile.comp` (8x32 tile, any positive
  column count), so one column order covers every chunk size's Hy4c dot products. The
  matvec family follows `CSQ-VQ-SHADER-GUIDE.md`: parameter block binding 12,
  one workgroup per output row, 64-lane specialization, codebook in shared, one scale multiply per 512 weights, and a
  subgroup reduction. The matmul shader reads the packed `block_q8_1_x4_packed128` staging correctly, and the batched A
  base and scale row include the batch. An `HY4C_F32_B` variant of both kernels reads an f32 activation instead of
  staging it through q8_1; the graph prefers that variant.
- `mul_mat_vec_hy4c_id.comp` (routed experts): one workgroup per (output row, id slot, token), parameter block, ids in
  binding 5, shared codebook and one scale multiply per 512 weights. `ggml_vk_can_use_hy4c_matvec_id` gates it; it takes
  any positive number of activation rows (`slot % src1->ne[1]`), so every token count runs it, and only a shape it does
  not describe stays on the CPU. `ggml_vk_can_fuse` returns false for Hy4c `MUL_MAT_ID`, so the ADD_ID/MUL
  epilogue is a separate node rather than being silently dropped. The VQ types take
  `mul_mat_vec_hy4c_id_rows.comp`: ten output rows per 64-lane workgroup (two passes of five, 60 lanes busy per pass),
  codebook staged once per ten rows, the same per-lane fma chain and the same one-64-lane-`subgroupAdd`-per-row
  reduction, so every output is bit-identical to the one-row kernel (`UPSTREAM-PATCHES.md`, `STRATA_VK_HY4C_ID_ROWS=0`
  keeps the one-row kernel for an A/B).
- The routed experts are placed per tier on a hot/warm/cold pack. `--expert-placement auto` decides the set from a RAM
  budget **before the model loads** (the buffer overrides have to be ready by then): dense weights + the KV estimate from
  the header (layer count, KV heads, head dim, `--kv` element size) + a 0.5 GiB compute/runtime allowance, against the
  RAM available now less 1 GiB, and it logs the arithmetic. If all three tiers fit, all stay on the device; if only
  hot+warm fit, cold alone goes to host memory (the 262144 production case); otherwise hot stays on the device and
  warm/cold go to host memory. `device|host|tiered` force a placement (`tiered` is the old hot / warm+cold split, for
  A/B), and `--cpu-moe`/`--n-cpu-moe` still win. `tiered` on a pack with one stack per layer has no split to make, so it
  logs that fact and falls back to `auto`: a long context still gets the automatic host move instead of the device
  placement that flag used to force. A header without the KV geometry, or a platform without a RAM reading, falls back
  to the old 65536-token rule and says so. The move is the engine's buffer override, so each stack is read where it lives
  and no weight is copied twice. The upstream MoE cache is deliberately not used on these packs: its slot map is indexed
  by the global expert id of one stack, and on the 160-row hot stack it aborts at `llama-moe-cache.cpp:201`. A bounded
  per-tier cache is not implemented either: the cache keys one `n_expert`-wide slot map per layer group and
  `build_lookup` is handed the global router ids before the tier split, so a tier would need tier-local slot ids; a
  hot-only cache would also duplicate the hot stack under the tiered placement, where it is already on the device.
- The load-time buffer-type probe is told that a `<name>.scale` companion exists when the GGUF has one. The scale
  registry is used only for host-buffer tensors; device tensors carry a `ggml_hy4c_scale_info` record instead, because a
  device tensor's `data` is a buffer offset rather than a pointer and can collide across buffers.
- `ggml_vk_matmul` splits the row grid for the direct kernel. `output.weight` (M=120832) is dispatched as 65535 + 55297
  rows instead of failing the 65535-workgroup limit.

Evidence:

- `hy4c-probe` (CPU vs Vulkan0, deterministic codebook/codes/scale): all four types at batch 1 and 2 read nmse
  4.8e-13…6.9e-13 with 0 NaN; m=1 gives 1.2e-12; a real `blk.0.attn_q_a.weight` slice from the pack gives 1.15e-12.
- The model run `strata-vk --native Hy4-flash-Uncensored-Compact-00001-of-00002.gguf --gpu vulkan --tokens 9707 --n 1
  --max-context 1024 --kv f16` exits 0 with token **15548**; the trace shows 688
  `mul_mat_vec_hy4c_*` decode dispatches and 341 `matmul_hy4c_*` prefill dispatches. Its logits differ from the previous
  Vulkan reference by Pearson 0.999999869 / RMS 9.45e-4 / max 4.8e-3, consistent with f32 accumulation order. The
  CPU-backend run is not a usable reference for this pack: it diverges from both Vulkan runs (Pearson 0.846) before and
  after this change.
- A plain `--max-context 262144 --kv q4_0` run returns token **15176** on the production q4 map (KV 5518.0 MiB). At that
  context the default placement for this pack keeps hot+warm on the device and cold in host memory: the audit ledger is
  39.98 GiB total, under the 40.5 GiB target by 530.8 MiB, and the placement line is the budget arithmetic (42.21 GiB
  for all three tiers vs a 36.33 GiB budget, 32.08 GiB for hot+warm). The same binary with `--expert-placement tiered`
  keeps only hot on the device and returns the same 15176, and 1024/f16 keeps all three stacks on the device and returns
  **15548**. The engine caps the compute batch at 16 at 262144; this is a correctness/memory configuration, not a speed
  claim (the placement rows are in `TASKS.md` H3).
- A11's paired divergence runs (2026-12-02, binary `5A1B83C0...`, one process at a time, no plan or companion,
  `--tokens 9707 --n 1`): 1024/f16 returns **15548** and 1024/q4_0 **15176** (Pearson **0.379956512**, RMS 2.081536,
  max abs diff 10.134545, top-10 0/10); 262144/f16 returns **15548** and 262144/q4_0 **15176** (Pearson
  **0.379940089**, RMS 2.081601, max 10.135633, top-10 0/10). The 16-token greedy pair at 1024 differs at the first
  token (`15548,...` against `15176,...`). The KV from `--mem-audit`: f16 50.2 MiB at 1024 and 12864.0 MiB at 262144;
  the q4_0 map `mla:q8_0,lid:q8_0,swa:q5_1` is 21.4 and 5484.0 MiB. The four dumps are bit-identical to the recorded
  dumps, and the within-type context controls are Pearson 0.999999894 (f16) / 1.000000000 (q4), so the split is the KV
  type. This is a divergence measurement, not a quality pass: A8's gate still fails.
- Tier placement and cache bypass: 1024/f16 with the default placement, `--cpu-moe`, `--expert-placement tiered` and
  `--cpu-moe --moe-cache-mib 512` all return token 15548; the tiered paths mix device and host stacks in one graph and
  the cache configuration is switched off with a log line instead of aborting. 262144/q4_0 with explicit
  `--expert-placement tiered` keeps the hot stack on the device and returns 15176 as well. On a pack with one stack per
  layer (`Qwen3.6-35B-A3B-Q4_0`, 16.88 GiB of experts) explicit `tiered` logs the fallback: 65536/q4_0 moves all experts
  to host memory and returns token **13**, the same as the default placement, while 1024/f16 stays all-device and
  returns **13**.
- Expert `MUL_MAT_ID`: the trace shows 1107 `mul_mat_vec_hy4c_id_{csq4,vq4_128,vq4_64}` dispatches on the model run;
  all-CPU experts against the new kernel on the last three blocks gives Pearson 1.000000000, nmse 7.35e-13 and the same
  argmax 15548. With `--cpu-moe` the same run has zero ID dispatches and still token 15548.
- Prefill uses `matmul_hy4c_2dtile` (8 rows x 32 columns per workgroup, the decoded A slab reused by all 32 columns;
  the direct matmul stays as the fallback for a shape it rejects). Probe at m=1/17/64, n=8/32/33/40/128 and batch 2:
  nmse 1.1e-14...2.2e-13 with 0 NaN; m=524281, which takes two row windows through `row_base`, gives 9.4e-15. The
  model run returns token 15548 with 341 `matmul_hy4c_2dtile_csq8_f32` prefill dispatches, zero row-tile and zero
  direct prefill.

Still open:

- Engram rows remain host/SSD, read through the bounded direct-I/O ring (`--ple-io direct`: a 2 MiB page ring and a 32-read lookahead; `--ple-io ram` keeps the old buffered path).
- A per-tier MoE cache. The bypass above stays until the dispatch can hand a tier its own ids and a reuse measurement justifies the device memory.

The old inline-scale names (`CSQ8`, `CSQ4`, `VQ4_128`, `VQ4_64`) no longer exist in the tree.

## Flash attention

**Only the CPU kernel is carried; the Vulkan implementation is pruned.** On this Qualcomm driver the original kernel
cannot execute its K/V scan loop: the dispatch never retires and the next submit returns
`VK_ERROR_INITIALIZATION_FAILED` (`vk::Queue::submit: ErrorInitializationFailed`). The `flash_attn*` shaders and the
backend's FA pipelines, push constants, shader-metadata entries and host dispatch were removed on 2026-12-01, so
`supports_op` reports `FLASH_ATTN_EXT` unsupported for every Vulkan device, `--flash-attn on` is refused with one log
line, and the scheduler and `test-backend-ops` take the dense / tiled non-flash path. On the final pruned binary
`test-backend-ops -b Vulkan0 -o FLASH_ATTN_EXT` reports every case "not supported" (`0/0 tests passed`; that backend
exits 1 because no case ran, with no crash). The CPU flash kernel and its oracle are untouched
(`test-backend-ops -b CPU -o FLASH_ATTN_EXT` is 6003/6003 on b12870). Details and the investigation record are in
KNOWN-ISSUES; the pruned inventory is in UPSTREAM-PATCHES.

The Hy4 DSA path has a non-flash analogue for one-token decode: when the indexer returns fewer cells than the cache
holds, `llama-graph.cpp` gathers those top-k K/V rows and runs the ordinary attention over that small set, instead of
scoring every cached cell and masking all but top-k. This removes the quadratic scan for long-context decode without the
driver flash kernel; it does not change the short-context path, where every cached cell is already in the top-k set.
Prefill and multi-token batches keep the masked dense path, because their selected cells differ per query. At a
reduced top-k probe (top-k 64 over a 1024-cell cache) the gathered and masked-dense runs both returned token 15548; the
real long-context path has not been timed or compared at 2048+ top-k.

## Resident memory: the H3 ledger (2026-12-01)

`STRATA_VK_MEM_AUDIT=1` (or `--mem-audit`) prints a one-shot ledger at load and at the first token. It reports requested
and committed bytes by weight class and placement, the model buffer sizes, the KV cache (requested type and effective
type), attention rotation, scheduler compute, prealloc x/y/split_k/add_rms, sync staging, the parameter block, Hy4c
device scale planes, the q2_0 repack cache, import arena chunks/ranges/private imports, `CPU_Mapped` ranges, Engram
on-disk bytes, the companion, process RSS/private with OS peaks, and the Vulkan heap size/usage/budget. With the switch
unset nothing is collected or printed. The cap checks are audit targets, not limits the engine enforces; the driver and
the OS enforce memory.

Hy4-Flash-Compact, `--tokens 9707 --n 1`, one run per row. All rows return token 15548 except the 262144 q4_0 rows,
which return the production q4_0 baseline 15176.

| run | model buffers | KV | compute | runtime | total | RSS peak | private peak | VK heap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024/f16, default | 34565.8 | 50.5 | 800.5 | 1157.1 | 36576.4 (35.72 GiB) | 38128.4 | 40511.1 | 36683.4 |
| 262144/q4_0, default (hot+warm device, cold host) | 34574.5 | 5518.0 | 103.4 | 741.3 | 40941.2 (39.98 GiB) | 38836.5 | 34378.2 | 31042.6 |
| 262144/q4_0, `--expert-placement tiered` (before the q4 cache path: q4 refused, f16 KV) | 34582.2 | 12928.0 | 1877.5 | 395.5 | 49785.7 (48.62 GiB) | 40470.9 | 33183.8 | 30192.6 |
| 1024/f16, `--cpu-moe` | 34589.1 | 50.5 | 791.5 | 49.5 | 35483.1 (34.65 GiB) | 9652.8 | 6522.1 | 3948.0 |
| 1024/f16, `--cpu-moe --moe-cache-mib 512` | 34589.1 | 50.5 | 791.5 | 49.5 | 35483.1 (34.65 GiB) | 9653.6 | 6522.9 | 3948.0 |

All values are MiB, from the first-token snapshot except the peaks, which are the OS counters for the whole process. The
new 262144 default row is under the 40.5 GiB total target by 530.8 MiB; the 1024 rows are under it by 4895.6 and
5988.9 MiB; the earlier f16-KV 262144 row is over it by 8313.7 MiB.

Caveats:

- **`--kv q4_0` commits the production mixed map in this tree** (`mla:q8_0,lid:q8_0,swa:q5_1`, 5518.0 MiB): the tiled
  non-flash attention dequantises K/V blocks inside the kernel. The older 262144 row above predates that path; when
  q4_0 was refused the engine committed a **f16** cache of 12928.0 MiB, which is why that row is over the budget and is
  kept only as the reference that motivated the production cache.
- The 2026-12-02 A11 runs measured the same 262144 context at **12864.0 MiB** (f16) and **5484.0 MiB** (q4_0), 64.0 and
  34.0 MiB below the 2026-12-01 rows above, while their logits are bit-identical to the recorded dumps. The difference
  is buffer accounting/allocation on the newer binary; it is recorded, not reconciled.
- The single-copy check compares buffer bytes with tensor bytes. At 1024: device +1.0 MiB, import +2.4 MiB. At 262144
  with the new default placement: device +1.0, import +2.4, `CPU_Mapped` +8.7 MiB (cold alone). The deltas are allocator
  alignment, not a second copy of a weight. `--cpu-moe` moves hot+warm+cold (31583.2 MiB) to `CPU_Mapped` and leaves no
  expert on the device.
- The model buffers and the tensor scan agree at 1024 (34565.8 vs 34562.4 MiB) and at 262144 (34574.5 vs 34562.4 MiB,
  +12.1 MiB of mapped-range alignment). The import arena is 2984.0 MiB in 3 chunks with 2981.6 MiB bound in 12 ranges;
  the 2.4 MiB difference is the unused chunk tail.
- Hy4c scale planes are device copies of the `.scale` companions: 1149.6 MiB when every stack is on the device, 734.5
  MiB with hot+warm on the device and cold mapped, 388.5 MiB when warm/cold are mapped. They are reported as runtime,
  not as model buffers, so the pack-byte class totals and the resident bytes differ by exactly that copy.
- `CPU_Mapped` weights are file-backed. Private bytes exclude them; RSS includes the pages that are resident. That is why
  the 1024 default row commits about 40.5 GiB private while the new 262144 row commits 34.4 GiB private and keeps 9.7 GiB
  (cold) in the mapping.
- The Engram table is not a Vulkan allocation. It is the sibling shard, read through the fixed 2 MiB direct-I/O ring;
  `ModelFacts.disk_bytes` scans the first shard, so `engram.on-disk` reads 0.0 for this pack. The resident Engram tensors
  (34.4 MiB) are in the class table, and the ring sits inside the process private bytes. The 22.92 GiB shard itself is
  never resident and is not part of this ledger.
- These are resident-byte readings from one run per row. The RSS peak is the noisiest counter: repeated 1024/f16 runs
  read 38.1-39.0 GiB, while the private peak stayed at 40.5 GiB. Quote the pair, not one decimal place. No decode or
  prefill rate is claimed here.

Alias and reuse plan (what the code actually does):

- The import arena is one device allocation per chunk; tensor buffers are non-overlapping subranges, and a range returns
  to the chunk only after its buffer dies. Live weights never overlap.
- `prealloc_x`, `prealloc_y`, `prealloc_split_k`, `prealloc_add_rms_partials`, the parameter block and `sync_staging` are
  separate buffers. Each is reused across graphs; none aliases another.
- KV is persistent and lives in its own buffers, separate from weights and from scheduler compute. The attention op
  writes it; there is no host mirror in this path.
- Scheduler compute buffers are reused across graph shapes and are separate from weights/KV.
- Hy4c scale planes and the q2_0 repack cache are deliberate device copies of weight-side data; they are reported as
  runtime, not aliased into the weight bytes.
- The Engram table stays on disk behind the bounded direct-I/O ring; it is not part of the resident ledger.
- A `--compat` companion replaces same-named base tensors; the ledger counts the loaded set once.

Cap checks (advisory, not enforced):

| check | 1024/f16 | 262144/q4_0 (f16 KV) | cap |
| --- | ---: | ---: | ---: |
| dense import | 2984.0 PASS | 2984.0 PASS | 3088.0 (3344 measured import ceiling - 256) |
| dense+hot | 14881.2 PASS | 14881.2 PASS | 24123.3 (VK heap 24379.3 - 256) |
| total | 36576.4 PASS | 49785.7 **FAIL** | 41472.0 (40.5 GiB) |

## What was measured, and what was read

Measured on this machine (Snapdragon X2 Elite Extreme, Adreno X2-90, Vulkan 1.4.351 driver):

| run | result |
| --- | --- |
| `strata-vk --native Qwen3.6-35B-A3B-Q4_0.gguf --tokens 9707 --n 1 --max-context 1024 --kv f16` | exit 0, token `13` |
| `strata-vk --native Qwen3.8-Flash-Next-Q2_0...gguf --tokens 9707 --n 1 --max-context 1024 --kv f16` | exit 0, token `25` |
| `test-backend-ops -o FLASH_ATTN_EXT -b Vulkan0` | "no test case ran: the selected test cases are not supported" (the capability guard), not an abort |

The per-type statements above are read from `ggml-vulkan.cpp` and the shader directory rather than measured one by one.
`STRATA_VK_PIPE_LOG=1` prints the pipeline chosen for each dispatch and is the cheapest way to see a fallback happen;
`STRATA_VK_OP_TRACE` prints the type and shape of each matmul the support check is asked about.
