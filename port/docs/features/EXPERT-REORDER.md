# H9: expert tier order by measured routing frequency

Status 2026-12-02: **closed - no repack.**  The current pack is **already** ordered by per-layer routing frequency —
the release's routing profile — so a frequency reorder of this pack is the identity.  Nothing was repacked and no
engine run was made.  The engine's own 149-token trace (recorded in section 2) says the runtime routing does not match
that profile; two of its three statistics (cold share and top-160 overlap) are reproduced exactly by a tier table
shifted one block, with the hot share 2.7 points off.  That makes it a routing/id correctness check, not a reorder
opportunity; the router-trace capture in section 3 is kept for that check and is not required by H9.

## 1. What exists

The release's reference tree carries two per-layer expert-heat files (the Maya engine reads them as
`HY4F_EXPERT_PROFILE`, a `HY4F_ROUTE_STATS` file; it consumes the `D` lines only).  They are real artifacts, not a
synthetic prior:

| file | lines | content |
|---|---:|---|
| `...\Hy4-Works\ref\ref\routing-profile.txt` | 63,484 | `D` 21,502 decode, `P` 20,991 prefill, `T` 20,991 (kind not identified).  Layers 1-42, 512 experts.  Per layer: 1,003,216 decode picks (62,701 tokens x 16), 2,673,904 prefill picks (167,119 x 16). |
| `...\Hy4-Works\ref\ref\routing-profile-1gpu.txt` | 21,349 | `D` only, 4,180 tokens x 16 picks per layer (the 1-GPU serving seed). |

The current pack (`Hy4-flash-Uncensored-Compact`, first shard) declares `hy4f.layout_map.policy = decode` and carries
`hy4f.expert_split.{hot,warm,cold}_{offsets,ids}`: widths 160/160/192 for blocks 1-41 and 512 hot for the MTP block 42.

**The pack is the profile's order.**  For every one of the 41 trunk blocks, `hot_ids` in physical slot order equals
`argsort(-(decode + prefill))[:160]` exactly (membership and order, 41/41); `warm` and `cold` are the profile's next 160
and bottom 192.  The same 41-layer order is reproduced in `analysis\expert_split_v2a.json`, which
`tools/make_v2_layout.py` used to build the pack; the split reorders the expert stacks only — `ffn_gate_inp` is copied
from the BF16 source in id order — so router id `g` and pack expert `g` are the same expert.

Consequence: a "same 160/160/192 widths, frequency-ordered" repack generated from this artifact is a no-op.  The tool
writes that plan and the validator accepts it; it is kept as the no-op control, not as a result.

## 2. The measurement

`port/tools/expert-frequency.py` reads the GGUF header (tier arrays, expert tensor byte sizes), a routing profile, or a
router trace, and reports:

- tier shares per layer: selected mass that falls in the pack's current hot/warm/cold lists, and in the lists a
  frequency order would produce;
- the overlap between the current hot set and the measured top-160, and whether the pack's order matches the ranking;
- **expert bytes per selection**: gate+up+down codes plus the `.scale` companion, divided by the tier's expert count
  (hot 1.74 MiB, warm 1.53 MiB, cold 1.32 MiB on this pack);
- **host bytes per token** for the two placements that make the tiers matter: `production` (hot+warm on the device,
  cold in host memory; the 262144 default) and `tiered` (hot on the device, warm+cold in host memory).  At 1024/f16 all
  three tiers are on the device, so the reorder moves zero host bytes there.

Measured on the current pack, release profile, `kind DP` (all numbers are per-layer means over the 41 trunk blocks;
ranges in brackets):

| tier | current order (mean) | range | width-random baseline |
|---|---:|---|---:|
| hot | **60.42%** | 48.67-73.91 | 31.25% |
| warm | **26.33%** | 19.70-31.35 | 31.25% |
| cold | **13.25%** | 6.19-21.51 | 37.50% |

Host expert reads per decode token, from the same distribution and the pack's real tensor sizes:

| placement | current order | width-random order | delta |
|---|---:|---:|---:|
| production (cold only) | **114.6 MiB** | 324.3 MiB | -64.7% |
| tiered (warm+cold) | **378.7 MiB** | 637.8 MiB | -40.6% |

The order the pack already has is worth those deltas.  There is no second reorder of the same distribution that
improves on it: the top-160 is the optimal prefix, and the widths are fixed by the pack's tensor shapes.  Hot+warm
cover 86.75% of the selections, so the H9 row's expectation of a ~92.5% hot hit rate is not supported by this profile;
and its 0.65 GiB/token host figure is the random 72% host share at the old tiered placement (0.72 x 656 x ~1.4 MiB),
while this pack's tiered number is 378.7 MiB.

### The other measured distribution

The 1-GPU profile is a different 4,180-token decode sample.  Against it the current order is much weaker, and a reorder
built from that profile is a real, non-identity plan:

| tier | current order | 1gpu-profile order |
|---|---:|---:|
| hot | 38.98% (25.35-50.86) | **69.16%** (55.37-85.56) |
| warm | 30.45% (21.88-40.87) | 21.96% (12.37-28.74) |
| cold | 30.58% (18.92-41.88) | **8.88%** (2.08-15.88) |

Host bytes/token: production **264.5 -> 76.8 MiB** (-71%), tiered **569.9 -> 297.1 MiB** (-48%).  The two profiles'
top-160 sets share only 66.1/160 experts, so the workload (or the model variant) they were measured on is not the same;
this is exactly why the engine's own trace, not either shipped profile, has to choose the plan.

### The H9 trace, and what it means

The engine's 149-token trace: current hot 28.2-28.5%, cold 37.7-38.0%, overlap with the true top-160 49/160,
split-half stability 77.5%.  A one-block shift of the split table (block `l` reading the entry of block `l-1`, or
`l+1`) under the release profile gives:

| statistic | one-block shift | H9 trace |
|---|---:|---:|
| hot share | 31.04% mean (25.06-34.86) | 28.2-28.5% |
| cold share | 37.80% mean (33.76-42.61) | 37.7-38.0% |
| top-160 overlap | 50.4/160 mean (41-68) | 49/160 |

Cold share and overlap match; hot is 2.7 points lower than the layer mean, which a short two-prompt sample can partly
explain but this note cannot prove.  The `D` vs `P` split-half of the release profile is 123.5/160 = 77.2%, matching the
77.5% in the row, which suggests the row mixed the profile's stability with a separate hit-rate measurement.  The loader
has had the correct block mapping since `7af57c5f3` (2026-11-29, "accept only the released expert split"); the
`strata-vk-baseline.exe` in `build\bin` is from 2026-11-28, i.e. before that fix, and the trace's build is not recorded.
A tier table that is one block off is therefore the leading explanation, not a proven one: the trace has to be
re-measured on the current binary.

If the re-measurement gives hot ~60% (release profile) the runtime-routing question closes with "no reorder needed"
(H9 itself is already closed).  If it gives ~31%, the runtime id-to-tier mapping is wrong somewhere else and that is a
pack/loader correctness bug, not a reorder opportunity: with a uniform id distribution the best any 160/160/192
partition can do is 31.25/31.25/37.5, so a reorder cannot help.

## 3. The capture (source written, not built)

`port/engine/vk-engine-load.cpp` now has `STRATA_VK_ROUTER_TRACE=<path>`: the eval callback observes the
`ffn_moe_topk-<layer>` node and appends the I32 ids it computes to an H9RT v1 file:

```
"H9RT" u32 version=1
u32 layer, u32 top_k, u32 n_tokens, i32 ids[top_k * n_tokens]      (repeating, native byte order)
```

It is off unless the variable names a file; the default path is unchanged.  It reads the tensor back exactly like
`STRATA_VK_EVAL`, so a trace run is **not a timing run**: the scheduler computes an observed node in its own subgraph
(one submit and drain each), which also means the fused TOPK_MOE cannot span the observed node.  The selected ids are
the router's top-k either way; the fusion only changes fused-vs-unfused arithmetic.

The capture is new source in the shared tree and **has not been compiled here**: H20 held the slot when this was
written and is now closed.  The engine must be rebuilt (`python port/tools/build-engine.ps1`) before the prepared
command can run.  The existing binary has
`--expert-order` and the retier path (verified by strings and by `QUANT-PLAN.md` R4/R5) but not the capture.

Prepared command (H20 no longer holds the slot; run when the GPU is free):

```powershell
$Pack = 'C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf'
$env:STRATA_VK_ROUTER_TRACE = 'build\h9\router-1024.trace'
build\bin\strata-vk.exe --native $Pack --tokens 9707 --n 1 --max-context 1024 --kv f16 `
    --logits-file build\h9\trace-1024.bin
Remove-Item Env:STRATA_VK_ROUTER_TRACE
python port\tools\expert-frequency.py report --pack $Pack --trace build\h9\router-1024.trace `
    --csv build\h9\report-trace.csv
python port\tools\expert-frequency.py plan --pack $Pack --trace build\h9\router-1024.trace `
    --out build\h9\plan-trace.json
```

Use the same prompt/token set as the canonical 15548 run so the 1024/f16 control stays comparable.

## 4. The plans

| file | layers | hot experts moved | what it is |
|---|---:|---:|---|
| `build\h9\plan-identity.json` | 41 | 0 | the pack's own split in slot order; no-op control |
| `build\h9\plan-release-dp.json` | 41 | 0 | generated from the release profile; JSON-equal to the identity plan |
| `build\h9\plan-1gpu.json` | 41 | 3,850 / 6,560 | the 1-GPU profile's order; a real candidate **if** the runtime distribution matches it |
| `build\h9\plan-swap1.json` | 1 | 1 swap on block 1 | non-identity mechanism test: one hot id and one cold id exchange owners |
| `build\h9\plan-synthetic.json` | 41 | test only | the trace path on a synthetic H9RT file; not a measurement |

All of them are `{"version":1,"experts":[{"layer":L,"mode":"retier","hot":[...],"warm":[...],"cold":[...]}]}` and pass
the loader's own checks (one bijection of `0..511` per block, widths equal to the pack's).  A plan resolves into a
sidecar written beside the pack unless `STRATA_VK_QUANT_PLAN_DIR` names another directory, so the prepared runs set:

```powershell
$env:STRATA_VK_QUANT_PLAN_DIR = 'build\h9\plan-out'
```

The gate harness is `port/tools/quant_runtime.py`, which runs both arms, hashes the pack, records logits/PPL/ledger and
can gate the token and the ledger:

```powershell
python port\tools\quant_runtime.py --pack $Pack --expert-order build\h9\plan-identity.json `
    --expect-token 15548 --out build\h9\rt-identity
python port\tools\quant_runtime.py --pack $Pack --expert-order build\h9\plan-swap1.json `
    --allow-token-drift --out build\h9\rt-swap1
```


### What `--expert-order` can and cannot test without a rewrite

`retier` rewrites the tier table only; the weights stay in their slots.  It is exact for **routing and shape**, wrong
for **values**:

- the router's selected ids do not depend on the tier table, so a retier run has exactly the plan's tier distribution
  and reads the same bytes per tier as a repacked pack with that plan (the hot/warm/cold stacks keep their codecs and
  sizes).  It is therefore a valid **speed surrogate** and a valid test that the table reaches the dispatch;
- the id now points at another expert's weights, so logits/text/PPL are **not** a quality measurement of the reorder.
  Only a repacked pack (or a per-expert bank) can carry the quality gate.

That is why the plan files are named as plans, and why no pack-rewrite result is claimed here.

## 5. Gates

### 5.1 The harness itself (current pack, no repack)

| gate | run | pass |
|---|---|---|
| identity retier | `--expert-order build\h9\plan-identity.json`, 1024/f16 | token 15548; logits bit-identical to the no-plan arm (SHA256); 41 layers reported retiered; ledger unchanged |
| mechanism | `--expert-order build\h9\plan-swap1.json`, 1024/f16 | loads; `--mem-audit` total unchanged; token/logits **diverge** (proof the table reaches the dispatch) |
| speed surrogate | 262144/q4_0, identity vs `plan-1gpu.json`, ABBA x3 | host bytes/token falls by the predicted 188 MiB; wall/decode delta recorded, not used as a quality claim |
| malformed | a plan with 511 ids or a duplicate | load fails with the layer and the reason (already covered by R6) |

### 5.2 A future frequency-ordered repack

Precondition: the trace on the current build must show a distribution for which the current order is not already the
best prefix (cold share materially above the plan's).  Then:

1. **Routing preserved**: the same prompts produce the same selected-id multiset per layer before and after the repack
   (router rows unchanged); compare the two H9RT traces layer by layer.
2. **Logits**: `--tokens 9707 --n 1 --max-context 1024 --kv f16 --logits-file` on both packs; record Pearson, NMSE,
   max abs difference and top-1 agreement per position (`port/tools/logit-diff.py`, `logit-agree.py`).  The threshold
   is the current pack's own run-to-run spread (it is bit-identical at a fixed seed); any drift beyond the codec noise
   floor already measured for the destination tiers is a regression.
3. **PPL**: `--ppl --ppl-chunk 16` on the fixed corpus, hash recorded; accept only if the relative change is inside the
   spread of two current-pack runs.
4. **Text**: the canonical prompt set, token and stream recorded.
5. **Ledger**: `--mem-audit` total and expert bytes unchanged at fixed widths.
6. **Speed**: decode tok/s at 262144/q4_0 (ABBA, medians) and the trace-derived host bytes/token.  The predicted
   saving is 114.6 MiB/token for the release distribution (or 188 MiB for the 1gpu one) — at ~50 GB/s that is 2-4 ms of
   a 185-217 ms step, i.e. 1-2%.  A repack is justified only if the measured gain is above the run-to-run spread, or if
   the cold tier's effective cost is much worse than bandwidth (mmap faults, CPU lane).  H20's overlap/prefetch
   measured no usable wall win and is closed, so the reorder has to be judged on its own.

## 6. Boundary, placement and cache

- **Boundary effect** (what a reorder can change): the membership of the 160/160/192 partitions at fixed widths, hence
  which selections pay the cold (or warm+cold) byte size.  Measured above: 60.42/26.33/13.25 now vs 31.25/31.25/37.50
  for a width-random split under the release profile.
- **Placement effect** (what multiplies it): 1024/f16 keeps all three tiers on the device, so the reorder moves no host
  bytes there; 262144 keeps hot+warm on the device, so only cold counts; `--expert-placement tiered` makes warm+cold
  count.  The same plan therefore has three different values, and zero at 1024.
- **Cache effect**: the MoE cache is bypassed on tiered packs by construction, so there is no device cache to interact
  with.  The only cache is the OS page cache for the mmap'd cold rows: the reorder changes *which* 192 experts are cold,
  not how many, and the plan puts the least-selected ones there, which is the favourable direction.  Row order inside
  a tier is also frequency order, but a token's 16 selections are spread across the tier, so this changes little; no
  page-locality claim is made.

## 7. What remains (a correctness check, not H9 work)

1. Build the engine with the capture (slot), run the 1024/f16 trace on the canonical prompt, and compare with the
   release profile.  This settles the runtime-routing question behind the 149-token trace.
2. If the trace matches the release profile: keep the pack as is (H9 is already closed on this result); the only
   remaining idea is a per-expert bank if the cold tier ever becomes the bottleneck.
3. If it matches neither profile: treat it as a routing/id correctness question before any repack.
4. If it shows a distribution where `plan-1gpu.json` (or the trace plan) wins: run the speed surrogate as a separate,
   explicitly reopened task, and a repack with the VQ fitter for warm/cold only after the quality gates in 5.2.
5. Per-layer tier **widths** (not just membership) are a repack-level optimization: the widths are tensor shapes and a
   different split changes the pack's total bytes and requires re-encoding.  Out of scope here.

## 8. Files

| file | role |
|---|---|
| `port/tools/expert-frequency.py` | profile/trace -> shares, overlaps, bytes/token, and the `--expert-order` plan |
| `port/engine/vk-engine-load.cpp` | `STRATA_VK_ROUTER_TRACE` capture (H9RT v1); source only, not built |
| `build\h9\plan-*.json` | the plans and the no-op/mechanism controls (untracked) |
| `build\h9\report-*.csv` | per-layer shares for the two shipped profiles (untracked) |
| `build\h9\fixtures.py` | the swap plan and the synthetic trace used to test the tool (untracked) |
