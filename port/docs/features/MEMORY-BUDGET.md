# Memory Budget: one cap for the whole `strata-vk` process

*Status: the cap, the reserve, the ledger, the strict post-load check, the block/layer ladder and the
streaming-engine choice are implemented.  The per-tensor walk is intentionally not the next change; section 7
records why the remaining guarantee work is a reservation/guard rather than a finer placement walk.*

## 1. What the number means

`--ram-budget-gib N` / `--ram-budget-mib N` (environment: `STRATA_VK_RAM_BUDGET_MIB`) is a cap on the
**whole process**, not "free RAM this allocation may use".  The placement arithmetic sees:

```
declared:  available = budget - working_set(this process)
derived:   total_budget = total_RAM - other_users - reserve
           available = total_budget - working_set(this process)
           = free_RAM - reserve          (same number, stated as a process cap)
```

The working set is read with `K32GetProcessMemoryInfo`; `other_users` is `total - free - working_set`.
A declared budget is static for the run: it is never re-derived, and the reserve is not subtracted from it.

The reserve is `--ram-reserve-mib N` (environment `STRATA_VK_RAM_RESERVE_MIB`), default **2048 MiB**.  It is
the RAM left for everything else when no budget is declared.  If the free RAM is at or below the reserve,
the engine does not refuse to start:

- it takes an emergency 512 MiB instead of the full reserve;
- every weight stack is placed in host memory where the mmap is evictable;
- it logs that throughput will be poor.

That floor is deliberately a slow run, not a failed one.  An explicit budget smaller than the process's
current working set is honoured as a cap: no weight copies are admitted, and the floor path streams.

## 2. Placement order the budget is meant to drive

The target per tensor is:

1. **import** — a tensor that fits the imported-host budget is read into the Vulkan import buffer type;
2. **vk heap** — otherwise, if the device heap has room, an ordinary device buffer;
3. **host** — otherwise, a CPU/host-visible buffer (mapped, evictable);
4. **streaming** — otherwise, leave the bytes in the file and read the rows a token needs (mmap /
   `--ple-io direct` for the n-gram tables).

Today the engine has all four mechanisms, but the decision is coarser:

| piece | today | next |
| --- | --- | --- |
| imported host memory | `STRATA_VK_HOST_IMPORT=<regex>` and an automatic dense class | walk the tensor table in import-first order |
| device heap | llama.cpp's default placement, clamped by the tier fill to the smaller of RAM budget and `ggml_backend_dev_memory` | one size per tensor, not a block count |
| host | expert regex over tiers/blocks (`ffn_*_exps_hot/warm/cold`), D/U and latent blobs for Edge0 | one plan entry per tensor, including dense tensors |
| streaming | mmap for a pack that does not fit; Hy4 Engram and Edge0 PLE always stream | keep the same, but charge only the resident part to the budget |

Consequence: the logs say `resident blocks hot x/41` today, not `tensor <name> -> import/vk/host/stream`.
The tier fill is the interim mechanism; it is not the per-tensor plan the requirement describes.

## 3. Streaming weights choose their compute engine by throughput

A host-resident expert stack can be computed by:

- the graphics device reading host-visible memory (`stream_mode 0`), or
- the CPU (`stream_mode 1`).

The choice is per (pack basename, pack size, `"stream"`), stored in
`%TEMP%\strata-vk-latency.txt` (or `STRATA_VK_LATENCY_STATE`).  Each generated token set records **tokens per
second**, not milliseconds per step: a batched verify step moves several tokens, and the placement that
finishes the work sooner has the higher rate.  The next load uses CPU only when its recorded rate is higher
than the device's.  With no readings the device is the default; after both exist the higher rate wins.

- `STRATA_VK_STREAM_COMPUTE=cpu` forces CPU and records no new automatic decision;
- `STRATA_VK_STREAM_COMPUTE=1`/anything else forces the device;
- only generation decode is recorded; prompt prefill no longer pollutes the sample (the prefill call passes
  `count_latency=false`).

The state file is plain `key<TAB>mode<TAB>tokens_per_sec_x1000`, rewritten in full; it is a small hint, not a
cache of correctness.

## 4. Hy4 Engram and the Edge0 PLE table

Both are **always streamed**, not copied into the process budget:

- Hy4 Engram: the sibling shard is read by the bounded direct-I/O ring selected by `--ple-io direct`
  (`FILE_FLAG_NO_BUFFERING`, 2 MiB page ring); it is not part of the model's resident tensor set.
- Edge0 PLE: `ple-fp8.gguf` is opened by `llama-ple-disk` and read row by row; the single file is excluded
  from the resident set through `disk_bytes`.
- A latent pack's `experts.bin`, D/U and labels do count against the budget: they are mapped/resident and
  the latent op reads them.  `fill_latent_pack_facts` adds those files to the facts the placement uses;
  without it the budget saw only the 5.6 GiB skeleton.

## 5. Knobs

| knob | default | meaning |
| --- | --- | --- |
| `--ram-budget-mib N` / `--ram-budget-gib N` | unset | whole-process cap; highest priority; static |
| `--ram-reserve-mib N` | 2048 | free RAM kept when no cap is declared; ignored by a declared cap |
| `--vram-reserve-mib N` | 0 | extra device-heap slack for the expert cache; not the process cap |
| `--expert-cache auto\|MiB` | unset | legacy per-expert cache ceiling; the tier fill uses the RAM budget instead |
| `STRATA_VK_RAM_BUDGET_SOFT=1` | unset | log an explicit-cap overrun and continue; the default fails the load rather than running over the cap |
| `--resident-budget-gib N` | 0 | legacy cap on the automatic expert cache; retained for old configs |
| `--ple-io direct\|ram` | direct | the n-gram/Engram read path; `direct` is the ring |

## 6. What the next change must add

1. **A tensor table walk before load**, using the GGUF tensor sizes the loader already exposes, and a
   first-fit walk in the order import -> vk heap -> host -> streaming.  The budget is charged per tensor;
   the current tier/block fill becomes the fallback only for packs the walk cannot describe.
2. **An import cap separate from the device heap** (imported host pages have a driver cap of about 3.3–3.5
   GiB on this machine); a tensor that does not fit import goes on to the next class, not back to the start.
3. **Per-tensor streaming** for the expert stacks, not a block-count cut; the tier fill is a coarse stand-in.
4. **The same plan in the ledger**, so `--mem-audit` can say why a tensor went where it did.
5. Tests: a synthetic tensor table whose import/vk/host/stream decisions are checked for a declared budget,
   a derived budget, a reserve-starved floor, and a re-read after allocation.

## 7. Do we need the per-tensor plan?

**Decision: not as the next change.**  The block/tier plan is enough for the common tiered MoE packs, but it is
not a hard guarantee, and the thing that would make it a guarantee is a reservation/guard, not a finer walk.

What the current plan misses is not tensor granularity but **unbudgeted runtime commitments**:

- the MTP/draft head, vision mmproj, companion F16 cache and the CPU-repacked dense copies;
- the KV cache after allocation (the estimate is a header upper bound, not a reservation);
- the compressed Engram/PLE reader's block cache and index (small, but now part of the process);
- driver/runtime allocations and graph reuse.

Those are dynamic and would remain dynamic under a per-tensor plan.  Full per-tensor placement only changes *which
expert layer* the static arithmetic admits; it does not cap them.

Recommendation:

1. **Keep block-level for the tiered expert stacks.**  A router reads all experts in a block together, so a
   half-block per-tensor cut has no cache benefit; the block is the natural unit and the logs already report it.
2. **Add a block/layer ladder to the non-tiered packs** (Qwen/Edge0 currently choose the whole expert stack
   resident or host).  This is still block-level and is the missing common case, without a per-tensor allocator.
3. **Add a budget ledger and post-load check**: reserve MTP/vision/repack/KV/runtime bytes before load; sample the
   process working set after load and at the first decode; if over the declared cap, do one degradation step
   (drop MTP/vision/repack, then move the last resident tier block to host).  This is what makes the cap
   defensible; the current `sample_ram_budget()` only logs.
4. Revisit per-tensor only if telemetry shows a repeated misplacement of more than ~1 GiB on real packs.  The
   import -> vk heap -> host -> stream order then becomes worthwhile for heterogeneous dense tensors, not for
   the expert blocks.

So: **block-level is sufficient for most tiered cases, and should stay the default**; it is not sufficient as a
*guarantee* until the ledger/guard and the non-tiered ladder exist.  The per-tensor "complete form" is a larger
loader refactor with little expected benefit on this hardware.

## 8. What this branch now implements

- **A ledger before placement.**  After the header arithmetic, `placement_reserve` removes the draft head (its file
  size, or 2 GiB for an in-pack nextn block), the CPU-repack copy, the compressed Engram/PLE index and a 512 MiB
  allocator margin.  Only `placement_avail` is offered to the weight classes.  The old arithmetic could fit a pack
  and then cross the cap while the context or the draft head was built.
- **A strict check for an explicit cap.**  `--ram-budget-mib/gib` is now checked against the process working set
  after the model load, after context creation and after the MTP head.  More than 256 MiB over the cap fails the
  load with the three ways to fix it; `STRATA_VK_RAM_BUDGET_SOFT=1` records the overrun instead.  A derived budget
  remains advisory because it moves with other users.
- **A ladder for non-tiered packs.**  Qwen3.8 and Edge0 used to choose the whole expert stack resident or the whole
  stack host.  When the budget does not fit the stack, whole layers now stay on the device from the front and the
  remaining layers go to the host-visible buffer, with the exact cut in the log and in `--mem-audit`.  This is a
  block/layer unit, not a per-tensor allocator; it is the missing common case.
- **Dense import before the ordinary device heap.**  A non-expert class of at most 2 GiB is tried in the Vulkan
  import buffer when the ledger leaves room for it, then falls back to ordinary device buffers if the driver refuses
  the arena.  Expert stacks continue to be placed by their tier/block/layer policy.
- **Throughput is still part of the placement.**  The tiered fill admits hot, then warm, then cold; the ladder keeps
  the front layers device-resident; host-resident experts choose the CPU or the graphics device from the recorded
  tokens/s (`STRATA_VK_STREAM_COMPUTE` overrides), and the PLE/Engram tables stay on their DIO/row path.

Limits: the host class used here is an allocated host-visible buffer, not an mmap of the expert tensor; the PLE and
Engram tables are the mmap/DIO class.  The strict check is fail-closed at the three commit points, not a kernel-level
memory allocator; a later allocation can still fail, and a soft run can still exceed the cap by design.
