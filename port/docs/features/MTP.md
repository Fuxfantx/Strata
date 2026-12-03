# MTP / NextN drafting

Status: **built; MTP stays off.** The in-pack path and the draft-KV window are wired and the native head loads, but the
2026-12-02 acceptance run accepted **0/15, 0/29 and 0/54** drafts at k=1/2/4 and the greedy stream diverged at token 10;
the verify path remains a defect, so the speed matrix below is a plan, not a result.


## Measured acceptance (2026-12-02)

Hy4-Flash-Compact, 1024/f16, `--tokens 9707 --n 16 --temp 0 --seed 42 --expert-placement device`, one engine at a time,
native in-pack head, `STRATA_VK_MTP=1`, no `--mtp` file:

| row | spec | target passes | proposed | accepted | alpha | T | wall tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| control (off) | - | 15 | 0 | 0 | - | 1.000 | 6.7 |
| k1 | 1 | 15 (all verify) | 15 | 0 | 0.0000 | 1.0000 | 1.7 |
| k2 | 2 | 15 (all verify) | 29 | 0 | 0.0000 | 1.0000 | 1.3 |
| k4 | 4 | 15 (all verify) | 54 | 0 | 0.0000 | 1.0000 | 0.8 |

`T = 1 + accepted/target_passes`; the `[mtp]` line reports the counts. The control stream is the canonical 16 tokens;
all three MTP rows share a common prefix of 10/16 and then diverge (`1197` plain vs `32677` MTP at index 10), so the
verify path is not exact. The one-row step is 159.18 ms; the verify passes measured 595.7 / 792.9 / 1209.8 ms at 2 / 3 / 5
rows, i.e. r = 3.74 / 4.98 / 7.60. Even with alpha = 1 the ceilings would be 0.53x / 0.60x / 0.66x, below break-even, and
the realized rates are 0.25x / 0.19x / 0.12x. MTP therefore remains off; the counter additions are read-only and emit no
`[mtp]` line when the switch is unset.  The line's `proposed`/`accepted` counts are the MTP head's own, so a
`--lookup on` run (which shares the verifier) cannot print its drafts as an MTP acceptance result; those runs report
their `N/M drafts kept` in the CLI/serve summary as before.

## The head

`strata-vk` drafts only when `STRATA_VK_MTP` is set. There is no user flag for the in-pack case: a model whose header
declares a nextn block drafts from that block, and `--mtp FILE` keeps the older external-head path.

| head | how it loads | placement |
| --- | --- | --- |
| in-pack (hy_v4_flash, qwen35 `-mtp` files) | `mp.load_mtp = true`; the architecture's builder creates and loads `blk.<n_layer>.nextn.*` from the same GGUF | target's own backend |
| external `--mtp FILE` | the loader grafts the nextn-only GGUF into the target model at load | target's own backend |
| external `--mtp FILE` + `STRATA_VK_MTP_CPU_HEAD=1` | a second model on the CPU holds the head | CPU beside a GPU target |

`STRATA_VK_MTP_CPU_HEAD` does nothing for an in-pack block: that block belongs to the target model, which is already
placed. The engine logs that and runs the head natively.

### Detection

`read_model_facts` reads `*.nextn_predict_layers` from the GGUF header before the load and records it in
`ModelFacts::nextn_layers`; `Engine::load` copies it into `Options::mtp_in_pack`. The key is architecture-independent:
`hy_v4_flash.nextn_predict_layers = 1` on Hy4-Flash-Compact (block_count 43) and `qwen35.nextn_predict_layers = 1` on
Bonsai 2.5's `-mtp` files (block_count 65; read from the released GGUF header, revision `28a7093`). It is the same key
`llama_model_base::load_arch_hparams` reads, `qwen35`'s tensor builder calls `nextn_flags(ml)`, and the qwen35 trunk
graph publishes `t_h_nextn`, so the in-pack path is the same for both families. Both builders expect `block_count` to
include the nextn block; a `-mtp` file that keeps block_count at the trunk length would fail the tensor count before this
path is reached.

## The draft KV

The draft context is a window, not a copy of the target context:

* `n_ctx = min(target n_ctx, 8192)`, one sequence. Positions stay absolute; the window is a subset of the target's
  history, so a 262144-token conversation does not allocate a 262144-cell nextn cache.
* KV type is the target's effective type (`cp.type_k`/`cp.type_v`), so the production non-flash q4 map is used on Hy4
  when `--kv q4_0` is in play, and f16 otherwise. The separate CPU head stays f16.
* The cache mirrors the target chunk by chunk while a prompt is read, but only once the prompt reaches its last
  `window()` tokens. Generated tokens are observed one at a time. A gap is allowed: a draft is a proposal, and a missing
  cell only costs acceptance, not correctness.
* `trim_to(pos)` is called wherever the target cache is cut (prefix reuse, divergence, a picture cut), so the two caches
  cannot drift apart. A fully reused prompt re-decodes its last token (the target does this already) and that observe
  restores the draft's state.
* The verify pass observes `accepted + 1` rows, not all `k + 1`: the rejected rows are dropped from both caches. The
  first row's state is the target hidden state carried from the previous decode; the next draft's state is the target
  hidden state at the last kept row.
* The memory ledger (`STRATA_VK_MEM_AUDIT=1` / `--mem-audit`) prints `draft.kv`, `draft.other` and `draft.compute`, and
  the total includes them. The caps and the total therefore move with MTP instead of silently omitting it.

Hy4-Flash-Compact at 262144 with the q4 map: one nextn MLA layer over 8192 cells is about 5 MiB of MLA rows plus about
2 MiB of indexer rows, against 288 + 64 MiB for a full-size f16 cache. These are arithmetic from the header
(`key_length_mla 256`, `indexer.key_length 128`, `indexer.kpool 4`), not a measurement.

## Measurement matrix (prepared; only the 1024/f16 acceptance rows at the top were run, 2026-12-02)

Every row is a separate process. k is `--spec N` (1-4); `STRATA_VK_PROFILE=1` prints the verify pass and rollback time.

| # | pack | MTP | head | k | why |
| --- | --- | --- | --- | --- | --- |
| 1 | Hy4-Flash-Compact 1024/f16 | off | - | - | P1 go/no-go; `--slots 1/2/4 --bench-tg 16` |
| 2 | Hy4-Flash-Compact 1024/f16 | on | native Vulkan | 1 | accepted-only observe and the new window, shortest draft |
| 3 | same | on | native Vulkan | 2 | draft length sweep |
| 4 | same | on | native Vulkan | 4 | draft length sweep |
| 5 | Hy4-Flash-Compact 262144/q4_0 | off | - | - | production memory row, the H3 40.5 GiB cap |
| 6 | same | on | native Vulkan | 2 | draft ledger row and the q8/q5 map |
| 7 | Bonsai 2.5 PTQ1_0-mtp 32768 | off | - | - | qwen35 in-pack baseline |
| 8 | same | on | native Vulkan | 1-4 | decode gain the release reports is 1.5-1.8x on NVIDIA |
| 9 | Qwen3.6-35B-A3B (external head) | on | native / CPU head | 2 | keeps the older path working |
| 10 | Qwen3.8-Flash-Next 27B (external head) | on | native / CPU head | 1-4 | the recorded sweep this branch already has |

Record for each MTP-on row: D (plain decode tok/s from the paired off row), T (tokens per target pass), V/T (target pass
time over one-token time), a(k) accepted per draft with counts (`st.drafted`, `st.accepted`), wall tok/s, prefill time,
`draft.kv`/`draft.other` from the ledger, and the greedy token stream against the off row. A mismatch in the token stream
is a defect in the verify path, not an acceptance result.

The CPU-head placement exists only where a nextn-only file exists: the in-pack block on Hy4 and Bonsai belongs to the
target model and has no separate file, so those rows run native. A CPU-head row for them needs a nextn-only GGUF
extracted from the pack first; that extraction is separate work, not part of this wiring.

## Gates and commands

```powershell
# 1. build
python port/tools/build-engine.ps1

# 2. source and doc gates, no GPU
python port/tools/check-overlay.py
python port/tools/check-fork-features.py
python port/tools/check-encoding.py
python port/tools/audit-docs.py

# 3. MTP off must not change the reference stream
build\bin\strata-vk.exe --native MODEL.gguf --tokens 9707 --n 32 --gpu vulkan

# 4. in-pack smoke: ready line, one draft accepted, same greedy stream as off
$env:STRATA_VK_MTP="1"
build\bin\strata-vk.exe --native MODEL.gguf --tokens 9707 --n 32 --gpu vulkan --spec 2

# 5. ledger
build\bin\strata-vk.exe --native MODEL.gguf --max-context 262144 --kv q4_0 --mem-audit ...

# 6. two turns over one process: reused prefix, then an edited prompt (divergence), both with MTP on
```

MTP stays off by default until the verify path is exact; the 2026-12-02 acceptance run accepted no drafts.

## What remains

* The native Hy4 in-pack draft context was created in the 2026-12-02 acceptance run. The cache filter keeps only the
  nextn block; whether the empty SWA half of the paired cache is unused by `graph_mtp` still has no separate
  confirmation.
* The draft window uses absolute positions above `n_ctx` of the draft context. The ring cache accepts them, but this is
  the first run that proves it on this driver.
* The hidden state still crosses to the host for the first row of each observe and for the draft's own chained rows. A
  device-row path (`llama_set_embeddings_nextn_dev` + `llama_batch_ext_set_embd_state_row`) is available in the overlay
  and is what would remove those copies; it is not wired here.
* Bonsai 2.5 `-mtp` was checked from the released GGUF header (`qwen35`, block_count 65, nextn_predict_layers 1), not
  loaded on this machine.
