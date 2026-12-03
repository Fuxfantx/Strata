# Quant plan: per-tensor precision, layout and expert order at load

`--quant-plan FILE` (or `STRATA_VK_QUANT_PLAN`) is the opt-in runtime infrastructure the Hy4c quantization work needs
before a new int8 pack is worth encoding.  `--expert-order FILE` is an alias for the same document when it holds only
the `experts` section (plan 5.12.2's spelling); the two flags cannot be combined.  It makes four decisions *before*
`llama.cpp` allocates a weight buffer:

- a tensor-name regex gets an effective type (`f16`, `q8_0`, `f32`, or the pack's own) that is materialised as a real
  weight buffer of that type;
- the CSQ codebook can be the pack's, a fitted affine line, or the int8-level table of a new pack;
- the layout tag (`v1`, `int8`) is recorded and validated at load;
- the routed-expert ids can be permuted or re-tiered per layer, without copying a weight.

The plan is **default-off**.  With no plan, the text path, the production q4 cache and every measured baseline are
unchanged.  An invalid plan fails the load with the rule and line that are wrong: a silently ignored plan would read
as a measurement.

This page records the workflow, the interfaces, the runtime gates and what remains for the BF16 -> int8 pack.  The
quality gates for the encode itself are Q0-Q8 in `C:\Users\Fuxfantx\A-Works\Hy4-Works\RUNTIME-TUNING-PLAN.md` 5.4;
this page names how each is exercised after the pack exists.

## 1. What it is for

A candidate pack is only useful if one tensor or layer can be varied, and the result scored, without editing source
between runs.  Four measurements become one command each:

| measurement | how |
|---|---|
| promote a sensitive layer to `f16` or `q8_0`, leave the rest | one rule in the plan; the engine builds a derived companion and the loader picks the target type's buffer |
| A/B a codebook (pack float vs affine line vs int8 levels) | `codebook` in the plan; the loader installs the table before any weight is read |
| reorder experts by routing frequency (H9) | the `experts` section; only the tier tables change, no weight is copied |
| probe a layout on real tensors | `layout` in the plan plus `hy4c-probe` / the attention probe on the same pack (the probe script is separate) |

## 2. Schema

```json
{
  "version": 1,
  "description": "promote layer 1 q_a/output to f16, keep everything else, affine csq4 codebook",
  "codebook": "affine",
  "affine": { "csq4": [-1.743658, 1.221945] },
  "layout": "v1",
  "rules": [
    { "pattern": "^blk\\.1\\.attn_(q_a|q_b|kv_a_mqa|v_b|output)\\.weight$", "type": "f16" },
    { "pattern": ".*", "type": "keep" }
  ]
}
```

An `experts` entry is a separate feature and is shown in section 2.2: `"perm"` must hold all 512 global ids for this
pack (a bijection), and a `retier` entry carries the three tier lists in physical slot order.

`version` is `1`.  `rules` may be empty when only `experts` is used, and the other way round.  A plan with neither is
refused. The MLA q_b/kv_a_mqa/v_b promotion is also refused in practice: their fused path still assumes the block-quantised type, so the example stops at q_a/output until that path takes a non-Hy4c weight.

### 2.1 `rules`

| key | values | meaning |
|---|---|---|
| `pattern` | regex (ECMAScript) | searched anywhere in the GGUF tensor name; the **first matching rule wins**, so a specific promotion is listed before a broad default |
| `type` | `keep` (default), `f16`, `q8_0`, `f32`, or a type name the pack itself uses | effective weight type.  The four Hy4c types can be named to keep them explicitly; converting *into* one is refused because the loader has no encoder for them |
| `codebook` | `pack` (default), `affine`, `int8` | the table the CSQ types decode with |
| `layout` | `v1` (default), `int8` | format tag |
| `scale` | `block` (default, and the only accepted value) | one f32 scale per 512-weight block.  `row` / `channel` are refused until the format carries them (the new-format plan) |
| `affine` | `[a, s]` | the line `level(k) = a + s*k` for this rule's type; overrides the plan-level pair |
| `note` | string | copied to the log |

Top-level `codebook`, `layout`, `scale` are the defaults for rules that do not set one.  `affine` at the top level is
either `[a, s]` (both CSQ types) or `{ "csq4": [a, s], "csq8": [a, s] }`.

Only tensors whose name ends in `.weight` are eligible.  A broad pattern also matches the `<name>.scale` companions;
those are counted as `skipped`, not promoted.  A rule that matches nothing is printed with a `no match` note and the
load continues (an A/B whose two arms are identical then says so in the report); a plan that cannot be *parsed* or
whose decisions contradict each other fails the load.

`--expert-order` accepts the same document, a bare array of expert entries, or one entry object; `mode` also takes
`permutation` (for `permute`) and `reorder` / `remap` / `tier_remap` (for `retier`).  A rule that the engine cannot
resolve is an error, never a comment.

### 2.2 `experts`

| key | meaning |
|---|---|
| `layer` | a block number, or `"*"` for every block with an expert table |
| `mode` | `permute` or `retier` |
| `perm` | permute only: exactly `n_expert` global ids (`order` is accepted as an alias).  Logical expert `g` is served by the pack expert at `perm[g]` |
| `hot` / `warm` / `cold` | retier only: the global ids in **physical slot order**, either as three keys or inside a `tiers` object.  `hot[j]` is the expert served by local row `j` of the hot stack |

`permute` is an exact relabeling: the graph gathers the router's score rows and its selection bias by the same map,
and the tier tables are permuted with it, so a selected logical id still finds its own pack expert.  The result is
**bit-identical** to the run without the plan when both arms use the same router kernels: the inserted GET_ROWS breaks
the Vulkan backend's single-dispatch TOPK_MOE fusion on that layer, so R4 sets `GGML_VK_DISABLE_FUSION=1` on both arms.
With fusion left on, the token must still match but the logits can differ by the fused-vs-unfused arithmetic.  (The one
other theoretical exception is an exact tie between two expert scores, where the top-k tie order can differ; the set of
experts and their weights are still the same.)  `perm` that is not a bijection over `0..n_expert-1` is refused.

`retier` rewrites which tier owns each global id and which local row serves it.  It changes no weight: on a pack whose
stacks were not written in that order, the expert served for a moved id is the one that sits in the named slot.  That
is a routing/divergence experiment on the current pack, and the frequency-ordering A/B on a repacked pack whose rows
follow the intended order.  Widths must match the layer's own tier widths (a wildcard line skips the in-pack nextn
block, whose hot stack is 512 wide).

A permuted layer also adds one I32 graph input of `n_expert x n_tokens` (2 MiB at a 1024-token prefill, 2 KiB per
decode token for 512 experts); it is an input, not a weight copy, and the H3 ledger shows it under the compute/runtime
side rather than the model buffers.

## 3. Load order

1. `Engine::prepare_quant_plan()` parses the plan, opens the GGUF header and resolves every rule (name, source type,
   target type, byte counts, codebook group, expert arrays) **before the model is loaded**.
2. Promoted tensors are written as an ordinary companion GGUF next to the pack,
   `<stem>.quantplan-<hash>.gguf`, built from the pack's own bytes by `vk-companion.cpp`.  The loader's existing
   multi-file path then gives the target type its own buffer selection and byte size.  The companion is cached by the
   hash of the plan text plus the pack size and rebuilt when either changes.
3. The codebook/layout decisions are published through the variables the loader already reads:
   `STRATA_HY4C_AFFINE` (a path to a one-line-per-type table) and `STRATA_VK_HY4C_LAYOUT`.
4. The resolved record is written as `<stem>.quantplan-<hash>.resolved.txt`; it lists the codebook/layout decisions
   and every expert line.  When the plan carries an expert section, the same file is published as
   `STRATA_VK_EXPERT_PLAN` and `hy4flash.cpp` applies it after it has read and verified the pack's tier split.
5. The H3 ledger (`--mem-audit` / `STRATA_VK_MEM_AUDIT=1`) reports the committed bytes as usual, with a
   `quant plan:` note naming the plan (the engine sets `STRATA_VK_QUANT_PLAN_TAG` for it).  The [quant-plan] line is
   the plan's own estimate; the ledger is the authority.
   Promotion adds bytes to the resident-set estimate the tier placement uses, so the budget arithmetic sees them.

Artifacts go to `STRATA_VK_QUANT_PLAN_DIR` when set, else `STRATA_VK_COMPANION_DIR`, else beside the pack.
`--dry-run` resolves, logs and writes nothing.  If the chosen directory is not writable and the caller did not name it,
the engine falls back to `<cwd>/build/quant-plan` and then to the per-user temp tree (`<temp>/strata-quant-plan`), because
a pack on a read-only share is the case the fallback exists for.  An artifact that cannot be written completely (the
promoted-tensor companion, the affine codebook table, the resolved record) refuses the load instead of running with a
partial plan.

## 4. What promotion means on the current pack

The Hy4 pack stores 2-3 bit codes and an f32 scale.  Decoding them to `f16` keeps the pack's own decoded values, so
promotion on the *current* pack is a **format A/B on identical weights**: it isolates what the CSQ/VQ kernel adds from
what the quantizer already lost, and it validates the load/ledger/divergence path.

It is not a precision recovery.  A true "this layer should be f16" quality comparison needs the BF16 source; the
quantizer writes a BF16-derived companion for that tile, and the engine loads it through `--compat` while the plan
carries the codebook/expert decisions.  That split is deliberate: the engine cannot manufacture precision the pack
does not carry.  The conversion itself holds the source bytes, an f32 row copy and the target at once, so it is sized
for a layer class; promoting the 3.7 GiB `output.weight` head means a multi-GiB temporary peak and should be its own run.

Byte effect: a promoted tensor's target size is `ggml_row_size(target, ne0) * rows`.  For example a 3072-wide,
3072-row CSQ8 tensor is 2.25 MiB in the pack and 18 MiB as f16 (+15.75 MiB); a whole 41-layer dense class is far more.
The example rule in this page (block 1's five attention projections) is **15.6 MiB -> 81.4 MiB, +65.8 MiB** on this
pack, so it is a one-layer experiment.  The 262144/q4_0 configuration has 530.8 MiB of headroom against the 40.5 GiB
cap (plan 5.11), so promotion experiments at that context must be small classes or must take the headroom into account.
The engine logs the estimated delta before the load and adds it to the placement estimate, but the *tier* estimate still
splits the extra as one number: promote dense tensors for the A/B, not a whole expert class, unless the H7 tier
arithmetic is recomputed by hand.

## 5. Codebook and layout

The kernels hold **one codebook per type per process**, not one per tensor.  The plan therefore reduces all codebook
requests to a per-type decision:

- `pack`: the float table the pack carries (the default);
- `affine`: `level(k) = a + s*k` installed as a straight line, the same table `hy4c-probe --affine-csq4/8` measures;
- `int8`: the new pack's integral levels.  The plan validates the 5.5 loader invariant before the load: 4 (CSQ4) or 8
  (CSQ8) levels, each integral, in `[-127, 127]`, gcd 1.  Without `hy4f.csq.int8 = 1` in the pack the run is still
  allowed and logs that it measures the table/layout decision, not an int8-encoded pack.

Two different codebooks for one type is refused.  A rule that names only some tensors of a type still changes every
tensor of that type; the log says how many unnamed tensors of that type the decision also decodes.  Per-tensor tables
need a kernel/layout change and are not in this format.

`layout: int8` requires the integral level table and `codebook: int8`; it also refuses the affine line.  No LUT dp4a
kernel is queued (the engine-side row was dropped and H21 is closed), so the loader records and validates the layout
and runs the existing f32-codebook arithmetic on the same integral values, and says so in the load log.

## 6. Commands

Build first (one build; see `port/docs/USAGE.md` section 5):

```powershell
python port/tools/build-engine.ps1
```

Dry run, which resolves and logs the plan without touching a file:

```powershell
$Pack = 'C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf'
build\bin\strata-vk.exe --native $Pack --quant-plan port\tools\quant-plan.example.json --dry-run
```

A baseline and a candidate run, one engine at a time:

```powershell
build\bin\strata-vk.exe --native $Pack --tokens 9707 --n 1 --max-context 1024 --kv f16 --logits-file build\qp-base.bin --mem-audit
build\bin\strata-vk.exe --native $Pack --tokens 9707 --n 1 --max-context 1024 --kv f16 --quant-plan port\tools\quant-plan.example.json --logits-file build\qp-f16.bin --mem-audit
python port/tools/logit-agree.py build\qp-base.bin build\qp-f16.bin -k 5
python port/tools/logit-diff.py  build\qp-base.bin build\qp-f16.bin --k 10
```

The long-context reference token set is `--max-context 262144 --kv q4_0 --tokens 9707 --n 1`; the accepted baseline
is 15176 (f16 KV: 15548), nothing about a plan changes those expectations.  For PPL use `--ppl` on a fixed corpus with
`--ppl-chunk 16`, and record the file's hash in the run record.

An expert remap is one more flag on the same command.  This writes an identity permutation for layer 1, which is the
reversible plumbing test (real frequency plans come from the routing trace, in the same format):

```powershell
$identity = [ordered]@{ version = 1; experts = @(@{ layer = 1; mode = 'permute'; perm = (0..511) }) }
$identity | ConvertTo-Json -Depth 5 | Set-Content build\qp-identity.json -Encoding utf8
$env:GGML_VK_DISABLE_FUSION = '1'   # both arms: the gather disables the fused TOPK_MOE on that layer
build\bin\strata-vk.exe --native $Pack --tokens 9707 --n 1 --max-context 1024 --kv f16 --expert-order build\qp-identity.json --logits-file build\qp-identity.bin --mem-audit
Remove-Item Env:GGML_VK_DISABLE_FUSION
```

The affine table can also be supplied by hand for a probe-scale A/B, without a plan:

```powershell
$env:STRATA_HY4C_AFFINE = 'build\affine.txt'
```

## 7. Acceptance gates

### 7.1 This infrastructure (runtime, before a new pack)

| gate | test | pass |
|---|---|---|
| R0 | no plan, current pack, 1024/f16 and 262144/q4_0 | tokens 15548 / 15176, logits file bit-identical to the pre-change run |
| R1 | plan whose rules all say `keep` | loads, logs 0 promoted, token unchanged |
| R2 | one f16 promotion (a dense layer, not a whole expert class) | loads, ledger delta equals the plan estimate within 1%, token/logits recorded against R0 |
| R3 | one q8_0 promotion | loads, ledger delta matches, token/logits recorded |
| R4 | identity `permute` on one layer, `GGML_VK_DISABLE_FUSION=1` on both its arms | token and logits **bit-identical** between the two arms (the gather disables the fused TOPK_MOE for that layer, so both must run unfused to compare arithmetic) |
| R5 | `retier` on one layer | loads, PPL/divergence recorded, unset restores R0; no weight copy in the ledger |
| R6 | malformed plan (bad regex, wrong perm size, conflicting codebooks, `scale: row`) | load fails with the rule and line; no model runs |
| R7 | `--dry-run` with a plan that promotes | no companion, affine or expert file is written |
| R8 | `--mem-audit` with a plan | the `quant plan:` note names the plan and the categories reflect the promotion |

### 7.2 The pack gates Q0-Q8 (plan 5.4), and where this runtime touches them

| gate | how this runtime exercises it |
|---|---|
| Q0 | offline: the encoder reproduces the stored pack's relL2/cosine from BF16.  The runtime is not involved; a plan can only be applied after Q0 passes |
| Q1 | offline two-arm level cost.  The winning per-tensor choice becomes a plan rule (`type` keep or a target type) |
| Q2 | `hy4c-probe` with the int8 codebook, dense and `--ids`.  The plan's `layout: int8` is the load-side validation of that same level table; the probe itself takes its table on the command line |
| Q3 | model token at 1024/f16 (15548) and 262144/q4_0 (15176) with the new pack and an all-`keep` plan; a promoted-layer plan records which token moved, per class |
| Q4 | `--dump-logits`/`--logits-file` against the current pack; the promoted-layer run is the attribution tool when Pearson drops |
| Q5 | `--ppl` on the fixed corpus, one engine at a time; the plan file and pack hash go into the run record |
| Q6 | kernel time on the recorded layout-probe shapes (`QUANT-RUNTIME.md` §3); **no candidate kernel exists today**, so this gate has no arm (the dp4a row was dropped, H21 is closed) |
| Q7 | encode determinism: offline |
| Q8 | `--mem-audit` at 262144/q4_0: 40,941.2 MiB total, 1,149.6 MiB scale planes, 734.5 MiB hot+warm, within noise.  An all-`keep` plan must not move the ledger |

A plan that cannot be reproduced from its record (plan file, pack SHA, token, PPL, divergence, ledger, probe time) is
not accepted.

## 8. What remains for the BF16 -> int8 pack (separate task)

- The encoder writes `hy4f.csq.int8 = 1`, integral per-type levels from BF16, the same 512-weight blocks and the same
  `.scale` planes.  The plan validates the markers but cannot create them.
- The LUT dp4a kernel that would turn `layout: int8` into a faster path was dropped before implementation and H21's
  int8 cooperative-matrix alternative is closed as slower than dp4a, so no kernel is queued.  The engine decodes the
  integral table with the f32-codebook arithmetic; that is correct but not faster.
- The VQ fitter (plan 5.6) is needed before warm/cold experts can be moved between tiers with a real requantization;
  `retier` tests the routing and measures divergence today, but a quality claim needs the repacked weights.
- A true per-tensor f16 promotion from BF16 is the quantizer's sidecar.  The engine loads it through `--compat`; the
  plan carries the codebook/expert decisions for that run.  Do not combine `--compat` with a plan that promotes (the
  load refuses it) because two companions would claim the same tensor names.
- Per-tensor codebooks need a kernel/layout change.  The current A/B is per type.

The plan is opt-in and default-off, and every run in this page is a text-only run: `STRATA_VK_MTP` is unset (MTP off)
so a quality number is the plain text path.

## 9. Files

| file | role |
|---|---|
| `port/engine/vk-quant-plan.h` / `.cpp` | parse, resolve against the header, log, write the resolved record and expert sidecar |
| `port/engine/vk-engine-load.cpp` | `Engine::prepare_quant_plan()`, the companion and environment publication, the ledger delta in the placement estimate |
| `port/engine/vk-companion.cpp` | converts CSQ/VQ/... to `f16`/`q8_0`/`f32` using the pack's codebooks and scale planes |
| `port/llama-overlay-vanilla/src/models/hy4flash.cpp` | reads `STRATA_VK_EXPERT_PLAN`, applies permute/retier to the tier tables |
| `port/llama-overlay-vanilla/src/llama-graph.cpp` | gathers the router score rows and selection bias for a permuted layer |
| `port/tools/quant-plan.example.json` | the example above |

## 10. Status in this working tree

The engine and overlay changes are **source complete and not built**, because the GPU/build slot belonged to another
measurement while this was written.  The text-only checks that can run without a build are green:
`python port/tools/check-overlay.py` (159 files, 0 differing), `python port/tools/check-encoding.py` (0 damaged) and
`python port/tools/audit-docs.py` (0 problems).  R0-R8 and the plan's Q-gates wait for the slot; the build command is
the one in section 6.

