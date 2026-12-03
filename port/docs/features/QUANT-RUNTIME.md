# Quantization runtime: the quality-report harness

Status: the tools and their tests are in the tree and have been exercised **without a GPU**. No wrapper run has been
recorded on the current pack yet — the GPU slot was held by another measurement while this was written — so this page
documents commands, formats and gates, not results. The parsers were run against the existing probe logs listed under
*Existing evidence*; those numbers are historical and are marked as such.

This is the quality-harness piece of `RUNTIME-TUNING-PLAN.md` 5.12. It answers one question cheaply: *did this plan,
environment switch or layout change move the model?* It needs **no new pack**: both arms load the same shard set, the
reference arm with no plan and no override, the candidate arm with one change.

| file | what it is |
| --- | --- |
| [`port/tools/quant_quality.py`](../../tools/quant_quality.py) | compare two `--dump-logits` dumps: Pearson, RMS, max abs diff, argmax/top-k overlap, per row, JSON + Markdown |
| [`port/tools/quant_runtime.py`](../../tools/quant_runtime.py) | run reference and candidate arms on one engine: `--dump-logits`, `--ppl`, `--mem-audit`, compare, write `record.json` + `report.md` |
| [`port/tools/layout_kernel_report.py`](../../tools/layout_kernel_report.py) | run or parse `hy4c-probe` / `attn-tiled-probe` / `conv-probe`: nmse, cos, max abs diff, time, JSON + Markdown |
| [`port/tools/quant-corpus.txt`](../../tools/quant-corpus.txt) | fixed three-domain PPL corpus (English documentation with code, Chinese prose, tool-call traces) |
| [`port/tools/layout-probe-cases.json`](../../tools/layout-probe-cases.json) | the probe cases: real CSQ8 tensors and the pack's real expert geometry |
| [`port/tests/test_quant_harness.py`](../../tests/test_quant_harness.py) | parsing/comparison tests over synthetic data; no GPU, no model, no engine process |

## The engine, the pack and the corpus

| item | value |
| --- | --- |
| engine | `build\bin\strata-vk.exe` (built by `python port/tools/build-engine.ps1`) |
| pack, first shard | `C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf` |
| pack, second shard | `C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00002-of-00002.gguf` |
| corpus | `port/tools/quant-corpus.txt`, 2375 bytes, SHA-256 `59e809807796e7762b6c8d8f6bddc560daa8e20b28aac8ece333fb4993f850b8` |
| probes | `build\bin\hy4c-probe.exe`, `build\bin\attn-tiled-probe.exe`, `build\bin\conv-probe.exe` |

The wrapper records the pack hash over **every shard**, not just the file named on the command line: the two shard
digests are concatenated in shard order and that string is hashed again (`--no-pack-hash` records `sha256: null`
instead, and the report says so). It also records the engine binary's SHA-256, whether `--help` listed `--quant-plan`
(and the probe's exit code), the corpus hash and the plan hash. A record therefore names the exact bytes that produced
its numbers.

One engine at a time is enforced, not just documented: before the first phase the wrapper asks `tasklist` whether a
`strata-vk.exe` is already running and refuses to start unless `--concurrent-ok` is given. Each phase is its own
process; the four phases run sequentially (reference logits, reference PPL, candidate logits, candidate PPL). On a
platform where the check cannot run, the record carries a warning instead of claiming the slot was free.

### What the two arms are

* **reference**: the engine with no candidate flag and no candidate environment. It inherits the parent environment,
  and every `STRATA_*` variable it inherits is recorded under `settings.parent_strata_env` (a warning says so) — a
  stale `STRATA_HY4C_AFFINE` is visible in the record instead of silently changing both arms.
* **candidate**: the same engine and pack plus every `--candidate-arg` (repeatable) and/or every `--env K=V` override.
  `--engine-arg` flags are given to **both** arms, because they configure the baseline; `--load-mode` is one of those
  and defaults to `mmap`, the mode the plan's harness rows use.

`--plan PATH` is passed to the engine as `--quant-plan` on the candidate arm when the build lists that flag; the
wrapper also sets `STRATA_VK_QUANT_PLAN_DIR` to `<out>\derived` so the companion is written in the run folder. The
engine builds the promoted-tensor companion itself and the loader replaces the same-named tensors; no separate
`apply_quant_plan.py` step is needed. `--compat` remains available for a pre-built companion (for example a new pack)
and is used instead when `--plan` is absent. `--expert-order` with the permutation file is the same document's expert
section. Neither flag exists in the reference command.

Both arms run with `STRATA_VK_HOST_IMPORT=^$` when a plan is given: the automatic imported-host dense arena can reject a
promoted companion at the driver's per-process ceiling and turn the candidate arm into a failed load. This is a placement
choice, recorded in `settings.base_env`, not a precision variable. The plan example promotes only `q_a`/`attn_output`;
the MLA `q_b/kv_a_mqa/v_b` path still assumes the block-quantised type, so a plan that promotes those is refused as an
A/B until that path takes a non-Hy4c weight.

## 1. Compare two logit dumps

`quant_quality.py` reads the engine's raw dump: little-endian f32, `n_vocab` values for one prompt, no header. A file
with several concatenated dumps is read as `rows x n_vocab` when `--vocab N` is given.

```powershell
python port/tools/quant_quality.py reference.bin candidate.bin --vocab 120832 -k 10 `
    --json build\quant\quality.json --markdown build\quant\quality.md
```

Without `--vocab` the whole file is one row. The report carries, per row and over the whole file:

| field | meaning |
| --- | --- |
| `pearson` | Pearson r over the row, from `logit-agree.py`'s `pearson()` (loaded by path, so the two tools cannot disagree) |
| `rms` | root mean square of the differences; `rms_pct_of_std` divides it by the reference row's logit standard deviation |
| `max_abs_diff`, `max_abs_index`, `ref_at_max`, `cand_at_max` | the worst single logit and where it is |
| `argmax_ref`, `argmax_cand`, `same_argmax` | the greedy decision |
| `topk_ref`, `topk_cand`, `topk_overlap`, `topk_ratio` | the top-k sets and how many they share |
| `cosine` | cosine similarity, for a second scale-free view |
| `nan_inf_ref`, `nan_inf_cand` | non-finite counts; if either is non-zero the numeric fields are `null`, not a `nan` that looks like a number |

The default gate is plan 5.4 Q4: Pearson **>= 0.9995** and the same argmax. `--min-pearson none` disables the first
threshold, `--min-topk N` adds a top-k condition, and `--strict` makes a failed gate exit 1. Without `--json` and
`--markdown` the tool only prints the summary; the exit code is 0 either way unless `--strict` is given.

## 2. PPL and divergence on one pack

`quant_runtime.py` builds the whole record described by plan 5.12.3. (That section calls the tool `tools\score_run.py`;
in this checkout it is `port/tools/quant_runtime.py`, because this tree's tools live in `port/tools`.) It always runs both
phases on both arms.

```powershell
# baseline / repeatability: the same pack twice, no plan and no override.
# The record says this is not an A/B; it is the run that proves the process is reproducible.
python port/tools/quant_runtime.py `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --out build\quant-runtime\baseline

# the same pack with the existing affine-codebook sidecar on the candidate arm only.
# Do NOT export STRATA_HY4C_AFFINE in the shell: both arms would inherit it and the A/B would be empty.
python port/tools/quant_runtime.py `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --env "STRATA_HY4C_AFFINE=C:\Users\Fuxfantx\A-Works\DSH Works\Strata\build\hy4c-affine\affine.txt" `
    --out build\quant-runtime\affine-codebook
```

`build\hy4c-affine\affine.txt` is the sidecar `port/tools/hy4-affine-fit.py --emit-engine` wrote for this pack; the
`hy4c-affine-ab.ps1` workflow uses the same switch. If the sidecar is absent, fit it first with the command in that
script; this page does not need a new pack for either arm.

When P0.1's `apply_quant_plan.py` has written the companion for a `quant-plan.json`, the same wrapper records the plan
and loads the companion on the candidate arm only (both paths are the ones plan 5.12.1 names):

```powershell
python port/tools/quant_runtime.py `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --plan "C:\Users\Fuxfantx\A-Works\Hy4-Works\out\plans\p0-promote-two-layers.json" `
    --compat "C:\Users\Fuxfantx\A-Works\Hy4-Works\out\compat\p0-promote-two-layers.gguf" `
    --out build\quant-runtime\p0-promote-two-layers
```

P0.2's expert order goes in the same slot: `--expert-order "C:\Users\Fuxfantx\A-Works\Hy4-Works\out\orders\blk20.hot.json"`,
after that hook exists. A `--plan` without a candidate flag or environment override is recorded and warned about, not
silently treated as an A/B.

Print the exact commands without starting an engine:

```powershell
python port/tools/quant_runtime.py `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --out build\quant-runtime\dryrun --dry-run
```

`--dry-run` resolves the pack, corpus, engine and plan, prints the four engine command lines, and writes nothing. It
does execute `strata-vk.exe --help`, which exits inside the option parser before any device or model is touched.
`--phase-timeout SECONDS` bounds each engine phase; a timeout is recorded as a failed phase instead of waiting forever.

### The exact engine commands the wrapper runs

For the record, and for anyone reproducing a row by hand, these are the four commands (the same engine binary, one at
a time, absolute paths as above). `--dump-logits` is the same flag as `--logits-file`.

```powershell
build\bin\strata-vk.exe --native "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --gpu vulkan --load-mode mmap --max-context 1024 --kv f16 --tokens 9707 --n 1 `
    --dump-logits "build\quant-runtime\baseline\reference.logits.bin" --mem-audit

build\bin\strata-vk.exe --native "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --gpu vulkan --load-mode mmap --max-context 1024 --kv f16 `
    --ppl port\tools\quant-corpus.txt --ppl-chunk 16 --ppl-chunks 0 --mem-audit
```

The candidate commands add the candidate flags (`--compat` with the companion path and/or `--expert-order` with the
permutation file) and/or the environment. `--ppl-chunks 0` scores every complete 16-token window of the corpus;
`--ppl-chunks 4` is a smoke run over the first 64 tokens and does not reach the Chinese or tool-call domains.

### Token and ledger gates

Q3 and Q8 are single-number gates, so the wrapper can gate them:

```powershell
# Q3 at 1024/f16: the token must stay 15548
python port/tools/quant_runtime.py --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --tokens 9707 --n 1 --max-context 1024 --kv f16 --expect-token 15548 --out build\quant-runtime\q3-1024-f16

# Q3 at 262144/q4_0 and Q8's ledger: token 15176, ledger total 40,941.2 MiB (plan 5.4 Q8)
python port/tools/quant_runtime.py --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --tokens 9707 --n 1 --max-context 262144 --kv q4_0 --expect-token 15176 `
    --expect-ledger-mib 40941.2 --ledger-tolerance-mib 1.0 --out build\quant-runtime\q3-q8-262144-q4_0
```

The 262144 run loads a 40.9 GiB ledger; do not start it while the slot is in use, and do not quote it as a pass until
the load is clean. The `--expect-*` flags are off by default; without them the token and the ledger are recorded and
compared between arms, not gated.

### What the record contains

`build\quant-runtime\baseline\record.json` (and the same file under each run folder) carries, at the top level:

| section | fields |
| --- | --- |
| `tool`, `version`, `label`, `status`, `started_utc`, `finished_utc`, `seconds` | identity and wall time |
| `engine` | `path`, `sha256`, `help_exit_code`, `help_lists_quant_plan` |
| `pack` | `path`, `bytes`, `sha256` (over shards), `shards[]` (`path`, `bytes`, `sha256`), `sha256_method` |
| `plan` | `path`, `bytes`, `sha256`, `recorded_only`, `note`; `path: null` when no plan was given |
| `corpus` | `path`, `bytes`, `sha256` |
| `settings` | tokens, n, gpu, kv, max-context, load-mode, ppl-chunk, ppl-chunks, mem-audit, candidate env, candidate args, engine args, inherited `STRATA_*` |
| `reference`, `candidate` | per phase: command line, exit code, seconds, log path; logits phase: `token`, `tokens[]`; PPL phase: `ppl`, `tokens_scored`, `chunks`, `chunk`, `corpus_tokens`, `corpus_bytes`; `ledger` |
| `comparison` | the full `quant_quality` summary and per-row report, PPL delta and percent, token same/different, ledger total/kv/scale-plane deltas |
| `gates` | per-check result: `token_unchanged`, `pearson`, `argmax`, `ppl` (recorded, not gated), `ledger`, plus the optional `expected_token` and expected ledger total |

`report.md` is the Markdown mirror: provenance, the two arms' token/PPL/ledger, the divergence table, the gate table and
the four command lines. `quality.json` / `quality.md` are the standalone per-row comparison report. One log per phase
sits beside them (`reference.logits.log`, `reference.ppl.log`, `candidate.logits.log`, `candidate.ppl.log`).

### PPL is recorded, not gated yet

Plan 5.4 Q5 and TASKS A8: PPL is recorded **but not quoted as a gate until P1 passes**. A per-domain difference below
1% is noise on this harness. The record therefore marks `gates.checks.ppl.pass` as `null` with that note; it never fails
a run on PPL. The wrapper reports the delta and the percent so a trend is visible, and the decision rule stays with P1.

## 3. Layout and kernel probes

`layout_kernel_report.py` runs `hy4c-probe` and `attn-tiled-probe` on a handful of real tensors/blocks, or parses their
existing output. It never invents a field: `hy4c-probe` does not print cos, so those rows have `"cos": null`;
`attn-tiled-probe` does not print nmse, so its rows have `"nmse": null`; `conv-probe` is the one that prints cos.

### Parse existing output (no GPU)

```powershell
python port/tools/layout_kernel_report.py `
    --log probe-all.log --log probe-final.log --log build\hy4c-real.out `
    --log build\bin\dtile1.out --log build\probe-base-csq4-n33.txt `
    --log build\dbg.out --log build\p.out `
    --out build\layout-kernel\parsed-logs
```

The tool accepts UTF-16LE logs written by PowerShell redirection and UTF-8 logs written by the probes, normalises CRLF,
and reports one row per parsed case with the source file. On this checkout that command parses 3 hy4c cases, 12
attention cases and 2 conv cases; one historical `long16` row in `probe-all.log` is `FAIL` and stays `FAIL` in the
report. That is the point: the report says what the file says.

### Run the cases (only when the slot is free)

```powershell
# see the exact probe commands first; this reads the pack header for the tensor offsets and starts nothing
python port/tools/layout_kernel_report.py --run --dry-run `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf"

python port/tools/layout_kernel_report.py --run `
    --pack "C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf" `
    --out build\layout-kernel\real-tensors
```

The case file [`layout-probe-cases.json`](../../tools/layout-probe-cases.json) has eight cases:

* three **real** CSQ8 dense tensors from this pack — `blk.0.attn_q_a.weight` (k=3072, m=1024),
  `blk.0.attn_q_b.weight` (k=1024, m=8192), `blk.0.attn_kv_a_mqa.weight` (k=3072, m=576). The wrapper resolves each
  tensor's codes offset and its `.scale` companion plane from the GGUF header and refuses to run if the scale plane does
  not immediately follow the codes or its size does not match `(k/512) * m * 4`. On this pack the dry run resolves
  `blk.0.attn_q_a.weight` to codes `@147999232` and scales `@149178880`, the same offsets the earlier real-tensor probe
  printed;
* three routed-expert cases on the pack's **real geometry** — CSQ4 hot (160 experts), VQ4_128 warm (160), VQ4_64 cold
  (192), all k=1536, m=1536, `--use 16`, `--act-rows 1`, `--repeat 300`. Their codes are synthetic because
  `hy4c-probe` refuses `--from-file` together with `--ids` (the probe's own rule); the shapes are the pack's;
* two attention cases, `attn-tiled-probe --case all` with an f16 cache and with a q4_0 cache.

A probe that is missing is a recorded skip, not a crash. The report's summary counts cases, failures, the worst nmse,
the best us/op, the worst attention max-abs difference and the worst ms/eval; a probe process that produced no case is
listed under its own section. `--strict` exits 1 when a parsed case failed or a probe run produced no case; without it
the exit code only reports that the report was written.

### What the probes print, and what passes

`hy4c-probe` returns 0 when `nan == 0 && nmse < 1e-6`; the report uses that same condition. Its historical class on the
dense Hy4c path is nmse 5e-14 .. 1.2e-12 with 0 NaN, and `build\hy4c-real.out` records 1.145e-12 on the real
`blk.0.attn_q_a.weight` tensor. `attn-tiled-probe` prints its own `PASS`/`FAIL` per case; the report repeats that
verdict. `conv-probe` prints nmse and cos per kernel variant and has no pass condition of its own; its cos is the number
the report carries.

## 4. Gates and the command that produces each

| gate | plan | command | candidate must show |
| --- | --- | --- | --- |
| Q3 | 5.4 | `quant_runtime.py --tokens 9707 --n 1 --expect-token 15548` at 1024/f16 and `--expect-token 15176` at 262144/q4_0 | same token as the reference; with `--expect-token`, that exact id on both arms |
| Q4 | 5.4 | `quant_runtime.py` (its default gate) or `quant_quality.py --vocab N` | Pearson >= 0.9995 and the same argmax |
| Q5 | 5.4 | `quant_runtime.py --ppl-chunk 16 --ppl-chunks 0` | recorded PPL delta; **not gated** until P1/A8 |
| Q6 | 5.4 | `layout_kernel_report.py --run` (no kernel case remains: the dp4a case was removed with the closed row) | **no candidate kernel exists, so this gate has no arm today (the dp4a row was dropped, H21 is closed).** If one is ever built: kernel time within 5% of the uniform-line probe on the same shape, and at least 20% faster than the f32-codebook kernel before it becomes default |
| Q8 | 5.4 | `quant_runtime.py --max-context 262144 --kv q4_0 --expect-ledger-mib 40941.2` | ledger total within the tolerance; the record also carries the scale-plane figure, which Q8 expects to stay 1,149.6 MiB |

Q0-Q2 and Q7 are encoder-side gates and are not this harness's rows.

## 5. Tests

```powershell
python -m unittest discover -s port/tests -p "test_*.py"
python -m pytest port/tests/test_quant_harness.py -q
```

The file covers the comparison maths (identical vectors, a known shift, a changed argmax, partial top-k, NaN handling,
multi-row splits, row-count and byte-length errors, the `logit-agree.py` reuse, the gate and both renderers), the
engine-output parsers (PPL lines, generated-token lines, both ledger total forms, the `--help` flag probe, `tasklist`
output, sharded pack hashing), an integration run of `quant_runtime.main()` with the subprocess layer replaced by a stub
that writes synthetic dumps (record, quality files, gates, plan recording, candidate-only flags) and a failure path, and
the probe parsers
(hy4c metric/bench pairing, attention PASS/FAIL and dispatch time, conv variants with cos, UTF-16/CRLF logs, tensor
offset resolution and its refusals, command building, report rendering, `--log` mode). Nothing in the tests starts an
engine, touches a GPU or needs a model.

## 6. Defensive notes

* **`--ppl` window size.** The engine completes at `--ppl-chunk 8`/`16` and the process stops at chunk 32 or more
  (`RUNTIME-TUNING-PLAN.md` 2.2 item 3). The wrapper defaults to 16 and should keep doing so until the limit is
  re-measured. A stopped run leaves `status: failed`, no PPL and no comparison; it is not silently retried.
* **PPL is not a stream.** `--ppl` scores independent, non-overlapping windows of `--ppl-chunk` tokens; a window is not
  conditioned on the previous one. Two runs are comparable only with the same corpus, chunk size, window count, context
  and KV type. The corpus token count is whatever the engine printed as `ppl: N tokens`, recorded per arm.
* **One row per dump.** `--dump-logits` writes the prefill's last logits for one prompt. Per-row reporting exists for
  concatenated dumps; the wrapper always compares one row (its `--tokens` prompt), so `quant_quality.py --vocab` is the
  tool for multi-prompt files.
* **Hashing is the slow part before the GPU.** The pack record hashes both shards (about 62 GB here) on every run. That
  is deliberate for a record; `--no-pack-hash` skips it and the record then says `sha256: null` rather than pretending.
* **Same pack, same engine.** Reference and candidate differ by the candidate flags and/or the candidate environment
  only. If the engine binary changes between arms, the record cannot tell you; rebuild before both, not between them.
* **Load mode is part of the baseline.** Both arms use `--load-mode mmap` by default, the mode the plan's harness rows
  use. It changes load time and the ledger, so keep it fixed or rerun both arms; `--load-mode direct` is the engine's
  own default and is available when a row calls for it.
* **The ledger is not a quality number.** Totals move with context, KV type, placement and the plan's layout. Compare
  like-for-like rows, and use `--expect-ledger-mib` only for a run whose expected total is written down (Q8).
* **The plan is applied by the engine.** `--quant-plan` builds the promoted-tensor companion in `<out>\derived`; the
  wrapper records the plan hash and the resolved companion. `--compat` is the alternative for a pre-built companion.
  The reference arm always stays the plain base pack.
* **The harness has a passing smoke record.** `build\quant-runtime\smoke6` is a plan A/B (q_a/output to f16) with
  status ok, Pearson 0.9999993, token 15548 and a PPL delta; the PPL absolute value is high because A8 still fails, so
  only the delta is used. A plan that promotes MLA `q_b/kv_a_mqa/v_b` is not a valid A/B yet.

## Existing evidence (historical, not re-measured here)

These rows are what the parsers were checked against; they are not a run of the new wrapper.

| source | probe | case | result |
| --- | --- | --- | --- |
| `build\hy4c-real.out` | hy4c | CSQ8 real `blk.0.attn_q_a.weight`, k=3072, m=1024 | nmse 1.145e-12, max abs 2.098e-05, 0 nan |
| `build\bin\dtile1.out` | hy4c | CSQ4, k=1536, m=17, n=40 | nmse 2.157e-14, 0 nan |
| `build\probe-base-csq4-n33.txt` | hy4c | CSQ4 ids, 160 experts, 33 tokens, use 16 | nmse 1.736e-13, 0 nan |
| `probe-final.log` | attention | `prefill64`, f16 | max abs vs host 1.624e-07, 0 of 1048576 outside 2e-4, PASS |
| `probe-final.log` | attention | `long16`, f16 | max abs vs host 1.437e-07, PASS |
| `probe-all.log` | attention | `long16`, older build | max abs vs host 4.945e-01, FAIL — kept as a FAIL |
| `build\dbg.out` | conv | `mm` and `f16` on [8 8 16 1] | nmse 9.154e-15 / 5.041e-07, cos 1.0000000 / 0.9999997, 107.4 / 114.9 us/op |

## See also

* [`TASKS.md`](TASKS.md) — what remains (P0.4/P0.5); the harness rows left the table when the harness was smoke-tested.
* [`MTP.md`](MTP.md) — the same one-record-per-measurement discipline for the MTP matrix.
* [`../USAGE.md`](../USAGE.md) section 4 — which readings are trusted, and section 5 — the gates before a commit.
