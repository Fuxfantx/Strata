# Known issues

What is known to be broken, slow or unverified on this branch, with the measurement that says so. Nothing here is a
plan; each line is a fact of the current tree. Where an item was measured on one machine, it says so.

Every number below comes from a run recorded in the document next to it.

## Correctness and coverage

- **Turning the integer dot product off breaks q8_0's mat-mat fallback, not q2_0.** With
  `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`, `test-backend-ops -o MUL_MAT` fails four q8_0 cases that take the mat-mat
  path (`m=16 n=9 k=256` ERR 1.69, `m=2880 n=32 k=2880` 1.42, `m=32 n=509 k=2112` 1.53, `m=64 n=2 k=256 bs=[3,2]`
  1.54) while every q2_0 case passes. The switch is device-wide, so a q2_0 pack - whose attention projections are
  q8_0 - came out as noise (logits correlation 0.003 against the CPU backend). The engine no longer sets it;
  `STRATA_VK_INTDOT_OFF=1` still reaches it for a bisect. [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.
- **The q2_0 prefill crash that rule was written for is not reproduced.** `mm-probe` at the pack's expert shapes
  (`MUL_MAT_ID`, all 512 experts, n = 512 and 2048) computes and verifies; so does a 1024-token prefill of the whole
  model. What does crash is `--prefill 3072`, and it is two separate walls. The first was the reserved output tensor:
  `[n_vocab, n_outputs_max]` with `n_outputs_max` defaulting to `n_batch` is 2.0 GB at 2 048 rows and 3.05 GB at
  3 072, which the backend refuses; the engine now reserves 16 rows, which is all it ever asks for. The second is the
  driver's 65 535-workgroup limit: at 3 072 tokens the GDN materialises a 3072x3072 tensor and its elementwise
  dispatch asks for 73 728 workgroups. The batch ceiling for this model on this device is therefore 2 048.
  [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.3.
- **The grouped matmul is billed per token in the model, not per tile.** The isolated shape charges per expert tile,
  which is why a larger ubatch looked like the way to fill it; in the model the expert phase is 1.96 ms/token at
  ubatch 1 024 and 1.83 at 2 048 (measured by skipping `matmul_id`), so doubling the batch buys 2.5%, not the 10% the
  tile arithmetic predicts. [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.3.

- **Chat answers on the trellis packs are poor, and it is the pack, not the engine.** `Paris is the capital of
  France.` continues normally (`\n\nParis (French pronunciation: [`), while `The capital of France is` stops after a
  space and a 15-token chat prompt answers `n\n`. The test that separates the two: the same prompt on `--gpu vulkan`
  and on `--gpu cpu` returns the **same ids** (Vulkan `77,198`, CPU `77,198`), and the CPU path is llama.cpp's own
  kernels. So the port reproduces the reference; this 1.63-bit-per-weight pack is what behaves that way. No
  higher-precision pack of the same model has been tested here.
- **Pictures are plumbed, not proven.** `strata-vision` encodes, the engine takes `--vision` plus the `.sve` on a
  `GENI` line, and `serve/server.py` drives it: a picture request returns 200 with its image tokens in the prompt.
  What cannot be shown is image *understanding* - the pack's chat answers are degraded on both backends, so an
  answer about a picture cannot be judged. `port/docs/features/VISION.md` §3.4 has the evidence.
- **`BGENI` does not carry pictures.** The multi-slot spelling answers `ERR`; pictures go through the one-at-a-time
  path only.
- **DeepSeek models are refused on purpose** - by the front end (`strata_control/retired.py`) and, since this
  branch's change, by the engine itself, before any tensor is read. The engine is not able to run them.

## Performance

- **`GGML_VK_PERF_LOGGER` misattributes by one node, so its per-name table cannot be used to rank work.** On the Q2
  pack's pp512 it puts `SCALE` first (186 × 2.8 ms = 486-522 ms, 10-13% of the run) and `MUL_MAT_ID_VEC` last
  (96 × 36 us); skipping `scale_f32` outright moves pp1024 by 0.1% (8 071.8 against 8 067.2 ms), so that time belongs
  to the matmul recorded just before it.  The concurrent mode (`GGML_VK_PERF_LOGGER_CONCURRENT=1`) has the same
  mispairing, it only makes the table's sum line up better (104% of total against 118%).  What was usable, while the ablation switch existed, was its wall-clock difference and only for a family whose
  removal does not change the data - skipping `topk_moe` "saved" 25% only because the destroyed routing collapsed the
  expert phase to one tile, and skipping `gated_delta_net` or `swiglu` was *slower* than not skipping. That switch has
  since been removed from the tree; the conclusions it produced stand as recorded in the log.  [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.6.

- **A BF16 tensor costs this driver a fifth of the prefill, and the engine now works around it by converting.** The
  Q2 pack carries 387 BF16 tensors (1.18 GiB); converting them to F16 - exact for weights, since a BF16 mantissa fits
  in F16 - takes pp1024 from 106.2 to 126.4 tok/s with an identical token stream. The engine writes
  `<pack>.f16companion.gguf` (1.41 GiB, about 2 s, beside the pack) on the first load and reuses it.
  `STRATA_VK_NO_COMPANION=1` opts out, `STRATA_VK_COMPANION_DIR=<dir>` moves it, and `--compat` takes precedence.
  Two consequences worth knowing: **a new file appears next to the model**, and the companion is keyed on the pack's
  file name, so two different packs with the same file name would share one cache entry (deleting the file is always
  safe). [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.5.

- **A Qwen3.8-Flash-Next decode token is 2 512 dispatches.** Counted by differencing two `STRATA_VK_PIPE_LOG=1`
  runs (48 layers, 52.3 per layer). When this was measured (2026-11-21) the Q2 pack read 15.25 tok/s, which is 4.37 GiB of weights at 66.6 GB/s
  (62% of the ~108 GB/s the GPU streams) plus about 18 ms of fixed per-dispatch cost. The dispatch count and the
  per-family shares below are properties of the graph and have not changed; the throughput now reads higher, see
  [PERFORMANCE.md](PERFORMANCE.md). The largest single family is
  **483 `mul_mat_vec_bf16_f32_f32`** per token - ten small hyper-connection matvecs per layer, about a fifth of the
  dispatches. Fusing or re-laying those out is the next decoder item; skipping the whole `matmul` family changes the
  wall clock by 1%, because the bytes are in the `mul_mat_vec` family that filter does not match.
  [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.5.
- **Self-speculation cannot pay on these packs.** A 2-row and a 4-row step cost 1.93x and 3.08x a 1-row step
  (132.1 / 210.9 ms against 68.5), i.e. every extra row re-reads the whole weight set. So a verify pass over k drafts
  is not cheaper per accepted token than plain decoding, whatever the drafter's acceptance rate. Splitting the 4-row
  step by family says the same thing from the other side: the dense weights amortise 2.4x rather than 4x, and the
  ~2 000 small dispatches get 1.75x *worse* per row (11.1 ms to 77.9 ms).  On Hy4-Flash-Compact (2026-12-01,
  `--slots 1/2/4 --bench-tg 16` at 1024/f16, `--expert-placement device`) the pre-fix 2438.9 ms two-row step was the
  8x32 prefill tile computing 32 columns for two rows; after the narrow-row kernel fix (UPSTREAM-PATCHES.md) it is
  572.0 ms against 195.4 ms for one row, r(2) = 2.93 and r(4) = 4.10.  Still no pay: the matvec re-reads the weights
  per row, and only a narrow multi-column matvec would change that.
- **Energy per token cannot be measured on this machine.** `\Power Meter(*)\Power` exists in `Get-Counter` and reads
  0, there is no `Energy Meter` counter set, and `root\wmi BatteryStatus` reports `PowerOnline=True` with
  `DischargeRate=0` under AC. Bytes moved per token stands in as the algorithmic-efficiency figure:
  4.37 GiB/token for the Q2 pack, 3.60 GiB for Gyro-S.

- **Single-stream decode on the trellis pack (Gyro-S) sits at the format's floor.** 10.0-10.25 tok/s on 2026-11-19, and every route measured to move it came back
  flat or worse: the codebook path is 6% of a token, the activation hoist was a no-op, residency and rows per
  workgroup are flat, an explicit 4-row unroll was 14% *worse* at one of the three shapes, and replacing the three
  shared windows with direct word reads is neutral once the addresses are right. The wall is the trellis decode rate
  (~47-50 G weights/s, the same number on the matvec, the cooperative mat-mat and prefill's expert phase).
  [PERFORMANCE-LOG.md](PERFORMANCE-LOG.md) §5.4.
- **Prefill still has headroom, and it is kernel efficiency, not the weight layout.** The older claim that this
  kernel set peaks at 85-95 tok/s was superseded on 2026-11-24: the per-thread output tile of the float and
  quantised matrix multiply is a startup setting, and moving it to `8x4` / `8x8` lifted prefill from about 123
  to about 173 tok/s with byte-identical output. What remains short is the multiply itself, which measures
  0.46-0.71 TFLOPS against a roughly 2.7 TFLOPS float peak. [PERFORMANCE.md](PERFORMANCE.md).
- **More than 64 request slots does not fit.** 96 slots fails in `vk::Device::allocateMemory` on this 47.6 GB
  machine. Each slot's context is `n_ctx / N`, so 64 slots at 32k leaves ~512 tokens per request.
- **The two-process CPU+GPU figure is stale.** 29.1 tok/s aggregate (25.3 + 3.8) was measured on the dp4a kernel and
  has not been re-measured since the cooperative path landed.

## Devices

- **The NPU does not open a session from a locally built skel.** `remote_handle64_open` returns `AEE_ERPC (0x200)`
  for every module name, including names in no allow-list, while the QNN stack Microsoft ships for this machine
  (`QnnHtp.dll` + a signed V81 skel, used by GenieX) does work. So the gate is the door, not the hardware: a QNN
  backend would be needed, not a fixed URI. When sessions did open on an earlier driver the path measured 0.34x the
  GPU's decode, so it is not a throughput win either. [features/NPU.md](features/NPU.md).
- **`--lookup` speculation works on Vulkan; the MTP head runs but does not keep the plain text.** The Vulkan `gated_delta_net` kernel implements
  the replay form (pending k/v/gates in bindings 8..10, the kept-token count in binding 11, the keep/commit rule and
  both scalar and KDA gates), and `test-backend-ops -o GATED_DELTA_NET -b Vulkan0 -p 'n_pend='` is **17/17** against
  the CPU. End to end, `--lookup on` on Qwen3.6-35B-A3B decodes the same 8 tokens as plain (`13,198,32,...`). The full
  op run is 98/98: the last four cases (`padded_q`, `permuted_k`) were non-replay shapes where the shader read k with
  q's strides; it now uses k's own `sk1..sk3`. The MTP head used to
  fail on Vulkan: after the head loads, its second context's first queue submit raised
  `vk::Queue::submit: ErrorInitializationFailed` (tested with n=1 and n=8). The trigger was the backend's
  flash-attention path for this graph: with `cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED` on the MTP context the
  native head decoded on Vulkan (Qwen3.6-35B-A3B, 9.6 tok/s at spec 4, tokens `13,198,...`). The head context is a few
  tokens wide per step, so plain attention costs little - and since the Vulkan flash implementation is pruned the
  disable is now unconditional on this backend. The engine runs the head on the target's own backend by
  default (shared nextn layer); `STRATA_VK_MTP_CPU_HEAD=1` keeps the older hybrid placement with a separate CPU model
  beside a GPU target, and a CPU target needs no second load. The head may also be the nextn block the pack carries
  (Hy4-Flash-Compact, Bonsai 2.5's `-mtp` files): with `STRATA_VK_MTP=1` that block is used without `--mtp`, while
  `STRATA_VK_MTP_CPU_HEAD` still needs an external nextn-only file because the in-pack block belongs to the target model.
  The draft context keeps a bounded KV window of the target's type and observes only accepted rows (`features/MTP.md`);
  the 2026-12-02 acceptance run exercised that path (0 drafts accepted, and the stream diverged at token 10). The
  grafted block is also appended after the trunk
  (`n_layer_all += 1`), without which the loader treated the trunk's last block as the MTP slot and the head's
  `blk.<n>.nextn.*` tensors never met the builder (the `nextn.eh_proj` assert). **MTP text is not claimed identical to
  plain, and it depends on the draft length:** on Qwen3.6-35B-A3B, one draft per step (`--spec 1`, or
  `STRATA_VK_MTP_N=1`) ends an 8-token greedy run at `...279,4087` where plain decoding gives `...279,1786`, while two
  and four drafts (`--spec 2`/`4`) give `...1786` on the same prompt. `--spec` is the CLI side of
  `STRATA_VK_MTP_N`; the environment value wins when both are given.
  Batch width alone is not the whole story: padding every MTP verify to three rows left N=1 at `...4087`, and decoding
  the same grafted model with `embeddings_nextn` enabled but drafting off gives plain `...1786`, so neither the target
  graph nor a simple two-row width is the cause - it is the batched matmul rounding on this prompt. Both probes were
  reverted. A rejected-draft fallback was also tried (re-decode the first token alone and discard the batched row), but
  the recurrent cache refused to drop the verify pass from `base` (`seq_rm` false), so it was reverted too. The default
  stays N=1 (fastest) and MTP remains
  opt-in behind `STRATA_VK_MTP=1`; `--lookup` (whose 8-token run matches at every draft length) is the supported
  speculation. The MTP rows in `PERFORMANCE-LOG.md` predate these checks; the 2026-12-02 Hy4 run is the only acceptance
  measurement, and its stream diverges.
- **qwen4exp now supports lookup, and its MTP head runs on Vulkan but does not keep the plain text.** qwen4exp's
  `build_conv_state_at` used to read a bare `[channels, ssm_d_conv-1]` row while a rollback ring allocates
  `[channels, ssm_d_conv-1+n_pend]`, so forcing speculation asserted on that width at the first decode. It now delegates
  to the shared `build_conv_state_replay` while `cparams.rs_replay` is set (both the SSM convolution and the per-layer
  embedding history), and Qwen3.8-Flash-Next-Q2_0 with `--lookup on` decodes the same eight tokens as plain on Vulkan.
  qwen4exp is also in the loader's `mtp_block_supported` list now, and when the graft appends a layer the per-layer
  arrays from the trunk (for example `attention.compress_ratios`, 48 entries) take their missing tail from the head
  GGUF, which carries 49. With that the Q2_0 pack's `--mtp` head loads and drafts on Vulkan (`25,3437,` for the first
  two tokens), but its eight-token run diverges from plain at token 5 (`803` against `6463`), so it stays behind
  `STRATA_VK_MTP=1` like the 35B-A3B MTP and `--lookup` remains the exact path.

- **`--kv-resident` is accepted but has no effect in this engine.** The app and the Terminal pass it for the released
  engine's KV streaming, which this port does not implement. It stays accepted because a saved configuration that names
  it keeps loading; treat resident-KV sizing as not implemented rather than as a tuned default. `--vram-reserve-mib` is
  implemented: its value is added to the automatic expert cache's reserve, so `--cpu-moe --expert-cache auto
  --vram-reserve-mib 2048` keeps 2048 MiB more free than the same command without it.

- **Vulkan flash attention is pruned from this branch: the driver cannot execute the kernel's K/V scan loop.** A
  complete GFXReconstruct capture (with `GFXRECON_CAPTURE_FILE_FLUSH=1`) shows `vkCreateComputePipelines` and the flash
  `vkQueueSubmit` both returning `VK_SUCCESS`; the GPU then does not retire the dispatch for ~17-18 s (a fixed
  watchdog-length wait, independent of KV length and type), and the *next* submit -- a barrier-only host readback --
  returns `VK_ERROR_INITIALIZATION_FAILED`. That return code is not a legal `vkQueueSubmit` result in the spec, so it is
  a post-hang driver failure, not a rejected flash command buffer. A null shader body with the same pipeline layout,
  12 bindings, grid, barrier and readback path completes in <0.5 ms; bisection puts the hang inside the shader's K/V
  scan loop (`flash_attn.comp`, the `for (start_j..end_j)` body), with the prologue and final reductions excluded. The
  captured `flash_attn_f32_f16_f16acc_int8` module is clean under `spirv-val`, and the loop's `barrier()` sites are
  under workgroup-uniform control flow. So the command buffer, descriptors, barriers and submit are excluded: this is a
  driver failure to execute the loop on Adreno Windows 32.0.181.0, not a repo-side shader/API bug. No semantics-preserving
  workaround is known, so the implementation was **pruned on 2026-12-01**: the `flash_attn*` shaders and the backend's
  FA pipelines, push constants, shader-metadata entries and host dispatch are gone (`UPSTREAM-PATCHES.md` has the
  inventory), `supports_op` now reports `FLASH_ATTN_EXT` unsupported on every Vulkan device, and the engine refuses
  `--flash-attn on` with one log line and runs the dense / tiled non-flash path. On the final pruned binary
  `test-backend-ops -b Vulkan0 -o FLASH_ATTN_EXT` reports every case "not supported" (`0/0 tests passed`; that backend
  exits 1 because no case ran, with no crash); on the pre-prune b12870 binary the same run behind the old
  `STRATA_VK_FLASH_UNSAFE` guard exited -1073740791 (0xC0000409) after 26 s with no test result. The CPU flash kernel is
  kept (on this pin `test-backend-ops -b CPU -o FLASH_ATTN_EXT` is 6003/6003, rc=0). Alternate scalar routes were tried
  before the prune: no mask, row splits 1/2, workgroup 128, Br 4/16, Bc 64, shmem staging, no subgroups, f32 accumulator,
  MMQ off/dot2 off, f16 KV, and split-K 2/4/8 (split-K 8 is one KV block per dispatch). Every one still hung for ~16-23 s.
  The cooperative-matrix routes are unavailable: the driver exposes only queue-family-scope `VK_KHR_cooperative_matrix`
  (no 16x16x16 subgroup scope for cm1), and no `VK_KHR_cooperative_matrix2`/`VK_NV_cooperative_matrix2` for cm2. The
  per-KV-block body is the only remaining trigger, so there is no viable in-repo route without a driver fix.
  The smallest next step is a Qualcomm driver report plus a re-test after a driver update; re-evaluating the path then
  means reverting the prune (the removed upstream files are listed in `fetch-llama.ps1`'s `$Prune`), not rewriting it.
  Capture recipe for a vendor report: `VK_LAYER_PATH=<SDK>\Bin-ARM64`,
  `VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct`, `GFXRECON_CAPTURE_FILE=fa.gfxr`,
  `GFXRECON_CAPTURE_FRAMES=1`, `GFXRECON_CAPTURE_FILE_FLUSH=1`, then `gfxrecon-info`/`gfxrecon-convert`. This driver
  has no `VK_EXT_device_fault`, so no vendor crash dump exists.


## Environment

- **`serve/server.py` needs a configuration this checkout does not carry.** It wants `exe`, `args`, `cwd`,
  `tokenizer`, `model_name` (and a `vision` section for pictures). `port/tools/gguf-tokenizer.py` writes the
  tokenizer directory from a GGUF; a run config must be written by hand or by `setup.py`.
- **The picture encoder's directory is under `%TEMP%`.** The server prefers a space-free parent, this repository's
  path contains a space, so it falls back to the system temp directory. On a machine where a binary built from this
  checkout may not write outside the workspace (this one), the encoder cannot write its `.sve` there and the request
  fails with `EACCES`; a space-free junction into the workspace plus `TEMP=<that junction>` works around it.
  [features/VISION.md](features/VISION.md) §3.3.
- **The RenderDoc capture path is validated only up to writing a prefill capture.** `STRATA_VK_RDC_PREFILL=1` with the
  locally found ARM64 RenderDoc DLL wrote a 19 GB capture of the crashing flash prefill and `EndFrameCapture` reported
  success; the file
  was deleted before its pipeline/descriptor state was read, and GFXReconstruct truncates before the failing submit.
  Treat capture writing as working and capture analysis as still open.

### 不在本机范围内：Gyro-S 与 Gyro-M

这两款模型已从本机删除，**后续任何涉及 GS / GM 的验证与调优都跳过**，其他部分照常进行。 之前围绕它们测到的数字仍
留在 `PERFORMANCE-LOG.md` 里作为历史记录，但不再复跑、也不再作为默认路径的依据。 默认建议与文档示例因此只应引用当
前仍在机器上的两款公开模型（Qwen3.8-Flash-Next 与 Qwen3.6-35B-A3B），以及本轮的 Edge0 145B / 120B 工作。

### 改动 `ggml-vulkan-types.h` 后必须整块重编后端（未确认）

给 `vk_device` 增删字段（例如收敛 latent 的管线字段）时，只做增量 `cmake --build` 出现过三种不同的失败形态：F32 夹具
在派发后静默故障、探针在打印任何结果前退出、以及同一改动"有时通过有时不通过"。每次都只有把文件恢复到与头文件一致的
状态才恢复。**推测**（未证实）是头文件改动没有触发全部包含它的翻译单元重编，导致同一结构体在不同 TU 里布局不一致。

因此：改 `ggml-vulkan-types.h` 后请**重编整个后端目标**（例如 `--clean-first` 或先删除对应的对象目录），不要依赖增量
构建的依赖判断。这条在证实之前只作为操作纪律，不作为结论。

### 一个残留的 latent 进程会让后续运行在提交队列时失败

试过把 40 GiB 的专家映射放进设备可见内存之后，紧接着的商品路径验证报
`vk::Queue::submit: ErrorInitializationFailed`，而**结束残留进程后同一命令立即恢复**（`25,15451,369,279,`）。也就是说前一次运行占住的
设备内存没有释放，后一次运行在提交队列时才失败，错误信息并不指向真正的原因。

因此：跑过 latent / 大内存实验之后，先确认没有残留的引擎进程，再做商品路径验证；看到 `ErrorInitializationFailed` 时先查进程，而不是先怀疑代码。
