# 调优计划：Qwen3.8-Flash-Next Q2_0、Edge0 145B/120B、Hy4-flash-Uncensored-Compact

**状态：计划（2026-11-28 起）。** 本页只排方向和顺序，不写没有测量的数字。所有数字都能在
[`PERFORMANCE.md`](PERFORMANCE.md)、[`PERFORMANCE-LOG.md`](PERFORMANCE-LOG.md)、[`KNOWN-ISSUES.md`](KNOWN-ISSUES.md)
或 `features/` 下的对应文件里找到出处；本页引用它们，不重复它们。

三条规则（沿用 `README.md` 的两条，加一条本页自己的）：

1. **没有本机测量的数字不写进结论。** 假设写成假设。
2. **默认路径不变。** 每个新行为都挂在默认关闭的开关后面，先 A/B，再决定默认；能改变文本的改动一律拒绝。
3. **先仪表，后改动。** 没有可信的分项计时，任何"某个 kernel 慢"的判断都只是线索（第 1 节）。

---

## 0. 当前基线

| 模型 | 包/形态 | 引擎侧状态 | 基线数字（本机，当前默认） |
| --- | --- | --- | --- |
| **Qwen3.8-Flash-Next Q2_0** | 单个 GGUF，66 GB 下载，`q2_0` 投影与专家 + f16 注意力投影 | Vulkan **L2**（dequant + 整数点积 mat-run、`mul_mat_vec_id` 都在） | prefill `--bench-pp 512` **~173 tok/s**（2048：155-183）；decode 单流 8K 上下文 **17-22 tok/s**，262K 上下文 21-22 |
| **Edge0 145B / 120B** | 目录包：骨架 GGUF + `experts.bin` + `labels.bin` + D/U 文件 + `ple-fp8.gguf` + `profile.bin` + `mtp/`；Q3_K 版 40.81 GiB / 27.98 GiB | **latent MoE 的 Vulkan 单 op 接口已写、copy 级 plumbing 起步；端到端仍走 CPU 标量参考** | 0.1 tok/s（7 步稳态），**21.7 s/token，97% 是 CPU 时间**（145B 包在本机已丢失，数字来自当时的包） |
| **Hy4-flash-Uncensored-Compact** | 目录包，code-only layout：2511 张量，四个 block 类型文件 id 151-154 + `X.scale`，Engram 148-150；骨架 1661 张量 | **Vulkan L0**：CSQ8/CSQ4/VQ4_128/VQ4_64 与三个 Engram 类型在 Vulkan 后端里一个管线都没有，只有 CPU 回退 | 主干可加载（1661/1661，经 `hy_v4` 路径）；CPU 上重复 token，**gate 未过**；`--ppl` chunk≥32 崩 |

A8 is now **blocked on an independent runtime**, not merely unmeasured: the pack's README points at `alesha-pro/project-maya` branch `hy4-flash`, but that branch's `maya-hy4f` is built only when `STRATA_ENABLE_CUDA=ON`, and its source has no CSQ8/CSQ4/VQ4_128/VQ4_64 or `prism.*` support. The local Compact pack uses those four types (151-154) plus Engram types 148-150, and its own README says Project Maya does not implement them. CPU-vs-Vulkan is one implementation, not two; the gate cannot adjudicate the pack vs this tree's arithmetic without a second reader.


设备事实（决定了哪些方向值得做，见 [`ADRENO.md`](ADRENO.md)）：8 CU、subgroup 64、32 KiB 共享内存、47.6 GB 统一内存、
**GPU 流读上限 ~100-108 GB/s**（标称 228）、无 f32-accumulate cooperative matrix、无 bf16。

---

## 1. P0：仪表与可复现性（不做完这节，后面的数字都不可信）

| # | 事项 | 现状 | 第一动作 | 判据 |
| --- | --- | --- | --- | --- |
| 1.1 | **树与 overlay 一致** | **已完成（`d6d04131e`，重钉 b12818 时）**：41 个文件里 36 个并入 overlay，4 个上游 docs 编辑与 `ggml-backend.cpp` 的调试行丢弃；`check-overlay.py` 当时 136 文件 0 差异（当前 159 文件 0 差异），组成的树 644/644 编过 | 保持：改树只走 overlay（`MAINTAINER.md`），每次重钉后跑 `check-overlay.py` + 一次构建 | 重新 `fetch-llama.ps1` 后能编过、`test-backend-ops` 与现在一致 |
| 1.2 | **改 `ggml-vulkan-types.h` 后整块重编后端** | 已出现三种"增量构建后静默错误"的形态（`KNOWN-ISSUES.md`） | 把这写成操作纪律并固定到测量脚本里 | 任何涉及该头文件的改动，构建日志里后端全量重编 |
| 1.3 | **`GGML_VK_PERF_LOGGER` 错位一格** | 每个条目的时间含**后一个** dispatch；按名字排名会误导 | 对齐时间戳（或改用 `STRATA_VK_OP_TRACE` + 每节点计时做第二来源） | 同一 run 两种工具的 per-op 排名一致 |
| 1.4 | **测量纪律** | 已写进 `PERFORMANCE.md` §5 | 一次一个引擎实例；A/B/A/B 取中位数；先查残留 `strata-vk` | 每个改动都带 spread |

补充两条工程纪律（来自 `KNOWN-ISSUES.md`，都实测过）：跑过 latent/大内存实验后先确认没有残留进程再跑商品路径；
`vk::Queue::submit: ErrorInitializationFailed` 先查进程，不要先怀疑代码。

---

## 2. Qwen3.8-Flash-Next Q2_0

### 2.1 本轮新接入、还没测的开关（先测这些，成本最低）

三个开关和一条正确性修复都是 **默认关**（`LOOP_CTRL` 融合已移除，见下表）；每个的测试都要求"文本逐字节不变"作为第一判据。

| 开关 | 它省什么 | 怎么测 | 判据 |
| --- | --- | --- | --- |
| `STRATA_VK_MIX_SUM=1` | 把超连接里 k 个"带权 MUL + 相加链"合成一次派发（k=2..10） | decode 8K 上下文，A/B 交错；同时看每 token dispatch 数（现在约 398） | decode 中位数 ≥ +2%（本 fork 的后端改动门槛）；输出逐 token 相同 |
| ~~`STRATA_VK_LOOP_CTRL=1`~~ | 循环控制合成一次派发 | **已移除**（`fc2293d64`）：融合、shader 与测试都不在树里，设了也不读 | — |
| `STRATA_VK_MMV_SPLIT=1` | 3/5/6 列 mat-vec 分块（MTP 验证与 `--parallel` 正好在这些列数） | decode（单流）与 `--parallel 4`；先测 n=1/2/4 是否已是最优 | 单流不变差，多槽聚合吞吐上升 |
| `STRATA_VK_GET_ROWS_FLAT=1` | 窄行 `GET_ROWS`（`ne00<=32`）按 (row, element) 平铺 | Q2_0 上应无变化；真正的用途在 Hy4/Edge0 查表（§3、§4） | 本模型不变差 |
| ~~Vulkan Flash-attn indexed bias~~ | **已关闭**：Vulkan FA 在 2026-12-01 被整体剪枝，只剩 CPU FA；这条计划不再适用 | — | — |

当 `GGML_VK_MMV_NO_SPLIT=1` 时 `STRATA_VK_MMV_SPLIT` 被一票否决，A/B 时不要同时设。

### 2.2 做了一半、还没做完的

| # | 方向 | 停在哪 | 下一步 | 判据/风险 |
| --- | --- | --- | --- | --- |
| 2.2.1 | **预填的 matmul 内核** | tile 从 4x4 换到 8x4/8x8 拿走了"便宜的一半"（prefill 123→173）；float 投影仍只有设备理论浮点率的约 1/4 | 继续扫每线程输出数、共享内存分块（`STRATA_VK_MM_TILE` / `STRATA_VK_MMQ_TILE` 可先扫几何，不改代码） | pp512 中位数，**必须交错**，噪声 12-16%；≥ +10% 才值得进代码 |
| 2.2.2 | **解码的专家 matvec 内核** | 每 token 权重流量 ~1.7 GB，已接近流读上限；"减字节"的路都改文本、已关闭 | 只在 `mul_mat_vec_id` 的 Q2_0 变体内部找（访存模式、workgroup 形状），不改数据类型 | decode 稳定（0.6% spread），2-3 次即可判断 |
| 2.2.3 | **多槽 / `--parallel` 重测** | 32 槽 31.09、64 槽的数字早于 tile 改动 | 重测 `--parallel 2/4/8`，并同时试 `STRATA_VK_MMV_SPLIT=1` | 聚合吞吐与单流均不退化；同时记录 VRAM/RSS |
| 2.2.4 | **`--prefill 3072` 的两道墙** | 预留输出张量（2.0/3.05 GB）已改成 16 行；剩下驱动 65 535 workgroup 上限：GDN 在 3072 token 时物化 3072² 张量，需要 73 728 个 workgroup | 不在本轮：要么 GDN 分块，要么把 batch 上限固定在 2048 | 当前结论：本模型在本设备 batch 上限 **2048** |
| 2.2.5 | **coop 单节点图输出全零** | 已隔离到"单 node 图"：同一 cooperative pipeline 在多 node 图里正确（27B/35B tokens 一致），单算子工具里为 0 | 找到 per-graph 状态（f16 右操作数 reformat 的 "last pipeline used" 记账）在哪一步没被初始化 | 修好后 `mm-probe --verify` 可去掉 `GGML_VK_DISABLE_COOPMAT=1` 的绕行 |
| 2.2.6 | **q8_0 mat-mat fallback** | `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` 时 4 个 q8_0 用例失败（q2_0 全过） | 仅作为 bisect 开关记录，不作为默认路径 | 不修 |
| 2.2.7 | **`op_srcs_fused_elementwise` 放大到 20** | 本轮为 `MULTI_ADD_W`（k≤10 需要 2k-1=19 项）改的 | 测 `MIX_SUM` 时确认 k=8..10 不触发断言 | 断言不再出现 |

### 2.3 已关闭，不要重试

见 [`PERFORMANCE.md`](PERFORMANCE.md) §4 的完整列表（coopmat2 大 tile、128x128、f16→整数投影、有损低比特替换、
两段投影、pre-scale folding、SCALE/ADD batching、persistent kernels、command replay、lazy 依赖、CPU+GPU split、
cache warming/多队列、逐层 CPU/GPU 切分）。本轮又关掉三条（都来自 `PERFORMANCE-LOG.md` 末段）：

- **把 barrier 做得更便宜**：一次多余 barrier 实测 0.4-0.55 µs，全部 1 230 个/ token 约 2.0-2.7%；buffer-scoped
  barrier 要改 `ggml_vk_sync_buffers` 和约 30 个调用点，天花板低于 2% 门槛，**未实现**。
- **cooperative 的 f32 分块累加**：f16 累加器本身就把每个部分和舍入到 2^-11，精度论证已关闭。
- **matvec 的激活常驻**：已到流读上限的 97%，能省的激活流量 <0.1% 字节。

---

## 3. Edge0 145B / 120B

### 3.1 现状与阻塞

- 145B 包在本机已丢失；120B 的目录包已发布并 pin 在前端表里。**没有本机 pack，端到端口径无法测**。
- 端到端唯一跑过的形态是 **CPU 标量参考**：0.1 tok/s、21.7 s/token、97% CPU。这个数字只说明"块算术正确"，不是吞吐。
- 前端接线（setup / serve / control / cli / app）已完成并有测试，见 [`FRONTEND-WIRING.md`](features/FRONTEND-WIRING.md)。

### 3.2 不依赖 pack 就能推进的半成品（现在就能做）

| # | 方向 | 停在哪 | 下一步 | 判据 |
| --- | --- | --- | --- | --- |
| 3.2.1 | **latent MoE 的 Vulkan 内核**（最大性能项） | `latent_moe_f32q8.comp` 的 staged 内核已实现（含 Q3_K gate/up 与 IQ4_NL down），`supports_op` 接受 typed 与 blob 两种形式；本机没有 Edge0 pack，尚未实测 | 有 pack 后对拍真实第 0 层与 CPU，再谈调优 |序：先让 copy 版跑通整条链路，再换成 D→group→SwiGLU→U 的真 kernel，复用后端已有的 Q3_K/IQ4_NL 点积 | 三层：typed fixture → blob fixture → 真实第 0 层（`LATENT-MOE.md` 已有验证计划）；商品路径文本与 CPU 一致 |
| 3.2.2 | **`--latent-device` 改成"带预算的常驻子集"** | 全量常驻被两处硬边界否掉（骨架 5.6 GiB + D/U 3.5 GiB 已超 47.6 GiB；另外两处结构性 bug 已修） | 加预算参数（常驻专家字节数），默认路径（宿主内存、按行读）不变 | 与 `--moe-cache-size` 组合下的 RSS/VRAM 与 decode |
| 3.2.3 | **流式读取与计算重叠** | 只有 Python 读数：746 MiB/token、3.5 s（随机专家号，NVMe）；占 21.7 s 预算约 16% | C++ 侧带预读的读取 + 与计算重叠；先做一个"只读不跑"的吞吐测量 | 读取时间不进入关键路径；每 token 的墙钟下降 |
| 3.2.4 | **自动专家驻留策略**（与 §5 共用） | 引擎已暴露 `--moe-cache-size` / `--cpu-moe` / `--n-cpu-moe`，但**没有上游那两条自动策略** | 实现 `moe-cache-size auto`（空闲显存 − 700 MiB）与自动 host placement（`expert_bytes > ram_available − 1 GiB`） | 与 `features/EXPERT-CACHE.md` 的规则一致；对 67 GB 的 Q2_0 包同样受益 |
| 3.2.5 | **PLE 二次量化（FP8 → 4/5/6-bit）** | **不做**：2026-12-03 决定改用无损块压缩（[`ENGRAM-COMPRESSION.md`](features/ENGRAM-COMPRESSION.md)），表值不变 | 安装时压缩 PLE/Engram 表；二次量化只留作研究记录（[`PLE-QUANT.md`](features/PLE-QUANT.md)） | 不改变数值；不需要文本门禁来判断压缩本身 |

### 3.3 pack 到手后的顺序（沿用 `features/TASKS.md` F 组）

1. **F1 拿到 120B 包** → 端到端跑通（CPU 参考 → Vulkan kernel）。
2. **F3 latent mixture 与 Q3_K 调优**：先测 3.2.1 的内核收益，再调 expert 段形状；目标是把 21.7 s/token 拉进秒级。
3. **F4 dense 层按内存选 Q4_0/Q8_0**：D/U 文件的 `STRATA_LATENT_DENSE_FMT` 与文件大小交叉校验已有，做 A/B。
4. **F5 PLE（affine / GSQ-RCO 到 Q4_0 质量）**：决定 PLE 类型是 Q4_0 还是自有类型；后者意味着再加一族 L0 类型（参考 §4.3 的路线）。
5. **F2 MTP on Edge0**：机制已在 Hy4 上证明（draft graph 出 token），这里是接线。

验收口径（每个都要数字）：decode tok/s、prefill tok/s、RSS/VRAM 峰值、与 CPU 的逐 token 一致性、固定语料 perplexity。

---

## 4. Hy4-flash-Uncensored-Compact

### 4.1 现状

- 格式已定稿：code-only layout，2511 张量，骨架 1661 张量，四个 block 类型 + 三个 Engram 行类型，`X.scale` 伴随张量、
  `general.alignment = 4096`；旧 inline-scale 布局与 144-147 已不再映射。
- 骨架经 `hy_v4`（`hy_v4_flash` 变体）**完整加载 1661/1661**；per-block 头数、无超连接的 MTP 块、split 专家栈
  （hot/warm/cold 160/96/256，MTP 只有 hot）都已进表。
- **Vulkan 对这些类型是 L0**：只有 CPU 回退（dense 与 MoE 各一条 dequantise-and-dot in f32）。这是最大性能项。
- CPU 上重复 token：gate 未过；`llama-perplexity` 已在 CPU 上加载并打分（A9，2026-12-02：PPL 81619.4627/31 tokens；PPL 高是 gate 未过，不是质量结论）；引擎 `--ppl` 在 chunk≥32 崩。

### 4.2 正确性与门禁（必须先于性能）

| # | 事项 | 停在哪 | 下一步 |
| --- | --- | --- | --- |
| 4.2.1 | **A8 gate（重复 token）** | 模板 / BOS/EOG / 采样已排除：pack 自带 chat template（`system` + `reasoning_mode:no_think` + 空 think）在 CPU 与 Vulkan 上同样答不出 `1+1=`；greedy 与 `--temp 0` 只在 KV 前缀复用状态不同时给出不同 token | 需要同 pack 的第二实现回答同一轮：若答对，差在本树的 HC / Hadamard / attention 算术；若也答错，则是 pack 本身。判据见 `features/TASKS.md` A8 |
| 4.2.2 | **A4 两个 unbound rows** | **A9 retest clean 2026-12-02**：CPU `llama-perplexity` 完整跑完、无未绑定行；`build\quant-runtime\smoke6` 的 engine `--ppl` 两臂也没有未绑定/abort 行 | 若再出现，用 `STRATA_HY4_TRACE=1` 定位张量；行几何见 4.2.3 |
| 4.2.3 | **scale 行几何** | 量化器给过的陷阱：**kernel 不能假设 `k` 等于一整行**（有调用只传半行 512 值） | 复核我们的 `_b` 路径是否也记录了每个张量的完整行几何；补一个半行调用的用例 |
| 4.2.4 | **`llama-perplexity` 加载崩** | **done 2026-12-02**：67d412f9b 让 `filter_lid_full` 对齐 `filter_mla`，draft block 42 不再进 cache；A9 的 CPU 运行 exit 0，日志为 `mla 12 layers (block 42: 0), indexer 12 layers (block 42: 0)`（`features/TASKS.md` A9） | 无 |
| 4.2.5 | **`--ppl` chunk≥32 崩** | chunk 8/16 正常 | micro-batch 边界；先定位是哪个张量的 scratch 越界 |
| 4.2.6 | **split 偏移 44 vs 43** | 量化器的新写入器带一个前导 0（44 项），参考是 43 | 检测两种形式而不是假设一种 |
| 4.2.7 | **旧 inline-scale 死代码** | 147-150 的 struct/dequant/dot 已删除，`_B` 是唯一命名 | 已完成 |
| 4.2.8 | **量化器改动收编进 overlay** | 他们的改动只在 `third_party`，overlay 是旧的（就是 §1.1 的 41 个文件） | 先做 §1.1，再做这个 |

### 4.3 Vulkan 内核（最大性能项，L0 → L2）

路线（按收益/风险排）：

1. **dequant 侧**：为 CSQ8/CSQ4/VQ4_128/VQ4_64 写 `dequant_<type>`（codebook 从 KV 读入并缓存；`QK_HY4 = 512` 一块，
   16 字节对齐）。先只做 `to_float`，用 `test-backend-ops` 的 dequantise 用例对拍；旧的 `hy4-probe` 已随 inline 布局删除。
2. **mat-vec / mat-mat**：`mul_mat_vec_<type>` + `mul_mat_vec_id_<type>`（专家）→ 再加 `matmul_<type>_q8_1` 与
   `matmul_id_subgroup_<type>_q8_1`（整数点积是这台设备唯一精确的快速路径）。
3. **注册 checklist**（学 Prism `fix/ptq1_0-vulkan-supports-op` 的教训：管线建了但没进选择/`supports_op`，
   等于"build 绿的、后端什么都不做"）：`get_to_fp16`、matmul 管线选择、matvec 选择、`mul_mat_id` 选择、
   `supports_op` 的 MUL_MAT / MUL_MAT_ID / GET_ROWS，以及 CPY / SET_ROWS（本树的 `copy_to_quant.comp` 有这些类型时才对）。
4. **Engram 查表**：三个 Engram 行类型走 `GET_ROWS`；窄行（ne00 很小、行数极大）正是 `STRATA_VK_GET_ROWS_FLAT` 的
   形状——先拿它测（§2.1），再决定是否需要专门的 Engram gather。
5. **Hadamard 输入侧**：`prism.hadamard.*` 的 folded 载入与 device 侧 inverse 在 pin 里已有（`src/llama-model.cpp`），
   要确认的是 Vulkan 图上实际走的是 folded 权重还是运行时 FWHT；两者都要有 `test-backend-ops` 级验证。
6. **per-type SPIR-V**：本端口已经按类型编译 SPIR-V（trellis 的教训：把 trellis 挂到通用量化 shader 上会整模型 `-inf`），
   这四类沿用同一机制，不要复用不能解码它们的通用 shader。

每一步的判据都是双重的：`test-backend-ops` 的正确性 + 与 CPU 的逐 token 一致；性能数字等门禁通过后再看。

### 4.4 内存与投机（B 组）

- **B2 MTP 接进引擎**：已接（H15，2026-12-02）。in-pack nextn 开关、draft KV 窗口与 accepted-only observe 已落地；
  1024/f16 验收为 0/15、0/29、0/54（k=1/2/4），verify 仍发散，所以 MTP 默认关闭（`features/MTP.md`）。
- **B3 强 lazy load**：57.8 GB 包 vs 约 36 GB 空闲；参考 §3.2.2 的预算参数设计。
- **B4 跨 tier 的热专家缓存**：现在缓存遇到分 tier 的层会让开并打日志；要么教会它持有一个 tier 的栈，要么明确不支持。

---

## 5. 三个模型共用的方向

| 方向 | 为什么共用 | 状态 |
| --- | --- | --- |
| 自动专家驻留（`moe-cache-size auto` + 自动 host placement） | Q2_0 67 GB、Edge0 27-41 GiB、Hy4 57.8 GB 都超过或接近 47.6 GB 统一内存 | 未做（`features/EXPERT-CACHE.md`） |
| tile / 几何 ENV 扫描（`STRATA_VK_MM_TILE`、`STRATA_VK_MMQ_TILE`） | 几何是启动值；换包/换驱动可重调而不重编 | 机制已有，未系统扫过新接入的 kernel |
| 多槽与批量 mat-vec（`--parallel`、MTP 验证列数） | 三个模型都会用 `--parallel`；新接入的 `MMV_SPLIT` 直接针对它 | 未测 |
| 窄行 `GET_ROWS` | Edge0 的 Engram、Hy4 的 Engram 行、MTP draft vocab | 新接入，未测 |
| 每节点计时（修好的 perf logger 或第二来源） | 所有"哪个 kernel 慢"的判断都依赖它 | 待修（§1.3） |

---

## 6. 优先级

| 优先级 | 事项 | 依赖 | 完成标志 |
| --- | --- | --- | --- |
| **P0** | §1.1 overlay 一致、§1.2 重编纪律、§1.3 perf logger 修正 | 无 | 重新 fetch 能编过；两种计时工具排名一致 |
| **P0** | §2.1 四个开关 A/B + FA indexed bias 正确性 | 一次能跑 Q2_0 的引擎 | 每个开关有"测过/不测"的结论，默认值有据 |
| **P1** | §2.2.1 预填 kernel 第二阶段、§2.2.3 多槽重测 | P0 仪表 | 交错中位数，≥ +10% 才进代码 |
| **P1** | §3.2.1 latent MoE 真 kernel | 无（不等 pack） | 已有 staged kernel；有 pack 后补真实第 0 层对拍 |
| **P1** | §4.2.1-4.2.5 Hy4 门禁与 perplexity | 无 | CPU gate 给出可判断的答案；`--ppl` 全 chunk 通过 |
| **P2** | §4.3 Hy4 的 Vulkan 类型（dequant → matvec → 整数点积） | P1 门禁 | 每个类型有 L1，再谈 L2；文本不变 |
| **P2** | §3.2.2/§3.2.3 Edge0 设备预算与流式重叠、§4.4 MTP | pack / 门禁 | 端到端从 0.1 tok/s 进秒级 |
| **P3** | §2.2.4 预填 3072、§2.2.5 coop 单节点、§4.3.5 Hadamard 两种形态确认 | P0/P1 | 各自有结论，或明确写进 closed 路由 |

---

## 7. 明确不做 / 暂不做

- **Gyro-S / Gyro-M**：后续不再调优（`KNOWN-ISSUES.md`）；数字保留为历史。
- **NPU / HTP**：只有 11/19 预编译 host dll + 签名 GenieX v81 skel 这一对能开会话、跑单算子（`ADD` 87/87）；模型放置默认关，能跑时也比 GPU 慢（`BACKEND-OPTIONS.md` §4、`features/NPU.md`）。
- **ROCm / HIP / SYCL / Metal / 其他平台**：本分支不携带。
- **已关闭路线**：`PERFORMANCE.md` §4 全部；本轮新增三条（barrier 2% 天花板、coop 分块精度、matvec 激活常驻）。
- **KV 的 q8_0 路径**：仍固定 f16（`KNOWN-ISSUES.md`）；q4_0 可用。除非有明确需求，不排期。
- **用"更聪明的放置"降内存**：四条路都实测过（`BACKEND-OPTIONS.md` §5），只有更小的格式能降。

---

## 8. 每次调优的收尾（流程）

1. 改动前：同一窗口跑一次基线（交错），记录二进制与开关。
2. 改动后：同窗口 A/B，中位数 ± spread；文本/逐 token 一致；门禁（`test-backend-ops` 相关 op）。
3. 结论写进 `PERFORMANCE-LOG.md`（追加式，含被推翻的尝试）；若进入默认路径或关闭，更新
   [`PERFORMANCE.md`](PERFORMANCE.md) 的 §3/§4；若发现 bug 而非性能，写进 [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md)。
4. 合入前：`check-overlay.py`、`check-encoding.py`、`audit-docs.py` 全绿；overlay 是唯一真相。
