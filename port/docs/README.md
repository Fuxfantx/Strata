# port/docs — 从这里开始 / Start here

这个目录**只保留当前有效**的内容：能用来构建、运行、测量与维护这个移植的东西，以及"别再试"的实测清单。
被推翻的结论留在原处并加撤回注记（指向新证据），因为它们本身就是测量结果；已经没有读者的过程文档直接删除。

This directory keeps **only what is current**: how to build, run, measure and maintain the port, plus the measured list of
what not to retry. A withdrawn conclusion stays where it is with a correction note pointing at the new evidence, because
the withdrawal is itself a measurement. Documents with no remaining reader are deleted rather than archived.

## 按读者分的三条路径 / Three reading paths

### 最终用户 / End user — 只想把它跑起来

1. [`../../README.zh-CN.md`](../../README.zh-CN.md)（或 [`../../README.md`](../../README.md)）的 Quick start；
2. [`USAGE.md`](USAGE.md) §1-§3：构建、`--serve`、**全部开关**（含每个开关值多少）；
3. 想知道自己这台机器大概什么速度：README 的"本机实测"表就是唯一一张。

不需要读的：其余所有文档。它们写给改代码的人。

### 任何读者 / Anyone — 想知道什么还不靠谱

[`KNOWN-ISSUES.md`](KNOWN-ISSUES.md)：正确性覆盖、性能上限、设备与环境的已知问题，每条后面跟着说它成立的那个测量。
`--gpu vulkan` 与 `--gpu cpu` 跑同一个 prompt 比 id，是区分"模型本来如此"和"移植改了它"最快的一步。

### 贡献者 / Contributor — 要让它更快

按这个顺序读，前面的给出判据，后面的给出细节：

1. [`PERFORMANCE.md`](PERFORMANCE.md) — **当前结论**：现在的数字、一个 token 的时间去向（CPU 与 GPU
   瓶颈完全不同）、已进入代码的改动、**已被否掉的方向及否掉它的那个数**、还剩什么；
   细节与逐次运行记录在 [`PERFORMANCE-LOG.md`](PERFORMANCE-LOG.md)。
2. [`BACKEND-OPTIONS.md`](BACKEND-OPTIONS.md) — 后端与旋钮：Vulkan / CPU / HTP 各值多少、哪些旋钮真的改数字。
3. [`ADRENO.md`](ADRENO.md) — 这台机器的设备事实：带宽（含为什么到不了标称 228 GB/s）、Vulkan 特性、逐项测量。
4. [`USAGE.md`](USAGE.md) §4 — 测量工具与开关（哪些读数可信、哪些开关改行为、哪些只打印）与 §5 门禁。
5. [`features/`](features/) — 只在需要时读，结论已并入上面几份；图像那条线从
   [`features/VISION.md`](features/VISION.md) 进。
6. [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md) — 动手之前先看：有些"还能再快"的直觉已经在里面被数字否掉了。

**先翻 `PERFORMANCE.md` 的"已关闭路线"再去试任何"显而易见"的优化**：那里每一条都附了否掉它的数字，
细节在 `PERFORMANCE-LOG.md`。

### 维护者 / Maintainer — 要改 vendored 树、overlay 或门禁

1. [`MAINTAINER.md`](MAINTAINER.md) — overlay 与 `third_party/llama.cpp` 的机制、换 pin、门禁清单；
2. [`UPSTREAM-PATCHES.md`](UPSTREAM-PATCHES.md) — overlay 里每个补丁做什么、哪些值得回馈上游；
3. [`USAGE.md`](USAGE.md) §5 — 门禁命令（logits 相关性、`test-backend-ops`、编码、文档、pin）；
4. [`../../port/tools/`](../tools) — 构建、测量、门禁与打包脚本。

## 文档清单 / What each file is

| 文件 | 内容 | 读者 | 状态 |
| --- | --- | --- | --- |
| [`USAGE.md`](USAGE.md) | 构建、运行、全部开关、测量工具与开关、门禁命令 | 全部 | 当前 |
| [`PERFORMANCE.md`](PERFORMANCE.md) | **性能结论**：当前数字、时间去向、已进入代码的改动、已关闭路线及关闭它的数、测量纪律、还剩什么 | 贡献者 | 当前 |
| [`PERFORMANCE-LOG.md`](PERFORMANCE-LOG.md) | 原始测量流水账（追加式，含被推翻的结论）——是证据，不是指南 | 贡献者、维护者 | 记录，仅追溯细节时读 |
| [`TUNING.md`](TUNING.md) | 调优计划：Qwen3.8 Q2_0 / Edge0 145B·120B / Hy4-flash-Compact 的当前基线、半成品与优先级 | 贡献者 | 当前 |
| [`BACKEND-OPTIONS.md`](BACKEND-OPTIONS.md) | 后端选择与旋钮：Vulkan / CPU / HTP 各自值多少 | 贡献者、用户 | 当前 |
| [`ADRENO.md`](ADRENO.md) | Adreno X2-90 的设备事实与逐项 Vulkan 测量 | 贡献者 | 当前 |
| [`MAINTAINER.md`](MAINTAINER.md) | vendored 树与 overlay 的机制、换 pin、门禁清单 | 维护者 | 当前 |
| [`BUILD-PROFILES.md`](BUILD-PROFILES.md) | Debug / Release 两种构建档：全量 `/Gy /Gw`、Release 的 `-flto`、按文件 `/Ox` 与 `/fp:fast` 的名单与 CPU 依据、切换方法 | 维护者 | 当前 |
| [`UPSTREAM-PATCHES.md`](UPSTREAM-PATCHES.md) | overlay 里每个补丁做什么、哪些值得回馈上游 | 维护者 | 当前 |
| [`SHADER_CONVENTIONS.md`](SHADER_CONVENTIONS.md) | 新写着色器必须遵守的约定（命名、BDA 写法、工作尺寸、ASCII 只读约束） | 贡献者 | 当前 |
| [`CSQ-VQ-SHADER-GUIDE.md`](CSQ-VQ-SHADER-GUIDE.md) | CSQ4/CSQ8/VQ4_128/VQ4_64 新 Vulkan shader 的落地顺序、参数块/ meta 改法与常见坑 | 贡献者 | 当前 |
| [`STRATA-VK-HANDOFF.md`](STRATA-VK-HANDOFF.md) | 内存/带宽/CPU-GPU 分工的未完成方向清单，及“不建议”的防坑项 | 贡献者 | 计划（部分已落地） |
| [`features/VISION.md`](features/VISION.md) | 视觉：`ENC`/`.sve` 契约、三个后端、端到端实测与"没测什么" | 贡献者 | 当前 |
| [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md) | 已知问题清单，每条附上让它成立的测量 | 全部 | 当前 |
| [`features/NPU.md`](features/NPU.md) | Hexagon 当前状态、完整调查记录（允许列表被证伪、tiled 路径挂死）与本机 NPU/抓帧资产 | 贡献者、维护者 | 当前（含记录） |
| [`features/HYBRID.md`](features/HYBRID.md) | CPU/GPU/NPU 分工的完整实测矩阵 | 贡献者 | 记录（结论已并入 PERFORMANCE §2、§5） |
| [`features/MIXED-ATTN.md`](features/MIXED-ATTN.md) | 混合注意力（原 H13）：CPU 层原版 FA、Vulkan 层 tiled 的设计、契约与测量矩阵 | 贡献者、维护者 | 已落地并实测（2026-12-01）：q4 token 保持不变，未测到稳定加速；保留该路径 |
| [`features/MTP.md`](features/MTP.md) | MTP/NextN 起草：包内 nextn 块的开关、草稿 KV 窗口与类型、账本口径、2026-12-02 验收记录 | 贡献者、维护者 | 已构建（2026-12-02 实测）：验收 0/15、0/29、0/54（k=1/2/4），verify 仍发散；MTP 默认关闭 |
| [`features/QUANT-RUNTIME.md`](features/QUANT-RUNTIME.md) | 量化运行时质量报告：logit 对比、PPL/发散记录、布局/内核探针与 Q3/Q4/Q5/Q6/Q8 门禁 | 贡献者、维护者 | 工具与测试已备，未在 GPU 上跑记录 |
| [`features/H21-INT8-COOPMAT.md`](features/H21-INT8-COOPMAT.md) | H21：CSQ/VQ 的 int8 level 布局、每 32 q8_1 的读出代价、CPU 探针数字与 ADRENO 64x64x32 实测对照 | 贡献者、维护者 | **已关闭（2026-12-02）**：int8 coopmat 实测 0.51-0.57x dp4a，VQ 无整数表示；不写内核，保留为证据 |
| [`features/QUANT-PLAN.md`](features/QUANT-PLAN.md) | `--quant-plan`：逐张量精度/布局、逐层专家重排（permute/retier）、加载期应用顺序、R0-R8 运行门禁与 BF16->int8 的剩余项 | 贡献者、维护者 | 源码已备，未构建未实测 |
| [`features/H20-OVERLAP.md`](features/H20-OVERLAP.md) | H20：CPU/GPU 重叠、async/prefetch 开关、split trace 与“无可用 wall win”的实测 | 贡献者、维护者 | **已关闭（2026-12-02）**：无可用 wall 收益；默认关闭，开关保留作诊断 |
| [`features/EXPERT-REORDER.md`](features/EXPERT-REORDER.md) | H9 专家 tier 频率排序：发行 routing profile、当前包的 split 已是该 profile 的逐层顺序、H9RT 路由抓取、候选计划与质量/速度门禁 | 贡献者、维护者 | **已关闭（2026-12-02）**：reorder 是 identity，无需 repack；H9RT 抓取源码保留（未构建未跑） |
| [`features/GDN-FUSION.md`](features/GDN-FUSION.md) | GDN 融合的设计与实测（哪些值得做、哪些不值得） | 贡献者 | 记录 |
| [`features/EXPERT-CACHE.md`](features/EXPERT-CACHE.md) | 专家驻留策略与设备侧 cache 的设计取舍 | 贡献者 | 记录 |
| [`features/VULKAN-STATUS.md`](features/VULKAN-STATUS.md) | Vulkan 后端在每个模型家族上的状态（一页） | 贡献者 | 当前 |
| [`features/LATENT-MOE.md`](features/LATENT-MOE.md) | Edge0 145B/120B 的 Latent-MoE 结构与本分支要补的部位 | 贡献者 | 规格（施工中） |
| [`features/MEMORY-BUDGET.md`](features/MEMORY-BUDGET.md) | 进程级 RAM budget：显式/派生、2 GiB 保留量、floor 回退、流式计算端的吞吐选择与逐 tensor 放置的现状/差距 | 贡献者、维护者 | 当前（逐 tensor 放置为 next） |
| [`features/ENGRAM-COMPRESSION.md`](features/ENGRAM-COMPRESSION.md) | Qwen3.8 / Hy4 / Edge0 的 Engram/PLE 无损块压缩：容器格式、packer、三条读取路径与安装工作流 | 贡献者、维护者 | 已接入安装流程（未做二次量化） |
| [`features/HY4C-INT8-DOT.md`](features/HY4C-INT8-DOT.md) | Hy4c CSQ/VQ 的 CPU int8 codebook × Q8_1 activation vec_dot 原型、运行时开关与测试 | 贡献者、维护者 | Prototype（默认不改 traits） |
| [`features/PLE-QUANT.md`](features/PLE-QUANT.md) | Edge0 的 PLE 表：int8 现状、Q4/Q5/affine 候选的行与 key/value 投影误差、未量化的原因与质量门禁 | 贡献者、维护者 | 研究记录（未量化） |
| [`features/TASKS.md`](features/TASKS.md) | 工作项与来源的清单，标明已完成/未完成 | 贡献者 | 当前 |
| [`features/FRONTEND-WIRING.md`](features/FRONTEND-WIRING.md) | Edge0/Hy4 的前端接线计划（五个面） | 贡献者 | 计划 |
| [`features/FUTURE-MODELS.md`](features/FUTURE-MODELS.md) | Hy4-Flash-Compact 的量化/架构规格与实施顺序 | 贡献者 | 计划（未实现） |

"记录"= 内容仍然正确、但结论已收进上面那几份主文档；只在要追细节时读。

## 两条规则 / Two rules

1. **没有测量的数字不写进这个目录。** 每个性能数字都来自本机某次可复现的运行；是假设的地方明确标成假设。
   No number without a measurement on this machine; hypotheses are labelled.
2. **负结果和正结果一样进文档，而且写清楚是哪个数否掉了它。** 性能优化最常见的浪费是重试已经试过的方向。
   Negative results are recorded with the number that ruled them out.
