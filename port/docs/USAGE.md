# 使用 / Usage

## 1. 构建 / Build

```powershell
# 取一份 llama.cpp（pin 见 port/tools/fetch-llama.ps1 与 port/docs/UPSTREAM-PATCHES.md），叠加 overlay，构建引擎与工具
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/fetch-llama.ps1
# The default build is GGML_HEXAGON=OFF and self-bootstraps without a certificate.  Pass -HexagonSdk C:\Users\Fuxfantx\C-Res\hexagon-sdk\6.7.0.0
# only to build the explicit NPU host; the DSP skels are signed prebuilt files and a rebuilt skel is refused.
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/build-engine.ps1
# 可选：后端自检工具
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/build-engine.ps1 -Target test-backend-ops
```

产物在 `build\bin\`：`strata-vk.exe`、`llama.dll`、`ggml-vulkan.dll`、`ggml-cpu.dll`。
The build reads `third_party/llama.cpp`; the overlay in `port/llama-overlay-vanilla` is composed into it (see `MAINTAINER.md`).

## 2. 跑起来 / Run

```powershell
# 默认：整模型在 GPU（Vulkan）
build\bin\strata-vk.exe --native D:\models\pack.gguf --tokens 9707 --n 32

# 纯 CPU 后端（需要支持的自定义算子，见 BACKEND-OPTIONS.md）
build\bin\strata-vk.exe --gpu cpu --native D:\models\pack.gguf --tokens 9707 --n 16

长选项支持 `--name value` 与 `--name=value` 两种写法。
```

`--tokens` 是**确定的**输入路径（不走模板），用于复现与门禁；`--prompt` 的裸文本对这个模型是 off-distribution 的，
见 `BACKEND-OPTIONS.md` §13（不要用它做门禁）。

## 3. 常用开关 / Flags worth knowing

| 开关 | 作用 |
| --- | --- |
| `--native FILE` | 模型包 |
| `--quant-plan FILE` | **默认关闭**的量化计划：JSON 里按张量名正则给出有效类型（`f16`/`q8_0`/`f32`/保持）、CSQ codebook（`pack`/`affine`/`int8`）、layout 标签和逐层专家 permute/retier。在选 buffer 之前应用：提升的张量写成派生的 companion GGUF 走既有 multi-file 加载，专家重排只改 tier 表并在图里按同一映射 gather router 行（不复制权重）。日志有 `[quant-plan]` 汇总，H3 账本有 `quant plan:` 注记；`STRATA_VK_QUANT_PLAN` 是环境变量拼写，`STRATA_VK_QUANT_PLAN_DIR` 改派生产物目录。`--expert-order FILE` 是只含 `experts` 段时的同一文档别名（两者不能同时给）。契约、示例与 R0-R8 门禁见 `features/QUANT-PLAN.md` |
| `--gpu vulkan\|cpu` | 后端 |
| `--device NAME` / `--main-gpu N` | 单卡别名：Vulkan0、0、CPU；等价于 `--gpu`（不提供多卡切换） |
| `--tokens a,b,c` / `--prompt TEXT` | 输入（token 路径 / 文本路径） |
| `-c N` / `--ctx-size` | 上下文（默认 32768） |
| `--kv f16\|q8_0\|q4_0` | KV 类型（实测对 decode 无影响） |
| `--flash-attn on\|off\|auto` | **CPU 专用**：Vulkan 的 flash 实现已剪除（驱动无法执行 K/V scan loop，见 KNOWN-ISSUES），显式 `on` 会打一行说明并被拒绝，注意力走 dense/tiled 非 flash 路径；`--gpu cpu` 上保持原语义（也是量化 KV 缓存的前提） |
| `--shader-family auto\|f16\|fp32` | **诊断开关，默认路径已经不需要它。** 2026-11-18 之后，int-dot 的 **mat-mat** 固定取自 fp32 模块，mat-vec 与 elementwise 留在 f16 模块，于是默认同时拿到 prefill 49.80 与 decode 10.12（成对 3 轮中位数）。`fp32` 现在只把 elementwise 也换成 fp32：decode 5.5、prefill 46.63，两头都更差。**别再用它换 prefill**（`PERFORMANCE-LOG.md` §1） |
| `--prefill N` | prefill 分块（默认 1024；此项带来 pp512 +25%） |
| `--ubatch-size N` | 计算 batch（默认等于 prefill batch；只影响计算缓冲，不改变 prefill 分块） |
| `--rope-scale F` / `--rope-freq-base F` | 覆盖 RoPE 频率缩放/基频；不设时用模型自带值 |
| `--rope-scaling none\|linear\|yarn\|longrope` | 覆盖 RoPE scaling 类型；不设时用模型自带值 |
| `--resident-experts` | 专家全部驻留主机内存（等同 `--cpu-moe`）；需要设备缓存时配合 `--expert-cache` |
| `--expert-placement auto\|device\|host\|tiered` | 路由专家的驻留策略。`auto`（默认）按**进程级 RAM budget**决定三栈包的驻留档位：预算 = 显式 `--ram-budget-*`（减去进程已占用的 working set），未显式时 = 当前 free RAM − `--ram-reserve-mib`（默认 2048 MiB）；把 dense、KV 估算和 0.5 GiB compute/runtime 从预算里扣掉后，按 hot → warm → cold 逐**块**装填，并同时受 `ggml_backend_dev_memory` 的设备堆上限约束。装不下的块留在主机 mmap（可回收）；free RAM 低于 reserve 时进入 floor 回退：保留 0.5 GiB、全部权重走主机流式并打印吞吐会差的说明。每次加载打印预算算术和 `tier placement:` 行。`device`/`host` 强制单一放置；`tiered` 强制旧的 hot 设备 / warm+cold 主机切分（A/B 用）。`--cpu-moe`/`--n-cpu-moe` 优先于此开关。非三栈包上 `tiered` 无栈可分：打印一行说明并回退为 `auto`（单栈包长上下文仍全部进主机内存）；头部没有 KV 几何或拿不到 RAM 读数时也回退到旧的 65536 规则并说明 |
| `--ram-budget-mib N` / `--ram-budget-gib N` | 整个 `strata-vk` 进程允许的 RAM 上限；**显式指定时最高优先级**，不扣 reserve，也不在 token 运行时重算；内部扣掉进程当前 working set 后作为放置预算。环境拼写 `STRATA_VK_RAM_BUDGET_MIB` |
| `--ram-reserve-mib N` | 未显式指定 budget 时保留的空闲 RAM；默认 **2048 MiB**；free RAM 达不到它时走 floor 回退。环境拼写 `STRATA_VK_RAM_RESERVE_MIB` |
| `--resident-budget-gib N` | 旧版自动专家缓存上限（GiB；0 = 不限）；新机制应优先用 `--ram-budget-*`，此开关保留给旧配置 |
| `--vram-reserve-mib N` | 在自动专家缓存预留之外再保留 N MiB 显存（0 = 只用引擎自身预留）；只影响 `--expert-cache auto`，不是进程 RAM budget |
| `--pack DIR` | Latent pack 目录（Edge0）；`--native` 仍指向它的 skeleton |
| `--expert-profile FILE` | 选择驻留专家所用的 pack ranking（默认 `profile.bin`） |
| `--latent-device` | 把 latent pack 的专家 blob 留在设备显存，按行原地读取 |
| `--ple-gguf FILE` | PLE / Engram 表不在主 shard 里时显式指定；可以是普通 GGUF，也可以是 `port/tools/engram-pack.py` 产出的无损块容器 `.engram`。引擎把它发布为 `STRATA_PLE_FILE`；Qwen3.8 的 PLE-only shard 被压缩并删除后，靠它跳过缺失的 shard |
| `--ple-io direct\|ram` | 逐层 embedding 表 / Hy4 Engram 行的读取方式（默认 direct）：`direct` 用 `FILE_FLAG_NO_BUFFERING` 打开 shard，经 2 MiB 的 4 KiB 页 ring 读取（最多 32 个待完成读，重复行直接命中 ring，不进 page cache）；`ram` 用旧的缓冲 stdio。direct 打不开时自动回退到 stdio |
| `--expert-cache auto\|MiB` | 专家驻留：host experts + 设备端缓存；`auto` 取“空闲显存 - 估算 KV - 512 MiB 图 - 1 GiB 安全余量”（至少留 700 MiB），数字则是指定 MiB 上限。hot/warm/cold 三栈包上这个缓存被**有意绕过**（它按全局专家 id 索引单栈，会把 hot 栈的 160 行表喂进 0–511 的 id 并断言），配置会被关掉并打一行日志 |
| `--moe-cache-mib N` | 上游 llama.cpp 拼写，等同指定 N MiB 的专家缓存；三栈包上同样被绕过 |
| `--npu off\|dense\|split` | NPU 布置。只有 11/19 预编译 `ggml-hexagon.dll` + 签名 GenieX v81 skel 这一对能开会话并跑 `ADD` 87/87（2026-12-02，单算子）；当前源码重建的 host dll 与签名 skel 不互通（`INVAL-PARAMS`），新 skel 无签名开不了会话（`0x80000406`）。整模型放置仍默认被守卫关闭，`STRATA_VK_NPU_FORCE=1` 才尝试，见 `features/NPU.md` |
| `--perf-cap 1..100` | 限速（默认 100）；`--gpu cpu` 时不生效，见下面的 `-t` |
| `-t N` / `--threads N` | 后端线程数。`--gpu cpu` 的默认是**大核类的核数减一**（本机 11，逻辑 CPU 6-17 里留一个给宿主）：小核在每个算子的屏障上都在收钱，而占满整类会让主线程/驱动/OS 抢核（`PERFORMANCE-LOG.md` §3）。`-t` 超过大核数会**主动把掩码放宽到全部核**，所以 `--gpu cpu -t 18 --bench-pp` 能拿回 CPU prefill 的 19.4 tok/s |
| `--threads-batch N` | prefill batch 使用的线程数（默认与 `--threads` 相同） |
| `--lookup on\|off` | 提示词 n-gram 投机（Vulkan/CPU 均可用，文本已与普通解码逐 token 对齐；收益取决于 prompt 重复度，见 PERFORMANCE-LOG） |
| `--lookup-max-t N` | lookup 每次最多提出的草稿 token 数（默认 2；内部上限 16，文本仍与普通解码一致） |
| `--mtp FILE` | 外部 MTP 草稿头（实验性，需 `STRATA_VK_MTP=1`；完整包自带 nextn 块时不需要它，见 `features/MTP.md`。原生 Vulkan、CPU-head hybrid、纯 CPU 三种放置都能运行，但文本在 tie 处可能与普通解码不同，见 KNOWN-ISSUES） |
| `--spec N` | 每次 MTP 草稿数（默认 1；`STRATA_VK_MTP_N` 可覆盖，便于对比不同宽度） |
| `--temp F` / `--top-k N` / `--top-p F` / `--min-p F` / `--repeat-penalty F` / `--seed N` | CLI 采样；与 serve 的 sampling 键相同，未给时仍为 greedy |

#### 兼容但未实现的参数 / Accepted, not implemented

下面这些参数会被解析或消费（不会报错，旧配置仍可加载），但本引擎不执行其语义：

- 专家/显存驻留：`--kv-resident`（接受但无效果，见 [KNOWN-ISSUES](KNOWN-ISSUES.md)）；
  `--expert-cache` 与 `--resident-experts`（等同 `--cpu-moe`，专家全部驻留主机内存）已实现。
- DFlash2 / draft：`--draft*`、`--dflash`、`--draft-window`、`--spec-min-p`。
- 多卡：`--gpus`、`--numa` 仍接受但忽略；`--device`/`--main-gpu` 在单卡上作为 `--gpu` 的别名。
- 前端传递但本引擎不执行的带值参数：`--conversation-cache-slots`、`--pool-cores`、`--peer-device`、`--vram-segment-mib`、`--expert-profile-save`、`--expert-profile-save-every`；它们只消费值，避免该值被当成模型路径。
- 服务/会话：`--host`、`--port`、`--api-key`、`--session*` 由 serve 层处理。
- 其它：`--threads-batch`、`--defrag-thold`、`--image-max-tokens`、`--vision-tokens`。

`--batch` / `--slots` / `--parallel` / `--batch-slots` 是例外：它们映射到同一个 slot 数。

#### 并行相关 / Parallelism

| 开关 | 说明 |
| --- | --- |
| `--split-mode layer\|row\|none` | `layer` 是分层流水（默认）；`row` 是**真张量并行**，需要后端暴露 `ggml_backend_split_buffer_type` **且**两侧都有 split 张量算子；本机只有 1 个 Vulkan 设备、CPU 侧没有 split 算子，所以引擎会在加载前说明缺哪一侧并回落到分层（`PERFORMANCE-LOG.md` §5.5.16/§5.5.17） |
| `--parallel N` / `--batch N` / `--batch-slots N` / `--slots N` | 同一套请求 slot 数；`--serve` 下每个 slot 一条 KV 序列，一次 batch 一起推进（引擎日志会打印 `N request slots`） |
| `--tensor-split a,b,...` | 多设备份额。列出两个设备时第二个是 CPU；据此得到的是**分层**而非行切分 |

## 4. 测量 / Measuring

测量这一节的前提：**这台机器上的读数会漂**。预填在同一窗口内可以差 12–16%，解码只差约 0.6%。所以
"哪个工具可信"比"有多少工具"重要。

### 4.1 可以信的读数

| 手段 | 为什么可信 |
| --- | --- |
| `GGML_VK_PERF_LOGGER=1` 的每图 `Total time` | 直接来自时间戳差，只报总量不报归属；**不要用它的 per-name 表排名**（错位一个节点，`PERFORMANCE-LOG.md` 有证据） |
| `python port/tools/ab_pp.py` | ABBA 成对交替 + 中位数，带 `--control` 零对照；预填改动只能用这种方式判定 |
| `build\bin\mm-probe.exe -b Vulkan0 -t tqk6 -m 2560 -n 1 -k 2560 --n-as 512 --n-used 10` | 单形状、单派发的隔离墙钟；`MUL_MAT_ID` 也能测（`--verify` 仅 `ops=1`） |
| `python port/tools/node-count.py` | 逐算子派发计数（派发条数是图的性质，不受窗口影响） |
| `python port/tools/logit-diff.py` | 两次 `--dump-logits` 的 top-1/top-k/KL 比较，用于后端等价性 |
| `python port/tools/gguf-budget.py MODEL.gguf` | 包的字节预算（按角色/类型），带宽论证的依据；只读元数据 |
| `python port/tools/gguf-tokenizer.py MODEL.gguf --out DIR` | 造出 `serve/server.py` 要的 tokenizer 目录并做编码往返验证；**vocab 必须来自被服务的模型**，`pre` 支持 `qwen35` / `qwen2` / `deepseek*` / `o200k` |
| **只换 `build\bin\ggml-cpu.dll` 做 A/B** | 把"重新构建"从测量里去掉，成对交替后噪声底比改源码重编小得多 |

`port/tools/` 里的一次性诊断脚本（`spec-*.py`、`ctx-ab.py`、`hybrid_matrix.py` 等）默认从 `STRATA_MODELS_DIR` 指向的目录取包（缺省是仓库根下的 `models/`），按 `Qwen/<目录>/<文件>.gguf` 找；脚本里不再写死某一台机器的绝对路径。该变量没设、目录里也没有对应文件时，脚本会在打开文件处失败，而不是把路径猜对。

### 4.2 会改变行为的开关（不是仪器）

| 开关 | 作用 |
| --- | --- |
| `STRATA_VK_F16ACC=1` | 建 f16-accumulate 的**分组**（`MUL_MAT_ID`）协同矩阵管线；该内核已被 oracle 认证，但它不是默认路径，整模型在 dense 一侧仍有回落问题（`PERFORMANCE-LOG.md` §4.5） |
| `STRATA_VK_F16ACC_DENSE=1` | 连 dense 的协同矩阵管线一起建；dense 那份 shader 会把 `-inf` 写进每个输出的第一个 BM tile，**给做 staging 的人做 A/B，不是给用户用的** |
| `STRATA_VK_F16ACC_NOID=1` | 只关分组那一半，用来隔离两臂 |
| `STRATA_VK_F16=off` | 强制全机 fp32 shader（等价 `--shader-family fp32`）；**它不是预填捷径**，留作诊断 |
| `STRATA_VK_MM_TILE` / `MMQ_TILE` | 浮点 / 量化矩阵乘的每线程输出瓦片，默认 `8x4` / `8x8`（这两个默认值是实测最优，见 `PERFORMANCE.md`） |
| `STRATA_VK_MAX_MATVEC_COLS=N` | 多少列以上让位给 mat-mat；默认 8。`ne1 == 1` 有硬编码捷径仍走 matvec |
| `STRATA_VK_STD_RM_MULT=N` | 标准量化 matvec 的每工作组行数倍数；默认值已是最优点，**加大到 12 会明显变慢** |
| `STRATA_VK_TQ_RM_MULT` / `_ID` | trellis matvec 的行数倍数；默认 20 之后基本饱和 |
| `STRATA_VK_HY4C_ID_ROWS=0` | Hy4c 路由专家的解码 matvec 退回"一行一个工作组"的内核，只用于 A/B。默认是紧凑内核：VQ4_128 / VQ4_64 把一个 64-lane 工作组排成 5 行 × 2 个 pass = 10 行（每行 12 个 lane 角色，60/64 条 lane 有活），codebook 每 10 行装一次，激活仍按单行走 L1；每个输出的归约仍是单行内核那条 64-lane `subgroupAdd`（把该行的 12 个 lane 值 shuffle 回 0..11），所以逐位相同。CSQ4/CSQ8 不参与（48-lane 的行本来就填满工作组，打包版本实测更慢），仍走单行内核 |
| `STRATA_VK_REPACK_Q4=<MB>` | q2_0 → q4_0 重打包缓存的内存预算，默认 **512 MB**；设 `0` 关闭整条重打包。q4_0 的整数点积内核在这台机器上更快，所以预填宽形状时回本、解码步没有张量够格时零成本 |
| `STRATA_VK_REPACK_MIN_N=<N>` | 参与重打包的最小列数，默认 1024（低于它的形状重打包不划算）|
| `STRATA_VK_REPACK_RESIDENT_PCT=<pct>` | 允许被重打包副本占用的显存百分比，默认 90，夹在 10-95 之间 |
| `STRATA_VK_HOST_IMPORT=<regex>` | 把匹配的权重放进"导入的主机内存"（`VK_EXT_external_memory_host`，4096 B 对齐）：loader 直接把文件读进这些匿名主机页，设备原地读，既不经过文件映射、也不做显存副本。值是张量名正则；`1` 等于 `blk\.0\.`。每个 chunk 只 import 一次，chunk 从 64 MiB 起按需增长、单个 import 上限 min(1 GiB, maxMemoryAllocationSize)，多个 tensor buffer 绑成同一个 chunk 的对齐子区间（`UPSTREAM-PATCHES.md` 有计数）。**本机驱动对导入的匿名主机页有独立上限：一个进程约 3.3-3.5 GiB**（3344 MiB 成功，下一个 496 MiB 与 245 MiB 失败；换成 1 GiB chunk 时 3020 MiB 成功、下一个 1008 MiB 失败），与 24.4 GiB 的 heap 无关（device buffer 可以超额占用并见到 32970/24379 MiB，导入页单独计数），也不是 RAM 上限（失败时仍有 37 GiB 空闲）。所以整份 2.924 GiB 的 dense 类可以单副本导入（3 chunk / 3 import，1024 与 262144 都是 15548），而 dense+hot（14.94 GiB）、hot+warm（21.82 GiB）、dense+hot+warm（24.74 GiB）整类导入都会在 ~3.3 GiB 处失败；其余专家栈在 1024 走 device、在 262144 的 H7 tiered 下留在 mmap（246 张量 / 19.2 GiB，0 次复制）。未显式设置时，tiered pack 会自动尝试把非专家 dense 类放进 arena；失败则清除变量并用普通 device buffer 重载一次。官方驱动不接受把 GGUF 的文件映射直接导入 |
| `STRATA_VK_KV_UNIFIED=1` | 打开 `kv_unified`；实测第二个序列直接 NaN，**负结果**，保留只为下次不用重写 |
| `STRATA_VK_PREFILL_CHUNK` / `STRATA_VK_NO_WARMUP` / `STRATA_VK_NO_COMPANION` / `STRATA_VK_COMPANION_DIR` | 引擎侧：预填分块、跳过预热、关闭/移动 f16 companion 缓存 |
| `STRATA_HY4C_AFFINE` | 指向一个文本文件，按 `csq4 a s` / `csq8 a s` 行把 CSQ 的 float codebook 换成直线 `level(k) = a + s*k`；`hy4c-probe --affine-csq4/8` 的拟合产物就是这个格式（`port/tools/hy4-affine-fit.py --emit-engine`）。不设时用包里的表；`--quant-plan` 的 `codebook: affine` 会写一个同格式文件并设置它 |
| `STRATA_VK_QUANT_PLAN` / `STRATA_VK_QUANT_PLAN_DIR` / `STRATA_VK_EXPERT_PLAN` / `STRATA_VK_HY4C_LAYOUT` | `--quant-plan` 的环境拼写、派生产物目录，以及引擎写入加载器的两个变量：专家重排 sidecar 路径和 layout 标签（`v1`/`int8`，int8 会在加载时校验 codebook 是否为 4/8 个 [-127,127] 的整数且 gcd 为 1）。引擎还会写 `STRATA_VK_QUANT_PLAN_RECORD`，指向本次加载的解析记录（报告引用它）。一般不要手写后两个，`--quant-plan` 会设置它们；手写只用于复现一次记录过的加载。见 `features/QUANT-PLAN.md` |
| 屏障回退 | 默认是"按缓冲收窄 + 按缓冲去重 + 空脏表跳过 + split-K 事件对"。`STRATA_VK_NO_BARRIER=1` 直接跳过屏障（**会读到陈旧数据，只用于给依赖本身定价**）；`STRATA_VK_NO_BARRIER_DEDUPE=1` 关掉去重；`STRATA_VK_BARRIER_GLOBAL=1` 退回全局内存屏障；`STRATA_VK_BARRIER_EMPTY_OFF=1` 关掉空脏表跳过；`STRATA_VK_BARRIER_EXEC_ONLY=1` 只保留执行依赖；`STRATA_VK_BARRIER_WIDE=1` / `_WIDE_STAGE=1` 退回宽屏障；`STRATA_VK_SPLIT_EVENT_BARRIER=1` 让 split-K 退回单屏障；`STRATA_VK_PREALLOC_COARSE=1` 让预分配标志退回粗粒度清除。**这些只用于 A/B 与二分，默认值才是实测更快的那个** |
| `STRATA_VK_INTDOT_OFF=1` | 关整数点积（`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`）做二分；**它会让 q8_0 的 mat-mat 回落出错**，见 `KNOWN-ISSUES.md` |
| `STRATA_HY4_ROPE_SECTIONS=a,b,c,d` | Hy4-Flash 文本包的 `hy_v4_flash.rope.dimension_sections` 缺失时，模型侧据此改走 M-RoPE（默认 `[12,10,10,0]`，`2*(a+b+c+d)` 必须等于 `rope.dimension_count`）。**只有 `--vision`/`--mmproj` 的引擎进程和 `strata-vision` 会设置它**，纯文本运行的 token 流因此不变；显式设置的值优先，包里自带 sections 的包不看这个变量。见 `features/VISION.md` |
| `STRATA_CONV2D_DIRECT=0` | 关掉图像编码器在 Vulkan 上把 patch/merger 卷积建成直接 `CONV_2D` 的开关：`strata-vision` 选到 Vulkan 设备后默认写成 `1`（`set_env_default`，显式设置优先），`0` 时回到 im2col + `MUL_MAT`。只有 `ggml_conv_2d` 读它，而且只对"stride == 滤波器尺寸、无 padding、无 dilation、f32 滤波器与输入"这一类生效；`--gpu cpu` 或无 Vulkan 设备时不设置。见 `features/VISION.md` §8 |

### 4.3 只打印、不改变结果的诊断

- `--logits-file FILE`（旧名 `--dump-logits`）：把 prefill 最后一行的 logits 写成 `n_vocab` 个 f32，供 logit 对比工具使用。

| 开关 | 打印什么 |
| --- | --- |
| `STRATA_VK_TIME=1` | GPU 侧时间桶（record / submit / wait / dispatch / barrier / fusion / end） |
| `STRATA_VK_PIPE_LOG=1` | 逐节点标记 + 逐 dispatch 一行（pipeline 名 + 工作组数）；`node-count.py`、`attribute_pipes.py`、`zip-node-pipe.py` 读它 |
| `STRATA_VK_FUSEDBG=1` | 每次选中的融合名，以及每个被拒的 `MUL_MAT+ADD` 及原因（H17 的符号折入出现为 `FWHT_SIGNS`） |
| `STRATA_VK_HADAMARD_TRACE=1` | 建图后打一行旋转节点计数：`N Hadamard rotation node(s) [width x count: ...], M of them with a sign multiply`（`H17`） |
| `STRATA_VK_GRAPH_REUSE_EXT=0` | Disable the now-default Hy4 decode graph reuse. With it on (the default), the Engram rows are re-gathered per ubatch and the topology is reused; tokens are byte-identical on 1024/f16 and 262144/q4_0, host work drops ~43 ms/token, decode is ~+21% at 1024/f16, and 262144/q4_0 has no usable wall gain. `LLAMA_GRAPH_REUSE_DISABLE=1` still forces rebuilds. |
| `STRATA_VK_FWHT_FOLD_SIGNS=0` | 把 Hadamard 旋转前的逐元素符号乘折入 `fwht.comp`：符号乘不再单独 dispatch，由读取它的每个 transform 自己应用，所以一次 dispatch 完成一次旋转（reshape 有多个读者、或调度顺序里夹了别的节点时也一样）。transform 的目标与激活完全是同一段 F32 存储时也折入：着色器先把整行读进寄存器再写回，原地变换逐位不变；部分重叠仍拒绝。这样 421 个带符号的旋转全部折入，只有 `token_embd` 的反变换因符号在 transform 之后而保留两次 dispatch。默认开启；`=0` 关闭；见 `UPSTREAM-PATCHES.md` H17 一节 |
| `STRATA_VK_FWHT_FOLD_TRACE=1` | 每张图打一遍 H17 分类：旋转数、旧折入数、每个未折入旋转的旧失败原因（`multi_use` / `reshape_multi_use` / `order_between` / `dispatch_between` / `window` / `shape`）、新方案能接多少、以及新方案的阻断原因（`reader` / `shape` / `lifetime` / `output` / `no_consumer`）；旧折入里被 overlap 挡下的旋转另打一行 `old fold overlap: exact in-place N, partial N`。需要同时设 `STRATA_VK_FWHT_FOLD_SIGNS=1`；诊断用，不改状态 |
| `STRATA_VK_COOPDBG=1` / `COOPMAT_LOG=1` / `COOPMAT_DUMP=1` | 协同矩阵的门禁与形状判定 |
| `STRATA_VK_EVAL_GRAPH=1` | 只走图不读回，打印每个节点及其输入（静态检查图结构） |
| `STRATA_VK_ADMIT_DEBUG=1` | 准入处与首 token 处的 top-1/top-2 采样行 |
| `STRATA_VK_HOST_IMPORT_TRACE=1` | 每次 matmul 绑定到导入的权重缓冲时打印一行；加载时另逐张量打印 `loader: read ... not through the mapping`（证明它是直接从文件读进 arena 的，没有读文件映射）并给出一个汇总 |
| `STRATA_VK_MAP_TRACE=1` | 加载时逐张量打印 `[mmap] <tensor> (X MiB) keeps the mapped pages (CPU_Mapped, file offset N)`：该张量的存储就是文件映射（host-pointer buffer），没有 CPU 副本；每个 CPU 上下文另有一行 `N mapped range(s), X GiB stay in the mapping`，加载结束给出 `mmap placement: ... keep the mapped pages; ... copied into a CPU buffer`。被复制出映射的 CPU 张量逐张量打印 `[mmap] copy ...`，host 类型装不下映射时（如 CPU_REPACK）有一行 WARN |
| `STRATA_VK_SEG_LOG=1` / `VERBOSE=1` / `BACKTRACE=1` | 分段日志、详细日志、崩溃回溯 |
| `STRATA_VK_REPACK_SELFTEST=1` / `ROUNDTRIP_SELFTEST=1` | 不需要模型的自检，秒级：前者比对 q2_0→q4_0 重打包与 CPU 的块结果，后者量一次主机往返（下/上行各 40 KB）的提交与同步耗时 |
| `STRATA_VK_RDC*` | `RDC=<step>` 抓一个 decode step，`RDC_PREFILL=1` 改抓 prompt prefill（flash 崩溃发生在 prefill，decode 抓不到）；`RDC_PATH`/`RDC_MB` 指定文件和软上限。DLL 在 Vulkan 实例创建前 preload，异常终止时会尝试 finalize |
| `STRATA_VK_MEM_AUDIT=1` / `--mem-audit` | 在 load 与首 token 各打印一次常驻内存账本：按权重类别/放置位置（device / `Vulkan0_Import` / `CPU_Mapped` / CPU）给出 requested/committed/peak，另外单列 model buffers、KV（请求类型与实际类型）、attention rotation、scheduler compute、prealloc x/y/split_k/add_rms、sync staging、parameter block、Hy4c device scale planes、q2_0 repack、import arena chunk/range/private、Engram on-disk、companion、进程 RSS/private 峰值和 VK heap 使用量；还打印 dense import / dense+hot / total 三个 advisory cap 与 single-copy 对账。关闭时不采集、不打印；这些 cap 不是引擎会强制执行的分配上限 |

### 4.4 引擎侧开关（与后端无关）

| 开关 | 作用 |
| --- | --- |
| `STRATA_VK_GPU` | 压过设备选择 |
| `STRATA_VK_MTP` / `_N` / `_CPU_HEAD` | 打开 MTP 起草、草稿长度、把外部草稿头放到 CPU（hybrid）。**包内 nextn 块不需要 `--mtp`，也不需要新开关**：`STRATA_VK_MTP=1` 时由模型头部的 `nextn_predict_layers` 决定（Hy4、Bonsai 2.5 的 `-mtp` 文件）；草稿 KV 是窗口与目标相同类型的缓存，见 `features/MTP.md`。默认关闭；文本在 tie 处可能与普通解码不同 |
| `STRATA_VK_LOOKUP` / `_NM` / `_DEBUG` | 前缀复用（lookup）开关与调试输出 |
| `STRATA_VK_EXPERT_SPLIT` / `_ROW_SPLIT` / `_ROW_SPLIT_TENSORS` | 专家/行切分放置的实验开关；默认关闭 |
| `STRATA_VK_NPU_FORCE` / `_MBUF` / `_VMEM` | Hexagon NPU 放置；仅 11/19 预编译 host dll + 签名 v81 skel 这一对可用（2026-12-02 `ADD` 87/87），模型放置默认仍关，`_FORCE=1` 才尝试（`features/NPU.md`）|
| `STRATA_VK_PERF_CAP` / `STRATA_VK_PROFILE` | 采样与分段计时 |
| `STRATA_NO_ENGRAM_COMPRESS=1` | 安装时不生成 `.engram` 无损块容器；用于磁盘临时空间不足或想保留原始表的场合 |
| `STRATA_VK_RAM_BUDGET_SOFT=1` | 显式 `--ram-budget` 超限时只记录并继续；默认在模型/上下文/MTP 三个提交点失败，避免带着超限继续跑 |
| `STRATA_HY4C_INT8_DOT=1` | 把 Hy4c CSQ/VQ 的 CPU traits 切到 int8 codebook × Q8_1 vec_dot；默认关闭，见 [`features/HY4C-INT8-DOT.md`](features/HY4C-INT8-DOT.md) |
| `STRATA_PLE_IO` | `--ple-io` 发布给 overlay 的等价物（`direct`/`ram`）；显式 `--ple-io` 优先，未给时引擎用默认的 `direct` 填入 |
| `STRATA_CPU_MASK` / `_THREADS` | 压过 CPU 后端的大核亲和与线程数 |
| `STRATA_VK_EVAL` / `_EVAL_GRAPH` | 只求值 / 只走图不读回，静态检查用 |
| `STRATA_VK_SPLIT_TRACE=1` | Print one `[split]` line per scheduler split and a per-graph `[split-sum]`: wall, previous-fence copy wait, host `MUL_MAT_ID` count/compute, prefetch count. Diagnostic only; default off. |
| `STRATA_VK_ASYNC=1` | Do not set `GGML_VK_DISABLE_ASYNC`; the backend may use its async copy path. Default off because the measured overlap is inside the machine's drift; exactness is byte-identical. |
| `STRATA_VK_MOE_OVERLAP=1` | With async, move the tier head/tail index lookups to the CPU so the Vulkan scheduler can prefetch the host tier's router rows; exact, default off. |
| `STRATA_VK_EXPERT_PREFETCH=1` | Accepted and logged; the next layer's router does not exist yet, so no blind hot/warm prefetch is performed. Use the overlap switch for the only legal prefetch. |
| `STRATA_VK_ROUTER_TRACE=<path>` | 把 fused router 每层选中的 expert id（`ffn_moe_topk-<layer>`）写成 H9RT v1 二进制文件；只读、默认关闭，读回方式与 `STRATA_VK_EVAL` 相同，所以这次运行**不是计时运行**。分析用 `port/tools/expert-frequency.py`，见 `features/EXPERT-REORDER.md` |

其余（`PACEDBG`、`ADRENO_TUNING`、`RDC_MB`、`RDC_PATH` 等）是开发过程中的临时调试项，保留在代码里但不作为文档承诺。

### 4.5 批量的当前结论

`--parallel N` / `--batch-slots N` 让 N 个请求共用一份权重，**正确性已验证**（32 槽时槽 0 的 token 流与单独运行
逐 token 相同）。但**不要引用任何历史加速比**：早先的 4.27× 是坏内核的读数，已撤回；随后一次 32 槽测量是
**约 1.00×**（每步 ≈ 32 × 单条时间）。当前能说的只有"协议与正确性成立，吞吐收益未获证实"。
历史曲线见 `PERFORMANCE-LOG.md`，不要复制到别处。

## 5. 门禁 / Gates

交付前跑一次，全部通过才提交：

```powershell
# 0) 后端等价性：同一模型、同一模板化 prompt，CPU 与 Vulkan 各存一份 logits，比相关性与 argmax
#    （token 流比较会漏掉整类错误：f16-accumulate 的 coopmat 内核就是在 32-token 比较下活了很久，见 §4.1）
build\bin\strata-vk.exe --native M.gguf --tokens 248045,846,198,9419,248046,198,248045,74455,198 --n 1 --gpu cpu --dump-logits tmp-cpu.bin
build\bin\strata-vk.exe --native M.gguf --tokens 248045,846,198,9419,248046,198,248045,74455,198 --n 1 --dump-logits tmp-gpu.bin
#    期望：corr >= 0.999 且 argmax 相同；实测 27B 0.99967、35B 0.99906、Gyro-S 0.9982（cooperative 默认开）/ 0.9983（关掉），argmax 均相同
#    （模板化 prompt 的 id 用 tools/strata_tokenizer.py 的 Tokenizer.from_gguf(...).encode(tmpl, parse_special=True) 取）

# 1) 参考 token 流（GPU 路径必须逐 token 相同）
build\bin\strata-vk.exe --native D:\models\pack.gguf --tokens 9707 --n 32
#    期望：16451,18,13,20,12,21135,487,328,31788,24894,8015,19,9546,487,328,74,24050,12283,17,13,20,487,328,40819,12,20,1293,198,262,28539,283,498

# 2) 后端 oracle
build\bin\test-backend-ops.exe -o MUL_MAT -b Vulkan0     # 期望 0 failures
#    注意：它只覆盖默认管线；STRATA_VK_F16ACC=1 的分组 cooperative 管线要单独跑 `-o MUL_MAT_ID`（实测 1168/1168 通过）

# 2b) cooperative 内核的最小自检（不需要模型，秒级）。tile 退化时这一步是**全零**：
#     `dev/cpu` 比值应落在 0.98-1.00；全零或 nmse 1.0 就是 MMA 循环没跑（PERFORMANCE-LOG.md §4.4/§4.5）
$env:STRATA_VK_F16ACC='1'; build\bin\mm-probe.exe -b Vulkan0 -t q4_0 -m 512 -n 64 -k 512 --verify
Remove-Item env:STRATA_VK_F16ACC
#    已知：2026-11-19 起整模型 `--dump-logits` 是有限的（trellis 类型的 cooperative shader 选错已修，PERFORMANCE.md 4.2）

# 3) lint（C/C++ 与 JS/TS；根目录 .clang-tidy 是唯一配置）
python tools/check --only lint-cpp,lint-js,lint-overlay
#    lint-overlay 对 overlay 中参与编译的文件用同一份 .clang-tidy 检查；vendored 的既有告警冻结在
#    port/tools/clang-tidy-overlay-baseline.json，只允许减少，新文件/新检查/数量增加会失败
#    MSVC ARM64 SVE/NEON 翻译单元先按原生 target lint；解析失败时以 x64 target 重试，只覆盖可移植代码
#    clang-tidy 的查找顺序：STRATA_CLANG_TIDY -> PATH（装 LLVM/clang-tidy 即可，不依赖 IDE）；需要 build/compile_commands.json
#    JS/TS：node --check + tsc --noEmit；没有 node_modules 时 TS 部分记为 skip

# 3b) 文档与编码
python port/tools/check-encoding.py        # 期望 0 damaged
python port/tools/audit-docs.py            # 期望 0 problems

#    Node 不在 PATH 上时：`tools/check` 的 host-* 与 snapshot 步骤、以及 Python 套件里探测 `node` 的用例，
#    都可以用 `STRATA_NODE` 指向 node 可执行文件（`STRATA_NPM` 可选，指向 npm）。没有 npm 时可用 `STRATA_PNPM` 指向 pnpm；host-* 脚本仍能运行，但要求 app/host/node_modules 已存在，因为 pnpm 不能套用 package-lock.json。以上都未设置时按 PATH 查找。

# 4) overlay 与 third_party 一致（工具自己报告差异数量，不依赖 shell 的 heredoc）
python port/tools/check-overlay.py          # 期望 "differ from the tree: 0" 且 "in the overlay but not in the tree: 0"
```
