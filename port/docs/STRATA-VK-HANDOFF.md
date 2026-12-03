# strata-vk 内存策略交接：只列未完成项

**范围**：内存访问、CPU/GPU 分工与同步、算力/带宽/缓存利用。  
**状态**：`部分` = 有骨架/开关/单模型路径，但还没覆盖 Hy4 或还没测完；`未做` = 没有实现，或只解析了 flag 但没接行为。  
所有“预期”都是待验证假设，不是性能承诺。本文是方向清单，数字来自交接时的源码与探针，本轮没有重测；落地状态以
`features/TASKS.md` 的 H 组和实际代码为准。

---

## 0. 审计结论

### 0.1 决策相关事实

| 项 | 数值/判断 | 备注 |
|---|---:|---|
| 内存 | 48 GiB LPDDR5X-9523，192-bit（3×64-bit），理论 228.5 GB/s | 三通道 |
| Vulkan 原生 heaps | 24,379 MiB + 4,096 MiB + 15.6 MiB tile | 合计约 27.8 GiB；小于 backbone 34.92 GiB |
| GPU stream read | 约 100–108 GB/s（引擎）；110–118 GB/s（1 GiB 纯读）；2 GiB 时 84.7 | host-visible 纯读约 101 GB/s |
| CPU stream read | 约 155 GB/s @ 14 threads | 需用本机 STREAM 复核 |
| GPU copy | 127.7–129 GB/s | 读+写；写路径更窄 |
| CPU+GPU 同时（第三方） | 169.3 GB/s（GPU 74.86 + CPU 94.78） | 不是本机实测；共享带宽不叠加 |
| 写带宽 | 约 74 GB/s（AIDA64 同型号） | copy/中间写会拖低有效带宽 |
| GPU 缓存 | 2 MB L2 + 8 MB SLC + 18–21 MB HPM；tile heap 15.6 MiB | HPM 不是 HBM；可编程 tile 只有 15.6 MiB |
| CPU | 12 P + 6 E，**18 物理 / 18 逻辑，无 SMT** | `GetLogicalProcessorInformationEx` 已确认 |

### 0.2 设备级约束（与具体模型无关）

- cooperative matrix 没有 f32-accumulate；f16 累加精度论证已关闭。这是硬件/驱动事实，不是 Qwen 专属。
- `VK_EXT_memory_priority` 不存在；只能用 `VK_EXT_memory_budget` 观测。这是扩展事实。
- 32 KiB shared、64×64 cooperative tile 是设备上限；Qwen 上 128×128 block 是 152–162 tok/s、64×64 是 183 tok/s（`PERFORMANCE.md` §4）。Hy4c 的 prefill 路径不同，未测，不能把 Qwen 的 64×64 结论直接当 Hy4c 的关闭依据。

### 0.3 审计依据

- Qwen 参考包 `C:\Users\Fuxfantx\C-Res\Qwen\3.8-Flash-Next-Q2` 存在（Q2_0 两个 shard、mmproj、mtp）；`--split-cpu` 在 `port/engine/vk-options.cpp:211`。
- Qwen 的历史数字已和 `PERFORMANCE.md` §2/§4、`TUNING.md` §2.3 对照；本对话没有重跑 Qwen 端到端，因此这些是“文档/源码互证”，不是新的测量。
- `port/engine/vk-devices.cpp:351-390` — `plan_cpu_affinity()`：CPU 后端 P 类减一、12 vs 11 的测量。
- `port/engine/vk-main.cpp:398-400` — Vulkan 后端在 `perf_cap=100` 时不设 affinity mask。
- `port/engine/vk-options.h:140-143` — `pcie_frac`/`pcie_mode`/`pool_workers` 只解析、未接行为。
- `port/llama-overlay-vanilla/src/models/hy4flash.cpp:545-643` — Engram 用 `fopen/fseek/fread` 同步读。
- `third_party/.../ggml-vulkan.cpp:19324-19345` — Hy4c 的 `supports_op` 与 scale 绑定；当前显式拒绝 Hy4c
  `MUL_MAT_ID`（专家仍在 CPU），新增 expert kernel 后再打开。
- `third_party/.../ggml-vulkan-buffers.cpp:393` — `external_memory_host` 的 import 只在 multi-device 路径打开。
- `PERFORMANCE.md` §3/§4、`TUNING.md` §2.1/§2.2/§4 — 已落地/已关闭/半成品清单；Qwen 证据见 `PERFORMANCE.md` §4 / `TUNING.md` §2.3。

---

## 1. 优化内存访问（只列未完成）

| # | 状态 | 策略 | 现在到哪 | 还差什么 / 风险 |
|---|---|---|---|---|
| A2 | 部分 | 256 B/512 B 行对齐与 padding | 最新 Hy4 包 `general.alignment = 512`，所有张量偏移是 512/16 的倍数；运行时读头部、不假定 4096。Hy4 行只有 24–96 B | 行级 padding 未做；需要测 padding 对包体积/带宽的净收益 |
| A11 | 未做 | 2 MB 大页/大分配 | 现有分配器按 buffer 分配 | Windows 大页权限、GPU 分配器配合；先测 TLB miss |
| A12 | 未做 | channel-aware 连续 interleave | 现有访问是连续 row-major | 需要知道实际 interleave 粒度；避免 stride 只打一个通道 |
| A13 | 部分 | CPU P-cluster 局部性 | CPU 后端有 P 类 affinity；Vulkan 默认没有 | 没有按 cluster 切任务；跨 cluster 访问可能仍在 |
| A14 | 未做 | 防 false sharing 的 cache-line padding | 没有专门布局 | 先测 worker 计数器/任务队列是否同 line |
| A15 | 部分 | 小 tile/小 ring 双缓冲 | 有 prealloc/dirty-set；没有 Engram/上传 ring | 不能变成第二份权重；只允许小 tile |
| A16 | 未做 | bulk copy 交给 copy engine | 多数路径仍用 compute copy | UMA 上收益待测；不能产生第二份数据 |
| A17 | 部分 | backbone 单副本 | `--load-mode direct/mmap` 只是加载方式；`Vulkan0_Import` 把整个 2.924 GiB dense 类读进 arena（3 chunk / 3 import，1024 与 262144 都是 15548，见文末 H1 记录）；驱动对导入主机页的独立上限约 3.3-3.5 GiB / 进程 | 31.95 GiB experts 无法进入导入页（会在 ~3.3 GiB 处 OOM）；其余张量仍走 mmap/device 副本；文件映射导入仍被驱动拒绝 |
| A18 | 部分 | KV 单副本 | H3 账本（2026-12-01）实测：1024/f16 KV 50.5 MiB；262144 生产 q4_0 混合映射 5518.0 MiB（mla/lid q8_0 + swa q5_1），f16 参考 12928.0 MiB。KV 在 Vulkan0 自己的 buffer，无 host mirror | q4 新基线 15176；该项不在 `features/TASKS.md` 的开放行里 |
| A19 | 部分 | runtime arena 复用/别名 | H3 账本把 prealloc x/y/split_k/add_rms、param block、sync staging、Hy4c scale planes、q2_0 repack 分开计数；它们各自独立、跨图复用，不互相 alias；没有持久 arena/suballocate | 峰值由 ledger 的 OS peak 与两次快照记录；KV 与 weights/compute 不 alias |
| A20 | 未做 | Engram direct I/O + 小 ring | `engram_rows()` 用 `fopen/fseek/fread`，是 buffered stdio；`--ple-io` 只被记录 | 需要 `FILE_FLAG_NO_BUFFERING`/O_DIRECT + 4 KiB 对齐 + 异步 ring；4 KiB 读会放大 |
| A21 | 未做 | Engram 即时丢弃 | `fread` 后没有显式释放/限流 | page cache 可能保留 22.92 GiB；需要限制 lookahead、用完即弃 |
| A22 | 部分 | 审计隐式 staging | H3 账本实测 sync staging 3.4 MiB（1024/f16）/ 2.8 MiB（262144）；import arena 2984.0 MiB（ranges 2981.6）；warm/cold 19665.6 MiB 在 `CPU_Mapped`，0 复制（delta +16.4 MiB 对齐）；dense 类由 loader 直接读进导入页，不再 staging | 1024 时专家全在 device；262144 tiered 用 mmap 而不是 staging copy；导入页仍受 ~3.3 GiB 驱动上限 |
| A23 | 部分 | matvec 激活常驻 | Qwen Q2_0 已到流读上限约 97%，可省的激活流量 <0.1% 字节（`TUNING.md` §2.3） | Hy4c CSQ/VQ 的 matvec 不同，未测；先测再决定 |

---

## 2. 降低 CPU×GPU 同步成本、修正分工（只列未完成）

| # | 状态 | 策略 | 现在到哪 | 还差什么 / 风险 |
|---|---|---|---|---|
| B1 | 未做 | token 级流水：GPU 解码 t，CPU 算 t+1 的 Engram hash/行地址 | Engram 在 graph build 时同步 gather | 需要 token 前瞻 + 小 ring；不能改变采样结果 |
| B2 | 未做 | layer 级流水：GPU 算 i，CPU 准备 i+1 | 没有跨层预取 | 依赖上一层输出；只对可预测部分有效 |
| B3 | 部分 | router 结果异步回读 | GPU `MUL_MAT_ID` 直接消费 ids；没有 host 异步回读 | Hy4 的 MUL_MAT_ID 只在窄形状可用；宽形状回 CPU |
| B7 | 部分 | 批量提交 + 持久 command buffer | 有 command buffer 复用/prealloc；Qwen 上 command replay 受生命周期阻塞 | 没有多层/多 dispatch 一次 submit；debug 更难 |
| B8 | 部分 | timeline semaphore + 窄 barrier | narrow/per-buffer barrier 已落地；后端有 timeline semaphore 代码 | 没有用 timeline 把跨层/上传/回读串成流水 |
| B10 | 未做 | 小 ring 双/三缓冲 | 只有 prealloc；没有上传/回读 ring | 不能缓冲整层/整份 KV |
| B12 | 部分 | 按专家分工，不按层分工 | 有 `--cpu-moe` / `--n-cpu-moe`（按层）；Hy4 包有 hot/warm/cold 栈 | 没有“每个专家一个 home”的放置策略 |
| B13 | 部分 | CPU 只预取，不 matmul | Hy4 无 GPU 路径时 CPU 做 dequant+dot | 没有把“预取”和“计算”拆开；CPU 仍在算 |
| B15 | 部分 | 少量 token 在飞 | MTP/spec 机制存在 | 不能复制整份 KV；多 token 的 KV 窗口未测 |
| B17 | 部分 | 单写者/所有权交接 | 有 barrier/prealloc | 没有显式 per-buffer owner；错误交接会读旧数据 |
| B18 | 部分 | KV 对 CPU 只读元数据 | KV 在 VRAM；CPU 只做长度/位置管理 | 是否有 host 副本未审计；调试路径可能复制 |
| B19 | 未做 | Engram 预取深度有上限 | 没有 lookahead 限制 | 需要测 32 行/token 的重复率与 ring 大小 |
| B21 | 部分 | 按层 CPU/GPU split | `--split-cpu` 存在；Qwen 上 15% 层放 CPU 掉约 41% decode 且改变文字（`PERFORMANCE.md` §4） | Hy4c 未测；不能直接当 Hy4c 的结论 |
| B22 | 部分 | 持久 kernel / command replay / SCALE/ADD batching | Qwen 图没有相邻 dispatch，或受 command-buffer 生命周期阻塞（`PERFORMANCE.md` §4） | Hy4c 图不同，未测；先看是否有可合并节点 |
| B23 | 部分 | cache warming / 多队列 submission | Qwen 上无收益，或只是测量假象（`PERFORMANCE.md` §4） | Hy4c 未测；不要先开默认 |

> 已覆盖：B4（Engram hash 在 CPU）、B5（采样在 CPU）、B6（单一提交线程）、B9（无 `vkDeviceWaitIdle` 式同步）、B11（不回读 hidden state）、B14（控制线程/worker 池分离）、B20（fence 完成）。

---

## 3. 尽量利用 CPU+GPU 算力（只列未完成）

| # | 状态 | 策略 | 现在到哪 | 还差什么 / 风险 |
|---|---|---|---|---|
| C1 | 部分 | Vulkan 后端的 11 P-core 绑定 | CPU 后端 `plan_cpu_affinity` 已默认 P 类减一；Vulkan 默认 `perf_cap=100`，不设 mask | 需要给 `strata-vk` 的 CPU 回退/worker 池单独的 P 类 mask；否则会跑 E 核 |
| C3 | 部分 | CPU NEON/int8 冷专家 | CPU 后端已有 Q2_0 等量化点积；Hy4 的 CSQ/VQ CPU 回退是 dequant f32 | 没有 Hy4 类型的 int8/NEON 内核；CPU 算力有限 |
| C4 | 部分 | GPU int8 dot / f16acc coopmat | Q2_0 有 integer dot；coopmat 只有 64×64 f16acc | Hy4 CSQ/VQ 仍走 f32 codebook；没有 int8 版本。**H21 已关闭（2026-12-02）：int8 coopmat 实测 0.51-0.57x dp4a，VQ 无整数表示，这一格不再作为待办**（`features/H21-INT8-COOPMAT.md`） |
| C5 | 部分 | 按 Hy4 形状 autotune tile | `STRATA_VK_MM_TILE` / `MMQ_TILE` 存在，但只扫过 Qwen 形状；当前 n=1 matvec 154–205 GFLOPS，prefill n=512 只有 1.4–6.7 GFLOPS | Hy4 的 K/M/N 未扫；prefill 仍是 1×1×1 路径 |
| C6 | 部分 | 专家分组/批量 matvec | `MUL_MAT_ID` 对 ≤32 token 有专用 kernel | 更宽的 MUL_MAT_ID 回 CPU；需要分组/重排 |
| C9 | 部分 | compute/memory 双缓冲 | 有 prealloc buffer | 没有按 tile 的 compute/prefetch 双缓冲 |
| C10 | 部分 | CPU/GPU 只处理不相交数据 | 设计上 GPU 权重、CPU Engram/元数据 | 没有强制的数据归属；仍可能抢同一 buffer |
| C11 | 部分 | tiny grid 合并 | Qwen 约 90% decode dispatch ≤320 个 workgroup，median elementwise 只有 1 个；Qwen 上没有相邻节点可并（`PERFORMANCE.md` §2） | Hy4c 未测；先看 graph 是否有可合并节点 |

> 已覆盖：C2（worker 自旋/休眠）、C7（elementwise 融合）。C1 是部分（仅 CPU 后端）；tiny grid 见 C11，Hy4c 未定论。

---

## 4. 尽量利用带宽与高速缓存/HPM（只列未完成）

| # | 状态 | 策略 | 现在到哪 | 还差什么 / 风险 |
|---|---|---|---|---|
| D2 | 未做 | HPM 只放 transient tile | 扩展已确认可用：15.6 MiB tile heap；还没有代码使用 | 15.6 MiB；`tileBufferTransfers=1`、`queueSubmitBoundary=0`；不能复制 KV/backbone |
| D3 | 部分 | 2 MB GPU L2 的 cache-aware tiling | 有 8x4/8x8 tile | Hy4 的 tile/activation/输出未按 L2 容量调 |
| D4 | 未做 | 8 MB SLC 共享 | 没有显式利用/观测 | SLC 分配策略未知；可能被其他引擎挤占 |
| D5 | 部分 | CPU P-cluster L2 绑定 | 有 P 类 affinity | 没有按 16 MB cluster 切任务 |
| D6 | 未做 | HPM/SLC 命中率纳入指标 | 没有计数器 | 需要 profiler/驱动支持；否则只看 DRAM GB/s 会误判 |
| D12 | 未做 | CPU/GPU 相位分离 | 没有调度层 | 可能牺牲并行度；先测 169→177 是否真实 |
| D16 | 未做 | 单副本预算审计 | 没有统一预算表 | 需要分配器可见性；否则“优化”会偷偷多占一份 |
| D17 | 未做 | Engram 不进 SLC/L2 长驻 | 现在 buffered `fread`，page cache 可能长期保留 | 需要 direct I/O 或显式丢弃；重复命中会变慢 |
| D18 | 部分 | KV 原地窗口访问 | attention 直接读 KV | 没有显式“不建第二份 KV”的保证；需审计 |
| D20 | 未做 | 内存压力早退 | 没有预算模型 | 超预算时应降级，而不是换页 |

> 已覆盖：D1（tile heap 已查询）、D7（通道 interleave 与 A12 合并）、D8（读为主的设计）、D9（格式压缩）、D10（大页与 A11 合并）、D15（`VK_EXT_memory_priority` 不存在）、D19（headroom 已由 resident budget 覆盖）。多队列见 B23；D13 是系统设置，不是 repo 策略。

---

## 5. 不建议 / 防坑

- **不要复制第二份 backbone/KV/runtime**：34.92 + 3.2–3.4 + 4–6 GiB 已经接近 47.6 GiB。
- **不要同时让 CPU 和 GPU 扫大权重**：combined 约 169 GB/s，不是 228。
- **不要用 copy 当模型带宽基准**：copy 是读+写，写只有约 74 GB/s。
- **不要按层做 CPU/GPU split**：Qwen 上已测负收益（B21）；Hy4c 未测，不应默认开。
- **不要把整层专家或持久 KV 放 HPM**：15.6 MiB 放不下，而且会变成第二份；HPM 只放 transient tile。
- **不要让 Engram 在 RAM/page cache 长驻**：22.92 GiB 会挤掉 backbone/KV。
- **不要假设 GPU 有 3 通道**：纯读只有 110–118 GB/s；host-visible 约 101。
- **不要用旧 `PERFORMANCE-LOG.md` 的单次数字**：prefill 可漂 12–16%，且部分运行已撤回。
- **不要为合成 74.2% 牺牲真实 cache 命中**：HPM/SLC/L2 的 effective bandwidth 更值得看。
- **不要在没有门禁的情况下改文本相关路径**：采样、KV、Hadamard 的顺序都可能改变输出。

---

## 6. 开放问题

1. **Engram 行在 token 间的复用率**：需要实际路由/trace；复用低就不该做行级缓存。
2. **runtime buffer 真实峰值**：H3 账本（2026-12-01）给出 1024/f16 runtime 1157.1 MiB（其中 Hy4c scale planes 1149.6）、private peak 40511.1 MiB；262144 tiered runtime 395.5 MiB（scale planes 388.5）、private peak 33183.8 MiB。旧的 4–6 GiB 估计不适用于本包；峰值以账本为准。
3. **CPU/GPU 相位分离能否把 combined 从 169 推到 177**：需要真实负载 combined 测量。
4. **external memory 承载 34.92 GiB backbone 的带宽/延迟**：驱动对导入主机页的独立上限实测约 3.3-3.5 GiB / 进程（3344 MiB 成功，下一个 496 MiB 与 245 MiB 失败；dense-only 3208 MiB 成功），34.92 GiB 需要约 35 GiB，是上限的 ~10 倍；带宽/延迟测量被该上限阻塞。
5. **Engram async 队列深度**：同步 4 KiB/1 MiB 已测；需要 overlapped/多线程测 32 行/token 能否压到 2–3 ms。
6. **Hy4 的 Q4_0 KV 误差**：非 flash 路径已走通，生产映射 39.65 GiB PASS；q4 基线 token 15176，误差本身仍是开放项。
7. **strata-vk 的 Vulkan 后端是否该默认 11 P-core**：CPU 后端已有 11 的测量，Vulkan 后端默认还是 18 核；需要 A/B。

---

## 7. 本次探针

源码在 `C:\Users\Fuxfantx\A-Works\Hy4-Works\analysis\probes`：

| 文件 | 用途 |
|---|---|
| `cpu_topo.cpp` | `GetLogicalProcessorInformationEx`：18 物理 / 18 逻辑，无 SMT |
| `vk_probe.cpp` | Adreno 扩展、heaps/memory types、tile memory、external memory |
| `vk_read.comp` / `vk_read_bw.cpp` | 1 GiB 只读带宽；device-local 与 host-visible |
| `engram_io.cpp` | Engram shard 的 `FILE_FLAG_NO_BUFFERING` 4 KiB / 1 MiB 读 |
| `C:\Users\Fuxfantx\A-Works\Hy4-Works\analysis\gpu_bench.cpp` | Q4_0/Q2_0 与 Hy4c 形状基准 |

探针不是运行时路径；结果已并入 §0.1、§0.2、A17、A20、C5、D2；§6 只列仍未解决的问题。

---

## 8. 一句话交接

**别再重复单一布局、shared codebook、fused dequant、narrow barrier、tile 8x4/8x8 这些已落地项；现在只做三件事：单副本/外部内存、Engram 走 SSD 的异步小 ring、以及 Hy4 的 tiled prefill；另外别忘了 strata-vk 的 Vulkan 后端还没有默认 11 P-core。**

## H3 审计读数（2026-12-01）

`STRATA_VK_MEM_AUDIT=1`（或 `--mem-audit`）在 load 与首 token 各打印一次账本。Hy4-Flash-Compact，9707/n1，每行一次运行；1024 行返回 15548，262144/q4_0 行返回生产 q4_0 基线 15176：

| 运行 | model buffers | KV | compute | runtime | 合计 | RSS peak | private peak | VK heap used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024/f16 默认 | 34565.8 | 50.5 | 800.5 | 1157.1 | 36576.4 (35.72 GiB) | 38128.4 | 40511.1 | 36683.4 |
| 262144/q4_0 默认（hot+warm 设备、cold 主机） | 34574.5 | 5518.0 | 103.4 | 741.3 | 40941.2 (39.98 GiB) | 38836.5 | 34378.2 | 31042.6 |
| 262144/q4_0 `--expert-placement tiered`（q4 缓存路径之前的 f16 参照） | 34582.2 | 12928.0 | 1877.5 | 395.5 | 49785.7 (48.62 GiB) | 40470.9 | 33183.8 | 30192.6 |
| 1024/f16 `--cpu-moe` | 34589.1 | 50.5 | 791.5 | 49.5 | 35483.1 (34.65 GiB) | 9652.8 | 6522.1 | 3948.0 |
| 1024/f16 `--cpu-moe --moe-cache-mib 512` | 34589.1 | 50.5 | 791.5 | 49.5 | 35483.1 (34.65 GiB) | 9653.6 | 6522.9 | 3948.0 |

单位 MiB；峰值是进程级 OS 计数。`RSS peak` 是噪声最大的读数：1024/f16 重复运行落在 38.1–39.0 GiB，private peak 稳定在 40.5 GiB；引用时成对给，不要只取一位小数。关键结论：

- --kv q4_0 现在提交真正的 block-quant 缓存：tiled 非 flash attention 在 kernel 内反量化 K/V，引擎静默使用 mla:q8_0,lid:q8_0,swa:q5_1（5518.0 MiB）。f16 参考行保留作对比，也是 40.5 GiB 超预算的来源；q4/q5/q8 阶梯和新基线 token 记录在 `features/TASKS.md` H3。
- 单副本对账：1024 device buffer 31584.3 / 张量 31583.2（+1.0），import buffer 2981.6 / 张量 2979.2（+2.4）；262144 新默认再加 `CPU_Mapped` 9971.7 / 9963.0（+8.7，只有 cold）。差值是对齐，不是第二份权重。`--cpu-moe` 把 hot+warm+cold 31583.2 MiB 放进 `CPU_Mapped`，device 上不留专家。
- 1024 时三档专家都在 device；262144 的默认预算档位选择 hot+warm 留 device、cold 进 mmap。Hy4c scale planes 是 `.scale` 的 device 副本：全 device 时 1149.6 MiB，hot+warm 档 734.5 MiB，只有 hot 时 388.5 MiB，计入 runtime 而不是 model buffers。
- 三个 cap（advisory，引擎不在这些值上拒绝分配）：dense import 2984.0 <= 3088.0 PASS；dense+hot 14881.2 <= 24123.3 PASS；total 1024 35.72 GiB / `--cpu-moe` 34.65 GiB / 262144 新默认 39.98 GiB PASS（余 530.8 MiB），262144/f16 48.62 GiB **FAIL**。
- `--cpu-moe --moe-cache-mib 512` 的缓存被 tiered 旁路（日志有 `bypassing it`），账本里 0 MiB，不能当成 512 MiB 常驻。
- Engram 表不是 Vulkan 分配：它是 sibling shard，通过 2 MiB direct-I/O ring 读取；`ModelFacts.disk_bytes` 只扫第一个 shard，所以本包的 `engram.on-disk` 读数是 0.0。常驻的 Engram 张量（34.4 MiB）在类别表里，ring 属于进程 private bytes；22.92 GiB 的 shard 本身不常驻，也不在本账本里。

## 外部资料：Adreno 显存不足与单副本（2026-11-30 检索）

- [ExecuTorch Vulkan known issues](https://github.com/pytorch/executorch/blob/main/.wiki/backends/vulkan/known-issues.md) 的
  Adreno 条目把 `VK_ERROR_OUT_OF_DEVICE_MEMORY` 归因于模型加中间张量超过显存、复用不足，建议缩小中间缓冲或模型。
  本项目对应的措施是长上下文自动把 experts 放 host、默认 ubatch 上限和 262144 下的 q4_0 KV 配置；这些是内存配置，
  不是性能结论。
- [Qualcomm Vulkanised 2026 的 tile memory 材料](https://vulkan.org/user/pages/09.events/vulkanised-2026/1645-Srihari-Alla-Qualcomm.pptx.pdf)
  说明 `VK_QCOM_tile_memory_heap` 是 8/14 MiB 级别的 tile heap，绑定时 offset 恒为 0，需要应用自己 suballocate。
  它适合瞬时 tile，不适合 KV 或 backbone；本分支没有把它当成权重缓冲。
- [ANGLE 的 Vulkan renderer](https://android.googlesource.com/platform/external/angle/+/4dae43d877763390c56435fb0126e310ee515fb8/src/libANGLE/renderer/vulkan/RendererVk.cpp)
  在设备支持 `VK_EXT_external_memory_host` 时启用 host import，说明该扩展在移动/集成 GPU 上是常规路径；本机的限制是
  **文件映射**不能被导入，匿名页可以。
- Adreno 的公开内存类型表里有 `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | COHERENT` 类型，且公开建议是“一次大分配，
  多个 buffer 绑到不同 offset”，而不是每个张量一次分配。当前的 `Vulkan0_Import` arena 就是朝这个方向：一个匿名 chunk
  只导入一次，多个 tensor buffer 绑成子区间；默认关闭，`STRATA_VK_HOST_IMPORT` 选择 tensor。

真 H1（backbone 单副本）的 loader 与 arena 两步都已补上：`load_all_data` 对匹配类不再从映射拷进 arena，而是用
`seek` + `read_raw` 直接读进导入的匿名页（`--load-mode none/direct` 同样计入）。整个 2.924 GiB dense 类现在是
3 chunk / 3 import（1024+1024+936 MiB），1024/f16 与 262144/q4_0（tiered）都是 15548；`blk\.(0|1|2)\.` 的 1698.8 MiB
是 2 chunk / 2 import；tiny Qwen `.*` 是 1 chunk / 1 import / 464 MiB，291 张量 463.0 MiB 直读，direct/none/mmap 都是
271，峰值私有内存 1.05 GiB 与不开导入相同。**真正的剩余壁垒是驱动对导入主机页的独立上限（约 3.3-3.5 GiB / 进程），
不是 RAM，也不是 24.4 GiB 的 heap**：3344 MiB 已导入成功，下一个 496 MiB 与 245 MiB 私有导入都失败；dense-only
3208 MiB 成功；1 GiB chunk 下 3020 MiB 成功、下一个 1008 MiB 失败；失败时 heap 只用 3378/24379 MiB、RAM 还有 37 GiB，
而另一条成功的运行 heap 用到 32970/24379 MiB（device buffer 会超额占用，导入页单独计数）。所以 dense+hot
（14.94 GiB）、hot+warm（21.82 GiB）、dense+hot+warm（24.74 GiB）整类导入都不会成功；本机可行的无副本布局只有
dense 进 arena、hot 走 device/VK heap、warm+cold 走 CPU 主机内存（H7 tiered）。整份 34.92 GiB 要单副本需要约 35 GiB
导入页，约 10 倍于实测上限，只能等驱动放宽该上限或接受文件映射（现在 4 KiB 就拒绝）。

### Backbone: mmap vs a ring direct-I/O reader

Engram and the backbone have opposite access shapes. An Engram row is tiny (4 KiB), randomly addressed from a 22.92 GiB
shard and looked up a bounded number of times per token, so the direct-I/O page ring wins: it bypasses the page cache,
keeps a 2 MiB ring and reads at most 32 rows per wave. Backbone tensors are large contiguous slabs that every token
reuses; mmap is the better default there. It keeps CPU-placed warm/cold weights file-backed with no CPU copy (the
host-pointer buffer path), lets the OS keep the hot pages, and needs no staging copy. A ring direct-I/O reader for the
backbone would either copy the whole 34.92 GiB or add per-slab staging and a routing lookahead before the GPU can use a
weight. The cold tier is the only place where that could pay off, and only when its working set exceeds the page cache;
that would need a measured cold-only ring, not a replacement for the mmap path. The current tree keeps the Engram ring
and uses mmap for the backbone.
