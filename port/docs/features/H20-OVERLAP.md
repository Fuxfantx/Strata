# H20：CPU/GPU 重叠、async 与 prefetch

状态：**已关闭（2026-12-02）**。原型默认关闭；在 262144/q4_0 上没有可用的 wall 收益（配对差穿过机器漂移），
所以不设为默认，也不再作为待实现项。开关保留作诊断/复现；本页是关闭这条路的证据。

## 为什么默认是串行

`apply_adreno_tuning` 默认设置 `GGML_VK_DISABLE_ASYNC=1`（`vk-devices.cpp`），Vulkan backend 因此不提供
`get_tensor_async`，scheduler 的 prefetch 路径立即返回。即使打开 async，cold tier 的激活与 router ids 都是同一个
Vulkan split 的输出，scheduler 的 `written-by-this-split` 检查会跳过它们（实测 902/902 跳过，0 prefetch）。

直接开两个 Vulkan queue 不安全：scheduler 每 split 只有一份 copy slot，gallocr 假定 split 顺序执行；CPU split
写 host tensor，下一个 Vulkan split 读它。原型因此使用 backend 自己的 event/queue 顺序，而不是第二个 queue。

## 开关

- `STRATA_VK_ASYNC=1`：不再设置 `GGML_VK_DISABLE_ASYNC`，保留其它 tuning。
- `STRATA_VK_MOE_OVERLAP=1`：把 tier 的 head/tail index lookup 放到 CPU（整数/索引 op，读 host 表），调度变成
  `V attention/dense/router -> CPU head gather -> V hot+warm -> CPU cold -> V join`；cold split 的 copy 等待从
  6.25 ms 降到 0.72 ms，prefetch 2 个输入/layer（6,144 B + 64 B）。
- `STRATA_VK_SPLIT_TRACE=1`：每个 split 打一行 `[split]`，每 graph 打 `[split-sum]`；包含 wall、copy wait、
  host `MUL_MAT_ID` 数/时间、prefetch 数。只读诊断。
- `STRATA_VK_EXPERT_PREFETCH=1`：接受并记录一次拒绝；下一层 router 尚不存在，不能盲预取 hot/warm。唯一合法
  prefetch 是 cold tier 的 router ids 和激活，由 overlap 完成。

## 实测

262144/q4_0，`--bench-tg 4`，3 个交错轮次：

| 轮次 | default | async only | async+overlap |
|---|---:|---:|---:|
| 1 | 3081.4 | 3468.8 | 2724.7 |
| 2 | 2243.6 | 2981.0 | 2607.4 |
| 3 | 3118.7 | 2966.0 | 2661.6 |
| median | **3081.4** | **2981.0** | **2661.6** |
| process CPU median | 17250 | 17578 | 16547 |

中位数 13.6% 的差看起来像收益，但配对差为 -11.6% / +16.2% / -14.7%，同一构建的 trace wall 随运行顺序在
0.41–0.76 s 与 1.30–1.53 s 之间摆动。结论：**没有可用的 wall win/loss；默认关闭**，不把 drift 写成性能。

精确性：1024/f16（device 与 tiered）和 262144/q4_0 的 token/logits 在 default、async、overlap 三臂逐字节相同
（1024 device 的 logits SHA256 `486006E2…`，262144 的 `9C006797…`）。

## 上限，以及为什么关闭

- 上限约 2–5%：layer L+1 attention 依赖 layer L 的 `ffn_moe_out`（包含 cold sum），所以 cold experts 不能跨层
  与 attention/dense 重叠；唯一可重叠的是同一 MoE 内 device hot+warm 与 host cold。
- cold tier 占一步的 69–71%，device queue 在这段时间空闲；但在这张图里并发不合法，除非重写 scheduler 的
  copy slot/gallocr 生命周期，风险高于收益。
- 真正更大的杠杆是减少 host 字节本身（当前 pack 已按频率排好，没有二次重排空间，见 `EXPERT-REORDER.md`）或
  减少 cold tier，而不是隐藏这段时间。
- cold tier 的 up/gate→down 之间有两个 device Hadamard rotation，导致每层两次 host↔device 转换（88/step）；
  这属于 H17 的旋转路径，未在 H20 改动。

## 复现

```powershell
$env:STRATA_VK_SPLIT_TRACE='1'
$env:STRATA_VK_ASYNC='1'
$env:STRATA_VK_MOE_OVERLAP='1'
build\bin\strata-vk.exe --native C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\Hy4-flash-Uncensored-Compact-00001-of-00002.gguf --tokens 9707 --bench-tg 4 --max-context 262144 --kv q4_0
```

默认不设置这些变量；`check-overlay.py` 为 159 文件 0 差异，`check-encoding.py` 0 损坏，默认 token 15548/15176。
