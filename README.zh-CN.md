<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Strata 的 Windows on ARM 分支。</h3>
<p align="center">面向 Snapdragon X2 与 Adreno X2 的 Vulkan 引擎，正确性优先。</p>

<p align="center">
  <a href="#这个分支是什么">分支定位</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#本机实测">实测</a> ·
  <a href="#状态">状态</a> ·
  <a href="#文档">文档</a> ·
  <a href="#门禁">门禁</a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <b>简体中文</b></sub></p>

**这是 [Strata](https://github.com/Niko1221/Strata) 的 `windows-arm64-vulkan` 分支。**
上游引擎是一套手写的 CUDA / HIP / SYCL 内核，其中没有任何一部分能在 Adreno GPU 上运行。因此这个分支只增加了一样东西：
**`strata-vk`** —— 一个能说 Strata `--serve` 协议的 Vulkan 引擎组件，以及一份覆盖层（overlay），
用来让内置的 `llama.cpp` 认识这些包所使用的模型族与低比特类型。它外围的前端（桌面应用、终端、`terminal/setup.py`、Python 服务端）
都是上游的，可以不加修改地驱动这个引擎。

所有属于这个分支的东西都在 `port/` 下。移植只在一台机器上开发和测量：一台 Snapdragon X2 Elite Extreme 笔记本。
请把它的数字看作那台机器的数字，而不是硬件要求。

## 这个分支是什么

| 部分 | 位置 | 作用 |
| --- | --- | --- |
| 引擎 | `port/engine/` | `strata-vk`：加载与放置、前缀复用、采样、token 循环、`--serve` 行协议、`--parallel` 请求槽 |
| 覆盖层 | `port/llama-overlay-vanilla/` | 相对钉定提交的 vanilla `llama.cpp` 的受跟踪差异：模型族（`qwen35`、`qwen35moe`、`qwen4exp`、trellis 包）、低比特类型及其 Vulkan 内核、MTP/NextN 嫁接、加载器回退 |
| CPU 与 GPU 同一构建 | 同一构建 | Vulkan 后端与 CPU 后端（含 repack 内核）都在 `strata-vk` 里，因此可以用 `--gpu` 选择，也可以用 `test-backend-ops` 对比两者 |
| 图片编码器 | `port/engine/strata-vision.cpp` | `strata-vision`：在 mmproj 文件上跑 llama.cpp 的 mtmd，响应前端的 `ENC <image> <out>` 行，并写出引擎读取的 `.sve` 记录；CPU 或 Vulkan 由 `--gpu` 决定 |
| 工具 | `port/tools/` | 获取与构建脚本、测量装置、门禁脚本（`check-encoding.py`、`audit-docs.py`、`check-pin.py`） |
| 文档 | `port/docs/` | [索引](port/docs/README.md)：使用、性能、维护者须知、着色器约定、上游补丁、设备事实 |

## 快速开始

```powershell
# 1) 获取钉定的 llama.cpp，并把覆盖层合入 third_party/llama.cpp
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/fetch-llama.ps1
# 2) 构建引擎（可选：再构建后端正确性对照程序）
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/build-engine.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/build-engine.ps1 -Target test-backend-ops
# 3) 运行
build\bin\strata-vk.exe --native C:\models\pack.gguf --prompt "Hello" --n 32
```

引擎需要把 **ARM64** 的 Vulkan loader 放在 exe 旁边，`build-engine.ps1` 会代为放置。缺了它，`ggml-vulkan.dll` 加载失败，
引擎会**静默地只注册 CPU 后端**，输出又慢又不对。`--geometry` 列表里必须出现 `Vulkan0`。

开关、测量用的环境变量与完整门禁清单见 [port/docs/USAGE.md](port/docs/USAGE.md)。

## 在这里测过的包

有三个 Qwen3.8-Flash-Next 的包在这个分支上被完整跑通。其他包应当也能加载，但只有这三个有实测数字。

<details>
<summary><b>Qwen3.8-Flash-Next Q2</b> —— 2 比特包，三者中最快</summary>

| 项目 | 值 |
| --- | --- |
| 量化 | 专家与投影张量用 `q2_0`，注意力投影保留 `f16` |
| 磁盘占用 | 约 41 GB，两个分片 |
| 解码实测 | 单流约 17-22 tok/s，取决于测量窗口 |
| 预填实测 | 512 token 约 173 tok/s，2048 token 为 155-183 |

解码图的 GPU 时间主要花在专家的 `mul_mat_vec` / `mul_mat_id` 上；保留在 `f16` 的投影正是下面那条瓦片改动帮助最大的部分。

</details>

<details>
<summary><b>Gyro-S</b> —— trellis 专家，更省内存，也更慢</summary>

trellis 包（`TQK6`、`TQK7`、`TQ2_T`、`PTQ1_0`）各自编译成独立的 SPIR-V。按类型生成固件首先是正确性修复，其次才是速度：
共享的量化着色器无法解码这些类型，使用它会得到全模型的 `-inf`，而正确性对照程序没有发现，
因为它的 trellis 形状落在 `k >= 256` 的协作矩阵门槛之下。

</details>

<details>
<summary><b>Gyro-M</b> —— 同一 trellis 家族，尺寸更大</summary>

已做加载与正确性验证；除特别说明外，上面的数字来自 Q2 包。

</details>

## 本机实测

Snapdragon X2 Elite Extreme（18 个 Oryon 核、47.6 GB 统一内存、Adreno X2-90、Vulkan 1.4、驱动
`30.0.228.10000`）、Windows 11 ARM64。

| 项目 | 实测 | 说明 |
| --- | --- | --- |
| **Vulkan**，预填 `--bench-pp 512` | **约 173 tok/s** | 多轮取中位；2048 token 的情形为 155-183 |
| **Vulkan**，解码，单流，8192 上下文 | **17-22 tok/s** | 这个区间来自测量窗口，不是设置差异 |
| **Vulkan**，解码，262144 上下文，同提示 | 21-22 tok/s | 与 8192 情形逐 token 相同 |
| CPU 读取带宽 | 约 155 GB/s | 14 线程，约为 228 GB/s 规格的 68% |

两条来自长期测量的告诫：

- **预填读数会漂移。** 同一二进制、同一提示，相邻两轮可以读出 149 或 173 tok/s，因此预填改动只能靠**交错多轮取中位**判定，
  不能凭单次运行。
- **解码读数稳定**（跨度约 0.6%），因此解码改动用两三次运行即可判定。

## 状态

- **正确性优先。** 默认路径已对 CPU 后端验证：同样的 argmax、该包 logits 相关系数 0.9982、多 token 续写与录制的参考流逐 token 相同。
- **预填**是最近一轮最大的实测收益：浮点与量化矩阵乘的每线程输出瓦片是启动期设置，把它从 `4x4` 调到 `8x4`（浮点）
  与 `8x8`（量化），预填从约 123 提升到约 173 tok/s，输出逐字节不变。回退只需一个环境变量（见 [USAGE.md](port/docs/USAGE.md)）。
- **解码**受单列权重带宽约束：Q2 包每 token 约 1.7 GB。迄今测过的所有减字节路线都会改变输出文字，而本移植把"文字不变"当作硬规则，
  因此这些路线是**已关闭**，而不是待办。
- **批量**：`--parallel N` 在一个进程里、用一份权重跑 N 个请求。它是有效的；本包在瓦片改动之后**尚未重测**，
  `PERFORMANCE.md` 里 32/64 槽的旧数字属于历史记录。
- **CPU 与 GPU 合用**：引擎有 `--split-cpu` 层切分，但在这台机器上实测**更慢**（约 15% 的层放到 CPU 时 −41%），
  并且会改变文字，因此它不是默认值，也不推荐。
- **图片**：链路已端到端验证；不宣称图像理解能力。见 [VISION.md](port/docs/features/VISION.md)。
- **NPU**：Hexagon 路径可以构建，但当前驱动打不开 DSP 会话。见 [NPU.md](port/docs/features/NPU.md)。
- **DeepSeek-V4.1**：本组件不支持，引擎会在 serve 行上明确说明。

## 文档

[`port/docs/README.md`](port/docs/README.md) 是索引。按你的身份选：

| 你是 | 读 |
| --- | --- |
| **最终用户**：只想跑起来 | 上面的快速开始，然后 [USAGE.md](port/docs/USAGE.md) |
| **贡献者**：想让它更快 | [PERFORMANCE.md](port/docs/PERFORMANCE.md)（当前数字、方法学、测过与排除过的东西） |
| **贡献者**：图片 | [features/VISION.md](port/docs/features/VISION.md) |
| **任何人**：已知问题 | [KNOWN-ISSUES.md](port/docs/KNOWN-ISSUES.md) |
| **维护者**：改动内置树、覆盖层、门禁 | [MAINTAINER.md](port/docs/MAINTAINER.md)、[UPSTREAM-PATCHES.md](port/docs/UPSTREAM-PATCHES.md) |
| **着色器作者** | [SHADER_CONVENTIONS.md](port/docs/SHADER_CONVENTIONS.md) |
| **想了解这台机器** | [ADRENO.md](port/docs/ADRENO.md) |

`port/docs` 里只有一条规则：**没有本机测量就不写数字**；凡是假设都会明确写成假设。

## 门禁

每次提交前都要通过下列全部检查；命令见 [USAGE.md §5](port/docs/USAGE.md)：

1. CPU 与 Vulkan 一致：logits 相关系数 >= 0.999 且 argmax 相同（两个后端各跑一次 `--dump-logits`），
   **并且**同一个真实提示分别用 `--gpu vulkan` 与 `--gpu cpu` 生成**相同的 token 序列**。
2. `test-backend-ops -o MUL_MAT -b Vulkan0`：零失败。
3. `check-encoding.py`：零个文件存在编码损坏。`audit-docs.py`：零个文档问题。
4. `check-pin.py`：覆盖层仍与 `third_party/llama.cpp` 一致。

[MIT 许可](LICENSE)。

<sub>给 AI 工具与自动读取者：<a href="AGENTS.md">技术参考</a>。</sub>
