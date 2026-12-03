# 视觉（mmproj）进 Vulkan 引擎：契约、`.sve` 格式与建成情况

*状态：**当前文档**。`.sve` 契约与三后端说明以此为准；吞吐方面的结论见 [PERFORMANCE.md](../PERFORMANCE.md)。 / Status: the current document for the `.sve` contract; throughput conclusions live in [PERFORMANCE.md](../PERFORMANCE.md).*

目标：让 `serve/server.py` 的多模态请求在这条 Vulkan 分支上端到端可用，图像编码器提供 **CPU / GPU / NPU** 三种后端；
**文本路径零回归**（32-token 参考流与 logits/argmax 门禁原样通过）。

## 1. 现在的位置（三面各占什么）

| 面 | 位置 | 状态 |
| --- | --- | --- |
| 前端 | `serve/server.py` | 就绪：图片走独立进程 `strata-vision`，协议 `ENC <image> <out>`；每图结果按哈希缓存，多图按顺序拼成一个 `req-*.sve`；随后发 `GENI`/`BGENI … <path>` |
| 编码器 | `port/engine/strata-vision.cpp` | 就绪：`--gpu cpu` 与 `--gpu`（Vulkan）都能量出 embedding，两者余弦 **0.99997**；每图 5.2 s（CPU）/ 1.6 s（GPU）|
| 引擎 | `port/engine/` | 就绪：`--vision` 装载 encoder，`GENI` 读 `.sve`、替换标记、填 `embd`；`BGENI` 对图片仍回 `ERR` |
| 上游树内 | `third_party/llama.cpp/tools/mtmd/` | 编码器以内嵌方式使用（mtmd），未作为独立 CMake 目标导出 |

关键事实：**前端从不解析 `.sve`**，它只做"逐图缓存 + 顺序拼接"。所以 `.sve` 是**编码器与引擎之间的内部契约**，
两端都由本项目实现——不需要与任何上游二进制的布局字节兼容，这也是这个特性可行的前提。

## 2. `.sve` 布局（每段自描述，因此可拼接）

```
每张图一段，紧接上一段，无填充：
  u32  magic        0x314D5653  ('SVM1')
  u32  n_tokens     该图占用的 token 数
  u32  n_embd       每行浮点宽度（= 主模型 n_embd）
  u32  flags        bit 0 = 行优先；bit 1 = 后面还有一个 16 字节的网格头（版本 2）
  u32  version      仅 flags bit 1 置位时存在：目前是 2
  u32  nx, ny       仅 flags bit 1 置位时存在：该图的 token 网格，nx * ny = n_tokens
  u32  pos_type     仅 flags bit 1 置位时存在：1 = M-RoPE（每行 [t,y,x,z]），0 = 每行一个位置
  f32  embd[n_tokens * n_embd]     行优先，逐 token
```

- 引擎按 magic 逐段读，直到文件尾；段数 = 图片数。
- 引擎按 prompt 里 `<|image_pad|>` 的**连续段**定位每张图（段长必须等于该段的 `n_tokens`），把 `embd` 填进
  `llama_batch_ext` 的 embedding 通道；占位 token 在 prompt 里，文件不重复存 token id。
- `flags` bit 1 是 2026-12-01 加的：文本模型是 M-RoPE（`n_pos_per_embd == 4`）时，引擎必须知道 `nx`/`ny` 才能按
  `[t,y,x,z]` 摆放图片行（§6）。**文本模型不是 M-RoPE 时写出的记录仍是旧的四字头**（bit 1 = 0），旧引擎照旧能读；
  反过来，M-RoPE 引擎读到没有网格头的记录会明确 `ERR`，不会再用未定义的位置。

## 3. 三个后端

| 后端 | 载入方式 | 状态 |
| --- | --- | --- |
| **CPU** | `--gpu cpu` → ggml-cpu；`--flash-attn` 对编码器单独生效（`docs/DETAILS.md:1013`：AVX-512 上关掉，因为 ggml 的 fallback 慢数倍） | 先做，最稳 |
| **GPU** | `--gpu vulkan` → 本分支的 ggml-vulkan（本轮修好的 cooperative 路径对 ViT 的 GEMM 同样适用） | 第二步 |
| **NPU** | `--gpu npu` → ggml-hexagon。DSP 侧有 `conv2d`/`im2col`/`pad`/`upscale`（`ggml-hexagon/htp/`），且本仓库已确认**签名 skel 里含视觉编码器算子**（`port/tools/fetch-signed-htp.ps1:6`），并记录过"陈旧 catalog 让 NPU 看起来没有视觉算子"这个坑（`port/tools/build-engine.ps1:99`） | 第三步，**被两个已知 bug 挡住**：`dspqueue_create 0x14`（会话能开、队列建不起来）与设备切分（`resolve_fused_ops` 把节点切到 CPU）；见 `PERFORMANCE-LOG.md` §5.4、`NPU.md` |

## 3.1 V1 已落地：`strata-vision`（2026-11-19）

`port/engine/strata-vision.cpp`，由 `port/engine/CMakeLists.txt` 建出 `bin\strata-vision.exe`（树里有 `tools/mtmd`
才建，即 `LLAMA_BUILD_TOOLS=ON`，也就是这个 port 的构建）。协议与 `serve/server.py` 的 `Vision` 类逐条对齐：
`READY <n_embd> mtmd` → `ENC <image> <output>` → `OK <n_tokens>`，输出是 §2 的自描述布局。

**实测**（本机；`mmproj-Qwen3.8-Flash-Next-BF16.gguf` 865 MiB + Gyro-S；`img50.jpg` = 45 个图片 token；每一步都有 watchdog）：

| 后端 | 启动到 READY | 单图编码 | 输出 |
| --- | --- | --- | --- |
| CPU（`--threads 8`） | 0.9-1.0 s | **5.23 s** | 460,816 B = 16 + 45×2560×4 |
| GPU（`--gpu`，Vulkan0） | 1.0 s | **1.61 s**（3.2×） | 同上 |

* CPU 连跑两次**字节相同**（sha256 `3e5c2b24…`）⇒ 确定性。
* CPU 与 GPU 的 115,200 个数值 **cosine 0.999972** ⇒ 两后端等价（差异是 bf16 kernel 的求和顺序）。
* 文本路径没动：32-token 参考流 `16451,18,13,20,12,21135,487,328,…` 不变；`strata-vision` 是独立进程，`strata-vk` 未改。

**两个只在这台机器上暴露的坑（已在工具里处理）：**

1. **`--gpu` 不能只说"要 GPU"**：这个 fork 的 `ggml_backend_dev_type` 把 Vulkan 注册成 `ACCEL(2)`、把 Hexagon NPU
   注册成 `GPU(1)`，而 mtmd 的默认选择是"第一个 GPU"⇒ 选中 **HTP0**，接着就是
   `ggml-hex: HTP0 failed to open session : uri file:///libggml-htp-v81.so … error 0x200`（与引擎同一个未签名/无目录
   URI 问题）。工具现在**按名字**挑 `Vulkan*`。
2. **`vocab_only` 在这棵树里不读超参**：`llama_model_n_embd`/`_inp`/`_out` 全为 0（词表可用、mtmd 能编码，只有宽度
   拿不到）。工具改从 GGUF 头读 `<arch>.embedding_length`，并与 mmproj 的 `clip.vision.projection_dim` 交叉校验：
   两者都是 **2560** ✓。

## 3.2 V2：引擎侧的 GENI 通路（2026-11-19）

引擎不再对图片说"只读文本"，而是：

* `--mmproj FILE` 被接收（原先在忽略表里被吞掉），只记录路径——**投影器在读者进程里跑，引擎不加载它**，所以加载时间不变。
* `GENI <max_new>[ key=value]* <embeddings 文件> <ids>`：读 `.sve` 的每段记录，按 `<|image_pad|>` 的**连续段长度**把图片
  的行定位到 prompt 里（一段的长度必须等于该记录的 `n_tokens`，顺序与记录一致；任何不匹配都 `ERR`，不做猜测）。
* 预填被图片切成段：文本段走 token batch，图片段走 **embedding batch**（`llama_batch_init` 的一个 batch 只能是要么
  token 要么 embedding，所以一张图是独立的一次 `llama_decode`），位置连续递增。
* 没有 `--mmproj` 时，`GENI` 回答 `ERR this engine reads text only: ...`；`BGENI`（批槽）目前回答不支持图片。

**已实测（本机，每次都带 watchdog）**：

| 项目 | 结果 |
| --- | --- |
| `GENI` + 一张 45 行图片（prompt 53 ids，含 45 个 `248056`） | 引擎日志 `GENI 8 tokens, prompt 53, 1 picture(s)`，随后 `DONE 0 53 6233.057 ...`，exit 0 |
| 文本路径（无 `--mmproj`） | 32-token 参考流**逐字节相同** |
| 文本路径（带 `--mmproj`） | 同上，且与不带时**彼此相同** |

**还没做、不要当成已完成**：

* 前端端到端（`serve/server.py` 真发一张图）**尚未跑通**；上面那次是直接按协议喂 `GENI` 的。
* 那次 `DONE` 的 `generated` 是 **0**（finish=`stop`）：测试用的 prompt 是无意义的 token 串，采样第一步就撞到 EOG。
  这**不能**说明图片被理解，只能说明行被正确接进了预填。
* 那张图 45 行的 embedding 预填花了 **6.2 s**（`prompt_ms 6233`），比文本慢得多，原因未查——可能是 embedding batch
  在这个后端走了一条慢路径。这件事在 V3 之前必须查清，否则带图的请求会明显更慢。
* `.sve` 路径**不能含空格**（`GENI` 按空格分词；前端 `Vision.work_dir()` 已保证这一点，本机测试踩过一次）。

## 3.2 V2/V3 已落地：GENI 通路 + `--vision`（2026-11-19）

引擎侧（`vk-engine.h` 的 `ImageSpan`、`vk-serve.cpp` 的 GENI 解析、`vk-options.cpp` 的 `--vision`）：

* `--vision` 是**前端真正传的旗标**（`server.py:3945-3946` 只 append 裸 `--vision`，`--mmproj` 只给读者进程）。
  它原先在 `kIgnoredValueFlags`（带值但不用）里，会把后面一个旗标吞掉——已移除，改为裸旗标。
  门是 `vision_enabled() = --vision || !mmproj.empty()`。
* `GENI <max_new>[ k=v]* <.sve 路径> <ids>`：读记录、按 `<|image_pad|>`（本模型 id `248056`）连续段定位图片、
  长度不符即 `ERR`；预填在图片处切段（文本走 token batch，图片走 embedding batch，位置连续）。
* `BGENI`（批槽）明确回答不支持；没有标志时 `ERR this engine reads text only: start it with --vision (and --mmproj) to read pictures`。

**已验证**（每次都有 watchdog）：

| 实验 | 结果 |
| --- | --- |
| 文本 32-token 参考流（无标志 / 有 `--vision` / 有 `--mmproj`） | 三种情况**逐字节相同** |
| `GENI` + 45 行图片 | 正常受理，`DONE 4 52 … length`，exit 0 |
| 无标志的 `GENI` | 明确拒绝 |
| 图片预填的行数缩放（5 / 20 / 45 行，同一会话） | prompt_ms 约 **0.96-1.47 s，几乎与行数无关**；5 行首次 2.9 s |

**图片行的真实成本（2026-11-19，`STRATA_VK_SEG_LOG=1` 的分段计时，同一会话）**

> 上一版本这里写的是"图片有 1-1.5 s 固定开销、比文本高两个数量级"。**那是错的**：我把整段 6.2 s 都算到了图片头上，
> 而分段计时显示文本段才是大头。按分段重测：

| 请求 | 分段 | 每行 |
| --- | --- | --- |
| 纯文本 52 行（`GEN`） | 2256 ms（首次）/ 1922 ms（再来一次） | 37-43 ms/行 |
| 5 文本 + 45 图片 + 3 文本（`GENI`） | 947 / 3353 / 1668 ms（首次） | 图片 **~75 ms/行** ≈ 文本行的 1.75x |
| 同上，第二次 | 362 / 3360 / 233 ms | 同上 |

**结论**：图片行走 embedding 路径，单价约为文本行的 **1.75x**，没有数量级异常。整请求 4-6 s 的主因是
**这台引擎在小 prompt 上的预填速率本身**（52 行 ≈ 27 tok/s，而 pp512 是 85 tok/s——就是 `PERFORMANCE.md`
记的那条"预填随 token 数呈阶梯"的形状），加上**每个请求一次的一次性开销**（3 行的尾段仍要 230-1670 ms）。
首请求更贵，约 1.5-2x。

**仍未做**：`serve/server.py` 的端到端从未跑过（它要 setup 写出的 run config：`exe`/`args`/`cwd`/
`tokenizer`/`model_name` + `vision` 段，这份 checkout 没有）；`BGENI`（多槽）没有图片支持。

## 3.3 端到端（`serve/server.py` → `strata-vision` → `GENI` → 引擎），2026-11-19

用手写的 run config 跑通（这份 checkout 没有 setup 写出的配置；tokenizer 目录用
`port/tools/gguf-tokenizer.py` 从 GGUF 导出，round-trip 通过，248320 tokens / pre `qwen35`）：

| 请求 | HTTP | 墙钟 | prompt_tokens | completion_tokens |
| --- | --- | --- | --- | --- |
| 纯文本 | 200 | 2.4 s | 58 | 2 |
| **带图**（base64 JPEG） | **200** | **14.4 s** | **107**（含图片 token） | 0 |
| 图之后再来一条文本 | 200 | 2.0 s | 61（cached 0） | 2 |

**这一段证明了的**：前端确实把图片交给 `strata-vision`、拿到 `.sve`、把路径挂进 `GENI`，引擎把图片行接进预填
（带图请求多花了 12 s 预填、prompt_tokens 从 58 涨到 107）。**这一段没证明的，也写在前面**：三条请求的
`message.content` 都是 `null`、`finish_reason` 都是 `length`——**纯文本请求也一样**，所以这是
server↔engine 既有的文本路径不一致，与视觉无关，但它挡住了"多模态可用"这句话。修它之前，这里只能算
"图片通路打通，答案还没验证"。

**环境坑（本机特有，不是移植缺陷）**：`serve/server.py` 把编码器的工作目录建在 `%TEMP%`（它优先选"路径无空格"
的父目录，而本仓库路径含空格，于是回落到 `%TEMP%`）。这台机器上**本工程构建的可执行文件在 workspace 之外的写入
一律被拒绝**（`%TEMP%`、用户主目录、`ProgramData` 全部 `EACCES`；`python.exe`/`cmd.exe` 反而可以），所以编码器写不出
`.sve`。诊断信息已经进了编码器（`cannot open '<file>' for writing in '<cwd>': <strerror>`），重试**无效**（不是瞬时竞争）。
可用绕过：建一个无空格的 junction 指向 workspace 内的目录（`mklink /J C:\svwork <repo>\.tmp-encoder`），
再让服务进程用 `TEMP=C:\svwork` 启动——实测编码器能写、请求返回 200。

### 3.4 "回答为空"查到最后：不是引擎的问题（2026-11-19，第三次更正）

这一条我改过三版，前两版都错了，把过程留下来，因为**错误的形状本身有信息**。

1. 第一版说"服务端↔引擎文本路径不一致"——方向对，没定位。
2. 第二版说"任何长度 ≥2 的 prompt 都生成 0 个 token"——**错**。那是拿
   `248045,846`（`<|im_start|>user`，后面什么都没写）当探针：模型在那里**正确地**预测 `<|im_end|>`
   （argmax 248046，23.7），空 turn 合上是很合理的。换成真实续写任务就正常了：

   | prompt | 生成 |
   | --- | --- |
   | `Paris is the capital of France.` | `\n\nParis (French pronunciation: [` ← 正常续写 |
   | `def add(a, b):` | ` a = 10 defdefdef b` ← 退化重复 |
   | `The capital of France is` | 一个空格就停 |
   | 15-token 的 chat prompt | `n\n` 之后停 |

3. **真正的判定**：同一个 chat prompt 在 **Vulkan 与 CPU 后端上输出完全相同**（都是 `77,198`）。
   CPU 后端就是 llama.cpp 未改动的参考内核，所以**引擎的文本路径没有偏差**：那个回答是**权重/量化**的行为，
   不是移植缺陷。`--gpu cpu` 与 `--gpu vulkan` 在这里互为判据，这也是以后判"模型问题还是引擎问题"的第一手段。

**结论**：端到端通路是通的（HTTP 200、图片 token 进入 prompt、引擎消费 `.sve`）；回答质量差是
**1.63 bit/weight 的 trellis 量化包**在这个 chat 任务上的表现（同一 pack 做纯文本续写正常，说明损坏在
指令跟随而不是解码本身）。要展示"图片被理解"，需要一个没被压到这么低的包，或换 chat 模板/风格再试。

**留下的工具**：`STRATA_VK_DUMP_IDS=1` 把 GEN 的 prompt 打成 id（配 `--detok` 核对渲染）；
`STRATA_VK_ADMIT_DEBUG=1` 打印采样器实际读的那一行的 argmax 与前二名。

## 4. 已建成与未验证

| 项 | 状态 | 证据 |
| --- | --- | --- |
| `ENC` → `strata-vision` → `.sve` | **已建成** | 同一张图跑两次字节相同；`n_tokens` 与 `mtmd_image_tokens_get_n_tokens` 一致 |
| `--gpu cpu` 与 `--gpu vulkan` 的 embedding | **已建成** | 余弦 **0.99997**；5.2 s 对 1.6 s |
| 引擎 `GENI` + `--vision` | **已建成** | 图片请求返回 200，图像 token 在 prompt 里 |
| 前端端到端（`server.py` → 编码器 → `GENI`） | **已建成** | 一次图片请求跑通并写出 `req-*.sve` |
| **图像理解本身** | **未验证** | 这个包的聊天回答在两个后端上同样退化（Vulkan 与 CPU 对同一 prompt 给出相同 id），所以"答案对不对"无法用回答来判断 |
| `BGENI` 携带图片 | **未实现** | 多槽位拼写对图片回 `ERR`，只有单请求路径带图 |
| `--gpu npu` 编码器 | **未实现** | 取决于 NPU 会话问题，见 [NPU.md](NPU.md) |

"""一次更正记录"""(历史) 这一节原先散落在正文里，已并入 [PERFORMANCE-LOG.md](../PERFORMANCE-LOG.md)；本页只保留上述结论。

## 5. 边界与风险

这个特性是 **opt-in**：只有给了 `--mmproj` / `--vision` 才装载编码器；`GEN`/`BGEN` 的路径与字节输出不变（用 32-token 参考流验证）。

- **精度**：编码器的 embedding 与上游 QNN/CPU 实现不可能逐位相同；判据是"答案内容正确 + 余弦 ≥ 0.999"，不是字节相等。
- **内存**：mmproj BF16 865 MiB / Q8_0 590 MiB（`docs/DETAILS.md:1010`），在 47.6 GiB 机器上与 54.5 GiB 的 mmap 包共存
  需要看 `--load-mode`；CPU 编码器峰值约 1.15-2.2 GiB（`docs/DETAILS.md:1452`）。
- **不碰文本路径**：`GENI` 只在 `.sve` 存在时走新分支；`GEN`/`BGEN` 的代码路径不变，门禁照旧。

### The ENC line accepts quoted names, and where it may write

The protocol line is `ENC <image> <output>`.  Names without spaces work as before; a name with a space has to be
quoted, because the picture path is the one field that cannot otherwise be delimited:

```
ENC "C:/path with spaces/picture.png" out.bin
```

The output is the rest of the line, so it keeps its spaces unquoted; quotes around it are stripped when present.  The
front end sends relative, space-free names, so nothing about its behaviour changes.

One measured property of this machine's setup, written down because it looks like a tool bug and is not: the encoder
may only write **inside the workspace**.  A request whose output names a path outside it (for example under the system
temp directory) fails with `Permission denied` even when the same directory is writable from the shell, and an encoder
run whose directories live inside the workspace succeeds.  This is worth remembering when a front end is pointed at a
cache directory elsewhere.

## 6. M-RoPE picture positions and the picture cache (2026-12-01)

Two correctness defects in the engine's picture path were fixed here; both show in the record layout (§2) and in what a
later turn does.

**Undefined M-RoPE positions.** `Batch::embd` handed `llama_batch_ext_set_pos` one `llama_pos`, and that call copies
`n_pos_per_embd` values - four for a MROPE/IMROPE text model. The other three came from the stack. `Batch` now knows how
many positions the model needs and takes the whole row; `decode_embd` writes, for row `i` of a picture that starts at
`pos0` and is `nx` wide:

```
t = pos0,  y = pos0 + i / nx,  x = pos0 + i % nx,  z = 0
```

which is mtmd's own `MTMD_POS_TYPE_MROPE` contract (`mtmd_image_tokens_get_decoder_pos`). A text-only model keeps one
position per row (`pos0 + i`) and its records stay the four-word record. A model that needs four positions and is given a
record without the grid is refused (`ERR ... the picture record has no image grid ...`), not guessed at.

The rows after the picture are placed at `pos0 + n_tokens`, not at mtmd's `pos0 + max(nx, ny)`: in this engine the KV
position of a text row is its token index, and the whole prefix machinery (`st.reused`, `kv_tokens_`, the speculative
draft's base) is built on that. Every picture row shares `t = pos0` and the next text row is strictly after it, which is
what the model's attention and the cache's position checks need.

**The wrong picture could stay in the cache.** A picture is a run of `<|image_pad|>`, so two pictures with the same grid
have the same prompt ids, and the prefix trim (which compares ids) kept the old picture's rows when a later turn changed
the picture. The engine now records a key per decoded picture - the front end's `img_keys=` word when the request carries
one (`terminal/serve/server.py` sends each picture's normalized-bytes hash, issue #2228), else a hash of the record's own
bytes - and a turn whose picture does not match **cuts the cache back to the picture's first row before decoding**. That
is the only correct place to cut: an M-RoPE picture's cells all carry the same temporal position, so
`llama_memory_seq_rm` cannot remove part of the run.

The same change fixed the prefix comparison itself: `trim_to_common_prefix` walked backwards while tokens were *equal*,
which returned 0 for the normal "the new prompt extends the cached one" turn (so every turn re-read its whole prompt) and
returned a too-long prefix when only the tail differed (so a wrong prefix could be reused). It now compares from the
front.

A cache that cannot be cut part way - Qwen3.8-Flash-Next on this machine is a hybrid (attention plus recurrent layers) -
falls back to `llama_memory_clear`, so the prompt is read from token 0. That is the rule the text path already had: it is
correct, only slower.

### Measured (2026-12-01, this machine)

* Encoder: `build/bin/strata-vision.exe --mmproj mmproj-Qwen3.8-Flash-Next-BF16.gguf --model
  Qwen3.8-Flash-Next-Q2_0-00001-of-00002.gguf --gpu --threads 8 --max-tokens 36` on two 512x512 PNGs (a red circle on
  white, a blue square on white): `READY ... M-RoPE [t,y,x,z] positions`, `OK 36` each, record
  `n_tokens 36 n_embd 2560 flags 0x3 version 2 nx 6 ny 6 pos_type 1`, 368672 bytes each.
* Engine: `strata-vk --serve --native <the same pack> --vision --mmproj <the same mmproj> --max-context 1024 --kv f16
  --load-mode mmap` (model loaded in 116.4 s; the 62.23 GiB pack does not fit the 47.6 GiB machine, so the run pages from
  the mapping), seven `GENI` turns in one process, one picture at prompt positions 4..39.
* `STRATA_VK_IMAGE_DEBUG=1` printed, for every picture decoded: `picture rows 0..35, nx 6: [t,y,x,z] row 0 =
  [4,4,4,0], row 35 = [4,9,9,0]` - the contract above with pos0 = 4 and nx = ny = 6. No undefined position and no stack
  read: the row array is a fully initialised `llama_pos[4]`, and the batch refuses a call that supplies fewer positions
  than the model needs.
* The same record read by the Ternary-Bonsai-20 pack (5120-wide, `qwen35`): the same position line, and the answer
  starts `<think>\n\n</think>\n\nThe shape`. That record with the grid bit cleared and the 16-byte grid header removed -
  the four-word record the first writer produced - is refused: `ERR the picture record has no image grid, which this
  M-RoPE model needs; re-encode the picture`. An old record stays readable by a text-only model (that is the byte layout
  this writer emits for one), and a record without a grid is never placed at invented positions.
* Answers, decoded with the pack's own tokenizer (greedy; the `<think>` blocks are the model's, not the engine's):

| turn | picture | cache before it | DONE reused | picture decoded again | answer |
| --- | --- | --- | --- | --- | --- |
| 1 | red circle, key aaaa | empty | 0 | yes (first read) | `<think>\n\n</think>\n\nred` |
| 2 | red circle, key aaaa | 65 (turn 1's prompt plus its 5-token answer) | **65** | **no** | `<think>\n\n</think>\n\nyes` (to "Is the shape a circle?") |
| 3 | blue square, key bbbb | 86 (turn 2's prompt plus its 5-token answer) | 0 (cut at 4, then the hybrid cache cleared) | **yes, the new picture** | one sampled token (`max_new 1`) |
| 4 | blue square, key bbbb | 95 (turn 3's prompt; nothing decoded) | **95** | **no** | `<think>\n\n</think>\n\nblue` (to "What color ...") |
| 5 | blue square, key bbbb | 119 (turn 4's prompt plus its 5-token answer) | 0 (this hybrid cache refuses the last-token rollback) | yes | one sampled token |
| 6 | red circle, no key | 114 (turn 5's prompt; nothing decoded) | 0 (cut at 4: the record's bytes differ) | **yes, the circle** | one sampled token |
| 7 | red circle, no key | 133 (turn 6's prompt; nothing decoded) | **133** | **no** | `<think>\n\n</think>\n\nred` |

"red" and "blue" answer the same question about two different pictures in one process, and the picture is not decoded
again when the request names the same one (turns 2, 4, 7: 16-19 rows read in about 1.0 s) but is cut and decoded again
when it changes (turns 3, 6: `picture at 4 does not match the cache; reading from that row again`, 95-133 rows read in
about 4.6-5.1 s). Turns 3 and 6 end with `reused 0` rather than `reused 4` because this model's recurrent layers cannot
cut part way; the cache is cleared instead, which is the "keep a consistent prefix" branch and is why the new picture is
decoded in full.

Text-only paths are unchanged: `GEN`/`BGEN` do not go through any of this, and the pack baselines re-measured after the
change are `15548` at 1024/f16 and `15176` at 262144/q4_0 (Hy4-Flash-Compact, `--tokens 9707 --n 1`).

Still not done: `BGENI` (batch slots) refuses pictures; the record's position types other than MROPE (SENSENOVA,
HunyuanVL, the canvas layout - their projectors are no longer compiled, section 9) are not implemented by the engine,
and the writer records the MROPE contract only, which is
what this machine's `qwen3vl_merger` projectors use; the front end's own HTTP path is unchanged by this work.

## 7. Hy4-Flash-Compact 的图片通路（2026-12-01）

这个包的文本模型（`C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\`，两个 shard 37.5 + 24.6 GB）和投影器
`mmproj-Hy4-flash-Uncensored-Compact-bf16.gguf`（`clip.projector_type` = `hy_v4_flash`，`clip.vision.projection_dim`
3072 = 文本宽度）本来各自都合法；挡住通路的是三处，本轮全部补上，**没有重新量化，也没有动文本权重**。

### 7.1 三处阻塞与做法

1. **rope sections 只在运行时给。** 文本包没有 `hy_v4_flash.rope.dimension_sections`，`rope.dimension_count` 是 64，
   于是模型按普通 rope 跑（`LLAMA_ROPE_TYPE_NORM`），mtmd 看到文本模型不是 M-RoPE 就拒绝 `hy_v4_flash` 投影器。
   现在 `llama_model_hy4flash::load_arch_hparams` 在包里没有这个 key 时读 `STRATA_HY4_ROPE_SECTIONS`（默认写
   `[12,10,10,0]`：`2*(12+10+10) = 64` 正好是 rope 维度，不匹配就抛错，不猜）。**只有要读图的进程才设置它**：
   `strata-vk --vision`/`--mmproj` 在模型加载前 `set_env_default`，`strata-vision` 在自己进程里同样做；纯文本运行
   不设置，模型仍是普通 rope，token 流不变（§4：15176 与 15548）。包里自带 sections 时以包为准。
2. **M-RoPE 的 rope/pos 适配。** 上游 `src/models/hy-v4-flash.cpp` 有两条本分支文本图缺的东西：q/k 的
   interleaved→NeoX 重排（`hy_v4_flash_rope_to_neox`，q 与 k 做同一个变换，点积不变），以及把第 4 个位置（z）换成
   t（`hy_v4_flash_pos`：IMROPE 的最后几个 pair 读 z，而 `sections[3] = 0` 时那些行只能靠 t）。本分支的图在
   `src/models/hy-v4.cpp`，本轮原位搬入 `hy4_mrope_rope_to_neox` / `hy4_mrope_pos`，用在 MLA attention、DSA indexer
   （indexer 只重排每个 head 尾部的 `n_rot` 行，nope 行不动）以及草稿图；`llama_model_rope_type` 对 `HY_V4_FLASH`
   改成 `use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM`（与 b12870 上游一致）。文本行的四个位置相同，
   这个变换与普通 rope 数学上等价（同一组 pair、同一组频率）；实测 f16 KV 下 vision 模式与纯文本的 token、logits
   一致；q4 KV 下两者分叉，已定位为量化 KV 本身的精度损失（§7.3）。
3. **家族图片 token。** `Engine::image_pad_token()` 先按家族标记查（Qwen 的 ASCII `<|image_pad|>`，Hy4 的
   `<｜hy_image▁pad:opensource｜>`），查不到再退回 Hy4 固定 id 120120；`serve/server.py` 的替换按 prompt 里出现的
   start 标记选家族（Qwen 的 `<|vision_start|>`，Hy4 的 `<｜hy_image▁start:opensource｜>`），把 start 之后那一个 pad
   换成该图的 N 行。Qwen 的 id 与行为不变（248053/248056 那套）。编码器不再用 `vocab_only`（它跳过超参，rope 类型
   只能是普通 rope）：改成 `no_alloc` 的"只读元数据与超参"装载，投影器创建之前就能打印出 M-RoPE。

### 7.2 Hy4 的图片控制 token（本包 vocab，`tokenizer.ggml.token_type` = 3 / CONTROL）

| id | 名字 | 用途 |
| --- | --- | --- |
| 120118 | `<｜hy_image▁start:opensource｜>` | 图片开始 |
| 120119 | `<｜hy_image▁end:opensource｜>` | 图片结束 |
| 120120 | `<｜hy_image▁pad:opensource｜>` | 图片占位，一行一个（前端扩展、引擎按连续段定位） |
| 120121 | `<｜hy_image▁newline:opensource｜>` | 行尾 |
| 120122 / 120123 / 120124 | `<｜hy_video▁start/end/pad:opensource｜>` | 视频，本轮未用 |

模板 `chat_template.jinja` 对每张图写 `image_start_token ~ image_pad_token ~ image_end_token`，与 Qwen 的
`vision_start + image_pad + vision_end` 同形，所以"start 之后一段 pad 就是一张图"的规则不需要第二个版本。

### 7.3 实测（2026-12-01，本机）

**编码器**（`build\bin\strata-vision.exe --mmproj <mmproj> --model <shard1> --gpu --threads 8`，图是 512x512 的红圆）：

| 项 | 结果 |
| --- | --- |
| 启动到 READY | **2.8 s**，`READY 3072 mtmd`；日志 `text model rope 40 (M-RoPE), sections on`，mtmd 读到 `projector: hy_v4_flash`、`n_embd 3072`，最后一行 `ready on Vulkan0, n_embd 3072, projector 3072, 8 threads, M-RoPE [t,y,x,z] positions` |
| 单图编码 | `OK 272`，**4.15 s**（Vulkan0）|
| `.sve` | `n_tokens 272, n_embd 3072, flags 0x3, version 2, nx 17, ny 16, pos_type 1`，3,342,368 B |

模型侧日志（装载时）：`print_info: mrope sections = [12, 10, 10, 0]` 与
`load_arch_hparams: M-RoPE rope sections 12,10,10,0 of 64 rotated dims` —— 运行时默认值在 mtmd 创建之前就被消费了。

**文本基线**（`--tokens 9707 --n 1`，`--gpu vulkan`，`STRATA_VK_NO_COMPANION=1`）：

| 配置 | 纯文本（无 vision） | vision 模式（`--vision --mmproj`） |
| --- | --- | --- |
| 1024 / f16 | **15548** | **15548** |
| 262144 / q4_0 | **15176** | **10463** |

- 纯文本两档与记录值一致：**15176 没有因为新加的运行时默认值而改变**（没有任何 vision 标志的进程不设置它，模型日志仍是
  `load_arch_hparams: no rope sections: the plain rope runs, text only`）。
- 1024/f16 下 vision 模式与纯文本的 prefill logits：**Pearson 0.999999914**，RMS 7.5e-4，max|diff| 4.4e-3，top-10 完全相同
  （top-1 都是 15548，9.3407 对 9.3378）。M-RoPE 的文本路径与普通 rope 数值等价，这一点是测出来的，不是推断。
- **已定位：不是 vision 或 M-RoPE 的 bug，是 q4 KV 本身的精度损失。** 只设 `STRATA_HY4_ROPE_SECTIONS=12,10,10,0`、
  不装 mmproj、不送图片的纯文本 1024/q4_0 也是 **10463**，logits 与 `--vision` 的 1024 q4 dump 逐位相同；1024 与 262144
  的对应 dump 也逐位相同，所以与上下文长度和图片 token 都无关。位置 0 的 rope 旋转是恒等变换，但
  `hy4_mrope_rope_to_neox` 会把 64 个 rope 值做一次纯置换；K cache 行是 `[kv_cmpr 512 | k_pe 64]`，按 32 值分块量化，
  这 64 个值正好占最后两块，置换改变了每块的 fp16 scale，解量化后的 rope 值因此差一个量化步长。V 不受影响。
  q4 配置下纯文本对 f16 的 Pearson 本来就只有 **0.38**；`--kv q8_0` 只把 30 个 SWA 层从 q5_1 换成 q8_0，纯文本 token
  就从 **15176 翻到 220**（Pearson 0.488，top-10 不相交），说明每一组量化 KV 实现之间都不相关。
  `attn-tiled-probe` 的 q8_0/q5_1 全部通过（max rel 1.1e-7..9.7e-7），quantized attention 实现本身没有算错。
  **结论：q4 KV 下的 M-RoPE/vision token 不能当门禁；vision 质量门用 f16 KV（§6 的配置）。** 要缩小这个偏差，
  需要让 KV 表示在量化块内保留 f16 K 值的顺序（或直接提高 KV 精度），不是改图片或 M-RoPE 代码。

**两轮图片请求**（同一个 `strata-vk --serve --vision --mmproj <mmproj> --max-context 1024 --kv f16 --load-mode mmap`
进程，prompt 306 / 328 个 id，图片行在 16..287）：

| 轮 | 请求 | DONE | 生成的 id |
| --- | --- | --- | --- |
| - | `GEN 1 9707` | `DONE 1 1 268.592 ... reused 0` | `15548`（进程内 vision 模式文本基线）|
| 1 | `GENI 8 hy4-circle.sve <306 ids>` | `DONE 8 306 49779.609 1563.832 length ... reused 0 ... read 306` | `53505,2600,82789,94585,94585,2560,94585,95740` |
| 2 | `GENI 8 hy4-circle.sve <328 ids>` | `DONE 8 328 4600.939 ... reused 306 ... read 22` | `2560,75511,108421,9099,2560,94585,1155,2560` |

- 第 2 轮 **`reused 306`**（= 第 1 轮整条 prompt，272 行图片包含在内）、`read 22`：**图片没有被重新预填**，前缀缓存正确复用。
- 引擎日志：`GENI 8 tokens, prompt 306, 1 picture(s), placeholder 120120`、`GENI 8 tokens, prompt 328, ... placeholder 120120`
  （占位 token 由 `image_pad_token()` 解析成 Hy4 的 120120，不是 ASCII `<|image_pad|>`）。
- **图片确实进了图**：同一 prompt 换图（红圆 → 蓝方，各带 `img_keys=`），答案变成
  `80510,2600,19409,94585,94585,98594,2560,29683`，与红圆的 8 个 token 不同；再换回红圆，答案与第一次**逐 token 相同**，
  日志为 `picture at 16 does not match the cache; reading from that row again`、`DONE ... reused 16 ... read 290`
  （缓存截到图片首行，重读整张图）。同图两轮复用、异图重新读图，两种行为都对。
- **答案质量**：这个包的文本本身在这个引擎上就退化（TASKS A8 未通过，不属本轮范围）。对照：同一进程、同一模板、
  **不带图**的同一个问题得到 `"草%. as中小 newborn宠物发布时间 given"`，`The capital of France is` 的续写得到
  `"hd completely\n\n耳ft伴cad given"`；带图答案与它们同类。所以"答案读不通"是包/量化的老问题，不是图片行没接进图。

**未做**：`BGENI`（多槽）仍不带图；q4 KV 下的 M-RoPE 偏差待查；视频 token（120122-124）未用；同一个
`prefill 306` 花了 49.8 s（272 行 embedding，约 170 ms/行，比 §6 的 Qwen 图慢，未单独定价）。

## 8. The picture graph builds the direct convolution on Vulkan (2026-12-01)

The projector's patch and merger convolutions now run on the branch's cooperative-matrix kernel (`conv_x290`) instead of
im2col + `MUL_MAT`.  The gate has two halves and neither moves any other caller:

* `ggml/src/ggml.c`: `ggml_conv_2d` builds `ggml_conv_2d_direct` when `STRATA_CONV2D_DIRECT` is set and the convolution
  is the matrix-product class (stride equal to the filter size in both dimensions, no padding, no dilation, f32 filter
  and input).  Without the variable - and for every other shape - it is the im2col + `MUL_MAT` graph it always was.
* `port/engine/strata-vision.cpp`: after `--gpu` has selected a Vulkan device, and before mtmd builds a graph, the reader
  sets `STRATA_CONV2D_DIRECT=1` with `set_env_default`.  `--gpu cpu`, a host without a Vulkan device, or an explicit
  `STRATA_CONV2D_DIRECT=0` keeps the old graph.  The value is documented in `USAGE.md`.

`STRATA_VK_MM_TRACE=1` on the encoder, one picture: Qwen3.8-Flash-Next builds 2 x `conv_x290_f16_f32` and no im2col
(the two 16x16 patch embeddings of `build_inp_temporal_merge`), Hy4-Flash-Compact builds 3 x `conv_x290_f16_f32`
(`wg=(18,16,1)`, `(72,4,1)`, `(48,4,1)`: patch, 2x2 merger, 1x1 mm.2) and no im2col.  Against the im2col picture the
embeddings move by cosine 0.999886745 (Qwen, 256 rows) and 0.999878245 (Hy4, 272 rows) - the f16 accumulator of the
convolutions, propagated through the ViT - and both records still carry their grid header.

Encode time does not move: warm `ENC` medians are 2806.6 ms (im2col) vs 2836.0 ms (direct) for Qwen and 2770.4 vs
2751.9 ms for Hy4, i.e. inside this machine's 1-4% run-to-run spread, and the convolutions are only ~2-4 ms of a ~2.8 s
picture.  `PERFORMANCE-LOG.md` section 5.5.449 has the per-op table, the coverage (every `CONV_2D` the Vulkan backend
supports, oracle 2004/2004) and the reason `conv2d_mm` / `conv3d_mm` stay in the tree as the general fallback.

## 9. The mtmd model set this branch builds (2026-12-01)

`strata-vision` is the only consumer of `tools/mtmd`.  The two mmproj families it reads name `qwen3vl_merger` and
`hy_v4_flash`, so those are the only graphs the factory can now build.  The audit starts at the string in the mmproj, follows
`projector_type_from_string()` (`mtmd-impl.h`), the factory switch (`mtmd-graph.cpp`) and the graph class
(`models/*.cpp`), and then adds what the shared mtmd files still reference at link time.  No model was run and nothing
was compiled for this section; the gates are in 9.6.

### 9.1 Reachable from a carried projector

| `clip.projector_type` | registry | factory | graph source |
| --- | --- | --- | --- |
| `qwen3vl_merger` | `PROJECTOR_TYPE_QWEN3VL` | `mtmd_graph_qwen3vl` | `models/qwen3vl.cpp` |
| `hy_v4_flash` | `PROJECTOR_TYPE_HY_V4_FLASH` | `mtmd_graph_hy_v4` | `models/hy-v4.cpp` |

`models/qwen2vl.cpp` is kept for one reason only: `mtmd_graph_qwen3vl` derives from `mtmd_graph_qwen2vl`, and
`qwen2vl.cpp` is the translation unit that defines the base class's out-of-line `build()`, hence its vtable and RTTI.
It is **not** a carried projector: `qwen2vl_merger` and `qwen2.5vl_merger` are gone from the registry and the factory,
so a Qwen2-VL mmproj is refused at load.  `mtmd_graph_qwen2vl::build()` is never called by the qwen3vl graph.

### 9.2 What else stays compiled, and why

73 model sources were in upstream's `tools/mtmd/CMakeLists.txt`; 19 remain.  Besides the three above, 16 audio
sources are the link closure of the shared mtmd generation code: `mtmd.cpp`, `mtmd-subcontext.cpp`,
`mtmd-model.cpp` and `mtmd-helper-gen.cpp` still call their constants, static helpers or free functions, so deleting
them would mean editing the shared generation API, not pruning a vision encoder.  They have no registry name and no
factory case either, so none of them can be loaded from an mmproj.

| source | the shared code that still needs it |
| --- | --- |
| `drama3-gen.cpp` | `mtmd_graph_drama3_gen::n_pos_max`, `list_drama3_state_slots()` (`mtmd-subcontext.cpp`) |
| `gemma4a.cpp` | `chunk_size` / `max_past` (`mtmd-subcontext.cpp`, `mtmd.cpp`), `list_gemma4a_state_slots()` |
| `kokoro.cpp` | `STAGE_*`, `n_style`, `prosody()`, `har_source()`, `istft()` (`mtmd-subcontext.cpp`) |
| `lfm3a.cpp`, `lfm3a-gen.cpp` | `list_lfm3a_state_slots()`, `list_lfm3a_gen_state_slots()` (`mtmd-subcontext.cpp`) |
| `moshi.cpp` | `n_samples_per_frame`, `n_q_max`, `mimi_n_layer` (`mtmd-model.cpp`, `mtmd.cpp`), `list_moshi_state_slots()` |
| `nemotron-transcribe.cpp` | `mtmd_graph_nemotron_transcribe` (`mtmd-model.cpp`), `encode_windows()` (`mtmd-subcontext.cpp`) |
| `pockettts-gen.cpp`, `pockettts-spkenc.cpp`, `pockettts-seanet.cpp` | `list_pockettts_state_slots()`, `mtmd_graph_pockettts_spkenc`, `mtmd_graph_pockettts_seanet` (`mtmd-subcontext.cpp`, `qwen3tts-gen.cpp`, `moshi.cpp`) |
| `qwen3tts-gen.cpp` | `code_gen`, `code2wav`, `rvq_encode()`, `list_c2w_state_slots()` (`mtmd-subcontext.cpp` and the other audio sources) |
| `soprano.cpp` | `decode_spectrum()` (`mtmd-subcontext.cpp`) |
| `tiny-voca.cpp` | `g2p()`, `n_max_frames`, `rope_theta` (`mtmd.cpp`, `mtmd-model.cpp`) |
| `vibevoice-asr.cpp` | `list_vibevoice_asr_state_slots()` (`mtmd-subcontext.cpp`) |
| `voxcpm2-gen.cpp` | `n_patch`, `time_embd()`, `n_steps_default`, `cfg_default`, `n_latent`, `list_voxcpm2_state_slots()` |
| `zonos3-gen.cpp` | `n_codebooks`, `n_stages`, `n_fft`, `rs_new`, `rs_orig`, `stage_ctx`, `list_zonos3_gen_state_slots()` |

### 9.3 Pruned

54 sources, none of which has a code reference left to a symbol it defines.  The mentions that remain are
text: a comment in `mtmd-subcontext.cpp` names `mtmd_graph_deepseek4v::build`, and an error string in `mtmd-model.cpp`
names `mtmd_graph_parakeet::build`.  Neither is a call.

Vision, VL and OCR (35): `cogvlm`, `deepseek4v`, `deepseekocr`, `deepseekocr2`, `dots3note`, `dotsocr`, `exaone4_5`,
`gemma4uv`, `gemma4v`, `glm4v`, `granite4-vision`, `hunyuanvl`, `inkling2v`, `internvl`, `kimik25`, `kimivl`, `lfm3vl`,
`ling3vl`, `llama4`, `llava`, `magevl`, `mimovl`, `minicpmv`, `minimax-m3`, `mobilenetv5`, `muse-glimmer`,
`nemotron-omni`, `nemotron-v2-vl`, `paddleocr`, `pixtral`, `sensenova-u1`, `siglip`, `step3vl`, `yasa2`, `youtuvl`
(each is the file of the same name under `models/`).

Audio and TTS (17): `chatterbox-gen`, `chatterbox-spkenc`, `conformer`, `fish-s2-gen`, `fish-s2-spkenc`, `gemma4ua`,
`granite-speech`, `mimo-audio`, `music3-gen`, `muse-spark-audio`, `qwen3tts-spkenc`, `snake-vae`, `voxcpm2-spkenc`,
`voxtral-rt`, `whisper-enc`, `yue2-gen`, `zonos3-spkenc`.

Speech recognition (2): `parakeet`, `qwen3a`.

| item | before | after |
| --- | --- | --- |
| model `.cpp` sources in `tools/mtmd/CMakeLists.txt` | 73 | 19 |
| names in `PROJECTOR_TYPE_NAMES` (`mtmd-impl.h`) | 99 | 2 |
| cases in `mtmd_get_graph_builder()` (`mtmd-graph.cpp`) | 97 | 2 |
| files in the composed `third_party/llama.cpp` | 4,860 | 4,806 |

`models/models.h` keeps the class declarations and their `static constexpr` constants: `mtmd-model.cpp` and `mtmd.cpp`
still read those constants in their per-family hyperparameter code.  What the prune removes is every definition that
would build such a graph, not the header table.

The three overlay files that hold this are `tools/mtmd/CMakeLists.txt`, `tools/mtmd/mtmd-graph.cpp` and
`tools/mtmd/mtmd-impl.h`; the 54 deletions are in `$Prune` in `port/tools/fetch-llama.ps1`, because an overlay cannot
delete a file.

### 9.4 What a pruned mmproj does now

`load_hparams()` maps the GGUF's projector-type string through `PROJECTOR_TYPE_NAMES` and throws
`unknown projector type` when the name is absent.  A model that used to reach a graph builder now fails at load, before
any graph is built; the factory's `default:` `GGML_ABORT` is not the path a user sees.  This was not exercised with a
real pruned mmproj here - no model was loaded for this change.

### 9.5 Tests

`tests/test-mtmd-impl.cpp` uses `mtmd_graph_kokoro` (retained) and `mtmd_graph_qwen3a::qwen3a_tokens_for_frames`,
whose definition is in `mtmd-model.cpp` (retained); no test source changed.  `tools/mtmd/tests.sh` and `tools/mtmd/tests/test-deepseek-ocr.py` are download/smoke scripts, not CMake
targets and not run by any gate; they still list upstream's models and were left as upstream files.

### 9.6 Gates for this prune

* `python port/tools/check-overlay.py`: 155 overlay files, 0 differing from the tree, 0 only in the overlay.
* Composition: the 54 originals were put back beside the post-prune `tools/mtmd`, the overlay was copied over it and
  the `$Prune` list was deleted, giving a `tools/mtmd` subtree byte-identical to the tree (63 files, 0 differing bytes);
  the whole composed tree is 4,806 files, 54 fewer than before the prune.
* CMake configure (Ninja, clang-cl, Release, Vulkan off, examples on, `STRATA_VK_DIR=port/engine`): exit 0;
  the `strata-vision` target exists and the mtmd unity build lists exactly the 19 sources.
* Not built and not linked yet: this change is waiting for the build slot, so there is no `strata-vision` link or
  encoder-run claim in this section.  The static half done here is the check that no retained source calls a symbol
  defined in one of the 54 removed files.
