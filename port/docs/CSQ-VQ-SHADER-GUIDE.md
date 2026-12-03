# CSQ / VQ 新 Vulkan Shader 指导意见

> 依据：`port/docs/SHADER_CONVENTIONS.md`，以及当前 `matmul_hy4c.comp`、`dequant_hy4c.comp`、
> `ggml-vulkan-shader-meta.h`、`vulkan-shaders-gen.cpp` 和 `ggml_vk_matmul()` 的现状。
>
> 目标：为 CSQ4 / CSQ8 / VQ4_128 / VQ4_64 写新的 Vulkan compute shader。先保证符合
> shader 契约，再谈 tile、subgroup 和 shared memory 的性能。

## 0. 一句话

**不要把 `matmul_hy4c.comp` 当模板复制。** 它是 correctness probe：`local_size = 1×1×1`、
一个 invocation 算一个输出、push constant、每个权重都从 global 读 codebook、每个元素都做
`code_at()`。新 shader 应该是：

- 参数块（binding 12），不是 push constant；
- 真实的 workgroup tile（`local_size_x_id` + `wg_denoms`），不是 1×1×1；
- codebook 放寄存器/shared，不是每权重 global load；
- 每 512 权重只乘一次 scale；
- decode 与 matmul 融合，不走 `dequant → fp16 → GEMM` 的通用回退。

## 1. 不可协商的清单（来自 SHADER_CONVENTIONS.md）

新 shader 落地前，逐条确认：

1. **在 `ggml-vulkan-shader-meta.h` 声明。**
   - `write_mask`：bit `i` 表示 binding `i` 被写。CSQ/VQ 常见布局是
     `0=A codes, 1=S scale, 2=C codebook, 3=B activation, 4=D output`，所以写掩码是
     `1u << 4`；如果新增 split-K scratch 在 binding 5，再加 `1u << 5`。
   - `param_block = true`。
   - 前缀必须放在通用 `matmul` / `mul_mat` 条目之前。注意：`ggml-vulkan-shader-meta.h`
     的头注释写“longest wins”，但当前 `ggml_vulkan.cpp` 的实现是**按数组顺序首次
     前缀匹配，命中即 break**；因此新前缀必须排在更短的前缀之前。
2. **scalars 从参数块读。** 用 `layout(binding = 12, std430) readonly buffer`，不要
   `layout(push_constant)`。字段顺序必须和 C++ 的 `vk_mat_mat_push_constants` 一致；至少
   声明到最后一个用到的字段，不能跳字段。
3. **固定值用 `#define` / specialization constant。** `CODE_BITS`、`CB_OFFSET`、
   `BLOCK_WORDS`、`VECTOR`、tile 大小、B 类型（F32 / Q8_1）都应该是编译期常量。
   不要放进参数块；参数块只放随 dispatch 变化的值。
4. **不要用 runtime divisor 做 `/` 或 `%`。** 512、32、tile 大小都是编译期常量，直接让
   编译器折叠成 shift。必须除以参数块里的运行时值时，用 `magic_div.glsl`，并先证明
   索引 `< 1 << shift`；行号、token 位置、flat element index 这类会随上下文增长的值
   不能用 wrapping magic，保留普通除法并注明原因。
5. **控制流尽量 uniform。** tile 边界检查放在 workgroup 级，一次；不要在每个元素上
   `if (row >= M)`。编译期分支（`#ifdef CSQ8`、`VECTOR`、`HY4C_F32_B`）可以保留；
   运行期分支只用于 partial tile。
6. **跑 `port/tools/audit-shaders.py`。** 它会列出未声明 family、仍带 push constant 的
   live source、以及按参数块值做除法的 source。新 shader 不应出现在这些列表里。

## 2. 先分两类 shader，不要用一个 kernel 打天下

### 2.1 Decode matvec：`n = 1`（或很小）

目标：一个 workgroup 算一个输出行，lane 沿 K 方向分摊；`subgroupAdd` 归约。
如果 workgroup 内有多个 subgroup（例如 local_size=64、subgroup=32），先做
`subgroupAdd`，再用一小块 shared 做跨 subgroup 归约；不要假设 subgroup 大小。

建议形态：

```glsl
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
// local_size_x = 64（或设备 subgroup 大小），一个 workgroup 算 1–2 行
// grid.x = M（或 M 的行窗口），grid.y = 1，grid.z = batch
```

要点：

- 权重只流一遍；不要为每个输出行重复读同一个权重 tile（decode 是 bandwidth-bound，
  但 codebook/scale 可以复用）。
- CSQ 的 codebook 放寄存器/常量；VQ 的 codebook 放 shared（见 §4/§5）。
- `subgroupAdd` 做 K 方向归约；不要用 shared memory 做全 workgroup 归约，除非
  subgroup 不可用。
- 每 512 权重乘一次 scale；不要每权重乘。
- 不要为 n=1 走 tiled GEMM；tile 的 shared 填充和 barrier 在 matvec 上是纯开销。

### 2.2 Prefill / 多列：`n >= 8` 或 `n >= 32`

目标：标准 tiled GEMM，BM×BN×BK；dequant 后的权重 tile 放 shared，复用 N 次。

建议形态：

```glsl
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
// wg_denoms = {BM, BN, 1}
// local_size_x = 128/256；BM=32/64, BN=32/64, BK=32/64
```

要点：

- 把一个 BM×BK 的权重 tile 解到 shared（fp16 或 f32），然后和 N 个激活做外积/GEMM；
  dequant 成本被 N 摊薄。
- 有 coopmat 就用 coopmat；Adreno 上如果没有合适的 matrix core 模式，就用 fp16 向量
  FMA + shared 分块。
- 不要为了 prefill 走“整张量 dequant 到 global fp16 → 通用 GEMM”；那会多一遍 global
  读写，通常比 fused tile 慢 2–4×。
- 先不做 split-K；decode 如果 K 很大再考虑，split-K 会引入 scratch 和 reduce。

## 3. 参数块、meta 和 generator 的具体改法

### 3.1 meta 条目

当前 `matmul_hy4c` 的条目是：

```cpp
{ "matmul_hy4c", 1u << 4, false },
```

它明确保留 push constants。新 shader 不要复用这个 prefix。用一个更长、更新的 prefix，
放在它前面：

```cpp
{ "matmul_hy4c_b", 1u << 4, true },
{ "matmul_hy4c",   1u << 4, false },
```

或者用 `mmq_hy4c_` / `mul_mat_vec_hy4c_` 这类独立 family。关键是：

- 新 prefix 必须排在 `matmul_hy4c` 和通用 `matmul` / `mul_mat` 之前；
- `write_mask` 显式写，不要依赖 `VK_SHADER_MASK_DERIVE`；
- `param_block = true`。

### 3.2 shader 里的参数块

新 shader 建议**只保留参数块路径**，并在缺失时直接编译失败，避免“以为用了 block，
实际编译成 push constant”：

```glsl
#if !defined(PARAM_BLOCK_ENABLED)
#error "CSQ/VQ shaders must be built with PARAM_BLOCK_ENABLED"
#endif

#define PARAM_BLOCK_BINDING 12
layout (binding = PARAM_BLOCK_BINDING, std430) readonly buffer parameter
{
    uint M;
    uint N;
    uint K;
    uint stride_a;
    uint stride_b;
    uint stride_d;
    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;
    uint base_work_group_z;
    uint num_batches;
    uint k_split;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
    uint padded_N;
    uint k_units_per_tile;
    uint work_units_per_group;
    uint groups_with_extra_unit;
    uint k_units_mp;
    uint blocks_m_mp;
    uint blocks_n_mp;
    uint ne12_mp;
    uint broadcast2_mp;
    uint broadcast3_mp;
    uint div_Ls0;
    uint div_Ls1;
    uint row_base;
} p;
```

字段顺序必须和 `ggml-vulkan-push-constants.h` 的 `vk_mat_mat_push_constants` 完全一致；
不要重排、不要插入 padding。`ggml_vk_dispatch_pipeline()` 在
`pipeline->uses_param_block == true` 时会把 host 传入的 `vk_mat_mat_push_constants`
memcpy 到参数块 slot，所以 host 侧通常不需要新的 struct，只要 meta 和 generator 配置正确。

### 3.3 generator 的 opt-in

在 `vulkan-shaders-gen.cpp` 里：

- 新 source 加到 `use_param_block` 集合（约 line 446）；
- 如果它原来在 `keep_push_constants` 里，移出去；
- 在 `string_to_spv` 区加每个 type × B-type 的 variant；
- 名称前缀和 meta 条目一致。

`PARAM_BLOCK_ENABLED` 只对 `use_param_block` 里的 source 定义；忘记加，shader 就会
`#error`（这是好事，比悄悄用 push constant 好）。

注意仓库里有两份 shader 树：当前 `build.ninja` 实际编译的是
`third_party/llama.cpp/.../vulkan-shaders`，而 `port/tools/audit-shaders.py` 读的是
`port/llama-overlay-vanilla/.../vulkan-shaders`。改 shader 时先确认哪棵树在构建，并把
另一棵同步；否则会出现“audit 通过但构建没改”或反过来。

### 3.4 四个 type 的布局常量

这些值来自当前 `matmul_hy4c.comp` / `dequant_hy4c.comp`，新 shader 必须保持一致：

| type | `CODE_BITS` | `BLOCK_WORDS` | `CB_OFFSET` | `VECTOR` | 码字字节/512 |
|---|---:|---:|---:|---:|---:|
| `CSQ8` | 3 | 48 | 0 | 0 | 192 |
| `CSQ4` | 2 | 32 | 8 | 0 | 128 |
| `VQ4_128` | 7 | 28 | 12 | 1 | 112 |
| `VQ4_64` | 6 | 24 | 524 | 1 | 96 |

`BLOCK_WORDS` 是每 512 权重的 32-bit word 数；码字字节 = `BLOCK_WORDS * 4`。
`CB_OFFSET` 是 codebook 缓冲里的 float 下标（CSQ8/CSQ4/VQ4_128/VQ4_64 四张表拼在一起）。
`VECTOR=1` 表示每 4 个权重一个码字，`VECTOR=0` 表示每权重一个码字。

## 4. CSQ4 / CSQ8 的专用建议

### 4.1 码流与 `code_at` 的优化

当前 `matmul_hy4c.comp` 的 `code_at()` 是通用的：

```glsl
uint bit = idx * CODE_BITS;
uint w = block_base + (bit >> 5u);
uint sh = bit & 31u;
uint v = acodes[w] >> sh;
if (sh + CODE_BITS > 32u) v |= acodes[w + 1u] << (32u - sh);
```

对 CSQ4 来说，`CODE_BITS = 2`，`sh` 只会是 `0,2,...,30`，`sh + 2 <= 32` 永远成立。
**把 CSQ4 的跨字分支去掉**，改成：

```glsl
const uint code = (acodes[word] >> shift) & 3u; // shift ∈ {0,2,...,30}
```

这是一条实际的热路径优化：少一个分支、少一个 `acodes[w+1]` 的潜在 load。

CSQ8 的 `CODE_BITS = 3` 会跨字。两个选择：

1. **bitplane 布局（推荐）**：3 个位平面，每 32 个权重一个 32-bit word；
   解码 32 个 code 用 3 次 load + 位测试，不再有跨字 `if`。字节数不变，需要重排。
2. **64-bit / uvec2 读**：用 `uvec2` 一次读两个 word，`(v >> sh)` 后取低位；
   避免 per-element 分支，但仍有 64-bit 拼装成本。

### 4.2 codebook 不要每权重从 global 读

CSQ4 只有 4 个 float，CSQ8 只有 8 个 float。启动时把它们读到：

- specialization constant / `const` 数组（4/8 项，动态索引小心）；
- 或 `shared float s_cb[8]`，workgroup 一次加载 + `barrier()`。

不要在每个权重上 `codebook[CB_OFFSET + code]` 走 global。  
如果驱动把动态索引的 local array 放到 scratch，改用 shared，或用 4/8 路 `select` 链。
`ptq1_0.glsl` 的注释已经踩过这个坑：动态索引 local array 会掉到 scratch memory。

### 4.3 scale 只乘一次

当前代码在 F32 B 路径上每个元素做：

```glsl
sum += av * d * bf32[...];
```

应该改成：

```glsl
sum += av * bf32[...];     // 512 次
...
out = sum * d;             // 1 次
```

q8_1 B 路径同理：把 `d` 和 `bs` 提到 32 值内层循环外，先累加 `av * q`，再乘
`d * bs`。这能省掉每权重 2 次乘法，且不改变结果精度（f32 累加顺序可能变，需对
`hy4c-probe` 的容差确认）。

### 4.4 CSQ4 的“sum-by-code”不是首选

理论上可以把点积写成 `Σ_k cb[k] * S_k`，但在 GPU 上选择 4 个累加器、做 4 次归约，
通常不会比“1 次 LUT + 1 次 FMA”更快。除非你用 bitplane + ballot 把 32 个权重的
mask 做出来，否则不要把 sum-by-code 当第一版。

## 5. VQ4_128 / VQ4_64 的专用建议

### 5.1 codebook 必须进 shared

VQ 的瓶颈是每 4 个权重一次 4-float gather，不是 FMA。正确做法：

```glsl
shared vec4 s_cb[128];  // VQ4_128: 2 KB; VQ4_64: 1 KB
// workgroup 启动时：
for (uint i = tid; i < CB_N; i += block_size) s_cb[i] = codebook_vec4[CB_OFFSET/4 + i];
barrier();
```

然后：

```glsl
const uint idx = ...;          // 6/7-bit
const vec4 c = s_cb[idx];      // shared gather
acc += dot(c, act4);           // float4 dot
```

注意：

- 用 `vec4` 对齐，避免 4 次标量 shared load；
- 随机索引会有 bank conflict，但 1–2 KB 的 shared codebook 通常比 global gather 好；
- 不要每个 group 从 global `codebook[CB_OFFSET + idx*4 + k]` 读 4 次。

### 5.2 索引解包按 32 个一组

- 6-bit：32 个索引 = 192 bit = 6 个 32-bit word；
- 7-bit：32 个索引 = 224 bit = 7 个 32-bit word；
- 一次 load 6/7 个 word，移位/掩码解 32 个索引，立即消费，避免大数组和 scratch；
- 如果跨字分支导致 divergence，考虑 6/7 个位平面；字节数不变。

### 5.3 不要轻易改用 8-bit 索引

8-bit 索引确实能让 decode 变成“byte load + vec4 gather”，但它把：

- VQ4_64 从 1.5625 抬到 2.0625 bpw；
- VQ4_128 从 1.8125 抬到 2.0625 bpw。

在 2.0625 bpw 上 CSQ4 更简单、质量也更好，VQ 的体积优势就没了。  
除非某个张量明确“速度优先、体积无所谓”，否则不要把 8-bit 索引作为默认方案。

### 5.4 prefill：先 dequant 到 shared，再复用 N

VQ 的 gather 在 prefill 里最亏。正确顺序：

1. 把一个 BM×BK 的 VQ tile 解到 shared，存 fp16/vec4；
2. `barrier()`；
3. 和 N 个 token 做外积/GEMM；
4. 下一个 K tile 双缓冲。

不要“整张量 dequant 到 global fp16 → 通用 GEMM”。

## 6. Host 侧要改的地方

### 6.1 pipeline 创建

当前 Hy4c 的 tile config 是：

```cpp
std::vector< vk_tile_config > tc_hy4c = {{ {}, {1, 1, 1}, 1 }};
```

这会让 `ggml_vk_dispatch_pipeline()` 的 `wg_denoms` 为 1×1×1，基本上一个 workgroup
只算一个元素。新 shader 必须给真实的 `wg_denoms`：

- matvec：`wg_denoms = {1,1,1}` 可以，但 `local_size_x` 要 64/128，grid.x = M；
- tiled matmul：`wg_denoms = {BM, BN, 1}`，grid = `{ceil(M/BM), ceil(N/BN), batch}`。

用 `local_size_x_id = 0` 的 specialization constant 传 `BLOCK_SIZE`；`create_mm_pipelines`
的 `spec_fn` 不要传空（当前 `no_spec` 传空，只适合 1×1×1 的 probe）。

### 6.2 路由

- `n == 1` 或很小：走 matvec family；
- `n >= 8/32`：走 tiled matmul family；
- 保留 `matmul_hy4c` 作为 correctness fallback，但不要让主路径落到它；
- `split_k = 1` 起步；需要时再加 scratch/reduce。

`ggml_vk_matmul()` 已经把 `vk_mat_mat_push_constants` 传给 dispatch；只要
`pipeline->uses_param_block` 为 true，`ggml_vk_dispatch_pipeline()` 会自动写参数块并
绑定 binding 12。不要在 host 侧再手写 push constant 或额外的 block slot。

### 6.3 B 类型

- F32 B：`float4` load，适合 decode/小 n；
- Q8_1 B：`block_q8_1_x4_packed128` 的 36-word 布局，适合有 int dot 的设备；
- 两个 variant 用 `#ifdef HY4C_F32_B` 分开，不要在一个 kernel 里运行期分支。

## 7. 验证

### 7.1 正确性

`hy4c-probe` 已经是“CPU 参考 vs 设备结果”的逐元素检查，且 activation 构造让 q8_1
staging 精确。每个 type 至少跑：

```bat
hy4c-probe --type csq8  --backend Vulkan0 --k 1536 --m 64  --n 1
hy4c-probe --type csq8  --backend Vulkan0 --k 1536 --m 64  --n 32
hy4c-probe --type csq4  --backend Vulkan0 --k 14336 --m 4096 --n 1
hy4c-probe --type vq4_128 --backend Vulkan0 --k 1536 --m 64 --n 1
hy4c-probe --type vq4_64  --backend Vulkan0 --k 1536 --m 64 --n 32
```

还要覆盖：

- `M` 不是 `BM` 整数倍（partial tile）；
- `N = 1` 和 `N = 128`；
- `batch > 1`；
- `K` 是 512 的倍数（Hy4 的契约）；
- 新旧 shader 在同一输入上的输出对比（旧 `matmul_hy4c` 作为参考）。

### 7.2 结构

```bat
python port\tools\audit-shaders.py
```

期望：

- 新 family 已被声明；
- 新 source 不在 push constant 列表；
- 没有未注释的 `p.` 除法 site；
- `PARAM_BLOCK_ENABLED` 确实被 generator 打开。

### 7.3 路由

```bat
set STRATA_VK_MM_TRACE=1
```

确认日志里出现的是新 pipeline 名（`matmul_hy4c_b_*` / `mmq_hy4c_*`），而不是
`matmul_hy4c_*` 的 fallback。必要时开 `STRATA_VK_BLOCK_TRACE=1` 看
`uses_block=1`。

## 8. 常见坑

1. **直接复制 `matmul_hy4c.comp`**：push constant + `local_size=1` + 每权重 global
   codebook，性能会停在几十 GFLOPS 量级。
2. **meta 前缀被通用 `matmul` / `mul_mat` 先匹配**：新 shader 被当成 push-constant
   family，参数块 binding 缺失，pipeline creation 失败或读到垃圾。
3. **忘记把 source 加到 `use_param_block`**：shader 里没有 `PARAM_BLOCK_ENABLED`，
   如果又写了 `#error`，构建直接失败；如果没有 `#error`，会悄悄退回 push constant。
4. **`wg_denoms` 还是 1×1×1**：一个 workgroup 算一个元素，grid 巨大，性能极差。
5. **每个权重乘 `d`**：512 次乘法白做；把 scale 提到 block 外。
6. **codebook 每权重 global load**：CSQ 的 4/8 个 float 应该在寄存器/shared。
7. **VQ 每 group global gather**：必须进 shared；否则 gather latency 无法隐藏。
8. **CSQ8 每个元素 `if (sh + 3 > 32)`**：用 bitplane 或 64-bit load 消掉分支。
9. **动态索引 local codebook 数组**：可能掉 scratch；用 shared 或 select。
10. **在 flat element index 上用 magic divide**：超过 `1 << shift` 会错；行/ token /
    flat index 要么普通除法，要么 64-bit magic。
11. **partial tile 每个元素 early return**：改成 workgroup 级边界检查，内部用 `min`。
12. **只看算力不看带宽**：decode n=1 是带宽 + decode 成本；低 bpw 不等于快。

## 9. 建议落地顺序

1. **先写 `mul_mat_vec_hy4c`（n=1）**：一个 subgroup 一行，CSQ codebook 寄存器，
   VQ codebook shared，`subgroupAdd`，scale 最后乘。它是 decode 的大头。
2. **再写 tiled `matmul_hy4c_b`（n≥8/32）**：BM×BN×BK，shared 权重 tile，复用 N；
   先 f32 B，再 q8_1 B。
3. **CSQ8 bitplane**：如果 CSQ8 的 3-bit 跨字是瓶颈，再改码流布局；CSQ4 不需要。
4. **VQ 索引解包优化**：6/7-bit 按 32 个一组；bitplane 作为备选。
5. **prefill 的 coopmat/fp16 路径**：如果设备支持；Adreno 上先确认 matrix core 是否
   真正可用，否则用 fp16 向量 FMA + shared。
6. **最后再考虑**：8-bit VQ 索引、int8/dp4a 近似、split-K。前两个会改变 bpw/质量，
   最后一个会改变 host 的 scratch/reduce 路径。

按这个顺序，先拿到“正确的参数块 + 真实 tile + 融合 matmul”，再谈微架构优化。
