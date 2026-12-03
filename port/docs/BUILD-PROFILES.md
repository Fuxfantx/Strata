# Build profiles: Debug vs Release

`port/tools/build-engine.ps1` builds `strata-vk` out of the pinned llama.cpp tree in one of two profiles. The profile
decides the optimisation level, the section granularity, debug information, and LTO; switching it reconfigures the build
directory automatically, and the configure line records which profile it wrote.

| | Release (default) | Debug |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | `Release` | `Debug` |
| C / C++ flags (all TUs) | `-O2 /Gy /Gw -flto` | `/Od /Zi /Gy /Gw` |
| Link | `lld-link` consumes the LLVM bitcode directly; no linker-side flag | `/DEBUG` on exe / shared / module links |
| Per-file overrides | `/Ox` on the hot translation units (below) | none |

`/Gy` is clang-cl's `-ffunction-sections`, `/Gw` its `-fdata-sections`, `/Ox` its `-O3`-class level, `/fp:fast` its
`-ffast-math`. GCC spellings are not accepted in CL mode (clang-cl warns "unknown argument ignored"), so the CL spellings
are what the build uses; the semantic mapping is the one in the table.

## Where the per-file flags live

Upstream's build files are never edited. Global flags are CMake command-line definitions; the per-file lists live in a file
**in the overlay**, `port/llama-overlay-vanilla/cmake/strata-build-flags.cmake`, which `fetch-llama.ps1` places into the
tree and the build passes via `-DCMAKE_PROJECT_INCLUDE`. Because CMake source-file properties are directory-scoped, the
marking functions are called from the overlay CMakeLists that own each target (`ggml/src`, `ggml/src/ggml-vulkan`, `src`,
`common`); the engine's own translation units are flagged in `port/engine/CMakeLists.txt` (this repo's file).

Two tiers cover the mainstream llama.cpp sources:

**-O3 / `/Ox` - every runtime translation unit** (58 compile edges on this build): all of `src/*.cpp`, the core
`ggml/src/*.c`/`*.cpp` files, the CPU-backend and ARM-specific kernels, `ggml-vulkan.cpp`, the whole `common/*.cpp`
host library, and the engine's hot units. `/Ox` is clang-cl's -O3-class level; there is no `-O3` in CL mode.

**-ffast-math / `/fp:fast` - the metadata/text layer only** (39 compile edges): `gguf.cpp` and the backend/scheduler
plumbing in `ggml/src`, `ggml-vulkan.cpp` (dispatch: sizes and casts, no model arithmetic), 18 files in `src` (the
vocabulary, chat templates, hparams/arch/batch, mmap, KV-cache and memory plumbing, model saver), 9 in `common`
(argument parsing, chat/Jinja/grammar parsing, logging, JSON schema), plus four engine bookkeeping units. These files
either contain no floating-point arithmetic at all or their floats never reach a logit or a sampled token; the change is
therefore a formal permission rather than a measured speed-up, and most of them will show no difference.

The numeric layer deliberately keeps the default fp model: `ggml.c`'s type traits and `ggml-quants.c` (the codecs),
the CPU kernels, `llama-graph/model/context`, the sampler and `common/sampling.cpp`, and `llama-model-loader.cpp` (whose
load path converts tensors). Text identity against the CPU backend is this port's observable gate, and a reassociated
floating-point sum is exactly the kind of change that can move a token. A future decision in that layer should start from
the experiment below rather than from a guess.

The fast-math list was checked with the text-identity gate on this machine: the Qwen3.8-Flash-Next Q2_0 pack at
`--max-context 1024` decodes `25,3437,369,279,6463,1881,264,328` on the Vulkan backend both before and after the
change. That is one prompt and eight tokens; it is evidence that this build did not change those ids, not a proof about
every prompt. On the same pack the CPU backend's eight-token stream is `25,198,262,220,16,20,735,257`, i.e. it already
differs from Vulkan's - that observation is recorded here, not attributed to these flags: no CPU baseline was captured
before the change, and the CPU path on a 66 GB Q2_0 pack runs at 0.2 tok/s, which makes it a poor per-change gate.

## Fast-math in the numeric layer: a measured experiment, not a default

`/fp:fast` sets `__FINITE_MATH_ONLY__`, and ggml refuses that on purpose: `ggml/src/ggml-cpu/vec.h` stops the build with
"some routines in ggml.c require non-finite math arithmetics" (the SiLU/GELU/soft-max code relies on `Inf`/`NaN`
behaviour). That guard is a real compatibility wall, not a stylistic preference, and it is why a global `/fp:fast`
build does not compile.

The wall has a documented door: clang-cl's `-clang:` pass-through can clear the macro after `/fp:fast`:

```text
-O2 /Gy /Gw -flto /fp:fast -clang:-fno-finite-math-only
```

This keeps fast-math's reassociation and reciprocal relaxation while restoring `Inf`/`NaN` semantics. A separate build
directory (`build-ff`, not part of this repo) was configured with exactly that line; it compiles the whole tree with 513
`/fp:fast` edges against the default build's 39. The same text gates were run on both binaries, one gate per checksum:

| stream (Q2_0, `--max-context 1024`) | default Release | numeric-layer fast-math |
| --- | --- | --- |
| `--tokens 9707 --n 8` | `25,3437,369,279,6463,1881,264,328` | identical |
| `--tokens 9707,16,220,16 --n 8` | `15,15,15,15,15,15,15,15` | identical |
| `--tokens 25,3437,369 --n 8` | `279,6463,1881,264,328,2238,1,321` | identical |
| CPU backend, `--tokens 9707 --n 3` | `25,198,262` | identical |

The default build nevertheless keeps the numeric layer exact. Three prompts and a three-token CPU check are a usable
first gate but not a wide corpus; relaxing FP semantics in the kernels is a different kind of change from the file-level
tiering above, and the cost of being wrong is a token stream that drifts only on some inputs. The experiment is recorded
so the next decision can start from evidence: the flag combination, the guard it satisfies, and the streams it did not
move. It is not a recommendation to enable it by default without a wider corpus.

## The CPU this was evaluated on

`Snapdragon(R) X2 Elite Extreme - X2E94100 - Qualcomm Oryon(TM) CPU`: **18 cores / 18 threads**, max clock **4.454 GHz**,
**45 056 KiB L2**, no separate L3 reported (`Win32_Processor`), ARM64 with the dot-product and i8mm extensions the
engine probes at start-up (`port/docs/ADRENO.md`). The port's own CPU work already keys off this shape: 12 large cores
carry the compute, the default thread count is "large cores minus one", and `-t 18` measures slower on decode because
the heterogeneous pool pays the barrier of its slowest member.

Consequences for the flags: an 18-core in-order-ish wide Oryon core benefits from cross-TU inlining (LTO) and from
`/Ox` on the scalar kernels far more than from vector-width games, which the CPU backend already does through ggml's
NEON/i8mm paths. `-ffast-math` would buy the four bookkeeping units nothing; it is enabled there to keep the flag
discipline visible and to have the mechanism in place for a future unit where it is provably safe.

## Status

The Release profile builds the full tree (all targets, LTO at every link). Its performance against the previous
`-O2`-only build is **not measured yet** - `PERFORMANCE.md` §5 says how (interleaved A/B, median, text identity first),
and the first measurement belongs there, not in this file.
