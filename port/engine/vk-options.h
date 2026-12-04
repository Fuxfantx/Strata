// vk-options.h - the command line, a superset-compatible subset of the released engine's.
#pragma once

#include "llama.h"

#include "vk-common.h"

#include <string>
#include <vector>

namespace strata {

// Strata's tri-state flags; "Auto" is a policy the engine resolves, not a third behaviour.
enum class Tri { Off, On, Auto };

// Which compute backend carries the graph.  This build carries Vulkan and the CPU; OpenCL is kept as a parsed name
// because older run configs name it, but its backend tree is pruned, so it resolves to no device and falls back to
// the CPU.  The engine names exactly one graphics backend to llama.cpp - naming more than one makes it split layers.
enum class GpuBackend { Auto, Vulkan, OpenCL, CPU };

GpuBackend  gpu_backend_from(const std::string & name);
const char * gpu_backend_name(GpuBackend b);

// Which device runs the dense half of the graph: Off, Auto (when a Hexagon NPU is present) or Dense (insist).
enum class NpuMode {
    Off,    // never look for an NPU
    Auto,   // find it, report it, place nothing
    Head,   // only the output head: one big batched matmul, one dispatch, no per-layer boundary
    Dense,  // the dense tensor patterns (per-layer: costs a cross-device sync per layer)
    All,    // every tensor - the whole graph, which only pays for a model that fits the HTP budget
    Split,  // layer-parallel: the last --npu-layers layers (head included) on the HTP, the rest on the GPU
};

struct Options {
    std::string model;
    int  n_ctx      = kDefaultCtx;
    int  n_batch    = kDefaultBatch;
    int  n_ubatch   = 0;         // --ubatch-size N: compute batch (0 = the prefill batch)
    // --batch-slots N: how many independent sequences the context may hold.  0 keeps the single-sequence engine exactly
    // as it was; N >= 1 is the concurrent-decode path, which the benchmark drives so that N = 1 and N > 1 run through the
    // same code and can be compared directly.
    int  slots      = 0;
    // --parallel N (the server's spelling is `--batch N`): N request slots in `--serve`.  Each slot owns one KV sequence
    // and they step together, one token each, in a single batch, so N requests share one copy of the weights.
    int  parallel   = 0;
    // --bench-dual N: N decode steps per context, on --dual-contexts separate llama_contexts that share one model.
    int  bench_dual     = 0;
    int  dual_contexts  = 2;
    int  threads    = 0;
    int  threads_batch = 0;           // --threads-batch N: threads for the prefill batch (default: the same)
    // 1-100: share of wall time the engine may spend working, so the rest of the machine stays usable.
    // Host-resident experts (llama.cpp's --cpu-moe): the expert tensors stay in host memory and the device keeps a bounded
    // cache of the ones a token actually uses. `moe_cache_mib` 0 leaves the upstream default (no cache, experts on the device).
    bool   cpu_moe    = false;
    int    n_cpu_moe  = 0;
    // --expert-placement auto|device|host|tiered: where the routed expert stacks live.  `auto` keeps the short-context
    // policy (all stacks on the device while they fit) and, for a hot/warm/cold pack at a long context, keeps the hot
    // stack on the device and moves warm/cold to host memory.  `device` and `host` force one placement; `tiered` forces
    // the hot/warm/cold split at any context and falls back to `auto` on a pack with one stack per layer.
    std::string expert_placement = "auto";
    // Filled from ModelFacts: the hot/warm/cold split (0 = none) and the bytes of each stack, for the log.
    int    expert_tiers = 0;
    size_t expert_tier_bytes[3] = { 0, 0, 0 };
    // Filled from ModelFacts for the tier placement's budget: the non-expert weights and the KV geometry, so the
    // commitment a placement would make can be estimated from the header before the model loads.
    size_t dense_bytes = 0;
    int    n_layer     = 0;
    int    kv_heads    = 0;
    int    kv_head_dim = 0;
    int    kv_lora_rank = 0;   // non-zero: the cache is a latent plane (MLA), not K and V
    size_t moe_cache_mib = 0;
    size_t expert_bytes  = 0;   // filled from ModelFacts; drives the automatic expert placement
    size_t disk_bytes    = 0;   // filled from ModelFacts: the on-disk N-Gram/PLE table, not resident
    size_t bf16_bytes    = 0;   // filled from ModelFacts: BF16 tensors, which this driver runs slowly (5.5.5)
    float  moe_cache_cpu_share = 0.0f;
    // Share of the model's blocks placed on the CPU backend (0 = none). Item (9b)'s layer split: a second device in
    // llama_model_params::devices, so the scheduler owns the cross-device copies.
    float split_cpu = 0.0f;
    // How the devices share the model.  "layer" gives each device whole blocks (the default, and the only mode that
    // measured faster than not splitting at all on this machine); "row" splits each tensor's rows, which is tensor
    // parallelism and puts a boundary inside every matmul; "none" keeps everything on the first device.
    std::string split_mode = "layer";
    // --tensor-split: per-device shares, graphics device first.  Empty means "no tensor split was asked for".
    std::vector<float> tensor_split;
    int  perf_cap   = 100;  // opt-in only: --perf-cap N reserves N% of the machine; 100 = full speed (the default)
    // --shader-family: 0 auto (the per-model policy below), 1 f16 shaders, 2 fp32 shaders.  On this device the two are a
    // real trade: f16 is the better decode, fp32 the better prefill (PERFORMANCE.md section 1).
    int  shader_family = 0;
    int  max_new    = 0;              // --n, one-shot generation
    std::string prompt;               // --prompt: tokenised with the model's own vocab, for a run without the app
    bool serve      = false;
    bool version    = false;
    bool geometry   = false;          // --geometry: list the devices and exit
    bool detok      = false;          // --detok: read --tokens back as text and exit (no context is created)
    bool npu_probe  = false;          // --npu-probe: report what the NPU path found and exit
    std::string ppl;                 // --ppl FILE: perplexity over a text file
    int  ppl_chunk  = 64;            // --ppl-chunk N: tokens per window
    int  ppl_chunks = 0;             // --ppl-chunks K: how many windows (0 = until the text ends)
    bool bench_pp   = false;
    bool bench_tg   = false;
    int  bench_n    = 128;
  int  bench_ctx  = 0;     // --bench-ctx N: fill the cache with N tokens before the measured decode
    std::vector<llama_token> tokens;
    bool score = false;   // score --tokens as a sequence and report perplexity instead of generating
    std::string kv  = "f16";
    bool dry_run    = false;   // print the effective policy and exit, without loading the weights
    bool mem_audit  = false;   // --mem-audit: print the resident-memory ledger at load and first token (STRATA_VK_MEM_AUDIT)
    std::string compat;               // --compat FILE: a companion pack whose tensors replace the base's
    // --quant-plan FILE: the opt-in per-tensor precision/layout plan and expert-order hook (vk-quant-plan.h).  The
    // environment spelling STRATA_VK_QUANT_PLAN is read when the flag is absent.  Empty keeps every path as it was.
    std::string quant_plan;
    // --expert-order FILE: the same plan document restricted to its `experts` section (plan 5.12.2's spelling).  It is
    // an alias for --quant-plan, so the two cannot be combined; a file with rules is accepted but those rules still
    // apply, which keeps one parser and one sidecar.
    std::string expert_order;
    std::string mmproj;               // --mmproj FILE: the projector (the picture reader runs in its own process)
    bool vision = false;              // --vision: the front end says a GENI line may carry pictures
    std::string mtp;                  // --mtp FILE: the nextn head that drafts (see vk-mtp.h)
    // Filled from ModelFacts: the pack declares its own nextn block (`*.nextn_predict_layers > 0`).  With
    // STRATA_VK_MTP set this is what enables drafting without a --mtp file; it is not a user flag.
    bool mtp_in_pack = false;
    int  spec = 0;                    // --spec N: MTP drafts per step (0 = the engine's default)
    Tri  lazy       = Tri::Auto;      // the engine forwards Strata's policy, it does not choose
    std::string load_mode = "direct";  // --load-mode mmap|direct|none: measured, see vk-engine-load.cpp
    bool load_mode_set = false;        // the user named --load-mode, so a pack that does not fit must not override it
    std::string dump_logits;           // --dump-logits FILE: write the prefill's last logits (n_vocab f32)
    // CLI sampling, the same key names the serve protocol uses.  Unset is -1 (temperature/top_p/min_p/top_k/seed) or
    // 1.0 (repeat penalty) so an invocation without these flags builds no keys at all and stays greedy.
    double rope_freq_base = 0.0;   // --rope-freq-base F (0 = from the model)
    double rope_freq_scale = 0.0;  // --rope-scale F (0 = from the model)
    int    rope_scaling_type = -1; // --rope-scaling none|linear|yarn|longrope (-1 = from the model)
    double temperature = -1.0;
    double top_p = -1.0;
    double min_p = -1.0;
    int    top_k = -1;
    double repeat_penalty = -1.0;
    double presence_penalty = -1.0;
    double frequency_penalty = -1.0;
    int    repeat_last_n = -1;
    int    seed = -1;
    std::string sampling_keys() const;
    // Flash attention: a CPU-target switch.  The Vulkan flash kernel is pruned from this branch (see KNOWN-ISSUES), so
    // the engine forces it off there and logs the refusal; `--flash-attn on` keeps its meaning for `--gpu cpu`, where it
    // is also what makes a quantized KV cache possible.
    Tri  flash_attn = Tri::Off;
    bool flash_attn_set = false;   // the user named --flash-attn (shown in the banner; Vulkan refuses it)
    // Prompt-lookup speculation.  Off by default, and that is a measurement, not a policy: a draft is verified by one
    // target pass over k+1 tokens, and on this backend such a pass costs about 2.4 single-token decode steps for k=2
    // (tiny-qwen: 60.5 tok/s with 9/26 drafts kept against 94.8 without), so even a mostly-accepted draft loses.  The
    // backward history scan is no longer part of the argument - the n-gram index in vk-engine.cpp answers it in O(1) -
    // so `--lookup on` is cheap to try on a pack whose prefill is fast relative to its decode.
    Tri  lookup     = Tri::Off;
    int  lookup_max_t = 0;            // --lookup-max-t N: cap on the tokens one lookup draft may propose
    NpuMode    npu  = NpuMode::Auto;
    int  npu_layers = 0;              // --npu split: how many of the last layers (plus the head) go to the HTP
    GpuBackend gpu  = GpuBackend::Auto;

    // --- latent packs (Edge0 145B / 120B): the weights live beside the skeleton, so residency is planned here ---
    std::string pack;                 // --pack DIR: the pack directory; --native still names its skeleton
    std::string expert_profile;       // --expert-profile FILE: the ranking used to choose resident experts
    // Place the latent pack's expert blobs on the graphics device instead of host memory, so the latent block can read
    // them in place instead of staging them per token.
    bool latent_device = false;       // --latent-device
    size_t expert_cache_mib = 0;      // --expert-cache auto|<MiB>: the expert residency ceiling, 0 = from the budget
    bool   expert_cache_auto = false; // --expert-cache auto: derive the ceiling from the free device memory
    size_t resident_budget_gib = 0;   // --resident-budget-gib N: cap the automatic expert cache (0 = no cap)
    // The memory budget is two knobs and nothing else: an explicit total (this one) and the reserve below.  With
    // an explicit total the reserve is not applied; without one the budget is total - used - reserve, re-read as
    // tokens go by; if even the reserve does not fit, the engine keeps half a gibibyte, streams every weight stack
    // from host memory and says the throughput will be poor.
    size_t ram_budget_mib = 0;        // --ram-budget-mib N / --ram-budget-gib N / STRATA_VK_RAM_BUDGET_MIB
    // Kept free when no budget is declared: the process is not the only thing on the machine, and a planner that
    // spends the last byte of free RAM is a planner that thrashes.  2 GiB by default.
    size_t ram_reserve_mib = 2048;    // --ram-reserve-mib N
    size_t vram_reserve_mib = 0;      // --vram-reserve-mib N: extra VRAM to keep free (0 = the engine's own reserve)
    std::string ple_io = "direct";    // --ple-io direct|ram: how the per-layer embedding table is read
std::string ple_gguf;             // --ple-gguf FILE: an explicit PLE/Engram sidecar (GGUF or .engram)
    bool ple_io_set = false;          // --ple-io was given: it wins over an inherited STRATA_PLE_IO
    // Accepted because the pack's own template passes them, and logged; none of them changes behaviour yet.
    double pcie_frac = 0.0;           // --pcie-frac F
    std::string pcie_mode;            // --pcie-mode MODE
    int pool_workers = 0;             // --pool-workers N
};

Options parse_args(int argc, char ** argv);

/** COMMA- or space-separated token ids, as the protocol's GEN line and `--tokens` carry them. */
std::vector<llama_token> parse_ids(const std::string & text);

} // namespace strata


