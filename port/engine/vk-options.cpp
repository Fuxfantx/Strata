// vk-options.cpp - arg parsing.  Unknown flags are accepted on purpose: the app passes the released engine's whole
// option set, and an engine that refused a flag it does not need would not be a drop-in component.
#include "vk-options.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace {

// Flags that take one value and that this engine does not use.  They are consumed so the value cannot be mistaken
// for the model path.
const char * const kIgnoredValueFlags[] = {
    "--draft", "--draft-vocab", "--draft-conf", "--draft-max",
    // not "--gpu": that one is honoured below (it picks the backend).  It sat in this list too, unreachable only because
    // the chain above matched first, which would have turned "--gpu cpu" into a silent no-op on a reorder.
    "--hybrid-rows", "--batch-groups", "--gpus",
    // not "--vision": that one is a bare flag the front end passes (serve/server.py appends it for a config with a
    // "vision" section), and this build honours it - see the parser below.  A value-taking entry here would have eaten
    // the flag after it.
    "--defrag-thold", "--tune", "--vision-tokens",
    "--expert-vram", "--prefill-head", "--serve-log", "--session",
    "--session-dir", "--api-key", "--host", "--port", "--draft-window", "--dflash",
    "--numa",
    "--image-max-tokens", "--chat-template", "--reasoning", "--effort", "--sym", "--chat-template-file",
    "--slot", "--session-file",
    // Front-end engine flags this port does not implement but that carry a value.  Consuming the value keeps it from
    // being read as the model path; the bare ones (--mmap-experts, --batch-mtp, --kv-resident, --vram-elastic) need no
    // entry because an unknown bare flag is already ignored without consuming anything.
    "--conversation-cache-slots", "--pool-cores", "--peer-device", "--vram-segment-mib",
    "--expert-profile-save", "--expert-profile-save-every",
    // consumed only so their values cannot be read as the model path; neither is implemented here.
    "--pcie-mode", "--spec-min-p",
};

bool is_ignored_value_flag(const std::string & a) {
    for (const char * f : kIgnoredValueFlags) {
        if (a == f) return true;
    }
    return false;
}

Tri parse_tri(const char * v) {
    if (std::strcmp(v, "off") == 0)  return Tri::Off;
    if (std::strcmp(v, "auto") == 0) return Tri::Auto;
    return Tri::On;
}

void print_help() {
    std::printf("strata-vk %s - the Strata engine on ggml Vulkan (Windows on ARM)\n"
                "\n"
                "usage:\n"
                "  strata-vk --serve --native MODEL.gguf [options]\n"
                "  strata-vk --tokens IDS [--n N] [options]\n"
                "  strata-vk --bench-pp N | --bench-tg N [options]\n"
                "  long options accept both --name value and --name=value\n"
                "  --                       the next argument is the model path, even if it starts with -\n"
                "\n"
                "model and context:\n"
                "  --native FILE            GGUF model (positional FILE also works)\n"
                "  --ple-gguf FILE          the PLE/Engram table beside the model (a GGUF or a .engram block container);\n"
                "                           it replaces a PLE-only split shard\n"
                "  --pack DIR               latent pack directory beside --native\n"
                "  --max-context N / -c N   context size (default 32768)\n"
                "  --prefill N              prefill chunk (default 1024)\n"
                "  --batch N / --slots N / --parallel N   request slots (same setting)\n"
                "  --threads N / -t N       CPU threads\n"
                "  --threads-batch N        threads for the prefill batch\n"
                "  --ubatch-size N          compute batch (default: the prefill batch)\n"
                "  --lazy-mode on|off|auto  load on first use instead of at start\n"
                "  --load-mode mmap|direct|none   how weights reach their buffers\n"
                "  --kv f16|q8_0|q5_1|q5_0|q4_0  KV cache type; a quantised one needs flash attention, or\n"
                "                           STRATA_VK_KV_NONFLASH_Q4=1 (hy_v4_flash + Vulkan)\n"
                "  --flash-attn on|off|auto Attention kernel: CPU only. Vulkan has no flash path and\n"
                "                           refuses on (see KNOWN-ISSUES)\n"
                "  --shader-family auto|f16|fp32   Vulkan shader family\n"
                "\n"
                "placement and memory:\n"
                "  --gpu vulkan|opencl|cpu  compute backend (default: Vulkan when present)\n"
                "  --device NAME / --main-gpu N   single-device alias for --gpu (Vulkan0, 0, CPU)\n"
                "  --npu off|auto|head|dense|all|split   Hexagon placement (see port/docs/features/NPU.md)\n"
                "  --npu-layers N           last N blocks plus the head on the HTP\n"
                "  --npu-probe              print what the NPU path found\n"
                "  --cpu-moe                keep the experts in host memory\n"
                "  --resident-experts       same as --cpu-moe, kept for older configs\n"
                "  --expert-placement auto|device|host|tiered   routed expert residency: auto keeps every stack on the\n"
                "                           device while it fits and, for a hot/warm/cold pack at a long context, keeps\n"
                "                           the hot stack there and moves warm/cold to host memory; tiered asks for that\n"
                "                           split explicitly (a pack with one stack per layer falls back to auto)\n"
                "  --expert-cache auto|MiB  expert residency ceiling (the cache is bypassed on a tiered pack)\n"
                "  --resident-budget-gib N  cap the automatic expert cache (0 = no extra cap)\n"
                "  --vram-reserve-mib N     keep N MiB more VRAM free in the automatic cache\n"
                "  --ram-budget-mib N       whole-process RAM cap; an explicit budget wins over every reservation,\n"
                "                           is not re-derived, and fails the load if the process crosses it\n"
                "                           (STRATA_VK_RAM_BUDGET_SOFT=1 logs the overrun instead)\n"
                "  --ram-budget-gib N       the same in GiB (STRATA_VK_RAM_BUDGET_MIB is the environment spelling)\n"
                "  --ram-reserve-mib N      when no budget is declared, keep N MiB free (default 2048; the budget is\n"
                "                           free RAM less this reserve, re-read as tokens run)\n"
                "  --expert-profile FILE    pack ranking used to choose resident experts\n"
                "  --latent-device          keep latent expert blobs in device memory\n"
                "\n"
                "speculation:\n"
                "  --mtp MTP.gguf           draft from a trained nextn head (optional: a pack with its own nextn block\n"
                "                            drafts without this file when STRATA_VK_MTP is set)\n"
                "  --spec N                 MTP drafts per step (default 1)\n"
                "  --lookup on|off          token-lookup drafting (default off)\n"
                "  --lookup-max-t N         cap one lookup draft (default 2)\n"
                "\n"
                "output and diagnostics:\n"
                "  --n N / --max-new N      tokens to generate\n"
                "  --temp F --top-k N --top-p F --min-p F --repeat-penalty F --seed N   CLI sampling\n"
                "  --logits-file FILE       write the prefill's last logits (n_vocab f32)\n"
                "  --quant-plan FILE        opt-in per-tensor precision/layout plan and per-layer expert remap\n"
                "                           (JSON; see port/docs/features/QUANT-PLAN.md); STRATA_VK_QUANT_PLAN also works\n"
                "  --expert-order FILE      alias for --quant-plan when the document holds only the experts section\n"
                "  --dry-run                print the placement and tuning, then exit\n"
                "  --mem-audit              print the resident-memory ledger at load and first token\n"
                "  --detok                  read --tokens IDS back as text\n"
                "  --geometry               print the devices\n"
                "  --version                print the version\n"
                "  --help / -h              this text\n",
                kEngineVersion);
}
} // namespace

std::vector<llama_token> parse_ids(const std::string & s) {
    std::vector<llama_token> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ')) ++i;
        if (i >= s.size()) break;
        char * end = nullptr;
        const long v = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) break;
        out.push_back((llama_token) v);
        i = (size_t) (end - s.c_str());
    }
    return out;
}

Options parse_args(int argc, char ** argv) {
    Options o;
    if (const char * cap = std::getenv("STRATA_VK_PERF_CAP")) { parse_int(cap, o.perf_cap); o.perf_cap = std::max(1, std::min(100, o.perf_cap)); }
    if (const char * ram = std::getenv("STRATA_VK_RAM_BUDGET_MIB")) {
        int mib = 0;
        if (parse_int(ram, mib) && mib >= 0) o.ram_budget_mib = (size_t) mib;
    }
    if (const char * reserve = std::getenv("STRATA_VK_RAM_RESERVE_MIB")) {
        int mib = 0;
        if (parse_int(reserve, mib) && mib >= 0) o.ram_reserve_mib = (size_t) mib;
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string inline_value;
        bool has_inline = false;
        const size_t eq = a.find('=');
        // Only options take --name=value.  A positional path may contain '=' and must keep its whole text.
        if (eq != std::string::npos && !a.empty() && a[0] == '-') {
            inline_value = a.substr(eq + 1);
            a.resize(eq);
            has_inline = true;
        }
        const char * v = nullptr;
        const auto take = [&]() -> bool {
            if (has_inline) { v = inline_value.c_str(); return true; }   // an empty value is still a supplied value
            if (i + 1 < argc) { v = argv[++i]; return true; }
            return false;
        };

        if (a == "--") {                     // everything after this is positional, even if it starts with '-'
            for (++i; i < argc; ++i) {
                if (o.model.empty()) o.model = argv[i];
            }
            break;
        }

        if (a == "--serve") { o.serve = true; }
        else if (a == "--version" || a == "-v") { o.version = true; }
        else if (a == "--geometry") { o.geometry = true; }
        else if (a == "--detok") { o.detok = true; }
        else if (a == "--npu-probe") { o.npu_probe = true; }
        else if (a == "--ppl") { if (take()) o.ppl = v; }
        else if (a == "--ppl-chunk") { if (take()) parse_int(v, o.ppl_chunk); }
        else if (a == "--ppl-chunks") { if (take()) parse_int(v, o.ppl_chunks); }
        else if (a == "--native" || a == "--model" || a == "--model-path" || a == "-m") { if (take()) o.model = v; }
        else if (a == "--max-context" || a == "--ctx-size" || a == "-c") { if (take()) parse_int(v, o.n_ctx); }
        // `--prefill` is Strata's prompt-chunk flag and maps to llama.cpp's batch.  `--batch` is NOT that: in Strata's
        // protocol it is the number of concurrent request slots, which this engine answers by running one at a time -
        // reading it as the chunk size would turn a 4-slot run into a 4-token prefill chunk.  It is consumed below with
        // the other flags this engine does not use.
        else if (a == "--prefill") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.n_batch = n; }
        else if (a == "--batch-size" || a == "-b") { if (take()) parse_int(v, o.n_batch); }
        else if (a == "--ubatch-size") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.n_ubatch = n; }
        // The one place a slot count is honoured: it sizes the context's sequence budget and, in the benchmark, makes the
        // N sequences decode in one batch.  `--parallel`/`--batch` are the server's spelling of the same thing (Strata's
        // protocol passes `--batch N`, see serve/replicas.py) and now mean what they say: N requests are admitted at once
        // and step in one batch.
        else if (a == "--batch-slots" || a == "--slots") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.slots = n; }
        else if (a == "--parallel" || a == "--batch") { int n = 0; if (take() && parse_int(v, n) && n > 1) o.parallel = n; }
        else if (a == "--bench-dual") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.bench_dual = n; }
        else if (a == "--dual-contexts") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.dual_contexts = n; }
        else if (a == "--perf-cap") { if (take()) parse_int(v, o.perf_cap); o.perf_cap = std::max(1, std::min(100, o.perf_cap)); }
        else if (a == "--threads" || a == "-t") { if (take()) parse_int(v, o.threads); }
        else if (a == "--threads-batch") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.threads_batch = n; }
        else if (a == "--n" || a == "--max-new" || a == "-n") { if (take()) parse_int(v, o.max_new); }
        else if (a == "--tokens") { if (take()) o.tokens = parse_ids(v); }
        else if (a == "--prompt" || a == "-p") { if (take()) o.prompt = v; }
        else if (a == "--kv" || a == "--kv-type" || a == "--cache-type-k" || a == "--cache-type-v") { if (take()) o.kv = v; }
        else if (a == "--dry-run") { o.dry_run = true; }
        else if (a == "--mem-audit") { o.mem_audit = true; }
        else if (a == "--mmproj") { if (take()) o.mmproj = v; }
        // `--vision` is the front end's switch for pictures, and it is passed to the ENGINE as well as to the reader:
        // the engine only needs to know that a GENI line may carry them, because the projector runs in its own process.
        else if (a == "--vision") { o.vision = true; }
        else if (a == "--mtp") { if (take()) o.mtp = v; }
        else if (a == "--spec") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.spec = n; }
        else if (a == "--lazy-mode") { if (take()) o.lazy = parse_tri(v); }
        else if (a == "--load-mode") { if (take()) { o.load_mode = v; o.load_mode_set = true; } }
        else if (a == "--dump-logits" || a == "--logits-file") { if (take()) o.dump_logits = v; }
        else if (a == "--rope-freq-base") { double d = 0.0; if (take() && parse_double(v, d)) o.rope_freq_base = d; }
        else if (a == "--rope-scale" || a == "--rope-freq-scale") { double d = 0.0; if (take() && parse_double(v, d)) o.rope_freq_scale = d; }
        else if (a == "--rope-scaling") {
            if (take()) {
                if      (v == std::string("none"))     o.rope_scaling_type = 0;
                else if (v == std::string("linear"))   o.rope_scaling_type = 1;
                else if (v == std::string("yarn"))     o.rope_scaling_type = 2;
                else if (v == std::string("longrope")) o.rope_scaling_type = 3;
            }
        }
        else if (a == "--temp" || a == "--temperature") { double d = 0.0; if (take() && parse_double(v, d)) o.temperature = d; }
        else if (a == "--top-k") { int n = 0; if (take() && parse_int(v, n)) o.top_k = n; }
        else if (a == "--top-p") { double d = 0.0; if (take() && parse_double(v, d)) o.top_p = d; }
        else if (a == "--min-p") { double d = 0.0; if (take() && parse_double(v, d)) o.min_p = d; }
        else if (a == "--repeat-penalty") { double d = 0.0; if (take() && parse_double(v, d)) o.repeat_penalty = d; }
        else if (a == "--presence-penalty") { double d = 0.0; if (take() && parse_double(v, d)) o.presence_penalty = d; }
        else if (a == "--frequency-penalty") { double d = 0.0; if (take() && parse_double(v, d)) o.frequency_penalty = d; }
        else if (a == "--penalty-last-n" || a == "--repeat-last-n") { int n = 0; if (take() && parse_int(v, n)) o.repeat_last_n = n; }
        else if (a == "--seed") { int n = 0; if (take() && parse_int(v, n)) o.seed = n; }
        else if (a == "--split-cpu") { double d = 0.0; if (take() && parse_double(v, d)) o.split_cpu = (float) d; }
        else if (a == "--split-mode") {
            if (take()) {
                if (std::strcmp(v, "layer") == 0 || std::strcmp(v, "row") == 0 || std::strcmp(v, "none") == 0) o.split_mode = v;
                else std::fprintf(stderr, "[strata-vk] --split-mode %s is not layer, row or none\n", v);
            }
        }
        else if (a == "--tensor-split") {
            // Shares for the devices, in the order they are named: the graphics device first, then the CPU.  A trailing
            // extra share is how the released engine spells "the CPU gets the rest", and llama.cpp normalises anyway.
            if (take()) {
                o.tensor_split.clear();
                std::string cur;
                for (const char * c = v; ; ++c) {
                    if (*c == ',' || *c == '\0') {
                        if (!cur.empty()) { double d = 0.0; if (parse_double(cur.c_str(), d)) o.tensor_split.push_back((float) d); }
                        cur.clear();
                        if (*c == '\0') break;
                    } else {
                        cur.push_back(*c);
                    }
                }
            }
        }
        else if (a == "--compat") { if (take()) o.compat = v; }
        else if (a == "--quant-plan") { if (take()) o.quant_plan = v; }
        else if (a == "--expert-order") { if (take()) o.expert_order = v; }
        else if (a == "--pack") { if (take()) o.pack = v; }
        else if (a == "--expert-profile") { if (take()) o.expert_profile = v; }
        else if (a == "--latent-device") { o.latent_device = true; }
        else if (a == "--expert-cache") {
            if (take()) {
                if (std::strcmp(v, "auto") == 0) { o.expert_cache_mib = 0; o.expert_cache_auto = true; }
                else { o.expert_cache_mib = (size_t) std::strtoull(v, nullptr, 10); o.expert_cache_auto = false; }
            }
        }
        else if (a == "--ple-gguf") { if (take()) o.ple_gguf = v; }
        else if (a == "--ple-io") { if (take()) { o.ple_io = v; o.ple_io_set = true; } }
        else if (a == "--pcie-frac") { double d = 0.0; if (take() && parse_double(v, d)) o.pcie_frac = d; }
        else if (a == "--pool-workers") { int n = 0; if (take() && parse_int(v, n)) o.pool_workers = n; }
        else if (a == "--cpu-moe" || a == "--resident-experts") { o.cpu_moe = true; }
        else if (a == "--n-cpu-moe") { if (take()) parse_int(v, o.n_cpu_moe); }
        else if (a == "--expert-placement") {
            if (take()) {
                if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "device") == 0 ||
                    std::strcmp(v, "host") == 0 || std::strcmp(v, "tiered") == 0) {
                    o.expert_placement = v;
                } else {
                    std::fprintf(stderr, "[strata-vk] --expert-placement takes auto, device, host or tiered, not '%s'\n", v);
                    std::exit(2);
                }
            }
        }
        else if (a == "--resident-budget-gib") { int gib = 0; if (take() && parse_int(v, gib) && gib >= 0) o.resident_budget_gib = (size_t) gib; }
        else if (a == "--vram-reserve-mib" || a == "--vram-reserve") { int mib = 0; if (take() && parse_int(v, mib) && mib >= 0) o.vram_reserve_mib = (size_t) mib; }
        else if (a == "--ram-budget-mib") { int mib = 0; if (take() && parse_int(v, mib) && mib >= 0) o.ram_budget_mib = (size_t) mib; }
        else if (a == "--ram-budget-gib") { int gib = 0; if (take() && parse_int(v, gib) && gib >= 0) o.ram_budget_mib = (size_t) gib * 1024; }
        else if (a == "--ram-reserve-mib") { int mib = 0; if (take() && parse_int(v, mib) && mib >= 0) o.ram_reserve_mib = (size_t) mib; }
        else if (a == "--moe-cache-size") { int mib = 0; if (take() && parse_int(v, mib) && mib >= 0) o.moe_cache_mib = (size_t) mib; }
        else if (a == "--moe-cache-mib") { int mib = 0; if (take() && parse_int(v, mib) && mib >= 0) o.moe_cache_mib = (size_t) mib; }
        else if (a == "--moe-cache-cpu-share") { double d = 0.0; if (take() && parse_double(v, d)) o.moe_cache_cpu_share = (float) d; }
        else if (a == "--flash-attn" || a == "-fa") { if (take()) { o.flash_attn = parse_tri(v); o.flash_attn_set = true; } }
        else if (a == "--shader-family") {
            if (take()) {
                const std::string fam = v;
                if      (fam == "f16"  || fam == "fp16") o.shader_family = 1;
                else if (fam == "fp32" || fam == "f32")  o.shader_family = 2;
                else if (fam == "auto" || fam == "default") o.shader_family = 0;
                else { std::fprintf(stderr, "[strata-vk] --shader-family takes auto, f16 or fp32, not '%s'\n", fam.c_str()); std::exit(2); }
            }
        }
        else if (a == "--lookup") { if (take()) o.lookup = parse_tri(v); }
        else if (a == "--lookup-max-t") { int n = 0; if (take() && parse_int(v, n) && n > 0) o.lookup_max_t = n; }
        else if (a == "--npu") {
            if (take()) o.npu = std::strcmp(v, "off") == 0   ? NpuMode::Off
                             : std::strcmp(v, "head") == 0  ? NpuMode::Head
                             : std::strcmp(v, "dense") == 0 ? NpuMode::Dense
                             : std::strcmp(v, "all") == 0   ? NpuMode::All
                             : std::strcmp(v, "split") == 0 ? NpuMode::Split : NpuMode::Auto;
        }
        else if (a == "--npu-layers") { int n = 0; if (take() && parse_int(v, n) && n >= 0) o.npu_layers = n; }
        else if (a == "--gpu" || a == "--backend" || a == "--device" || a == "--main-gpu") { if (take()) o.gpu = gpu_backend_from(v); }
        else if (a == "--bench-ctx") {
            if (i + 1 < argc && parse_int(argv[i + 1], o.bench_ctx) && o.bench_ctx > 0) { ++i; }
        }
        else if (a == "--bench-pp" || a == "--bench-tg") {
            const bool pp = a == "--bench-pp";
            o.bench_pp = o.bench_pp || pp;
            o.bench_tg = o.bench_tg || !pp;
            int n = 0;
            if (i + 1 < argc && argv[i + 1][0] != '-' && parse_int(argv[i + 1], n) && n > 0) { o.bench_n = n; ++i; }
        }
        else if (a == "--help" || a == "-h") { print_help(); std::exit(0); }
        else if (is_ignored_value_flag(a)) { take(); }               // accepted, unused
        else if (!a.empty() && a[0] != '-' && o.model.empty()) { o.model = a; }
        // any other flag: ignored on purpose
    }
    if (o.n_ctx <= 0) o.n_ctx = kDefaultCtx;
    if (o.n_batch <= 0) o.n_batch = kDefaultBatch;
    o.n_batch = std::min(o.n_batch, o.n_ctx);
    // STRATA_VK_GPU lets a sweep pick the backend without touching the app's command line.
    if (o.gpu == GpuBackend::Auto) {
        if (const char * e = std::getenv("STRATA_VK_GPU")) o.gpu = gpu_backend_from(e);
    }
    return o;
}

std::string Options::sampling_keys() const {
    std::string keys;
    const auto add = [&keys](const char * name, double value, bool integer) {
        if (value < 0.0) {
            return;
        }
        keys += name;
        keys += '=';
        if (integer) {
            keys += std::to_string((long long) value);
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.9g", value);
            keys += buf;
        }
        keys += ' ';
    };
    add("temperature", temperature, false);
    add("top_k", top_k, true);
    add("top_p", top_p, false);
    add("min_p", min_p, false);
    add("penalty_repeat", repeat_penalty, false);
    add("penalty_present", presence_penalty, false);
    add("penalty_freq", frequency_penalty, false);
    add("penalty_last_n", repeat_last_n, true);
    add("seed", seed, true);
    return keys;
}

} // namespace strata







