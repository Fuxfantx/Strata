#include "vk-mem-audit.h"

#include "vk-common.h"
#include "vk-options.h"

#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "llama-ext.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace strata {
namespace {

constexpr size_t kMib = 1024ull * 1024ull;
// The driver's own imported-host ceiling, measured in port/docs/USAGE.md: 3344 MiB imported, the next import fails.
// The audit keeps 256 MiB below it; this is a target, not a limit the engine enforces.
constexpr size_t kImportCeiling = 3344ull * kMib;
constexpr size_t kCapReserve    = 256ull * kMib;
constexpr size_t kTotalCap      = 41472ull * kMib;   // 40.5 GiB

enum class WClass : std::uint8_t { Dense = 0, Hot, Warm, Cold, Experts, Engram, Other, Count };
constexpr size_t kNClass = static_cast<size_t>(WClass::Count);

enum class Place : std::uint8_t { Device = 0, Import, VkHost, Mapped, Cpu, CpuRepack, Other, None, Count };
constexpr size_t kNPlace = static_cast<size_t>(Place::Count);

const char * class_name(WClass c) {
    switch (c) {
        case WClass::Dense:   return "dense";
        case WClass::Hot:     return "hot";
        case WClass::Warm:    return "warm";
        case WClass::Cold:    return "cold";
        case WClass::Experts: return "experts";
        case WClass::Engram:  return "engram";
        case WClass::Other:   return "other";
        default:              return "?";
    }
}

const char * place_name(Place p) {
    switch (p) {
        case Place::Device:    return "device";
        case Place::Import:    return "import";
        case Place::VkHost:    return "host";
        case Place::Mapped:    return "mmap";
        case Place::Cpu:       return "cpu";
        case Place::CpuRepack: return "cpu-repack";
        case Place::Other:     return "other";
        default:               return "none";
    }
}

WClass classify_weight(const std::string & name) {
    if (name.find("_exps_hot") != std::string::npos)  return WClass::Hot;
    if (name.find("_exps_warm") != std::string::npos) return WClass::Warm;
    if (name.find("_exps_cold") != std::string::npos) return WClass::Cold;
    if (name.find("per_layer_token_embd") != std::string::npos) return WClass::Engram;
    if (name.find("engram") != std::string::npos) return WClass::Engram;
    if (name.find("_exps") != std::string::npos) return WClass::Experts;
    return WClass::Dense;
}

Place classify_place_name(const char * name) {
    if (name == nullptr) {
        return Place::Other;
    }
    if (std::strncmp(name, "Vulkan", 6) == 0) {
        if (std::strstr(name, "_Import") != nullptr) return Place::Import;
        if (std::strstr(name, "_Host") != nullptr)   return Place::VkHost;
        return Place::Device;
    }
    if (std::strcmp(name, "CPU_Mapped") == 0) return Place::Mapped;
    if (std::strcmp(name, "CPU_REPACK") == 0) return Place::CpuRepack;
    if (std::strcmp(name, "CPU") == 0)        return Place::Cpu;
    return Place::Other;
}

Place classify_place(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) {
        return Place::None;
    }
    return classify_place_name(ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer)));
}

struct ClassBytes {
    size_t bytes = 0;
    size_t tensors = 0;
    std::array<size_t, kNPlace> place{};
};

struct BuftBytes {
    size_t model = 0;
    size_t context = 0;
    size_t compute = 0;
};

struct Peaks {
    std::array<size_t, kNClass> weights{};
    size_t model = 0;
    size_t kv = 0;
    size_t context_other = 0;
    size_t compute = 0;
    size_t prealloc = 0;
    size_t staging = 0;
    size_t param = 0;
    size_t scales = 0;
    size_t repack = 0;
    size_t import_arena = 0;
    size_t mapped = 0;
    size_t draft_kv = 0;
    size_t draft_other = 0;
    size_t draft_compute = 0;
};

Peaks g_peaks;

struct ProcMem {
    size_t rss = 0;
    size_t peak_rss = 0;
    size_t priv = 0;
    size_t peak_priv = 0;
};

ProcMem read_proc_mem() {
    ProcMem m;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
                             static_cast<DWORD>(sizeof(pmc)))) {
        m.rss       = pmc.WorkingSetSize;
        m.peak_rss  = pmc.PeakWorkingSetSize;
        m.priv      = pmc.PrivateUsage != 0 ? pmc.PrivateUsage : pmc.PagefileUsage;
        m.peak_priv = pmc.PeakPagefileUsage;
    }
#endif
    return m;
}

using audit_get_fn = bool (*)(size_t, struct ggml_backend_vk_mem_audit *);

struct BackendAudit {
    bool present = false;
    ggml_backend_vk_mem_audit info{};
};

BackendAudit read_backend_audit() {
    BackendAudit out;
    const size_t ndev = ggml_backend_dev_count();
    for (size_t i = 0; i < ndev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) continue;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr) continue;
        const char * reg_name = ggml_backend_reg_name(reg);
        if (reg_name == nullptr || std::strncmp(reg_name, "Vulkan", 6) != 0) continue;
        const auto get = reinterpret_cast<audit_get_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_mem_audit_get"));
        if (get == nullptr) continue;
        int dev_index = 0;
        const char * dev_name = ggml_backend_dev_name(dev);
        if (dev_name != nullptr && std::strlen(dev_name) > 6) {
            char * end = nullptr;
            const long v = std::strtol(dev_name + 6, &end, 10);
            if (end != dev_name + 6 && v >= 0) {
                dev_index = static_cast<int>(v);
            }
        }
        if (get(static_cast<size_t>(dev_index), &out.info)) {
            out.present = true;
            break;
        }
    }
    return out;
}

size_t buft_model(const std::map<std::string, BuftBytes> & bufts, Place p) {
    size_t total = 0;
    for (const auto & entry : bufts) {
        if (classify_place_name(entry.first.c_str()) == p) {
            total += entry.second.model;
        }
    }
    return total;
}

double mib(size_t bytes) {
    return static_cast<double>(bytes) / static_cast<double>(kMib);
}

} // namespace

bool mem_audit_enabled() {
    const char * e = std::getenv("STRATA_VK_MEM_AUDIT");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

void mem_audit_snapshot(const char * phase, llama_context * ctx, const llama_model * model, const Options & opt,
                        const char * kv_actual, llama_context * draft_ctx) {
    if (!mem_audit_enabled() || ctx == nullptr || model == nullptr) {
        return;
    }
    const char * kv = kv_actual != nullptr ? kv_actual : "?";

    // Model tensors by class and placement.  A view aliases another tensor's bytes, so it is skipped: the ledger counts
    // the owning tensor, not the view.
    std::array<ClassBytes, kNClass> cls{};
    size_t tensor_total = 0;
    size_t tensor_mapped = 0;
    for (const auto & entry : model->tensors_by_name) {
        const ggml_tensor * t = entry.second;
        if (t == nullptr || t->buffer == nullptr) continue;
        if (t->view_src != nullptr) continue;
        const size_t bytes = ggml_nbytes(t);
        if (bytes == 0) continue;
        const WClass c = classify_weight(entry.first);
        const Place p = classify_place(t->buffer);
        const size_t ci = static_cast<size_t>(c);
        cls[ci].bytes += bytes;
        cls[ci].tensors++;
        cls[ci].place[static_cast<size_t>(p)] += bytes;
        tensor_total += bytes;
        if (p == Place::Mapped) {
            tensor_mapped += bytes;
        }
    }

    // What llama.cpp allocated: model buffers, the context (KV plus attention rotation and an optional MoE cache) and
    // the scheduler's compute buffers, separately by buffer type.
    std::map<std::string, BuftBytes> bufts;
    size_t model_committed = 0;
    size_t context_committed = 0;
    size_t compute_committed = 0;
    {
        const llama_memory_breakdown & mb = llama_get_memory_breakdown(ctx);
        for (const auto & entry : mb) {
            const char * name = ggml_backend_buft_name(entry.first);
            BuftBytes & b = bufts[name != nullptr ? name : "?"];
            b.model += entry.second.model;
            b.context += entry.second.context;
            b.compute += entry.second.compute;
            model_committed += entry.second.model;
            context_committed += entry.second.context;
            compute_committed += entry.second.compute;
        }
    }

    // KV buffers are the persistent cache; llama_memory_get_buffers is the same set a state write touches, so the
    // ledger counts exactly the buffers the attention op writes.
    size_t kv_requested = 0;
    size_t kv_committed = 0;
    size_t kv_tensors = 0;
    size_t kv_buffers = 0;
    std::map<std::string, size_t> kv_bufts;
    std::vector<std::string> kv_layer_type_list;
    std::vector<std::string> kv_type_groups;
    {
        llama_memory_t mem = llama_get_memory(ctx);
        // the effective per-layer cache types: a gated q4_0 request silently raises precision per cache subset, and the
        // ledger has to say what was actually built rather than what the command line asked for.  The indexer cache uses
        // the same tensor name pattern as the attention caches, so a repeated layer id marks the indexer entry.
        std::map<int, std::string> per_layer;
        std::set<int> seen_layer;
        std::map<std::pair<int64_t, std::string>, int> type_groups;
        for (const ggml_tensor * t : llama_memory_get_tensors(mem)) {
            if (t == nullptr || t->buffer == nullptr) continue;
            kv_requested += ggml_nbytes(t);
            ++kv_tensors;
            type_groups[{ t->ne[0], ggml_type_name(t->type) }]++;
            const std::string name = t->name;
            if (name.compare(0, 8, "cache_k_") == 0 || name.compare(0, 12, "cache_idx_k_") == 0) {
                const size_t l = name.rfind("_l");
                const char * num = l != std::string::npos ? name.c_str() + l + 2 : nullptr;
                char * end = nullptr;
                const long v = num != nullptr ? std::strtol(num, &end, 10) : -1;
                if (num != nullptr && end != num && *end == '\0' && v >= 0 && v <= 100000) {
                    const int il = (int) v;
                    const bool idx = name.compare(0, 12, "cache_idx_k_") == 0 || seen_layer.count(il) != 0;
                    seen_layer.insert(il);
                    char buf[48];
                    std::snprintf(buf, sizeof(buf), "%s%d=%s", idx ? "idx_l" : "l", il, ggml_type_name(t->type));
                    per_layer[il * 2 + (idx ? 1 : 0)] = buf;
                }
            }
        }
        kv_type_groups.clear();
        for (const auto & g : type_groups) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%d cache(s) x %lld values as %s", g.second, (long long) g.first.first,
                          g.first.second.c_str());
            kv_type_groups.push_back(buf);
        }
        for (const auto & entry : per_layer) {
            kv_layer_type_list.push_back(entry.second);
        }
        for (ggml_backend_buffer_t b : llama_memory_get_buffers(mem)) {
            if (b == nullptr) continue;
            const size_t n = ggml_backend_buffer_get_size(b);
            kv_committed += n;
            ++kv_buffers;
            const char * name = ggml_backend_buft_name(ggml_backend_buffer_get_type(b));
            kv_bufts[name != nullptr ? name : "?"] += n;
        }
    }
    const size_t context_other = context_committed > kv_committed ? context_committed - kv_committed : 0;

    // The MTP draft context is a second context on the same model.  Its memory is not in the target's breakdown, so it
    // gets its own row: the KV it owns, its context allocation (attention rotation) and its scheduler buffers.  The
    // model half of the breakdown is identical for the two contexts and cancels in the subtraction.
    size_t draft_kv = 0;
    size_t draft_other = 0;
    size_t draft_compute = 0;
    if (draft_ctx != nullptr) {
        size_t draft_ctx_bytes = 0;
        size_t draft_compute_bytes = 0;
        size_t target_ctx_bytes = 0;
        size_t target_compute_bytes = 0;
        const llama_memory_breakdown & db = llama_get_memory_breakdown(draft_ctx);
        for (const auto & entry : db) {
            draft_ctx_bytes += entry.second.context;
            draft_compute_bytes += entry.second.compute;
        }
        size_t draft_context = draft_ctx_bytes;
        draft_compute = draft_compute_bytes;
        // A shared head is a second context on the target model: the model half of the breakdown is identical and
        // cancels.  An external CPU head is its own (small) model, so its whole context and compute are additional.
        if (llama_get_model(draft_ctx) == model) {
            const llama_memory_breakdown & tb = llama_get_memory_breakdown(ctx);
            for (const auto & entry : tb) {
                target_ctx_bytes += entry.second.context;
                target_compute_bytes += entry.second.compute;
            }
            draft_context = draft_ctx_bytes > target_ctx_bytes ? draft_ctx_bytes - target_ctx_bytes : 0;
            draft_compute = draft_compute_bytes > target_compute_bytes ? draft_compute_bytes - target_compute_bytes : 0;
        }
        for (ggml_backend_buffer_t b : llama_memory_get_buffers(llama_get_memory(draft_ctx))) {
            if (b != nullptr) {
                draft_kv += ggml_backend_buffer_get_size(b);
            }
        }
        draft_other = draft_context > draft_kv ? draft_context - draft_kv : 0;
    }

    const BackendAudit & backend = read_backend_audit();
    const ggml_backend_vk_mem_audit & bi = backend.info;
    const bool have_backend = backend.present;
    const size_t import_committed = have_backend ? bi.imported_bytes : 0;
    const size_t import_arena = have_backend ? bi.import_arena_bytes : 0;
    const size_t import_ranges = have_backend ? bi.import_range_bytes : 0;
    const size_t import_private = have_backend ? bi.import_private_count : 0;
    const size_t arena_slack = import_arena > import_ranges ? import_arena - import_ranges : 0;
    const size_t prealloc = have_backend ? bi.prealloc_bytes : 0;
    const size_t staging = have_backend ? bi.staging_bytes : 0;
    const size_t param = have_backend ? bi.param_block_bytes : 0;
    const size_t scales = have_backend ? bi.hy4c_scale_bytes : 0;
    const size_t repack = have_backend ? bi.repack_bytes : 0;
    const size_t runtime_total = prealloc + staging + param + scales + repack;

    const size_t model_mapped = buft_model(bufts, Place::Mapped);
    const size_t weights_committed = model_committed;
    const size_t total = weights_committed + arena_slack + kv_committed + context_other + compute_committed + runtime_total +
                         draft_kv + draft_other + draft_compute;

    size_t dense_hot = arena_slack;
    for (WClass c : { WClass::Dense, WClass::Hot }) {
        const ClassBytes & cb = cls[static_cast<size_t>(c)];
        dense_hot += cb.place[static_cast<size_t>(Place::Device)];
        dense_hot += cb.place[static_cast<size_t>(Place::Import)];
        dense_hot += cb.place[static_cast<size_t>(Place::VkHost)];
    }

    std::array<size_t, kNPlace> place_total{};
    for (size_t c = 0; c < kNClass; ++c) {
        for (size_t p = 0; p < kNPlace; ++p) {
            place_total[p] += cls[c].place[p];
        }
    }

    // High-water over the two snapshots.  The buffers themselves only grow, so the snapshot values are the high-water
    // for every row; the process peak catches transients that are freed between snapshots.
    for (size_t c = 0; c < kNClass; ++c) {
        g_peaks.weights[c] = std::max(g_peaks.weights[c], cls[c].bytes);
    }
    g_peaks.model         = std::max(g_peaks.model, model_committed);
    g_peaks.kv            = std::max(g_peaks.kv, kv_committed);
    g_peaks.context_other = std::max(g_peaks.context_other, context_other);
    g_peaks.compute       = std::max(g_peaks.compute, compute_committed);
    g_peaks.prealloc      = std::max(g_peaks.prealloc, prealloc);
    g_peaks.staging       = std::max(g_peaks.staging, staging);
    g_peaks.param         = std::max(g_peaks.param, param);
    g_peaks.scales        = std::max(g_peaks.scales, scales);
    g_peaks.repack        = std::max(g_peaks.repack, repack);
    g_peaks.import_arena  = std::max(g_peaks.import_arena, import_committed);
    g_peaks.mapped        = std::max(g_peaks.mapped, model_mapped);
    g_peaks.draft_kv      = std::max(g_peaks.draft_kv, draft_kv);
    g_peaks.draft_other   = std::max(g_peaks.draft_other, draft_other);
    g_peaks.draft_compute = std::max(g_peaks.draft_compute, draft_compute);

    const ProcMem & proc = read_proc_mem();

    logf("[mem-audit] ===== phase %s | ctx %d | kv %s -> %s | load %s =====\n",
         phase, static_cast<int>(llama_n_ctx(ctx)), opt.kv.c_str(), kv, opt.load_mode.c_str());
    if (const char * qp = std::getenv("STRATA_VK_QUANT_PLAN_TAG")) {
        logf("[mem-audit]   quant plan: %s; the committed bytes above are the ledger's answer, compare against the "
             "same run without --quant-plan\n", qp);
    }

    logf("[mem-audit] weights by class (MiB)     tensors     total     device     import       host       mmap        cpu      other\n");
    for (size_t c = 0; c < kNClass; ++c) {
        if (cls[c].bytes == 0) continue;
        const size_t cpu = cls[c].place[static_cast<size_t>(Place::Cpu)] +
                           cls[c].place[static_cast<size_t>(Place::CpuRepack)];
        logf("[mem-audit]   %-20s %8zu %9.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f\n",
             class_name(static_cast<WClass>(c)), cls[c].tensors, mib(cls[c].bytes),
             mib(cls[c].place[static_cast<size_t>(Place::Device)]),
             mib(cls[c].place[static_cast<size_t>(Place::Import)]),
             mib(cls[c].place[static_cast<size_t>(Place::VkHost)]),
             mib(cls[c].place[static_cast<size_t>(Place::Mapped)]),
             mib(cpu), mib(cls[c].place[static_cast<size_t>(Place::Other)]));
    }

    logf("[mem-audit] model: tensor bytes %.1f MiB, buffers %.1f MiB, delta %+.1f MiB\n",
         mib(tensor_total), mib(model_committed), mib(model_committed) - mib(tensor_total));
    for (const auto & entry : bufts) {
        if (entry.second.model == 0 && entry.second.context == 0 && entry.second.compute == 0) continue;
        logf("[mem-audit]   buft %-16s model %9.1f context %9.1f compute %9.1f MiB\n",
             entry.first.c_str(), mib(entry.second.model), mib(entry.second.context), mib(entry.second.compute));
    }

    logf("[mem-audit] kv: %.1f MiB in %zu buffer(s), %zu tensor(s), %.1f MiB requested; effective %s%s\n",
         mib(kv_committed), kv_buffers, kv_tensors, mib(kv_requested), kv,
         kv_committed == 0 ? " (not materialised until the first graph)" : "");
    if (!kv_type_groups.empty()) {
        std::string line;
        for (const auto & g : kv_type_groups) {
            if (!line.empty()) line += "; ";
            line += g;
        }
        logf("[mem-audit] kv types: %s\n", line.c_str());
    }
    if (!kv_layer_type_list.empty()) {
        // keep the lines short: a captured console wraps at about 120 columns, and a wrapped line is hard to read back
        for (size_t i = 0; i < kv_layer_type_list.size(); i += 8) {
            std::string line;
            for (size_t j = i; j < kv_layer_type_list.size() && j < i + 8; ++j) {
                if (!line.empty()) line += ' ';
                line += kv_layer_type_list[j];
            }
            logf("[mem-audit] kv per-layer types: %s\n", line.c_str());
        }
    }
    if (const char * mix = std::getenv("STRATA_VK_KV_MIX")) {
        logf("[mem-audit]   note: per-cache precision STRATA_VK_KV_MIX=%s (the effective types above)\n", mix);
    }
    if (std::strcmp(kv, "f16") == 0 && opt.kv != "f16") {
        logf("[mem-audit]   note: --kv %s, committed f16 (the engine refused the quantised cache; the engine log says why); "
             "set STRATA_VK_KV_NONFLASH_Q4=1 to run q4_0 without flash attention on hy_v4_flash\n", opt.kv.c_str());
    } else if (std::strcmp(kv, "q4_0") == 0 || std::strcmp(kv, "q5_0") == 0 ||
               std::strcmp(kv, "q5_1") == 0 || std::strcmp(kv, "q8_0") == 0) {
        logf("[mem-audit]   note: --kv %s committed %s (STRATA_VK_KV_NONFLASH_Q4; the tiled non-flash op reads it "
             "a block at a time)\n", opt.kv.c_str(), kv);
    }
    logf("[mem-audit] runtime: prealloc %.1f (x %.1f, y %.1f, split %.1f, add_rms %.1f), staging %.1f, params %.1f, "
         "hy4c-scales %.1f, repack %.1f MiB\n",
         mib(prealloc), mib(have_backend ? bi.prealloc_x_bytes : 0), mib(have_backend ? bi.prealloc_y_bytes : 0),
         mib(have_backend ? bi.prealloc_split_k_bytes : 0), mib(have_backend ? bi.prealloc_add_rms_bytes : 0),
         mib(staging), mib(param), mib(scales), mib(repack));
    logf("[mem-audit] import: arena %.1f MiB in %zu chunk(s), %.1f MiB bound in %zu range(s), %zu private import(s), "
         "total %.1f MiB\n",
         mib(import_arena), have_backend ? bi.import_arena_chunks : 0, mib(import_ranges),
         have_backend ? bi.import_ranges : 0, import_private, mib(import_committed));
    logf("[mem-audit] engram: on-disk table %.1f MiB (not resident), resident Engram tensors %.1f MiB; companion %s\n",
         mib(opt.disk_bytes), mib(cls[static_cast<size_t>(WClass::Engram)].bytes),
         opt.compat.empty() ? "none" : opt.compat.c_str());
    if (opt.moe_cache_mib > 0 && opt.expert_tiers > 1) {
        logf("[mem-audit]   note: --moe-cache-mib %zu requested; the tiered stack bypasses the cache (see the engine "
             "log), so it is not in context.other\n", opt.moe_cache_mib);
    }

    const auto row = [](const char * name, bool has_req, size_t req, size_t committed, size_t peak, const char * note) {
        if (has_req) {
            logf("[mem-audit]   %-20s %10.1f %10.1f %10.1f  %s\n", name, mib(req), mib(committed), mib(peak), note);
        } else {
            logf("[mem-audit]   %-20s %10s %10.1f %10.1f  %s\n", name, "-", mib(committed), mib(peak), note);
        }
    };
    logf("[mem-audit] memory (MiB)               requested  committed       peak  note\n");
    row("model.buffers", true, tensor_total, model_committed, g_peaks.model, "allocated buffers, all classes");
    row("kv", true, kv_requested, kv_committed, g_peaks.kv, "persistent cache");
    row("context.other", false, 0, context_other, g_peaks.context_other, "attention rotation, MoE cache if any");
    if (draft_ctx != nullptr) {
        row("draft.kv", true, draft_kv, draft_kv, g_peaks.draft_kv, "MTP head window");
        row("draft.other", false, 0, draft_other, g_peaks.draft_other, "draft context, attention rotation");
        row("draft.compute", false, 0, draft_compute, g_peaks.draft_compute, "draft scheduler buffers");
    }
    row("compute.sched", false, 0, compute_committed, g_peaks.compute, "scheduler compute buffers");
    row("runtime.prealloc", false, 0, prealloc, g_peaks.prealloc, "x/y/split_k/add_rms scratch");
    row("runtime.staging", false, 0, staging, g_peaks.staging, "sync staging");
    row("runtime.param", false, 0, param, g_peaks.param, "parameter block");
    row("runtime.hy4c-scales", false, 0, scales, g_peaks.scales, "device scale planes");
    row("runtime.repack", false, 0, repack, g_peaks.repack, "q2_0 -> q4_0 cache");
    row("import.arena", true, import_ranges, import_committed, g_peaks.import_arena, "chunks plus private imports");
    row("mmap", true, tensor_mapped, model_mapped, g_peaks.mapped, "file-backed, included in model.buffers");
    row("engram.on-disk", true, opt.disk_bytes, 0, 0, "on-disk table, not resident");
    row("companion", opt.bf16_bytes > 0, opt.bf16_bytes, 0, 0, opt.compat.empty() ? "none" : opt.compat.c_str());

    logf("[mem-audit] total: weights %.1f + kv %.1f + context %.1f + compute %.1f + runtime %.1f + draft %.1f = %.1f MiB "
         "(%.2f GiB)\n",
         mib(weights_committed + arena_slack), mib(kv_committed), mib(context_other), mib(compute_committed),
         mib(runtime_total), mib(draft_kv + draft_other + draft_compute), mib(total),
         static_cast<double>(total) / static_cast<double>(kMib) / 1024.0);
    logf("[mem-audit] process: rss %.1f MiB (peak %.1f), private %.1f MiB (peak %.1f)\n",
         mib(proc.rss), mib(proc.peak_rss), mib(proc.priv), mib(proc.peak_priv));
    if (have_backend) {
        logf("[mem-audit] vulkan: heap %.1f MiB, used %.1f MiB, budget %.1f MiB\n",
             mib(bi.heap_size), mib(bi.heap_used), mib(bi.heap_budget));
    } else {
        logf("[mem-audit] vulkan: n/a (no Vulkan memory audit proc address)\n");
    }

    logf("[mem-audit] caps (advisory; the driver/OS enforce memory, the engine does not refuse at these):\n");
    const auto cap_line = [](const char * name, bool applicable, size_t committed, size_t cap, const char * source) {
        if (!applicable) {
            logf("[mem-audit]   %-14s n/a (%s)\n", name, source);
            return;
        }
        const bool ok = committed <= cap;
        const double head = ok ? (static_cast<double>(cap) - static_cast<double>(committed)) / static_cast<double>(kMib)
                               : -(static_cast<double>(committed) - static_cast<double>(cap)) / static_cast<double>(kMib);
        logf("[mem-audit]   %-14s committed %9.1f <= cap %9.1f (%s) : %s headroom %+.1f MiB\n",
             name, mib(committed), mib(cap), source, ok ? "PASS" : "FAIL", head);
    };
    cap_line("dense-import", import_committed > 0, import_committed, kImportCeiling - kCapReserve,
             "import ceiling 3344 - 256 MiB");
    cap_line("dense+hot", have_backend && bi.heap_size > kCapReserve, dense_hot,
             have_backend && bi.heap_size > kCapReserve ? bi.heap_size - kCapReserve : 0, "VK heap - 256 MiB");
    cap_line("total", true, total, kTotalCap, "40.5 GiB");

    if (proc.priv > 0) {
        const size_t anon_ledger = model_committed >= model_mapped ? model_committed - model_mapped : 0;
        const size_t anon_total = anon_ledger + arena_slack + kv_committed + context_other + compute_committed +
                                  runtime_total;
        const long long private_delta = static_cast<long long>(proc.priv) - static_cast<long long>(anon_total);
        const long long rss_delta = static_cast<long long>(proc.rss) - static_cast<long long>(proc.priv);
        logf("[mem-audit] verify: anon ledger %.1f vs private %.1f -> private-anon %+.1f MiB (runtime/driver/allocator)\n",
             mib(anon_total), mib(proc.priv), static_cast<double>(private_delta) / static_cast<double>(kMib));
        logf("[mem-audit] verify: rss - private %+.1f MiB (positive: mapped pages resident; negative: driver/GPU "
             "commit not in the process working set)\n",
             static_cast<double>(rss_delta) / static_cast<double>(kMib));
    }
    if (have_backend && bi.heap_used > 0) {
        size_t vulkan_model = 0;
        size_t vulkan_context = 0;
        size_t vulkan_compute = 0;
        for (const auto & entry : bufts) {
            if (std::strncmp(entry.first.c_str(), "Vulkan", 6) != 0) continue;
            vulkan_model += entry.second.model;
            vulkan_context += entry.second.context;
            vulkan_compute += entry.second.compute;
        }
        const size_t device_ledger = vulkan_model + arena_slack + vulkan_context + vulkan_compute + prealloc + param +
                                     scales + repack;
        const long long heap_delta = static_cast<long long>(bi.heap_used) - static_cast<long long>(device_ledger);
        logf("[mem-audit] verify: vulkan heap used %.1f vs device ledger %.1f -> %+.1f MiB (driver overhead/import charging)\n",
             mib(bi.heap_used), mib(device_ledger), static_cast<double>(heap_delta) / static_cast<double>(kMib));
    }

    logf("[mem-audit] single-copy check (buffer bytes vs tensor bytes; delta is alignment/padding):\n");
    for (Place p : { Place::Device, Place::Import, Place::VkHost, Place::Mapped, Place::Cpu, Place::CpuRepack }) {
        const size_t buf = buft_model(bufts, p);
        const size_t ten = place_total[static_cast<size_t>(p)];
        if (buf == 0 && ten == 0) continue;
        logf("[mem-audit]   %-8s buffers %9.1f tensors %9.1f delta %+.1f MiB\n",
             place_name(p), mib(buf), mib(ten), mib(buf) - mib(ten));
    }
}

} // namespace strata
