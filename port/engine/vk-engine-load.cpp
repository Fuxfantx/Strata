// vk-engine-load.cpp - the load path: devices, the model, the context.
//
// Split from vk-engine.cpp so that the one decision that can strand a user - placing tensors on the NPU - is in one
// place with its fallback: a model that the NPU cannot take is loaded again without it.
#include "vk-engine.h"

#include "vk-companion.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX     // windows.h's min/max macros would break every std::min/std::max below
#endif
#include <windows.h>
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

namespace strata {

// ---------------------------------------------------------------------------------------------------------------
// The residency plan for a latent pack.
//
// A latent pack's weights live beside its skeleton, so the engine can say what it will keep resident before it loads
// anything.  The numbers are the same arithmetic `port/tools/edge0-pack.py --plan` prints, so the two can be compared
// line for line; they are formulas over the documented geometry, not measurements on this machine.

namespace {

constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr size_t kMib = 1024ull * 1024ull;

std::string read_text_file(const std::string & path) {
    std::string out;
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { return out; }
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { out.append(buf, n); }
    std::fclose(f);
    return out;
}

// the handful of numbers model.json carries, without pulling in a JSON library
long long json_int(const std::string & text, const char * key, long long fallback) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t at = text.find(pat);
    if (at == std::string::npos) { return fallback; }
    at = text.find(':', at);
    if (at == std::string::npos) { return fallback; }
    return std::strtoll(text.c_str() + at + 1, nullptr, 10);
}

size_t file_size_or_zero(const std::string & path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0 : (size_t) sz;
}

// A latent pack's weights are not inside the skeleton GGUF: the expert blobs live in experts.bin, the D/U pair in
// latent_dense_q8/q4.bin and the n-gram table in ple-fp8.gguf.  ModelFacts only knows the skeleton, so without this
// the memory budget sees a 5.6 GiB model and plans the wrong placement (the PLE table is not resident, but the experts
// and D/U are).  These are file sizes, not model claims; the loader checks the same files when it maps them.
void fill_latent_pack_facts(Options & opt) {
    if (opt.pack.empty()) {
        return;
    }
    const size_t experts = file_size_or_zero(opt.pack + "/experts.bin");
    size_t du = file_size_or_zero(opt.pack + "/latent_dense_q8.bin");
    if (du == 0) {
        du = file_size_or_zero(opt.pack + "/latent_dense_q4.bin");
    }
    const size_t ple = file_size_or_zero(opt.pack + "/ple-fp8.gguf");
    if (experts > 0) {
        opt.expert_bytes = experts;
    }
    if (du > 0) {
        opt.dense_bytes += du;
    }
    if (ple > 0) {
        opt.disk_bytes = ple;
    }
}

}  // namespace

void log_pack_plan(const Options & opt) {
    const std::string dir = opt.pack;
    const std::string meta = read_text_file(dir + "/model.json");
    if (meta.empty()) {
        logf("[strata-vk] pack %s has no model.json; the residency plan is not available\n", dir.c_str());
        return;
    }
    const long long layers  = json_int(meta, "layers", 48);
    const long long experts = json_int(meta, "experts", 512);
    const long long latent  = json_int(meta, "latent_dim", 0);

    // D/U: the format is the pack's own choice, and the q8 file is the larger one, so report the one that will be used
    const bool q4 = read_text_file(dir + "/latent_dense_q8.bin").empty();
    const std::string du_name = q4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin";
    const size_t du_bytes = file_size_or_zero(dir + "/" + du_name);

    // the expert blob size comes from the pack's own manifest header, or from the file size itself
    size_t blob = 1630720;
    const size_t experts_bytes = file_size_or_zero(dir + "/experts.bin");
    if (experts_bytes && layers && experts) { blob = experts_bytes / (size_t) (layers * experts); }

    const size_t skeleton = file_size_or_zero(dir + "/model-skeleton.gguf");
    const size_t ple      = file_size_or_zero(dir + "/ple-fp8.gguf");
    const size_t profile  = file_size_or_zero(dir + "/" + (opt.expert_profile.empty() ? "profile.bin"
                                                                                    : opt.expert_profile));

    // KV: only the full-attention layers keep a cache; a fourth of them for this family
    const long long n_full = (layers + 3) / 4;
    const long long n_lin  = layers - n_full;
    const double bits_per_value = (opt.kv == "q4_0" || opt.kv == "q4_1") ? 18.0 / 32.0
                                 : (opt.kv == "q8_0" ? 34.0 / 32.0 : 2.0);
    const double kv = (double) n_full * 2 * 256 * (double) opt.n_ctx * 2.0 * bits_per_value;
    const double rec = (double) n_lin * (128.0 * 48.0 * 4.0 + 4.0 * 6144.0 * 4.0);
    const double compute = 3.0 * 1024 * 1024 * 1024;   // documented reserve, the same constant the tool uses
    const double fixed = (double) skeleton + (double) du_bytes + kv + rec + compute;
    const double budget = 36.0 * 1024 * 1024 * 1024;   // the knob's default ceiling for the whole engine
    const double left = budget - fixed;
    const long long total_blobs = layers * experts;
    const long long fit = blob ? (long long) (left > 0 ? left / (double) blob : 0) : 0;
    const long long fit_blobs = fit < total_blobs ? fit : total_blobs;
    const long long per_layer = layers ? fit_blobs / layers : 0;

    logf("[strata-vk] pack plan for %s (formulas, not measurements):\n", dir.c_str());
    logf("  skeleton %.2f GiB, D/U %s %.2f GiB, KV %lld layers q=%s %.2f GiB, recurrent %.3f GiB, compute %.2f GiB\n",
         (double) skeleton / 1073741824.0, q4 ? "q4" : "q8", (double) du_bytes / 1073741824.0, n_full, opt.kv.c_str(),
         kv / 1073741824.0, rec / 1073741824.0, compute / 1073741824.0);
    logf("  PLE %.2f GiB (%s, mapped and read by row), profile %zu bytes, latent width %lld\n",
         (double) ple / 1073741824.0, opt.ple_io.c_str(), (size_t) profile, latent);
    logf("  budget %.2f GiB, fixed %.2f GiB -> experts %.2f GiB: %lld of %lld blobs resident (%.1f%%),"
         " about %lld of %lld per layer\n",
         36.0, fixed / 1073741824.0, (left > 0 ? left : 0.0) / 1073741824.0, fit_blobs, total_blobs,
         total_blobs ? 100.0 * (double) fit_blobs / (double) total_blobs : 0.0, per_layer, experts);
    if (opt.expert_cache_mib) {
        logf("  --expert-cache %zu MiB caps the expert set\n", opt.expert_cache_mib);
    }
    if (opt.pool_workers) {
        logf("  accepted from the pack template, not used yet: pcie-frac %.2f, pool-workers %d\n",
             opt.pcie_frac, opt.pool_workers);
    }
}

// set when --dry-run printed the policy, so a null model is a success and not a load failure
bool dry_run_finished = false;

// The companion's name: the pack's own file name with `.f16companion.gguf` instead of `.gguf`.  It sits beside the
// pack by default, where its name makes the pairing obvious and it can never be mistaken for a model (the shard scan
// looks for `-00001-of-NNNNN`); STRATA_VK_COMPANION_DIR puts it somewhere else, which a read-only model directory
// needs.  The name is derived from the pack's, so two different packs with the same file name would share one cache
// entry - deleting the file is always safe, it is only an optimisation.
static std::string f16_companion_path(const std::string & model) {
    const size_t slash = model.find_last_of("/\\");
    const std::string dir  = slash == std::string::npos ? std::string(".") : model.substr(0, slash);
    const std::string file = slash == std::string::npos ? model : model.substr(slash + 1);
    const size_t dot = file.rfind(".gguf");
    const std::string stem = dot == std::string::npos ? file : file.substr(0, dot);
    std::filesystem::path where(dir);
    if (const char * env = std::getenv("STRATA_VK_COMPANION_DIR"); env != nullptr && env[0] != '\0') {
        where = env;
        std::error_code ec;
        std::filesystem::create_directories(where, ec);
    }
    where /= stem + ".f16companion.gguf";
    return where.string();
}

// The engine publishes the choices that depend on free memory at load time to the backend libraries through the
// environment.  A value the user set always wins, so this only fills in a default.
static void set_env_default(const char * name, const char * value) {
    if (std::getenv(name) != nullptr) return;
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// STRATA_VK_ROW_SPLIT=<cpu share> cuts a slice of rows out of the dense weights that dominate a decode step, so that
// the CPU can compute that slice while the GPU computes the rest of the same matmul (PERFORMANCE.md 5.5.17): the
// companion writer emits `<name>_low` with the tail rows, the loader creates those tensors, and
// llm_graph_context::build_lora_mm multiplies with both halves and concatenates.  The result is exact - the rows are
// only distributed, not re-quantised - and the share is what decides where the split runs.
// STRATA_VK_ROW_SPLIT_TENSORS overrides which tensors are sliced (comma separated name substrings).
static const std::vector<CompanionSlice> & row_split_slices(const std::string & model_path) {
    static const std::vector<CompanionSlice> slices = [] (const std::string & path) {
        std::vector<CompanionSlice> out;
        const char * rs = std::getenv("STRATA_VK_ROW_SPLIT");
        const char * es_env = std::getenv("STRATA_VK_EXPERT_SPLIT");
        if (rs == nullptr && es_env == nullptr) return out;
        const double cpu_share = rs != nullptr ? std::strtod(rs, nullptr) : 0.0;
        if (!(cpu_share > 0.0) && es_env == nullptr) return out;

        std::vector<std::string> pats;
        if (const char * env = std::getenv("STRATA_VK_ROW_SPLIT_TENSORS")) {
            const std::string all(env);
            size_t p = 0;
            while (p <= all.size()) {
                size_t q = all.find(',', p);
                if (q == std::string::npos) q = all.size();
                if (q > p) pats.push_back(all.substr(p, q - p));
                p = q + 1;
            }
        } else {
            // the dense weights of one decode step, largest first
            for (const char * d : { "attn_qkv.weight", "attn_q.weight", "attn_gate.weight", "ssm_out.weight",
                                    "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                    "ffn_down_shexp.weight", "output.weight" }) {
                pats.push_back(d);
            }
        }

        size_t hit = 0;
        for (const CompanionTensorInfo & t : companion_tensor_list(path)) {
            if (!(cpu_share > 0.0) || t.ne1 < 2 || t.ne2 != 1 || t.ne3 != 1) continue;
            bool want = false;
            for (const std::string & p : pats) {
                if (t.name.find(p) != std::string::npos) { want = true; break; }
            }
            if (!want) continue;
            int64_t keep = (int64_t) std::llround((double) t.ne1 * (1.0 - cpu_share));
            keep = std::max<int64_t>(1, std::min<int64_t>(t.ne1 - 1, keep));
            out.push_back({ t.name, t.name + "_low", 1, keep });
            ++hit;
        }

        // STRATA_VK_EXPERT_SPLIT=<cpu share> slices the expert stacks along the expert dimension instead of by row.
        // The graph turns an id outside its half into -1 (which mul_mat_id zeroes), so the two products add up.
        if (es_env != nullptr) {
            const double expert_share = std::strtod(es_env, nullptr);
            if (expert_share > 0.0) {
                size_t ehit = 0;
                for (const CompanionTensorInfo & t : companion_tensor_list(path)) {
                    if (t.ne2 < 2 || t.ne3 != 1) continue;
                    if (t.name.find("_exps.weight") == std::string::npos &&
                        t.name.find("_exps.weight") == std::string::npos) {
                        if (t.name.find("exps") == std::string::npos) continue;
                    }
                    int64_t keep = (int64_t) std::llround((double) t.ne2 * (1.0 - expert_share));
                    keep = std::max<int64_t>(1, std::min<int64_t>(t.ne2 - 1, keep));
                    out.push_back({ t.name, t.name + "_low", 2, keep });
                    ++ehit;
                }
                logf("[strata-vk] expert split: %zu stack(s) sliced, %.0f%% of each stack's experts on the CPU\n",
                     ehit, expert_share * 100.0);
            }
        }

        if (cpu_share > 0.0) {
            logf("[strata-vk] row split: %zu tensor(s) sliced, %.0f%% of each tensor's rows on the CPU\n",
                 hit, cpu_share * 100.0);
        }
        return out;
    }(model_path);
    return slices;
}



// A value the user set may be overridden by an explicit plan: the plan is the statement of intent for this run.
static void set_env_force(const char * name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// The base name without its .gguf suffix, for the artifacts a plan derives from the pack.
static std::string pack_stem_of(const std::string & model) {
    const size_t slash = model.find_last_of("/\\");
    std::string file = slash == std::string::npos ? model : model.substr(slash + 1);
    const size_t dash = file.find("-of-");
    if (dash != std::string::npos && dash > 6) {
        file.resize(dash - 6);   // the shard number is not part of the pack's identity
    }
    const size_t dot = file.rfind(".gguf");
    if (dot != std::string::npos) file.resize(dot);
    return file;
}

// Where a plan writes its derived files: STRATA_VK_QUANT_PLAN_DIR, else the companion directory, else beside the pack.
// `create` is false for a dry run, which must not write (not even the directory).
static std::string quant_artifact_dir(const std::string & model, bool create) {
    std::string dir;
    bool explicit_dir = false;
    if (const char * e = std::getenv("STRATA_VK_QUANT_PLAN_DIR"); e != nullptr && e[0] != '\0') {
        dir = e;
        explicit_dir = true;
    } else if (const char * e = std::getenv("STRATA_VK_COMPANION_DIR"); e != nullptr && e[0] != '\0') {
        dir = e;
        explicit_dir = true;
    } else {
        const size_t slash = model.find_last_of("/\\");
        dir = slash == std::string::npos ? std::string(".") : model.substr(0, slash);
    }
    if (!create) {
        return dir;
    }
    const std::string requested = dir;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    // A pack directory can be readable but not writable for this process (the model itself is only mapped).  Do not
    // fail the whole load for a derived cache: fall back to the repository's build tree (handy for inspection) and then
    // to the per-user temp tree, unless the caller named a directory.  The temp tree is what still works when the pack
    // is on a read-only share and the process was started from a directory it may not write, e.g. a shortcut whose
    // working directory is the pack itself.
    const std::filesystem::path probe = std::filesystem::path(dir) / ".strata-quant-write-test";
    bool writable = false;
    {
        std::ofstream f(probe, std::ios::binary);
        f.put('x');
        writable = f.good();
    }
    std::error_code rm_ec;
    std::filesystem::remove(probe, rm_ec);
    if (!writable && !explicit_dir) {
        std::filesystem::path fallback;
        std::error_code cec;
        const std::filesystem::path cwd = std::filesystem::current_path(cec);
        if (!cec) {
            fallback = cwd / "build" / "quant-plan";
        }
        for (int attempt = 0; attempt < 2 && !writable; ++attempt) {
            if (attempt == 1) {
                std::error_code tec;
                const std::filesystem::path temp = std::filesystem::temp_directory_path(tec);
                if (tec) {
                    break;
                }
                fallback = temp / "strata-quant-plan";
            }
            if (fallback.empty()) {
                continue;   // no valid working directory: go straight to the temp tree
            }
            std::error_code fec;
            std::filesystem::create_directories(fallback, fec);
            if (fec) {
                continue;   // cannot be created, or a file where the directory should be: try the next one
            }
            const std::filesystem::path probe2 = fallback / ".strata-quant-write-test";
            { std::ofstream f(probe2, std::ios::binary); f.put('x'); writable = f.good(); }
            std::filesystem::remove(probe2, rm_ec);
            if (writable) {
                dir = fallback.string();
                logf("[strata-vk] quant plan: %s is not writable; using %s for derived files "
                     "(set STRATA_VK_QUANT_PLAN_DIR to choose another)\n", requested.c_str(), dir.c_str());
            }
        }
        if (!writable) {
            // The companion write that follows will fail; say which directories were tried so the refusal is readable.
            logf("[strata-vk] quant plan: no writable directory for the derived files (%s, the build tree and the temp "
                 "directory all failed); a promoted-tensor companion cannot be built\n", requested.c_str());
        }
    }
    return dir;
}

bool Engine::prepare_quant_plan(const Options & opt) {
    std::string path = opt.quant_plan;
    if (path.empty()) path = opt.expert_order;
    if (!opt.quant_plan.empty() && !opt.expert_order.empty()) {
        logf("[strata-vk] --quant-plan and --expert-order are the same document; pass one of them (%s, %s)\n",
             opt.quant_plan.c_str(), opt.expert_order.c_str());
        return false;
    }
    if (path.empty()) {
        if (const char * e = std::getenv("STRATA_VK_QUANT_PLAN"); e != nullptr && e[0] != '\0') path = e;
    }
    if (path.empty()) return true;   // no plan: every path is the one it was

    std::string err;
    if (!load_quant_plan(path, quant_plan_, err)) {
        logf("[strata-vk] --quant-plan: %s\n", err.c_str());
        return false;
    }
    if (!resolve_quant_plan(quant_plan_, opt.model, quant_plan_res_, err)) {
        logf("[strata-vk] --quant-plan: %s\n", err.c_str());
        return false;
    }

    std::error_code sz_ec;
    const size_t pack_bytes = (size_t) std::filesystem::file_size(opt.model, sz_ec);
    const std::string hash = quant_plan_hash(quant_plan_.text, sz_ec ? 0 : pack_bytes);
    const std::string dir  = quant_artifact_dir(opt.model, !opt.dry_run);
    const std::string stem = pack_stem_of(opt.model);
    const std::string base = dir + "/" + stem + ".quantplan-" + hash;

    // 1. The promoted tensors: a real companion GGUF, because the effective type has to exist before llama.cpp picks
    //    a buffer for it.  This is the loader's existing multi-file path, the same one --compat and the BF16 -> F16
    //    pass use, so the companion's tensor replaces the pack's of the same name type included.
    std::vector<CompanionPick> picks;
    picks.reserve(quant_plan_res_.promotes.size());
    for (const QuantTensorMatch & m : quant_plan_res_.promotes) {
        picks.push_back({ m.name, m.to });
    }
    if (!picks.empty()) {
        if (!opt.compat.empty()) {
            logf("[strata-vk] --quant-plan: the plan promotes %zu tensor(s), so it builds its own companion; pass the "
                 "promotions through the plan instead of --compat %s\n", picks.size(), opt.compat.c_str());
            return false;
        }
        if (!row_split_slices(opt.model).empty()) {
            logf("[strata-vk] --quant-plan: STRATA_VK_ROW_SPLIT is set, but the plan's companion is the load's one "
                 "extra file; the row split's `_low` siblings are not in it, so the split is inactive for this run\n");
        }
        if (opt.bf16_bytes > 0) {
            logf("[strata-vk] --quant-plan: the plan's companion is the load's one extra file, so the automatic BF16 -> "
                 "F16 pass is skipped; add a `type: f16` rule for those tensors if the prefill matters\n");
        }
        const std::string comp = base + ".gguf";
        const auto companion_has_all = [&]() {
            const std::vector<CompanionTensorInfo> have = companion_tensor_list(comp);
            if (have.size() != picks.size()) return false;
            for (const CompanionPick & pick : picks) {
                bool found = false;
                for (const CompanionTensorInfo & t : have) {
                    if (t.name == pick.name) { found = true; break; }
                }
                if (!found) return false;
            }
            return true;
        };
        bool reuse = false;
        if (std::filesystem::exists(comp, sz_ec) && companion_matches(comp, opt.model)) {
            reuse = companion_has_all();
            if (!reuse) {
                logf("[strata-vk] --quant-plan: companion %s is stale for this plan; rebuilding it\n", comp.c_str());
            }
        }
        if (opt.dry_run) {
            logf("[strata-vk] --quant-plan: dry run, so the companion %s (%zu tensor(s)) is not written\n",
                 comp.c_str(), picks.size());
        } else {
            if (!reuse) {
                const Clock::time_point tc = Clock::now();
                std::string why;
                if (!write_companion(opt.model, comp, picks, why)) {
                    logf("[strata-vk] --quant-plan: cannot build the promoted-tensor companion: %s\n", why.c_str());
                    return false;
                }
                if (!companion_has_all()) {
                    logf("[strata-vk] --quant-plan: companion %s does not carry every promoted tensor; the load is "
                         "refused rather than running a different plan than the one logged\n", comp.c_str());
                    return false;
                }
                logf("[strata-vk] --quant-plan: wrote %s (%zu tensor(s), %+.1f MiB described, %.1f s)\n", comp.c_str(),
                     picks.size(), ((double) quant_plan_res_.bytes_after - (double) quant_plan_res_.bytes_before) / 1048576.0,
                     ms_since(tc) / 1000.0);
            } else {
                logf("[strata-vk] --quant-plan: reusing %s (%zu tensor(s))\n", comp.c_str(), picks.size());
            }
            quant_plan_companion_ = comp;
        }
    }

    // 2. The codebook/layout decisions the loader reads.  A codebook is per type (the kernel has one table per type),
    //    which resolve_quant_plan() has already reduced from the rules.  One file carries every affine line: the
    //    loader's STRATA_HY4C_AFFINE format is one `csq4 a s` / `csq8 a s` line per type.
    std::string affine_text;
    for (const auto & cb : quant_plan_res_.codebook) {
        if (cb.second != "affine") continue;
        if (affine_text.empty()) affine_text = "# STRATA_HY4C_AFFINE from " + quant_plan_.source + " (--quant-plan " + hash + ")\n";
        for (const auto & a : quant_plan_res_.affine) {
            if (a.first != cb.first) continue;
            char line[160];
            std::snprintf(line, sizeof(line), "%s %.9g %.9g\n", a.first.c_str(), a.second[0], a.second[1]);
            affine_text += line;
        }
    }
    if (!affine_text.empty()) {
        const std::string affine_path = base + ".affine.txt";
        if (!opt.dry_run) {
            FILE * f = std::fopen(affine_path.c_str(), "wb");
            if (f == nullptr) {
                logf("[strata-vk] --quant-plan: cannot write %s\n", affine_path.c_str());
                return false;
            }
            // The loader reads this file as the codebook the kernels use, so half of it is worse than none: a torn
            // write would install a codebook that differs from the one the plan logged.  Check both the write and the
            // close (a buffered write can fail at the flush) and remove the file before refusing.
            const bool wrote  = std::fwrite(affine_text.data(), 1, affine_text.size(), f) == affine_text.size();
            const bool closed = std::fclose(f) == 0;
            if (!wrote || !closed) {
                logf("[strata-vk] --quant-plan: cannot write %s; the plan is refused rather than loading a truncated "
                     "codebook\n", affine_path.c_str());
                std::remove(affine_path.c_str());
                return false;
            }
            const char * prior = std::getenv("STRATA_HY4C_AFFINE");
            if (prior != nullptr && prior[0] != '\0') {
                logf("[strata-vk] --quant-plan: the plan's affine codebook replaces STRATA_HY4C_AFFINE=%s\n", prior);
            }
            set_env_force("STRATA_HY4C_AFFINE", affine_path);
            logf("[strata-vk] --quant-plan: affine codebook installed from %s\n", affine_path.c_str());
        }
    }
    if (!quant_plan_res_.layout.empty() && !opt.dry_run) {
        set_env_force("STRATA_VK_HY4C_LAYOUT", quant_plan_res_.layout);
    }

    // 3. The resolved record: every decision the plan made on this pack, as one sidecar.  When the plan also carries
    //    an expert section the file is published as STRATA_VK_EXPERT_PLAN and hy4flash.cpp applies those lines; the
    //    rest is the run record the report quotes.
    {
        const std::string sidecar = base + ".resolved.txt";
        if (opt.dry_run) {
            logf("[strata-vk] --quant-plan: dry run, so the resolved record %s is not written (%d expert layer(s))\n",
                 sidecar.c_str(), quant_plan_res_.expert_layers);
        } else {
            if (!write_quant_plan_sidecar(sidecar, quant_plan_, quant_plan_res_, err)) {
                logf("[strata-vk] --quant-plan: %s\n", err.c_str());
                return false;
            }
            if (!quant_plan_.experts.empty()) {
                set_env_force("STRATA_VK_EXPERT_PLAN", sidecar);
                logf("[strata-vk] --quant-plan: expert remap for %d layer(s) in %s\n", quant_plan_res_.expert_layers,
                     sidecar.c_str());
            }
            logf("[strata-vk] --quant-plan: resolved record %s\n", sidecar.c_str());
        }
    }

    // 4. The ledger's marker.  The committed bytes are the H3 ledger's; this is what it should be compared against.
    {
        char tag[320];
        std::snprintf(tag, sizeof(tag), "%s: %zu rule(s), %d promoted, model bytes %+.2f GiB described",
                      path.c_str(), quant_plan_.rules.size(), quant_plan_res_.promoted,
                      ((double) quant_plan_res_.bytes_after - (double) quant_plan_res_.bytes_before) / 1073741824.0);
        set_env_force("STRATA_VK_QUANT_PLAN_TAG", tag);
    }

    log_quant_plan(quant_plan_, quant_plan_res_);
    return true;
}

// STRATA_VK_EVAL=<substring> dumps a checksum per graph node whose name matches, which is how the Vulkan and the CPU
// paths are compared node by node (the qwen4exp defect was found this way).
//
// STRATA_VK_ROUTER_TRACE=<path> is the H9 instrument: it writes the fused router's selected ids (ffn_moe_topk-<layer>)
// to a binary file and nothing else.  It reads tensors back exactly like the eval path does, so it is off unless the
// variable names a file; the default path stays byte-identical.  The record format is
//     "H9RT" u32 version     (one 8-byte header)
//     u32 layer, u32 top_k, u32 n_tokens, i32 ids[top_k * n_tokens]     (repeating)
// in native byte order.  A trace run is not a timing run: an observed node becomes its own scheduler split (see
// ggml_backend_sched_compute_splits), so the TOPK_MOE fusion is off where the trace observes.  The ids are the
// router's top-k either way, and the analysis tool compares that with a tier table offline.
namespace {
struct EvalDumpState {
    std::string filter;
    FILE *      trace = nullptr;   // STRATA_VK_ROUTER_TRACE: ffn_moe_topk ids, read-only
    std::string trace_path;        // for the one line a failed write prints
    bool        trace_failed = false;   // a short write was already reported; skip the rest of the capture
};
} // namespace


static bool eval_dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (EvalDumpState *) user_data;
    // "*" is for STRATA_VK_EVAL_GRAPH alone: walk every node to print the graph, read nothing back.  A readback per
    // node is what made the full dump expensive (one submit and drain each), and the structure does not need it.
    const bool graph_only = st->filter == "*";
    if (ask) {
        // Only a matching node needs its own submit and synchronisation; answering true for every node turned one decode graph
        // into 2824 submits with a device drain each, which cost more than the dump was worth.
        return st->filter.empty() || graph_only || std::strstr(t->name, st->filter.c_str()) != nullptr;
    }
    if (!graph_only && !st->filter.empty() && std::strstr(t->name, st->filter.c_str()) == nullptr) {
        return true;   // false would make the scheduler abort the rest of the split
    }
    // A capture that already failed to write stays quiet: the H9RT file is this run's output, and falling through to
    // the checksum dump would print a line per router node without making the trace usable again.
    if (st->trace_failed) {
        return true;
    }
    // The H9 capture: one record per observed router node, the ids exactly as the graph computed them.  Parsing the
    // layer out of the callback's name (`ffn_moe_topk-<il>`) is what lets the tool attribute a selection to a block.
    if (st->trace != nullptr && t->type == GGML_TYPE_I32 &&
        std::strncmp(t->name, "ffn_moe_topk", 12) == 0) {
        const char * dash = std::strrchr(t->name, '-');
        char * end = nullptr;
        const unsigned long parsed = dash != nullptr ? std::strtoul(dash + 1, &end, 10) : 0;
        const uint32_t layer = dash != nullptr && end != dash + 1 ? (uint32_t) parsed : 0xffffffffu;
        const uint32_t rec[3] = { layer, (uint32_t) t->ne[0], (uint32_t) t->ne[1] };
        const size_t n = (size_t) ggml_nelements(t);
        std::vector<int32_t> ids(n);
        ggml_backend_tensor_get(t, ids.data(), 0, n * sizeof(int32_t));
        // A record is the header and the ids or nothing: a short write leaves the file unparsable from here on, so
        // stop the capture instead of appending more records after a torn one.
        if (std::fwrite(rec, sizeof(uint32_t), 3, st->trace) != 3 ||
            std::fwrite(ids.data(), sizeof(int32_t), n, st->trace) != n) {
            std::fprintf(stderr, "[trace] %s: short write to %s after %zu id(s); the H9RT capture stops here and the "
                         "file is incomplete\n", t->name, st->trace_path.c_str(), n);
            std::fclose(st->trace);
            st->trace = nullptr;
            st->trace_failed = true;
            return true;
        }
        std::fflush(st->trace);
        return true;
    }
    if (!graph_only) {
        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        double sum = 0.0, abs_sum = 0.0;
        long long n_finite = 0, n_pinf = 0, n_ninf = 0, n_nan = 0;
        if (t->type == GGML_TYPE_F32) {
            const float * f = (const float *) raw.data();
            const size_t n = nbytes / sizeof(float);
            for (size_t i = 0; i < n; ++i) {
                const float v = f[i];
                // Classify before accumulating: a masked tensor is legitimately full of -inf, so summing absolute values
                // reports infinity whether or not anything is wrong.  The counts say which case it is.
                if (v != v) {
                    n_nan++;
                    continue;
                }
                if (v == INFINITY) {
                    n_pinf++;
                    continue;
                }
                if (v == -INFINITY) {
                    n_ninf++;
                    continue;
                }
                n_finite++;
                sum += v;
                abs_sum += v < 0 ? -v : v;
            }
        } else {
            for (size_t i = 0; i < nbytes; ++i) sum += raw[i];
            abs_sum = sum;
            n_finite = (long long) nbytes;
        }
        fprintf(stderr, "[eval] %-10s %-12s n=%lld abs=%.9g finite=%lld +inf=%lld -inf=%lld nan=%lld\n",
                t->name, ggml_op_name(t->op), (long long) ggml_nelements(t), abs_sum,
                n_finite, n_pinf, n_ninf, n_nan);
        if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr) {
            const ggml_tensor * s0 = t->src[0];
            fprintf(stderr, "[evsrc] %-10s wtype=%s k=%lld buf=%s\n", t->name, ggml_type_name(s0->type),
                    (long long) s0->ne[0], s0->buffer != nullptr ? ggml_backend_buffer_name(s0->buffer) : "-");
        }
    }
    // STRATA_VK_EVAL_GRAPH=1: the node and its sources, as ops and names.  The fusion rules in the backend are all
    // about adjacency (a MUL_MAT followed by an ADD, a unary followed by a MUL), and this is what says whether the
    // graph a model actually builds has those adjacencies - asking the fusion code instead only reports the ones that
    // were rejected, not the ones that never met.
    static const bool dump_graph = std::getenv("STRATA_VK_EVAL_GRAPH") != nullptr;
    if (dump_graph) {
        fprintf(stderr, "[node] %-10s %-14s [%lld,%lld,%lld,%lld] src:", t->name, ggml_op_name(t->op),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        for (int s = 0; s < GGML_MAX_SRC && t->src[s] != nullptr; ++s) {
            fprintf(stderr, " %s(%s", t->src[s]->name, ggml_op_name(t->src[s]->op));
            if (t->src[s]->op == GGML_OP_MUL_MAT || t->src[s]->op == GGML_OP_MUL_MAT_ID) {
                const ggml_tensor * w = t->src[s]->src[0];
                fprintf(stderr, ",%s", w != nullptr ? ggml_type_name(w->type) : "-");
            }
            fprintf(stderr, ")");
        }
        fprintf(stderr, "\n");
    }
    fflush(stderr);
    return true;
}


namespace {

enum llama_lazy_mode lazy_mode(Tri t) {
    switch (t) {
        case Tri::Off: return LLAMA_LAZY_MODE_OFF;
        case Tri::On:  return LLAMA_LAZY_MODE_ON;
        default:       return LLAMA_LAZY_MODE_AUTO;
    }
}

enum llama_flash_attn_type flash_attn(Tri t) {
    switch (t) {
        case Tri::Off: return LLAMA_FLASH_ATTN_TYPE_DISABLED;
        case Tri::On:  return LLAMA_FLASH_ATTN_TYPE_ENABLED;
        default:       return LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
}

void read_arch(const llama_model * model, std::string & out) {
    char buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 && buf[0] != '\0') {
        out = buf;
        return;
    }
    char desc[256] = {};
    llama_model_desc(model, desc, sizeof(desc));
    out = desc[0] != '\0' ? desc : "unknown";
}

// The KV bytes this context will commit, estimated from the model header before the model loads.  The tier placement
// needs the number at that point because the buffer overrides are fixed before llama.cpp loads the model and allocates
// the cache.  It is the same full-attention upper bound the automatic expert cache reserves (2 x K/V x every layer x
// heads x head dim), with the element size of the requested cache: the engine has no per-layer cache geometry before
// load, and an upper bound is the safe side of a memory decision.  Returns 0 when the header did not carry the dims.
size_t kv_cache_estimate_bytes(const Options & opt) {
    if (opt.n_layer <= 0 || opt.kv_heads <= 0 || opt.kv_head_dim <= 0 || opt.n_ctx <= 0) return 0;
    const double kv_elem = opt.kv == "f16" ? 2.0 : (opt.kv == "q8_0" ? 1.0625 : 0.5625);
    // A latent (MLA) pack keeps one plane per token per layer: the latent carries both K and V, and key_length already
    // spans the latent plus its rope part.  Doubling it, which a conventional cache needs, overstates this budget by
    // the whole cache -- at 262144 tokens that is gibibytes, and it moved the tier ladder down a rung on its own.
    const double planes = opt.kv_lora_rank > 0 ? 1.0 : 2.0;
    const double bytes   = planes * (double) opt.n_layer * (double) opt.n_ctx * (double) opt.kv_heads *
                           (double) opt.kv_head_dim * kv_elem;
    return (size_t) bytes;
}

} // namespace

// Exactly one graphics backend is named to llama.cpp.  `tensor_buft_overrides` can only place a tensor in a buffer type
// a scheduler backend owns, and the NPU must not be given *layers*: llama.cpp treats a device that reports 0/0 memory as
// "use host memory instead" and hands it half the model.  Naming only the chosen graphics device, with an explicit
// tensor_split of 0 for the NPU, is the documented way to say "no layers here".
//
// `--npu split` is the exception, and it is deliberate: there the HTP *is* a layer-split target, listed last so it takes
// the highest-numbered blocks plus the output head.  That keeps the whole crossing count at one per token (the HTP hands
// finished logits to the host) instead of the one-per-layer that the tensor placements pay and lose on.
std::vector<ggml_backend_dev_t> Engine::plan_devices(const Options & opt, const NpuPlan & npu) {
    backend_ = resolve_backend(opt.gpu);
    std::vector<ggml_backend_dev_t> devices = gpu_devices(npu, backend_);
    if (backend_ != GpuBackend::CPU && devices.empty()) {
        logf("[strata-vk] no %s device is registered in this build; falling back to the CPU\n",
             gpu_backend_name(backend_));
        backend_ = GpuBackend::CPU;
        devices = gpu_devices(npu, backend_);
    }
    split_.clear();
    if (npu.split() && backend_ != GpuBackend::CPU) {
        // llama.cpp divides n_layer+1 units (the blocks plus the output layer) by the cumulative split, and rounds each
        // unit to the device whose slot it lands in.  Weighting the HTP by the unit count it should own puts exactly
        // `layers` blocks and the head there.
        const int units = npu.n_layer > 0 ? npu.n_layer + 1 : npu.layers + 1;
        const int want  = std::min(npu.layers + 1, units);
        devices.push_back(npu.dev);
        split_.assign(devices.size(), 0.0f);
        for (size_t i = 0; i + 1 < split_.size(); ++i) split_[i] = (float) (units - want) / (float) units;
        split_.back() = (float) want / (float) units;
        logf("[strata-vk] NPU split: %d of %d units (last %d blocks + head) on %s, the rest on %s\n",
             want, units, npu.layers, ggml_backend_dev_name(npu.dev), ggml_backend_dev_name(devices.front()));
    } else if (!opt.tensor_split.empty() && backend_ != GpuBackend::CPU) {
        // A tensor split names the devices it shares the model between.  With one graphics device in this build the
        // second share is the CPU, which is the same device list `--split-cpu` builds; the shares themselves then
        // decide the geometry together with `--split-mode`.
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != nullptr) {
            devices.push_back(cpu);
            split_.assign(opt.tensor_split.begin(), opt.tensor_split.end());
            if (split_.size() < devices.size()) split_.resize(devices.size(), 0.0f);
            logf("[strata-vk] tensor split: %zu device(s), shares", split_.size());
            for (float f : split_) logf(" %.2f", (double) f);
            logf("\n");
        } else {
            logf("[strata-vk] --tensor-split: no CPU backend to share with\n");
        }
    } else if (opt.split_cpu > 0.0f && backend_ != GpuBackend::CPU) {
        // A layer split with the CPU backend: the scheduler then owns the activations crossing the boundary. Moving tensors with
        // buft_overrides instead leaves the CPU reading Vulkan buffers (Assertion !isnan(x) in ggml-cpu) - HYBRID.md.
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != nullptr) {
            const float share = std::max(0.0f, std::min(1.0f, opt.split_cpu));
            devices.push_back(cpu);
            split_.assign(devices.size(), 0.0f);
            for (size_t i = 0; i + 1 < split_.size(); ++i) split_[i] = 1.0f - share;
            split_.back() = share;
            logf("[strata-vk] layer split: %.0f%% of the blocks on the CPU backend\n", share * 100.0f);
        } else {
            logf("[strata-vk] --split-cpu: no CPU backend registered\n");
        }
    } else if (npu.active()) {
        devices.insert(devices.begin(), npu.dev);
        split_.assign(devices.size(), 0.0f);
        for (size_t i = 1; i < split_.size(); ++i) split_[i] = 1.0f / (float) (split_.size() - 1);
    }
    devices.push_back(nullptr);   // null-terminated, as llama_model_params::devices wants
    return devices;
}

llama_model * Engine::load_model(const Options & opt_in, const NpuPlan & npu) {
    Options opt_eff = opt_in;
    fill_latent_pack_facts(opt_eff);
    const Options & opt = opt_eff;
    devices_ = plan_devices(opt, npu);


    // Two numbers decide the placements below and the load mode: the bytes in the pack, and the RAM free right now.
    size_t ram_total = 0;
    size_t ram_free  = 0;
#ifdef _WIN32
    {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            ram_total = (size_t) ms.ullTotalPhys;
            ram_free  = (size_t) ms.ullAvailPhys;
        }
    }
#endif
    // What this process may plan with.  A declared budget wins; otherwise it is total - used - reserve, where "used"
    // is what everything else already holds and the reserve is the part this process leaves for them to grow into.
    // A planner that spends the last free byte is a planner that thrashes, which is why the reserve defaults to 2 GiB
    // rather than 0.
    engine_set_ram_budget(opt.ram_budget_mib, opt.ram_reserve_mib);
    const size_t proc_used   = engine_process_ram_bytes();
    const size_t ram_reserve = opt.ram_reserve_mib * 1024ull * 1024ull;
    // `used` below is everything that is not this process: free RAM excludes the pages this process already owns,
    // and the budget is a cap on the whole process, so the process's own pages have to be added back.
    const size_t ram_other   = ram_total > ram_free + proc_used ? ram_total - ram_free - proc_used : 0;
    size_t ram_avail = 0;
    bool   budget_starved = false;   // free memory is below the reserve: stream everything
    if (opt.ram_budget_mib > 0) {
        // An explicit budget is a cap on the whole process and is never re-derived.  Subtract what the process already
        // holds: planning the whole cap again would exceed it by exactly this process's runtime footprint.
        const size_t total_budget = opt.ram_budget_mib * 1024ull * 1024ull;
        ram_avail = total_budget > proc_used ? total_budget - proc_used : 0;
        budget_starved = ram_avail == 0;
        logf("[strata-vk] RAM budget: %.2f GiB declared for the whole process; it already holds %.2f GiB, so %.2f GiB "
             "is available to placement (total %.2f, other users %.2f, reserve %.2f GiB not applied to a declared "
             "budget)\n",
             (double) total_budget / (double) kGiB, (double) proc_used / (double) kGiB,
             (double) ram_avail / (double) kGiB, (double) ram_total / (double) kGiB,
             (double) ram_other / (double) kGiB, (double) ram_reserve / (double) kGiB);
        if (budget_starved) {
            logf("[strata-vk] the declared budget is smaller than the process's current %.2f GiB; no placement fits it. "
                 "Floor policy: every weight stack streams from host memory (the cap is not exceeded by copying "
                 "weights).\n", (double) proc_used / (double) kGiB);
        }
    } else {
        if (ram_free <= ram_reserve) {
            // No room even for the reserve.  Two ways to be wrong here: refuse to start, and the user gets nothing;
            // or plan against zero, and the placement silently claims weights the machine cannot hold.  The floor
            // policy is a third way: keep a smaller emergency reserve, place every weight stack in host memory where
            // it is mmap-backed and evictable, and say outright that throughput will be poor.  A slow run beats a
            // refused one, and the log is the only thing that makes the slowness explicable.
            ram_avail = ram_free > (512ull << 20) ? ram_free - (512ull << 20) : 0;
            budget_starved = true;
            logf("[strata-vk] RAM budget: total %.2f GiB - other users %.2f GiB - this process %.2f GiB leaves less "
                 "than the %.2f GiB reserve; floor policy: %.2f GiB (free less 0.50 GiB), every weight stack streams "
                 "from host memory\n",
                 (double) ram_total / (double) kGiB, (double) ram_other / (double) kGiB,
                 (double) proc_used / (double) kGiB, (double) ram_reserve / (double) kGiB,
                 (double) ram_avail / (double) kGiB);
        } else {
            ram_avail = ram_free - ram_reserve;
            const size_t total_budget = proc_used + ram_avail;
            logf("[strata-vk] RAM budget: total %.2f GiB - other users %.2f GiB - reserve %.2f GiB -> %.2f GiB for the "
                 "whole process (%.2f GiB already held, %.2f GiB for placement; declare one with --ram-budget-gib)\n",
                 (double) ram_total / (double) kGiB, (double) ram_other / (double) kGiB,
                 (double) ram_reserve / (double) kGiB, (double) total_budget / (double) kGiB,
                 (double) proc_used / (double) kGiB, (double) ram_avail / (double) kGiB);
        }
    }
    // A sharded pack's tensor table only covers the first shard, so the decision uses the bytes of every shard.
    size_t pack_bytes = 0;
    {
        const std::string & p = opt.model;
        const size_t dash = p.rfind("-of-");
        const size_t dot  = p.rfind(".gguf");
        if (dash != std::string::npos && dash > 6 && dot != std::string::npos && dot > dash) {
            const std::string head = p.substr(0, dash - 6);              // strip "-00001"
            const std::string tail = p.substr(dot);                      // ".gguf"
            const std::string of   = p.substr(dash + 4, dot - dash - 4); // the shard count
            int n_shards = 0;
            parse_int(of.c_str(), n_shards);
            for (int i = 1; i <= std::max(n_shards, 1); ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-", i);
                std::string shard = head;
                shard += buf;
                shard += of;
                shard += tail;
                std::error_code ec;
                const auto sz = std::filesystem::file_size(shard, ec);
                if (!ec) pack_bytes += (size_t) sz;
            }
        }
        if (pack_bytes == 0) {
            std::error_code ec;
            pack_bytes = (size_t) std::filesystem::file_size(p, ec);
        }
    }
    if (!opt.pack.empty()) {
        // llama_model's own file-size scan only saw the skeleton; add the pieces apply_latent_pack() maps beside it.
        size_t pack_extra = opt.expert_bytes;
        size_t du = file_size_or_zero(opt.pack + "/latent_dense_q8.bin");
        if (du == 0) du = file_size_or_zero(opt.pack + "/latent_dense_q4.bin");
        pack_extra += du;
        pack_bytes += pack_extra;
    }
    if (pack_bytes == 0) pack_bytes = opt.expert_bytes;
    // A plan that promotes tensors makes the resident set larger than the file: the companion holds the same names at
    // the target types.  Carry that delta into every fit decision rather than letting a promoted layer exceed a budget
    // the header arithmetic did not see.
    const size_t plan_extra = quant_plan_res_.bytes_after > quant_plan_res_.bytes_before
                            ? quant_plan_res_.bytes_after - quant_plan_res_.bytes_before : 0;
    // What has to be resident is the pack minus the tables that stay on disk (the N-Gram/PLE table), not the file size.
    const size_t ple_bytes = opt.disk_bytes;
    const size_t resident  = (pack_bytes > ple_bytes ? pack_bytes - ple_bytes : pack_bytes) + plan_extra;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers   = backend_ == GpuBackend::CPU ? 0 : 999;   // everything the backend will take
    // Direct I/O reads the file straight into the destination buffers; mmap maps it and then copies.  Measured on this
    // machine, direct is faster for every model here because the copy dominates: Gyro-M 87.3 -> 51.5 s, the Q2 pack
    // 88.5 -> 51.2 s, 35B-A3B 8.2 -> 6.2 s, 27B 8.9 -> 5.5 s.  mmap stays available with --load-mode mmap.
    mp.load_mode      = opt.load_mode == "direct" ? LLAMA_LOAD_MODE_DIRECT_IO
                      : opt.load_mode == "none"   ? LLAMA_LOAD_MODE_NONE
                                                  : LLAMA_LOAD_MODE_MMAP;
    // Except for the packs that do not fit: direct I/O reads every byte of the file into a buffer, including the
    // N-Gram/PLE table that mmap can leave in the file, so on a pack larger than RAM it is what fills the RAM.  Measured
    // on Gyro-S (54.47 GiB pack, 15.27 GiB of it that table, 40.5 GiB free): direct 4.1 tok/s and 54.5 GiB resident,
    // mmap 6.1-6.4 tok/s and 0.6 GiB free at the end of the load, with the disk idle during decode.
    if (!opt.load_mode_set && ram_avail > 0 && pack_bytes > ram_avail) {
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        logf("[strata-vk] --load-mode: the pack (%.1f GiB) does not fit in RAM available now (%.1f GiB), so it is mapped "
             "rather than read: only the tensors that run become resident, and the ones marked read-on-demand stay in the "
             "file\n", (double) pack_bytes / (double) kGiB, (double) ram_avail / (double) kGiB);
    }
    // The CPU backend's repack path turns a K-quant weight into an interleaved copy that an 8-row gemv reads, and it is worth
    // a lot: on the 35B-A3B the dense matvec's op time goes 820 -> 80 ms, and the same run measures 33.8 -> 38.9 tok/s. It is
    // gated here rather than left on, because a repacked tensor is anonymous memory where a mapped one was a file page, and that
    // is the difference between a pack running and not. What the gate has to size is therefore **the part that gets copied**, not
    // the pack: only the MUL_MAT-typed dense tensors are admitted (the expert stacks are trellis, the per-layer embedding table is
    // a GET_ROWS table, and neither has a repack kernel), so the copy is pack minus experts minus the read-on-demand table.
    // Gyro-S: 54.5 GiB pack, 24.0 of experts and 26.8 of table → 3.7 GiB copied, and measured 11.80 -> 12.10 tok/s decode
    // (medians of four) and 18.01 -> 20.34 prefill. 27B and 35B-A3B already fitted whole. Q2_0 (67 GiB, 31.6 of experts) would
    // copy ~8.6 GiB and is NOT measured; treat it as the first thing to check if that pack misbehaves.
    const size_t repack_bytes = pack_bytes > (opt.expert_bytes + opt.disk_bytes)
                              ? pack_bytes - (opt.expert_bytes + opt.disk_bytes) : 0;
    set_env_default("STRATA_CPU_REPACK", (ram_avail == 0 || repack_bytes + kGiB <= ram_avail) ? "1" : "0");
    // The placement arithmetic above only sees the files the header names.  These are the commitments that are made
    // after it: the draft head, the CPU repack copy, the compressed Engram/PLE index and a small allocator margin.
    // Charging them before the first resident decision is what makes the cap a cap rather than a wish; without it a
    // pack can fit the header arithmetic and still cross the cap while the context is being built.
    const char * repack_env = std::getenv("STRATA_CPU_REPACK");
    const bool repack_on = repack_env != nullptr && std::strcmp(repack_env, "0") != 0;
    const size_t mtp_reserve = opt.mtp_in_pack ? 2 * kGiB
                              : (opt.mtp.empty() ? 0 : file_size_or_zero(opt.mtp));
    const size_t repack_reserve = repack_on ? repack_bytes : 0;
    const size_t ple_reader_reserve = opt.disk_bytes > 0 ? 64 * kMib : 0;
    const size_t placement_reserve = mtp_reserve + repack_reserve + ple_reader_reserve + 512 * kMib;
    const size_t placement_avail = ram_avail > placement_reserve ? ram_avail - placement_reserve : 0;
    placement_avail_ = placement_avail;
    logf("[strata-vk] RAM ledger: %.2f GiB available to weights after reserving %.2f GiB (MTP %.2f, repack %.2f, "
         "PLE index 0.06, margin 0.50)\n",
         (double) placement_avail / (double) kGiB, (double) placement_reserve / (double) kGiB,
         (double) mtp_reserve / (double) kGiB, (double) repack_reserve / (double) kGiB);
    ram_budget_declared_ = opt.ram_budget_mib > 0;
    ram_budget_cap_      = ram_budget_declared_ ? (size_t) opt.ram_budget_mib * 1024ull * 1024ull : 0;
    ram_budget_soft_     = std::getenv("STRATA_VK_RAM_BUDGET_SOFT") != nullptr;
    // The MTP head is either a separate nextn-only GGUF grafted at load (`--mtp FILE`) or a nextn block the pack
    // carries itself (hy_v4_flash, the qwen35 `-mtp` files).  The graft is driven by `mtp_path` being non-empty, not by
    // `load_mtp` (llama-model-loader.cpp:809); `load_mtp` is what makes an architecture with a nextn block create and
    // load that block's tensors instead of skipping them.  Both are cleared when this build cannot run the head -
    // otherwise 1.2-2.2 GB of nextn tensors are loaded for nothing.
    const bool mtp_build     = mtp_supported_by_build();
    const bool mtp_external  = mtp_build && !opt.mtp.empty();
    const bool mtp_in_pack   = mtp_build && opt.mtp_in_pack;
    const bool mtp_requested = mtp_external || mtp_in_pack;
    // The head can run on the CPU beside a GPU target (hybrid): only a CPU target needs the nextn block grafted into
    // this model; a GPU target keeps the head as its own CPU model (see vk-mtp.cpp).  qwen4exp has no grafted MTP block
    // at all - the loader's mtp_block_supported list does not include it - so the separate-head path would need its own
    // check before that architecture can draft.
    const bool mtp_wanted = mtp_requested;
    mp.load_mtp       = mtp_wanted;
    mp.mtp_path       = mtp_external ? opt.mtp.c_str() : nullptr;
    mp.check_tensors  = false;
    mp.lazy_mode      = lazy_mode(opt.lazy);
    mp.devices               = devices_.data();
    // Host-resident experts, straight from llama.cpp's own mechanism: the same regex `common.h` uses for --cpu-moe, placed on
    // the CPU buffer type, merged with any NPU placement (the loader stops at a null pattern, so the merged list is
    // re-terminated here).
    std::vector<llama_model_tensor_buft_override> buft_overrides;
    if (npu.active()) {
        for (const auto & o : npu.overrides) {
            if (o.pattern != nullptr) buft_overrides.push_back(o);
        }
    }
    std::vector<std::string> expert_patterns;   // kept alive for the duration of the load
    std::vector<std::string> latent_patterns;
    std::vector<std::string> hot_patterns;   // likewise: the patterns below are handed over as pointers
    // Upstream Strata's two policies (EXPERT-CACHE.md): if the experts do not fit the RAM available now with 1 GiB to spare,
    // keep them in host memory and give the device a bounded cache instead of failing or thrashing; otherwise leave the pack
    // as it is. Any explicit expert flag turns both off.
    //
    // The third placement is the tiered one (TASKS H7): a Hy4-Flash pack splits its routed experts into hot/warm/cold
    // stacks.  Which of them can stay on the device is a budget question, answered below from the header and the RAM
    // available now; the hot stack is the one the router reads most, so it is the last to leave the device.
    bool   host_experts      = opt.cpu_moe || opt.n_cpu_moe > 0;   // every stack in host memory
    bool   tiered_host       = false;                              // some stacks in host memory
    bool   partial_experts   = false;                              // a non-tiered pack: the last layers stream
    int    expert_cut        = 0;                                  // first streamed layer for that ladder
    const size_t compute_reserve = 512ull * 1024ull * 1024ull;     // scheduler compute + runtime planes
    // How many of the 41 tiered blocks keep each tier on the device.  A tier's tensors are one stack per block, so
    // the finest granularity the file offers is the block: the fill walks hot, then warm, then cold and stops when
    // the budget is spent, and what is left over streams from host memory.
    int    keep_layers[3]    = { 41, 41, 41 };
    const bool tiered_pack   = opt.expert_tiers > 1;
    moe_cache_mib_ = opt.moe_cache_mib > 0 ? opt.moe_cache_mib : opt.expert_cache_mib;
    // The MoE cache keys its slot maps by the global expert id of one stack.  A tiered layer has three stacks with
    // different widths, so the lookup would hand the hot stack's 160-row table ids up to 511 and abort
    // (llama-moe-cache.cpp, `ids[i] < n_expert`).  Bypass it deliberately: no cache is better than a wrong one.
    if (tiered_pack && (moe_cache_mib_ > 0 || opt.expert_cache_auto)) {
        logf("[strata-vk] tiered expert stacks (hot/warm/cold): the MoE cache caches one stack per layer by global expert "
             "id, which is not the tier-local index this dispatch reads; bypassing it\n");
        moe_cache_mib_ = 0;
        moe_cache_auto_ = false;
    }
    // --expert-placement chooses explicitly; --cpu-moe and --n-cpu-moe are the upstream spellings of the host placement
    // and win over it because they also name which layers.
    bool placement_explicit = false;
    if (opt.expert_placement == "device") {
        placement_explicit = true;
    } else if (opt.expert_placement == "host" && !host_experts) {
        host_experts = true;
        placement_explicit = true;
    } else if (opt.expert_placement == "tiered" && !host_experts) {
        if (tiered_pack) {
            tiered_host = true;
            placement_explicit = true;
            logf("[strata-vk] --expert-placement tiered: hot tier on the device, warm/cold in host memory (explicit)\n");
        } else {
            // A pack with one stack per layer has no tier to split.  Fall back to auto instead of keeping the device
            // placement this used to force: auto makes the resident decision below, so a caller who asks for tiers
            // on such a pack still gets the host move the context needs.
            logf("[strata-vk] --expert-placement tiered: this pack has one expert stack per layer, so there is no tier to "
                 "split; falling back to auto\n");
        }
    }
    // A long context reserves gibibytes for the KV cache, and the tiers, the dense weights and that cache are all backed
    // by the same RAM on this unified-memory part.  The device allocation may exceed the reported Vulkan heap - the
    // 1024/f16 default commits 35.7 GiB against a 23.8 GiB heap and runs - so the number that decides the placement is
    // the RAM available now, not the heap.  Estimate the commitment of each rung from the header (the KV cache and the
    // dense weights are known before the model loads; the host tiers stay mmap-backed and evictable), then keep the
    // largest set that fits with 1 GiB to spare: all three tiers, else hot+warm with cold alone in host memory, else hot
    // alone.  This replaces the old 65536-token threshold, and it logs the arithmetic.  Explicit flags above still win.
    if (budget_starved) {
        // Before any tier arithmetic: with no headroom the only placement that can survive is every stack in host
        // memory, where the pages are evictable and the mmap can fault them back in.
        host_experts = true;
        tiered_host  = false;
        placement_explicit = true;
        logf("[strata-vk] floor policy: all expert stacks go to host memory (mmap, evictable); expect low throughput\n");
    }
    if (!placement_explicit && !host_experts && moe_cache_mib_ == 0 && opt.expert_bytes > 0) {
        if (tiered_pack) {
            const size_t kv_est  = kv_cache_estimate_bytes(opt);
            const size_t compute = compute_reserve;   // scheduler compute + runtime planes; 0.5-2.0 GiB measured
            const size_t budget  = placement_avail;   // reserve and the post-load commitments already taken off
            if (opt.dense_bytes == 0 || kv_est == 0 || budget == 0) {
                // No RAM reading or no header geometry: keep the context rule rather than pretend to a budget, and say so.
                if (opt.n_ctx >= 65536) {
                    tiered_host = true;
                    logf("[strata-vk] tier placement: no budget to decide with (RAM available %.2f GiB, dense %.2f GiB, "
                         "KV estimate %.2f GiB from the header); the %lld-token context rule keeps hot on the device and "
                         "warm/cold in host memory\n",
                         (double) placement_avail / (double) kGiB, (double) opt.dense_bytes / (double) kGiB,
                         (double) kv_est / (double) kGiB, (long long) opt.n_ctx);
                }
            } else {
                const size_t fixed = opt.dense_bytes + kv_est + compute + plan_extra;
                const size_t all   = fixed + opt.expert_bytes;
                logf("[strata-vk] tier placement: all three tiers commit %.2f GiB (dense %.2f + experts %.2f + KV estimate "
                     "%.2f + compute 0.50); budget %.2f GiB (%.2f GiB available to this process)\n",
                     (double) all / (double) kGiB, (double) opt.dense_bytes / (double) kGiB,
                     (double) opt.expert_bytes / (double) kGiB, (double) kv_est / (double) kGiB,
                     (double) budget / (double) kGiB, (double) placement_avail / (double) kGiB);
                // Per-block fill.  Blocks 1..41 carry the tiers; block 42 is the next-token block and is not budgeted
                // here.  Within a tier every block costs the same, so "how many blocks fit" is one division, and the
                // order hot -> warm -> cold is the order the router reads them in.
                const int tiered_blocks = 41;
                // The resident set is bounded by two pools: the RAM this process was granted, and the device heap that
                // the copies actually land in.  On this part they are the same physical memory but not the same number
                // (the reported heap is smaller than free RAM), and over-committing the heap is what turned a 1.7 tok/s
                // placement into 0.3: the driver kept evicting between tensors.  Take the smaller of the two.
                size_t dev_free = 0, dev_total = 0;
                if (!devices_.empty() && devices_.front() != nullptr) {
                    ggml_backend_dev_memory(devices_.front(), &dev_free, &dev_total);
                }
                size_t left = budget > fixed ? budget - fixed : 0;
                if (dev_free > 0 && dev_free < left) {
                    logf("[strata-vk] tier placement: device reports %.2f GiB free, which is tighter than the %.2f GiB the RAM budget allows; clamping the resident set to the device\n",
                         (double) dev_free / (double) kGiB, (double) left / (double) kGiB);
                    left = dev_free;
                }
                for (int ti = 0; ti < 3; ++ti) {
                    const size_t layer_bytes = opt.expert_tier_bytes[ti] / (size_t) tiered_blocks;
                    const int fits = layer_bytes > 0 ? (int) std::min<size_t>((size_t) tiered_blocks, left / layer_bytes)
                                                    : tiered_blocks;
                    keep_layers[ti] = fits;
                    left -= std::min(left, (size_t) fits * layer_bytes);
                }
                tiered_host = keep_layers[0] < tiered_blocks || keep_layers[1] < tiered_blocks ||
                              keep_layers[2] < tiered_blocks;
                const double tier_gib[3] = {
                    (double) opt.expert_tier_bytes[0] / (double) tiered_blocks / (double) kGiB,
                    (double) opt.expert_tier_bytes[1] / (double) tiered_blocks / (double) kGiB,
                    (double) opt.expert_tier_bytes[2] / (double) tiered_blocks / (double) kGiB,
                };
                logf("[strata-vk] tier placement: resident blocks hot %d/%d (%.2f GiB), warm %d/%d (%.2f GiB), cold "
                     "%d/%d (%.2f GiB); the rest streams from host memory (mmap, evictable), %.2f GiB left unspent\n",
                     keep_layers[0], tiered_blocks, (double) keep_layers[0] * tier_gib[0],
                     keep_layers[1], tiered_blocks, (double) keep_layers[1] * tier_gib[1],
                     keep_layers[2], tiered_blocks, (double) keep_layers[2] * tier_gib[2],
                     (double) left / (double) kGiB);
                // Nothing at all fitted: the whole stack has to stream, which is the floor policy's territory.
                if (keep_layers[0] == 0 && keep_layers[1] == 0 && keep_layers[2] == 0) {
                    logf("[strata-vk] tier placement: no block fits the budget; every stack streams from host memory\n");
                }
            }
        } else if (opt.n_ctx >= 65536) {
            // A pack with one stack per layer has no tiers to choose from: the long context moves the whole stack to host
            // memory, which is the behaviour this engine had before the tiered policy existed.
            host_experts = true;
            logf("[strata-vk] long context (%lld tokens): keeping the experts in host memory so the device KV cache fits\n",
                 (long long) opt.n_ctx);
        }
    }
    // A pack with one expert stack per layer has no hot/warm/cold tiers.  Without a ladder the only choices were
    // "all experts" or "none", which is why the old policy jumped between a full resident set and a thrashing host
    // cache.  Fill whole layers from the front and stream the rest: the block is still the unit, but the unit now
    // exists for these packs too.
    if (!placement_explicit && !host_experts && !tiered_host && !tiered_pack && moe_cache_mib_ == 0 &&
        opt.expert_bytes > 0 && opt.n_layer > 0 && !budget_starved) {
        const size_t kv_est = kv_cache_estimate_bytes(opt);
        const size_t fixed  = opt.dense_bytes + kv_est + compute_reserve + plan_extra;
        const size_t per_layer = (opt.expert_bytes + (size_t) opt.n_layer - 1) / (size_t) opt.n_layer;
        if (per_layer > 0 && (fixed >= placement_avail || opt.expert_bytes > placement_avail - fixed)) {
            const size_t left = placement_avail > fixed ? placement_avail - fixed : 0;
            const int keep = (int) std::min<size_t>((size_t) opt.n_layer, left / per_layer);
            if (keep < opt.n_layer) {
                partial_experts = true;
                expert_cut = keep;
                logf("[strata-vk] expert ladder: %d of %d layer stacks resident (%.2f GiB), %d streamed from host "
                     "memory; per-layer estimate %.2f GiB, fixed %.2f GiB, budget %.2f GiB\n",
                     keep, opt.n_layer, (double) keep * per_layer / (double) kGiB, opt.n_layer - keep,
                     (double) per_layer / (double) kGiB, (double) fixed / (double) kGiB,
                     (double) placement_avail / (double) kGiB);
            }
        }
    }
    if (opt.expert_placement == "device" && !host_experts && opt.n_ctx >= 65536) {
        logf("[strata-vk] --expert-placement device: every expert stack stays on the device; at %lld tokens the KV cache "
             "may not fit (auto keeps the largest set the RAM budget allows - hot+warm, else hot - and the rest in host "
             "memory)\n", (long long) opt.n_ctx);
    }
    // A cache with no host-resident experts has nothing to cache; keep the device memory for the context instead.
    const bool expert_flags_set = host_experts || tiered_host || partial_experts || moe_cache_mib_ > 0;
    if (!expert_flags_set && opt.expert_bytes > 0) {
        logf("[strata-vk] expert policy: pack %.2f GiB, experts %.2f GiB, RAM available %.2f GiB\n",
             (double) pack_bytes / (double) kGiB, (double) opt.expert_bytes / (double) kGiB,
             (double) placement_avail / (double) kGiB);
        if (placement_avail > 0 && resident + kGiB > placement_avail) {
            if (opt.expert_bytes + kGiB < placement_avail) {
                // The pack does not fit but the experts do, so they stay on the device and mmap pages the rest on demand.
                // Q2_0 (62.2 GiB pack, 31.6 GiB of experts, 40 GiB free) measured 3.3 tok/s with the host staging below
                // and 14.3 this way, because one token touches only ~0.6 GiB of experts and the page cache keeps that
                // set: a fixed 4 GiB device bank over 31.6 GiB of host experts misses often enough to spend half the wall
                // time in the loader, and a bigger bank only thrashes harder (8 GiB: 2.9 tok/s, 767% CPU).
                logf("[strata-vk] the resident set (%.1f GiB) does not fit in RAM available now (%.1f GiB), but the experts "
                     "(%.1f GiB) do: leaving them on the device and letting mmap page in what runs.\n",
                     (double) resident / (double) kGiB, (double) placement_avail / (double) kGiB,
                     (double) opt.expert_bytes / (double) kGiB);
            } else if (tiered_pack) {
                tiered_host = true;
                logf("[strata-vk] the resident set (%.1f GiB) does not fit in RAM available now (%.1f GiB) and neither do the "
                     "experts (%.1f GiB): keeping the hot tier on the device and warm/cold in host memory, with no device cache.\n",
                     (double) resident / (double) kGiB, (double) placement_avail / (double) kGiB,
                     (double) opt.expert_bytes / (double) kGiB);
            } else {
                host_experts  = true;
                moe_cache_mib_ = 4096;   // replaced below by free VRAM - 700 MiB, upstream's rule
                moe_cache_auto_ = true;
                logf("[strata-vk] the resident set (%.1f GiB: pack %.1f GiB less %.1f GiB of on-disk N-Gram/PLE, experts %.1f GiB) does "
                     "not fit in RAM available now (%.1f GiB, 1.0 GiB kept free) and neither do the experts: keeping them in host "
                     "memory with a %zu MiB device cache.\n",
                     (double) resident / (double) kGiB, (double) pack_bytes / (double) kGiB, (double) ple_bytes / (double) kGiB,
                     (double) opt.expert_bytes / (double) kGiB, (double) placement_avail / (double) kGiB, moe_cache_mib_);
            }
        }
    }
    if (tiered_pack) {
        const char * where = opt.gpu == GpuBackend::CPU       ? "on the CPU backend"
                          : host_experts                      ? "all in host memory"
                          : tiered_host                       ? "some blocks resident, the rest streamed from host memory"
                                                              : "all on the device";
        logf("[strata-vk] expert tiers: hot %.2f GiB, warm %.2f GiB, cold %.2f GiB; %s\n",
             (double) opt.expert_tier_bytes[0] / (double) kGiB, (double) opt.expert_tier_bytes[1] / (double) kGiB,
             (double) opt.expert_tier_bytes[2] / (double) kGiB, where);
    }
    if (moe_cache_mib_ > 0 && opt.gpu == GpuBackend::CPU) {
        // The cache is device memory for host-resident experts. The CPU backend has no device to put it on, and llama.cpp's
        // cache throws when its device list is empty (llama-moe-cache.cpp), so `--gpu cpu` alone used to fail in the context
        // instead of running. Drop the automatic size here; the experts stay in the model, which is the normal CPU path.
        logf("[strata-vk] moe cache off: the CPU backend has no device to cache experts into\n");
        moe_cache_mib_ = 0;
        host_experts   = false;
        tiered_host    = false;
    }
    partial_experts_ = partial_experts;
    host_experts_ = host_experts || tiered_host || partial_experts;
    if (host_experts || tiered_host || partial_experts) {
        // This path used to force STRATA_VK_F16ACC=0 here: with CPU-resident experts Gyro-S and Gyro-M hit the CPU
        // swiglu's NaN check at 12 tokens.  That was the trellis coop pipeline reading a staged A block its shader
        // never wrote (`ggml-vulkan.cpp`, the per-type SPIR-V fix), not the placement, so nothing is forced off now.
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cpu_buft == nullptr) {
            logf("[strata-vk] %s: no CPU backend to place the experts on\n",
                 host_experts ? "--cpu-moe"
                              : opt.expert_placement == "tiered" ? "--expert-placement tiered" : "the tier budget");
        } else if (host_experts) {
            if (opt.cpu_moe || opt.n_cpu_moe <= 0) {
                expert_patterns.emplace_back("\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
            } else {
                for (int i = 0; i < opt.n_cpu_moe; ++i) {
                    expert_patterns.emplace_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
                }
            }
        } else if (partial_experts) {
            std::string layers = "(";
            for (int il = expert_cut; il < opt.n_layer; ++il) {
                if (layers.size() > 1) layers += '|';
                layers += std::to_string(il);
            }
            layers += ')';
            expert_patterns.emplace_back("blk\\." + layers + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        } else {
            // The stacks that stay in host memory, weights and their `.scale` companions; the rest keep the default
            // device buffer.  The cold tier is the one the budget lets go first; warm follows only when even hot+warm
            // does not fit.
            static const char * tier_name[3] = { "hot", "warm", "cold" };
            for (int ti = 0; ti < 3; ++ti) {
                if (keep_layers[ti] >= 41) {
                    continue;                      // every block of this tier stays resident
                }
                if (keep_layers[ti] == 0) {
                    // 1..41 inclusive; block 42 is the next-token block and is not part of this tier budget.
                    expert_patterns.emplace_back("blk\\.([1-9]|[1-3][0-9]|4[01])\\.ffn_(up|down|gate|gate_up)_(ch|)exps_" +
                                                 std::string(tier_name[ti]));
                    continue;
                }
                // only the blocks at or above the cut stream
                std::string layers = "(";
                for (int il = 1 + keep_layers[ti]; il <= 41; ++il) {
                    if (layers.size() > 1) layers += '|';
                    layers += std::to_string(il);
                }
                layers += ')';
                expert_patterns.emplace_back("blk\\." + layers + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps_" +
                                             tier_name[ti]);
            }
        }
        // Which engine computes a host-resident stack is a separate question from where it lives.  The CPU buffer
        // type parks the rows where only the CPU can reach them, and these block types have no vec_dot there: the
        // fallback dequantises a row to f32 and multiplies, which is an order of magnitude slower than the same
        // bytes read by the graphics device.  On a unified-memory part the device can read host pages directly, so
        // the default keeps host-resident experts on the graphics side and only the operators it cannot run fall
        // back.  STRATA_VK_STREAM_COMPUTE=cpu restores the old placement.
        ggml_backend_buffer_type_t moe_buft = cpu_buft;
        {
            // Which engine runs a host-resident stack is a policy, not a bake-off between today's two paths: the
            // CPU side has no vec_dot for these block types yet (it dequantises a row at a time), so a speed
            // comparison now measures the fallback rather than the intent.  The default keeps the accelerator
            // busy and leaves the CPU for the host work it alone can do; once a CSQ/VQ vec_dot exists the rule
            // should follow load (a saturated device moves the streaming rows to the CPU), which is what
            // STRATA_VK_STREAM_COMPUTE is for.  On this machine the CPU path currently wins by ~2.7x, which is
            // exactly the fallback this comment is about.
            const char * want = std::getenv("STRATA_VK_STREAM_COMPUTE");
            int stream_mode = -1;                 // -1: ask the state file
            if (want != nullptr) {
                stream_mode = std::string(want) == "cpu" ? 1 : 0;
            } else {
                std::string base = opt.model;
                const size_t slash = base.find_last_of("/\\");
                if (slash != std::string::npos) base = base.substr(slash + 1);
                const std::string key = base + "|" + std::to_string(pack_bytes) + "|stream";
                double g = -1.0, c = -1.0;
                engine_latency_choose(key, stream_mode, &g, &c);
                logf("[strata-vk] streamed-expert engine: auto -> %s (measured %s%.1f tok/s on the device, %s%.1f tok/s on the CPU)\n",
                     stream_mode == 1 ? "CPU" : "the graphics device",
                     g > 0 ? "" : "no reading, ", g > 0 ? g : 0.0,
                     c > 0 ? "" : "no reading, ", c > 0 ? c : 0.0);
                engine_set_stream_mode(stream_mode, key);
            }
            const bool prefer_cpu = stream_mode == 1;
            if (!prefer_cpu) {
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
                    const char * rn = r != nullptr ? ggml_backend_reg_name(r) : nullptr;
                    if (rn == nullptr || std::string(rn).find("Vulkan") == std::string::npos) {
                        continue;
                    }
                    auto get_host = (ggml_backend_buffer_type_t (*) () )
                        ggml_backend_reg_get_proc_address(r, "ggml_backend_vk_host_buffer_type");
                    if (get_host != nullptr && get_host() != nullptr) {
                        moe_buft = get_host();
                    }
                    break;
                }
            }
            logf("[strata-vk] host-resident experts: computed by %s (%s), %s\n",
                 moe_buft == cpu_buft ? "the CPU" : "the graphics device reading host memory",
                 moe_buft == cpu_buft ? "CPU buffer type" : "host-visible buffer type",
                 moe_buft == cpu_buft ? "set STRATA_VK_STREAM_COMPUTE to change it"
                                      : "STRATA_VK_STREAM_COMPUTE=cpu restores the CPU placement");
        }
        for (const std::string & p : expert_patterns) buft_overrides.push_back({ p.c_str(), moe_buft });
        if (host_experts && cpu_buft != nullptr) {
            // STRATA_VK_ROW_SPLIT=<cpu share> cuts the output head's rows in two so that one half can run on the CPU while the
            // other runs on the GPU (PERFORMANCE.md 5.5.17): the companion writer emits `output.weight_low` with the tail
            // rows, the graph multiplies with both halves and concatenates, and the override below parks the tail in host
            // memory.  The keep count is decided here and handed to the model through the environment, so both sides agree
            // without a new model parameter.
            const auto & slices = row_split_slices(opt.model);
            if (!slices.empty()) {
                // every tail lives in host memory, so the scheduler puts its matmul on the CPU
                buft_overrides.push_back({ "_low$", cpu_buft });
            }
        }
        if (tiered_host) {
            logf("[strata-vk] experts in host memory: %s (no device cache)\n",
                 "some blocks resident, the rest streamed");
        } else {
            const std::string where = partial_experts ? ("layers " + std::to_string(expert_cut) + ".." +
                                                           std::to_string(opt.n_layer - 1))
                                    : (opt.cpu_moe || opt.n_cpu_moe <= 0) ? std::string("all layers")
                                                                        : ("first " + std::to_string(opt.n_cpu_moe) + " layers");
            if (moe_cache_mib_ > 0) {
                logf("[strata-vk] experts in host memory: %s (device cache %zu MiB, cpu share %.2f)\n",
                     where.c_str(), moe_cache_mib_, (double) opt.moe_cache_cpu_share);
            } else if (opt.expert_cache_auto) {
                logf("[strata-vk] experts in host memory: %s (device cache from the free-memory rule, cpu share %.2f)\n",
                     where.c_str(), (double) opt.moe_cache_cpu_share);
            } else {
                logf("[strata-vk] experts in host memory: %s (no device cache; --expert-cache auto|MiB adds one, "
                     "cpu share %.2f)\n", where.c_str(), (double) opt.moe_cache_cpu_share);
            }
        }
        // H20 prefetch hint: the next layer's router is not known while this layer runs (it is a function of that
        // layer's attention output), and the hot/warm stacks are device-resident at this placement, so a prefetch of
        // their host rows would be a blind read.  The switch is accepted and refused with the reason, rather than
        // implemented as a guess; the host tier's own input is prefetched by the scheduler when the overlap runs.
        if (const char * pf = std::getenv("STRATA_VK_EXPERT_PREFETCH"); pf != nullptr && pf[0] != '0') {
            logf("[strata-vk] STRATA_VK_EXPERT_PREFETCH=1: no prefetch issued - no next-layer router exists before "
                 "that layer computes, and this placement keeps hot/warm on the device (H20)\n");
        }
    }
    if (!opt.pack.empty()) {
        // A latent pack's expert blobs are 40.8 GiB in total, so they must not be copied onto the device: they stay in
        // host memory as mapped views and the latent op reads the rows a token needs.  The D/U pair and the labels are
        // placed with them, because the same op consumes all four.
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cpu_buft == nullptr) {
            logf("[strata-vk] latent pack: no CPU buffer type; the expert blobs would have to fit the device\n");
        } else {
            latent_patterns.emplace_back("\\.latent_(d|u|labels)(\\.weight)?$");
            latent_patterns.emplace_back("\\.experts_blob$");
            // The blobs are 40.8 GiB, so the default keeps them in host memory where the CPU reference reads them.  On a
            // unified-memory device the graphics heap is the same RAM, and placing them there lets the latent block read
            // them in place; this is opt-in because it moves 40 GiB through the device allocator.
            ggml_backend_buffer_type_t latent_buft = cpu_buft;
            if (opt.latent_device) {
                // by name: `ggml_backend_dev_by_type(GPU)` answers with whatever accelerator registered first, and on this
                // machine that is the Hexagon backend, whose buffers cannot run the latent op at all
                ggml_backend_dev_t dev = nullptr;
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
                    const char * rn = r != nullptr ? ggml_backend_reg_name(r) : nullptr;
                    if (rn != nullptr && std::string(rn).find("Vulkan") != std::string::npos) { dev = d; break; }
                }
                // host memory the device can read, not device memory: a 40 GiB device allocation fails outright
                if (dev != nullptr) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    auto get_host = (ggml_backend_buffer_type_t (*) () )
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_host_buffer_type");
                    if (get_host != nullptr) {
                        latent_buft = get_host();
                    }
                }
                if (dev != nullptr && ggml_backend_dev_buffer_type(dev) != nullptr && latent_buft == cpu_buft) {
                    latent_buft = ggml_backend_dev_buffer_type(dev);
                }
                if (latent_buft == cpu_buft) {
                    logf("[strata-vk] --latent-device: no graphics device buffer type, keeping the blobs in host memory\n");
                }
            }
            for (const std::string & p : latent_patterns) {
                buft_overrides.push_back({ p.c_str(), latent_buft });
            }
            // A layer whose blob is device-visible only runs on the device if the rest of the op's inputs are there too:
            // D/U, labels and the expert blob are all consumed by the same op, so a scheduler that finds one of them in
            // host memory keeps the whole op on the CPU.
            static const int hot_layers = [] {
                const char * v = std::getenv("STRATA_LATENT_HOT");
                int n = 0;
                if (v != nullptr) parse_int(v, n);
                return n;
            }();
            if (hot_layers > 0) {
                ggml_backend_buffer_type_t host_buft = nullptr;
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
                    const char * rn = r != nullptr ? ggml_backend_reg_name(r) : nullptr;
                    if (rn != nullptr && std::string(rn).find("Vulkan") != std::string::npos) {
                        auto get_host = (ggml_backend_buffer_type_t (*) () )
                            ggml_backend_reg_get_proc_address(r, "ggml_backend_vk_host_buffer_type");
                        if (get_host != nullptr) {
                            host_buft = get_host();
                        }
                        break;
                    }
                }
                if (host_buft != nullptr) {
                    hot_patterns.emplace_back("\\.latent_(d|u|labels)(\\.weight)?$");
                    hot_patterns.emplace_back("\\.experts_blob_hot$");
                    // at the FRONT: llama.cpp takes the first override that matches a tensor name, and the general
                    // latent patterns added just above would otherwise claim every D/U, labels and blob tensor
                    size_t at = 0;
                    for (const std::string & p : hot_patterns) {
                        buft_overrides.insert(buft_overrides.begin() + (long) at++, { p.c_str(), host_buft });
                    }
                    logf("[strata-vk] latent pack: %d layer(s) keep their experts in device-visible memory\n", hot_layers);
                } else {
                    logf("[strata-vk] STRATA_LATENT_HOT set but the host buffer type is unavailable; nothing moved\n");
                }
            }
            logf("[strata-vk] latent pack: D/U, labels and the expert blobs in %s\n",
                 latent_buft != cpu_buft ? "device memory (read in place)" : "host memory (read by row)");
        }
    }
    // STRATA_VK_HOST_IMPORT=<regex> puts one tensor class in imported host memory: the loader copies it from the file
    // once, the device reads those pages in place, and no device copy is made.  The value names the tensors (a regex
    // over the GGUF names); "1" selects layer 0, a bounded class with a few tens of MiB.  Appended last, so the expert
    // and latent overrides above still claim their own tensors first.
    std::string host_import_pattern;   // kept alive for the duration of the load
    if (backend_ != GpuBackend::CPU) {
        const char * host_import = std::getenv("STRATA_VK_HOST_IMPORT");
        if (host_import != nullptr && host_import[0] != '\0') {
            host_import_pattern = std::strcmp(host_import, "1") == 0 ? "blk\\.0\\." : host_import;
            ggml_backend_buffer_type_t import_buft = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
                const char * rn = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
                if (rn != nullptr && std::string(rn).find("Vulkan") != std::string::npos) {
                    auto get_import = (ggml_backend_buffer_type_t (*) ()) ggml_backend_reg_get_proc_address(
                            reg, "ggml_backend_vk_import_buffer_type");
                    if (get_import != nullptr) import_buft = get_import();
                    break;
                }
            }
            if (import_buft != nullptr) {
                buft_overrides.push_back({ host_import_pattern.c_str(), import_buft });
                logf("[strata-vk] host import: '%s' stays in host memory and the device reads it in place\n",
                     host_import_pattern.c_str());
            } else {
                logf("[strata-vk] STRATA_VK_HOST_IMPORT set but the Vulkan import buffer type is unavailable; nothing moved\n");
            }
        }
    }
    if (!buft_overrides.empty()) buft_overrides.push_back({ nullptr, nullptr });
    mp.tensor_buft_overrides = buft_overrides.empty() ? nullptr : buft_overrides.data();
    mp.tensor_split          = split_.empty() ? nullptr : split_.data();
    // llama.cpp's own split mode.  ROW is tensor parallelism: every tensor is cut by rows across the same device list
    // `--split-cpu` builds, so both devices take part in each matmul instead of each owning whole blocks.
    const char * eff_split_mode;
    if (opt.split_mode == "row") {
        // llama.cpp takes the split buffer type from the backend registry and throws when it is missing, which
        // aborts the load.  Ask first and say so: this backend does not offer one, so a caller that asked for tensor
        // parallelism gets the layer split it would otherwise have got silently, plus this line.
        bool can_row = split_.size() > 1;
        for (size_t i = 0; can_row && i < devices_.size(); ++i) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(devices_[i]);
            can_row = ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type") != nullptr;
            if (!can_row) {
                logf("[strata-vk] --split-mode row: %s has no split buffer type (llama.cpp refuses a row split "
                     "there), falling back to a layer split\n", ggml_backend_dev_name(devices_[i]));
            }
        }
        mp.split_mode = can_row ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER;
        eff_split_mode = can_row ? "row" : "layer";
    } else if (opt.split_mode == "none") {
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        eff_split_mode = "none";
    } else {
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        eff_split_mode = "layer";
    }
    if (split_.size() > 1) {
        logf("[strata-vk] split mode: %s over %zu device(s)\n", eff_split_mode, split_.size());
    }

    // An HTP session opens while the tensors are being allocated, and FastRPC resolves the skel by bare name against
    // the current directory, so the load has to run from the engine's own directory.  Paths are made absolute first for
    // the same reason: they would otherwise be resolved against a directory that is not the caller's.
    const bool npu_load = npu.active() || npu.split();
    const std::string model_path = npu_load ? std::filesystem::absolute(opt.model).string() : opt.model;

    logf("[strata-vk] loading %s ...\n", model_path.c_str());
    load_t0_ = Clock::now();
    SkelDirGuard skel_dir(npu_load);
    if (opt.dry_run) {
        // What the flags resolved to, in one block: placement, load mode, the tuning switches and the warmups.  The
        // policy combinations here have cost this project real rounds (host experts x f16acc, --cpu-moe leaving the MoE
        // cache at 0), and none of them is visible without reading the code or grepping the log.
        const char * f16acc = std::getenv("STRATA_VK_F16ACC");
        const char * rm_mult = std::getenv("STRATA_VK_TQ_RM_MULT");
        const char * rm_mult_id = std::getenv("STRATA_VK_TQ_RM_MULT_ID");
        logf("[strata-vk] dry run\n");
        logf("  backend        : %s\n", backend_ == GpuBackend::CPU ? "cpu" : "vulkan");
        logf("  pack           : %.2f GiB (experts %.2f, on-disk N-Gram/PLE %.2f), RAM available %.2f GiB\n",
             (double) pack_bytes / (double) kGiB, (double) opt.expert_bytes / (double) kGiB,
             (double) ple_bytes / (double) kGiB, (double) placement_avail / (double) kGiB);
        logf("  load mode      : %s%s\n",
             mp.load_mode == LLAMA_LOAD_MODE_DIRECT_IO ? "direct" : mp.load_mode == LLAMA_LOAD_MODE_NONE ? "none" : "mmap",
             opt.load_mode_set ? " (explicit)" : " (auto)");
        logf("  expert place   : %s\n", host_experts ? "host memory + device cache"
                                     : tiered_host ? "tiered: blocks resident per tier, the rest streamed"
                                                   : "device (mmap on demand if needed)");
        if (host_experts) {
            logf("  moe cache      : %zu MiB, cpu share %.2f\n", moe_cache_mib_, (double) opt.moe_cache_cpu_share);
        }
        if (tiered_pack) {
            logf("  expert tiers   : hot %.2f GiB, warm %.2f GiB, cold %.2f GiB\n",
                 (double) opt.expert_tier_bytes[0] / (double) kGiB, (double) opt.expert_tier_bytes[1] / (double) kGiB,
                 (double) opt.expert_tier_bytes[2] / (double) kGiB);
        }
        logf("  f16 accumulate : %s\n", f16acc == nullptr ? "default (on where supported)" : f16acc);
        logf("  tq rows/wg     : dense %sx, id %sx of the standard row count\n",
             rm_mult == nullptr ? "20" : rm_mult, rm_mult_id == nullptr ? "20" : rm_mult_id);
        logf("  ctx / batch    : %d / %d, kv %s, threads %d, flash-attn %s\n", opt.n_ctx, opt.n_batch, opt.kv.c_str(),
             opt.threads,
                      !opt.flash_attn_set ? "auto" : opt.flash_attn == Tri::On ? "on"
                                        : opt.flash_attn == Tri::Off ? "off" : "auto");
        logf("  warmup         : %s (decode %s, prefill %s)\n",
             std::getenv("STRATA_VK_NO_WARMUP") != nullptr ? "off" : "on",
             std::getenv("STRATA_VK_NO_WARMUP") != nullptr ? "no" : "yes",
             std::getenv("STRATA_VK_NO_WARMUP") != nullptr ? "no" : "yes");
        logf("  lookup / mtp   : %s / %s\n", opt.lookup == Tri::Off ? "off" : "on", mtp_wanted ? "on" : "off");
        std::string comp_note = "none (no BF16 tensors)";
        if (!opt.compat.empty()) {
            comp_note = opt.compat;
        } else if (opt.bf16_bytes > 0) {
            const std::string comp = f16_companion_path(model_path);
            std::error_code comp_ec;
            comp_note = comp + (std::filesystem::exists(comp, comp_ec) ? " (cached)" : " (will be built on this load)");
        }
        logf("  companion      : %s\n", comp_note.c_str());
        if (!quant_plan_.source.empty()) {
            logf("  quant plan     : %s (%zu rule(s), %d tensor(s) promoted, model bytes %+.2f GiB described; see the "
                 "[quant-plan] lines above)\n", quant_plan_.source.c_str(), quant_plan_.rules.size(),
                 quant_plan_res_.promoted,
                 ((double) quant_plan_res_.bytes_after - (double) quant_plan_res_.bytes_before) / 1073741824.0);
            if (!quant_plan_.experts.empty()) {
                logf("  expert order   : %d layer(s) remapped (%s%s)\n", quant_plan_res_.expert_layers,
                     quant_plan_res_.expert_permute ? "permute/router-gather" : "",
                     quant_plan_res_.expert_retier ? " retier/tier-table" : "");
            }
        } else {
            logf("  quant plan     : none (the text path and the production q4 cache are unchanged)\n");
        }
        dry_run_finished = true;
        return nullptr;
    }
    // A BF16 tensor is run at two thirds of the F16 rate on this driver (PERFORMANCE.md 5.5.5): 387 of them cost the Q2
    // pack 19% of its prefill.  Converting them to F16 is not a lossy step for weights - a BF16 value with a 7-bit
    // mantissa is exactly representable in F16 whenever its magnitude is in F16's normal range - and the conversion is
    // written once, beside the pack, as the same kind of companion `--compat` takes.  `STRATA_VK_NO_COMPANION=1` and an
    // explicit `--compat` both leave it alone; a read-only directory just means the pass reports and is skipped.
    std::string auto_companion;
    if (opt.compat.empty() && quant_plan_companion_.empty() && opt.bf16_bytes > 0 &&
        std::getenv("STRATA_VK_NO_COMPANION") == nullptr) {
        const std::string comp = f16_companion_path(model_path);
        std::error_code ec;
        // A cached companion is only reusable when it was sliced the same way: same names, same row counts.  Both
        // directions matter, a file with slices must not be reused without them and the other way round.
        const std::vector<CompanionTensorInfo> comp_tensors = companion_tensor_list(comp);
        size_t comp_low = 0;
        for (const CompanionTensorInfo & t : comp_tensors) {
            if (t.name.size() > 4 && t.name.compare(t.name.size() - 4, 4, "_low") == 0) ++comp_low;
        }
        bool split_matches = comp_low == row_split_slices(model_path).size();
        for (size_t i = 0; split_matches && i < row_split_slices(model_path).size(); ++i) {
            const CompanionSlice & sl = row_split_slices(model_path)[i];
            split_matches = false;
            for (const CompanionTensorInfo & t : comp_tensors) {
                if (t.name != sl.name) continue;
                const int64_t got = sl.dim == 2 ? t.ne2 : t.ne1;
                split_matches = got == sl.keep_rows;
                break;
            }
        }
        if (split_matches && row_split_slices(model_path).empty()) {
            int64_t h0 = 0, h1 = 0, p0 = 0, p1 = 0;
            if (companion_tensor_rows(comp, "output.weight", h0, h1) &&
                companion_tensor_rows(model_path, "output.weight", p0, p1) && h1 != p1) {
                split_matches = false;
            }
        }
        if (std::filesystem::exists(comp, ec) && companion_matches(comp, model_path) && split_matches) {
            auto_companion = comp;
        } else {
            if (std::filesystem::exists(comp, ec)) {
                // A companion left over from a pack that has since been replaced: converting the new pack over it is
                // the only safe thing (the file is derived, nothing else reads it).
                logf("[strata-vk] companion: %s was built from a different pack; rebuilding it from this one\n",
                     comp.c_str());
            }
            const Clock::time_point tc = Clock::now();
            const std::vector<CompanionPick> picks =
                companion_picks_of_type(model_path, GGML_TYPE_BF16, GGML_TYPE_F16);
            const std::vector<CompanionSlice> & slices = row_split_slices(model_path);
            std::string err;
            if ((!picks.empty() || !slices.empty()) && write_companion(model_path, comp, picks, err, slices)) {
                std::error_code sz_ec;
                const auto sz = std::filesystem::file_size(comp, sz_ec);
                logf("[strata-vk] companion: %zu BF16 tensor(s) converted to F16 in %.1f s (%.0f MiB), cached as %s\n",
                     picks.size(), ms_since(tc) / 1000.0, sz_ec ? 0.0 : (double) sz / (1024.0 * 1024.0), comp.c_str());
                auto_companion = comp;
            } else {
                logf("[strata-vk] companion: the BF16 -> F16 pass did not run (%s); the pack runs as it is, %.0f%% "
                     "slower on prefill\n", err.c_str(), 19.0);
            }
        }
    }
    if (!quant_plan_companion_.empty()) {
        // The plan's promoted tensors, written as an ordinary companion: the loader's multi-file path gives the
        // target type its own buffer selection and byte size, which is the point of applying the plan before the load.
        logf("[strata-vk] quant plan companion %s: %zu promoted tensor(s) replace the pack's same-named ones\n",
             quant_plan_companion_.c_str(), quant_plan_res_.promotes.size());
        const char * paths[2] = { model_path.c_str(), quant_plan_companion_.c_str() };
        return llama_model_load_from_splits(paths, 2, mp);
    }
    if (!opt.compat.empty()) {
        // A companion pack: a small GGUF, marked strata.companion=true in its own header, whose tensors replace the
        // base pack's same-named ones.  It is handed over as an extra file, which is the loader's existing multi-file
        // path, so no new API is needed (PERFORMANCE.md section 5.0.1).
        const std::string companion_path = std::filesystem::absolute(opt.compat).string();
        logf("[strata-vk] companion pack %s: its tensors replace the base pack's same-named ones\n", companion_path.c_str());
        const char * paths[2] = { model_path.c_str(), companion_path.c_str() };
        return llama_model_load_from_splits(paths, 2, mp);
    }
    if (!auto_companion.empty()) {
        logf("[strata-vk] companion %s: its F16 tensors replace the pack's same-named BF16 ones\n", auto_companion.c_str());
        const char * paths[2] = { model_path.c_str(), auto_companion.c_str() };
        return llama_model_load_from_splits(paths, 2, mp);
    }
    return llama_model_load_from_file(model_path.c_str(), mp);
}

bool Engine::budget_check(const char * stage) {
    if (!ram_budget_declared_ || ram_budget_soft_ || ram_budget_cap_ == 0) {
        return true;
    }
    const size_t now = engine_process_ram_bytes();
    const size_t allowance = 256ull * 1024ull * 1024ull;
    if (now <= ram_budget_cap_ + allowance) {
        return true;
    }
    logf("[strata-vk] RAM budget exceeded after %s: process %.2f GiB, cap %.2f GiB (over by %.2f GiB). "
         "Set --ram-budget-gib higher, lower --max-context, or STRATA_VK_RAM_BUDGET_SOFT=1 to continue "
         "with the overrun recorded.\n", stage, (double) now / (double) kGiB,
         (double) ram_budget_cap_ / (double) kGiB,
         (double) (now - ram_budget_cap_) / (double) kGiB);
    return false;
}

bool Engine::load(const Options & opt, const NpuPlan & npu) {
    // --mem-audit is the command-line spelling of the same switch; setting it before the model load lets the backend
    // and the ledger agree on one state.
    if (opt.mem_audit) {
#if defined(_WIN32)
        _putenv_s("STRATA_VK_MEM_AUDIT", "1");
#else
        setenv("STRATA_VK_MEM_AUDIT", "1", 1);
#endif
    }
    if (!opt.pack.empty()) {
        // the loader reads this itself, because the tensor table has to know about the pack's files before create_tensor()
        _putenv_s("STRATA_LATENT_PACK", std::filesystem::absolute(opt.pack).string().c_str());
    }
    if (!opt.ple_gguf.empty()) {
        // The PLE/Engram table may be a separate GGUF or a block-compressed .engram container.  Publishing it before
        // the load lets the loader skip a PLE-only shard that is no longer on disk and lets qwen4exp read the sidecar.
        _putenv_s("STRATA_PLE_FILE", std::filesystem::absolute(opt.ple_gguf).string().c_str());
    }
    // The overlay's Engram reader takes its mode from the environment, and it resolves the shard's tables while the
    // model loads, so this has to be published before the load.  `--ple-io` is explicit and wins over an inherited
    // STRATA_PLE_IO; the option's default ("direct") only fills in the variable when nothing else set it.
    if (opt.ple_io_set) {
#if defined(_WIN32)
        _putenv_s("STRATA_PLE_IO", opt.ple_io.c_str());
#else
        setenv("STRATA_PLE_IO", opt.ple_io.c_str(), 1);
#endif
    } else {
        set_env_default("STRATA_PLE_IO", opt.ple_io.c_str());
    }
    opt_ = opt;
    // load_model() filled the latent-pack facts on its own copy; keep the same numbers for the context, the ledger
    // and every later opt_ reader instead of reverting to the skeleton-only sizes.
    fill_latent_pack_facts(opt_);
    if (!opt_.pack.empty()) {
        log_pack_plan(opt_);
    }
    npu_ = npu;
    kv_type_actual_ = "f16";
    // The same decision load_model made from the header: draft only when the switch is on and the pack carries a nextn
    // block or the user named an external head.  Kept here too because the context and the ledger are created below.
    const bool mtp_build     = mtp_supported_by_build();
    const bool mtp_requested = mtp_build && (!opt.mtp.empty() || opt.mtp_in_pack);

    llama_backend_init();
    print_devices(npu, false);

    // --quant-plan / STRATA_VK_QUANT_PLAN: resolve, build the promoted-tensor companion, and publish the codebook,
    // layout and expert-remap variables.  It runs before the model load because the companion's types and the tier
    // tables have to exist before llama.cpp chooses a buffer or builds a graph.  A requested plan that cannot be
    // honoured fails the load; it never degrades to the plan-less model.
    if (!prepare_quant_plan(opt)) {
        return false;
    }

    // A tiered pack is the one layout where the dense class is small enough to read straight into an imported-host arena.
    // Try it by default; if the driver refuses the import (the per-process ceiling is not a fixed number), reload with the
    // ordinary device buffers instead of failing.  An explicit STRATA_VK_HOST_IMPORT always wins and is not retried.
    const bool dense_import_fits = opt_.dense_bytes > 0 && opt_.dense_bytes <= 2 * kGiB &&
                                   placement_avail_ > opt_.dense_bytes;
    if ((opt.expert_tiers == 3 || dense_import_fits) && std::getenv("STRATA_VK_HOST_IMPORT") == nullptr) {
#if defined(_WIN32)
        _putenv_s("STRATA_VK_HOST_IMPORT", "^(?!.*_exps).*$");
#else
        setenv("STRATA_VK_HOST_IMPORT", "^(?!.*_exps).*$", 1);
#endif
        dense_import_auto_ = true;
        logf("[strata-vk] dense host import: trying the arena for non-expert tensors (%s, %.2f GiB)\n",
             opt.expert_tiers == 3 ? "tiered pack" : "dense class fits the import ceiling",
             (double) opt_.dense_bytes / (double) kGiB);
    }

    // The Hy4 text pack carries no rope sections, and a picture needs the M-RoPE layout the projector was trained
    // with.  The four sections are published only for a run that will read pictures, before the model loads: the text
    // path then runs M-RoPE too, and a text-only run never sets the variable and keeps the plain rope and its token
    // stream (port/docs/features/VISION.md).  An explicit value wins.
    if (opt.vision || !opt.mmproj.empty()) {
        set_env_default("STRATA_HY4_ROPE_SECTIONS", "12,10,10,0");
        const char * sections = std::getenv("STRATA_HY4_ROPE_SECTIONS");
        logf("[strata-vk] vision: STRATA_HY4_ROPE_SECTIONS=%s for a pack that names no rope sections\n",
             sections != nullptr ? sections : "12,10,10,0");
    }

    model_ = load_model(opt, npu);
    if (model_ == nullptr && dense_import_auto_) {
        logf("[strata-vk] the dense host import did not fit; retrying with ordinary device buffers\n");
        dense_import_auto_ = false;
#if defined(_WIN32)
        _putenv_s("STRATA_VK_HOST_IMPORT", "");
#else
        unsetenv("STRATA_VK_HOST_IMPORT");
#endif
        model_ = load_model(opt, npu);
    }
    if (model_ == nullptr && npu.active()) {
        // A placement the NPU cannot serve must not cost the user the model.  On this machine its session open fails
        // with 0x80000406 before any tensor moves, which is the case this covers.
        logf("[strata-vk] the NPU could not take the tensors it was given; loading on the %s alone.  `--npu-probe` "
             "reports the device and port/docs/features/NPU.md records what stops it.\n", gpu_backend_name(backend_));
        npu_ = NpuPlan{};
        npu_.requested = npu.requested;
        model_ = load_model(opt, npu_);
    }
    if (model_ == nullptr) {
        logf("[strata-vk] cannot load the model: %s\n", opt.model.c_str());
        return false;
    }
    if (!budget_check("the model load")) {
        return false;
    }
    const double load_ms = ms_since(load_t0_);
    vocab_ = llama_model_get_vocab(model_);
    read_arch(model_, arch_);
    logf("[strata-vk] model loaded in %.1f s: %s, %d layers, n_embd %d, n_ctx_train %d, template %s\n",
        load_ms / 1000.0, arch_.c_str(), llama_model_n_layer(model_), llama_model_n_embd(model_),
        llama_model_n_ctx_train(model_), llama_model_chat_template(model_, nullptr) ? "yes" : "none");
    if (opt.vision || !opt.mmproj.empty()) {
        // Said before any picture is placed: the picture rows' four positions and the text rows' own four come from
        // the rope type the loader settled on, so a pack that ignored the sections shows here and not at a wrong answer.
        const llama_rope_type rope = llama_model_rope_type(model_);
        logf("[strata-vk] vision: text model rope %s\n",
             (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) ? "M-RoPE [t,y,x,z]" : "plain (no pictures)");
    }

    int n_ctx = opt.n_ctx;
    const int train_ctx = llama_model_n_ctx_train(model_);
    if (train_ctx > 0 && n_ctx > train_ctx) {
        logf("[strata-vk] context %d is past the model's training context %d; using %d\n", n_ctx, train_ctx, train_ctx);
        n_ctx = train_ctx;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) n_ctx;
    cp.n_batch         = (uint32_t) std::min(opt.n_batch, n_ctx);
    // The context-creation graph reserve builds attention over [n_ctx, n_ubatch, heads].  On the Vulkan backend without
    // flash attention that tensor is f32, and the default ubatch of 1024 at a 262144-token context asks for tens of GiB;
    // no backend can assign it.  Cap the default ubatch from the context length, and let an explicit --ubatch-size
    // override the cap.  A smaller n_ctx keeps the full batch.
    uint32_t ubatch_cap = cp.n_batch;
    if (opt.gpu != GpuBackend::CPU && opt.n_ubatch == 0) {
        if      (n_ctx >= 65536) ubatch_cap = 16;
        else if (n_ctx >= 32768) ubatch_cap = 32;
        else if (n_ctx >= 16384) ubatch_cap = 64;
        else if (n_ctx >=  8192) ubatch_cap = 128;
    }
    cp.n_ubatch        = opt.n_ubatch > 0 ? std::min((uint32_t) opt.n_ubatch, cp.n_batch)
                                          : std::min(cp.n_batch, ubatch_cap);
    if (cp.n_ubatch != cp.n_batch) {
        logf("[strata-vk] capping the compute batch to %u at a %lld-token context (the non-flash graph reserve is quadratic); --ubatch-size overrides\n",
             cp.n_ubatch, (long long) opt.n_ctx);
    }
    cp.n_seq_max       = (uint32_t) std::max(std::max(1, opt.slots), opt.parallel);
    if (opt.rope_freq_base > 0.0)  cp.rope_freq_base = (float) opt.rope_freq_base;
    if (opt.rope_freq_scale > 0.0) cp.rope_freq_scale = (float) opt.rope_freq_scale;
    if (opt.rope_scaling_type >= 0) cp.rope_scaling_type = (llama_rope_scaling_type) opt.rope_scaling_type;
    // The output tensor is [n_vocab, n_outputs_max] and it is f32: at 248 320 tokens of vocabulary a 2 048-row batch
    // already makes it 2.0 GB, and a 3 072-row ubatch asked for 3.05 GB, which the Vulkan backend refused - the
    // scheduler then found `result_output` (MUL_MAT [248320,3072]) unassigned and aborted on
    // `GGML_ASSERT(*cur_backend_id != -1)` while the context was being created.  This engine never asks for more than
    // one row of logits in a prefill (the last row) and one per sequence in the slot path, so the reserve can be told
    // what the caller actually asks for instead of reserving the whole batch.  16 also covers a speculative verify pass
    // (the sampled token plus a full draft, and the draft length is a measured knob).  llama.cpp grows the output
    // buffer on demand if a batch ever asks for more, so this is a reservation, not a limit on what can be requested.
    cp.n_outputs_max   = std::max(cp.n_seq_max, 16u);
    // The four values that decide whether llama.cpp divides the context among sequences: log them, so a later
    // "n_ctx is not divisible by n_seq_max" can be read against what was actually requested instead of guessed at.
    logf("[strata-vk] context params: n_ctx %u, batch %u, slots %d, parallel %d, n_seq_max %u\n",
         cp.n_ctx, cp.n_batch, opt.slots, opt.parallel, cp.n_seq_max);
    // Keep 20% of the cores (with a one-big-two-small floor) genuinely free: the engine's threadpools are pinned to the rest
    // (plan_affinity in vk-devices.cpp), so a browser and Office always find a core.  The CPU backend is the exception: it runs
    // every node of the graph itself, so it takes the whole big-core class and leaves the little cores to the rest of the
    // machine (plan_cpu_affinity, and PERFORMANCE.md for why the little cores are not worth a barrier wait).
    const bool cpu_backend = opt.gpu == GpuBackend::CPU;
    const AffinityPlan plan = cpu_backend ? plan_cpu_affinity(opt.threads)
                             : opt.perf_cap < 100 ? plan_affinity(opt.perf_cap)
                                                  : plan_cpu_affinity(opt.threads);
    cp.n_threads       = opt.threads > 0 ? std::min(opt.threads, plan.n_threads) : plan.n_threads;
    // Two pools with two jobs.  Decode opens and closes a barrier per node, so it wants one core left for the engine's own main
    // thread and the OS (that is what plan_cpu_affinity's "class minus one" is for, PERFORMANCE.md section 8).  A batch pass does
    // not: it is throughput-bound, its matmuls are long, and the extra core is a straight 5% there (PERFORMANCE.md section 8.3),
    // so the batch pool takes every core in the mask - but never more, or the pool oversubscribes the mask it is pinned to.
    cp.n_threads_batch = cpu_backend && opt.threads <= 0
                       ? (int) plan.cpus.size()
                       : cp.n_threads;
    if (opt.threads_batch > 0) {
        cp.n_threads_batch = opt.threads_batch;
    }
    // The device-side cache for host-resident experts (llama_context_params, upstream's --moe-cache-size).
    if (moe_cache_mib_ > 0) {
        cp.moe_cache_size      = moe_cache_mib_ * 1024ull * 1024ull;
        cp.moe_cache_cpu_share = opt.moe_cache_cpu_share;
    }
    // Flash attention is not a Vulkan feature of this branch: the original kernel cannot execute its K/V scan loop on
    // this Adreno driver (the dispatch never retires and the submit after it fails; see KNOWN-ISSUES), so the
    // implementation is pruned from the backend and `FLASH_ATTN_EXT` is reported unsupported.  Attention runs on the
    // dense / tiled non-flash path.  `--flash-attn` keeps its meaning for a CPU target, where the flash kernel is the
    // oracle; a Vulkan request for it is refused with one line instead of being silently ignored.
    Tri fa_choice = opt.flash_attn;
    if (opt.gpu != GpuBackend::CPU) {
        if (fa_choice == Tri::On) {
            logf("[strata-vk] --flash-attn on is not available on Vulkan: this backend has no flash kernel (see "
                 "KNOWN-ISSUES); using the tiled non-flash attention path\n");
        }
        fa_choice = Tri::Off;
    }
    cp.flash_attn_type = flash_attn(fa_choice);
    // The MTP draft head consumes this context's hidden state row by row, which needs the output buffer reserved at
    // creation (see vk-mtp.cpp).  Unmasked: every row of the verify pass is wanted, indexed by position.
    if (mtp_requested) {
        cp.embeddings_nextn        = true;
        cp.embeddings_nextn_masked = false;
    }
    cp.no_perf         = false;
    cp.offload_kqv     = true;
    cp.op_offload      = true;
    // STRATA_VK_KV_UNIFIED=1 (experiment): llama_context_default_params leaves this false, while every llama.cpp tool that
    // runs more than one sequence goes through common_params, which sets it true.  16384 cells for 2 sequences is what the
    // non-unified cache reports; the question is whether it can serve a second sequence's prompt correctly.
    if (std::getenv("STRATA_VK_KV_UNIFIED") != nullptr) {
        cp.kv_unified = true;
        logf("[strata-vk] kv_unified on: the cache holds one cell pool for every sequence\n");
    }
    // llama.cpp refuses a quantised V cache without flash attention; a request for one must not cost the user the model,
    // so the engine says why and stays on f16.
    // The tiled non-flash attention op dequantises a block-quantised cache (q4_0, q5_0, q5_1, q8_0) inside the kernel,
    // so such a cache no longer needs the flash kernel this driver cannot run.  This is the production path for the
    // hy_v4_flash layout on Vulkan; STRATA_VK_KV_NONFLASH_Q4=0 is the A/B kill switch.  Other architectures keep f16.
    const auto kv_type_of = [](const std::string & name) -> ggml_type {
        return name == "q4_0" ? GGML_TYPE_Q4_0
             : name == "q5_0" ? GGML_TYPE_Q5_0
             : name == "q5_1" ? GGML_TYPE_Q5_1
             : (name == "q8_0" || name == "int8") ? GGML_TYPE_Q8_0
             : name == "f16"  ? GGML_TYPE_F16
                              : GGML_TYPE_COUNT;
    };
    const bool kv_block_quant = opt.kv == "q4_0" || opt.kv == "q5_0" || opt.kv == "q5_1" || opt.kv == "q8_0";
    const char * nonflash_env = std::getenv("STRATA_VK_KV_NONFLASH_Q4");
    const bool nonflash_q4 = (nonflash_env == nullptr || nonflash_env[0] != '0') &&
                             kv_block_quant && opt.gpu != GpuBackend::CPU;
    if (nonflash_q4 && arch_ != "hy_v4_flash") {
        logf("[strata-vk] the non-flash quantised KV path is wired for hy_v4_flash only (this is "
             "%s); staying on f16\n", arch_.c_str());
    } else if (nonflash_q4) {
        logf("[strata-vk] %s KV cache without flash attention: the tiled non-flash op dequantises K/V blocks inside "
             "the kernel (STRATA_VK_KV_NONFLASH_Q4)\n", opt.kv.c_str());
        set_env_default("STRATA_VK_KV_NONFLASH_Q4", "1");
        cp.type_k = kv_type_of(opt.kv);
        cp.type_v = kv_type_of(opt.kv);
        // STRATA_VK_KV_K / STRATA_VK_KV_V: separate K/V cache types for the mixed-precision matrix.  A pack whose cache
        // is K-only (an MLA latent row, V read from the same row) stores one type, so these change the declared type of
        // the side that has no tensor, not the bytes; STRATA_VK_KV_MIX is what gives the caches their own precision.
        if (const char * ek = std::getenv("STRATA_VK_KV_K")) {
            const ggml_type t = kv_type_of(ek);
            if (t != GGML_TYPE_COUNT) { cp.type_k = t; }
        }
        if (const char * ev = std::getenv("STRATA_VK_KV_V")) {
            const ggml_type t = kv_type_of(ev);
            if (t != GGML_TYPE_COUNT) { cp.type_v = t; }
        }
        if (cp.type_k == cp.type_v) {
            kv_type_actual_ = ggml_type_name(cp.type_k);
        } else {
            kv_type_actual_ = std::string(ggml_type_name(cp.type_k)) + "K/" + ggml_type_name(cp.type_v) + "V";
        }
        // The gated q4_0 request is the production configuration, and the measurements say where extra precision buys
        // the most per byte: the MLA rows carry the attention values, the indexer only decides which cells are picked,
        // and the SWA cache is the largest share.  Raise those subsets unless the caller names its own map; the other
        // base types keep their all-cache precision.
        if (opt.kv == "q4_0" && std::getenv("STRATA_VK_KV_MIX") == nullptr) {
            set_env_default("STRATA_VK_KV_MIX", "mla:q8_0,lid:q8_0,swa:q5_1");
        }
        if (const char * mix = std::getenv("STRATA_VK_KV_MIX")) {
            logf("[strata-vk] per-cache precision: %s\n", mix);
        }
    } else if (opt.kv == "q8_0" || opt.kv == "int8" || kv_block_quant) {
        // A quantised K/V cache is read by the flash kernel only; the hy_v4_flash block above is the non-flash path that
        // dequantises a q4_0 cache inside the tiled attention op.  Everything else stays on f16 and says why.
        if (cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            logf("[strata-vk] a %s KV cache needs flash attention, which this backend does not run (see KNOWN-ISSUES); "
                 "staying on f16\n", opt.kv.c_str());
        } else {
            cp.type_k = kv_type_of(opt.kv);
            cp.type_v = kv_type_of(opt.kv);
            kv_type_actual_ = opt.kv == "q4_0" ? "q4_0" : opt.kv == "q5_0" ? "q5_0"
                            : opt.kv == "q5_1" ? "q5_1" : "q8_0";
        }
    }

    if (opt.lookup_max_t > 0) {
        lookup_m_ = std::min(opt.lookup_max_t, 16);   // the verify batch is one row wider; keep it bounded
    }
    if (const char * e = std::getenv("STRATA_VK_LOOKUP_NM")) {
        int n = 0, m = 0;
        const std::string s = e;
        const size_t comma = s.find(',');
        if (comma != std::string::npos && parse_int(s.substr(0, comma).c_str(), n) &&
            parse_int(s.c_str() + comma + 1, m) && n > 0 && m > 0) { lookup_n_ = n; lookup_m_ = m; }
    }
    // Speculation has to be able to drop the suffix a rejected draft wrote.  A full-attention cache always can; a
    // recurrent or hybrid cache needs per-token snapshots, requested here, and llama.cpp clamps the request to 0 for an
    // architecture that cannot roll back - which is why the gate below reads the resolved value instead of guessing.
    // Only a recurrent or hybrid cache needs per-token snapshots to roll a rejected draft back; a full-attention cache
    // can drop a suffix on its own.  Requesting the ring unconditionally made --lookup cost ~8% on models that never use
    // it (35B-A3B: 40.5 -> 37.2 tok/s with zero drafts), so the request follows the model's kind instead of the flag.
    const bool model_needs_rollback = llama_model_is_recurrent(model_) || llama_model_is_hybrid(model_);
    // Only a drafter that can actually run earns the rollback ring: a bare --mtp that cannot load a head (vk-mtp.h:31-34), or
    // an --lookup left on Auto, otherwise pays for it and drafts nothing.  Measured at about 2 ms per token when it was paid.
    const bool mtp_runnable = mtp_requested;
    // The Vulkan gated-delta-net kernel implements the replay inputs (test-backend-ops -p 'n_pend=' is 17/17 against
    // the CPU), and qwen4exp's convolution builder delegates to the shared replay builder while the ring is on, so both
    // backends qualify.  A backend without any replay support still skips the ring and says so below.
    const bool ring_supported = backend_ == GpuBackend::Vulkan || backend_ == GpuBackend::CPU;
    if ((opt.lookup == Tri::On || mtp_runnable) && model_needs_rollback && ring_supported) {
        cp.n_rs_seq = (uint32_t) std::max(lookup_m_, 4);
    } else if ((opt.lookup == Tri::On || mtp_runnable) && model_needs_rollback) {
        logf("[strata-vk] %s: the recurrent replay speculation needs is not available here (the CPU and Vulkan backends "
             "implement it), so --lookup/--mtp speculation is off\n", arch_.c_str());
    }

    logf("[strata-vk] creating a %d-token context (batch %u, %d threads, kv %s) ...\n",
         n_ctx, cp.n_batch, cp.n_threads, opt.kv.c_str());
    Clock::time_point t0 = Clock::now();
    static EvalDumpState eval_state;
    // STRATA_VK_ROUTER_TRACE: the H9 instrument, ids only.  It is matched first so a stray STRATA_VK_EVAL cannot turn a
    // trace request into a checksum dump; the two are not combined because they read different node sets.
    const char * router_trace = std::getenv("STRATA_VK_ROUTER_TRACE");
    if (router_trace != nullptr && router_trace[0] != '\0') {
        if (eval_state.trace != nullptr) {
            std::fclose(eval_state.trace);
            eval_state.trace = nullptr;
        }
        eval_state.trace = std::fopen(router_trace, "wb");
        if (eval_state.trace == nullptr) {
            logf("[strata-vk] STRATA_VK_ROUTER_TRACE=%s: cannot open for writing; no router ids captured\n", router_trace);
        } else {
            static const char hdr[8] = { 'H', '9', 'R', 'T', 1, 0, 0, 0 };
            eval_state.trace_failed = false;   // a previous load's capture may have stopped on a short write
            // The header is checked before the callback is installed: a file that cannot take eight bytes cannot take
            // a run's records, and installing the capture over it would only produce a longer broken file.
            if (std::fwrite(hdr, 1, sizeof(hdr), eval_state.trace) != sizeof(hdr) ||
                std::fflush(eval_state.trace) != 0) {
                logf("[strata-vk] STRATA_VK_ROUTER_TRACE=%s: cannot write the header; no router ids captured\n", router_trace);
                std::fclose(eval_state.trace);
                eval_state.trace = nullptr;
                eval_state.trace_failed = true;
            } else {
                eval_state.trace_path = router_trace;
                eval_state.filter = "ffn_moe_topk";
                cp.cb_eval = eval_dump_cb;
                cp.cb_eval_user_data = &eval_state;
                logf("[strata-vk] STRATA_VK_ROUTER_TRACE=%s: capturing ffn_moe_topk ids; this is a trace, not a timing run "
                     "(an observed node is its own scheduler split)\n", router_trace);
                if (std::getenv("STRATA_VK_EVAL") != nullptr) {
                    logf("[strata-vk] STRATA_VK_ROUTER_TRACE replaces STRATA_VK_EVAL for this run\n");
                }
            }
        }
    } else if (const char * e = std::getenv("STRATA_VK_EVAL")) {
        // "all" is the portable way to ask for every node: an empty environment value disappears in most shells, so
        // the word stands in for the empty filter the callback treats as "match everything".
        eval_state.filter = std::strcmp(e, "all") == 0 ? std::string() : std::string(e);
        cp.cb_eval = eval_dump_cb;
        cp.cb_eval_user_data = &eval_state;
    } else if (std::getenv("STRATA_VK_EVAL_GRAPH") != nullptr) {
        // Structure only: walk every node, read nothing back (see eval_dump_cb).
        eval_state.filter = "*";
        cp.cb_eval = eval_dump_cb;
        cp.cb_eval_user_data = &eval_state;
    }
    if (!host_experts_ && moe_cache_mib_ > 0) {
        logf("[strata-vk] expert cache unused: the experts stay on the device (no host-resident experts)\n");
        moe_cache_mib_ = 0;
    }
    if ((opt.expert_cache_auto || moe_cache_auto_) && opt.expert_tiers == 0 && host_experts_ && !partial_experts_ &&
        opt.gpu != GpuBackend::CPU && !devices_.empty() && devices_.front() != nullptr) {
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(devices_.front(), &free_bytes, &total_bytes);
        // Upstream's rule is free VRAM minus a fixed 700 MiB reserve, but this path allocates the KV cache later and
        // it grows with --max-context.  Keep the estimated KV bytes (a full-attention upper bound; hybrid layers need
        // less) plus a graph allowance instead, so a long-context run cannot have its KV memory eaten by the cache.
        const int64_t n_layer   = llama_model_n_layer(model_);
        const int64_t n_head    = llama_model_n_head(model_);
        const int64_t n_head_kv = llama_model_n_head_kv(model_);
        const int64_t n_embd    = llama_model_n_embd(model_);
        const double  head_dim  = n_head > 0 ? (double) n_embd / (double) n_head : (double) n_embd;
        const double  kv_elem   = opt.kv == "f16" ? 2.0 : (opt.kv == "q8_0" ? 1.0625 : 0.5625);
        const double  kv_bytes  = 2.0 * (double) n_layer * (double) n_ctx * (double) n_head_kv * head_dim * kv_elem;
        const size_t  graph     = 512ull * 1024ull * 1024ull;
        const size_t  safety    = 1024ull * 1024ull * 1024ull;   // the plan's estimate is a lower bound; a short fall crashes the first submit
        const size_t  floor     = 700ull * 1024ull * 1024ull;
        const size_t  extra     = opt.vram_reserve_mib * 1024ull * 1024ull;
        const size_t  reserve   = std::max(floor, (size_t) kv_bytes + graph + safety + extra);
        const size_t  mib       = free_bytes > reserve ? (free_bytes - reserve) / (1024ull * 1024ull) : 0;
        if (mib > 0) {
            moe_cache_mib_ = mib;
            if (opt.resident_budget_gib > 0) {
                const size_t cap = opt.resident_budget_gib * 1024;
                if (moe_cache_mib_ > cap) {
                    moe_cache_mib_ = cap;
                    logf("[strata-vk] expert cache auto capped by --resident-budget-gib: %zu MiB\n", moe_cache_mib_);
                }
            }
            logf("[strata-vk] expert cache auto: %zu MiB (device reports %.2f GiB free; %.2f GiB kept for KV/graph%s)\n",
                 moe_cache_mib_, (double) free_bytes / (1024.0 * 1024.0 * 1024.0),
                 (double) reserve / (1024.0 * 1024.0 * 1024.0),
                 extra > 0 ? " and --vram-reserve-mib" : "");
        } else {
            moe_cache_mib_ = 0;
            logf("[strata-vk] expert cache auto: no room (device reports %.2f GiB free, %.2f GiB needed for KV/graph)\n",
                 (double) free_bytes / (1024.0 * 1024.0 * 1024.0), (double) reserve / (1024.0 * 1024.0 * 1024.0));
        }
    } else if (opt.expert_cache_mib > 0 && moe_cache_mib_ > 0) {
        logf("[strata-vk] expert cache: %zu MiB (host-resident experts)\n", moe_cache_mib_);
    }
    ctx_ = llama_init_from_model(model_, cp);
    if (ctx_ == nullptr) {
        logf("[strata-vk] cannot create the context\n");
        return false;
    }
    if (!budget_check("context creation")) {
        return false;
    }
    n_ctx_ = (int) llama_n_ctx(ctx_);
    n_embd_ = (int) llama_model_n_embd(model_);
    {
        // A picture row needs one position, or four for an M-RoPE model ([t,y,x,z]); the serve layer refuses a `.sve`
        // record without the image grid on a model that needs four.
        const llama_rope_type rope = llama_model_rope_type(model_);
        n_pos_per_embd_ = (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) ? GGML_MROPE_SECTIONS : 1;
    }
    if (!batch_.init(ctx_)) {
        logf("[strata-vk] cannot allocate the decode batch\n");
        return false;
    }
    batch_cap_ = (int) cp.n_batch;
    // --parallel N: one KV sequence per slot, and each slot's cache is the context divided by the sequence count that
    // llama.cpp actually settled on (it rounds n_ctx down to a multiple of n_seq_max * 256).
    // --parallel N (serve) and --batch-slots N (the bench) are the same machinery: both size the request slots and both
    // feed n_seq_max, so either flag has to create the slots.  Only --parallel used to, which left `--batch-slots 64
    // --serve` advertising `batch_slots=0` and made multi-slot serving unreachable from serve/server.py.
    const int serve_slots = std::max(opt.parallel, opt.slots);
    if (serve_slots > 1) {
        const int seq = (int) std::max(1u, llama_n_seq_max(ctx_));
        slot_st_.resize((size_t) serve_slots);
        slot_ctx_ = n_ctx_ / seq;
        logf("[strata-vk] %d request slots, %d tokens of cache each (batch %d)\n", serve_slots, slot_ctx_,
             batch_cap_);
        // Correct and worth it: one step per slot over one copy of the weights measures 30.5 tok/s aggregate at 32
        // slots and 33.6 at 64, against 10.25 for a single stream (PERFORMANCE.md 5.3).  The old note here said the
        // opposite; the cooperative expert matmul is what changed it.
        logf("[strata-vk] %d slots: serve/server.py uses them when it reads batch_slots>=2\n", serve_slots);
    }
    // `llama_n_rs_seq` reports what was actually configured: 0 means the architecture cannot roll back, or the request
    // was clamped away, and only then does speculation become impossible.
    spec_ok_ = !model_needs_rollback || llama_n_rs_seq(ctx_) > 0;
    if (const char * e = std::getenv("STRATA_VK_LOOKUP")) {
        if (std::strcmp(e, "0") == 0) spec_ok_ = false;
    }
    if (spec_ok_ && opt.lookup != Tri::Off) {
        logf("[strata-vk] prompt lookup on: %d-gram, up to %d drafted tokens, greedy requests only (rollback ring %u)\n",
             lookup_n_, lookup_m_, llama_n_rs_seq(ctx_));
    }
    logf("[strata-vk] context ready in %.1f s (%d tokens)\n", ms_since(t0) / 1000.0, n_ctx_);

    // A mapped pack is page-cold, and the first graph pays for it: one 11 MB tensor reads at 23 MB/s the first time and
    // at cache speed afterwards, which made the first decode step 3.35 s against a 99.8 ms steady state (the same op
    // measured 96 x 4985 us, then 96 x 2.5 us). One single-token forward here moves that into the load, where a slow
    // start is expected, instead of leaving the user's first token to wait for the disk.
    if (getenv("STRATA_VK_NO_WARMUP") == nullptr) {
        const Clock::time_point tw = Clock::now();
        llama_token warm = llama_vocab_bos(vocab_);
        if (warm == LLAMA_TOKEN_NULL || warm < 0) {
            warm = 0;
        }
        // One forward, single token: it walks every layer's weights, so it faults in the whole mapped pack. A
        // multi-token forward would also warm the cooperative mat-mat pipelines, but it leaves a hybrid model's memory
        // in a state the next decode rejects (M-RoPE asserts on the position order even after llama_memory_clear), so
        // the first real prefill keeps paying for its pipelines once per process.
        batch_.clear();
        batch_.logits(batch_.token(warm, 0, 0), true);
        if (batch_.decode() == 0) {
            llama_memory_clear(llama_get_memory(ctx_), true);
            logf("[strata-vk] warmed the decode graph in %.2f s (page faults on the mapped pack, now part of the load)\n",
                 ms_since(tw) / 1000.0);
        } else {
            logf("[strata-vk] warmup forward failed, the first token will pay for the page faults\n");
        }
        batch_.clear();

    }

    // The prefill graph takes different pipelines from a decode step, and the first real prompt compiles them: a six
    // token prompt spent 2.4 s on its first run after the decode warmup above. A multi-token forward in this context
    // leaves a hybrid model's memory in a state the next decode rejects (M-RoPE asserts on the position order even
    // after llama_memory_clear), so the pipelines are warmed in a throwaway context instead: the pipeline cache belongs
    // to the device, the context only supplies a graph, and this one is created small enough to cost nothing.
    if (getenv("STRATA_VK_NO_WARMUP") == nullptr) {
        const Clock::time_point tw = Clock::now();
        llama_context_params wcp = cp;
        // One sequence, and a context that is already a multiple of 256: `n_ctx_seq` is `n_ctx / n_seq_max` padded up to
        // 256, so 16 tokens over 32 sequences became an 8192-token context. `n_outputs_max` also defaults to `n_batch`,
        // while every decode reserves `max(n_outputs, n_seq_max)` rows, so the 32 sequences of a batched run asserted
        // here against this 16-token batch.
        wcp.n_ctx     = 256;
        wcp.n_seq_max = 1;
        wcp.n_batch   = 16;
        wcp.n_ubatch  = 16;
        wcp.moe_cache_size = 0;   // the cache belongs to the real context's budget
        llama_context * wctx = llama_init_from_model(model_, wcp);
        if (wctx != nullptr) {
            Batch wb;
            wb.init(wctx);
            llama_token tok = llama_vocab_bos(vocab_);
            if (tok == LLAMA_TOKEN_NULL || tok < 0) {
                tok = 0;
            }
            for (int i = 0; i < 16; ++i) {
                wb.logits(wb.token(tok, (llama_pos) i, 0), i == 15);
            }
            if (wb.decode() == 0) {
                logf("[strata-vk] warmed the prefill pipelines in %.2f s (a throwaway 16-token context)\n",
                     ms_since(tw) / 1000.0);
            } else {
                logf("[strata-vk] prefill warmup forward failed, the first prompt will compile its pipelines\n");
            }
            wb.free();
            llama_free(wctx);
        } else {
            logf("[strata-vk] no prefill warmup: the throwaway context did not fit\n");
        }
    }

    // The MTP head drafts the next tokens from this model's hidden state.  Without one the engine is complete and simply
    // does not speculate; with one that cannot load it says why and runs on.
    if ((!opt.mtp.empty() || opt.mtp_in_pack) && !mtp_build) {
        logf("[strata-vk] MTP: drafting measures slower than plain decoding on this GPU (5.8 against 7.0 tok/s on the "
             "27B, 11.9 against 36.2 on the 35B-A3B); running without drafts (set STRATA_VK_MTP=1 to use it anyway)\n");
    }
    if (mtp_requested && ring_supported) {
        // The head runs on the target's own backend by default (the shared nextn layer; its context disables
        // flash attention - a few tokens per step do not pay for it, and Vulkan has no flash kernel).  When the target is
        // on the GPU, STRATA_VK_MTP_CPU_HEAD=1 moves the head to a separate CPU model instead, which is slower but keeps
        // the GPU's memory and sync out of the path.  That separate model needs its own nextn-only file: the in-pack
        // block belongs to the target model, which is already placed on the GPU.
        const bool cpu_head = backend_ != GpuBackend::CPU && std::getenv("STRATA_VK_MTP_CPU_HEAD") != nullptr;
        if (cpu_head && opt.mtp.empty()) {
            logf("[strata-vk] MTP: STRATA_VK_MTP_CPU_HEAD needs an external nextn-only head (--mtp FILE); the in-pack "
                 "block runs natively on %s\n", gpu_backend_name(backend_));
        }
        const bool want_cpu_head = cpu_head && !opt.mtp.empty();
        bool ok = false;
        if (want_cpu_head) {
            if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
                ggml_backend_dev_t head_devices[2] = { cpu, nullptr };
                ok = mtp_.load(ctx_, opt.mtp, n_ctx, cp.n_threads, head_devices, GGML_TYPE_F16, GGML_TYPE_F16);
            }
        } else if (llama_model_n_layer_nextn(model_) > 0) {
            // The target's own cache type: a q4_0 run gets the production non-flash map here too, instead of an f16
            // draft cache twice the size of the one layer it holds.  The window inside Mtp caps the cells.
            ok = mtp_.load(ctx_, "", n_ctx, cp.n_threads, nullptr, cp.type_k, cp.type_v);
        }
        if (!ok) {
            logf("[strata-vk] MTP: %s (running without drafts)\n", mtp_.status());
        } else if (want_cpu_head) {
            logf("[strata-vk] MTP: head on the CPU beside the %s target (hybrid)\n", gpu_backend_name(backend_));
        } else {
            logf("[strata-vk] MTP: head ready on the model's nextn layer (%s)\n", gpu_backend_name(backend_));
        }
    }
    if (!budget_check("the MTP head")) {
        return false;
    }
    mem_audit_snapshot("load", ctx_, model_, opt_, kv_type_actual_.c_str(),
                       mtp_.ready() ? mtp_.context() : nullptr);
    return true;
}

std::vector<llama_token> Engine::tokenize(const std::string & text) const {
    std::vector<llama_token> out;
    if (vocab_ == nullptr) return out;
    const bool add_special = llama_vocab_get_add_bos(vocab_);
    out.resize(text.size() + 8);
    int n = llama_tokenize(vocab_, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, true);
    if (n < 0) {
        out.resize((size_t) -n);
        n = llama_tokenize(vocab_, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, true);
    }
    out.resize(n > 0 ? (size_t) n : 0);

    if (std::getenv("STRATA_HY4_TRACE") != nullptr) {
        const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
        std::string ids;
        for (size_t i = 0; i < out.size(); ++i) {
            ids += std::to_string(out[i]) + (i + 1 < out.size() ? "," : "");
            if (out[i] < 0 || out[i] >= n_vocab) {
                ids += "(<-- outside the " + std::to_string(n_vocab) + " entry vocabulary)";
            }
        }
        logf("[strata-vk] tokenized %zu bytes into %zu ids: %s\n", text.size(), out.size(), ids.c_str());
    }
    return out;
}

std::string detokenize_ids(const llama_vocab * vocab, const std::vector<llama_token> & ids) {
    std::string out;
    if (vocab == nullptr) return out;
    for (const llama_token id : ids) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, id, buf, (int) sizeof(buf), 0, true);
        if (n < 0) {
            std::vector<char> big((size_t) -n);
            const int m = llama_token_to_piece(vocab, id, big.data(), (int) big.size(), 0, true);
            if (m > 0) {
                out.append(big.data(), (size_t) m);
            }
            continue;
        }
        out.append(buf, (size_t) n);
    }
    return out;
}

std::string Engine::detokenize(const std::vector<llama_token> & ids) const {
    return detokenize_ids(vocab_, ids);
}

} // namespace strata


