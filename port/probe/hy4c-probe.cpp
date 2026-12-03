// hy4c-probe.cpp - run one Hy4c MUL_MAT on the CPU backend and on a device backend, and compare element by element.
//
// The four Hy4c types are codes-only: a tensor is useless without its companion `<name>.scale` plane, so this tool
// installs a deterministic codebook, fills a weight with deterministic codes and scales, binds the scale plane the way
// llama-model-loader does, and runs the same MUL_MAT on both backends.
//
// The activation is built so the q8_1 staging is exact: each 32-value block peaks at 127 * 2^p (its own p) and the
// other values are integer multiples of 2^p, so the kernel's per-block `d = amax/127` is exactly 2^p and `round(v/d)` is
// that integer.  The device result must then equal the f32 CPU reference to float rounding; a wrong code, codebook,
// scale or packed q8_1 offset shows up as a large mismatch (or a NaN) instead of quantisation noise.
//
//   hy4c-probe --type csq8 --k 1536 --m 64 --n 32
//   hy4c-probe --type vq4_64 --backend Vulkan0 --k 1024 --m 32 --n 32
//   hy4c-probe --type csq8 --k 3072 --m 1024 --n 1 --from-file PACK.gguf --codes-offset N --scales-offset N
//   hy4c-probe --type csq4 --ids --experts 8 --use 2 --k 1536 --m 64 --n 4
//   hy4c-probe --type vq4_64 --ids --experts 8 --use 4 --act-rows 4 --k 1536 --m 64 --n 2
//   hy4c-probe --type csq4 --ids --experts 16 --use 16 --k 1536 --m 1536 --n 1 --repeat 300 --q8
//       --affine-csq4 -1.743658 1.221945
//   hy4c-probe --type csq8 --levels 8 --k 3072 --m 64 --n 4
//   hy4c-probe --type csq8 --codebook "-2.6749678,-1.6663911,-0.9345680,-0.3000565,0.3090295,0.9419363,1.6768889,2.6878531" --levels 8 --k 3072 --m 64 --n 4
//   hy4c-probe --type csq8 --levels "-127,-79,-44,-14,15,45,79,127" --level-q 0.021164197621383066 --k 3072 --m 64 --n 4
//
// --q8 measures the uniform-codebook integer-dot variant: the f32 activation tensor is filled with packed q8_1 staging
// (the shader reads those bytes) and STRATA_VK_HY4C_DP4A selects the pipeline.  --affine-csq4/--affine-csq8 install the
// straight codebook level(k) = a + s*k the pack was fitted with (port/tools/hy4-uniform-nmse.py prints both).
//
// --levels installs the int8-level codebook P0.4/Q2 needs (`--int8-levels` is the same option).  `--levels 8` (csq8)
// or `--levels 4` (csq4) fits an integral table ([-127,127], gcd 1) to the type's current f32 table with the H21
// least-squares integer fit; a comma-separated list installs that explicit table instead (the future int8 pack's
// levels, e.g. the chosen tables in `int8-level-probe.json`).  The level quantum q is folded into every block scale, so
// a decoded weight is `level[code] * (scale * q)` and the scalar path is compared against the same table.  Without
// --level-q the q is fitted to the table being replaced; --level-q sets it instead (the pack's `d_multiplier` when
// emulating the conversion on the current pack's scales, or 1 when a real int8 pack's `.scale` plane already carries the
// quantum).  --codebook replaces the requested CSQ type's f32 table (for a real pack's codebook) without touching the
// other three tables.  --levels cannot be combined with --q8: the dp4a shader reads the uniform line
// `codebook[0] + (codebook[1] - codebook[0]) * k`, not an arbitrary table (H21 section 1).  The default path is
// unchanged: the synthetic/affine f32 tables and the same correctness/timing comparison.
//
// The --ids form is the routed-expert shape: the weight is a 3-D stack [k, m, experts], the activation is
// [k, act_rows, n] and the ids tensor is [use, n], exactly what the MoE graph builds for MUL_MAT_ID.  act_rows is 1
// for the gate/up projections and `use` for the down projection, where every slot reads its own activation row.  The
// `--from-file` form instead reads the codes and the `<name>.scale` plane of a real pack tensor (the absolute offsets
// are the ones the GGUF header gives), so the comparison covers the pack's own data and not only synthetic blocks.
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ggml-quants.h is internal to the ggml tree; these two are GGML_API and the probe only needs the C entry points.
extern "C" {
void ggml_hy4c_set_codebooks(const float * csq8, const float * csq4, const float * vq4_128, const float * vq4_64);
void ggml_hy4c_bind_scales(const char * name, const void * codes, size_t n_blocks, const float * scales,
                           size_t nb_row, size_t blk_bytes);
void ggml_hy4c_reset_scales(void);
}

namespace {

constexpr int64_t QK = 512;   // QK_HY4C

struct inputs {
    std::vector<uint8_t> codes;
    std::vector<float>   scales;
    std::vector<float>   activations;
    // --q8: block_q8_1_x4_packed128 staging bytes, laid over the same f32 tensor.  The kernel switch is
    // STRATA_VK_HY4C_DP4A; this buffer is what the shader reads instead of the f32 values.
    std::vector<uint8_t> q8;
};

int type_from_name(const std::string & name) {
    if (name == "csq8")    return GGML_TYPE_CSQ8;
    if (name == "csq4")    return GGML_TYPE_CSQ4;
    if (name == "vq4_128") return GGML_TYPE_VQ4_128;
    if (name == "vq4_64")  return GGML_TYPE_VQ4_64;
    return -1;
}

// The pack's CSQ codebooks are fitted tables; --affine-csq4/--affine-csq8 install the straight line the uniform probe
// wants instead, level(k) = a + s*k.  Defaults are the synthetic affine tables this probe has always used.  The
// codebook lives here rather than in ggml because the probe is its only writer.
struct codebook_tables {
    float csq8[8];
    float csq4[4];
    float vq4_128[128 * 4];
    float vq4_64[64 * 4];
};

void build_codebooks(codebook_tables & cb, const float * affine4, const float * affine8) {
    if (affine8 != nullptr) {
        for (int i = 0; i < 8; ++i) cb.csq8[i] = affine8[0] + affine8[1] * (float) i;
    } else {
        for (int i = 0; i < 8; ++i) cb.csq8[i] = (float) (i - 3.5) / 40.0f;
    }
    if (affine4 != nullptr) {
        for (int i = 0; i < 4; ++i) cb.csq4[i] = affine4[0] + affine4[1] * (float) i;
    } else {
        for (int i = 0; i < 4; ++i) cb.csq4[i] = (float) (i - 1.5) / 40.0f;
    }
    for (int i = 0; i < 128 * 4; ++i) cb.vq4_128[i] = (float) ((i % 37) - 18) / 100.0f;
    for (int i = 0; i < 64 * 4; ++i)  cb.vq4_64[i]  = (float) ((i % 29) - 14) / 100.0f;
}

// The int8-level table and the quantum it was fitted with: weight = level[code] * (block_scale * q).
struct level_plan {
    bool   enabled = false;
    int    n = 0;
    int    levels[8] = { 0 };
    int    max_abs_level = 0;
    int    distinct = 0;
    double q = 1.0;
    bool   q_from_cli = false;
    bool   fitted = false;
    double cb_nmse = 0.0;
    double cb_cos = 0.0;
    double cb_max_abs = 0.0;
    double cb_max_rel = 0.0;
};

// One list of numbers, comma and/or whitespace separated: `4`, `8`, `-127,-79,...`, `-1.74 1.22`.
bool parse_numbers(const std::string & text, std::vector<double> & out) {
    const char * p = text.c_str();
    while (*p != '\0') {
        if (*p == ',' || std::isspace((unsigned char) *p)) {
            ++p;
            continue;
        }
        char * end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p) {
            return false;
        }
        out.push_back(v);
        p = end;
    }
    return !out.empty();
}

// H21's level fit (port/tools/h21-i8-probe.py `int8_levels`): least-squares q for the current integer levels, then
// |level| <= 127 and gcd 1 enforced by folding the common factor back into q.  `std::nearbyint` is the default
// round-half-to-even, the same rounding numpy uses.
bool fit_level_table(const double * c, int n, int * levels, double & q, std::string & why) {
    double amax = 0.0;
    for (int i = 0; i < n; ++i) {
        amax = std::max(amax, std::fabs(c[i]));
    }
    if (!(amax > 0.0) || !std::isfinite(amax)) {
        why = "the f32 table is all zero or not finite";
        return false;
    }
    q = amax / 127.0;
    for (int it = 0; it < 32; ++it) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n; ++i) {
            const int v = (int) std::nearbyint(c[i] / q);
            num += c[i] * (double) v;
            den += (double) v * (double) v;
        }
        if (den == 0.0) {
            break;
        }
        const double q2 = num / den;
        if (!(q2 > 0.0) || !std::isfinite(q2) || q2 == q) {
            break;
        }
        q = q2;
    }
    for (int i = 0; i < n; ++i) {
        levels[i] = (int) std::nearbyint(c[i] / q);
    }
    int max_abs = 0;
    for (int i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::abs(levels[i]));
    }
    while (max_abs > 127) {
        q *= 2.0;
        if (!(q > 0.0) || !std::isfinite(q)) {
            why = "the level fit overflowed";
            return false;
        }
        max_abs = 0;
        for (int i = 0; i < n; ++i) {
            levels[i] = (int) std::nearbyint(c[i] / q);
            max_abs = std::max(max_abs, std::abs(levels[i]));
        }
    }
    int g = 0;
    for (int i = 0; i < n; ++i) {
        g = std::gcd(g, std::abs(levels[i]));
    }
    if (g > 1) {
        for (int i = 0; i < n; ++i) {
            levels[i] /= g;
        }
        q *= (double) g;
    }
    if (!(q > 0.0) || !std::isfinite(q)) {
        why = "the fitted quantum is not positive and finite";
        return false;
    }
    return true;
}

double least_squares_q(const double * c, const int * levels, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        num += c[i] * (double) levels[i];
        den += (double) levels[i] * (double) levels[i];
    }
    return den > 0.0 ? num / den : 0.0;
}

// What the integral table costs against the f32 table it replaces: level*q against the original levels.
void measure_level_table(const double * c, level_plan & plan) {
    double ref2 = 0.0, back2 = 0.0, cross = 0.0, err2 = 0.0;
    plan.cb_max_abs = 0.0;
    plan.cb_max_rel = 0.0;
    plan.max_abs_level = 0;
    plan.distinct = 0;
    for (int i = 0; i < plan.n; ++i) {
        const double back = (double) plan.levels[i] * plan.q;
        const double err = back - c[i];
        ref2 += c[i] * c[i];
        back2 += back * back;
        cross += back * c[i];
        err2 += err * err;
        plan.cb_max_abs = std::max(plan.cb_max_abs, std::fabs(err));
        plan.cb_max_rel = std::max(plan.cb_max_rel, std::fabs(err) / std::max(std::fabs(c[i]), 1e-12));
        plan.max_abs_level = std::max(plan.max_abs_level, std::abs(plan.levels[i]));
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            seen = seen || plan.levels[j] == plan.levels[i];
        }
        if (!seen) {
            ++plan.distinct;
        }
    }
    plan.cb_nmse = ref2 > 0.0 ? err2 / ref2 : 0.0;
    plan.cb_cos = (back2 > 0.0 && ref2 > 0.0) ? cross / std::sqrt(back2 * ref2) : 0.0;
}

// `arg` is either a level count (fit the current f32 table) or the explicit integral table.  The plan's table is
// written over the type's f32 codebook and is what both backends decode.
bool make_level_plan(ggml_type type, codebook_tables & cb, const std::string & arg, bool has_q, double q_cli,
                     level_plan & plan, std::string & why) {
    const bool csq8 = type == GGML_TYPE_CSQ8;
    const int n = csq8 ? 8 : 4;
    double c[8];
    for (int i = 0; i < n; ++i) {
        c[i] = csq8 ? (double) cb.csq8[i] : (double) cb.csq4[i];
    }

    std::vector<double> vals;
    if (!parse_numbers(arg, vals)) {
        why = "cannot parse the level list";
        return false;
    }

    plan.enabled = true;
    plan.n = n;
    if (vals.size() == 1 && (vals[0] == 4.0 || vals[0] == 8.0)) {
        if (has_q) {
            why = "--level-q takes the quantum of an explicit table, not a fitted one";
            return false;
        }
        if ((int) vals[0] != n) {
            why = std::string("the ") + (csq8 ? "csq8" : "csq4") + " code has " + std::to_string(n) +
                  " levels; --levels " + std::to_string((int) vals[0]) + " is the other type";
            return false;
        }
        plan.fitted = true;
        if (!fit_level_table(c, n, plan.levels, plan.q, why)) {
            return false;
        }
    } else {
        if ((int) vals.size() != n) {
            why = "expected " + std::to_string(n) + " integral levels for " + (csq8 ? "csq8" : "csq4") +
                  ", found " + std::to_string(vals.size());
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(vals[i]) || vals[i] != std::floor(vals[i])) {
                why = "level " + std::to_string(vals[i]) + " is not an integer";
                return false;
            }
            if (vals[i] < -127.0 || vals[i] > 127.0) {
                why = "level " + std::to_string(vals[i]) + " is outside [-127, 127]";
                return false;
            }
            plan.levels[i] = (int) vals[i];
        }
        int max_abs = 0;
        for (int i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(plan.levels[i]));
        }
        if (max_abs == 0) {
            why = "all levels are zero";
            return false;
        }
        plan.q_from_cli = has_q;
        plan.q = has_q ? q_cli : least_squares_q(c, plan.levels, n);
        if (!(plan.q > 0.0) || !std::isfinite(plan.q)) {
            why = "the level quantum is not positive and finite";
            return false;
        }
        int g = 0;
        for (int i = 0; i < n; ++i) {
            g = std::gcd(g, std::abs(plan.levels[i]));
        }
        if (g > 1) {
            for (int i = 0; i < n; ++i) {
                plan.levels[i] /= g;
            }
            plan.q *= (double) g;
        }
    }

    measure_level_table(c, plan);
    if (csq8) {
        for (int i = 0; i < 8; ++i) cb.csq8[i] = (float) plan.levels[i];
    } else {
        for (int i = 0; i < 4; ++i) cb.csq4[i] = (float) plan.levels[i];
    }
    return true;
}

void print_level_plan(const level_plan & plan, const char * type_name) {
    std::printf("[int8] %s: %s %d integral levels [", type_name, plan.fitted ? "fitted" : "explicit", plan.n);
    for (int i = 0; i < plan.n; ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", plan.levels[i]);
    }
    std::printf("]  gcd 1  distinct %d  max |L| %d  q=%.12g%s\n", plan.distinct, plan.max_abs_level, plan.q,
                plan.q_from_cli ? " (from --level-q)" : "");
    if (plan.q_from_cli) {
        std::printf("[int8] codebook vs the installed f32 table: not measured (q is external, so the fit is not implied)\n");
    } else {
        std::printf("[int8] codebook vs the installed f32 table: nmse %.3e  cos %.9f  max_abs %.3e  max_rel %.3e\n",
                    plan.cb_nmse, plan.cb_cos, plan.cb_max_abs, plan.cb_max_rel);
    }
}

// One backend, one MUL_MAT, read back.  `repeat` builds that many nodes over the same weight/activation and submits
// them as one graph, so the timed pass measures the kernel and its dispatch without the CPU graph build.
bool run(const char * backend_name, ggml_type type, int64_t k, int64_t m, int64_t n, int64_t batch,
         const inputs & in, std::vector<float> & out, int64_t repeat = 1, double * gpu_ms = nullptr,
         bool q8_staging = false) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (dev == nullptr) {
        std::fprintf(stderr, "no device %s\n", backend_name);
        return false;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "cannot init %s\n", backend_name);
        return false;
    }

    ggml_init_params ip = { 256u * 1024u * 1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * w = batch > 1 ? ggml_new_tensor_3d(ctx.get(), type, k, m, batch)
                                 : ggml_new_tensor_2d(ctx.get(), type, k, m);
    ggml_set_name(w, "probe.weight");
    ggml_tensor * x = batch > 1 ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, n, batch)
                                : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_set_name(x, "probe.activations");
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_tensor * dst = nullptr;
    for (int64_t r = 0; r < repeat; ++r) {
        ggml_tensor * d = ggml_mul_mat(ctx.get(), w, x);
        ggml_set_name(d, "probe.dst");
        ggml_build_forward_expand(graph, d);
        if (r == 0) {
            dst = d;
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "%s: allocation failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }

    ggml_backend_tensor_set(w, in.codes.data(), 0, in.codes.size());
    if (in.q8.empty() || !q8_staging) {
        ggml_backend_tensor_set(x, in.activations.data(), 0, in.activations.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(x, in.q8.data(), 0, in.q8.size());
    }

    // exactly what llama-model-loader::bind_weight_scales does, after dropping the previous run's binding: a probe
    // process runs several graphs with different scale arrays, and a stale pointer would match by address range.
    const size_t nb_row    = (size_t) (k / QK);
    const size_t n_blocks  = (size_t) (k / QK) * (size_t) m * (size_t) batch;
    const size_t blk_bytes = ggml_type_size(type);
    ggml_hy4c_reset_scales();
    ggml_hy4c_bind_scales(ggml_get_name(w), w->data, n_blocks, in.scales.data(), nb_row, blk_bytes);

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: compute failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_synchronize(backend);

    // Timed pass: one submit for every node, so the number covers the kernel, its dispatch and the command buffer.
    if (gpu_ms != nullptr && repeat > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s: timed compute failed\n", backend_name);
            ggml_backend_free(backend);
            return false;
        }
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        *gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    out.resize((size_t) m * (size_t) n * (size_t) batch);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_free(backend);
    return true;
}

// One backend, one MUL_MAT_ID over an expert stack, read back.  This is the routed-expert contract: a 3-D stack of
// `experts` matrices, an activation of `act_rows` rows per token (1 for the gate/up projections, one row per slot for
// the down projection) and [use, tokens] ids.  Each slot reads activation row `slot % act_rows` of its token.
// `repeat` builds that many independent MUL_MAT_ID nodes over the same weight and activation and submits them as one
// graph, which times the kernel and its dispatch cost without the CPU graph build; `gpu_ms` receives the wall time.
bool run_ids(const char * backend_name, ggml_type type, int64_t k, int64_t m, int64_t experts, int64_t tokens,
             int64_t n_use, int64_t act_rows, const inputs & in, const std::vector<int32_t> & ids,
             std::vector<float> & out, int64_t repeat = 1, double * gpu_ms = nullptr, bool q8_staging = false) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (dev == nullptr) {
        std::fprintf(stderr, "no device %s\n", backend_name);
        return false;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "cannot init %s\n", backend_name);
        return false;
    }

    ggml_init_params ip = { 256u * 1024u * 1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, k, m, experts);
    ggml_set_name(w, "probe.expert_weight");
    // the activation is [k, act_rows, tokens], the shape ggml_mul_mat_id_ext accepts with ids->ne[0] ids
    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, act_rows, tokens);
    ggml_set_name(x, "probe.activations");
    ggml_tensor * idt = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_use, tokens);
    ggml_set_name(idt, "probe.ids");
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_tensor * dst = nullptr;
    for (int64_t r = 0; r < repeat; ++r) {
        ggml_tensor * d = ggml_mul_mat_id(ctx.get(), w, x, idt);
        ggml_set_name(d, "probe.dst");
        ggml_build_forward_expand(graph, d);
        if (r == 0) {
            dst = d;
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "%s: allocation failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }

    ggml_backend_tensor_set(w, in.codes.data(), 0, in.codes.size());
    if (in.q8.empty() || !q8_staging) {
        ggml_backend_tensor_set(x, in.activations.data(), 0, in.activations.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(x, in.q8.data(), 0, in.q8.size());
    }
    ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));

    // the scale plane is [nb_row, m, experts], flattened the way the codes rows are
    const size_t nb_row    = (size_t) (k / QK);
    const size_t n_blocks  = (size_t) (k / QK) * (size_t) m * (size_t) experts;
    const size_t blk_bytes = ggml_type_size(type);
    ggml_hy4c_reset_scales();
    ggml_hy4c_bind_scales(ggml_get_name(w), w->data, n_blocks, in.scales.data(), nb_row, blk_bytes);

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: compute failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_synchronize(backend);

    // Timed pass: one submit for every node, so the number covers the kernel, its dispatch and the command buffer,
    // not the CPU graph build.
    if (gpu_ms != nullptr && repeat > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s: timed compute failed\n", backend_name);
            ggml_backend_free(backend);
            return false;
        }
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        *gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    out.resize((size_t) m * (size_t) n_use * (size_t) tokens);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_free(backend);
    return true;
}

}  // namespace

// block_q8_1_x4_packed128: 36 words per 128 values, words 0..3 = (d, s) half pairs of the four 32-value groups, words
// 4..35 = the int8 bytes.  Rows are packed at 36 words per 128 values, the layout the integer-dot shader indexes.
void pack_q8_1(const std::vector<float> & x, size_t k, std::vector<uint8_t> & out) {
    const size_t rows = x.size() / k;
    const size_t row_words = k / 32 * 9;
    out.assign(x.size() * sizeof(float), 0);
    for (size_t r = 0; r < rows; ++r) {
        const float * xr = x.data() + r * k;
        uint32_t * dst = (uint32_t *) (out.data() + r * row_words * sizeof(uint32_t));
        for (size_t u = 0; u < k / 128; ++u) {
            uint32_t * unit = dst + u * 36;
            for (size_t j = 0; j < 4; ++j) {
                const float * xg = xr + (u * 4 + j) * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::fabs(xg[i]));
                }
                const float d = amax / 127.0f;
                int32_t q[32];
                int32_t sum = 0;
                for (int i = 0; i < 32; ++i) {
                    q[i] = (int32_t) std::round(xg[i] / d);
                    sum += q[i];
                }
                unit[j] = (uint32_t) ggml_fp32_to_fp16(d) |
                          ((uint32_t) ggml_fp32_to_fp16(d * (float) sum) << 16);
                uint8_t * qb = (uint8_t *) (unit + 4 + j * 8);
                for (int i = 0; i < 32; ++i) {
                    qb[i] = (uint8_t) q[i];
                }
            }
        }
    }
}

// Quality of the int8-level path against the f32-codebook reference: nmse/cos of one output vector against the other.
struct quality_stats {
    double nmse = 0.0;
    double cos = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t nans = 0;
};

static quality_stats quality_of(const std::vector<float> & ref, const std::vector<float> & got) {
    quality_stats s;
    const size_t n = std::min(ref.size(), got.size());
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, cross = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double c = ref[i];
        const double d = got[i];
        if (std::isnan(d) || std::isinf(d)) {
            ++s.nans;
            continue;
        }
        const double diff = std::fabs(d - c);
        const double denom = std::max(std::fabs(c), 1e-6);
        s.max_abs = std::max(s.max_abs, diff);
        s.max_rel = std::max(s.max_rel, diff / denom);
        err2 += diff * diff;
        ref2 += c * c;
        got2 += d * d;
        cross += c * d;
    }
    s.nmse = ref2 > 0.0 ? err2 / ref2 : 0.0;
    s.cos = (ref2 > 0.0 && got2 > 0.0) ? cross / std::sqrt(ref2 * got2) : 0.0;
    return s;
}

int main(int argc, char ** argv) {
    std::string type_name = "csq8";
    std::string backend    = "Vulkan0";
    int64_t k = 1536, m = 64, n = 32, batch = 1;
    int64_t experts = 8, n_use = 2, act_rows = 1;
    bool ids_mode = false;
    bool q8_mode  = false;
    int64_t ids_skip = 0;
    int64_t repeat = 1;
    std::string from_file;
    std::string dump_file;
    long long codes_offs = -1, scales_offs = -1;
    float affine4[2] = { 0.0f, 0.0f };
    float affine8[2] = { 0.0f, 0.0f };
    bool has_affine4 = false, has_affine8 = false;
    std::string levels_arg;
    std::string codebook_arg;
    double level_q = 0.0;
    bool has_level_q = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ids") { ids_mode = true; continue; }
        if (a == "--q8") { q8_mode = true; continue; }
        // Values that can start with '-': consume them before the generic next-argument read.
        if (a == "--levels" || a == "--int8-levels") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a level count (4/8) or an explicit list\n", a.c_str());
                return 2;
            }
            levels_arg = argv[++i];
            continue;
        }
        if (a == "--level-q") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--level-q needs a positive quantum\n");
                return 2;
            }
            const char * qv = argv[++i];
            char * end = nullptr;
            const double v = std::strtod(qv, &end);
            if (end == qv || *end != '\0') {
                std::fprintf(stderr, "--level-q: '%s' is not a number\n", qv);
                return 2;
            }
            level_q = v;
            has_level_q = true;
            continue;
        }
        if (a == "--codebook") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--codebook needs a comma-separated f32 table\n");
                return 2;
            }
            codebook_arg = argv[++i];
            continue;
        }
        const char * val = (i + 1 < argc) ? argv[++i] : nullptr;
        if (a == "--type" && val)          type_name = val;
        else if (a == "--backend" && val)  backend = val;
        else if (a == "--k" && val)        k = std::atoll(val);
        else if (a == "--m" && val)        m = std::atoll(val);
        else if (a == "--n" && val)        n = std::atoll(val);
        else if (a == "--batch" && val)    batch = std::atoll(val);
        else if (a == "--experts" && val)  experts = std::atoll(val);
        else if (a == "--use" && val)      n_use = std::atoll(val);
        else if (a == "--act-rows" && val) act_rows = std::atoll(val);
        else if (a == "--ids-skip" && val) ids_skip = std::atoll(val);
        else if (a == "--repeat" && val)   repeat = std::atoll(val);
        else if (a == "--from-file" && val) from_file = val;
        else if (a == "--dump" && val) dump_file = val;
        else if (a == "--codes-offset" && val)  codes_offs = std::atoll(val);
        else if (a == "--scales-offset" && val) scales_offs = std::atoll(val);
        else if (a == "--affine-csq4" && val && i + 1 < argc) {
            affine4[0] = (float) std::atof(val);
            affine4[1] = (float) std::atof(argv[++i]);
            has_affine4 = true;
        }
        else if (a == "--affine-csq8" && val && i + 1 < argc) {
            affine8[0] = (float) std::atof(val);
            affine8[1] = (float) std::atof(argv[++i]);
            has_affine8 = true;
        }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }

    const int type_i = type_from_name(type_name);
    if (type_i < 0) {
        std::fprintf(stderr, "unknown Hy4c type %s\n", type_name.c_str());
        return 2;
    }
    const ggml_type type = (ggml_type) type_i;
    if (k % QK != 0 || m <= 0 || n <= 0 || batch <= 0) {
        std::fprintf(stderr, "k must be a multiple of %lld, m and n positive\n", (long long) QK);
        return 2;
    }
    if (ids_mode && (experts <= 0 || n_use <= 0 || n_use > experts)) {
        std::fprintf(stderr, "--ids needs experts > 0 and 1 <= use <= experts\n");
        return 2;
    }
    if (ids_mode && (act_rows <= 0 || n_use % act_rows != 0)) {
        std::fprintf(stderr, "--act-rows must be > 0 and divide --use\n");
        return 2;
    }
    if (ids_mode && !from_file.empty()) {
        std::fprintf(stderr, "--ids reads synthetic codes; --from-file is the dense form\n");
        return 2;
    }
    if (q8_mode && type != GGML_TYPE_CSQ4 && type != GGML_TYPE_CSQ8) {
        std::fprintf(stderr, "--q8 is the scalar uniform codebook probe: use --type csq4 or csq8\n");
        return 2;
    }
    if (has_level_q && levels_arg.empty()) {
        std::fprintf(stderr, "--level-q needs an explicit --levels/--int8-levels table\n");
        return 2;
    }
    if ((!levels_arg.empty() || has_level_q) && type != GGML_TYPE_CSQ4 && type != GGML_TYPE_CSQ8) {
        std::fprintf(stderr, "--levels installs an integral CSQ codebook; the VQ tables have no integer level form (H21 section 4)\n");
        return 2;
    }
    if (!codebook_arg.empty() && type != GGML_TYPE_CSQ4 && type != GGML_TYPE_CSQ8) {
        std::fprintf(stderr, "--codebook replaces a CSQ table; use --type csq4 or csq8\n");
        return 2;
    }
    if (q8_mode && (!levels_arg.empty() || !codebook_arg.empty() || has_level_q)) {
        std::fprintf(stderr, "--q8 reads the uniform line codebook[0], codebook[1]; it cannot carry a table (H21 section 1)\n");
        return 2;
    }
    if (has_level_q && (!(level_q > 0.0) || !std::isfinite(level_q))) {
        std::fprintf(stderr, "--level-q must be positive and finite\n");
        return 2;
    }

    codebook_tables cb;
    build_codebooks(cb, has_affine4 ? affine4 : nullptr, has_affine8 ? affine8 : nullptr);

    // --codebook: the real pack's f32 table for this type, before the int8 fit reads it.  The other three tables keep
    // the synthetic/affine defaults, so one type can be probed without inventing the other three.
    if (!codebook_arg.empty()) {
        std::vector<double> vals;
        if (!parse_numbers(codebook_arg, vals)) {
            std::fprintf(stderr, "--codebook: cannot parse the f32 table\n");
            return 2;
        }
        const std::size_t want = (type == GGML_TYPE_CSQ8) ? 8u : 4u;
        if (vals.size() != want) {
            std::fprintf(stderr, "--codebook: %s needs %zu values, found %zu\n", type_name.c_str(), want, vals.size());
            return 2;
        }
        for (std::size_t i = 0; i < want; ++i) {
            if (!std::isfinite(vals[i])) {
                std::fprintf(stderr, "--codebook: value %zu is not finite\n", i);
                return 2;
            }
            if (type == GGML_TYPE_CSQ8) cb.csq8[i] = (float) vals[i];
            else                        cb.csq4[i] = (float) vals[i];
        }
        std::printf("[codebook] %s: %zu f32 values from --codebook\n", type_name.c_str(), want);
    }

    // Keep the f32 table the int8 fit replaces: the reference run below decodes the same codes with it.
    const codebook_tables base_cb = cb;
    level_plan plan;
    if (!levels_arg.empty()) {
        std::string why;
        if (!make_level_plan(type, cb, levels_arg, has_level_q, level_q, plan, why)) {
            std::fprintf(stderr, "int8 levels: %s\n", why.c_str());
            return 2;
        }
        print_level_plan(plan, type_name.c_str());
    }

    ggml_hy4c_set_codebooks(cb.csq8, cb.csq4, cb.vq4_128, cb.vq4_64);

    inputs in;
    std::mt19937 rng(1234);
    // rows of the codes tensor: one per output row per batch element, or per expert for a 3-D stack
    const int64_t code_rows = ids_mode ? m * experts : m * batch;
    in.codes.resize(ggml_type_size(type) * (size_t) (k / QK) * (size_t) code_rows);
    for (auto & b : in.codes) b = (uint8_t) (rng() & 0xFFu);
    in.scales.resize((size_t) (k / QK) * (size_t) code_rows);
    for (size_t i = 0; i < in.scales.size(); ++i) in.scales[i] = 0.01f + 0.001f * (float) (i % 7);

    // Real tensor data: codes and the `<name>.scale` plane are read straight from the pack at the offsets the GGUF
    // header gives (absolute file offsets).  The activation stays deterministic, so a mismatch is the kernel or the
    // scale plane, not the input distribution.
    if (!from_file.empty()) {
        if (codes_offs < 0 || scales_offs < 0) {
            std::fprintf(stderr, "--from-file needs --codes-offset and --scales-offset\n");
            return 2;
        }
        FILE * fp = std::fopen(from_file.c_str(), "rb");
        if (fp == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", from_file.c_str());
            return 2;
        }
        auto read_at = [&](long long off, void * dst, size_t n) {
            if (_fseeki64(fp, off, SEEK_SET) != 0 || std::fread(dst, 1, n, fp) != n) {
                std::fprintf(stderr, "read failed at %lld (%zu bytes)\n", off, n);
                return false;
            }
            return true;
        };
        if (!read_at(codes_offs, in.codes.data(), in.codes.size()) ||
            !read_at(scales_offs, in.scales.data(), in.scales.size() * sizeof(float))) {
            std::fclose(fp);
            return 2;
        }
        std::fclose(fp);
        std::printf("codes from %s @%lld (%zu B), scales @%lld (%zu B)\n", from_file.c_str(), codes_offs,
                    in.codes.size(), scales_offs, in.scales.size() * sizeof(float));
    }

    // --levels: the quantum is part of the block scale, exactly as the future int8 pack stores it (`d_stored = dF * q`).
    // The unfolded copy is kept for the f32-codebook reference arm printed after the comparison.
    std::vector<float> f32_scales;
    if (plan.enabled) {
        f32_scales = in.scales;
        for (auto & s : in.scales) {
            s = (float) ((double) s * plan.q);
        }
        std::printf("[int8] q=%.12g folded into %zu block scales\n", plan.q, in.scales.size());
    }

    // Each 32-value block peaks at 127 * 2^p for its own p, and every other value is an integer multiple of 2^p, so the
    // kernel's per-block d = amax/127 is exactly 2^p and round(v/d) is that integer: the q8_1 staging is exact, while
    // the sixteen ds values in one 128-value packed block stay distinct (a wrong ds word cannot cancel out).
    in.activations.resize((size_t) k * (size_t) (ids_mode ? act_rows : 1) * (size_t) n * (size_t) (ids_mode ? 1 : batch));
    std::uniform_int_distribution<int> dist(-100, 100);
    std::uniform_int_distribution<int> dist_q8(-4, 4);
    for (size_t i = 0; i < in.activations.size(); ++i) {
        const size_t block = (i % (size_t) k) / 32;
        const float scale = std::ldexp(1.0f, (int) (block % 5) - 2);
        const int v = (i % 32 == 0) ? 127 : (q8_mode ? dist_q8(rng) : dist(rng));
        in.activations[i] = (float) v * scale;
    }
    if (q8_mode) {
        // |q| <= 4 keeps d * sum(q) inside f16's exact integer range, so the shader's sum correction carries no half
        // rounding of its own and the f32 CPU reference stays the exact oracle.
        pack_q8_1(in.activations, (size_t) k, in.q8);
        // The backend takes the integer-dot pipeline only when this switch is set; the probe owns the staging bytes.
        _putenv_s("STRATA_VK_HY4C_DP4A", "1");
    }

    ggml_backend_load_all();

    // Routed ids: one per (slot, token), spread over the whole stack so a wrong expert base or scale row cannot cancel.
    // Repeating an expert across slots is allowed and does happen in a real router when two slots land on one expert.
    std::vector<int32_t> ids;
    if (ids_mode) {
        ids.resize((size_t) n_use * (size_t) n);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t s = 0; s < n_use; ++s) {
                const int32_t id = (int32_t) ((s * 7 + t * 13 + 3) % experts);
                // --ids-skip N maps one in N (slot, token) pairs to -1, the "this tier does not own the slot" marker
                // the tiered graph feeds the kernel: that row must come back zero.
                ids[(size_t) (s + t * n_use)] =
                    (ids_skip > 0 && ((s * 3 + t * 5) % ids_skip) == 0) ? -1 : id;
            }
        }
    }

    std::vector<float> cpu, dev;
    if (ids_mode) {
        if (!run_ids("CPU", type, k, m, experts, n, n_use, act_rows, in, ids, cpu)) return 1;
        if (!run_ids(backend.c_str(), type, k, m, experts, n, n_use, act_rows, in, ids, dev, 1, nullptr, q8_mode)) return 1;
    } else {
        if (!run("CPU", type, k, m, n, batch, in, cpu)) return 1;
        if (!run(backend.c_str(), type, k, m, n, batch, in, dev, 1, nullptr, q8_mode)) return 1;
    }

    // --repeat: a warm-up pass is the device run above, then one timed submit of `repeat` nodes, so the per-op number
    // covers the kernel and its dispatch instead of the CPU graph build.
    if (ids_mode && repeat > 1) {
        double gpu_ms = 0.0;
        std::vector<float> timed;
        if (!run_ids(backend.c_str(), type, k, m, experts, n, n_use, act_rows, in, ids, timed, repeat, &gpu_ms, q8_mode)) return 1;
        std::printf("  bench %s%s ids k=%lld m=%lld experts=%lld tokens=%lld use=%lld act=%lld: %lld x MUL_MAT_ID in %.2f ms = %.3f us/op\n",
                    q8_mode ? "q8 " : "", type_name.c_str(), (long long) k, (long long) m, (long long) experts,
                    (long long) n, (long long) n_use, (long long) act_rows, (long long) repeat, gpu_ms,
                    gpu_ms * 1000.0 / (double) repeat);
    } else if (!ids_mode && repeat > 1) {
        double gpu_ms = 0.0;
        std::vector<float> timed;
        if (!run(backend.c_str(), type, k, m, n, batch, in, timed, repeat, &gpu_ms, q8_mode)) return 1;
        std::printf("  bench %s%s k=%lld m=%lld n=%lld batch=%lld: %lld x MUL_MAT in %.2f ms = %.3f us/op\n",
                    q8_mode ? "q8 " : "", type_name.c_str(), (long long) k, (long long) m, (long long) n,
                    (long long) batch, (long long) repeat, gpu_ms, gpu_ms * 1000.0 / (double) repeat);
    }

    double sum_d2 = 0.0, sum_ref2 = 0.0, sum_dev2 = 0.0, sum_cross = 0.0, max_abs = 0.0, max_rel = 0.0;
    size_t first_bad = SIZE_MAX, nans = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double c = cpu[i];
        const double d = dev[i];
        if (std::isnan(d) || std::isinf(d)) {
            ++nans;
            if (first_bad == SIZE_MAX) first_bad = i;
            continue;
        }
        const double diff = std::fabs(d - c);
        const double denom = std::max(std::fabs(c), 1e-6);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
        sum_d2 += diff * diff;
        sum_ref2 += c * c;
        sum_dev2 += d * d;
        sum_cross += c * d;
        if (diff / denom > 1e-4 && first_bad == SIZE_MAX) first_bad = i;
    }
    const double nmse = sum_ref2 > 0.0 ? sum_d2 / sum_ref2 : 0.0;
    const double cos = (sum_ref2 > 0.0 && sum_dev2 > 0.0) ? sum_cross / std::sqrt(sum_ref2 * sum_dev2) : 0.0;

    if (ids_mode) {
        std::printf("%s%-8s ids k=%lld m=%lld experts=%lld tokens=%lld use=%lld act=%lld backend=%s: nmse %.3e  max_abs %.3e  max_rel %.3e  nan/inf %zu  cos %.9f\n",
                    q8_mode ? "q8 " : "", type_name.c_str(), (long long) k, (long long) m, (long long) experts,
                    (long long) n, (long long) n_use, (long long) act_rows, backend.c_str(), nmse, max_abs, max_rel,
                    nans, cos);
    } else {
        std::printf("%s%-8s k=%lld m=%lld n=%lld batch=%lld backend=%s: nmse %.3e  max_abs %.3e  max_rel %.3e  nan/inf %zu  cos %.9f\n",
                    q8_mode ? "q8 " : "", type_name.c_str(), (long long) k, (long long) m, (long long) n,
                    (long long) batch, backend.c_str(), nmse, max_abs, max_rel, nans, cos);
    }
    if (first_bad != SIZE_MAX) {
        if (ids_mode) {
            const size_t per_token = (size_t) n_use * (size_t) m;
            std::printf("  first bad at %zu (token %zu slot %zu row %zu): cpu %.9g dev %.9g\n", first_bad,
                        first_bad / per_token, (first_bad % per_token) / (size_t) m,
                        (first_bad % per_token) % (size_t) m, (double) cpu[first_bad], (double) dev[first_bad]);
        } else {
            std::printf("  first bad at %zu (batch %zu row %zu col %zu): cpu %.9g dev %.9g\n", first_bad,
                        first_bad / ((size_t) n * (size_t) m), (first_bad % ((size_t) n * (size_t) m)) % (size_t) m,
                        (first_bad % ((size_t) n * (size_t) m)) / (size_t) m, (double) cpu[first_bad],
                        (double) dev[first_bad]);
        }
    }
    std::printf("  sample:");
    for (size_t i = 0; i < 6 && i < cpu.size(); ++i) std::printf(" [%.6g/%.6g]", (double) cpu[i], (double) dev[i]);
    std::printf("\n");

    // --levels: decode the same codes/scales/activation with the f32 codebook the fit replaced, so the conversion is
    // reported against the reference it approximates.  The metric line above remains the kernel-exactness check (both
    // backends use the installed table); this line is the quality of the int8-level table itself.
    if (plan.enabled) {
        inputs ref_in = in;
        ref_in.scales = f32_scales;
        ggml_hy4c_set_codebooks(base_cb.csq8, base_cb.csq4, base_cb.vq4_128, base_cb.vq4_64);
        std::vector<float> ref;
        const bool ok = ids_mode
            ? run_ids("CPU", type, k, m, experts, n, n_use, act_rows, ref_in, ids, ref)
            : run("CPU", type, k, m, n, batch, ref_in, ref);
        ggml_hy4c_set_codebooks(cb.csq8, cb.csq4, cb.vq4_128, cb.vq4_64);
        if (!ok) {
            return 1;
        }
        const quality_stats qs = quality_of(ref, dev);
        std::printf("[int8] vs the f32-codebook CPU reference: nmse %.3e  cos %.9f  max_abs %.3e  max_rel %.3e  nan/inf %zu\n",
                    qs.nmse, qs.cos, qs.max_abs, qs.max_rel, qs.nans);
    }
    fflush(stdout);

    // --dump writes the device output so two kernel policies (for example the matvec and the grouped tile) can be
    // compared bit for bit on the exact same inputs.
    if (!dump_file.empty()) {
        FILE * fp = std::fopen(dump_file.c_str(), "wb");
        if (fp == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", dump_file.c_str());
            return 1;
        }
        std::fwrite(dev.data(), sizeof(float), dev.size(), fp);
        std::fclose(fp);
    }

    // The CPU side is the reference: a mismatch means the device kernel (or the staging it reads) is wrong.
    return (nans == 0 && nmse < 1e-6) ? 0 : 1;
}
