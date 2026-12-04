// head-argmax-probe.cpp - H18: measure the LM head's sampling tail and check a fused greedy argmax
// against the sampler the engine actually runs.
//
// The engine calls llama_sampler_sample() on the materialised row: llama_sampler_sample() fills 120832
// llama_token_data entries and llama_sampler_greedy_apply() scans them for a strictly greater logit.  This
// probe implements the reduction a fused head+argmax kernel would use - a block-local max over each
// workgroup's vocabulary block plus a deterministic global pass - and compares it with that sampler on:
//
//   * every full-vocabulary row left behind by earlier runs (build/, build/bin/), 120832 floats each;
//   * random rows, including rows with exact ties, +/-0, +/-inf and NaN injected;
//   * fixed adversarial cases whose answers pin the tie and NaN rules.
//
// It also replays the two argmax rules already in the tree so their tie behaviour is documented rather
// than assumed: ggml_vec_argmax_f32() (the CPU GGML_OP_ARGMAX reference) and argmax.comp (the Vulkan op,
// emulated at the workgroup width the pipeline is created with).
//
// The reference is the real sampler from llama.h - llama_sampler_init_greedy() wrapped in a chain the way
// vk-engine.cpp's make_sampler() builds it - not a copy of its loop.
//
// Optional, opt-in, never implied:
//   --ggml   run the real GGML_OP_ARGMAX on the CPU backend (no GPU work) and compare the row it returns.
//   --gpu    run it on Vulkan0, and with --matvec time a synthetic head-shaped MUL_MAT (f16 weights,
//            120832 x 3072 by default) and the ARGMAX node after it.  The GPU may be owned by another
//            engine; only pass this when the slot is free.
//
// Everything runs from the CPU by default; the probe exits non-zero only when a reduction that is supposed
// to be exact is not, or when the GPU op disagrees with the sampler on a row without exact ties.
//
// Usage:
//   head-argmax-probe [--real-dir DIR]... [--logits FILE]... [--vocab N] [--block B] [--iters N]
//                     [--synthetic N] [--topk K] [--ggml] [--gpu] [--matvec] [--n-embd K] [--rows R]

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using clock_t_ = std::chrono::steady_clock;

// The Hy4-Flash-Compact vocabulary the head rows in build/ were produced with.  Keep this the default: the
// probe exists to say something about that shape, not about an arbitrary one.
constexpr int64_t kDefaultVocab  = 120832;
constexpr int64_t kDefaultBlock  = 32;
constexpr int64_t kDefaultIters  = 200;
constexpr int64_t kDefaultMatvec = 3072;   // n_embd of the pack: one CSQ8 row is 3072 wide

volatile int64_t g_sink = 0;   // keeps the timed loops alive

// ---------------------------------------------------------------------------------------------------------
// rows

struct Row {
    std::string       name;
    std::vector<float> v;
};

struct Cand {
    float   v;
    int64_t i;
};

// The comparison a fused reduction must use if it is to answer what llama_sampler_greedy_apply() answers:
// a greater logit wins; on bit-equal logits the lower token id wins; NaN never wins a comparison.  Everything
// below is expressed with this one predicate so the block pass and the global pass cannot drift apart.
inline bool better(const Cand & a, const Cand & b) {
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

// llama_sampler_greedy_apply(), through the real sampler (llama_sampler_init_greedy()).
int64_t sampler_greedy(const std::vector<float> & v) {
    std::vector<llama_token_data> cur(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        cur[i] = llama_token_data{(int32_t) i, v[i], 0.0f};
    }
    llama_token_data_array cp = { cur.data(), cur.size(), -1, false };

    llama_sampler * s = llama_sampler_init_greedy();
    llama_sampler_apply(s, &cp);
    llama_sampler_free(s);

    if (cp.selected < 0 || (size_t) cp.selected >= cp.size) {
        return -1;
    }
    return cp.data[cp.selected].id;
}

// The chain the engine builds for a greedy request (vk-engine.cpp make_sampler): one chain, one greedy
// sampler, sampler timing off.
llama_sampler * make_greedy_chain() {
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    llama_sampler * chain = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    return chain;
}

// The fused reduction.  Stage 1 is what one workgroup would write if it owned a contiguous block of the
// vocabulary: the block's best (value, index), starting from -inf so a NaN never becomes a candidate.  Stage 2
// walks the block candidates in ascending block order and merges them with the same predicate.  No atomics,
// no partial sort, so the result is a function of the logits only.
int64_t fused_greedy(const float * x, int64_t n, int64_t block, std::vector<Cand> & scratch) {
    if (n <= 0) {
        return 0;
    }
    // llama_sampler_greedy_apply() sets selected = 0 and only moves it on a strictly greater logit, so a NaN
    // at index 0 keeps the selection at 0 whatever follows.  A block reduction has no "index 0 first", so
    // this quirk is applied up front; every other NaN loses its comparison and is ignored, which is what the
    // scan does too.
    if (std::isnan(x[0])) {
        return 0;
    }
    if (block < 1) {
        block = 1;
    }
    const int64_t nb = (n + block - 1) / block;
    scratch.resize((size_t) nb);
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t lo = b * block;
        const int64_t hi = std::min(n, lo + block);
        Cand c = { -std::numeric_limits<float>::infinity(), lo };
        for (int64_t i = lo; i < hi; ++i) {
            if (x[i] > c.v) {
                c.v = x[i];
                c.i = i;
            }
        }
        scratch[(size_t) b] = c;
    }
    Cand best = scratch[0];
    for (size_t b = 1; b < scratch.size(); ++b) {
        if (better(scratch[b], best)) {
            best = scratch[b];
        }
    }
    return best.i;
}

// The same candidates merged as a binary tree.  A fixed tree has to give the same answer as the ascending
// pass; this is the check that the comparator, not the traversal order, decides ties.
int64_t fused_greedy_tree(const float * x, int64_t n, int64_t block, std::vector<Cand> & scratch) {
    if (n <= 0) {
        return 0;
    }
    if (std::isnan(x[0])) {
        return 0;
    }
    if (block < 1) {
        block = 1;
    }
    const int64_t nb = (n + block - 1) / block;
    scratch.resize((size_t) nb);
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t lo = b * block;
        const int64_t hi = std::min(n, lo + block);
        Cand c = { -std::numeric_limits<float>::infinity(), lo };
        for (int64_t i = lo; i < hi; ++i) {
            if (x[i] > c.v) {
                c.v = x[i];
                c.i = i;
            }
        }
        scratch[(size_t) b] = c;
    }
    size_t m = scratch.size();
    while (m > 1) {
        size_t w = 0;
        for (size_t i = 0; i + 1 < m; i += 2) {
            scratch[w++] = better(scratch[i + 1], scratch[i]) ? scratch[i + 1] : scratch[i];
        }
        if (m & 1) {
            scratch[w++] = scratch[m - 1];
        }
        m = w;
    }
    return scratch[0].i;
}

// ggml_vec_argmax_f32() (ggml/src/ggml-cpu/vec.h): max = MAX(max, x[i]); if (max == x[i]) idx = i.
// MAX(a, b) is (a > b ? a : b), so a NaN read makes max NaN for one step, and the == test then fails; the
// next finite value takes over.  On exact ties this keeps the LAST index, not the first.
int64_t ggml_cpu_argmax_rule(const std::vector<float> & v) {
    float   mx  = -std::numeric_limits<float>::infinity();
    int64_t idx = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        mx = (mx > v[i]) ? mx : v[i];
        if (mx == v[i]) {
            idx = (int64_t) i;
        }
    }
    return idx;
}

// argmax.comp (ggml/src/ggml-vulkan/vulkan-shaders/argmax.comp): one workgroup per row, BLOCK_SIZE lanes,
// each lane scans its residue class with ">", then a shared-tree reduction keeps the lower lane on a tie.
// BLOCK_SIZE is specialization constant 0 and the host passes device->subgroup_size at pipeline creation, so
// the emulation takes the width as an argument.  This is the rule the Vulkan GGML_OP_ARGMAX would apply;
// it is emulated here so its tie behaviour can be stated without a GPU run.
int64_t shader_argmax_rule(const std::vector<float> & v, int64_t bs) {
    if (v.empty()) {
        return 0;
    }
    const int64_t n = (int64_t) v.size();
    if (bs < 1) {
        bs = 1;
    }
    std::vector<float>   amax((size_t) bs);
    std::vector<int64_t> acol((size_t) bs);
    for (int64_t c = 0; c < bs; ++c) {
        float   a  = -std::numeric_limits<float>::max();
        int64_t ac = c;
        if (c < n) {
            a = v[(size_t) c];
        }
        for (int64_t i = c + bs; i < n; i += bs) {
            if (v[(size_t) i] > a) {
                a  = v[(size_t) i];
                ac = i;
            }
        }
        amax[(size_t) c] = a;
        acol[(size_t) c] = ac;
    }
    for (int64_t s = bs / 2; s > 0; s >>= 1) {
        for (int64_t c = 0; c < s; ++c) {
            if (c + s < n && amax[(size_t) c] < amax[(size_t) (c + s)]) {
                amax[(size_t) c] = amax[(size_t) (c + s)];
                acol[(size_t) c] = acol[(size_t) (c + s)];
            }
        }
    }
    return acol[0];
}

// ---------------------------------------------------------------------------------------------------------
// data

bool load_row(const std::string & path, int64_t vocab, Row & out) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz != (long) (vocab * 4)) {
        std::fclose(f);
        return false;
    }
    out.name = std::filesystem::path(path).filename().string();
    out.v.resize((size_t) vocab);
    const size_t got = std::fread(out.v.data(), 4, (size_t) vocab, f);
    std::fclose(f);
    return got == (size_t) vocab;
}

uint64_t fnv1a(const std::vector<float> & v) {
    const unsigned char * p = (const unsigned char *) v.data();
    uint64_t h = 1469598103934665603ull;
    const size_t n = v.size() * 4;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::vector<Row> collect_rows(const std::vector<std::string> & dirs, const std::vector<std::string> & files,
                              int64_t vocab, int & n_seen) {
    std::vector<Row> rows;
    n_seen = 0;

    for (const std::string & p : files) {
        Row r;
        if (load_row(p, vocab, r)) {
            ++n_seen;
            rows.push_back(std::move(r));
        } else {
            std::fprintf(stderr, "head-argmax-probe: %s is not a %lld-float row, skipped\n", p.c_str(), (long long) vocab);
        }
    }

    for (const std::string & d : dirs) {
        std::error_code ec;
        if (!std::filesystem::is_directory(d, ec)) {
            continue;
        }
        for (const auto & e : std::filesystem::directory_iterator(d, ec)) {
            if (ec || !e.is_regular_file()) {
                continue;
            }
            const std::string ext = e.path().extension().string();
            if (ext != ".bin" && ext != ".logits") {
                continue;
            }
            Row r;
            if (!load_row(e.path().string(), vocab, r)) {
                continue;   // wrong width: some of these are weight/other dumps
            }
            ++n_seen;
            rows.push_back(std::move(r));
        }
    }

    // Identical dumps (the same run copied under a second name) count once.
    std::vector<Row> unique;
    std::vector<uint64_t> hashes;
    for (Row & r : rows) {
        const uint64_t h = fnv1a(r.v);
        bool dup = false;
        for (uint64_t x : hashes) {
            if (x == h) { dup = true; break; }
        }
        if (!dup) {
            hashes.push_back(h);
            unique.push_back(std::move(r));
        }
    }
    return unique;
}

struct Case {
    std::string name;
    std::vector<float> v;
};

std::vector<Case> adversarial_cases(int64_t n) {
    std::vector<Case> cases;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // all equal
    {
        Case c{"all_equal", std::vector<float>((size_t) n, 0.0f)};
        cases.push_back(std::move(c));
    }
    // all -inf
    {
        Case c{"all_neg_inf", std::vector<float>((size_t) n, -inf)};
        cases.push_back(std::move(c));
    }
    // all +inf
    {
        Case c{"all_pos_inf", std::vector<float>((size_t) n, inf)};
        cases.push_back(std::move(c));
    }
    // NaN at index 0 and finite values after it: the sampler keeps index 0
    {
        Case c{"nan_at_0", std::vector<float>((size_t) n, 1.0f)};
        c.v[0] = nan;
        c.v[1] = 5.0f;
        cases.push_back(std::move(c));
    }
    // NaN in the middle, a clear max before and after it
    {
        Case c{"nan_mid", std::vector<float>((size_t) n, 0.5f)};
        c.v[0] = 1.0f;
        c.v[(size_t) (n / 2)] = nan;
        c.v[(size_t) (n / 3)] = 2.0f;
        cases.push_back(std::move(c));
    }
    // only NaNs: the sampler's initial selected = 0 survives
    {
        Case c{"nan_only", std::vector<float>((size_t) n, nan)};
        cases.push_back(std::move(c));
    }
    // exact tie in two different lane residue classes (the shader tree keeps the lower lane, not the lower id)
    {
        Case c{"tie_1_32", std::vector<float>((size_t) n, -1.0f)};
        c.v[1] = 3.0f;
        c.v[32] = 3.0f;
        cases.push_back(std::move(c));
    }
    // exact tie inside one lane's scan: the lower index wins in both rules
    {
        Case c{"tie_5_6", std::vector<float>((size_t) n, -1.0f)};
        c.v[5] = 4.0f;
        c.v[6] = 4.0f;
        cases.push_back(std::move(c));
    }
    // exact tie across a block boundary at index 0 and block*2
    {
        Case c{"tie_0_block", std::vector<float>((size_t) n, -1.0f)};
        c.v[0] = 6.0f;
        c.v[(size_t) (2 * 32)] = 6.0f;
        cases.push_back(std::move(c));
    }
    // exact tie at the last two indices
    {
        Case c{"tie_last", std::vector<float>((size_t) n, -1.0f)};
        c.v[(size_t) (n - 2)] = 7.0f;
        c.v[(size_t) (n - 1)] = 7.0f;
        cases.push_back(std::move(c));
    }
    // -0.0 and +0.0 compare equal: the lower index wins
    {
        Case c{"zero_tie", std::vector<float>((size_t) n, -1.0f)};
        c.v[4] = -0.0f;
        c.v[5] = 0.0f;
        cases.push_back(std::move(c));
    }
    // +inf tie
    {
        Case c{"inf_tie", std::vector<float>((size_t) n, 0.0f)};
        c.v[7] = inf;
        c.v[300] = inf;
        cases.push_back(std::move(c));
    }
    // -inf with NaNs: the finite -inf at 0 is the answer (NaN at 0 would make it 0 anyway)
    {
        Case c{"neg_inf_nan", std::vector<float>((size_t) n, -inf)};
        c.v[1] = nan;
        c.v[(size_t) (n / 2)] = nan;
        cases.push_back(std::move(c));
    }
    // near tie: values one ulp apart, the higher index must lose to the higher value
    {
        Case c{"ulp_apart", std::vector<float>((size_t) n, -1.0f)};
        c.v[10] = 1.0f;
        c.v[11] = std::nextafter(1.0f, 2.0f);
        cases.push_back(std::move(c));
    }
    return cases;
}

std::vector<Row> synthetic_rows(int64_t count, int64_t vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Row> rows;
    rows.reserve((size_t) count);
    for (int64_t k = 0; k < count; ++k) {
        Row r;
        r.name = "synthetic_" + std::to_string(k);
        r.v.resize((size_t) vocab);
        std::uniform_real_distribution<float> u(-10.0f, 10.0f);
        std::normal_distribution<float>      g(0.0f, 3.0f);
        const int mode = (int) (k % 4);
        for (float & x : r.v) {
            switch (mode) {
                case 0: x = u(rng); break;
                case 1: x = g(rng); break;
                case 2: x = g(rng) - 8.0f; break;              // a peaked distribution with a low max
                default:
                    x = (rng() % 3 == 0) ? u(rng) : 0.0f;      // heap of exact ties at 0
                    break;
            }
        }
        // every third row gets one exact duplicate of a random value, every seventh a NaN or an infinity
        if (k % 3 == 0) {
            const size_t a = rng() % (size_t) vocab;
            const size_t b = rng() % (size_t) vocab;
            r.v[b] = r.v[a];
        }
        if (k % 7 == 0) {
            const size_t a = rng() % (size_t) vocab;
            if (k % 2 == 0) {
                r.v[a] = std::numeric_limits<float>::quiet_NaN();
            } else {
                r.v[a] = (k % 3 == 0) ? std::numeric_limits<float>::infinity()
                                      : -std::numeric_limits<float>::infinity();
            }
        }
        rows.push_back(std::move(r));
    }
    return rows;
}

// ---------------------------------------------------------------------------------------------------------
// timings

double bench_us(const std::function<void()> & fn, int64_t iters) {
    fn();   // warm up
    const clock_t_::time_point t0 = clock_t_::now();
    for (int64_t i = 0; i < iters; ++i) {
        fn();
    }
    const double us = std::chrono::duration<double, std::micro>(clock_t_::now() - t0).count();
    return us / (double) iters;
}

struct Timing {
    double fill_apply = 0.0;   // llama_sampler_sample(): fill 120832 llama_token_data, then greedy
    double fill_only  = 0.0;
    double apply_only = 0.0;
    double fused_32   = 0.0;
    double fused_256  = 0.0;
    double fused_2048 = 0.0;
};

Timing time_row(const std::vector<float> & v, int64_t iters) {
    const int64_t n = (int64_t) v.size();
    Timing t;

    std::vector<llama_token_data> cur((size_t) n);
    llama_sampler * chain = make_greedy_chain();
    std::vector<Cand> scratch;
    scratch.reserve((size_t) ((n + 31) / 32));

    t.fill_apply = bench_us([&] {
        for (int64_t i = 0; i < n; ++i) {
            cur[(size_t) i] = llama_token_data{(int32_t) i, v[(size_t) i], 0.0f};
        }
        llama_token_data_array cp = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(chain, &cp);
        g_sink += cp.selected;
    }, iters);

    t.fill_only = bench_us([&] {
        for (int64_t i = 0; i < n; ++i) {
            cur[(size_t) i] = llama_token_data{(int32_t) i, v[(size_t) i], 0.0f};
        }
        g_sink += cur[0].id;
    }, iters);

    // The array the engine's chain keeps between requests already holds the ids; only the logits change.
    t.apply_only = bench_us([&] {
        llama_token_data_array cp = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(chain, &cp);
        g_sink += cp.selected;
    }, iters);

    t.fused_32   = bench_us([&] { g_sink += fused_greedy(v.data(), n, 32, scratch); },   iters);
    t.fused_256  = bench_us([&] { g_sink += fused_greedy(v.data(), n, 256, scratch); },  iters);
    t.fused_2048 = bench_us([&] { g_sink += fused_greedy(v.data(), n, 2048, scratch); }, iters);

    llama_sampler_free(chain);
    return t;
}

// ---------------------------------------------------------------------------------------------------------
// ggml backend paths (opt-in)

struct OpResult {
    int64_t index        = -1;
    double  us           = 0.0;   // ARGMAX node: compute + synchronise
    double  row_read_us  = 0.0;   // the whole row back to the host: what the engine does today
    double  idx_read_us  = 0.0;   // one i32 back: what a backend sampler would do
};

// Build x -> ARGMAX once, upload the row, compute, read the i32 back.  op_us times compute + synchronise;
// the row upload is outside the timed region, which is what the engine already pays for its logits copy.
bool argmax_with_backend(const char * dev_name, const std::vector<float> & v, OpResult & out, std::string & err) {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name);
    if (dev == nullptr) {
        err = std::string("no backend device ") + dev_name;
        return false;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        err = std::string("cannot init ") + dev_name;
        return false;
    }

    ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    const int64_t n = (int64_t) v.size();
    ggml_tensor * src = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_set_name(src, "logits");
    ggml_tensor * dst = ggml_argmax(ctx.get(), src);
    ggml_set_name(dst, "argmax");

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        err = std::string("allocation failed on ") + dev_name;
        return false;
    }
    ggml_backend_tensor_set(src, v.data(), 0, (size_t) n * sizeof(float));

    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        err = std::string("compute failed on ") + dev_name;
        return false;
    }
    ggml_backend_synchronize(backend.get());

    int32_t idx = -1;
    ggml_backend_tensor_get(dst, &idx, 0, sizeof(idx));
    out.index = idx;

    // Time compute + synchronise.  The data does not change, so the kernel is doing the same work the
    // engine would do on a fresh row.
    const clock_t_::time_point t0 = clock_t_::now();
    constexpr int64_t reps = 50;
    for (int64_t i = 0; i < reps; ++i) {
        ggml_backend_graph_compute(backend.get(), graph);
        ggml_backend_synchronize(backend.get());
    }
    out.us = std::chrono::duration<double, std::micro>(clock_t_::now() - t0).count() / (double) reps;

    // The two readbacks: the engine's full row, and the one index a backend sampler would need.
    std::vector<float> row((size_t) n);
    const clock_t_::time_point t1 = clock_t_::now();
    for (int64_t i = 0; i < reps; ++i) {
        ggml_backend_tensor_get(src, row.data(), 0, (size_t) n * sizeof(float));
        g_sink += (int64_t) row[0];
    }
    out.row_read_us = std::chrono::duration<double, std::micro>(clock_t_::now() - t1).count() / (double) reps;

    int32_t one = -1;
    const clock_t_::time_point t2 = clock_t_::now();
    for (int64_t i = 0; i < reps; ++i) {
        ggml_backend_tensor_get(dst, &one, 0, sizeof(one));
        g_sink += one;
    }
    out.idx_read_us = std::chrono::duration<double, std::micro>(clock_t_::now() - t2).count() / (double) reps;
    return true;
}

// The head-shaped synthetic pass: w[n_embd, vocab] f16 x x[n_embd, rows] -> logits[vocab, rows], then ARGMAX.
// Graph B is logits only, so the difference is the argmax node's cost and the readback is one i32 per row.
bool matvec_with_backend(const char * dev_name, int64_t n_embd, int64_t vocab, int64_t rows, int64_t iters,
                         std::string & err) {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name);
    if (dev == nullptr) {
        err = std::string("no backend device ") + dev_name;
        return false;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        err = std::string("cannot init ") + dev_name;
        return false;
    }

    const size_t w_bytes = (size_t) n_embd * (size_t) vocab * 2;
    std::printf("  matvec: w f16 [%lld, %lld] = %.1f MiB, x f32 [%lld, %lld], logits [%lld, %lld]\n",
                (long long) n_embd, (long long) vocab, (double) w_bytes / (1024.0 * 1024.0),
                (long long) n_embd, (long long) rows, (long long) vocab, (long long) rows);

    ggml_init_params ip = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_embd, vocab);
    ggml_set_name(w, "w");
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, rows);
    ggml_set_name(x, "x");
    ggml_tensor * logits = ggml_mul_mat(ctx.get(), w, x);
    ggml_set_name(logits, "logits");
    ggml_tensor * ids = ggml_argmax(ctx.get(), logits);
    ggml_set_name(ids, "argmax");

    ggml_cgraph * g_logits = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g_logits, logits);
    ggml_cgraph * g_ids = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g_ids, ids);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        err = std::string("allocation failed on ") + dev_name;
        return false;
    }

    // Deterministic synthetic weights and activation.  The values only have to be finite and varied; the
    // exactness check below is against the row this backend itself materialises.
    std::vector<ggml_fp16_t> wh((size_t) n_embd * (size_t) vocab);
    uint32_t s = 0x9e3779b9u;
    for (size_t i = 0; i < wh.size(); ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        wh[i] = ggml_fp32_to_fp16(((float) (int32_t) s / 2147483648.0f) * 0.05f);
    }
    std::vector<float> xh((size_t) n_embd * (size_t) rows);
    for (size_t i = 0; i < xh.size(); ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        xh[i] = ((float) (int32_t) s / 2147483648.0f);
    }
    ggml_backend_tensor_set(w, wh.data(), 0, wh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(x, xh.data(), 0, xh.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend.get(), g_ids) != GGML_STATUS_SUCCESS) {
        err = std::string("matvec+argmax compute failed on ") + dev_name;
        return false;
    }
    ggml_backend_synchronize(backend.get());

    std::vector<float>   lg((size_t) vocab * (size_t) rows);
    std::vector<int32_t> got((size_t) rows, -1);
    ggml_backend_tensor_get(logits, lg.data(), 0, lg.size() * sizeof(float));
    ggml_backend_tensor_get(ids, got.data(), 0, got.size() * sizeof(int32_t));

    int fails = 0;
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<float> one(lg.begin() + (size_t) r * vocab, lg.begin() + (size_t) (r + 1) * vocab);
        const int64_t want = sampler_greedy(one);
        if (want != (int64_t) got[(size_t) r]) {
            // A disagreement on an exact tie is the shader's documented tie rule; anything else is a defect.
            bool tie = false;
            for (int64_t i = 0; i < vocab && !tie; ++i) {
                if (i != want && one[(size_t) i] == one[(size_t) got[(size_t) r]]) {
                    tie = true;
                }
            }
            std::printf("  matvec row %lld: gpu argmax %d, sampler %lld%s\n", (long long) r, (int) got[(size_t) r],
                        (long long) want, tie ? " (exact tie; shader tie rule differs)" : " MISMATCH");
            if (!tie) {
                ++fails;
            }
        }
    }

    const clock_t_::time_point t0 = clock_t_::now();
    for (int64_t i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend.get(), g_ids);
        ggml_backend_synchronize(backend.get());
    }
    const double us_ids = std::chrono::duration<double, std::micro>(clock_t_::now() - t0).count() / (double) iters;

    const clock_t_::time_point t1 = clock_t_::now();
    for (int64_t i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend.get(), g_logits);
        ggml_backend_synchronize(backend.get());
    }
    const double us_logits = std::chrono::duration<double, std::micro>(clock_t_::now() - t1).count() / (double) iters;

    // The readback the engine does today: the whole row, not one index.
    std::vector<float> full((size_t) vocab * (size_t) rows);
    const clock_t_::time_point t2 = clock_t_::now();
    for (int64_t i = 0; i < iters; ++i) {
        ggml_backend_tensor_get(logits, full.data(), 0, full.size() * sizeof(float));
        g_sink += (int64_t) full[0];
    }
    const double us_read = std::chrono::duration<double, std::micro>(clock_t_::now() - t2).count() / (double) iters;

    std::printf("  matvec+argmax: %.1f us, matvec only: %.1f us, argmax node: %.1f us, full row readback: %.1f us (rows=%lld)\n",
                us_ids, us_logits, us_ids - us_logits, us_read, (long long) rows);
    std::printf("  row readback is %.1f KiB; one i32 per row is %.1f KiB\n",
                (double) (vocab * rows * 4) / 1024.0, (double) (rows * 4) / 1024.0);
    return fails == 0;
}

// ---------------------------------------------------------------------------------------------------------
// top-k (set-level; the candidate order is a separate question, see the report)

// Block-local top-k with the same predicate as the greedy reduction: a value beats a lower value, an exact
// tie goes to the lower token id.  Blocks are merged in ascending order.  This is the candidate set a fused
// kernel would return; whether it matches the sampler's partial_sort is what the caller checks.
void fused_topk(const float * x, int64_t n, int64_t block, int64_t k, std::vector<int64_t> & out) {
    out.clear();
    if (k <= 0 || n <= 0) {
        return;
    }
    if (block < 1) {
        block = 1;
    }
    const int64_t nb = (n + block - 1) / block;
    std::vector<std::vector<Cand>> per_block((size_t) nb);
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t lo = b * block;
        const int64_t hi = std::min(n, lo + block);
        std::vector<Cand> & keep = per_block[(size_t) b];
        for (int64_t i = lo; i < hi; ++i) {
            Cand c = { x[i], i };
            if (std::isnan(c.v)) {
                continue;
            }
            if ((int64_t) keep.size() < k) {
                keep.push_back(c);
                std::sort(keep.begin(), keep.end(), [](const Cand & a, const Cand & b) { return better(a, b); });
            } else if (better(c, keep.back())) {
                keep.back() = c;
                std::sort(keep.begin(), keep.end(), [](const Cand & a, const Cand & b) { return better(a, b); });
            }
        }
    }
    // merge the block lists, always taking the best remaining head
    std::vector<size_t> pos((size_t) nb, 0);
    while ((int64_t) out.size() < k) {
        int64_t best_b = -1;
        for (int64_t b = 0; b < nb; ++b) {
            if (pos[(size_t) b] >= per_block[(size_t) b].size()) {
                continue;
            }
            if (best_b < 0 || better(per_block[(size_t) b][pos[(size_t) b]], per_block[(size_t) best_b][pos[(size_t) best_b]])) {
                best_b = b;
            }
        }
        if (best_b < 0) {
            break;
        }
        out.push_back(per_block[(size_t) best_b][pos[(size_t) best_b]].i);
        ++pos[(size_t) best_b];
    }
}

// The sampler's own top-k, through llama_sampler_init_top_k(), on a fresh token_data array.
std::vector<int64_t> sampler_topk(const std::vector<float> & v, int32_t k) {
    std::vector<llama_token_data> cur(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        cur[i] = llama_token_data{(int32_t) i, v[i], 0.0f};
    }
    llama_token_data_array cp = { cur.data(), cur.size(), -1, false };
    llama_sampler * s = llama_sampler_init_top_k(k);
    llama_sampler_apply(s, &cp);
    llama_sampler_free(s);

    std::vector<int64_t> ids;
    const size_t m = std::min<size_t>((size_t) k, cp.size);
    for (size_t i = 0; i < m; ++i) {
        ids.push_back(cp.data[i].id);
    }
    return ids;
}

}  // namespace

int main(int argc, char ** argv) {
    int64_t vocab     = kDefaultVocab;
    int64_t block     = kDefaultBlock;
    int64_t iters     = kDefaultIters;
    int64_t synthetic = 64;
    int64_t topk      = 0;
    int64_t n_embd    = kDefaultMatvec;
    int64_t rows      = 1;
    bool    use_ggml  = false;
    bool    use_gpu   = false;
    bool    use_mv    = false;

    std::vector<std::string> real_dirs = { "build", "build/bin" };
    std::vector<std::string> real_files;
    std::string argmax_file;
    int64_t     expect_id = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "head-argmax-probe: %s needs an argument\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if      (a == "--real-dir")  real_dirs.push_back(need("--real-dir"));
        else if (a == "--logits")    real_files.push_back(need("--logits"));
        else if (a == "--vocab")     vocab     = std::atoll(need("--vocab"));
        else if (a == "--block")     block     = std::atoll(need("--block"));
        else if (a == "--iters")     iters     = std::atoll(need("--iters"));
        else if (a == "--synthetic") synthetic = std::atoll(need("--synthetic"));
        else if (a == "--topk")      topk      = std::atoll(need("--topk"));
        else if (a == "--n-embd")    n_embd    = std::atoll(need("--n-embd"));
        else if (a == "--rows")      rows      = std::atoll(need("--rows"));
        else if (a == "--ggml")      use_ggml  = true;
        else if (a == "--gpu")       use_gpu   = true;
        else if (a == "--matvec")    use_mv    = true;
        else if (a == "--argmax")    argmax_file = need("--argmax");
        else if (a == "--expect")    expect_id = std::atoll(need("--expect"));
        else {
            std::fprintf(stderr, "head-argmax-probe: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (vocab < 1 || block < 1 || iters < 1 || rows < 1) {
        std::fprintf(stderr, "head-argmax-probe: --vocab, --block, --iters and --rows must be positive\n");
        return 2;
    }

    // Compact gate form: one dumped row in, its argmax/margin out.  This is the check the model gate runs
    // on a --logits-file dump (Hy4-Flash-Compact, prompt 9707, expected token/argmax 15548).
    if (!argmax_file.empty()) {
        Row r;
        if (!load_row(argmax_file, vocab, r)) {
            std::fprintf(stderr, "head-argmax-probe: %s is not a %lld-float row\n", argmax_file.c_str(), (long long) vocab);
            return 2;
        }
        float    top1 = -std::numeric_limits<float>::infinity();
        float    top2 = -std::numeric_limits<float>::infinity();
        int      n_nan = 0;
        for (float x : r.v) {
            if (std::isnan(x)) { ++n_nan; continue; }
            if (x > top1) { top2 = top1; top1 = x; }
            else if (x > top2) { top2 = x; }
        }
        const int64_t got = sampler_greedy(r.v);
        std::printf("row %s: argmax %lld (%.7g), top2 %.7g, margin %.4g, NaN %d\n",
                    argmax_file.c_str(), (long long) got, (double) top1, (double) top2,
                    (double) top1 - (double) top2, n_nan);
        if (expect_id >= 0) {
            const bool ok = got == expect_id;
            std::printf("expected argmax %lld: %s\n", (long long) expect_id, ok ? "MATCH" : "MISMATCH");
            return ok ? 0 : 1;
        }
        return 0;
    }

    std::printf("head-argmax-probe: H18 fused greedy argmax vs llama_sampler_sample()\n");
    std::printf("vocab=%lld block=%lld iters=%lld rows=%lld synthetic=%lld topk=%lld\n",
                (long long) vocab, (long long) block, (long long) iters, (long long) rows,
                (long long) synthetic, (long long) topk);

    // ---- [1] the reduction against the real sampler on real rows --------------------------------------
    int n_seen = 0;
    std::vector<Row> real = collect_rows(real_dirs, real_files, vocab, n_seen);
    std::printf("\n[1] real rows: %d dumps, %d distinct\n", n_seen, (int) real.size());

    int fused_fail = 0;
    int tree_fail  = 0;
    int shader_tie = 0;
    int cpuop_tie  = 0;
    double min_margin = 0.0;
    std::string min_margin_name;

    std::vector<Cand> scratch;
    for (const Row & r : real) {
        const int64_t want = sampler_greedy(r.v);
        const int64_t got  = fused_greedy(r.v.data(), (int64_t) r.v.size(), block, scratch);
        if (got != want) {
            std::printf("  FUSED MISMATCH %s: fused %lld sampler %lld\n", r.name.c_str(), (long long) got, (long long) want);
            ++fused_fail;
        }
        if (fused_greedy_tree(r.v.data(), (int64_t) r.v.size(), block, scratch) != want) {
            std::printf("  TREE MISMATCH %s\n", r.name.c_str());
            ++tree_fail;
        }
        const int64_t sh = shader_argmax_rule(r.v, 64);
        const int64_t cp = ggml_cpu_argmax_rule(r.v);
        if (sh != want) { ++shader_tie; }
        if (cp != want) { ++cpuop_tie; }

        // top1 - top2, to show how much arithmetic change a fused kernel may absorb before the answer moves
        float top1 = -std::numeric_limits<float>::infinity();
        float top2 = -std::numeric_limits<float>::infinity();
        for (float x : r.v) {
            if (std::isnan(x)) continue;
            if (x > top1) { top2 = top1; top1 = x; }
            else if (x > top2) { top2 = x; }
        }
        const double margin = (double) top1 - (double) top2;
        if (min_margin_name.empty() || margin < min_margin) {
            min_margin = margin;
            min_margin_name = r.name;
        }
    }
    std::printf("  fused vs sampler: %d mismatches; tree-reduced: %d mismatches\n", fused_fail, tree_fail);
    std::printf("  argmax.comp emulation (64 lanes) would differ on %d; ggml CPU op rule on %d\n", shader_tie, cpuop_tie);
    std::printf("  smallest top1-top2 margin: %.3g logits (%s)\n", min_margin, min_margin_name.c_str());

    // ---- [2] adversarial rows -------------------------------------------------------------------------
    const std::vector<Case> cases = adversarial_cases(vocab);
    std::printf("\n[2] adversarial cases (n=%lld)\n", (long long) vocab);
    int adv_fail = 0;
    int adv_shader_diff = 0;
    int adv_cpuop_diff = 0;
    for (const Case & c : cases) {
        const int64_t want = sampler_greedy(c.v);
        const int64_t got  = fused_greedy(c.v.data(), (int64_t) c.v.size(), block, scratch);
        const int64_t sh   = shader_argmax_rule(c.v, 64);
        const int64_t cp   = ggml_cpu_argmax_rule(c.v);
        const char * mark = (got == want) ? "ok " : "BAD";
        if (got != want) { ++adv_fail; }
        if (sh != want)  { ++adv_shader_diff; }
        if (cp != want)  { ++adv_cpuop_diff; }
        std::printf("  %-12s %s sampler %6lld  fused %6lld  shader %6lld  cpuop %6lld\n",
                    c.name.c_str(), mark, (long long) want, (long long) got, (long long) sh, (long long) cp);
    }
    std::printf("  fused exact on %d/%d cases; argmax.comp emulation differs on %d, CPU op rule on %d\n",
                (int) cases.size() - adv_fail, (int) cases.size(), adv_shader_diff, adv_cpuop_diff);

    // ---- [3] block-size sweep and reduction-order independence ---------------------------------------
    std::printf("\n[3] block sweep (fused vs sampler on every real row + every case)\n");
    int sweep_fail = 0;
    for (int64_t bs : { 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 }) {
        int bad = 0;
        for (const Row & r : real) {
            if (fused_greedy(r.v.data(), (int64_t) r.v.size(), bs, scratch) != sampler_greedy(r.v)) {
                ++bad;
            }
        }
        for (const Case & c : cases) {
            if (fused_greedy(c.v.data(), (int64_t) c.v.size(), bs, scratch) != sampler_greedy(c.v)) {
                ++bad;
            }
        }
        std::printf("  block %5lld: %d mismatches\n", (long long) bs, bad);
        sweep_fail += bad;
    }

    // ---- [4] synthetic rows ---------------------------------------------------------------------------
    std::printf("\n[4] synthetic rows: %lld\n", (long long) synthetic);
    std::vector<Row> syn = synthetic_rows(synthetic, vocab, 0x51a7u);
    int syn_fail = 0;
    for (const Row & r : syn) {
        const int64_t want = sampler_greedy(r.v);
        if (fused_greedy(r.v.data(), (int64_t) r.v.size(), block, scratch) != want) {
            std::printf("  FUSED MISMATCH %s\n", r.name.c_str());
            ++syn_fail;
        }
        if (fused_greedy_tree(r.v.data(), (int64_t) r.v.size(), block, scratch) != want) {
            std::printf("  TREE MISMATCH %s\n", r.name.c_str());
            ++syn_fail;
        }
    }
    std::printf("  fused mismatches: %d\n", syn_fail);

    // ---- [5] what the sampler costs and what the fused pass costs, on this CPU ------------------------
    std::printf("\n[5] host cost per 120832-wide row (this CPU, %lld iterations)\n", (long long) iters);
    const Row * timing_row = nullptr;
    for (const Row & r : real) {
        if (r.name == "base-logits.bin") { timing_row = &r; break; }
    }
    if (timing_row == nullptr && !real.empty()) {
        timing_row = &real.front();
    }
    std::vector<float> fallback;
    if (timing_row == nullptr) {
        fallback.assign((size_t) vocab, 0.0f);
        fallback[15548] = 9.0f;
        timing_row = nullptr;   // use fallback below
    }
    const std::vector<float> & tv = timing_row != nullptr ? timing_row->v : fallback;
    const Timing t = time_row(tv, iters);
    std::printf("  fill+apply (llama_sampler_sample path): %7.1f us\n", t.fill_apply);
    std::printf("  fill only:                             %7.1f us\n", t.fill_only);
    std::printf("  greedy apply only:                     %7.1f us\n", t.apply_only);
    std::printf("  fused block=32:                        %7.1f us\n", t.fused_32);
    std::printf("  fused block=256:                       %7.1f us\n", t.fused_256);
    std::printf("  fused block=2048:                      %7.1f us\n", t.fused_2048);
    std::printf("  (row = %s; the row copy/upload is not in these numbers)\n",
                timing_row != nullptr ? timing_row->name.c_str() : "synthetic");

    // What the same chain costs when a verify pass samples several rows in one step: the fill is per row, so
    // the saving multiplies with the row count.
    if (real.size() >= (size_t) rows && rows > 1) {
        double sampler_all = 0.0;
        double fused_all   = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            const std::vector<float> & rv = real[(size_t) r].v;
            sampler_all += bench_us([&] {
                std::vector<llama_token_data> cur((size_t) vocab);
                for (int64_t i = 0; i < vocab; ++i) cur[(size_t) i] = llama_token_data{(int32_t) i, rv[(size_t) i], 0.0f};
                llama_token_data_array cp = { cur.data(), cur.size(), -1, false };
                llama_sampler * s = llama_sampler_init_greedy();
                llama_sampler_apply(s, &cp);
                llama_sampler_free(s);
                g_sink += cp.selected;
            }, std::max<int64_t>(1, iters / 4));
        }
        std::vector<Cand> s2;
        for (int64_t r = 0; r < rows; ++r) {
            const std::vector<float> & rv = real[(size_t) r].v;
            fused_all += bench_us([&] { g_sink += fused_greedy(rv.data(), (int64_t) rv.size(), block, s2); },
                                  std::max<int64_t>(1, iters / 4));
        }
        std::printf("  %lld-row step: sampler %.1f us, fused %.1f us\n",
                    (long long) rows, sampler_all, fused_all);
    }

    // ---- [6] top-k candidate set ----------------------------------------------------------------------
    int topk_bad = 0;
    if (topk > 0) {
        std::printf("\n[6] top-k candidate set: k=%lld\n", (long long) topk);
        int topk_boundary_ties = 0;
        std::vector<int64_t> want_ids, got_ids;
        for (const Row & r : real) {
            want_ids = sampler_topk(r.v, (int32_t) topk);
            fused_topk(r.v.data(), (int64_t) r.v.size(), block, topk, got_ids);
            std::sort(want_ids.begin(), want_ids.end());
            std::sort(got_ids.begin(), got_ids.end());
            if (want_ids != got_ids) {
                // A tie at the k-th value can select either id; report it separately from a wrong set.
                std::vector<float> wv, gv;
                for (int64_t i : want_ids) wv.push_back(r.v[(size_t) i]);
                for (int64_t i : got_ids) gv.push_back(r.v[(size_t) i]);
                std::sort(wv.begin(), wv.end());
                std::sort(gv.begin(), gv.end());
                if (wv == gv) {
                    ++topk_boundary_ties;
                } else {
                    std::printf("  TOPK MISMATCH %s\n", r.name.c_str());
                    ++topk_bad;
                }
            }
        }
        std::printf("  set mismatches: %d, boundary-tie-only: %d (over %d rows)\n",
                    topk_bad, topk_boundary_ties, (int) real.size());
        std::printf("  (the sampler's order is std::partial_sort's; a GPU top-k has to reproduce it at ties,\n"
                    "   which is why only the set is compared here)\n");
    }

    // ---- [7] the real GGML_OP_ARGMAX on the CPU backend ------------------------------------------------
    int ggml_cpu_bad = 0;
    if (use_ggml) {
        std::printf("\n[7] GGML_OP_ARGMAX on the CPU backend\n");
        std::vector<Row> some;
        const size_t lim = std::min<size_t>(real.size(), 64);
        for (size_t i = 0; i < lim; ++i) {
            some.push_back(real[i]);
        }
        for (const Case & c : cases) {
            some.push_back(Row{c.name, c.v});
        }
        int nan_diff = 0;
        int tie_diff = 0;
        double total_us = 0.0;
        for (const Row & r : some) {
            OpResult res;
            std::string err;
            if (!argmax_with_backend("CPU", r.v, res, err)) {
                std::printf("  %s\n", err.c_str());
                return 1;
            }
            total_us += res.us;
            const int64_t want = sampler_greedy(r.v);
            if (res.index != want) {
                // The CPU op keeps the last index on a tie and loses the running max across a NaN; both are
                // rules this probe reports rather than rules it gates on.  Anything else is a defect.
                bool nan_row = false;
                for (float x : r.v) {
                    if (std::isnan(x)) { nan_row = true; break; }
                }
                const bool tie = (res.index >= 0 && (size_t) res.index < r.v.size() && r.v[(size_t) res.index] == r.v[(size_t) want]);
                if (nan_row) {
                    ++nan_diff;
                } else if (tie) {
                    ++tie_diff;
                } else {
                    std::printf("  CPU OP MISMATCH %s: op %lld sampler %lld\n", r.name.c_str(),
                                (long long) res.index, (long long) want);
                    ++ggml_cpu_bad;
                }
            }
        }
        std::printf("  %d rows, %.1f us/op (compute+sync); NaN rows differ: %d, exact-tie rows differ: %d, defects: %d\n",
                    (int) some.size(), total_us / (double) some.size(), nan_diff, tie_diff, ggml_cpu_bad);
        std::printf("  (the CPU backend's row readback is a memcpy of host memory, not a device transfer)\n");
        std::printf("  (this op is not what a fused head would use unchanged: its tie rule is last-index and a NaN\n"
                    "   resets the running max; the sampler is first-index and ignores NaN)\n");
    }

    // ---- [8] the GPU op and a synthetic head-shaped matvec (slot must be free) ------------------------
    int gpu_bad = 0;
    if (use_gpu) {
        std::printf("\n[8] Vulkan0: GGML_OP_ARGMAX on the real rows and the head-shaped matvec\n");
        std::vector<Row> some;
        const size_t lim = std::min<size_t>(real.size(), 64);
        for (size_t i = 0; i < lim; ++i) {
            some.push_back(real[i]);
        }
        double total_us = 0.0;
        double total_row_read = 0.0;
        double total_idx_read = 0.0;
        for (const Row & r : some) {
            OpResult res;
            std::string err;
            if (!argmax_with_backend("Vulkan0", r.v, res, err)) {
                std::printf("  %s\n", err.c_str());
                return 1;
            }
            total_us       += res.us;
            total_row_read += res.row_read_us;
            total_idx_read += res.idx_read_us;
            const int64_t want = sampler_greedy(r.v);
            if (res.index != want) {
                bool tie = (res.index >= 0 && (size_t) res.index < r.v.size() && r.v[(size_t) res.index] == r.v[(size_t) want]);
                std::printf("  GPU ARGMAX %s: gpu %lld sampler %lld%s\n", r.name.c_str(),
                            (long long) res.index, (long long) want, tie ? " (tie)" : " MISMATCH");
                if (!tie) {
                    ++gpu_bad;
                }
            }
        }
        const double n_rows = (double) some.size();
        std::printf("  %d real rows, non-tie mismatches: %d\n", (int) some.size(), gpu_bad);
        std::printf("  GPU ARGMAX %.1f us/op; full row readback %.1f us; one i32 readback %.1f us\n",
                    total_us / n_rows, total_row_read / n_rows, total_idx_read / n_rows);
        if (use_mv) {
            std::string err;
            if (!matvec_with_backend("Vulkan0", n_embd, vocab, rows, std::max<int64_t>(1, iters / 10), err)) {
                std::printf("  %s\n", err.c_str());
                ++gpu_bad;
            }
        }
    }

    // The gate is the fused reduction (and, with --gpu, the Vulkan op on rows without an exact tie).  The
    // CPU op's tie/NaN differences are what this probe reports about the rule already in the tree, not a
    // failure of the reduction being tested.
    const int semantic_fail = fused_fail + tree_fail + adv_fail + sweep_fail + syn_fail + topk_bad + gpu_bad;
    std::printf("\nsummary: fused reduction %s (%d semantic failures; %d GGML_OP_ARGMAX CPU-rule differences reported)\n",
                semantic_fail == 0 ? "EXACT" : "FAILED", semantic_fail, ggml_cpu_bad);
    return semantic_fail == 0 ? 0 : 1;
}
