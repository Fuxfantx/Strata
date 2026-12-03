// topk-moe-probe.cpp - the router subgraph the Hy4 packs build, on one backend at a time.
//
// The graph is the same one llama-graph's build_moe_ffn produces for a sigmoid gate with a selection bias:
//
//   sigmoid(logits) -> add(bias) -> argsort_top_k -> view -> get_rows
//   -> reshape -> sum_rows -> clamp -> div -> reshape -> [scale]
//
// With fusion enabled the Vulkan backend collapses it into one TOPK_MOE dispatch; with GGML_VK_DISABLE_FUSION=1 it
// runs the nodes.  This tool runs either and dumps the selected ids and weights, so the two can be compared value for
// value without a 58 GiB model load.  Run it twice and compare with --compare.
//
//   topk-moe-probe -b Vulkan0 --dump fused
//   $env:GGML_VK_DISABLE_FUSION=1; topk-moe-probe -b Vulkan0 --dump unfused
//   topk-moe-probe --compare fused unfused
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct args {
    std::string backend = "Vulkan0";
    std::string gating  = "sigmoid";
    std::string dump;
    std::string logits_file;
    std::string bias_file;
    int64_t n_expert = 512;
    int64_t n_used   = 16;
    int64_t rows     = 1;
    bool    bias     = true;
    bool    norm     = true;
    float   scale    = 3.998f;
    bool    compare  = false;
    std::string cmp_a, cmp_b;
};

struct blob {
    int64_t n_expert = 0;
    int64_t n_used   = 0;
    int64_t rows     = 0;
    std::vector<int32_t> ids;
    std::vector<float> weights;
};

bool load_blob(const char * path, blob & b) {
    FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    int64_t hdr[3] = {};
    if (std::fread(hdr, sizeof(hdr[0]), 3, f) != 3) {
        std::fclose(f);
        return false;
    }
    b.n_expert = hdr[0];
    b.n_used   = hdr[1];
    b.rows     = hdr[2];
    b.ids.resize((size_t) b.n_used * b.rows);
    b.weights.resize((size_t) b.n_used * b.rows);
    const bool ok = std::fread(b.ids.data(), sizeof(int32_t), b.ids.size(), f) == b.ids.size() &&
                    std::fread(b.weights.data(), sizeof(float), b.weights.size(), f) == b.weights.size();
    std::fclose(f);
    return ok;
}

int compare(const std::string & pa, const std::string & pb) {
    blob a, b;
    if (!load_blob(pa.c_str(), a) || !load_blob(pb.c_str(), b)) {
        return 2;
    }
    if (a.n_expert != b.n_expert || a.n_used != b.n_used || a.rows != b.rows) {
        std::fprintf(stderr, "shape mismatch\n");
        return 2;
    }
    int    id_mismatch = 0;
    int    set_mismatch = 0;
    double w_max = 0.0;
    double w_rms = 0.0;
    for (int64_t r = 0; r < a.rows; ++r) {
        std::vector<int32_t> ia(a.ids.begin() + r*a.n_used, a.ids.begin() + (r+1)*a.n_used);
        std::vector<int32_t> ib(b.ids.begin() + r*b.n_used, b.ids.begin() + (r+1)*b.n_used);
        for (int64_t k = 0; k < a.n_used; ++k) {
            if (ia[k] != ib[k]) {
                id_mismatch++;
            }
            w_max = std::max(w_max, (double) std::fabs(a.weights[(size_t) r*a.n_used + k] -
                                                      b.weights[(size_t) r*b.n_used + k]));
            const double d = (double) a.weights[(size_t) r*a.n_used + k] - b.weights[(size_t) r*b.n_used + k];
            w_rms += d*d;
        }
        std::sort(ia.begin(), ia.end());
        std::sort(ib.begin(), ib.end());
        if (ia != ib) {
            set_mismatch++;
        }
    }
    w_rms = std::sqrt(w_rms / (double) (a.rows * a.n_used));
    std::printf("rows %lld n_used %lld: id order mismatch %d, id set mismatch %d, weight max|diff| %.9g, rms %.9g\n",
            (long long) a.rows, (long long) a.n_used, id_mismatch, set_mismatch, w_max, w_rms);
    for (int64_t r = 0; r < a.rows && r < 4; ++r) {
        std::printf("row %lld fused  :", (long long) r);
        for (int64_t k = 0; k < a.n_used; ++k) std::printf(" %d", a.ids[(size_t) r*a.n_used + k]);
        std::printf("\nrow %lld unfused:", (long long) r);
        for (int64_t k = 0; k < b.n_used; ++k) std::printf(" %d", b.ids[(size_t) r*b.n_used + k]);
        std::printf("\n");
    }
    return (id_mismatch == 0 && set_mismatch == 0) ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (s == "-b" || s == "--backend") a.backend = next();
        else if (s == "--gating")    a.gating = next();
        else if (s == "--n-expert")  a.n_expert = std::atoll(next());
        else if (s == "--n-used")    a.n_used = std::atoll(next());
        else if (s == "--rows")      a.rows = std::atoll(next());
        else if (s == "--no-bias")   a.bias = false;
        else if (s == "--no-norm")   a.norm = false;
        else if (s == "--scale")     a.scale = (float) std::atof(next());
        else if (s == "--dump")      a.dump = next();
        else if (s == "--logits")    a.logits_file = next();
        else if (s == "--bias-file") a.bias_file = next();
        else if (s == "--compare")   { a.compare = true; a.cmp_a = next(); a.cmp_b = next(); }
        else {
            std::fprintf(stderr, "unknown argument %s\n", s.c_str());
            return 2;
        }
    }

    if (a.compare) {
        return compare(a.cmp_a, a.cmp_b);
    }

    const bool sigmoid = a.gating == "sigmoid";
    if (!sigmoid && a.gating != "softmax") {
        std::fprintf(stderr, "gating must be sigmoid or softmax\n");
        return 2;
    }
    if (a.n_expert <= 0 || a.n_used <= 0 || a.n_used > a.n_expert || a.rows <= 0) {
        std::fprintf(stderr, "bad shape\n");
        return 2;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (a.backend == ggml_backend_dev_name(d)) {
            dev = d;
            break;
        }
    }
    if (dev == nullptr) {
        std::fprintf(stderr, "no such backend device: %s\n", a.backend.c_str());
        return 1;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend.get());

    ggml_init_params ip = { /*mem_size*/ 64u * 1024 * 1024, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a.n_expert, a.rows);
    ggml_set_name(logits, "logits");
    ggml_tensor * bias = nullptr;
    if (a.bias) {
        bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, a.n_expert);
        ggml_set_name(bias, "exp_probs_b");
    }

    // the same node sequence as llama-graph's build_moe_ffn with norm and scale
    ggml_tensor * probs = sigmoid ? ggml_sigmoid(ctx.get(), logits) : ggml_soft_max(ctx.get(), logits);
    ggml_set_name(probs, "probs");
    ggml_tensor * selection = probs;
    if (bias != nullptr) {
        selection = ggml_add(ctx.get(), probs, bias);
        ggml_set_name(selection, "selection_probs");
    }
    ggml_tensor * ids = ggml_argsort_top_k(ctx.get(), selection, a.n_used);
    ggml_set_name(ids, "selected_experts");
    ggml_tensor * weights = ggml_get_rows(ctx.get(), ggml_reshape_3d(ctx.get(), probs, 1, a.n_expert, a.rows), ids);
    ggml_set_name(weights, "weights");
    if (a.norm) {
        weights = ggml_reshape_2d(ctx.get(), weights, a.n_used, a.rows);
        ggml_tensor * sum = ggml_sum_rows(ctx.get(), weights);
        sum = ggml_clamp(ctx.get(), sum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(ctx.get(), weights, sum);
        weights = ggml_reshape_3d(ctx.get(), weights, 1, a.n_used, a.rows);
    }
    if (a.scale != 0.0f && a.scale != 1.0f) {
        weights = ggml_scale(ctx.get(), weights, a.scale);
    }
    ggml_set_name(weights, "weights");

    if (std::getenv("TOPK_PROBE_TRACE") != nullptr) { std::fprintf(stderr, "[probe] graph built\n"); std::fflush(stderr); }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (buf == nullptr) {
        std::fprintf(stderr, "allocation failed\n");
        return 1;
    }
    if (std::getenv("TOPK_PROBE_TRACE") != nullptr) { std::fprintf(stderr, "[probe] allocated\n"); std::fflush(stderr); }

    std::vector<float> x((size_t) a.n_expert * a.rows);
    if (!a.logits_file.empty()) {
        FILE * f = std::fopen(a.logits_file.c_str(), "rb");
        if (f == nullptr || std::fread(x.data(), sizeof(float), x.size(), f) != x.size()) {
            std::fprintf(stderr, "cannot read %s\n", a.logits_file.c_str());
            return 1;
        }
        std::fclose(f);
    } else {
        std::mt19937 rng(0x5EED);
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        for (float & v : x) v = dist(rng);
    }
    ggml_backend_tensor_set(logits, x.data(), 0, x.size() * sizeof(float));
    std::vector<float> bv((size_t) a.n_expert);
    if (bias != nullptr) {
        if (!a.bias_file.empty()) {
            FILE * f = std::fopen(a.bias_file.c_str(), "rb");
            if (f == nullptr || std::fread(bv.data(), sizeof(float), bv.size(), f) != bv.size()) {
                std::fprintf(stderr, "cannot read %s\n", a.bias_file.c_str());
                return 1;
            }
            std::fclose(f);
        } else {
            std::mt19937 rng(0xB1A5);
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            for (float & v : bv) v = dist(rng);
        }
        ggml_backend_tensor_set(bias, bv.data(), 0, bv.size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, weights);

    if (std::getenv("TOPK_PROBE_TRACE") != nullptr) { std::fprintf(stderr, "[probe] compute\n"); std::fflush(stderr); }
    ggml_backend_graph_compute(backend.get(), gf);
    if (std::getenv("TOPK_PROBE_TRACE") != nullptr) { std::fprintf(stderr, "[probe] synchronize\n"); std::fflush(stderr); }
    ggml_backend_synchronize(backend.get());
    if (std::getenv("TOPK_PROBE_TRACE") != nullptr) { std::fprintf(stderr, "[probe] readback\n"); std::fflush(stderr); }

    std::vector<int32_t> hid((size_t) a.n_used * a.rows);
    std::vector<float>   hw((size_t) a.n_used * a.rows);
    // ids is a view into the full argsort row (row stride n_expert), so read one row at a time
    for (int64_t r = 0; r < a.rows; ++r) {
        ggml_backend_tensor_get(ids, hid.data() + (size_t) r * a.n_used,
                (size_t) r * ids->nb[1], (size_t) a.n_used * sizeof(int32_t));
        ggml_backend_tensor_get(weights, hw.data() + (size_t) r * a.n_used,
                (size_t) r * weights->nb[2], (size_t) a.n_used * sizeof(float));
    }

    std::printf("%s n_expert %lld n_used %lld rows %lld gating %s bias %d norm %d scale %.6g:\n",
            a.backend.c_str(), (long long) a.n_expert, (long long) a.n_used, (long long) a.rows,
            a.gating.c_str(), (int) a.bias, (int) a.norm, (double) a.scale);
    for (int64_t r = 0; r < a.rows; ++r) {
        std::printf("row %lld ids:", (long long) r);
        for (int64_t k = 0; k < a.n_used; ++k) std::printf(" %d", hid[(size_t) r*a.n_used + k]);
        std::printf("\nrow %lld weights:", (long long) r);
        for (int64_t k = 0; k < a.n_used; ++k) std::printf(" %.7g", (double) hw[(size_t) r*a.n_used + k]);
        std::printf("\n");
    }

    if (!a.dump.empty()) {
        FILE * f = std::fopen((a.dump + ".bin").c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "cannot write %s.bin\n", a.dump.c_str());
            return 1;
        }
        const int64_t hdr[3] = { a.n_expert, a.n_used, a.rows };
        std::fwrite(hdr, sizeof(hdr[0]), 3, f);
        std::fwrite(hid.data(), sizeof(int32_t), hid.size(), f);
        std::fwrite(hw.data(), sizeof(float), hw.size(), f);
        std::fclose(f);
        FILE * g = std::fopen((a.dump + ".in").c_str(), "wb");
        if (g != nullptr) {
            std::fwrite(x.data(), sizeof(float), x.size(), g);
            std::fwrite(bv.data(), sizeof(float), bv.size(), g);
            std::fclose(g);
        }
        std::fprintf(stderr, "wrote %s.bin and %s.in\n", a.dump.c_str(), a.dump.c_str());
    }
    return 0;
}
