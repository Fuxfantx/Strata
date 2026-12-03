// conv-probe.cpp - time and check one GGML_OP_CONV_2D on one device backend, in isolation.
//
// The vision encoders this branch carries reach CONV_2D through the STRATA_CONV2D_DIRECT gate in ggml_conv_2d (and
// through ggml_conv_2d_direct in test-backend-ops).  This tool is how the cooperative-matrix conv is gated: the same
// graph runs through the mm path and through conv_x290, in interleaved rounds inside one engine process, and the
// outputs are compared with the CPU reference.
//
//   conv-probe -b Vulkan0 --case qwen --verify
//   conv-probe -b Vulkan0 --case all --ab
//   conv-probe -b Vulkan0 --case g-3x3s1p1 --ab --verify
//
// The first cases are the carried projector shapes (stride == filter, no padding); the g-* cases are the generic
// forms conv_x290 was extended to: f16 filters, stride not equal to the filter, padding, dilation, unequal strides.
//
// GGML_VK_DISABLE_CONV_X290=1 forces the conv2d_mm path.  It is read per dispatch, so --ab can switch it between
// rounds without restarting the engine.
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

ggml_backend_dev_t find_device(const std::string & name) {
    if (!name.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (name == ggml_backend_dev_name(d)) return d;
        }
        return nullptr;
    }
    if (ggml_backend_dev_t d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) return d;
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

std::vector<float> random_values(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = dist(rng);
    return f;
}

void upload(ggml_tensor * t, const std::vector<float> & f) {
    ggml_backend_tensor_set(t, f.data(), 0, f.size() * sizeof(float));
}

void upload_f16(ggml_tensor * t, const std::vector<float> & f) {
    std::vector<ggml_fp16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = ggml_fp32_to_fp16(f[i]);
    ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
}

struct conv_case {
    const char * name;
    int64_t iw, ih, ic, oc;   // input width, height, channels; output channels
    int64_t kw, kh;           // kernel size
    int s0, s1, p0, p1, d0, d1;
    ggml_type knl_type;
};

// The two carried projector patch embeddings and the two Hy4 merger convolutions, at the shapes the encoders build,
// then the generic forms.
const conv_case cases[] = {
    { "debug",        8,   8,   16,   64,   1,  1, 1,1, 0,0, 1,1, GGML_TYPE_F32 },
    { "dbg-k768",   128, 128,    3,   64,  16, 16, 16,16, 0,0, 1,1, GGML_TYPE_F32 },
    { "dbg-2pix",    16,   8,   16,   64,   1,  1, 1,1, 0,0, 1,1, GGML_TYPE_F32 },
    { "dbg-2oc",      8,   8,   16,  128,   1,  1, 1,1, 0,0, 1,1, GGML_TYPE_F32 },
    { "qwen-patch", 512, 512,    3, 1152,  16, 16, 16,16, 0,0, 1,1, GGML_TYPE_F32 },
    { "hy4-patch",  512, 512,    3, 1152,  16, 16, 16,16, 0,0, 1,1, GGML_TYPE_F32 },
    { "hy4-merger",  32,  32, 1152, 4608,   2,  2, 2,2, 0,0, 1,1, GGML_TYPE_F32 },
    { "hy4-mm1",     16,  16, 4608, 3072,   1,  1, 1,1, 0,0, 1,1, GGML_TYPE_F32 },
    // Generic forms: what conv2d_mm covers and conv_x290 now claims to.
    { "g-3x3s1p1",  256, 256,  192,   96,   3,  3, 1,1, 1,1, 1,1, GGML_TYPE_F32 },
    { "g-3x3s2p1",   32,  32,   96,   48,   3,  3, 2,2, 1,1, 1,1, GGML_TYPE_F32 },
    { "g-3x3d2f16",  23,  19,   16,  128,   3,  3, 1,1, 1,1, 2,2, GGML_TYPE_F16 },
    { "g-4x2s2x1",   19,  17,   16,   33,   4,  2, 2,1, 1,0, 1,1, GGML_TYPE_F16 },
    { "g-1x1f16",    16,  16, 4608, 3072,   1,  1, 1,1, 0,0, 1,1, GGML_TYPE_F16 },
    { "g-11x11",    141, 133,   25,   12,  11, 11, 3,5, 5,2, 2,4, GGML_TYPE_F32 },
};
const int n_cases = (int) (sizeof(cases) / sizeof(cases[0]));

struct graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * kernel = nullptr;
    ggml_tensor * input  = nullptr;
    ggml_tensor * output = nullptr;
    ggml_cgraph * gf = nullptr;
};

graph build(const conv_case & c, ggml_backend_t backend) {
    graph g;
    ggml_init_params ip = { /*mem_size*/ 512u * 1024 * 1024, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    g.ctx.reset(ggml_init(ip));
    g.kernel = ggml_new_tensor_4d(g.ctx.get(), c.knl_type, c.kw, c.kh, c.ic, c.oc);
    g.input  = ggml_new_tensor_4d(g.ctx.get(), GGML_TYPE_F32, c.iw, c.ih, c.ic, 1);
    ggml_set_name(g.kernel, "kernel");
    ggml_set_name(g.input, "input");
    g.output = ggml_conv_2d_direct(g.ctx.get(), g.kernel, g.input, c.s0, c.s1, c.p0, c.p1, c.d0, c.d1);
    g.gf = ggml_new_graph(g.ctx.get());
    ggml_build_forward_expand(g.gf, g.output);
    g.buf.reset(ggml_backend_alloc_ctx_tensors(g.ctx.get(), backend));
    return g;
}

void set_config(const char * cfg) {
#ifdef _WIN32
    _putenv_s("GGML_VK_DISABLE_CONV_X290", std::strcmp(cfg, "mm") == 0 ? "1" : "");
#else
    if (std::strcmp(cfg, "mm") == 0) {
        setenv("GGML_VK_DISABLE_CONV_X290", "1", 1);
    } else {
        unsetenv("GGML_VK_DISABLE_CONV_X290");
    }
#endif
}

struct stats {
    double max_abs = 0.0;
    double nmse = 0.0;
    double cosine = 0.0;
    size_t nan = 0;
};

stats compare(const std::vector<float> & a, const std::vector<float> & b) {
    stats s;
    double sum_d2 = 0.0, sum_a2 = 0.0, sum_b2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            ++s.nan;
            continue;
        }
        const double d = (double) a[i] - (double) b[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        sum_d2 += d * d;
        sum_a2 += (double) a[i] * (double) a[i];
        sum_b2 += (double) b[i] * (double) b[i];
        dot += (double) a[i] * (double) b[i];
    }
    s.nmse = sum_a2 > 0.0 ? sum_d2 / sum_a2 : 0.0;
    s.cosine = (sum_a2 > 0.0 && sum_b2 > 0.0) ? dot / std::sqrt(sum_a2 * sum_b2) : 0.0;
    return s;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string backend_name;
    std::string want_case = "all";
    std::string variant;
    int reps = 20;
    bool verify = false;
    bool ab = false;
    std::string dump_prefix;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-b" || a == "--backend") backend_name = next();
        else if (a == "--case")                  want_case = next();
        else if (a == "--variant")               variant = next();
        else if (a == "--reps")                  reps = std::atoi(next());
        else if (a == "--verify")                verify = true;
        else if (a == "--ab")                    ab = true;
        else if (a == "--dump")                  dump_prefix = next();
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (reps <= 0) reps = 20;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_device(backend_name);
    if (dev == nullptr) {
        std::fprintf(stderr, "no such backend device: %s\n", backend_name.c_str());
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            std::fprintf(stderr, "  %s\n", ggml_backend_dev_name(ggml_backend_dev_get(i)));
        }
        return 1;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    std::vector<std::string> configs;
    if (ab) {
        configs = { "mm", "x290" };
    } else {
        configs = { variant.empty() ? "default" : variant };
    }
    if (!variant.empty() && !ab) set_config(variant.c_str());

    for (int ci = 0; ci < n_cases; ++ci) {
        const conv_case & c = cases[ci];
        if (want_case != "all" && want_case != c.name) continue;

        graph g = build(c, backend.get());
        if (g.buf == nullptr) {
            std::fprintf(stderr, "%s: allocation failed\n", c.name);
            return 1;
        }
        const std::vector<float> hk = random_values((size_t) ggml_nelements(g.kernel), 1);
        const std::vector<float> hx = random_values((size_t) ggml_nelements(g.input), 2);
        const auto upload_kernel = [&](ggml_tensor * t) {
            if (t->type == GGML_TYPE_F16) upload_f16(t, hk); else upload(t, hk);
        };
        upload_kernel(g.kernel);
        upload(g.input, hx);
        const int64_t n_pix = g.output->ne[3] * g.output->ne[1] * g.output->ne[0];
        const double flops = 2.0 * (double) c.oc * (double) n_pix * (double) (c.ic * c.kw * c.kh);
        const size_t ne = (size_t) ggml_nelements(g.output);

        // The CPU reference is computed once per case, from the same tensors.
        std::vector<float> cpu_out;
        if (verify) {
            ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
            graph gc = build(c, cpu);
            if (gc.buf == nullptr) {
                std::fprintf(stderr, "%s: cpu allocation failed\n", c.name);
                return 1;
            }
            upload_kernel(gc.kernel);
            upload(gc.input, hx);
            ggml_backend_graph_compute(cpu, gc.gf);
            ggml_backend_synchronize(cpu);
            cpu_out.resize(ne);
            ggml_backend_tensor_get(gc.output, cpu_out.data(), 0, ne * sizeof(float));
            ggml_backend_free(cpu);
        }

        std::printf("%s %s: in [%lld %lld %lld] kernel [%lld %lld %lld %lld %s] s [%d %d] p [%d %d] d [%d %d] "
                    "out [%lld %lld %lld %lld]\n",
                    c.name, ggml_backend_dev_name(dev),
                    (long long) c.iw, (long long) c.ih, (long long) c.ic,
                    (long long) c.kw, (long long) c.kh, (long long) c.ic, (long long) c.oc,
                    c.knl_type == GGML_TYPE_F16 ? "f16" : "f32", c.s0, c.s1, c.p0, c.p1, c.d0, c.d1,
                    (long long) g.output->ne[0], (long long) g.output->ne[1], (long long) g.output->ne[2],
                    (long long) g.output->ne[3]);

        auto run = [&]() {
            ggml_backend_graph_compute(backend.get(), g.gf);
            ggml_backend_synchronize(backend.get());
        };

        // Warm every configuration so pipeline creation is not part of any timed round.
        for (const std::string & cfg : configs) {
            set_config(cfg.c_str());
            run();
        }

        std::vector<double> total(configs.size(), 0.0);
        std::vector<std::vector<float>> outs(configs.size());
        const int rounds = 6;
        for (int r = 0; r < rounds; ++r) {
            for (size_t k = 0; k < configs.size(); ++k) {
                set_config(configs[k].c_str());
                const double t0 = now_ms();
                for (int i = 0; i < reps; ++i) run();
                total[k] += now_ms() - t0;
                if (r == 0) {
                    outs[k].resize(ne);
                    ggml_backend_tensor_get(g.output, outs[k].data(), 0, ne * sizeof(float));
                }
            }
        }

        for (size_t k = 0; k < configs.size(); ++k) {
            const double us = total[k] / (rounds * reps) * 1000.0;
            std::printf("  %-8s %9.1f us/op  %9.2f GFLOP/s", configs[k].c_str(), us, flops / us / 1e3);
            if (verify) {
                const stats s = compare(outs[k], cpu_out);
                std::printf("  | vs cpu: max_abs %.3e  nmse %.3e  cos %.7f  nan %zu",
                            s.max_abs, s.nmse, s.cosine, s.nan);
            }
            std::printf("\n");
        }
        if (!dump_prefix.empty()) {
            for (size_t k = 0; k < configs.size(); ++k) {
                FILE * f = std::fopen((dump_prefix + "." + c.name + "." + configs[k] + ".bin").c_str(), "wb");
                if (f != nullptr) { std::fwrite(outs[k].data(), sizeof(float), outs[k].size(), f); std::fclose(f); }
            }
            if (verify) {
                FILE * f = std::fopen((dump_prefix + "." + c.name + ".cpu.bin").c_str(), "wb");
                if (f != nullptr) { std::fwrite(cpu_out.data(), sizeof(float), cpu_out.size(), f); std::fclose(f); }
            }
        }
        if (ab && verify) {
            const stats a = compare(outs[0], outs[1]);
            std::printf("  x290 vs mm: max_abs %.3e nmse %.3e cos %.7f nan %zu\n",
                        a.max_abs, a.nmse, a.cosine, a.nan);
        }
        std::fflush(stdout);
    }

    set_config("default");
    ggml_backend_free(backend.get());
    backend.release();
    return 0;
}
