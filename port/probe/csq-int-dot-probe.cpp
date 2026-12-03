// csq-int-dot-probe.cpp - the Hy4c CPU integer dot (int8 codebook x Q8_1 activation) against a float reference.
//
//   csq-int-dot-probe               direct dot calls: weight codes, q8_1 blocks, no backend and no model
//   csq-int-dot-probe --int8-dot    also runs one CPU MUL_MAT through the STRATA_HY4C_INT8_DOT trait gate
//
// The synthetic codebooks are the ones the integer kernels can reproduce: the scalar tables are the affine line
// level(k) = a + s*k the HY4C_DP4A shader assumes, and the vector tables are whole int8 levels times one scale,
// which is exactly what the int8 copy stores.  The reference dequantises both sides in f32 and dots in double.
//
// The scalar dot follows the shader: each 32-value group contributes x_scale * (a * s_q8 + s * d_q8 * sum(code*q)).
// The vector dot is x_scale * d_q8 * cb_scale * sum(level(code)*q).  Either inner sum is int32.
//
// --int8-dot must set the environment variable before the CPU backend is created, so it is done at the top of main.
// A result that matches the q8_1-dequantised reference and not the f32-activation one proves the integer activation
// path ran, because the f32 path would match the latter.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ggml-quants.h is internal to the ggml tree; these are the GGML_API entry points the probe uses.
extern "C" {
void ggml_hy4c_set_codebooks(const float * csq8, const float * csq4, const float * vq4_128, const float * vq4_64);
void ggml_hy4c_set_int_codebooks(const int8_t * csq8, const int8_t * csq4, const int8_t * vq4_128,
                                 const int8_t * vq4_64, const float * scales, int mask);
void ggml_hy4c_bind_scales(const char * name, const void * codes, size_t n_blocks, const float * scales,
                           size_t nb_row, size_t blk_bytes);
void ggml_hy4c_reset_scales(void);
void dequantize_row_csq8    (const void * x, float * y, int64_t k);
void dequantize_row_csq4    (const void * x, float * y, int64_t k);
void dequantize_row_vq4_128 (const void * x, float * y, int64_t k);
void dequantize_row_vq4_64  (const void * x, float * y, int64_t k);
void quantize_row_q8_1_ref(const float * x, void * y, int64_t k);
void ggml_vec_dot_csq8_q8_1   (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_csq4_q8_1   (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_vq4_128_q8_1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_vq4_64_q8_1 (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
}

namespace {

constexpr int64_t QK     = 512;   // QK_HY4C
constexpr int64_t QK8    = 32;    // QK8_1
constexpr float   TOL    = 2.0e-3f;
constexpr int64_t K_DIRECT = 1024;  // two 512-weight blocks
constexpr int64_t K_MM     = 1024;
constexpr int64_t M_MM     = 4;
constexpr int64_t N_MM     = 2;

// block_q8_1 without the ggml union: d, s = d*sum(qs), then the int8 quants.
struct q8_1_block {
    uint16_t d;
    uint16_t s;
    int8_t   qs[QK8];
};
static_assert(sizeof(q8_1_block) == 2 * sizeof(uint16_t) + QK8, "block_q8_1 layout");

float half_to_float(uint16_t h) {
    ggml_fp16_t v;
    std::memcpy(&v, &h, sizeof(h));
    return ggml_fp16_to_fp32(v);
}

struct type_case {
    const char *   name;
    enum ggml_type type;
    int            bits;
    int            ncodes;    // codes per 512-weight block
    size_t         blk_bytes;
    int            cb_n;      // float codebook entries
    bool           vector;
    void (*dot)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    void (*deq)(const void *, float *, int64_t);
};

const type_case TYPES[4] = {
    { "csq8",    GGML_TYPE_CSQ8,    3, 512, 192, 8,   false, ggml_vec_dot_csq8_q8_1,    dequantize_row_csq8    },
    { "csq4",    GGML_TYPE_CSQ4,    2, 512, 128, 4,   false, ggml_vec_dot_csq4_q8_1,    dequantize_row_csq4    },
    { "vq4_128", GGML_TYPE_VQ4_128, 7, 128, 112, 128, true,  ggml_vec_dot_vq4_128_q8_1, dequantize_row_vq4_128 },
    { "vq4_64",  GGML_TYPE_VQ4_64,  6, 128, 96,  64,  true,  ggml_vec_dot_vq4_64_q8_1,  dequantize_row_vq4_64  },
};

struct codebook_tables {
    float csq8[8];
    float csq4[4];
    float vq4_128[128 * 4];
    float vq4_64[64 * 4];
};

// The vector tables are int8 levels times one scale; the level pattern visits every residue, so |level| = 127
// occurs and the derived normalisation must give the same table and scale back.
void install_affine_codebooks(codebook_tables & cb, float a8, float s8, float a4, float s4) {
    for (int i = 0; i < 8; ++i) cb.csq8[i] = a8 + s8 * (float) i;
    for (int i = 0; i < 4; ++i) cb.csq4[i] = a4 + s4 * (float) i;
    for (int i = 0; i < 128 * 4; ++i) cb.vq4_128[i] = (float) (((i * 53) % 255) - 127) * 0.02f;
    for (int i = 0; i < 64 * 4; ++i)  cb.vq4_64[i]  = (float) (((i * 97) % 255) - 127) * 0.02f;
}

std::vector<int> make_codes(int n, int cb_n, uint32_t seed) {
    std::vector<int> out((size_t) n);
    uint32_t st = seed;
    for (int & c : out) {
        st = st * 1664525u + 1013904223u;
        c = (int) ((st >> 8) % (uint32_t) cb_n);
    }
    return out;
}

// Same bit stream hy4c_unpack reads: codes LSB first inside little-endian 32-bit words.
std::vector<uint8_t> pack_codes(const std::vector<int> & codes, int bits) {
    std::vector<uint8_t> out((codes.size() * (size_t) bits + 31u) / 32u * 4u, 0);
    uint64_t acc = 0;
    int      nb  = 0;
    size_t   pos = 0;
    for (int c : codes) {
        acc |= (uint64_t) (uint32_t) c << nb;
        nb  += bits;
        while (nb >= 32) {
            uint32_t w = (uint32_t) acc;
            std::memcpy(out.data() + pos, &w, sizeof(w));
            pos += 4;
            acc >>= 32;
            nb   -= 32;
        }
    }
    if (nb > 0) {
        uint32_t w = (uint32_t) acc;
        std::memcpy(out.data() + pos, &w, sizeof(w));
    }
    return out;
}

std::vector<uint8_t> make_weights(const type_case & t, int64_t k, uint32_t seed) {
    std::vector<uint8_t> codes;
    const int64_t nb = k / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const std::vector<uint8_t> blk =
            pack_codes(make_codes(t.ncodes, t.cb_n, seed + 7919u * (uint32_t) b), t.bits);
        codes.insert(codes.end(), blk.begin(), blk.end());
    }
    return codes;
}

std::vector<float> make_activation(int64_t k, int64_t row) {
    std::vector<float> x((size_t) k);
    for (int64_t j = 0; j < k; ++j) {
        const float jf = (float) j;
        x[(size_t) j] = 0.6f * std::sin(0.37f * jf + 0.13f * (float) row)
                      + 0.4f * std::cos(0.11f * jf - 0.07f * (float) row)
                      + 0.05f * (float) ((j % 17) - 8) / 8.0f;
    }
    return x;
}

std::vector<float> make_scales(int64_t n, float base) {
    std::vector<float> sc((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        sc[(size_t) i] = base * (1.0f + (float) (i % 3));
    }
    return sc;
}

double dot_q8_ref(const float * w, const std::vector<q8_1_block> & q8) {
    double acc = 0.0;
    for (size_t b = 0; b < q8.size(); ++b) {
        const float d = half_to_float(q8[b].d);
        for (int j = 0; j < QK8; ++j) {
            acc += (double) w[b * QK8 + j] * (double) (d * (float) q8[b].qs[j]);
        }
    }
    return acc;
}

double dot_f32_ref(const float * a, const float * b, int64_t k) {
    double acc = 0.0;
    for (int64_t j = 0; j < k; ++j) {
        acc += (double) a[j] * (double) b[j];
    }
    return acc;
}

double rel_err(double got, double ref) {
    return std::fabs(got - ref) / std::max(std::fabs(ref), 1e-30);
}

struct result {
    double rel_q8   = 0.0;
    double rel_f32  = 0.0;
    double got      = 0.0;
    double ref_q8   = 0.0;
    bool   pass     = false;
};

void print_line(const char * tag, const type_case & t, int64_t k, const result & r, const char * extra) {
    std::printf("[%s] %-7s k=%-5lld int=%+.6e ref(q8_1)=%+.6e rel=%.3e tol=%.1e %s%s\n",
                tag, t.name, (long long) k, r.got, r.ref_q8, r.rel_q8, (double) TOL,
                r.pass ? "PASS" : "FAIL", extra);
}

// Direct call: one weight row of k values and its q8_1 activation, no ggml backend involved.
result direct_test(const type_case & t, int64_t k, const char * note) {
    const int64_t nb = k / QK;
    const std::vector<uint8_t> codes = make_weights(t, k, 0x51ed2701u);
    const std::vector<float>   scales = make_scales(nb, 0.03125f);
    const std::vector<float>   x = make_activation(k, 0);

    ggml_hy4c_reset_scales();
    ggml_hy4c_bind_scales("probe.direct", codes.data(), (size_t) nb, scales.data(), (size_t) nb, t.blk_bytes);

    std::vector<float> w((size_t) k);
    t.deq(codes.data(), w.data(), k);

    std::vector<q8_1_block> q8((size_t) (k / QK8));
    quantize_row_q8_1_ref(x.data(), q8.data(), k);

    float got = 0.0f;
    t.dot((int) k, &got, 0, codes.data(), 0, q8.data(), 0, 1);

    result r;
    r.got    = (double) got;
    r.ref_q8 = dot_q8_ref(w.data(), q8);
    r.rel_q8 = rel_err(r.got, r.ref_q8);
    r.rel_f32 = rel_err(r.got, dot_f32_ref(w.data(), x.data(), k));
    r.pass = r.rel_q8 <= (double) TOL;
    print_line("direct", t, k, r, note);
    return r;
}

// One CPU MUL_MAT through the trait gate: the backend converts the f32 activation to q8_1 and calls the integer dot.
result matmul_test(const type_case & t, int64_t k, int64_t m, int64_t n) {
    result r;
    const int64_t nb = k / QK;

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CPU");
    if (dev == nullptr) {
        std::fprintf(stderr, "[matmul] %-7s no CPU backend\n", t.name);
        return r;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "[matmul] %-7s cannot init the CPU backend\n", t.name);
        return r;
    }

    ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    std::vector<uint8_t> codes((size_t) (m * nb * t.blk_bytes));
    for (int64_t row = 0; row < m; ++row) {
        const std::vector<uint8_t> one = make_weights(t, k, 0x2545f491u + 3571u * (uint32_t) row);
        std::memcpy(codes.data() + (size_t) (row * nb) * t.blk_bytes, one.data(), one.size());
    }
    std::vector<float> scales((size_t) (m * nb));
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t b = 0; b < nb; ++b) {
            scales[(size_t) (row * nb + b)] = 0.03125f * (1.0f + (float) ((row + b) % 3));
        }
    }
    std::vector<float> act((size_t) (k * n));
    for (int64_t col = 0; col < n; ++col) {
        const std::vector<float> one = make_activation(k, col);
        std::memcpy(act.data() + (size_t) (col * k), one.data(), one.size() * sizeof(float));
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), t.type, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_tensor * dst = ggml_mul_mat(ctx.get(), w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "[matmul] %-7s allocation failed\n", t.name);
        ggml_backend_free(backend);
        return r;
    }
    ggml_backend_tensor_set(w, codes.data(), 0, codes.size());
    ggml_backend_tensor_set(x, act.data(), 0, act.size() * sizeof(float));

    ggml_hy4c_reset_scales();
    ggml_hy4c_bind_scales("probe.matmul", w->data, (size_t) (m * nb), scales.data(), (size_t) nb, t.blk_bytes);

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[matmul] %-7s compute failed\n", t.name);
        ggml_backend_free(backend);
        return r;
    }
    ggml_backend_synchronize(backend);

    std::vector<float> out((size_t) (m * n));
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

    std::vector<float> w_row((size_t) k);
    std::vector<q8_1_block> q8((size_t) (k / QK8));
    double max_q8 = 0.0;
    double max_f32 = 0.0;
    double max_abs = 0.0;
    double err2 = 0.0, ref2 = 0.0;
    // The graph bound the scale plane to the backend tensor; the reference dequantises the host codes.
    ggml_hy4c_reset_scales();
    ggml_hy4c_bind_scales("probe.matmul.ref", codes.data(), (size_t) (m * nb), scales.data(), (size_t) nb, t.blk_bytes);
    for (int64_t row = 0; row < m; ++row) {
        t.deq(codes.data() + (size_t) (row * nb) * t.blk_bytes, w_row.data(), k);
        for (int64_t col = 0; col < n; ++col) {
            const float * xcol = act.data() + (size_t) (col * k);
            quantize_row_q8_1_ref(xcol, q8.data(), k);
            const double ref_q8  = dot_q8_ref(w_row.data(), q8);
            const double ref_f32 = dot_f32_ref(w_row.data(), xcol, k);
            const double got     = (double) out[(size_t) (col * m + row)];
            const double err     = got - ref_q8;
            max_q8  = std::max(max_q8,  rel_err(got, ref_q8));
            max_f32 = std::max(max_f32, rel_err(got, ref_f32));
            max_abs = std::max(max_abs, std::fabs(err));
            err2 += err * err;
            ref2 += ref_q8 * ref_q8;
        }
    }

    r.got     = out[0];
    r.ref_q8  = r.got;
    const double norm_rel = std::sqrt(err2 / std::max(ref2, 1e-30));
    const double abs_tol  = (double) TOL * std::max(1.0, std::sqrt(ref2));
    r.rel_q8  = max_q8;
    r.rel_f32 = max_f32;
    // A near-zero output makes a per-element relative maximum meaningless.  Gate on the normwise relative error and
    // an absolute floor, and print the per-element maximum as diagnostic only.
    r.pass    = norm_rel <= (double) TOL && max_abs <= abs_tol;
    std::printf("[matmul] %-7s k=%-5lld m=%lld n=%lld max rel=%.3e norm rel=%.3e max abs=%.3e  (f32 ref rel=%.3e)  %s\n",
                t.name, (long long) k, (long long) m, (long long) n, max_q8, norm_rel, max_abs, max_f32,
                r.pass ? "PASS" : "FAIL");
    ggml_backend_free(backend);
    return r;
}

void install(codebook_tables & cb) {
    ggml_hy4c_set_codebooks(cb.csq8, cb.csq4, cb.vq4_128, cb.vq4_64);
    ggml_hy4c_reset_scales();
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool int8_dot = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--int8-dot") == 0) {
            int8_dot = true;
        } else {
            std::fprintf(stderr, "usage: %s [--int8-dot]\n", argv[0]);
            return 2;
        }
    }

    // Must be set before the CPU backend is created: ggml_cpu_init() reads it once.
    if (int8_dot) {
#if defined(_WIN32)
        _putenv_s("STRATA_HY4C_INT8_DOT", "1");
#else
        setenv("STRATA_HY4C_INT8_DOT", "1", 1);
#endif
    }

    std::printf("csq-int-dot-probe: Hy4c CPU integer dot vs a float reference\n");
    std::printf("  scalar types: level(k) = a + s*k from the f32 codebook's first two entries (Vulkan DP4A identity)\n");
    std::printf("  vector types: int8 copy of the table, max |entry| normalised to 127, one float scale\n");

    codebook_tables cb;
    install_affine_codebooks(cb, 0.5f, 0.25f, 0.6f, 0.4f);
    install(cb);

    int failures = 0;

    std::printf("[direct] no backend\n");
    for (const type_case & t : TYPES) {
        char note[128];
        if (t.vector) {
            std::snprintf(note, sizeof(note), "  cb levels*0.02");
        } else {
            const float * f = t.type == GGML_TYPE_CSQ8 ? cb.csq8 : cb.csq4;
            std::snprintf(note, sizeof(note), "  a=%.4f s=%.4f", (double) f[0], (double) (f[1] - f[0]));
        }
        const result r = direct_test(t, K_DIRECT, note);
        failures += r.pass ? 0 : 1;
    }

    if (int8_dot) {
        std::printf("[matmul] CPU backend, STRATA_HY4C_INT8_DOT=1, q8_1 activation\n");
        ggml_backend_load_all();
        for (const type_case & t : TYPES) {
            const result r = matmul_test(t, K_MM, M_MM, N_MM);
            failures += r.pass ? 0 : 1;
        }
    } else {
        std::printf("[matmul] skipped; pass --int8-dot to exercise the CPU trait gate\n");
    }

    // Explicit int8 codebook override: level = table * scale, so the f32 table is that product.
    {
        const type_case & t = TYPES[1];  // csq4
        const int8_t levels[4] = { -127, -31, 47, 127 };
        const float  scale = 0.013f;
        codebook_tables ov = cb;
        for (int i = 0; i < 4; ++i) {
            ov.csq4[i] = (float) levels[i] * scale;
        }
        install(ov);
        float scales[4] = { 0.0f, scale, 0.0f, 0.0f };
        ggml_hy4c_set_int_codebooks(nullptr, levels, nullptr, nullptr, scales, 2);
        std::printf("[override] csq4 explicit int8 table [%d %d %d %d] x %.4f\n",
                    (int) levels[0], (int) levels[1], (int) levels[2], (int) levels[3], (double) scale);
        const result r = direct_test(t, K_DIRECT, "  set_int_codebooks");
        failures += r.pass ? 0 : 1;
        ggml_hy4c_set_int_codebooks(nullptr, nullptr, nullptr, nullptr, nullptr, 0);
        install(cb);
    }

    std::printf("result: %s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
