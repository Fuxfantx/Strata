// attn-tiled-probe.cpp - the tiled non-flash attention op against a double-precision reference.
//
// The op walks the K/V cache in bounded key tiles and keeps the online softmax state in workgroup storage, so a wrong
// mask offset, a wrong row mapping or a lost rescale shows up as a numeric difference here, not as a model crash.  The
// probe covers the shapes the engine reaches:
//
//   prefill64  a 64-token prefill chunk over a 256-cell padded cache, causal mask, 32 heads, sinks
//   short4     a 4-token update over a 256-cell cache with a sparse (top-k-like) mask, 64 heads
//   long16     a 16-token update over a 2048-cell cache with a sparse mask, 64 heads
//
//   attn-tiled-probe [--backend Vulkan0] [--case all|prefill64|short4|long16|capture] [--kv q4_0|q5_0|q5_1|q8_0] [--bench N]
//
// --kv stores K/V as a block-quantised cache and compares the tiled op with both the same dequantised values through an
// f16 dense chain and the double-precision reference; it is the check the non-flash quantised cache path
// (STRATA_VK_KV_NONFLASH_Q4) needs.
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct probe_case {
    const char * name;
    int64_t n_kv;
    int64_t n_tokens;
    int64_t n_head;
    int64_t n_embd_k;   // 576 = 512 nope + 64 rope
    int64_t n_embd_v;   // 512
    int64_t n_live;     // live cells per query in the sparse cases, 0 means causal
    int64_t kv_limit;   // cells the op is told to scan
};

struct host_case {
    std::vector<float>      q;     // [n_embd_k, n_head, n_tokens]
    std::vector<float>      kf;    // [n_kv, n_embd_k] rows, dequantised, v is the first n_embd_v of each
    std::vector<uint8_t>    kq4;   // the same rows as q4_0 blocks (q4 mode)
    std::vector<ggml_fp16_t> k;    // the same rows as f16 (f16 mode, and the dequantised reference in q4 mode)
    std::vector<float>      mask;  // [n_tokens, n_kv]
    std::vector<float>      sinks; // [n_head]
    std::vector<double>     ref;   // [n_embd_v, n_tokens, n_head]
};

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// dequantise one cache row with the same block convention ggml/ggml-vulkan use
void dequant_row(ggml_type type, const uint8_t * row, float * out, int64_t n) {
    const int64_t nb = n/32;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * blk = row + i*ggml_type_size(type);
        ggml_fp16_t dh = 0, mh = 0;
        float d = 0.0f, m = 0.0f;
        switch (type) {
            case GGML_TYPE_Q4_0:
                std::memcpy(&dh, blk + 0, sizeof(dh));
                d = ggml_fp16_to_fp32(dh);
                for (int64_t j = 0; j < 16; ++j) {
                    out[i*32 + j]      = ((float) (blk[2 + j] & 0x0F) - 8.0f)*d;
                    out[i*32 + j + 16] = ((float) (blk[2 + j] >> 4)   - 8.0f)*d;
                }
                break;
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1: {
                const int qh_off = type == GGML_TYPE_Q5_0 ? 2 : 4;
                const int qs_off = type == GGML_TYPE_Q5_0 ? 6 : 8;
                std::memcpy(&dh, blk + 0, sizeof(dh));
                d = ggml_fp16_to_fp32(dh);
                if (type == GGML_TYPE_Q5_1) {
                    std::memcpy(&mh, blk + 2, sizeof(mh));
                    m = ggml_fp16_to_fp32(mh);
                }
                uint32_t qh = 0;
                std::memcpy(&qh, blk + qh_off, sizeof(qh));
                for (int64_t j = 0; j < 16; ++j) {
                    const uint32_t x0 = (uint32_t) (blk[qs_off + j] & 0x0F) | (((qh >> j) & 1u) << 4);
                    const uint32_t x1 = (uint32_t) (blk[qs_off + j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4);
                    if (type == GGML_TYPE_Q5_0) {
                        out[i*32 + j]      = ((float) x0 - 16.0f)*d;
                        out[i*32 + j + 16] = ((float) x1 - 16.0f)*d;
                    } else {
                        out[i*32 + j]      = (float) x0*d + m;
                        out[i*32 + j + 16] = (float) x1*d + m;
                    }
                }
                break;
            }
            case GGML_TYPE_Q8_0: {
                std::memcpy(&dh, blk + 0, sizeof(dh));
                d = ggml_fp16_to_fp32(dh);
                const int8_t * qs = (const int8_t *) (blk + 2);
                for (int64_t j = 0; j < 32; ++j) {
                    out[i*32 + j] = (float) qs[j]*d;
                }
                break;
            }
            default:
                GGML_ABORT("dequant_row: unsupported type");
        }
    }
}

void build_host(const probe_case & c, host_case & h, ggml_type kv_type) {
    std::mt19937 rng(0xA771EDu);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    h.q.resize((size_t) (c.n_embd_k*c.n_head*c.n_tokens));
    for (auto & v : h.q) {
        v = dist(rng);
    }
    std::vector<float> kraw((size_t) (c.n_kv*c.n_embd_k));
    for (auto & v : kraw) {
        v = dist(rng);
    }
    h.kf.resize(kraw.size());
    h.k.resize(kraw.size());
    if (kv_type != GGML_TYPE_F16) {
        h.kq4.resize((size_t) (c.n_kv*ggml_row_size(kv_type, c.n_embd_k)));
        ggml_quantize_init(kv_type);
        ggml_quantize_chunk(kv_type, kraw.data(), h.kq4.data(), 0, c.n_kv, c.n_embd_k, nullptr);
        for (int64_t r = 0; r < c.n_kv; ++r) {
            dequant_row(kv_type, h.kq4.data() + (size_t) r*ggml_row_size(kv_type, c.n_embd_k),
                        h.kf.data() + (size_t) r*c.n_embd_k, c.n_embd_k);
        }
        for (size_t i = 0; i < h.kf.size(); ++i) {
            h.k[i] = ggml_fp32_to_fp16(h.kf[i]);
        }
    } else {
        for (size_t i = 0; i < kraw.size(); ++i) {
            h.k[i] = ggml_fp32_to_fp16(kraw[i]);
            h.kf[i] = ggml_fp16_to_fp32(h.k[i]);
        }
    }
    h.sinks.resize((size_t) c.n_head);
    for (auto & v : h.sinks) {
        v = 2.0f*dist(rng);
    }

    h.mask.assign((size_t) (c.n_kv*c.n_tokens), -INFINITY);
    std::uniform_int_distribution<int64_t> pick(0, c.n_kv - 1);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        if (c.n_live == 0) {
            // causal over a fresh cache: token t sees cells 0..t
            for (int64_t cell = 0; cell <= t; ++cell) {
                h.mask[(size_t) (t*c.n_kv + cell)] = 0.0f;
            }
        } else if (c.n_live < 0) {
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                h.mask[(size_t) (t*c.n_kv + cell)] = 0.0f;
            }
        } else {
            for (int64_t i = 0; i < c.n_live; ++i) {
                h.mask[(size_t) (t*c.n_kv + pick(rng))] = 0.0f;
            }
            h.mask[(size_t) (t*c.n_kv + c.n_kv - 1)] = 0.0f;
        }
    }

    // double-precision reference with the attention sink folded into the denominator, over the dequantised cache
    const double scale = 1.0/std::sqrt((double) c.n_embd_k);
    h.ref.assign((size_t) (c.n_embd_v*c.n_tokens*c.n_head), 0.0);
    std::vector<double> score((size_t) c.n_kv);
    std::vector<double> p((size_t) c.n_kv);
    for (int64_t head = 0; head < c.n_head; ++head) {
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            double m = -INFINITY;
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                if (cell >= c.kv_limit || h.mask[(size_t) (t*c.n_kv + cell)] == -INFINITY) {
                    score[(size_t) cell] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                for (int64_t i = 0; i < c.n_embd_k; ++i) {
                    dot += (double) h.kf[(size_t) (cell*c.n_embd_k + i)]
                         * (double) h.q[(size_t) ((t*c.n_head + head)*c.n_embd_k + i)];
                }
                score[(size_t) cell] = scale*dot;
                m = std::max(m, score[(size_t) cell]);
            }
            const double sink = h.sinks[(size_t) head];
            const double M = std::max(m, sink);
            double sum = std::exp(sink - M);
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                if (score[(size_t) cell] == -INFINITY) {
                    continue;
                }
                p[(size_t) cell] = std::exp(score[(size_t) cell] - M);
                sum += p[(size_t) cell];
            }
            if (sum == 0.0) {
                continue;
            }
            for (int64_t v = 0; v < c.n_embd_v; ++v) {
                double acc = 0.0;
                for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                    if (score[(size_t) cell] == -INFINITY) {
                        continue;
                    }
                    acc += p[(size_t) cell]*(double) h.kf[(size_t) (cell*c.n_embd_k + v)];
                }
                h.ref[(size_t) (v + (t + head*c.n_tokens)*c.n_embd_v)] = acc/sum;
            }
        }
    }
}

// tokens and heads per workgroup, the same choice src/llama-graph.cpp makes
void tiling(const probe_case & c, int32_t & tp, int32_t & hg) {
    tp = (int32_t) std::min<int64_t>(c.n_tokens, 16);
    hg = 16 / tp;
    if (hg > c.n_head) {
        hg = (int32_t) c.n_head;
    }
}

bool run_case(const probe_case & c, const char * backend_name, int bench, ggml_type kv_type) {
    host_case h;
    const double t_host = now_ms();
    build_host(c, h, kv_type);
    std::printf("== %s [%s]: n_kv %lld, n_tokens %lld, n_head %lld, d %lld, dv %lld, live %lld, limit %lld (host %.0f ms)\n",
                c.name, ggml_type_name(kv_type), (long long) c.n_kv, (long long) c.n_tokens, (long long) c.n_head,
                (long long) c.n_embd_k, (long long) c.n_embd_v, (long long) c.n_live, (long long) c.kv_limit,
                now_ms() - t_host);

    ggml_backend_load_all();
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

    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    const float scale = 1.0f/std::sqrt((float) c.n_embd_k);
    int32_t tp = 0, hg = 0;
    tiling(c, tp, hg);

    ggml_tensor * q      = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.n_embd_k, c.n_head, c.n_tokens, 1);
    ggml_tensor * k      = ggml_new_tensor_4d(ctx.get(), kv_type, c.n_embd_k, 1, c.n_kv, 1);
    ggml_tensor * mask   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.n_kv, c.n_tokens, 1, 1);
    ggml_tensor * sinks  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, c.n_head);
    ggml_tensor * v      = ggml_view_4d(ctx.get(), k, c.n_embd_v, 1, c.n_kv, 1, k->nb[1], k->nb[2], k->nb[3], 0);
    ggml_tensor * out    = ggml_attn_tiled(ctx.get(), q, k, v, mask, sinks, scale, (int32_t) c.kv_limit, tp, hg);
    ggml_set_name(out, "attn_tiled");

    // the same inputs through the ops the non-flash dense path uses, including ggml_soft_max_add_sinks.  A quantised
    // case runs the dense chain over an f16 copy of the dequantised cache, so the two paths see the same values.
    ggml_tensor * kd = k;
    ggml_tensor * vd = v;
    if (kv_type != GGML_TYPE_F16) {
        kd = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.n_embd_k, 1, c.n_kv, 1);
        vd = ggml_view_4d(ctx.get(), kd, c.n_embd_v, 1, c.n_kv, 1, kd->nb[1], kd->nb[2], kd->nb[3], 0);
    }
    ggml_tensor * qp = ggml_permute(ctx.get(), q,  0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx.get(), kd, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx.get(), vd, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx.get(), kp, qp);
    ggml_prec_set_acc(kq, GGML_PREC_BF16);   // the non-flash graph asks for this on kq
    kq = ggml_soft_max_ext(ctx.get(), kq, mask, scale, 0.0f);
    ggml_soft_max_add_sinks(kq, sinks);
    ggml_tensor * vt = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), vp));
    ggml_tensor * dense = ggml_mul_mat(ctx.get(), vt, kq);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 256, false);
    ggml_build_forward_expand(graph, out);
    ggml_build_forward_expand(graph, dense);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "allocation failed\n");
        ggml_backend_free(backend);
        return false;
    }

    ggml_backend_tensor_set(q,     h.q.data(),     0, h.q.size()*sizeof(float));
    if (kv_type != GGML_TYPE_F16) {
        ggml_backend_tensor_set(k, h.kq4.data(), 0, h.kq4.size());
        ggml_backend_tensor_set(kd, h.k.data(), 0, h.k.size()*sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(k, h.k.data(), 0, h.k.size()*sizeof(ggml_fp16_t));
    }
    ggml_backend_tensor_set(mask,  h.mask.data(),  0, h.mask.size()*sizeof(float));
    ggml_backend_tensor_set(sinks, h.sinks.data(), 0, h.sinks.size()*sizeof(float));

    const double t_compute = now_ms();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: compute failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }
    const double ms_first = now_ms() - t_compute;

    std::vector<float> got((size_t) (c.n_embd_v*c.n_tokens*c.n_head));
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));

    std::vector<float> dev_dense(got.size());
    ggml_backend_tensor_get(dense, dev_dense.data(), 0, dev_dense.size()*sizeof(float));
    double dense_max = 0.0, dense_norm = 0.0;
    int64_t dense_bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs((double) got[i] - dev_dense[i]);
        dense_max = std::max(dense_max, diff);
        dense_norm = std::max(dense_norm, std::fabs((double) dev_dense[i]));
        dense_bad += diff > 2e-4;
    }
    std::printf("   tiled vs device dense: max |diff| %.3e (rel %.2e), %lld of %zu outside 2e-4, |dense| max %.3e\n",
                dense_max, dense_norm > 0.0 ? dense_max/dense_norm : dense_max, (long long) dense_bad, got.size(), dense_norm);

    double max_abs = 0.0, max_rel = 0.0, norm = 0.0;
    int64_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs((double) got[i] - h.ref[i]);
        max_abs = std::max(max_abs, diff);
        norm    = std::max(norm, std::fabs(h.ref[i]));
        if (diff > 2e-4) {
            ++bad;
        }
    }
    max_rel = norm > 0.0 ? max_abs/norm : max_abs;
    std::printf("   tiled vs host: max |diff| %.3e (rel %.2e), %lld of %zu outside 2e-4, |ref| max %.3e\n",
                max_abs, max_rel, (long long) bad, got.size(), norm);

    if (bench > 0) {
        const double t0 = now_ms();
        for (int i = 0; i < bench; ++i) {
            ggml_backend_graph_compute(backend, graph);
        }
        const double ms = (now_ms() - t0)/bench;
        std::printf("   dispatch: first %.2f ms, %.2f ms over %d evals\n", ms_first, ms, bench);
    }

    const bool ok = bad == 0;
    ggml_backend_free(backend);
    std::printf("   %s\n", ok ? "PASS" : "FAIL");
    return ok;
}


// Compare the tiled op with the dense chain on one captured model call (attn-cap-*.bin + attn-cap.txt written by
// STRATA_VK_ATTN_CAPTURE=N).  Both paths run on the device from the same bytes, so a difference here is the op or its
// parameters, not the graph.
bool run_capture(const char * backend_name) {
    FILE * meta = std::fopen("attn-cap.txt", "rb");
    if (meta == nullptr) {
        std::fprintf(stderr, "no attn-cap.txt\n");
        return false;
    }
    long long d = 0, dv = 0, nh = 0, nt = 0, nkv = 0;
    int kv_limit = 0, tp = 0, hg = 0, has_sinks = 0;
    float scale = 0.0f;
    if (std::fscanf(meta, "%lld %lld %lld %lld %lld %d %d %d %d %f", &d, &dv, &nh, &nt, &nkv, &kv_limit, &tp, &hg, &has_sinks, &scale) != 10) {
        std::fclose(meta);
        std::fprintf(stderr, "bad attn-cap.txt\n");
        return false;
    }
    std::fclose(meta);
    std::printf("capture: d=%lld dv=%lld heads=%lld tokens=%lld n_kv=%lld kv_limit=%d tp=%d hg=%d sinks=%d scale=%g\n",
                d, dv, nh, nt, nkv, kv_limit, tp, hg, has_sinks, (double) scale);

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    ggml_backend_t backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (backend == nullptr) {
        std::fprintf(stderr, "cannot init %s\n", backend_name);
        return false;
    }
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * q     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, nh, nt, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, d, 1, nkv, 1);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, nkv, nt, 1, 1);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, nh);
    ggml_tensor * v     = ggml_view_4d(ctx.get(), k, dv, 1, nkv, 1, k->nb[1], k->nb[2], k->nb[3], 0);
    const char * lim_env = std::getenv("STRATA_VK_ATTN_CAPTURE_LIMIT");
    const int32_t lim = lim_env ? std::atoi(lim_env) : kv_limit;
    ggml_tensor * tiled = ggml_attn_tiled(ctx.get(), q, k, v, mask, sinks, scale, lim, tp, hg);
    ggml_tensor * full = lim != (int32_t) nkv ? ggml_attn_tiled(ctx.get(), q, k, v, mask, sinks, scale, (int32_t) nkv, tp, hg) : nullptr;

    ggml_tensor * qp = ggml_permute(ctx.get(), q, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx.get(), k, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx.get(), v, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx.get(), kp, qp);
    ggml_prec_set_acc(kq, GGML_PREC_BF16);   // the non-flash graph asks for this on kq
    kq = ggml_soft_max_ext(ctx.get(), kq, mask, scale, 0.0f);
    ggml_soft_max_add_sinks(kq, sinks);
    ggml_tensor * vt = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), vp));
    ggml_tensor * dense = ggml_mul_mat(ctx.get(), vt, kq);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 256, false);
    ggml_build_forward_expand(graph, tiled);
    ggml_build_forward_expand(graph, dense);
    if (full) {
        ggml_build_forward_expand(graph, full);
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "allocation failed\n");
        ggml_backend_free(backend);
        return false;
    }

    auto load = [&](ggml_tensor * t, const char * name) {
        char path[512];
        std::snprintf(path, sizeof(path), "attn-cap-%s.bin", name);
        FILE * f = std::fopen(path, "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "missing %s\n", path);
            return false;
        }
        std::vector<uint8_t> data(ggml_nbytes(t));
        const size_t got = std::fread(data.data(), 1, data.size(), f);
        std::fclose(f);
        if (got != data.size()) {
            std::fprintf(stderr, "%s: %zu of %zu bytes\n", path, got, data.size());
            return false;
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
        return true;
    };
    if (!load(q, "q") || !load(k, "k") || !load(mask, "mask") || !load(sinks, "sinks")) {
        ggml_backend_free(backend);
        return false;
    }

    // what the mask actually holds, and the sinks: the two values the dense and the tiled path must agree on
    {
        std::vector<float> md((size_t) (nkv*nt));
        ggml_backend_tensor_get(mask, md.data(), 0, md.size()*sizeof(float));
        int64_t n_inf = 0, n_finite = 0;
        float mmin = 1e30f, mmax = -1e30f;
        for (float x : md) {
            if (x <= -1e30f) { ++n_inf; } else { ++n_finite; mmin = std::min(mmin, x); mmax = std::max(mmax, x); }
        }
        int64_t row0_live = 0, row_last_live = 0, row0_live_beyond_limit = 0;
        for (int64_t c = 0; c < nkv; ++c) {
            if (md[(size_t) c] > -1e30f) { ++row0_live; if (c >= lim) { ++row0_live_beyond_limit; } }
            if (md[(size_t) ((nt - 1)*nkv + c)] > -1e30f) { ++row_last_live; }
        }
        std::vector<float> sd((size_t) nh);
        ggml_backend_tensor_get(sinks, sd.data(), 0, sd.size()*sizeof(float));
        std::printf("mask: %lld -inf, %lld finite (%.4f..%.4f); row0 %lld live (%lld beyond limit), row%lld %lld live\n",
                    (long long) n_inf, (long long) n_finite, (double) mmin, (double) mmax,
                    (long long) row0_live, (long long) row0_live_beyond_limit, (long long) (nt - 1), (long long) row_last_live);
        std::printf("sinks: %.4f..%.4f (head0 %.4f)\n", (double) *std::min_element(sd.begin(), sd.end()),
                    (double) *std::max_element(sd.begin(), sd.end()), (double) sd[0]);
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "compute failed\n");
        ggml_backend_free(backend);
        return false;
    }

    std::vector<float> a((size_t) (dv*nt*nh)), b(a.size());
    ggml_backend_tensor_get(tiled, a.data(), 0, a.size()*sizeof(float));
    ggml_backend_tensor_get(dense, b.data(), 0, b.size()*sizeof(float));

    auto report = [&](const char * label, const std::vector<float> & x, const std::vector<float> & y) {
        double max_abs = 0.0, norm = 0.0;
        int64_t bad = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double diff = std::fabs((double) x[i] - y[i]);
            max_abs = std::max(max_abs, diff);
            norm = std::max(norm, std::fabs((double) y[i]));
            bad += diff > 2e-4;
        }
        std::printf("%s: max |diff| %.3e (rel %.2e), %lld of %zu outside 2e-4, |dense| max %.3e\n", label,
                    max_abs, norm > 0.0 ? max_abs/norm : max_abs, (long long) bad, x.size(), norm);
        return bad == 0;
    };
    const bool ok1 = report("tiled(kv_limit) vs dense", a, b);
    bool ok2 = true;
    if (full) {
        std::vector<float> c(a.size());
        ggml_backend_tensor_get(full, c.data(), 0, c.size()*sizeof(float));
        ok2 = report("tiled(full scan) vs dense", c, b);
    }
    ggml_backend_free(backend);
    const bool ok = ok1 && ok2;
    std::printf("   %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string backend = "Vulkan0";
    std::string which = "all";
    std::string kv_name = "f16";
    int bench = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (a == "--case" && i + 1 < argc) {
            which = argv[++i];
        } else if (a == "--bench" && i + 1 < argc) {
            bench = std::atoi(argv[++i]);
        } else if (a == "--kv" && i + 1 < argc) {
            kv_name = argv[++i];
        } else if (a == "--q4") {
            kv_name = "q4_0";
        } else {
            std::printf("usage: %s [--backend Vulkan0] [--case all|prefill64|short4|long16|capture] "
                        "[--kv f16|q4_0|q5_0|q5_1|q8_0] [--bench N]\n", argv[0]);
            return 1;
        }
    }

    ggml_type kv_type = GGML_TYPE_F16;
    if (kv_name != "f16") {
        kv_type = kv_name == "q4_0" ? GGML_TYPE_Q4_0
                : kv_name == "q5_0" ? GGML_TYPE_Q5_0
                : kv_name == "q5_1" ? GGML_TYPE_Q5_1
                : kv_name == "q8_0" ? GGML_TYPE_Q8_0
                                    : GGML_TYPE_COUNT;
        if (kv_type == GGML_TYPE_COUNT) {
            std::fprintf(stderr, "unknown --kv %s\n", kv_name.c_str());
            return 1;
        }
    }

    if (which == "capture") {
        const bool ok = run_capture(backend.c_str());
        std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
        return ok ? 0 : 1;
    }

    const probe_case cases[] = {
        { "prefill64", 256, 64, 32, 576, 512, 0, 64 },
        { "part36",    256, 36, 32, 576, 512, 0, 100 },
        { "part100",   256, 100, 64, 576, 512, 0, 100 },
        { "short4",    256,  4, 64, 576, 512, 12, 256 },
        { "mid16a",    512, 16, 64, 576, 512, 24, 512 },
        { "caus512",   512, 16, 64, 576, 512, 0, 512 },
        { "all512",    512, 16, 64, 576, 512, -1, 512 },
        { "mid16b",   1024, 16, 64, 576, 512, 24, 1024 },
        { "long16",   2048, 16, 64, 576, 512, 24, 2048 },
    };

    bool ok = true;
    int n = 0;
    for (const probe_case & c : cases) {
        if (which != "all" && which != c.name) {
            continue;
        }
        // f16 is the op's baseline; --kv repeats the cases from a quantised cache
        ok = run_case(c, backend.c_str(), bench, kv_type) && ok;
        ++n;
    }
    if (n == 0) {
        std::fprintf(stderr, "no case matches %s\n", which.c_str());
        return 1;
    }
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
