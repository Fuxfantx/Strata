// dsa-union-probe.cpp - the DSA sparse-prefill union and remapped mask against a host reference, and the gathered
// attention against the dense masked attention.
//
// Sparse prefill gathers the union of a block's cell picks once and runs the ordinary attention over that smaller key
// set.  The union and the rebuilt mask are GGML_OP_DSA_UNION and GGML_OP_DSA_MASK, both Vulkan kernels.  This probe
// answers the two questions the model run cannot answer on its own:
//
//   1. are the two ops right?  The union must be the picks ascending, unique and 0-padded to the capacity the graph
//      asks for, with the rank of every cell; the mask must be the dense top-k mask permuted to union order.  Both are
//      compared bit for bit against a reference computed here.
//   2. is a union smaller than the cache still the dense attention?  The probe builds both branches from the same
//      keys, values, queries and validity mask: the dense one over every cell with the dense top-k mask, the gathered
//      one over the union rows with the rebuilt mask, and compares them with each other and with a double-precision
//      reference of the same sum.  When the union holds every cell the two device results must be bit-identical.
//
//   dsa-union-probe [--backend Vulkan0] [--case all|full|small|wide]
//
// The cases are the shapes that matter: "full" is the one-chunk short-context shape (256 cells, every cell picked, so
// the union is the identity), "small" is a 1024-cell cache with 16 picks per query where the union is a fraction of
// the cache (the case the model reaches at a longer context, not at ctx 4096), and "wide" is the model's own prefill
// shape (2048 picks over 4096 cells) with the union capped at the cache.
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
    int64_t n_kv;      // cached cells the dense mask addresses
    int64_t n_top;     // picks per query
    int64_t n_tokens;  // queries in the block
    int64_t n_head;
    int64_t n_embd_k;  // MLA key width (512 nope + 64 rope)
    int64_t n_embd_v;  // MLA value width (a view of the key cache)
};

struct host_case {
    std::vector<int32_t> top_k;        // [n_top, n_tokens]
    std::vector<uint8_t> picked;       // [n_kv, n_tokens]
    std::vector<int32_t> ids;          // [n_union]
    std::vector<int32_t> rank;         // [n_kv]
    std::vector<float>   mask_valid;   // [n_kv, n_tokens]   0 / -inf
    std::vector<float>   mask_dense;   // [n_kv, n_tokens]   the top-k mask the dense path uses
    std::vector<float>   mask_gather;  // [n_union, n_tokens]
    std::vector<ggml_fp16_t> k;        // [n_embd_k, n_kv]
    std::vector<float>   q;            // [n_embd_k, n_head, n_tokens]
    int64_t              n_union = 0;
};

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// The host side: pick the cells, dedupe them into the union, and build the validity mask, the dense top-k mask and the
// mask the gathered path must produce.
void build_host(const probe_case & c, host_case & h) {
    std::mt19937 rng(0xD5A11u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    h.k.resize((size_t) (c.n_embd_k*c.n_kv));
    for (auto & v : h.k) {
        v = ggml_fp32_to_fp16(dist(rng));
    }
    h.q.resize((size_t) (c.n_embd_k*c.n_head*c.n_tokens));
    for (auto & v : h.q) {
        v = dist(rng);
    }

    // A causal validity mask: the block's tokens are the last n_tokens cells, token t sees cells up to its position.
    auto visible = [&](int64_t cell, int64_t t) {
        return cell <= c.n_kv - c.n_tokens + t;
    };
    h.mask_valid.assign((size_t) (c.n_kv*c.n_tokens), -INFINITY);
    h.mask_dense.assign((size_t) (c.n_kv*c.n_tokens), -INFINITY);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t cell = 0; cell < c.n_kv; ++cell) {
            if (visible(cell, t)) {
                h.mask_valid[(size_t) (t*c.n_kv + cell)] = 0.0f;
            }
        }
    }

    // Picks: the whole cache in the "full" case; otherwise a band at the start of the visible range, which repeats
    // cells and leaves the tail of the cache unpicked, plus one pick the validity mask rejects (the dense mask is -inf
    // there, so the gathered mask has to be -inf there too).
    h.top_k.assign((size_t) (c.n_top*c.n_tokens), 0);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        const int64_t n_visible = c.n_kv - c.n_tokens + t + 1;
        if (c.n_top >= c.n_kv) {
            for (int64_t p = 0; p < c.n_top; ++p) {
                h.top_k[(size_t) (t*c.n_top + p)] = (int32_t) (p < c.n_kv ? p : (p - c.n_kv));
            }
        } else {
            std::uniform_int_distribution<int64_t> pick(0, (n_visible + 1)/2 - 1);
            for (int64_t p = 0; p < c.n_top; ++p) {
                h.top_k[(size_t) (t*c.n_top + p)] = (int32_t) pick(rng);
            }
            h.top_k[(size_t) (t*c.n_top + 0)] = (int32_t) (c.n_kv - 1);   // rejected by the validity mask
        }
    }

    h.picked.assign((size_t) (c.n_kv*c.n_tokens), 0);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t p = 0; p < c.n_top; ++p) {
            const int32_t cell = h.top_k[(size_t) (t*c.n_top + p)];
            if (cell >= 0 && cell < c.n_kv) {
                h.picked[(size_t) (t*c.n_kv + cell)] = 1;
            }
        }
    }

    // the dense top-k mask: the validity value at a picked cell, -inf everywhere else
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t cell = 0; cell < c.n_kv; ++cell) {
            if (h.picked[(size_t) (t*c.n_kv + cell)]) {
                h.mask_dense[(size_t) (t*c.n_kv + cell)] = h.mask_valid[(size_t) (t*c.n_kv + cell)];
            }
        }
    }

    // the union: every cell any query picked, ascending
    h.ids.clear();
    h.rank.assign((size_t) c.n_kv, -1);
    for (int64_t cell = 0; cell < c.n_kv; ++cell) {
        bool any = false;
        for (int64_t t = 0; t < c.n_tokens && !any; ++t) {
            any = h.picked[(size_t) (t*c.n_kv + cell)] != 0;
        }
        if (any) {
            h.rank[(size_t) cell] = (int32_t) h.ids.size();
            h.ids.push_back((int32_t) cell);
        }
    }
    h.n_union = (int64_t) h.ids.size();

    h.mask_gather.assign((size_t) (h.n_union*c.n_tokens), -INFINITY);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t r = 0; r < h.n_union; ++r) {
            const int32_t cell = h.ids[(size_t) r];
            if (h.picked[(size_t) (t*c.n_kv + cell)]) {
                h.mask_gather[(size_t) (t*h.n_union + r)] = h.mask_valid[(size_t) (t*c.n_kv + cell)];
            }
        }
    }
}

// The reference attention in double: softmax(scale*q.k + dense mask) . v over every cell, which is the same sum the
// gathered path has to compute over the union rows.
void reference_attention(const probe_case & c, const host_case & h, std::vector<double> & out) {
    const double scale = 1.0/std::sqrt((double) c.n_embd_k);
    out.assign((size_t) (c.n_embd_v*c.n_tokens*c.n_head), 0.0);
    std::vector<double> score((size_t) c.n_kv);
    for (int64_t head = 0; head < c.n_head; ++head) {
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            double max_s = -INFINITY;
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                if (h.mask_dense[(size_t) (t*c.n_kv + cell)] == -INFINITY) {
                    score[(size_t) cell] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                for (int64_t i = 0; i < c.n_embd_k; ++i) {
                    dot += (double) ggml_fp16_to_fp32(h.k[(size_t) (cell*c.n_embd_k + i)])
                         * (double) h.q[(size_t) ((t*c.n_head + head)*c.n_embd_k + i)];
                }
                score[(size_t) cell] = scale*dot;
                max_s = std::max(max_s, score[(size_t) cell]);
            }
            double sum = 0.0;
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                if (score[(size_t) cell] == -INFINITY) {
                    continue;
                }
                score[(size_t) cell] = std::exp(score[(size_t) cell] - max_s);
                sum += score[(size_t) cell];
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
                    acc += score[(size_t) cell]*(double) ggml_fp16_to_fp32(h.k[(size_t) (cell*c.n_embd_k + v)]);
                }
                // the result is [n_embd_v, n_tokens, n_head]
                out[(size_t) (v + (t + head*c.n_tokens)*c.n_embd_v)] = acc/sum;
            }
        }
    }
}

// The non-flash attention of llm_graph_context::build_attn_mha, without the streams and the MLA decompression.
ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask,
                        float scale) {
    const bool v_trans = v->nb[1] > v->nb[2];
    ggml_tensor * q_p = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * k_p = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * v_p = ggml_permute(ctx, v, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx, k_p, q_p);
    kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
    if (!v_trans) {
        // the MLA value is a view of the key cache (nb[1] == nb[2]), which the matmul needs transposed
        v_p = ggml_cont(ctx, ggml_transpose(ctx, v_p));
    }
    return ggml_mul_mat(ctx, v_p, kq);
}

int64_t bitcmp(float a, float b) {
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x != y;
}

bool run_case(const probe_case & c, const char * backend_name) {
    host_case h;
    build_host(c, h);

    // the capacity the graph asks for: the whole cache only when the picks can cover it
    const int64_t n_union = h.n_union;
    const int64_t n_cap   = std::min<int64_t>(c.n_kv, c.n_top*c.n_tokens);

    std::printf("== %s: n_kv %lld, n_top %lld, n_tokens %lld, n_head %lld, n_embd_k %lld  ->  union %lld, capacity %lld\n",
                c.name, (long long) c.n_kv, (long long) c.n_top, (long long) c.n_tokens, (long long) c.n_head,
                (long long) c.n_embd_k, (long long) n_union, (long long) n_cap);

    std::vector<double> ref;
    const double t_ref = now_ms();
    reference_attention(c, h, ref);
    std::printf("   host reference %.1f ms\n", now_ms() - t_ref);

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

    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    const float scale = 1.0f/std::sqrt((float) c.n_embd_k);

    ggml_tensor * top_k      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_top, c.n_tokens);
    ggml_tensor * mask_valid = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.n_kv, c.n_tokens);
    ggml_tensor * mask_dense = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.n_kv, c.n_tokens);
    ggml_tensor * k          = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.n_embd_k, 1, c.n_kv, 1);
    ggml_tensor * q          = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.n_embd_k, c.n_head, c.n_tokens, 1);
    ggml_set_name(top_k,      "top_k");
    ggml_set_name(mask_valid, "mask_valid");
    ggml_set_name(mask_dense, "mask_dense");
    ggml_set_name(k,          "k");
    ggml_set_name(q,          "q");

    // the sparse branch, the same ops src/llama-graph.cpp builds
    ggml_tensor * u      = ggml_dsa_union(ctx.get(), top_k, n_cap, c.n_kv);
    ggml_tensor * ids    = ggml_view_1d(ctx.get(), u, n_cap, 0);
    ggml_tensor * rank   = ggml_view_1d(ctx.get(), u, c.n_kv, (size_t) n_cap*sizeof(int32_t));
    ggml_tensor * mask_g = ggml_dsa_mask(ctx.get(), mask_valid, top_k, rank, n_cap);
    ggml_set_name(u,      "dsa_union");
    ggml_set_name(mask_g, "dsa_mask");

    ggml_tensor * k_flat = ggml_view_2d(ctx.get(), k, c.n_embd_k, c.n_kv, k->nb[2], 0);
    ggml_tensor * k_g    = ggml_get_rows(ctx.get(), k_flat, ids);
    k_g = ggml_cast(ctx.get(), k_g, GGML_TYPE_F16);
    k_g = ggml_reshape_4d(ctx.get(), k_g, c.n_embd_k, 1, n_cap, 1);
    ggml_tensor * v_g = ggml_view_4d(ctx.get(), k_g, c.n_embd_v, 1, n_cap, 1, k_g->nb[1], k_g->nb[2], k_g->nb[3], 0);
    ggml_tensor * out_g = attention(ctx.get(), q, k_g, v_g, mask_g, scale);

    // the dense branch: every cell, the dense top-k mask
    ggml_tensor * v     = ggml_view_4d(ctx.get(), k, c.n_embd_v, 1, c.n_kv, 1, k->nb[1], k->nb[2], k->nb[3], 0);
    ggml_tensor * out_d = attention(ctx.get(), q, k, v, mask_dense, scale);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 4096, false);
    ggml_build_forward_expand(graph, out_g);
    ggml_build_forward_expand(graph, out_d);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (buf == nullptr) {
        std::fprintf(stderr, "%s: allocation failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }

    ggml_backend_tensor_set(top_k,      h.top_k.data(),      0, h.top_k.size()*sizeof(int32_t));
    ggml_backend_tensor_set(mask_valid, h.mask_valid.data(), 0, h.mask_valid.size()*sizeof(float));
    ggml_backend_tensor_set(mask_dense, h.mask_dense.data(), 0, h.mask_dense.size()*sizeof(float));
    ggml_backend_tensor_set(k,          h.k.data(),          0, h.k.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(q,          h.q.data(),          0, h.q.size()*sizeof(float));

    const double t_compute = now_ms();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: compute failed\n", backend_name);
        ggml_backend_free(backend);
        return false;
    }
    std::printf("   device compute %.1f ms\n", now_ms() - t_compute);

    bool ok = true;

    // 1. the union: the picks ascending, then 0 padding up to the capacity, then the rank of every cell
    std::vector<int32_t> ud((size_t) (n_cap + c.n_kv));
    ggml_backend_tensor_get(u, ud.data(), 0, ud.size()*sizeof(int32_t));
    int64_t bad_ids = 0, bad_pad = 0, bad_rank = 0;
    for (int64_t r = 0; r < n_union; ++r) {
        bad_ids += ud[(size_t) r] != h.ids[(size_t) r];
    }
    for (int64_t r = n_union; r < n_cap; ++r) {
        bad_pad += ud[(size_t) r] != 0;
    }
    for (int64_t cell = 0; cell < c.n_kv; ++cell) {
        bad_rank += ud[(size_t) (n_cap + cell)] != h.rank[(size_t) cell];
    }
    std::printf("   union: %lld of %lld ids wrong, %lld of %lld pad rows not 0, ranks %lld of %lld wrong\n",
                (long long) bad_ids, (long long) n_union, (long long) bad_pad, (long long) (n_cap - n_union),
                (long long) bad_rank, (long long) c.n_kv);
    ok = ok && bad_ids == 0 && bad_pad == 0 && bad_rank == 0;

    // 2. the remapped mask: the dense top-k mask permuted to union order, -inf padding
    std::vector<float> md((size_t) (n_cap*c.n_tokens));
    ggml_backend_tensor_get(mask_g, md.data(), 0, md.size()*sizeof(float));
    int64_t bad_mask = 0;
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t r = 0; r < n_union; ++r) {
            bad_mask += bitcmp(md[(size_t) (t*n_cap + r)], h.mask_gather[(size_t) (t*n_union + r)]);
        }
        for (int64_t r = n_union; r < n_cap; ++r) {
            bad_mask += bitcmp(md[(size_t) (t*n_cap + r)], -INFINITY);
        }
    }
    std::printf("   mask: %lld of %lld words wrong\n", (long long) bad_mask, (long long) md.size());
    ok = ok && bad_mask == 0;

    // 3. the gathered attention against the dense one and against the reference
    std::vector<float> outg((size_t) (c.n_embd_v*c.n_tokens*c.n_head));
    std::vector<float> outd(outg.size());
    ggml_backend_tensor_get(out_g, outg.data(), 0, outg.size()*sizeof(float));
    ggml_backend_tensor_get(out_d, outd.data(), 0, outd.size()*sizeof(float));

    double max_dg = 0.0, max_g_ref = 0.0, max_d_ref = 0.0, norm = 0.0;
    int64_t bit_diff = 0;
    for (size_t i = 0; i < outg.size(); ++i) {
        bit_diff += bitcmp(outg[i], outd[i]);
        max_dg    = std::max(max_dg, std::fabs((double) outg[i] - (double) outd[i]));
        max_g_ref = std::max(max_g_ref, std::fabs((double) outg[i] - ref[i]));
        max_d_ref = std::max(max_d_ref, std::fabs((double) outd[i] - ref[i]));
        norm      = std::max(norm, std::fabs(ref[i]));
    }
    const double rel_g_ref = norm > 0.0 ? max_g_ref/norm : max_g_ref;
    const double rel_d_ref = norm > 0.0 ? max_d_ref/norm : max_d_ref;
    std::printf("   attention: gathered vs dense max |diff| %.3e (%lld of %zu words differ), "
                "gathered vs host %.3e (rel %.2e), dense vs host %.3e (rel %.2e), |ref| max %.3e\n",
                max_dg, (long long) bit_diff, outg.size(), max_g_ref, rel_g_ref, max_d_ref, rel_d_ref, norm);
    // The two branches must agree: exactly when the union is the cache, and to softmax row-length noise otherwise.
    // Against the host reference the gathered path must be no worse than the dense path: the device's own arithmetic
    // (f16 inputs, the backend's accumulate precision) is the error both share, not something the gather adds.
    ok = ok && max_dg <= 1e-5 && rel_g_ref <= rel_d_ref*1.5 + 1e-6 && rel_d_ref <= 1e-2;

    if (n_union == c.n_kv) {
        int64_t identity = 0;
        for (int64_t r = 0; r < n_union; ++r) {
            identity += h.ids[(size_t) r] != r;
        }
        std::printf("   full union is the identity: %lld rows out of order; gathered keys are the cached keys in cache "
                    "order: %s\n", (long long) identity,
                    bit_diff == 0 ? "bit-identical attention" : "ATTENTION DIFFERS");
        ok = ok && identity == 0 && bit_diff == 0;
    }

    ggml_backend_free(backend);
    std::printf("   %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string backend = "Vulkan0";
    std::string which = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * val = (i + 1 < argc) ? argv[++i] : nullptr;
        if (a == "--backend" && val)      backend = val;
        else if (a == "--case" && val)    which = val;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }

    const probe_case cases[] = {
        // name     n_kv  n_top n_tok n_head n_embd_k n_embd_v
        { "full",   256,  256,  8,    4,     576,     512 },
        { "small",  1024, 16,   8,    4,     576,     512 },
        { "wide",   4096, 2048, 4,    4,     576,     512 },
    };

    bool ok = true;
    for (const probe_case & c : cases) {
        if (which != "all" && which != c.name) {
            continue;
        }
        ok = run_case(c, backend.c_str()) && ok;
    }

    std::printf("%s\n", ok ? "dsa-union-probe: PASS" : "dsa-union-probe: FAIL");
    return ok ? 0 : 1;
}
