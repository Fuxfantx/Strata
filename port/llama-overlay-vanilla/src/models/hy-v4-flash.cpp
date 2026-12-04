#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"

#include <cmath>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

extern "C" void ggml_hy4c_set_engram_range(float lo, float hi);
extern "C" void ggml_hy4c_set_engram_codebooks(const int8_t * q2, const int8_t * q4, const int8_t * q6, int mask);


// hy_v4 iHC, gated MLA and sinks, plus: sparse and sliding-window layers over one MLA geometry,
// sandwich norms, and routed experts at n_expert_latent instead of n_embd

// a token that cannot be hashed: outside the map, or an embedding (image) position
static constexpr int64_t HY_V4_FLASH_ENGRAM_DEAD = -1;

// the reference Engram norms leave eps unset, so they use the fp32 machine epsilon, not rms_norm_eps
static constexpr float HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-07f;

// the weights keep the reference's interleaved rope pairs, the M-RoPE kernels need NeoX halves
// q and k get the same reorder, so their dot product does not change
static ggml_tensor * hy_v4_flash_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

// IMROPE rotates the last pairs with the 4th position, the reference uses t there
static ggml_tensor * hy_v4_flash_pos(ggml_context * ctx, ggml_tensor * pos, int64_t n_tokens) {
    return ggml_concat(ctx, ggml_view_1d(ctx, pos, 3*n_tokens, 0), ggml_view_1d(ctx, pos, n_tokens, 0), 0);
}

static size_t hy_v4_flash_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * hy_v4_flash_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, hy_v4_flash_elem_offset(t, i0));
}

static ggml_tensor * hy_v4_flash_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], hy_v4_flash_elem_offset(t, i0));
}

void llama_model_hy_v4_flash::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm,  false);
    // STRATA_HY4_EXPERT_SCALE / STRATA_HY4_EXPERT_NORM override the pack's routing weight post-processing.  The pack's
    // numbers come from its own converter, so a wrong reading shows up as a gain on one of these.
    if (const char * e = std::getenv("STRATA_HY4_EXPERT_SCALE")) {
        hparams.expert_weights_scale = (float) std::atof(e);
        LLAMA_LOG_WARN("%s: expert_weights_scale overridden to %.4f\n", __func__, (double) hparams.expert_weights_scale);
    }
    if (const char * e = std::getenv("STRATA_HY4_EXPERT_NORM")) {
        hparams.expert_weights_norm = e[0] != '0';
        LLAMA_LOG_WARN("%s: expert_weights_norm overridden to %d\n", __func__, (int) hparams.expert_weights_norm);
    }
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func,   false);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,        hparams.n_expert_latent,      false);

    // routed experts only; the shared and dense FFNs are not clamped
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all, false);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,     hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,   hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE, hparams.hc_magnitude);
    // STRATA_HY4_HC_MAG overrides the hyper-connection post scale, and STRATA_HY4_CLAMP overrides the SwiGLU clamp:
    // both come from the pack's converter, so a wrong reading shows up as a gain on one of them.
    if (const char * e = std::getenv("STRATA_HY4_HC_MAG")) {
        hparams.hc_magnitude = (float) std::atof(e);
        LLAMA_LOG_WARN("%s: hyper_connection.magnitude overridden to %.4f\n", __func__, (double) hparams.hc_magnitude);
    }
    if (const char * e = std::getenv("STRATA_HY4_CLAMP")) {
        for (auto & c : hparams.swiglu_clamp_exp) {
            c = (float) std::atof(e);
        }
        LLAMA_LOG_WARN("%s: swiglu clamp overridden to %.4f\n", __func__, (double) std::atof(e));
    }

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,       hparams.rope_freq_base_train_swa);
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    // the sections are only used by the VL path (M-RoPE), a text-only file runs the normal rope
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    if (hparams.use_mrope()) {
        const auto & s = hparams.rope_sections;
        if (s[0] < 0 || s[1] < 0 || s[2] < 0 || s[3] < 0 || 2 * ((int64_t) s[0] + s[1] + s[2] + s[3]) != (int64_t) hparams.n_rot()) {
            throw std::runtime_error("hy_v4_flash: rope sections must sum to n_rot / 2");
        }
    }

    // the sparse layers select their context with a pooled indexer
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k);
    {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        hparams.indexer_n_head);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL,             hparams.indexer_kpool);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, hparams.indexer_kpool_select_tail, false);
        ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);

        // indexer.types says which layers own an indexer, none means no indexer
        bool any = false;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            any = any || hparams.is_indexer_full(il);
        }

        if (!any) {
            throw std::runtime_error("hy_v4_flash: no layer owns an indexer");
        } else {
            if (hparams.indexer_kpool < 2 || hparams.indexer_top_k % hparams.indexer_kpool != 0) {
                throw std::runtime_error(format(
                            "hy_v4_flash: indexer top_k %u must be a multiple of the pool size %u",
                            hparams.indexer_top_k, hparams.indexer_kpool));
            }
            if (hparams.indexer_kpool_select_tail && hparams.indexer_top_k / hparams.indexer_kpool < 2) {
                throw std::runtime_error("hy_v4_flash: indexer top_k must reserve at least one history group and one tail group");
            }
            // the indexer cache mirrors the full-attention child, so a window layer cannot own one
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                if (!hparams.is_indexer_full(il)) {
                    continue;
                }
                if (hparams.is_swa(il)) {
                    throw std::runtime_error(format(
                                "hy_v4_flash: layer %u is a sliding-window layer and cannot own an indexer", il));
                }
                // the indexer splits each head into a nope front and a rope tail, so the tail must fit
                if (hparams.n_rot(il) >= hparams.indexer_head_size) {
                    throw std::runtime_error(format(
                                "hy_v4_flash: layer %u indexer key length %u must be larger than the rope dimension %u",
                                il, hparams.indexer_head_size, hparams.n_rot(il)));
                }
            }
        }
    }

    GGML_ASSERT(hparams.is_mla());

    if (!hparams.is_swa_any()) {
        throw std::runtime_error("hy_v4_flash: no sliding-window layer, expected a hybrid stack");
    }

    // both layer types share one MLA geometry, only the head count differs
    uint32_t n_embd_head_k_mla_swa = 0;
    uint32_t n_embd_head_v_mla_swa = 0;
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   n_embd_head_k_mla_swa, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, n_embd_head_v_mla_swa, false);

    if ((n_embd_head_k_mla_swa && n_embd_head_k_mla_swa != hparams.n_embd_head_k_mla()) ||
        (n_embd_head_v_mla_swa && n_embd_head_v_mla_swa != hparams.n_embd_head_v_mla())) {
        throw std::runtime_error(format(
                    "hy_v4_flash: needs one MLA geometry for both layer types, but the "
                    "sliding-window layers declare key/value %u/%u against %u/%u",
                    n_embd_head_k_mla_swa, n_embd_head_v_mla_swa,
                    hparams.n_embd_head_k_mla(), hparams.n_embd_head_v_mla()));
    }

    // MLA runs as MQA: one latent row per token
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head_kv(il) != 1) {
            throw std::runtime_error(format(
                        "hy_v4_flash: layer %u has n_head_kv %u, expected 1 for MLA",
                        il, hparams.n_head_kv(il)));
        }
    }

    // Engram is optional: deepseek41 n-gram hash tables, one module per Engram layer
    // multipliers, primes and offsets are flat [module][...] arrays, so their lengths give the module count
    std::vector<uint32_t> e_layers;
    ml.get_arr(LLM_KV_PLE_LAYERS, e_layers, false);
    if (!e_layers.empty()) {
        std::vector<uint64_t> mult;
        std::vector<uint64_t> offsets;
        std::vector<uint64_t> primes;
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,      mult);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        hparams.engram_pad_id);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,           engram_token_map);

        const size_t n_e    = e_layers.size();
        const size_t n_gram = hparams.ple_ngram_size;
        const size_t n_cols = n_gram >= 2 ? (n_gram - 1)*hparams.ple_heads_per_ngram : 0;
        if (n_cols == 0 || hparams.ple_head_dim == 0 ||
                mult.size() != n_e*n_gram || primes.size() != n_e*n_cols || offsets.size() != n_e*n_cols ||
                primes.size() > LLAMA_MAX_PLE_HEADS ||
                hparams.engram_pad_id >= engram_token_map.size()) {
            throw std::runtime_error("hy_v4_flash engram metadata is inconsistent");
        }
        for (size_t e = 0; e < n_e; ++e) {
            if (e_layers[e] >= hparams.n_layer() || (e > 0 && e_layers[e] <= e_layers[e - 1])) {
                throw std::runtime_error(format("hy_v4_flash engram layer %u is out of range or out of order", e_layers[e]));
            }
            hparams.is_ple_impl.set(e_layers[e]);
        }
        for (size_t c = 0; c < n_e*n_cols; ++c) {
            // a bucket count of 0 traps in the hash; row ids are int32
            if (primes[c] < 2 || offsets[c] > (uint64_t) INT32_MAX || primes[c] > (uint64_t) INT32_MAX - offsets[c]) {
                throw std::runtime_error(format("hy_v4_flash engram head %zu: bucket range out of range", c));
            }
            hparams.ple_head_offsets[c]     = (uint32_t) offsets[c];
            hparams.ple_head_vocab_sizes[c] = (uint32_t) primes[c];
        }
        engram_multipliers = std::move(mult);
        hparams.ple_n_heads   = (uint32_t) n_cols;
        hparams.ple_n_modules = (uint32_t) n_e;
    }

    type = LLM_TYPE_UNKNOWN;
}

// The expert stacks are stored per tier, so the official graph needs the same tier tables the fork's loader
// builds.  Copied from hy4flash.cpp with hy4c_* names rather than shared, because that class is being pruned.
void llama_model_hy_v4_flash::load_hy4c_tiers(llama_model_loader & ml) {
    const auto read_ints = [&](const char * key) {
        std::vector<int32_t> out;
        const int kid = gguf_find_key(ml.metadata, key);
        if (kid < 0 || gguf_get_kv_type(ml.metadata, kid) != GGUF_TYPE_ARRAY) {
            return out;
        }
        const uint64_t n        = gguf_get_arr_n(ml.metadata, kid);
        const enum gguf_type t  = gguf_get_arr_type(ml.metadata, kid);
        const void * data       = gguf_get_arr_data(ml.metadata, kid);
        out.resize((size_t) n);
        for (uint64_t i = 0; i < n; ++i) {
            switch (t) {
                case GGUF_TYPE_UINT8:
                case GGUF_TYPE_INT8:  out[(size_t) i] = (int32_t) ((const int8_t *)  data)[i]; break;
                case GGUF_TYPE_UINT16:
                case GGUF_TYPE_INT16: out[(size_t) i] = (int32_t) ((const int16_t *) data)[i]; break;
                case GGUF_TYPE_UINT32:
                case GGUF_TYPE_INT32: out[(size_t) i] =           ((const int32_t *) data)[i]; break;
                case GGUF_TYPE_UINT64:
                case GGUF_TYPE_INT64: out[(size_t) i] = (int32_t) ((const int64_t *) data)[i]; break;
                default:              out.clear(); return out;
            }
        }
        return out;
    };
    const std::vector<int32_t> hot_off  = read_ints("hy4f.expert_split.hot_offsets");
    const std::vector<int32_t> warm_off = read_ints("hy4f.expert_split.warm_offsets");
    const std::vector<int32_t> cold_off = read_ints("hy4f.expert_split.cold_offsets");
    const std::vector<int32_t> hot_ids  = read_ints("hy4f.expert_split.hot_ids");


    // The released pack writes one leading zero for the dense block 0, then one entry per block with experts.  This
    // reader accepts that form only; a pack with the retired 43-entry form is refused instead of guessed at.
    if (hot_off.size() != 44 || warm_off.size() != 44 || cold_off.size() != 44 ||
        hot_off[0] != 0 || warm_off[0] != 0 || cold_off[0] != 0) {
        throw std::runtime_error(format("%s: expected the released 44-entry expert split with a leading dense entry", __func__));
    }
    const auto without_dense = [](std::vector<int32_t> off) {
        off.erase(off.begin());
        return off;
    };

    // How wide each tier is comes from the split itself, so a pack that rearranged the partition (160/96/256 in the first,
    // 160/160/192 in the second) is read without a build-time constant.
    {
        const std::vector<int32_t> hn = without_dense(hot_off);
        const std::vector<int32_t> wn = without_dense(warm_off);
        const std::vector<int32_t> cn = without_dense(cold_off);
        if (hn.size() >= 2 && wn.size() >= 2 && cn.size() >= 2) {
            const int64_t t0 = hn[1] - hn[0], t1 = wn[1] - wn[0], t2 = cn[1] - cn[0];
            if (hn.size() >= 2) {
                // the last partition describes the draft block, whose hot tier is wider than the trunk's
                const int64_t draft_tier_count = (int64_t) (hn[hn.size() - 1] - hn[hn.size() - 2]);
                LLAMA_LOG_INFO("%s: draft block hot tier %lld experts\n", __func__, (long long) draft_tier_count);
            }
            if (t0 + t1 + t2 == (int64_t) hparams.n_expert) {
                hy4c_tier_counts = { t0, t1, t2 };
                LLAMA_LOG_INFO("%s: expert tiers %lld/%lld/%lld per block\n", __func__,
                        (long long) t0, (long long) t1, (long long) t2);
            }
        }
    }
    const std::vector<int32_t> warm_ids = read_ints("hy4f.expert_split.warm_ids");
    const std::vector<int32_t> cold_ids = read_ints("hy4f.expert_split.cold_ids");

    if (!hot_off.empty() && !hot_ids.empty()) {
        const int64_t n = (int64_t) hot_off.size() - 1;   // one entry per block that has experts
        // One table per block the file carries, not per entry: the last entry describes the MTP block, which sits one past the
        // decoder's loop, and its table is needed when the draft graph runs that block.
        hy4c_tier_of_global.assign((size_t) std::max<int64_t>(n + 1, (int64_t) hparams.n_layer_all),
                std::vector<int32_t>((size_t) hparams.n_expert, -1));
        hy4c_tier_row.assign(hy4c_tier_of_global.size() * 3,
                std::vector<int32_t>((size_t) hparams.n_expert, -1));

        // The split describes the blocks that have experts, and block 0 does not: it is the dense block.  So entry i belongs to
        // block i+1, and reading entry i as block i puts every block's partition one block early - which shows up first as an
        // expert id that is larger than its own stack (the last entry describes the MTP block's 512 hot tier, while block 41
        // has 160).
        const auto fill = [&](int tier, const std::vector<int32_t> & off, const std::vector<int32_t> & ids) {
            for (int64_t il = 0; il < n && il < (int64_t) off.size() - 1; ++il) {
                const int64_t blk = il + 1;
                if (blk >= (int64_t) hy4c_tier_of_global.size()) {
                    break;
                }
                for (int32_t j = off[il]; j < off[il + 1]; ++j) {
                    const int32_t g = ids[(size_t) j];
                    if (g >= 0 && g < (int32_t) hparams.n_expert) {
                        hy4c_tier_of_global[(size_t) blk][(size_t) g] = tier;   // tier: 0 hot, 1 warm, 2 cold
                        // the stack row is the position in this list, which the encoder wrote in list order
                        const size_t slot = (size_t) blk * 3 + (size_t) tier;
                        if (slot < hy4c_tier_row.size()) {
                            hy4c_tier_row[slot][(size_t) g] = j - off[il];
                        }
                    }
                }
            }
        };
        fill(0, without_dense(hot_off),  hot_ids);
        fill(1, without_dense(warm_off), warm_ids);
        fill(2, without_dense(cold_off), cold_ids);

        // every expert of a block must belong to exactly one tier
        int64_t unmapped = 0;
        for (const auto & row : hy4c_tier_of_global) {
            for (int32_t t : row) {
                if (t < 0) {
                    unmapped++;
                }
            }
        }
        // the tables the dispatch will use: each tier of each block must cover exactly its own expert count
        int64_t bad_blocks = 0;
        for (size_t il = 0; il < hy4c_tier_of_global.size(); ++il) {
            for (int t = 0; t < 3; ++t) {
                const auto tab = hy4c_tier_local_table((uint32_t) il, t);
                const int64_t used = (int64_t) std::count_if(tab.begin(), tab.end(), [](int32_t v) { return v >= 0 && v != 0; })
                                   + (std::find(tab.begin(), tab.end(), 0) != tab.end() ? 1 : 0);
                if (used == 0) {
                    bad_blocks++;
                }
            }
        }
        LLAMA_LOG_WARN("%s: expert tiers read for %lld block(s), %lld expert(s) without a tier, %lld empty tier(s)\n",
                __func__, (long long) hy4c_tier_of_global.size(), (long long) unmapped, (long long) bad_blocks);
    }

}

std::vector<int32_t> llama_model_hy_v4_flash::hy4c_tier_local_table(uint32_t il, int tier) const {
    const size_t n = hparams.n_expert;
    std::vector<int32_t> out(n, -1);
    if (il >= hy4c_tier_of_global.size()) {
        return out;
    }
    const auto & row = hy4c_tier_of_global[il];
    // Row order comes from the pack's split list, so the table is a copy of that list's positions.  Ranking the ids
    // instead would read another expert's weights whenever the list is not sorted by id, which it is not.
    const size_t slot = (size_t) il * 3 + (size_t) tier;
    if (slot < hy4c_tier_row.size()) {
        for (size_t g = 0; g < n && g < hy4c_tier_row[slot].size(); ++g) {
            out[g] = hy4c_tier_row[slot][g];
        }
    } else {
        int32_t local = 0;
        for (size_t g = 0; g < n && g < row.size(); ++g) {
            if (row[g] == tier) {
                out[g] = local++;
            }
        }
    }
    // Retier mode: the plan names the physical slot each global id occupies in its tier (the pack's split lists are
    // in slot order).  Where the plan did not name an id, the pack's own local index above stays.
    if (il < hy4c_expert_slot.size() && !hy4c_expert_slot[il].empty()) {
        const auto & slot = hy4c_expert_slot[il];
        for (size_t g = 0; g < n && g < slot.size(); ++g) {
            if (row[g] == tier && slot[g] >= 0) {
                out[g] = slot[g];
            }
        }
    }
    // Permute mode: logical id g is served by the pack expert perm[g], so its pack-tier/local entry is what the graph
    // must look up.  Applied after the pack table and the slot override, because a layer is never both.
    if (il < hy4c_expert_perm.size() && !hy4c_expert_perm[il].empty()) {
        const auto & perm = hy4c_expert_perm[il];
        const std::vector<int32_t> pack = out;
        for (size_t g = 0; g < n && g < perm.size(); ++g) {
            const int32_t from = perm[g];
            out[g] = from >= 0 && (size_t) from < pack.size() ? pack[(size_t) from] : -1;
        }
    }
    return out;
}


std::vector<float> llama_model_hy_v4_flash::hy4c_tier_mask_table(uint32_t il, int tier) const {
    const size_t n = hparams.n_expert;
    std::vector<float> out(n, 0.0f);
    if (il >= hy4c_tier_of_global.size()) {
        return out;
    }
    const auto & row = hy4c_tier_of_global[il];
    for (size_t g = 0; g < n && g < row.size(); ++g) {
        out[g] = row[g] == tier ? 1.0f : 0.0f;
    }
    if (il < hy4c_expert_perm.size() && !hy4c_expert_perm[il].empty()) {
        const auto & perm = hy4c_expert_perm[il];
        const std::vector<float> pack = out;
        for (size_t g = 0; g < n && g < perm.size(); ++g) {
            const int32_t from = perm[g];
            out[g] = from >= 0 && (size_t) from < pack.size() ? pack[(size_t) from] : 0.0f;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Engram: the reader and the row lookup, copied from the fork's hy4flash.cpp with hy4c_* names.  The delivered
// build reads the tables through the unbuffered ring, so the whole reader comes across rather than being
// re-implemented with buffered stdio.
// ---------------------------------------------------------------------------------------------------------

// How the Engram rows are read: `--ple-io direct` (the engine's default) opens the shard with FILE_FLAG_NO_BUFFERING and
// reads 4 KiB-aligned spans through a small ring; `--ple-io ram` (or a failed open) keeps the buffered stdio path.  The
// engine publishes its choice as STRATA_PLE_IO before the model loads.
static bool hy4c_engram_direct_requested() {
    const char * e = std::getenv("STRATA_PLE_IO");
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    return std::strcmp(e, "ram") != 0 && std::strcmp(e, "buffered") != 0 && std::strcmp(e, "stdio") != 0 &&
           std::strcmp(e, "off") != 0 && std::strcmp(e, "0") != 0;
}

#if defined(_WIN32)
static std::wstring hy4c_engram_wide(const std::string & path) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring out((size_t) n, L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, &out[0], n) <= 0) {
        return std::wstring();
    }
    return out;
}

static std::string hy4c_engram_win_error(DWORD err) {
    LPSTR buf = nullptr;
    const DWORD size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                      NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR) &buf, 0, NULL);
    if (size == 0) {
        return std::to_string((unsigned long) err);
    }
    std::string out(buf, size);
    LocalFree(buf);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}
#endif

// The ring the Engram rows are read through.  One unbuffered handle, a fixed ring of 4 KiB pages, and at most
// `lookahead` reads outstanding: the shard itself is never mapped or copied, and the page cache never holds it.
struct hy4c_engram_file::reader {
    struct request {
        uint64_t off;
        size_t   len;
        void *   dst;
    };

    struct stats {
        uint64_t calls = 0, reqs = 0, hits = 0, reads = 0, bytes = 0;
    };

    static constexpr size_t page_size  = 4096;
    static constexpr size_t ring_pages = 512;   // 2 MiB of ring, reused by every layer and every token
    static constexpr size_t lookahead  = 32;    // outstanding 4 KiB reads; the handoff's cap of 32 rows per token

    bool healthy = false;
    uint8_t * ring = nullptr;
    std::vector<uint64_t> tags;                 // aligned offset held by each ring page, UINT64_MAX when free
    std::unordered_map<uint64_t, uint32_t> where;  // aligned offset -> ring page
    uint32_t head = 0;                          // next page to evict
    mutable std::mutex mtx;
    stats st;

#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    std::vector<HANDLE> events;                 // one manual-reset event per outstanding read
#else
    int fd = -1;
#endif

    ~reader() {
        close();
    }

    bool ok() const {
        return healthy;
    }

    stats get_stats() const {
        std::lock_guard<std::mutex> lk(mtx);
        return st;
    }

    bool open(const std::string & path, bool want_direct) {
        if (!want_direct) {
            LLAMA_LOG_WARN("%s: --ple-io ram: the Engram rows are read through buffered stdio\n", __func__);
            return false;
        }
#if defined(_WIN32)
        const std::wstring wpath = hy4c_engram_wide(path);
        if (wpath.empty()) {
            LLAMA_LOG_WARN("%s: %s is not valid UTF-8; the Engram rows fall back to buffered stdio\n", __func__,
                    path.c_str());
            return false;
        }
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: unbuffered open of %s failed (%s); the Engram rows fall back to buffered stdio\n",
                    __func__, path.c_str(), hy4c_engram_win_error(GetLastError()).c_str());
            return false;
        }
        ring = (uint8_t *) _aligned_malloc(ring_pages * page_size, page_size);
        if (ring == nullptr) {
            LLAMA_LOG_WARN("%s: cannot allocate the %zu B Engram ring; falling back to buffered stdio\n", __func__,
                    ring_pages * page_size);
            close();
            return false;
        }
        tags.assign(ring_pages, UINT64_MAX);
        events.resize(lookahead, NULL);
        for (size_t i = 0; i < events.size(); ++i) {
            events[i] = CreateEventW(NULL, TRUE, FALSE, NULL);
            if (events[i] == NULL) {
                LLAMA_LOG_WARN("%s: cannot create the Engram completion event (%s); falling back to buffered stdio\n",
                        __func__, hy4c_engram_win_error(GetLastError()).c_str());
                close();
                return false;
            }
        }
        healthy = true;
        LLAMA_LOG_WARN("%s: %s: direct I/O, %zu x %zu B ring = %.2f MiB, lookahead %zu reads\n", __func__,
                path.c_str(), ring_pages, page_size, (double) (ring_pages * page_size) / (1024.0 * 1024.0), lookahead);
        return true;
#else
        LLAMA_LOG_WARN("%s: direct I/O is only implemented on Windows; the Engram rows use buffered stdio\n", __func__);
        (void) path;
        return false;
#endif
    }

    void close() {
        healthy = false;
#if defined(_WIN32)
        for (HANDLE ev : events) {
            if (ev != NULL) {
                CloseHandle(ev);
            }
        }
        events.clear();
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
        if (ring != nullptr) {
            _aligned_free(ring);
            ring = nullptr;
        }
#endif
        tags.clear();
        where.clear();
        head = 0;
    }

    // Read every request.  Each wave has at most `lookahead` spans outstanding; a span already in the ring is served
    // without I/O.  Returns false (and disables the reader) on the first error, so the caller can redo the lookups
    // through the buffered path.
    bool read_all(const request * reqs, size_t n) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!healthy) {
            return false;
        }
        st.calls++;
        size_t at = 0;
        while (at < n) {
            const size_t m = std::min(lookahead, n - at);
            if (!read_wave(reqs + at, m)) {
                LLAMA_LOG_WARN("%s: direct I/O failed; the Engram rows fall back to buffered stdio\n", __func__);
                close();
                return false;
            }
            at += m;
        }
        return true;
    }

#if defined(_WIN32)
private:
    void copy_cached(uint64_t a0, const request & r) const {
        size_t done = 0;
        for (size_t p = 0; done < r.len; ++p) {
            const size_t off_in_page = p == 0 ? (size_t) (r.off - a0) : 0;
            const size_t n = std::min(page_size - off_in_page, r.len - done);
            const uint32_t pg = where.at(a0 + p * page_size);
            std::memcpy((uint8_t *) r.dst + done, ring + (size_t) pg * page_size + off_in_page, n);
            done += n;
        }
    }

    // one wave: issue up to lookahead aligned reads, then take their completions and copy out
    bool read_wave(const request * reqs, size_t m) {
        struct issued {
            const request * r;
            uint32_t        page0;
            size_t          skip;
        };

        size_t total_pages = 0;
        for (size_t j = 0; j < m; ++j) {
            const size_t skip = (size_t) (reqs[j].off & (page_size - 1));
            total_pages += (skip + reqs[j].len + page_size - 1) / page_size;
        }
        if (total_pages > ring_pages) {
            LLAMA_LOG_WARN("%s: a %zu-page wave does not fit the %zu-page ring\n", __func__, total_pages, ring_pages);
            return false;
        }

        std::vector<issued>   out;
        std::vector<OVERLAPPED> ovs;
        out.reserve(m);
        ovs.reserve(m);
        // Pages handed to an outstanding read in this wave are not cache hits yet: a later request for the same span
        // must not copy a buffer the disk has not filled.
        std::vector<uint8_t> fresh(ring_pages, 0);

        for (size_t j = 0; j < m; ++j) {
            const request & r = reqs[j];
            if (r.len == 0) {
                st.reqs++;
                st.hits++;
                continue;
            }
            const uint64_t a0   = r.off & ~(uint64_t) (page_size - 1);
            const size_t   skip = (size_t) (r.off - a0);
            const size_t   need = skip + r.len;
            const size_t   len  = (need + page_size - 1) / page_size * page_size;
            const size_t   pages = len / page_size;
            if (pages == 0) {
                return false;
            }

            bool hit = true;
            for (size_t p = 0; p < pages; ++p) {
                const auto it = where.find(a0 + p * page_size);
                if (it == where.end() || fresh[it->second]) {
                    hit = false;
                    break;
                }
            }
            if (hit) {
                st.reqs++;
                st.hits++;
                copy_cached(a0, r);
                continue;
            }

            // a contiguous run, never crossing the end of the ring: an aligned span stays one buffer
            if (head + pages > ring_pages) {
                head = 0;
            }
            const uint32_t p0 = head;
            for (size_t p = 0; p < pages; ++p) {
                const uint32_t pg = p0 + (uint32_t) p;
                if (tags[pg] != UINT64_MAX) {
                    where.erase(tags[pg]);
                }
                tags[pg] = a0 + p * page_size;
                where[tags[pg]] = pg;
                fresh[pg] = 1;
            }
            head = (uint32_t) ((p0 + pages) % ring_pages);

            // the OVERLAPPED the system completes must be the one GetOverlappedResult is handed, so it lives in the
            // reserved vector and is never copied after the read is issued
            ovs.emplace_back();
            OVERLAPPED & ov = ovs.back();
            std::memset(&ov, 0, sizeof(ov));
            ov.Offset     = (DWORD) (a0 & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD) (a0 >> 32);
            ov.hEvent     = events[out.size()];
            ResetEvent(ov.hEvent);

            if (!ReadFile(h, ring + (size_t) p0 * page_size, (DWORD) len, NULL, &ov)) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    LLAMA_LOG_WARN("%s: read of %zu B at %llu failed (%s)\n", __func__, len,
                            (unsigned long long) a0, hy4c_engram_win_error(err).c_str());
                    return false;
                }
            }
            out.push_back({ &r, p0, skip });
            st.reqs++;
            st.reads++;
            st.bytes += len;
        }

        // the reads overlap; taking the completions here is the wait the graph's Engram input is gated on
        for (size_t k = 0; k < out.size(); ++k) {
            DWORD got = 0;
            if (!GetOverlappedResult(h, &ovs[k], &got, TRUE)) {
                LLAMA_LOG_WARN("%s: completion of the read at %llu failed (%s)\n", __func__,
                        (unsigned long long) (ovs[k].Offset | ((uint64_t) ovs[k].OffsetHigh << 32)),
                        hy4c_engram_win_error(GetLastError()).c_str());
                return false;
            }
            if (got < out[k].skip + out[k].r->len) {
                LLAMA_LOG_WARN("%s: short read at %llu: %lu of %zu bytes\n", __func__,
                        (unsigned long long) (ovs[k].Offset | ((uint64_t) ovs[k].OffsetHigh << 32)),
                        (unsigned long) got, out[k].skip + out[k].r->len);
                return false;
            }
            std::memcpy(out[k].r->dst, ring + (size_t) out[k].page0 * page_size + out[k].skip, out[k].r->len);
        }
        return true;
    }
#else
private:
    bool read_wave(const request *, size_t) {
        return false;
    }
#endif
};


bool llama_model_hy_v4_flash::hy4c_engram_rows(int layer_slot, const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & prev, std::vector<float> & out) const {
    static const bool trace = std::getenv("STRATA_HY4_ENGRAM_TRACE") != nullptr;
    if (!hy4c_engram.ready) {
        if (trace) {
            LLAMA_LOG_WARN("%s: slot %d not ready\n", __func__, layer_slot);
        }
        return false;
    }
    if (trace) {
        LLAMA_LOG_WARN("%s: slot %d, %zu tokens, %zu prev\n", __func__, layer_slot, tokens.size(), prev.size());
    }
    if (layer_slot < 0 || layer_slot >= (int) (hy4c_ple_multipliers.size()/3)) {
        return false;
    }

    // The shard is opened once.  `--ple-io direct` (the engine's default) means an unbuffered handle and the ring; any
    // failure there, and `--ple-io ram`, keep the buffered stdio path the reader had before.
    if (!hy4c_engram.io_tried) {
        hy4c_engram.io_tried = true;
        if (hy4c_engram_direct_requested()) {
            auto io = std::make_shared<hy4c_engram_file::reader>();
            if (io->open(hy4c_companion, true)) {
                hy4c_engram.io = std::move(io);
            }
        } else {
            LLAMA_LOG_WARN("%s: --ple-io ram: the Engram rows are read through buffered stdio\n", __func__);
        }
    }
    const auto ensure_fp = [&]() -> bool {
        if (hy4c_engram.fp == nullptr) {
            hy4c_engram.fp = fopen(hy4c_companion.c_str(), "rb");
        }
        return hy4c_engram.fp != nullptr;
    };
    bool use_direct = hy4c_engram.io != nullptr && hy4c_engram.io->ok();
    if (!use_direct && !ensure_fp()) {
        return false;
    }

    const int n_gram = hy4c_ple_ngram;
    const int n_head = hy4c_ple_heads;
    const int n_cols = 2*n_head;

    out.assign(tokens.size()*1536u, 0.0f);

    if (trace) {
        LLAMA_LOG_WARN("%s: n_gram %d n_head %d n_cols %d mults %zu vocab %zu offs %zu\n", __func__,
                n_gram, n_head, n_cols, hy4c_ple_multipliers.size(), hy4c_ple_head_vocab.size(), hy4c_ple_head_off.size());
    }
    const uint64_t * mult = hy4c_ple_multipliers.data() + (size_t) layer_slot*n_gram;
    const uint32_t * voc  = hy4c_ple_head_vocab.data()  + (size_t) layer_slot*n_cols;
    const uint32_t * offs = hy4c_ple_head_off.data()    + (size_t) layer_slot*n_cols;

    // Every lookup this layer needs, in the order the loop below takes them: the four-byte index entry for one
    // (token, n-gram order, head).  Reading them as one batch is what lets the ring keep up to `lookahead` reads in
    // flight; the hash and the row-address arithmetic are the ones the buffered path used one at a time.
    const size_t stride = (size_t) std::max(0, n_gram - 1) * (size_t) std::max(0, n_head);
    struct lookup { uint64_t off; };
    std::vector<lookup> lookups;
    lookups.reserve(tokens.size() * stride);

    // prev holds n_prev predecessors per token, oldest first, LLAMA_TOKEN_NULL before the sequence start
    const int  n_prev    = std::max(0, n_gram - 1);
    const bool have_prev = n_prev > 0 && prev.size() == tokens.size()*(size_t) n_prev;

    // The hash runs on the pack's own token numbering (engram.token_map), not on the tokenizer's: the table was built
    // from the mapped ids, so an unmapped id reads another row's vector.
    const int64_t pad_id = engram_token_map.empty() ? (int64_t) hy4c_engram_pad
                                                   : (int64_t) engram_token_map[hparams.engram_pad_id];
    const auto cid = [&](llama_token t) -> uint64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? (uint64_t) pad_id : (uint64_t) engram_token_map[t];
    };

    for (size_t i = 0; i < tokens.size(); ++i) {
        uint64_t tk[4] = { 0, 0, 0, 0 };
        tk[0] = cid(tokens[i]);
        for (int s = 1; s < n_gram; ++s) {
            const llama_token t = have_prev ? prev[i*(size_t) n_prev + (size_t) (n_prev - s)] : LLAMA_TOKEN_NULL;
            tk[s] = t < 0 ? (uint64_t) pad_id : cid(t);
        }

        uint64_t rolling = tk[0]*mult[0];
        for (int o = 1; o < n_gram; ++o) {
            rolling ^= tk[o]*mult[o];
            for (int h = 0; h < n_head; ++h) {
                const int col = (o - 1)*n_head + h;
                const uint64_t row = rolling % voc[col] + offs[col];
                if (trace && i == 0 && h == 0) {
                    LLAMA_LOG_WARN("%s: slot %d tk %llu %llu %llu rolling %llu col %d voc %u offs %u row %llu off_index %llu\n",
                            __func__, layer_slot, (unsigned long long) tk[0], (unsigned long long) tk[1],
                            (unsigned long long) tk[2], (unsigned long long) rolling, col, voc[col], offs[col],
                            (unsigned long long) row, (unsigned long long) hy4c_engram.off_index);
                }
                lookups.push_back({ hy4c_engram.off_index + row*4 });
            }
        }
    }

    // The index entries.  A failed direct batch disables the reader and these are re-read through stdio; an entry the
    // stdio path cannot read leaves the zero column the old loop produced.
    std::vector<uint32_t> entries(lookups.size(), 0);
    std::vector<uint8_t>  entry_ok(lookups.size(), 0);
    bool entries_done = lookups.empty();
    if (use_direct && !lookups.empty()) {
        std::vector<hy4c_engram_file::reader::request> reqs(lookups.size());
        for (size_t k = 0; k < lookups.size(); ++k) {
            reqs[k] = { lookups[k].off, 4, &entries[k] };
        }
        entries_done = hy4c_engram.io->read_all(reqs.data(), reqs.size());
        use_direct = use_direct && entries_done && hy4c_engram.io->ok();
    }
    if (entries_done) {
        std::fill(entry_ok.begin(), entry_ok.end(), (uint8_t) 1);
    } else {
        if (!ensure_fp()) {
            return false;
        }
        for (size_t k = 0; k < lookups.size(); ++k) {
            entry_ok[k] = hy4c_engram_read(lookups[k].off, &entries[k], 4) ? (uint8_t) 1 : (uint8_t) 0;
        }
    }

    // The rows those entries point at.  Tier and local row are decoded exactly as before; the row bytes are what the
    // type's own row size says, 24-96 B for this pack.
    struct row_ref { size_t lookup; int tier; uint32_t lrow; uint64_t off; size_t bytes; };
    std::vector<row_ref> rows;
    int64_t n_entry_ok = 0;
    for (size_t k = 0; k < lookups.size(); ++k) {
        if (!entry_ok[k]) {
            continue;
        }
        n_entry_ok++;

        const uint32_t entry = entries[k];
        const int      tier  = (int) (entry >> 30);
        const uint32_t lrow  = entry & 0x3FFFFFFFu;
        if (tier > 3 || hy4c_engram.row_bytes[tier] == 0 || lrow >= hy4c_engram.rows[tier]) {
            continue;
        }
        if (trace && k == 0) {
            LLAMA_LOG_WARN("%s: entry %u tier %d lrow %u off_table %llu row_bytes %zu off %llu\n", __func__, entry,
                    tier, lrow, (unsigned long long) hy4c_engram.off_table[tier], hy4c_engram.row_bytes[tier],
                    (unsigned long long) (hy4c_engram.off_table[tier] + lrow*hy4c_engram.row_bytes[tier]));
        }
        rows.push_back({ k, tier, lrow, hy4c_engram.off_table[tier] + lrow*hy4c_engram.row_bytes[tier], hy4c_engram.row_bytes[tier] });
    }

    if (trace) {
        LLAMA_LOG_WARN("%s: %zu lookups, %zu rows resolved\n", __func__, lookups.size(), rows.size());
    }
    if (trace) { LLAMA_LOG_WARN("%s: dequant loop over %zu rows\n", __func__, rows.size()); }
    std::vector<uint8_t> raw(rows.size()*96u, 0);   // the widest Engram row is 96 bytes
    std::vector<uint8_t> row_ok(rows.size(), 0);
    bool rows_done = rows.empty();
    if (use_direct && !rows.empty()) {
        std::vector<hy4c_engram_file::reader::request> reqs(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            reqs[r] = { rows[r].off, rows[r].bytes, raw.data() + r*96u };
        }
        rows_done = hy4c_engram.io->read_all(reqs.data(), reqs.size());
    }
    if (rows_done) {
        std::fill(row_ok.begin(), row_ok.end(), (uint8_t) 1);
    } else {
        if (!ensure_fp()) {
            return false;
        }
        for (size_t r = 0; r < rows.size(); ++r) {
            row_ok[r] = hy4c_engram_read(rows[r].off, raw.data() + r*96u, rows[r].bytes) ? (uint8_t) 1 : (uint8_t) 0;
        }
    }

    int64_t n_row_ok = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (!row_ok[r]) {
            continue;
        }
        const int tier = rows[r].tier;

        float v[96];
        const ggml_type_traits * tr = ggml_get_type_traits(hy4c_engram.type[tier]);
        if (tr == nullptr || tr->to_float == nullptr) {
            continue;
        }
        tr->to_float(raw.data() + r*96u, v, 96);
        if (trace && r == 0) {
            LLAMA_LOG_WARN("%s: tier %d type %s raw %02x %02x %02x %02x  v %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
                    __func__, tier, ggml_type_name(hy4c_engram.type[tier]), raw[0], raw[1], raw[2], raw[3],
                    (double) v[0], (double) v[1], (double) v[2], (double) v[3],
                    (double) v[4], (double) v[5], (double) v[6], (double) v[7]);
        }
        n_row_ok++;

        const size_t i   = stride ? rows[r].lookup / stride : 0;
        const int    col = stride ? (int) (rows[r].lookup % stride) : 0;

        // a row that dequantises to something non-finite would be turned into NaN by the lookup norm below, so count
        // those by tier before they are normalised
        for (int k = 0; k < 96; ++k) {
            if (!std::isfinite(v[k])) {
                if (getenv("STRATA_HY4_TRACE") != NULL) {
                    LLAMA_LOG_WARN("%s: non-finite at tier %d row %llu value %d (%g), token %zu col %d\n",
                            __func__, tier, (unsigned long long) rows[r].lrow, k, (double) v[k], i, (int) col);
                }
                v[k] = 0.0f;
            }
        }

        for (int k = 0; k < 96; ++k) {
            out[i*1536u + (size_t) col*96 + k] = v[k];
        }
    }
    // The pack's 96-dimension lookup norm: each column's ninety-six values are normalised together and then scaled by
    // that column's own weight vector.  Doing it here keeps the graph unchanged - the rows arrive already normalised.
    if (layer_slot >= 0 && layer_slot < (int) engram_layer_list.size()) {
        const ggml_tensor * ln = get_tensor((std::string("blk.") + std::to_string(engram_layer_list[(size_t) layer_slot]) +
                    ".engram_lookup_norm.weight").c_str());
        // The weight may live in a device buffer with no host pointer, so it is copied out through its backend instead of
        // being read directly; the copy is small and is made once per call.
        static thread_local std::vector<float> w_host;
        // The pack's checklist names the lookup norm, but not whether it belongs before the projection or after it; leaving
        // it out entirely is the comparison that says how much it contributes at all.
        // The graph's build_engram already does rms_norm(rows) * lookup_norm on the rows it is handed (upstream), so a
        // second pass here would normalise and reweight them twice; this is opt-in for that reason.
        static const bool no_lookup_norm = [] {
            const char * e = std::getenv("STRATA_HY4_ENGRAM_LOOKUP_NORM");
            return e == nullptr || e[0] == '0';
        }();
        if (!no_lookup_norm && ln != nullptr && ln->type == GGML_TYPE_F32 && ln->ne[0] == 96 && ln->ne[1] == 16 &&
                ggml_nbytes(ln) == 96*16*sizeof(float)) {
            w_host.resize(96*16);
            // A tensor can carry a buffer and still have no address: the buffer is assigned before anything is placed in it, and a
            // tensor the model never asked for keeps both.  The read asserts on the address, so the address is what is checked.
            if (ln->data != nullptr) {
                if (ln->buffer != nullptr) {
                    ggml_backend_tensor_get(ln, w_host.data(), 0, w_host.size()*sizeof(float));
                } else {
                    std::memcpy(w_host.data(), ln->data, w_host.size()*sizeof(float));
                }
            }

            const float * w = w_host.data();
            for (size_t t = 0; t < tokens.size(); ++t) {
                for (int c = 0; c < 16; ++c) {
                    float * row = out.data() + t*1536u + (size_t) c*96;
                    double sq = 0.0;
                    for (int k = 0; k < 96; ++k) {
                        sq += (double) row[k] * (double) row[k];
                    }
                    const float inv = 1.0f / sqrtf((float) (sq/96.0) + hparams.f_norm_rms_eps);
                    for (int k = 0; k < 96; ++k) {
                        row[k] = row[k] * inv * w[(size_t) c*96 + k];
                    }
                }
            }
        }
    }

    if (getenv("STRATA_HY4_TRACE") != NULL) {
        const bool io_direct = hy4c_engram.io != nullptr && hy4c_engram.io->ok();
        const hy4c_engram_file::reader::stats io_stats = hy4c_engram.io != nullptr ? hy4c_engram.io->get_stats()
                                                                        : hy4c_engram_file::reader::stats{};
        LLAMA_LOG_WARN("%s: entries %lld, rows %lld, %s, ring %.2f MiB, lookahead %zu, hits %llu of %llu requests, "
                "reads %llu (%.2f MiB), index off %zu, row bytes %zu %zu %zu %zu\n", __func__,
                (long long) n_entry_ok, (long long) n_row_ok, io_direct ? "direct I/O" : "buffered stdio",
                io_direct ? (double) (hy4c_engram_file::reader::ring_pages * hy4c_engram_file::reader::page_size) / (1024.0 * 1024.0) : 0.0,
                io_direct ? hy4c_engram_file::reader::lookahead : (size_t) 0,
                (unsigned long long) io_stats.hits, (unsigned long long) io_stats.reqs,
                (unsigned long long) io_stats.reads, (double) io_stats.bytes / (1024.0 * 1024.0),
                hy4c_engram.off_index, hy4c_engram.row_bytes[0], hy4c_engram.row_bytes[1], hy4c_engram.row_bytes[2], hy4c_engram.row_bytes[3]);
    }
    return true;
}

bool llama_model_hy_v4_flash::hy4c_engram_resolve(llama_model_loader & ml) const {
    if (hy4c_engram.ready) {
        return true;
    }

    const auto read_ints = [](gguf_context * g, const char * key, std::vector<uint64_t> & out) {
        out.clear();
        const int kid = gguf_find_key(g, key);
        if (kid < 0 || gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) {
            return false;
        }
        const uint64_t n = gguf_get_arr_n(g, kid);
        const enum gguf_type t = gguf_get_arr_type(g, kid);
        const void * data = gguf_get_arr_data(g, kid);
        out.resize((size_t) n);
        for (uint64_t i = 0; i < n; ++i) {
            switch (t) {
                case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  out[(size_t) i] = (uint64_t) ((const int8_t *)  data)[i]; break;
                case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: out[(size_t) i] = (uint64_t) ((const int16_t *) data)[i]; break;
                case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: out[(size_t) i] = (uint64_t) ((const int32_t *) data)[i]; break;
                case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: out[(size_t) i] = (uint64_t) ((const int64_t *) data)[i]; break;
                default: out.clear(); return false;
            }
        }
        return true;
    };

    // the backbone carries the n-gram shape, the multipliers, and the pad token
    {
        std::vector<uint64_t> mult;
        if (read_ints(ml.metadata, "hy_v4_flash.ple.layer_multipliers", mult)) {
            hy4c_ple_multipliers.assign(mult.begin(), mult.end());
        }
        // the pad token is a scalar, not an array
        {
            const int kid = gguf_find_key(ml.metadata, "hy_v4_flash.hy4c_engram.pad_token_id");
            if (kid >= 0 && gguf_get_kv_type(ml.metadata, kid) == GGUF_TYPE_UINT32) {
                hy4c_engram_pad = (int32_t) gguf_get_val_u32(ml.metadata, kid);
            }
        }
        int64_t v = 0;
        if (gguf_find_key(ml.metadata, "hy_v4_flash.ple.ngram_size") >= 0) {
            v = (int64_t) gguf_get_val_u32(ml.metadata, gguf_find_key(ml.metadata, "hy_v4_flash.ple.ngram_size"));
            hy4c_ple_ngram = (int32_t) v;
        }
        if (gguf_find_key(ml.metadata, "hy_v4_flash.ple.heads_per_ngram") >= 0) {
            v = (int64_t) gguf_get_val_u32(ml.metadata, gguf_find_key(ml.metadata, "hy_v4_flash.ple.heads_per_ngram"));
            hy4c_ple_heads = (int32_t) v;
        }
    }

    // the hy4c_companion is the backbone's sibling: the same name with the shard number replaced
    if (hy4c_companion.empty()) {
        if (const char * explicit_path = std::getenv("STRATA_PLE_FILE")) {
            if (explicit_path[0] != '\0') {
                hy4c_companion = explicit_path;
            }
        }
    }
    if (hy4c_companion.empty()) {
        const std::string & backbone = ml.files.empty() ? std::string() : ml.files[0]->path();
        std::string path = backbone;
        const size_t pos = path.rfind("-00001-of-");
        if (pos != std::string::npos) {
            path.replace(pos, std::string("-00001-of-").size(), "-00002-of-");
        }
        if (path != backbone) {
            hy4c_companion = path;
        }
    }

    if (hy4c_companion.empty()) {
        LLAMA_LOG_WARN("%s: no hy4c_companion path, the Engram lookup stays off\n", __func__);
        return false;
    }

    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx      = nullptr;
    gguf_context * g = gguf_init_from_file(hy4c_companion.c_str(), gp);
    if (g == nullptr) {
        LLAMA_LOG_WARN("%s: cannot open %s\n", __func__, hy4c_companion.c_str());
        return false;
    }

    // the Engram block types take their scale from exp(lo + q*(hi-lo)/255), and the range lives in this file; without it
    // the converters return zeros for every row
    {
        // the released pack spells these keys without the extra hy4c segment; both spellings are accepted so an older
        // build directory still loads
        const auto find2 = [&](const char * a, const char * b) {
            const int k = gguf_find_key(g, a);
            return k >= 0 ? k : gguf_find_key(g, b);
        };
        const int klo = find2("hy4f.engram.scale_lo", "hy4f.hy4c_engram.scale_lo");
        const int khi = find2("hy4f.engram.scale_hi", "hy4f.hy4c_engram.scale_hi");
        if (klo >= 0 && khi >= 0) {
            const float lo = gguf_get_val_f32(g, klo);
            const float hi = gguf_get_val_f32(g, khi);
            ggml_hy4c_set_engram_range(lo, hi);
            LLAMA_LOG_WARN("%s: engram scale range %.6f..%.6f\n", __func__, lo, hi);
        } else {
            LLAMA_LOG_WARN("%s: no engram scale range in %s, the Engram rows decode to zeros\n", __func__,
                    hy4c_companion.c_str());
        }
    }

    // hy4-quant-freeze: per-tier integer row codebooks (v3).  A file without them keeps the uniform grid above.
    {
        const auto read_i8 = [](gguf_context * gg, const char * key, std::vector<int8_t> & out) {
            const int kid = gguf_find_key(gg, key);
            if (kid < 0 || gguf_get_kv_type(gg, kid) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(gg, kid) != GGUF_TYPE_INT8) {
                return false;
            }
            const uint64_t n = gguf_get_arr_n(gg, kid);
            const int8_t * d = (const int8_t *) gguf_get_arr_data(gg, kid);
            out.assign(d, d + n);
            return true;
        };
        std::vector<int8_t> cb2, cb4, cb6;
        int mask = 0;
        const auto read2 = [&](const char * a, const char * b, std::vector<int8_t> & out, size_t want) {
            return (read_i8(g, a, out) || read_i8(g, b, out)) && out.size() == want;
        };
        if (read2("hy4f.engram.low.codebook",   "hy4f.hy4c_engram.low.codebook",   cb2, 4))  { mask |= 1; }
        if (read2("hy4f.engram.high.codebook",  "hy4f.hy4c_engram.high.codebook",  cb4, 16)) { mask |= 2; }
        if (read2("hy4f.engram.warm.codebook",  "hy4f.hy4c_engram.warm.codebook",  cb6, 64)) { mask |= 4; }
        if (mask != 0) {
            ggml_hy4c_set_engram_codebooks(cb2.data(), cb4.data(), cb6.data(), mask);
            LLAMA_LOG_WARN("%s: engram codebooks set, mask %d\n", __func__, mask);
        }
    }

    std::vector<uint64_t> off, voc;
    read_ints(g, "hy_v4_flash.ple.head_offsets",    off);
    read_ints(g, "hy_v4_flash.ple.head_vocab_sizes", voc);
    hy4c_ple_head_off.assign(off.begin(), off.end());
    hy4c_ple_head_vocab.assign(voc.begin(), voc.end());

    // The index's top two bits are 0 low, 1 high, 2 hot, 3 warm: sampling four thousand entries and checking each
    // against the four row counts leaves that assignment with no row beyond a table and every other with some.
    static const char * names[4] = { "engram_low.weight", "engram_high.weight", "engram_hot.weight", "engram_warm.weight" };
    for (int t = 0; t < 4; ++t) {
        const int64_t tid = gguf_find_tensor(g, names[t]);
        if (tid < 0) {
            continue;
        }
        hy4c_engram.off_table[t] = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);

        // the pack writes its own type ids, which the reader remaps for the backbone; the same mapping applies here
        int32_t file_type = (int32_t) gguf_get_tensor_type(g, tid);
        switch (file_type) {
            case 148: file_type = GGML_TYPE_ENGRAM_Q4B12; break;
            case 149: file_type = GGML_TYPE_ENGRAM_Q6B12; break;
            case 150: file_type = GGML_TYPE_ENGRAM_Q2B12; break;
            case 43:  file_type = GGML_TYPE_F8_E4M3;      break;
            default: break;
        }
        hy4c_engram.type[t]      = (ggml_type) file_type;
        hy4c_engram.row_bytes[t] = ggml_row_size(hy4c_engram.type[t], 96);
        hy4c_engram.rows[t]      = (size_t) gguf_get_tensor_ne(g, tid)[1];

        LLAMA_LOG_WARN("%s: tier %d file type %d -> %s, row %zu\n", __func__, t,
                (int) gguf_get_tensor_type(g, tid), ggml_type_name(hy4c_engram.type[t]), hy4c_engram.row_bytes[t]);
    }

    const int64_t iid = gguf_find_tensor(g, "engram_index");
    if (iid >= 0) {
        hy4c_engram.off_index = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, iid);
    }

    gguf_free(g);

    hy4c_engram.ready = hy4c_engram.off_index != 0 && hy4c_engram.row_bytes[0] != 0 && !hy4c_ple_multipliers.empty();

    LLAMA_LOG_WARN("%s: engram ready %d, ngram %d, heads %d, multipliers %zu, head offsets %zu, head vocab %zu, pad %d\n",
            __func__, (int) hy4c_engram.ready, hy4c_ple_ngram, hy4c_ple_heads, hy4c_ple_multipliers.size(), hy4c_ple_head_off.size(),
            hy4c_ple_head_vocab.size(), hy4c_engram_pad);

    return hy4c_engram.ready;
}

bool llama_model_hy_v4_flash::hy4c_engram_read(size_t offset, void * dst, size_t n) const {
    if (hy4c_engram.fp == nullptr) {
        return false;
    }
#if defined(_WIN32)
    if (_fseeki64(hy4c_engram.fp, (long long) offset, SEEK_SET) != 0) {
        return false;
    }
#else
    if (fseek(hy4c_engram.fp, (long) offset, SEEK_SET) != 0) {
        return false;
    }
#endif
    return fread(dst, 1, n, hy4c_engram.fp) == n;
}

void llama_model_hy_v4_flash::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    load_hy4c_tiers(ml);
    hy4c_engram_resolve(ml);

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla   = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    GGML_ASSERT(n_embd_head_qk_nope >= 1);

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t kv_lora_rank    = hparams.n_lora_kv;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t hc              = hparams.dsv4_hc_mult;
    const int64_t n_embd_latent   = hparams.n_expert_latent ? hparams.n_expert_latent : n_embd;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc * n_embd, hc}, 0);
    hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc}, 0);
    hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

    const int64_t ple_n_heads = hparams.ple_n_heads;
    const int64_t ple_head_dim = hparams.ple_head_dim;
    if (ple_n_heads > 0) {
        // all modules share one table, so the row count is the end of the last bucket
        int64_t n_rows = 0;
        for (size_t c = 0; c < (size_t) hparams.ple_n_modules*ple_n_heads; ++c) {
            n_rows = std::max(n_rows, (int64_t) hparams.ple_head_offsets[c] + hparams.ple_head_vocab_sizes[c]);
        }
        // 118 GiB at the full size: read lazily, so only the rows a batch hashes to are faulted in
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {ple_head_dim, n_rows}, TENSOR_READ_LAZY | TENSOR_NOT_REQUIRED);
    }

    // the MTP block is a sparse layer after the trunk, without hyper-connections
    for (int i = 0; i < (int) hparams.n_layer_all; ++i) {
        auto & layer = layers[i];
        const bool is_nextn = i >= n_layer;

        // the MTP block is not supported yet, its tensors are skipped
        // our pack carries a draft block, so its tensors are created when present instead of skipped
        const int flags = is_nextn ? TENSOR_NOT_REQUIRED : 0;

        // the sliding-window layers carry more heads over the same latent geometry
        const int64_t n_head_l = hparams.n_head(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, flags);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), {n_head_l}, flags);

        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, flags);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), {q_lora_rank, n_head_l * n_embd_head_k_mla}, flags);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, flags);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head_l}, flags);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head_l}, flags);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_head_l * n_embd_head_v_mla, n_embd}, flags);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_head_l * n_embd_head_v_mla}, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, flags);

        if (!is_nextn) {
            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc * n_embd, 2 * hc}, flags);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {2 * hc}, flags);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {2}, flags);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc * n_embd, 2 * hc}, flags);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {2 * hc}, flags);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {2}, flags);
        } else {
            // the draft block folds the next token's embedding into the trunk's final hidden state
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        }

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, flags);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, flags);

        // is_indexer_full() only covers the trunk, and the draft block always owns an indexer
        if (is_nextn || hparams.is_indexer_full(i)) {
            const int64_t n_idx      = hparams.indexer_head_size;
            const int64_t n_idx_head = hparams.indexer_n_head;
            const int64_t kpool      = hparams.indexer_kpool;

            layer.indexer_attn_k     = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,      "weight", i), {n_embd, n_idx}, flags);
            layer.indexer_k_norm     = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,      "weight", i), {n_idx}, flags);
            // the pool averages a projection of the normed key, weighted by another projection of it
            layer.indexer_kpool_value = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_VALUE, "weight", i), {n_idx, n_idx}, flags);
            layer.indexer_kpool_gate  = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_GATE,  "weight", i), {n_idx, n_idx}, flags);
            layer.indexer_kpool_ape   = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_APE,   "weight", i), {n_idx, kpool}, flags);
            layer.indexer_comp_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_NORM, "weight", i), {n_idx}, flags);
            layer.indexer_attn_q_b   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B,    "weight", i), {q_lora_rank, n_idx*n_idx_head}, flags);
            layer.indexer_proj       = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,        "weight", i), {n_embd, n_idx_head}, flags);
        }

        if (!is_nextn && engram_index(i) >= 0) {
            // hc key projections and the value projection fused into one matmul, as deepseek41, plus a bias
            layer.engram_kv          = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,          "weight", i), {ple_n_heads * ple_head_dim, n_embd * (hc + 1)}, flags);
            layer.engram_kv_b        = create_tensor(tn(LLM_TENSOR_ENGRAM_KV_B,        "weight", i), {n_embd, hc + 1}, flags);
            layer.engram_gate        = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE,        "weight", i), {n_embd, hc}, flags);
            layer.engram_lookup_norm = create_tensor(tn(LLM_TENSOR_ENGRAM_LOOKUP_NORM, "weight", i), {ple_head_dim, ple_n_heads}, flags);
            layer.engram_pre_gamma   = create_tensor(tn(LLM_TENSOR_ENGRAM_PRE_GAMMA,   "weight", i), {n_embd}, flags);
            layer.engram_hc_scale    = create_tensor(tn(LLM_TENSOR_ENGRAM_HC_SCALE,    "weight", i), {n_embd, hc}, flags);
        }

        if (!is_nextn && i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, flags);
        } else {
            if (n_expert == 0 || n_expert_used == 0) {
                throw std::runtime_error("hy_v4_flash: n_expert and n_expert_used must be > 0");
            }

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED | flags);

            if (hparams.n_expert_latent) {
                layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, n_embd_latent}, flags);
                layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_embd_latent, n_embd}, flags);
            }

            // hy4c: one routed stack per tier.  The pack splits the experts into hot/warm/cold, so the plain
            // ffn_*_exps tensors do not exist; the tier's stacks are created instead and the first one is what the
            // layer keeps, which is how the fork's loader did it before this class took over.
            for (int t = 0; t < expert_tiers(); ++t) {
                llm_tensor e_gate = LLM_TENSOR_FFN_GATE_EXPS;
                llm_tensor e_up   = LLM_TENSOR_FFN_UP_EXPS;
                llm_tensor e_down = LLM_TENSOR_FFN_DOWN_EXPS;
                expert_tier_enums(t, e_gate, e_up, e_down);
                const int64_t n_exp = expert_tier_count(t, i);
                if (n_exp <= 0) {
                    continue;
                }
                ggml_tensor * gate = create_tensor(tn(e_gate, "weight", i), {n_embd_latent, n_ff_exp, n_exp}, flags);
                ggml_tensor * up   = create_tensor(tn(e_up,   "weight", i), {n_embd_latent, n_ff_exp, n_exp}, flags);
                ggml_tensor * down = create_tensor(tn(e_down, "weight", i), {n_ff_exp, n_embd_latent, n_exp}, flags);
                if (t == 0) {
                    layer.ffn_gate_exps = gate;
                    layer.ffn_up_exps   = up;
                    layer.ffn_down_exps = down;
                }
                hy4c_on_expert_stack((uint32_t) i, t, 0, gate);
                hy4c_on_expert_stack((uint32_t) i, t, 1, up);
                hy4c_on_expert_stack((uint32_t) i, t, 2, down);
            }

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        }
    }
}

int llama_model_hy_v4_flash::engram_index(int il) const {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

void llama_model_hy_v4_flash::engram_hash(int e, const llama_ubatch & ubatch,
        const std::vector<llama_token> & prev,
        std::vector<int32_t> & ids, std::vector<float> & valid) const {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = engram_multipliers.data()           + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[hparams.engram_pad_id];

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? HY_V4_FLASH_ENGRAM_DEAD : engram_token_map[t];
    };

    ids.resize(ubatch.n_tokens*n_cols);
    valid.resize(ubatch.n_tokens*n_cols);

    std::vector<uint64_t> toks(n_gram);

    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        // a short history is padded with the pad id, only an embedding position is invalid
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        int64_t c = is_embd ? HY_V4_FLASH_ENGRAM_DEAD : cid(ubatch.token[i]);
        const bool dead = c == HY_V4_FLASH_ENGRAM_DEAD;
        toks[0] = dead ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? HY_V4_FLASH_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            toks[s] = c == HY_V4_FLASH_ENGRAM_DEAD ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                ids  [i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
                valid[i*n_cols + col] = dead ? 0.0f : 1.0f;
            }
        }
    }
}

// the row ids and their validity are host-side, so they are graph inputs rather than computed
class llm_graph_input_hy_v4_flash : public llm_graph_input_i {
public:
    llm_graph_input_hy_v4_flash(const llama_model_hy_v4_flash & model,
            const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    std::vector<ggml_tensor *> engram_valid;
    std::vector<ggml_tensor *> engram_rows;   // hy4c: [1536, n_tokens] per Engram layer, gathered from the tiers
    int64_t engram_nt = 0;   // the ubatch size the row tensors were built for

    const llama_model_hy_v4_flash & model;
    const llama_kv_cache_context * mctx;
};

void llm_graph_input_hy_v4_flash::set_input(const llama_ubatch * ubatch) {
    // hy4c: the rows come from our tiered tables, not from per_layer_tok_embd, so they are filled here rather than in
    // the table-lookup path below (which has no entry when the pack carries no single table).
    static const bool no_row_upload = std::getenv("STRATA_HY4_NO_ENGRAM_ROWS") != nullptr;
    if (!no_row_upload && !engram_rows.empty() && ubatch->token != nullptr && ubatch->n_tokens > 0) {
        std::vector<llama_token> prev_rows;
        static const bool no_prev = std::getenv("STRATA_HY4_ENGRAM_NO_PREV") != nullptr;
        if (!no_prev && model.hparams.ple_ngram_size > 1 && mctx != nullptr) {
            mctx->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev_rows);
        }
        std::vector<llama_token> tk(ubatch->token, ubatch->token + ubatch->n_tokens);
        static const bool trace_rows = std::getenv("STRATA_HY4_ENGRAM_TRACE") != nullptr;
        if (trace_rows) {
            LLAMA_LOG_WARN("hy4c set_input: n_tokens %u, %zu row tensors, tensor bytes %lld\n",
                    (unsigned) ubatch->n_tokens, engram_rows.size(),
                    engram_rows[0] != nullptr ? (long long) ggml_nbytes(engram_rows[0]) : -1LL);
        }
        // the valid mask is all ones: the gather already drops invalid n-grams, and an unfilled input would carry
        // whatever the buffer held
        std::vector<float> ones(ubatch->n_tokens * (size_t) model.hparams.ple_n_heads, 1.0f);
        for (size_t e = 0; e < engram_valid.size(); ++e) {
            if (engram_valid[e] != nullptr && engram_valid[e]->buffer != nullptr &&
                ones.size() * sizeof(float) == (size_t) ggml_nbytes(engram_valid[e])) {
                ggml_backend_tensor_set(engram_valid[e], ones.data(), 0, ggml_nbytes(engram_valid[e]));
            }
        }
        for (size_t e = 0; e < engram_rows.size(); ++e) {
            std::vector<float> rows;
            if (trace_rows) {
                LLAMA_LOG_WARN("hy4c set_input: eager %zu bytes %lld\n", rows.size(),
                        engram_rows[e] != nullptr ? (long long) ggml_nbytes(engram_rows[e]) : -1LL);
            }
            if (model.hy4c_engram_rows((int) e, tk, prev_rows, rows) && engram_rows[e] != nullptr &&
                engram_rows[e]->buffer != nullptr &&
                rows.size()*sizeof(float) == (size_t) ggml_nbytes(engram_rows[e])) {
                ggml_backend_tensor_set(engram_rows[e], rows.data(), 0, ggml_nbytes(engram_rows[e]));
            }
        }
    }
    if (engram_ids.empty()) {
        return;
    }

    // a token shared by several sequences has the same history in each, so its first one resolves it
    std::vector<llama_token> prev;
    mctx->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);

    // hash every module before the first gather, so a lazily read table gets one batched readahead
    std::vector<std::vector<int32_t>> ids(engram_ids.size());
    std::vector<std::vector<float>>   valid(engram_ids.size());
    std::vector<int32_t> all;
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        model.engram_hash((int) e, *ubatch, prev, ids[e], valid[e]);
        all.insert(all.end(), ids[e].begin(), ids[e].end());
    }
    if (model.can_prefetch.count(model.per_layer_tok_embd)) {
        llama_prefetch_rows(model.per_layer_tok_embd, all.data(), all.size());
    }
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        if (engram_ids[e]->buffer) {
            ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
        }
        if (engram_valid[e]->buffer) {
            ggml_backend_tensor_set(engram_valid[e], valid[e].data(), 0, valid[e].size()*sizeof(float));
        }
        if (e < engram_rows.size() && engram_rows[e] != nullptr && engram_rows[e]->buffer) {
            std::vector<llama_token> tk(ubatch->token, ubatch->token + ubatch->n_tokens);
            std::vector<float> rows;
            if (model.hy4c_engram_rows((int) e, tk, prev, rows) &&
                rows.size()*(sizeof(float)) == (size_t) ggml_nbytes(engram_rows[e])) {
                ggml_backend_tensor_set(engram_rows[e], rows.data(), 0, ggml_nbytes(engram_rows[e]));
            }
        }
    }
}

bool llm_graph_input_hy_v4_flash::can_reuse(const llm_graph_params & params) {
    // the memory context is rebuilt for every batch, re-fetch it as deepseek41 does
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_mla();

    bool res = true;
    // hy4c: the row tensors are sized for the ubatch that built the graph, and this path builds no engram_ids for the
    // loop below to notice a change, so they are checked here or a prefill graph gets reused for a decode of another
    // length.
    // the row tensors belong to the graph this input came from, so their sizes are compared from the recorded count
    // rather than by dereferencing them: a freed graph's tensors are not safe to read here
    if (!engram_rows.empty()) {
        res &= engram_nt == (int64_t) params.ubatch.n_tokens;
    }
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) (model.hparams.ple_n_heads*params.ubatch.n_tokens);
    }
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_flash::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("hy_v4_flash: the MTP block is not supported yet");
    }
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_engram(
        const llama_model & model,
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * valid,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    const int64_t n_cols   = hparams.ple_n_heads;
    const int64_t head_dim = hparams.ple_head_dim;

    // bisection: STRATA_HY4_ENGRAM_STAGE=n returns the input after stage n, so a fault inside this function can be
    // narrowed to the expression that causes it
    static const int eng_stage = [] {
        const char * e = std::getenv("STRATA_HY4_ENGRAM_STAGE");
        return e != nullptr ? std::atoi(e) : 99;
    }();

    GGML_ASSERT(rows->ne[0] == head_dim && rows->ne[1] == n_cols && rows->ne[2] == nt);

    // unlike deepseek41, each looked-up row is RMS-normed and scaled by its head weight
    ggml_tensor * r = ggml_rms_norm(ctx0, rows, HY_V4_FLASH_ENGRAM_EPS);
    r = ggml_mul(ctx0, r, layer.engram_lookup_norm);
    r = ggml_mul(ctx0, r, ggml_reshape_3d(ctx0, valid, 1, n_cols, nt));
    r = ggml_reshape_2d(ctx0, r, head_dim*n_cols, nt);
    cb(r, "engram_rows_normed", il);

    // the fused key/value projection has a bias.  Whether the checkpoint's projection carries it is not stated anywhere,
    // so it is switchable and measured: STRATA_HY4_ENGRAM_NO_BIAS=1 leaves it out.
    static const bool no_kv_bias = std::getenv("STRATA_HY4_ENGRAM_NO_BIAS") != nullptr;
    ggml_tensor * kv = build_lora_mm(layer.engram_kv, r);
    if (!no_kv_bias) {
        kv = ggml_add(ctx0, ggml_reshape_3d(ctx0, kv, n_embd, hc + 1, nt), layer.engram_kv_b);
    }
    cb(kv, "engram_kv", il);
    if (eng_stage <= 1) { return x; }

    // STRATA_HY4_ENGRAM_SWAP_KV: the projection writes n_embd*(hc+1) values; whether the single value row comes first
    // or last is a guess about the pack's concatenation order, and this switch measures the other one.
    static const bool swap_kv = std::getenv("STRATA_HY4_ENGRAM_SWAP_KV") != nullptr;
    ggml_tensor * key   = swap_kv
        ? ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], kv->nb[1]))
        : ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = swap_kv
        ? ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1, nt, kv->nb[1], kv->nb[2], 0))
        : ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1, nt, kv->nb[1], kv->nb[2], hc*kv->nb[1]));

    // the gate is deepseek41's: engram_gate folds norm_key.w * norm_query.w
    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, HY_V4_FLASH_ENGRAM_EPS), ggml_rms_norm(ctx0, key, HY_V4_FLASH_ENGRAM_EPS)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign.
    // STRATA_HY4_ENGRAM_GATE_PLAIN=1 uses the plain sigmoid instead, the reading the fork shipped before it switched.
    static const bool gate_plain = std::getenv("STRATA_HY4_ENGRAM_GATE_PLAIN") != nullptr;
    ggml_tensor * gate = nullptr;
    if (gate_plain) {
        gate = ggml_sigmoid(ctx0, dot);
    } else {
        ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
        ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
        gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    }
    cb(gate, "engram_gate", il);
    if (eng_stage <= 2) { return x; }

    // the delta is the normed value scaled by a learned gamma.  The pack ships the gamma but does not say where it
    // belongs, so it can be left out entirely for the comparison: STRATA_HY4_ENGRAM_NO_PRE_GAMMA=1.
    static const bool no_pre_gamma = std::getenv("STRATA_HY4_ENGRAM_NO_PRE_GAMMA") != nullptr;
    ggml_tensor * signal = ggml_rms_norm(ctx0, value, HY_V4_FLASH_ENGRAM_EPS);
    if (!no_pre_gamma) {
        signal = ggml_mul(ctx0, signal, layer.engram_pre_gamma);
    }
    if (eng_stage <= 3) { return x; }
    // the per-hc offset is additive and per channel
    ggml_tensor * scale = ggml_add(ctx0, ggml_repeat_4d(ctx0, gate, n_embd, hc, nt, 1), layer.engram_hc_scale);
    cb(scale, "engram_scale", il);
    if (eng_stage <= 4) { return x; }

    ggml_tensor * delta = ggml_mul(ctx0, ggml_repeat_4d(ctx0, signal, n_embd, hc, nt, 1), scale);

    // the write's magnitude: the checkpoint's own tables were measured to lift the right answer to the top and to
    // flatten the whole distribution at the same time, which reads like a write that is too large.  A comma separated
    // list gives one value per Engram layer in ascending layer order, so a layer whose write is harmful can be left
    // out without disturbing the rest.
    static const std::vector<float> eng_scales = [] {
        std::vector<float> v;
        const char * e = std::getenv("STRATA_HY4_ENGRAM_SCALE");
        if (e != nullptr) {
            const char * p = e;
            while (*p != '\0') {
                char * end = nullptr;
                const float x = std::strtof(p, &end);
                if (end == p) { break; }
                v.push_back(x);
                p = end;
                while (*p == ',' || *p == ' ') { ++p; }
            }
        }
        return v;
    }();
    float eng_scale = 1.0f;
    if (!eng_scales.empty()) {
        int ord = 0;
        for (int32_t l = 0; l < il; ++l) {
            if (hparams.is_ple_impl[l]) { ++ord; }
        }
        eng_scale = ord < (int) eng_scales.size() ? eng_scales[ord] : eng_scales.back();
    }
    if (eng_scale != 1.0f) {
        delta = ggml_scale(ctx0, delta, eng_scale);
    }

    // mask the whole delta of a token without a valid n-gram, as the bias still reaches the value path
    static const bool no_mask = std::getenv("STRATA_HY4_ENGRAM_NO_MASK") != nullptr;
    if (!no_mask) {
        ggml_tensor * any = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, valid, n_cols, nt));
        any = ggml_step(ctx0, any);
        delta = ggml_mul(ctx0, delta, ggml_reshape_3d(ctx0, any, 1, 1, nt));
    }
    cb(delta, "engram_delta", il);
    if (eng_stage <= 5) {
        LLAMA_LOG_WARN("hy4c engram shapes at the add: x [%lld,%lld,%lld,%lld] delta [%lld,%lld,%lld,%lld]\n",
                (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3],
                (long long) delta->ne[0], (long long) delta->ne[1], (long long) delta->ne[2], (long long) delta->ne[3]);
        return x;
    }

    return ggml_add(ctx0, x, delta);
}

// reduce hc streams x[:,i,:] weighted by w[i,:] -> [n_embd, n_tokens]
ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_reduce(
        ggml_tensor * x,
        ggml_tensor * weights,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hc);

    // the fused node is registered per layer, so the head reduce (il < 0) keeps the loop
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, weights);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih * x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih * weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }
    return result;
}

llama_model_hy_v4_flash::graph::hc_pre
llama_model_hy_v4_flash::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = hy_v4_flash_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = hy_v4_flash_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_mul(ctx0, pre, scale_pre);
    pre = ggml_add(ctx0, pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_mul(ctx0, post, scale_post);
    post = ggml_add(ctx0, post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, hparams.hc_magnitude);
    post = ggml_scale_bias(ctx0, post, 1.0f, hparams.dsv4_hc_eps);
    cb(post, "hc_post_gate", il);

    return { build_hc_reduce(x, pre, il), post };
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hc);

    // comb is the identity here: each stream keeps its own residual, hy_v4 has no cross-stream mix
    if (cparams.fused_dsv4_hc_post) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        return result;
    }

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * res_i  = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], i * residual->nb[1]);
        ggml_tensor * post_i = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], i * post->nb[0]);
        ggml_tensor * cur = ggml_add(ctx0, res_i, ggml_mul(ctx0, x, post_i));
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_mul(ctx0, mixes, hc_scale);
    pre = ggml_add(ctx0, pre, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_reduce(x, pre, -1);
}

// the pools of the indexer, rebuilt from the cells of the indexer cache for every ubatch
class llama_model_hy_v4_flash::llm_graph_input_pool : public llm_graph_input_i {
public:
    llm_graph_input_pool(const llama_kv_cache_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_pool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, kpool);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_lid();

        bool res = true;
        res &= pool_idxs->ne[1] == n_pool(mctx, params.cparams.n_seq_max, kpool);
        res &= tail_idxs->ne[1] == params.ubatch.n_tokens;
        return res;
    }

    // every cell can start a pool, plus one misaligned pool per sequence
    static int64_t n_pool(const llama_kv_cache_context * mctx, uint32_t n_seq_max, uint32_t kpool) {
        return mctx->get_n_kv()/kpool + n_seq_max;
    }

    ggml_tensor * pool_idxs = nullptr; // I32 [kpool, n_pool]
    ggml_tensor * pool_pos  = nullptr; // I32 [n_pool*n_pos_per_embd]
    ggml_tensor * pool_mask = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs = nullptr; // I32 [kpool, n_tokens]

    const llama_kv_cache_context * mctx;
    const uint32_t kpool;
};

llama_model_hy_v4_flash::llm_graph_input_pool * llama_model_hy_v4_flash::graph::build_inp_pool(
        llm_graph_input_attn_k_dsa_iswa * inp_attn) {
    const auto * mctx_lid = inp_attn->get_dsa()->mctx->get_lid();

    const uint32_t kpool  = hparams.indexer_kpool;
    const int64_t  n_pool = llm_graph_input_pool::n_pool(mctx_lid, cparams.n_seq_max, kpool);

    auto inp = std::make_unique<llm_graph_input_pool>(mctx_lid, kpool);

    inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool*hparams.n_pos_per_embd());
    inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_tokens);

    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_pos);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    return (llm_graph_input_pool *) res->add_input(std::move(inp));
}

// rotate only the trailing n_rot of each indexer head, leaving the head's front half untouched
ggml_tensor * llama_model_hy_v4_flash::graph::build_indexer_rope(
        ggml_tensor * x, ggml_tensor * pos, int64_t n_idx, float freq_base, int il) const {
    const int64_t n_nope = n_idx - n_rot;
    GGML_ASSERT(n_nope > 0);

    ggml_tensor * front = ggml_view_3d(ctx0, x, n_nope, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], 0);
    ggml_tensor * back  = ggml_view_3d(ctx0, x, n_rot, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], ggml_row_size(x->type, n_nope));

    // the same base the layer's own attention uses, so a cparams override reaches the indexer too
    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        back = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, back), pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), pos, nullptr, n_rot, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    }
    cb(back, "indexer_rope", il);

    return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
}

// the cells a token attends to: the best scored pools of its sequence plus its own pool
ggml_tensor * llama_model_hy_v4_flash::graph::build_pool_select(
        ggml_tensor * cur, ggml_tensor * qr, ggml_tensor * inp_pos, float freq_base,
        const llama_layer & layer,
        llm_graph_input_attn_k_dsa_iswa * inp_attn, llm_graph_input_pool * inp_pool,
        ggml_tensor * kq_mask, int il) {
    const auto * inp_dsa  = inp_attn->get_dsa();
    const auto * mctx_lid = inp_dsa->mctx->get_lid();

    const int64_t n_idx_head = hparams.indexer_n_head;
    const int64_t n_idx      = hparams.indexer_head_size;
    const int64_t kpool      = hparams.indexer_kpool;
    const int64_t n_pool     = inp_pool->pool_idxs->ne[1];
    const int64_t n_kv       = mctx_lid->get_n_kv();

    // the query comes from the q lora residual of the main attention
    ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);
    iq = ggml_reshape_3d(ctx0, iq, n_idx, n_idx_head, n_tokens);
    iq = build_indexer_rope(iq, inp_pos, n_idx, freq_base, il);
    cb(iq, "indexer_q", il);

    // key side: weight-only RMSNorm, unlike glm5-next's LayerNorm with a bias this model lacks
    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
    ik = build_norm(ik, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(ik, "indexer_k", il);

    // the value and the gate are linear in the token's key, so the cache holds them and the pools are built from them
    ggml_tensor * iv = build_lora_mm(layer.indexer_kpool_value, ik);
    ggml_tensor * ig = build_lora_mm(layer.indexer_kpool_gate, ik);
    cb(ig, "indexer_gate", il);

    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, iv, ig, 0), 2*n_idx, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, packed, inp_dsa->get_k_idxs_lid(), il));

    // the members of every pool, from the cache this ubatch just wrote to
    ggml_tensor * k_lid = mctx_lid->get_k(ctx0, il);
    GGML_ASSERT(k_lid->ne[0] == 2*n_idx && k_lid->ne[1] == 1 && k_lid->ne[2] == n_kv && k_lid->ne[3] == 1);
    k_lid = ggml_view_2d(ctx0, k_lid, 2*n_idx, n_kv, k_lid->nb[2], 0);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_lid, ggml_reshape_1d(ctx0, inp_pool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, 2*n_idx, kpool, n_pool);

    ggml_tensor * pv = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2], 0);
    ggml_tensor * pg = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2],
            ggml_row_size(rows->type, n_idx));

    // per channel softmax over the members of the gate plus the member's position bias, then the weighted sum of the values
    ggml_tensor * logits = ggml_add(ctx0, pg, layer.indexer_kpool_ape);
    logits = ggml_cont(ctx0, ggml_permute(ctx0, logits, 1, 0, 2, 3)); // [kpool, n_idx, n_pool]
    // fold the pool axis into rows: soft_max maps ne[2] to a CUDA gridDim.y that caps at 65535
    ggml_tensor * probs = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, logits, kpool, n_idx*n_pool));
    probs = ggml_reshape_3d(ctx0, probs, kpool, n_idx, n_pool);

    pv = ggml_cont(ctx0, ggml_permute(ctx0, pv, 1, 0, 2, 3));
    ggml_tensor * pooled = ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, pv)); // [1, n_idx, n_pool]
    pooled = ggml_reshape_2d(ctx0, pooled, n_idx, n_pool);

    // the pooled key is normed, then rotated at the position of its first member
    pooled = build_norm(pooled, layer.indexer_comp_norm, nullptr, LLM_NORM_RMS, il);
    pooled = build_indexer_rope(ggml_reshape_3d(ctx0, pooled, n_idx, 1, n_pool), inp_pool->pool_pos, n_idx, freq_base, il);
    cb(pooled, "indexer_pool_k", il);

    ggml_tensor * weights = build_lora_mm(layer.indexer_proj, cur);
    weights = ggml_scale(ctx0, weights, 1.0f / sqrtf(float(n_idx * n_idx_head)));
    cb(weights, "indexer_weights", il);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, weights, inp_pool->pool_mask);
    cb(score, "indexer_score", il);

    // the token's own pool is always kept, so it does not take a pick
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool - hparams.indexer_kpool_select_tail);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered

    ggml_tensor * tail = hparams.indexer_kpool_select_tail ? inp_pool->tail_idxs : nullptr;

    if (cparams.fused_top_k_mask) {
        // a pick scored -inf (another sequence, a later or unused pool) is dropped
        ggml_tensor * sel = ggml_top_k_mask(ctx0, kq_mask, top_k, score, inp_pool->pool_idxs, tail);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // without the fused op, the picks are expanded to their cells
    // a pick scored -inf is only taken once every visible pool is, so its cells are either hidden by the kq_mask or already kept
    ggml_tensor * cells = ggml_get_rows(ctx0, inp_pool->pool_idxs,
            ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_k), n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    cells = ggml_reshape_2d(ctx0, cells, kpool*n_top_pool, n_tokens);
    if (tail) {
        cells = ggml_concat(ctx0, cells, tail, 0);
    }

    ggml_tensor * sel = build_top_k_mask(kq_mask, cells, il);
    cb(sel, "indexer_sel", il);

    return sel;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_attention(
        const llama_model & model,
        llm_graph_input_attn_k_dsa_iswa * inp_attn,
        llm_graph_input_pool * inp_pool,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) {
    const auto & layer = model.layers[il];

    const int64_t n_head_l            = hparams.n_head(il);
    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    const float kq_scale    = 1.0f / sqrtf(float(n_embd_head_k));
    const float freq_base_l = model.get_rope_freq_base(cparams, il);

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "q_resid", il);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    if (hparams.use_mrope()) {
        q_pe = hy_v4_flash_rope_to_neox(ctx0, q_pe);
        k_pe = hy_v4_flash_rope_to_neox(ctx0, k_pe);
    }
    q_pe = build_rope(q_pe, inp_pos, il);
    cb(q_pe, "q_pe", il);
    k_pe = build_rope(k_pe, inp_pos, il);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    // rope goes last so build_rope_shift() can shift the cache in place
    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    ggml_tensor * attn;

    // STRATA_HY4_DENSE_ATTN: every layer attends through the sliding-window cache with the plain causal mask.  The
    // sparse indexer keeps at most indexer_top_k pool cells, so below that context length the dense path is the same
    // arithmetic; the switch separates a broken cell selection from broken weights.
    static const bool dense_attn = std::getenv("STRATA_HY4_DENSE_ATTN") != nullptr;

    if (dense_attn || hparams.is_swa(il)) {
        attn = build_attn(inp_attn->get_swa(),
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b, kq_scale, il);
    } else {
        // as build_attn of the DSA input, with the cells of the picked pools instead of a top-k of cells
        auto * inp_dsa = inp_attn->get_dsa();
        const auto * mctx_mla = inp_dsa->mctx->get_mla();

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, Kcur, inp_dsa->get_k_idxs_mla(), il));

        ggml_tensor * sel = build_pool_select(cur, qr, inp_pos, freq_base_l, layer,
                inp_attn, inp_pool, inp_dsa->self_attn_mask_mla.raw, il);
        cb(sel, "attn_sel", il);

        const int64_t n_sel = hparams.indexer_top_k;

        ggml_tensor * k = mctx_mla->get_k(ctx0, il);
        ggml_tensor * v = ggml_view_4d(ctx0, k, kv_lora_rank, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

        attn = build_attn_mha(Qcur, k, v, sel, nullptr, nullptr, nullptr, layer.attn_sinks, layer.wv_b, n_sel, kq_scale, il);
    }
    cb(attn, "attn_kqv", il);

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    gate = ggml_sigmoid(ctx0, gate);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn);
    out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_latent_moe(
        const llama_model & model,
        ggml_tensor * cur,
        int il) const {
    const auto & layer = model.layers[il];

    // the router scores the full-width input, the experts take the latent one
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * routed_in = layer.ffn_routed_down
        ? build_lora_mm(layer.ffn_routed_down, cur)
        : cur;
    // the latent input every routed expert sees: a Hessian-weighted fit of the expert stacks is weighted by the second
    // moment of this tensor, so it has a name the tensor dump can select
    cb(routed_in, "ffn_routed_in", il);

    // hy4c: the routed experts live in per-tier stacks, so the builder needs the tier tables to map a global id to
    // the stack that owns it.  Without them the ids reach a tier-local table and the mul_mat_id assertion fires.
    const auto & m_hy4c = static_cast<const llama_model_hy_v4_flash &>(model);
    llm_moe_tiers tiers;
    auto inp_tiers = std::make_unique<llm_graph_input_expert_tiers>();
    for (int t = 0; t < m_hy4c.expert_tiers(); ++t) {
        tiers.gate.push_back(m_hy4c.hy4c_tier_stack((uint32_t) il, t, 0));
        tiers.up.push_back  (m_hy4c.hy4c_tier_stack((uint32_t) il, t, 1));
        tiers.down.push_back(m_hy4c.hy4c_tier_stack((uint32_t) il, t, 2));

        ggml_tensor * lt = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, hparams.n_expert);
        ggml_set_name(lt, "expert_tier_local");
        ggml_tensor * mt = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, hparams.n_expert);
        ggml_set_name(mt, "expert_tier_mask");

        tiers.local.push_back(lt);
        tiers.mask.push_back(mt);
        inp_tiers->local.push_back(lt);
        inp_tiers->mask.push_back(mt);
        inp_tiers->local_host.push_back(m_hy4c.hy4c_tier_local_table((uint32_t) il, t));
        inp_tiers->mask_host.push_back(m_hy4c.hy4c_tier_mask_table((uint32_t) il, t));
    }
    res->add_input(std::move(inp_tiers));

    ggml_tensor * moe_out = build_moe_ffn(routed_in,
            nullptr,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il,
            logits,
            nullptr,        // gate_up_exps
            nullptr,        // selected_experts_in
            nullptr,        // post_exp_norm
            1e-5f,          // post_exp_norm_eps
            nullptr,        // cur_experts_in
            &tiers);
    cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_up) {
        moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
        cb(moe_out, "ffn_moe_up", il);
    }

    ggml_tensor * shexp = build_ffn(cur,
            layer.ffn_up_shexp,   NULL,
            layer.ffn_gate_shexp, NULL,
            layer.ffn_down_shexp, NULL,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(shexp, "ffn_shexp", il);

    return ggml_add(ctx0, moe_out, shexp);
}

llama_model_hy_v4_flash::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    ggml_tensor * cur;

    ggml_tensor * inp_pos = build_inp_pos();
    if (hparams.use_mrope()) {
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    // the sparse layers are in the DSA cache with their indexer, the sliding-window layers in the SWA cache
    llm_graph_input_attn_k_dsa_iswa * inp_attn = build_attn_inp_k_dsa_iswa();

    llm_graph_input_pool * inp_pool = build_inp_pool(inp_attn);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Engram gathers go before the token embeddings, so the mixed embd copies after them land on the GPU
    // and the host split keeps only small single threaded lookups
    auto inp_eng = std::make_unique<llm_graph_input_hy_v4_flash>(
            static_cast<const llama_model_hy_v4_flash &>(model), inp_attn->get_dsa()->mctx->get_mla());
    std::vector<ggml_tensor *> engram_rows;
    std::vector<ggml_tensor *> engram_valid;
    for (int il = 0; ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        // hy4c: no single table, so the rows come from the tiered gather that set_input performs
        if (model.per_layer_tok_embd == nullptr) {
            ggml_tensor * rows_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1536, n_tokens);
            ggml_set_input(rows_t);
            ggml_set_name(rows_t, ("hy4c_engram_rows-" + std::to_string(il)).c_str());
            inp_eng->engram_rows.push_back(rows_t);
            inp_eng->engram_nt = n_tokens;
            engram_rows.push_back(ggml_reshape_3d(ctx0, rows_t, hparams.ple_head_dim, hparams.ple_n_heads, n_tokens));
            // build_engram masks the write by this, and the gather already drops invalid n-grams, so all ones
            ggml_tensor * valid_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.ple_n_heads * n_tokens);
            ggml_set_input(valid_t);
            ggml_set_name(valid_t, ("hy4c_engram_valid-" + std::to_string(il)).c_str());
            inp_eng->engram_valid.push_back(valid_t);
            engram_valid.push_back(valid_t);
            continue;
        }
        const int64_t n_cols = hparams.ple_n_heads;

        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols*n_tokens);
        ggml_set_input(ids);
        ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
        inp_eng->engram_ids.push_back(ids);

        ggml_tensor * valid = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_cols*n_tokens);
        ggml_set_input(valid);
        ggml_set_name(valid, ("engram_valid-" + std::to_string(il)).c_str());
        inp_eng->engram_valid.push_back(valid);
        engram_valid.push_back(valid);

        // the tiered tables replace this one in the Hy4c pack, so the table may be absent: the Engram write is then
            // skipped instead of dereferencing a null tensor (sched_reserve builds the graph before any token runs)
            ggml_tensor * rows = model.per_layer_tok_embd != nullptr
                    ? ggml_get_rows(ctx0, model.per_layer_tok_embd, ids) : nullptr;
        rows = ggml_reshape_3d(ctx0, rows, hparams.ple_head_dim, n_cols, n_tokens);
        cb(rows, "engram_rows", il);
        ggml_build_forward_expand(gf, rows);
        engram_rows.push_back(rows);
    }
    res->add_input(std::move(inp_eng));

    ggml_tensor * inp = build_inp_embd(model.tok_embd);

    // one embedding feeds hc parallel residual streams
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // STRATA_HY4_NO_ATTN / STRATA_HY4_NO_FFN drop one sublayer's update for every layer, so a measurement can say
        // which half of the stack the state comes from.  Diagnostic only.
        static const bool no_attn = std::getenv("STRATA_HY4_NO_ATTN") != nullptr;
        static const bool no_ffn  = std::getenv("STRATA_HY4_NO_FFN")  != nullptr;

        // Engram writes into the streams before the attention pre-mix reads them
        const int e = static_cast<const llama_model_hy_v4_flash &>(model).engram_index(il);
        static const bool trace_eng = std::getenv("STRATA_HY4_ENGRAM_TRACE") != nullptr;
        if (trace_eng) {
            LLAMA_LOG_WARN("hy4c engram layer %d: kv %p gate %p kv_b %p pre_gamma %p hc_scale %p lookup_norm %p\n", il,
                    (void *) layer.engram_kv, (void *) layer.engram_gate, (void *) layer.engram_kv_b,
                    (void *) layer.engram_pre_gamma, (void *) layer.engram_hc_scale, (void *) layer.engram_lookup_norm);
        }
        static const bool no_engram_write = std::getenv("STRATA_HY4_NO_ENGRAM_WRITE") != nullptr;
        // a block whose Engram tensors are absent in this pack (the ids differ by one from the pack's naming)
        if (!no_engram_write && e >= 0 && !engram_rows.empty() && layer.engram_kv != nullptr) {
            inpL = build_engram(model, inpL, engram_rows[e], engram_valid[e], il);
            cb(inpL, "engram_out", il);
        }

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        cur = build_norm(attn_hc.cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(model, inp_attn, inp_pool, cur, inp_pos, il);
        if (no_attn) {
            cur = ggml_scale(ctx0, cur, 0.0f);
        }

        inpL = build_hc_post(cur, residual, attn_hc.post, il);
        cb(inpL, "hc_attn_out", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   NULL,
                    layer.ffn_gate, NULL,
                    layer.ffn_down, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            cur = build_latent_moe(model, cur, il);
        }

        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        if (no_ffn) {
            cur = ggml_scale(ctx0, cur, 0.0f);
        }
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, il);
        cb(inpL, "l_out", il);
    }

    // prune the output rows after all streams, or after the nextn state when it needs every row
    if (crop_before_nextn(inp_out_ids)) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // the draft block reads this state through its hnorm
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}


