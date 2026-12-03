// vk-mtp.cpp - the MTP draft head.  Mirrors common_speculative_impl_draft_mtp for the case this product ships: one
// trained nextn layer, grafted from its own GGUF into the target model at load, one sequence, one head (no chained
// heads, no shared KV).
#include "vk-mtp.h"

#include "llama-ext.h"

#include "vk-common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace strata {

namespace {
// The draft context is a window, not a copy of the target's context.  The nextn block only proposes tokens, so it does
// not need cells the target dropped or cells older than its trained range; capping the cells bounds both its KV bytes
// (one nextn layer at the target's full 262144 would be 200-400 MiB) and the cells a reprime has to fill.  Positions
// stay absolute, so a window that starts at P - kDraftWindow is a plain subset of the target's history.
constexpr int kDraftWindow = 8192;
// One draft decode covers one token plus the drafts.  A larger width is only used while priming from a prompt chunk, so
// the head reads its block once per chunk instead of once per token.
constexpr int kPrimeWidth = 128;
} // namespace

bool Mtp::load(llama_context * target_ctx, const std::string & head_path, int n_ctx, int threads,
               ggml_backend_dev_t * devices, ggml_type type_k, ggml_type type_v) {
    if (!mtp_supported_by_build()) {
        status_ = "drafting measures slower than plain decoding on this GPU (5.8 against 7.0 tok/s on the 27B, 11.9 "
                  "against 36.2 on the 35B-A3B, because a drafted token pays a full-vocabulary LM matvec); set "
                  "STRATA_VK_MTP=1 to use it anyway";
        return false;
    }
    target_ = target_ctx;

    if (head_path.empty()) {
        // The pack carries the nextn block itself (hy_v4_flash and the qwen35 -mtp files), so the context shares the
        // decoding model and its placement.  Nothing is copied between backends.
        model_ = llama_get_model(target_ctx);
    } else {
        // GPU target: the head runs on the CPU.  It keeps its own model (the nextn tensors must not join the GPU model,
        // whose MTP context is what fails on Vulkan); `devices` names the CPU device and its list is null-terminated.
        llama_model_params mp = llama_model_default_params();
        mp.load_mtp      = true;                  // a standalone head: create/load its nextn tensors
        mp.n_gpu_layers  = 0;
        mp.devices       = devices;
        mp.load_mode     = LLAMA_LOAD_MODE_MMAP;
        mp.check_tensors = false;
        model_           = llama_model_load_from_file(head_path.c_str(), mp);
        if (model_ == nullptr) {
            status_ = "cannot load the MTP head on the CPU";
            return false;
        }
        owns_model_ = true;
        // The CPU backend has no non-flash quantised attention path; the head's cache is small, so it stays at f16.
        type_k = GGML_TYPE_F16;
        type_v = GGML_TYPE_F16;
    }
    const int n_mtp = llama_model_n_layer_nextn(model_);
    if (n_mtp <= 0) {
        status_ = "the model carries no nextn layer";
        logf("[strata-vk] MTP: %s\n", status_.c_str());
        return false;
    }
    n_embd_ = llama_model_n_embd_out(model_);

    llama_context_params cp = llama_context_default_params();
    // The draft cache mirrors the target's positions only over the recent window.  Its size is the window, not the
    // target's context: a full-size cache would hold 8192 positions that are never read again after the window slides.
    cp.n_ctx           = (uint32_t) std::max(1, std::min(n_ctx, kDraftWindow));
    cp.n_batch         = (uint32_t) std::min(kPrimeWidth, (int) cp.n_ctx);
    cp.n_ubatch        = cp.n_batch;
    cp.n_seq_max       = 1;
    cp.n_threads       = threads > 0 ? threads : (int) std::thread::hardware_concurrency();
    cp.n_threads_batch = cp.n_threads;
    cp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
    // `embeddings` must stay false: it switches on the pooled-embedding output (llm_graph_context::build_pooling), and the
    // DECODER_MTP graph never fills `res->t_embd`, so the first decode asserts on "missing result_norm/result_embd". The
    // hidden state the head needs comes from `llama_set_embeddings_nextn` below, which is a different switch.
    cp.embeddings      = false;
    // The head reads its own hidden state back with llama_get_embeddings_nextn_ith, so the buffer has to be reserved when
    // the context is created - llama_set_embeddings_nextn after the fact flips the flag but the buffer is already sized.
    // Unmasked: `observe` needs every row's hidden state and asks for no logits at all, and a batch with no logits row
    // skips the LM head matmul entirely - which is 1.2 GB of weights on this model, i.e. ~12 ms per priming pass.
    cp.embeddings_nextn        = true;
    cp.embeddings_nextn_masked = false;
    cp.no_perf         = true;
    // The head decodes at most a few tokens per step, so the plain attention path costs little; Vulkan has no flash
    // kernel at all now (see KNOWN-ISSUES).  Keeping the head off flash also means a CPU target's head is not the one
    // place where a `--flash-attn on` choice would change the MTP text.
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // The target's own cache type, so a q4_0 run gets the same production non-flash map here instead of an f16 cache
    // twice as large as the layer it holds.  The engine resolves the request; an unsupported combination is refused by
    // llama.cpp and the engine runs without drafts.
    cp.type_k          = type_k;
    cp.type_v          = type_v;

    ctx_ = llama_init_from_model(const_cast<llama_model *>(model_), cp);
    if (ctx_ == nullptr) {
        status_ = "cannot create the MTP context";
        return false;
    }
    n_ctx_ = (int) llama_n_ctx(ctx_);
    kv_bytes_ = 0;
    for (ggml_backend_buffer_t b : llama_memory_get_buffers(llama_get_memory(ctx_))) {
        if (b != nullptr) {
            kv_bytes_ += ggml_backend_buffer_get_size(b);
        }
    }

    // The target must emit its hidden state, the head must consume it.  `masked` on the head matches the upstream
    // driver: the head only reads the rows it is given, never behind them.
    llama_set_embeddings_nextn(target_, true, false);
    llama_set_embeddings_nextn(ctx_, true, false);

    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    smpl_ = llama_sampler_chain_init(sp);
    // Greedy takes the global maximum, which is inside any top-k by construction: the top_k pass over the whole vocabulary
    // could not change a token, so it is not built.
    llama_sampler_chain_add(smpl_, llama_sampler_init_greedy());

    if (!batch_.init(ctx_)) {
        status_ = "out of memory for the MTP batch";
        // A partially built head must not stay "ready": the engine would try to draft with no batch.
        unload();
        status_ = "out of memory for the MTP batch";
        return false;
    }

    pending_h_.assign((size_t) n_embd_, 0.f);
    status_ = "ready";
    logf("[strata-vk] MTP: %d nextn layer(s), hidden %d, draft ctx %d of target %d, kv %s/%s %.1f MiB%s\n", n_mtp, n_embd_,
         n_ctx_, n_ctx, ggml_type_name(type_k), ggml_type_name(type_v), (double) kv_bytes_ / (1024.0 * 1024.0),
         head_path.empty() ? "" : ", separate CPU head");
    return true;
}

void Mtp::unload() {
    if (smpl_) { llama_sampler_free(smpl_); smpl_ = nullptr; }
    batch_.free();
    if (ctx_) { llama_free(ctx_); ctx_ = nullptr; }
    if (owns_model_ && model_ != nullptr) {
        llama_model_free(const_cast<llama_model *>(model_));
    }
    owns_model_ = false;
    model_ = nullptr;
    target_ = nullptr;
    pending_h_.clear();
    n_embd_ = 0;
    n_ctx_ = 0;
    primed_ = 0;
    carry_ = false;
    kv_bytes_ = 0;
    status_ = "off";
}

void Mtp::clear() {
    if (!ctx_) return;
    llama_memory_clear(llama_get_memory(ctx_), true);
    std::fill(pending_h_.begin(), pending_h_.end(), 0.f);
    primed_ = 0;
    carry_ = false;
}

void Mtp::trim_to(int pos) {
    if (!ctx_) return;
    if (pos <= 0) {
        clear();
        return;
    }
    if (pos < primed_) {
        // The target dropped the row the carried state came from.
        carry_ = false;
    }
    llama_memory_seq_rm(llama_get_memory(ctx_), 0, pos, -1);
    primed_ = std::min(primed_, pos);
}

bool Mtp::observe(const llama_token * toks, int n, int pos0) {
    if (!ctx_ || n <= 0 || pos0 < 0) return false;
    // A batch wider than the draft window can only contribute its tail, and that is the part the next draft reads.
    int h_off = 0;
    if (n > n_ctx_) {
        h_off = n - n_ctx_;
        toks += h_off;
        pos0 += h_off;
        n = n_ctx_;
    }

    // A shorter accepted prefix than the last draft leaves stale cells: drop everything from this position on.  Cells
    // before it stay, which is what lets a prompt window start at P - kDraftWindow without replaying the prompt.
    llama_memory_seq_rm(llama_get_memory(ctx_), 0, pos0, -1);
    // Make room for this decode before writing it: the cache holds kDraftWindow cells, so keeping the newest
    // kDraftWindow - n of them leaves exactly n free.  Trimming after the append would need a full ring to accept rows.
    const int drop_to = primed_ - (n_ctx_ - n);
    if (drop_to > 0) {
        llama_memory_seq_rm(llama_get_memory(ctx_), 0, 0, drop_to);
    }

    // The head at position p consumes the token at p and the *target's* hidden state at p-1.  The target's last decode
    // holds rows 0..n-1 for exactly these positions, so row k-1 pairs with token k; row 0 has no earlier row in this
    // decode and uses the hidden state carried from the previous one.  A window that skipped the prompt's earlier
    // chunks starts without that carry, and zeros are the honest state there (this is a proposal, not a decode).
    // One host read of the whole hidden-state buffer: llama_get_embeddings_nextn_ith synchronizes per token, and a
    // prompt chunk has one row per token.  The unmasked buffer is dense, row r = token r of the last decode.
    const float * h_rows = llama_get_embeddings_nextn(target_);
    if (h_rows == nullptr) return false;
    const bool contiguous = pos0 == primed_ && carry_;
    std::vector<float> zero_h;
    if (!contiguous && h_off == 0) {
        zero_h.assign((size_t) n_embd_, 0.f);
    }
    const int width = std::max(1, std::min(kPrimeWidth, n_ctx_));
    for (int base = 0; base < n; base += width) {
        const int take = std::min(width, n - base);
        batch_.clear();
        for (int i = 0; i < take; ++i) {
            const int k = base + i;
            const float * src = nullptr;
            if (k == 0) {
                if (contiguous) {
                    src = pending_h_.data();
                } else if (h_off > 0) {
                    // The row before the tail is in this decode, and it is the true p-1 state.
                    src = h_rows + (size_t) (h_off - 1) * (size_t) n_embd_;
                } else {
                    src = zero_h.data();
                }
            } else {
                src = h_rows + (size_t) (h_off + k - 1) * (size_t) n_embd_;
            }
            // A token plus the target's hidden state, no output flags: only the head's hidden row is wanted here.
            batch_.token_state(toks[k], pos0 + k, src, n_embd_);
        }
        if (batch_.decode() != 0) {
            logf("[strata-vk] MTP: the draft could not follow the target at position %d\n", pos0 + base);
            return false;
        }
    }

    // The next draft starts at pos0 + n and needs the *target's* hidden state at pos0 + n - 1, which is the last row of
    // this decode.  The draft's own row is not a substitute: the head was trained on the target's state.
    pending_h_.assign(h_rows + (size_t) (h_off + n - 1) * (size_t) n_embd_,
                      h_rows + (size_t) (h_off + n) * (size_t) n_embd_);
    primed_ = pos0 + n;
    carry_ = true;

    // Slide the window: cells older than the last kDraftWindow positions are never read again by the next draft.
    if (primed_ > n_ctx_) {
        const int drop_to = primed_ - n_ctx_;
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, 0, drop_to)) {
            // An attention-only draft cache can always cut; if it cannot, forget the window rather than let it grow.
            llama_memory_clear(llama_get_memory(ctx_), true);
            primed_ = 0;
            return false;
        }
    }
    return true;
}

std::vector<llama_token> Mtp::draft(llama_token last, int pos0, int n_max) {
    std::vector<llama_token> out;
    if (!ctx_ || n_max <= 0 || primed_ == 0 || !carry_ || pos0 != primed_) return out;
    n_max = std::min(n_max, std::max(1, n_ctx_ - 1));

    llama_memory_seq_rm(llama_get_memory(ctx_), 0, pos0, -1);   // drop the KV of a rejected draft
    // The draft's own rows also need cells: leave room for them by dropping the oldest part of the window first.
    const int drop_to = primed_ - (n_ctx_ - n_max);
    if (drop_to > 0) {
        llama_memory_seq_rm(llama_get_memory(ctx_), 0, 0, drop_to);
    }

    pending_h_.resize((size_t) n_embd_);
    std::vector<float> h = pending_h_;
    llama_token cur = last;
    for (int i = 0; i < n_max; ++i) {
        batch_.clear();
        batch_.logits(batch_.token_state(cur, pos0 + i, h.data(), n_embd_), true);
        if (batch_.decode() != 0) break;

        const llama_token id = llama_sampler_sample(smpl_, ctx_, 0);
        const float * hr = llama_get_embeddings_nextn_ith(ctx_, 0);
        if (hr == nullptr) break;
        out.push_back(id);
        h.assign(hr, hr + n_embd_);
        cur = id;
    }
    return out;
}

} // namespace strata
