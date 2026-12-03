// vk-mtp.h - Strata's MTP drafter: one trained nextn head, grafted into the target model at load, drafts the next
// token from that model's hidden state.
//
// The head consumes the target's hidden state at position p and the token at p+1, so its context is fed batches that
// carry *both* a token and an embedding row; the head context shares the target model and its placement.  That is the `LLAMA_CONTEXT_TYPE_MTP` context
// type and the `llama_set_embeddings_nextn` / `llama_get_embeddings_nextn_ith` pair from llama-ext.h.
//
// The head may come from the pack itself (a nextn block the loader creates in the target model) or from a separate
// nextn-only GGUF grafted at load.  In both cases the draft context runs on the target's own backend unless
// STRATA_VK_MTP_CPU_HEAD asks for the older separate CPU head, which needs an external head file.
//
// One generation step is:
//   draft()   propose up to n_max tokens, chaining the single head (each step's own hidden state feeds the next);
//   target    decode [token, draft...] in one pass, logits on every row;
//   observe() rebuild the draft's KV for the accepted rows and carry the target's hidden state;
//   the next draft starts from the token the target sampled after the accepted prefix.
// A draft token is only ever *proposed*: the target samples every row itself, so the accepted sequence is exactly the
// sequence the target would have produced without MTP.
#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include "vk-batch.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace strata {

// The head drafts, but the H15 acceptance is 0/15, 0/29 and 0/54 at k=1/2/4 and the stream diverges; a drafted token also
// costs a full-vocabulary LM matvec - the
// head is 1.7-2.2 GB - so MTP speculation still measures slower than plain decoding on both packs here
// (27B 5.8 against 7.0 tok/s, 35B-A3B 11.9 against 36.2, measured with a 67% and a 28% acceptance after the matvec
// pass got cheaper).  It is therefore opt-in rather than on by default, and the opt-in is an environment variable so
// that a stale `--mtp` in a saved run configuration cannot quietly make the app slower.
inline bool mtp_supported_by_build() {
    static const bool v = std::getenv("STRATA_VK_MTP") != nullptr;
    return v;
}

class Mtp {
public:
    ~Mtp() { unload(); }

    // `target_ctx` is the decoding context.  With an empty `head_path` the head is the nextn layer the pack carries
    // (the loader created it in that context's model); otherwise the head file is loaded as its own model on
    // `devices`, which is how a CPU head runs beside a GPU target (the hybrid case).  `type_k`/`type_v` are the
    // target's effective KV types; the shared head uses them, the separate CPU head keeps f16.
    bool load(llama_context * target_ctx, const std::string & head_path, int n_ctx, int threads,
              ggml_backend_dev_t * devices, ggml_type type_k = GGML_TYPE_F16, ggml_type type_v = GGML_TYPE_F16);
    void unload();

    bool ready() const { return ctx_ != nullptr; }
    const char * status() const { return status_.c_str(); }

    // The draft context's own window: min(target n_ctx, kDraftWindow).  The position it has observed up to, and the
    // bytes its KV cache actually committed (for the H3 ledger).
    int window() const { return n_ctx_; }
    int primed() const { return primed_; }
    size_t kv_bytes() const { return kv_bytes_; }
    llama_context * context() const { return ctx_; }

    // Forget the draft KV and the carried hidden state (a new conversation).
    void clear();

    // Mirror the target cache: drop every draft cell at `pos` and after.  Called when the target's own cache is
    // trimmed (prefix reuse, divergence, a picture cut), so the two caches cannot drift apart.
    void trim_to(int pos);

    // After a target decode: rebuild the draft's KV over [pos0, pos0+n) from that decode's hidden rows.  `pos0` may be
    // ahead of what the draft has seen (the prompt window skipped earlier chunks); the gap is allowed because a draft
    // is only a proposal.  Returns false when the target's hidden rows are not there.
    bool observe(const llama_token * toks, int n, int pos0);

    // Propose up to `n_max` tokens following `last`, which sits at `pos0`.
    std::vector<llama_token> draft(llama_token last, int pos0, int n_max);

private:
    const llama_model * model_ = nullptr;
    bool owns_model_ = false;
    llama_context * ctx_ = nullptr;
    llama_context * target_ = nullptr;
    llama_sampler * smpl_ = nullptr;
    Batch batch_;
    int n_embd_ = 0;
    int n_ctx_ = 0;
    size_t kv_bytes_ = 0;
    std::vector<float> pending_h_;   // the target's hidden state at the position before the next draft
    int primed_ = 0;                 // the last position the draft has observed, or 0 before the first
    // Whether `pending_h_` really is the target's state at `primed_ - 1`.  A trim that cuts below the observed
    // position invalidates the carry even though the cache still ends at `primed_`.
    bool carry_ = false;
    std::string status_ = "off";
};

} // namespace strata
