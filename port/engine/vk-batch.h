#pragma once

// One decode's worth of rows, built through llama.cpp's `llama_batch_ext` API.
//
// The engine used to fill a `llama_batch` struct field by field at every call site (token, position, sequence, output
// flags), which upstream deprecated in favour of this builder.  The class keeps that knowledge in one place: rows are
// appended with their position and sequence, output flags are set per row, and `decode()` hands the batch to
// `llama_process`.  `llama_get_logits_ith()` still indexes rows in the order they were added.

#include "llama.h"

#include <cstddef>

namespace strata {

class Batch {
public:
    Batch() = default;
    Batch(const Batch &) = delete;
    Batch & operator=(const Batch &) = delete;
    ~Batch() { free(); }

    bool init(llama_context * ctx) {
        free();
        ctx_ = ctx;
        ext_ = llama_batch_ext_init(ctx);
        // An M-RoPE model (rope type MROPE or IMROPE) needs four positions for an embedding row, in [t,y,x,z]
        // order; every other model needs one.  `llama_batch_ext_set_pos` copies exactly what the model asks for, so
        // the caller has to supply that many and no fewer.
        const llama_model * model = ctx != nullptr ? llama_get_model(ctx) : nullptr;
        const llama_rope_type rope = model != nullptr ? llama_model_rope_type(model) : LLAMA_ROPE_TYPE_NONE;
        n_pos_per_embd_ = (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) ? GGML_MROPE_SECTIONS : 1;
        return ext_ != nullptr;
    }

    void free() {
        if (ext_ != nullptr) {
            llama_batch_ext_free(ext_);
            ext_ = nullptr;
        }
        ctx_ = nullptr;
    }

    bool ready() const { return ext_ != nullptr; }
    void clear() { if (ext_ != nullptr) llama_batch_ext_clear(ext_); }

    // Positions one embedding row needs: 4 for an M-RoPE model, 1 otherwise.
    int n_pos_per_embd() const { return n_pos_per_embd_; }

    // Append one token at `pos` for `seq`; -1 when the batch is full.
    int token(llama_token id, llama_pos pos, llama_seq_id seq = 0) {
        if (ext_ == nullptr) return -1;
        const int idx = llama_batch_ext_add_token(ext_, seq, id);
        if (idx >= 0) llama_batch_ext_set_pos(ext_, idx, &pos);
        return idx;
    }

    // Append one embedding row instead of a token (a picture's rows); -1 when the batch is full, the row is wrong, or
    // `n_pos` is smaller than the model needs.  `pos` holds `n_pos` values: [t,y,x,z] for an M-RoPE model, one value for
    // a text-only one.  The values are copied into the batch, so `pos` may be a stack array.
    int embd(const float * row, int n_embd, const llama_pos * pos, int n_pos, llama_seq_id seq = 0) {
        if (ext_ == nullptr || pos == nullptr || n_pos < n_pos_per_embd_) return -1;
        const int idx = llama_batch_ext_add_embd(ext_, seq, llama_embd{row, 1, (size_t) n_embd});
        if (idx >= 0) llama_batch_ext_set_pos(ext_, idx, pos);
        return idx;
    }

    // A token plus the state row carried into it (the MTP head reads the target model's hidden state at that
    // position).  The context takes state embeddings only when it was set up for them (`llama_set_embeddings_nextn`).
    int token_state(llama_token id, llama_pos pos, const float * state, int n_state, llama_seq_id seq = 0) {
        const int idx = token(id, pos, seq);
        if (idx >= 0 && state != nullptr) {
            llama_batch_ext_set_embd_state(ext_, idx, llama_embd{state, 1, (size_t) n_state});
        }
        return idx;
    }

    // The row's output flags: logits (which also produce the output embedding for this tree's models).
    void logits(int idx, bool on) {
        if (ext_ != nullptr && idx >= 0) llama_batch_ext_set_output_logits(ext_, idx, on);
    }

    int decode() {
        if (ext_ == nullptr || ctx_ == nullptr) return -1;
        return llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, ext_);
    }

private:
    llama_context * ctx_ = nullptr;
    llama_batch_ext * ext_ = nullptr;
    int n_pos_per_embd_ = 1;
};

}  // namespace strata
