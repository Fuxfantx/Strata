#pragma once

#include "ggml.h" // for ggml_log_level

#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_ATTRIBUTE_FORMAT(...)
#endif

//
// logging
//

LLAMA_ATTRIBUTE_FORMAT(2, 3)
void llama_log_internal        (ggml_log_level level, const char * format, ...);
void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data);

#define LLAMA_LOG(...)       llama_log_internal(GGML_LOG_LEVEL_NONE , __VA_ARGS__)
#define LLAMA_LOG_INFO(...)  llama_log_internal(GGML_LOG_LEVEL_INFO , __VA_ARGS__)
#define LLAMA_LOG_WARN(...)  llama_log_internal(GGML_LOG_LEVEL_WARN , __VA_ARGS__)
#define LLAMA_LOG_ERROR(...) llama_log_internal(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LLAMA_LOG_DEBUG(...) llama_log_internal(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LLAMA_LOG_CONT(...)  llama_log_internal(GGML_LOG_LEVEL_CONT , __VA_ARGS__)

//
// helpers
//

template <typename T>
struct no_init {
    T value;
    no_init() = default;
};

template <typename dst_t, typename src_t>
static inline dst_t llama_cast(src_t v) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        return v;
    } else if constexpr (std::is_same_v<src_t, ggml_fp16_t> && std::is_same_v<dst_t, float>) {
        return ggml_fp16_to_fp32(v);
    } else if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, ggml_fp16_t>) {
        return ggml_fp32_to_fp16(v);
    } else {
        static_assert(std::is_same_v<dst_t, void>, "unsupported type combination");
    }
}

static inline ggml_tensor * llama_mul_mat_hadamard(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d(ctx, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// STRATA_VK_KV_NONFLASH_Q4=1: a quantised KV cache without flash attention.  The tiled attention op reads the cache a
// block at a time; the dense non-flash chain cannot consume it (its PV matmul reduces along the axis V is quantised on,
// so it would need a dequantised copy of the whole cache).  Off unless the environment asks for it.
static inline bool llama_kv_nonflash_q4() {
    static const bool on = [] {
        const char * e = std::getenv("STRATA_VK_KV_NONFLASH_Q4");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// the cache types the tiled op dequantises a block at a time
static inline bool llama_kv_type_block_quant(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0;
}

// the switch applies to a block-quantised cache on each side; the pack's caches can be K-only, in which case the V type
// is only a declaration (no V tensor is created and the attention V is read from the K row)
static inline bool llama_kv_nonflash_q4(ggml_type type_k, ggml_type type_v) {
    return llama_kv_nonflash_q4() && llama_kv_type_block_quant(type_k) && llama_kv_type_block_quant(type_v);
}

static inline ggml_type llama_kv_type_from_name(const char * name) {
    if (name == nullptr) return GGML_TYPE_COUNT;
    if (std::strcmp(name, "f16")  == 0) return GGML_TYPE_F16;
    if (std::strcmp(name, "q4_0") == 0) return GGML_TYPE_Q4_0;
    if (std::strcmp(name, "q5_0") == 0) return GGML_TYPE_Q5_0;
    if (std::strcmp(name, "q5_1") == 0) return GGML_TYPE_Q5_1;
    if (std::strcmp(name, "q8_0") == 0) return GGML_TYPE_Q8_0;
    return GGML_TYPE_COUNT;
}

// STRATA_VK_KV_MIX="mla:q8_0,lid:q4_0,swa:q5_1": per-cache precision for the mixed-cache matrix.  The DSA cache holds
// the MLA rows, the indexer cache holds the pool keys and the SWA cache holds the sliding-window layers; each falls back
// to the context's type when it is not named.  Experiments only; the engine maps the same switch through its own gate.
static inline ggml_type llama_kv_type_override(const char * role, ggml_type fallback) {
    const char * e = std::getenv("STRATA_VK_KV_MIX");
    if (e == nullptr || e[0] == '\0') return fallback;
    const size_t role_len = std::strlen(role);
    const char * p = e;
    while (*p != '\0') {
        const char * end = std::strchr(p, ',');
        const size_t len = end != nullptr ? (size_t) (end - p) : std::strlen(p);
        if (len > role_len + 1 && std::strncmp(p, role, role_len) == 0 && p[role_len] == ':') {
            const std::string name(p + role_len + 1, len - role_len - 1);
            const ggml_type t = llama_kv_type_from_name(name.c_str());
            if (t != GGML_TYPE_COUNT) return t;
        }
        if (end == nullptr) break;
        p = end + 1;
    }
    return fallback;
}

// Prefetch the host pages needed to gather these rows.
void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows);

struct time_meas {
    time_meas(int64_t & t_acc, bool disable = false);
    ~time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

template <typename T>
struct buffer_view {
    T * data;
    size_t size = 0;

    bool has_data() const {
        return data && size > 0;
    }
};

void replace_all(std::string & s, const std::string & search, const std::string & replace);

// TODO: rename to llama_format ?
LLAMA_ATTRIBUTE_FORMAT(1, 2)
std::string format(const char * fmt, ...);

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne);
std::string llama_format_tensor_shape(const struct ggml_tensor * t);

// arrays are rendered only until the result is longer than max_len
std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len = SIZE_MAX);
