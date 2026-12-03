#include <deque>
#include "llama-model-loader.h"

#include <filesystem>
#include <sstream>

#include "ggml-alloc.h"
#include "../ggml/src/ggml-quants.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

// The block types keep their scales beside the codes (see ggml-quants.c)
extern "C" void ggml_hy4c_bind_scales(const char * name, const void * codes, size_t n_blocks, const float * scales, size_t nb_row, size_t blk_bytes);

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <future>
#include <regex>
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// The split numbering a file name carries ("<name>-00002-of-00004.gguf" -> idx 1, n_split 4), or false when the
// name is not a split name.  Some packs (Agention's Gyro-* releases) number the shards only in the name and do not
// repeat split.count in the first shard; without this the loader opens shard 0 alone and every tensor of the later
// shards is "not found".
static bool llama_split_from_name(const std::string & path, int & idx, int & n_split) {
    const size_t slash = path.find_last_of("/\\");
    const std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    static const std::string suffix = ".gguf";
    if (base.size() < suffix.size() + 12 || base.compare(base.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    const size_t of = base.rfind("-of-");
    if (of == std::string::npos) {
        return false;
    }
    const size_t dash = base.rfind('-', of - 1);
    if (dash == std::string::npos) {
        return false;
    }
    const std::string a = base.substr(dash + 1, of - dash - 1);
    const std::string b = base.substr(of + 4, base.size() - of - 4 - suffix.size());
    const auto digits = [](const std::string & s) {
        return !s.empty() && s.size() <= 9 && s.find_first_not_of("0123456789") == std::string::npos;
    };
    if (!digits(a) || !digits(b)) {
        return false;
    }
    const int i = std::atoi(a.c_str());
    const int n = std::atoi(b.c_str());
    if (i < 1 || n < 2 || i > n) {
        return false;
    }
    idx = i - 1;
    n_split = n;
    return true;
}

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                // A grafted nextn block appends one layer after the trunk, so per-layer arrays from the trunk are
                // one entry short.  The head GGUF carries the same key with the appended entry; take that tail.
                if (n == arr_info.length + 1 && has_mtp_head()) {
                    const int hid = gguf_find_key(mtp_metadata.get(), key.c_str());
                    if (hid >= 0 && gguf_get_kv_type(mtp_metadata.get(), hid) == GGUF_TYPE_ARRAY) {
                        const uint32_t hn = gguf_get_arr_n(mtp_metadata.get(), hid);
                        if (hn == n && get_arr(key, result, required)) {
                            struct GGUFMeta::ArrayInfo hinfo =
                                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(mtp_metadata.get(), hid);
                            if (hinfo.gt != arr_info.gt) {
                                throw std::runtime_error(format("key %s: head array type does not match the trunk", key.c_str()));
                            }
                            const void * hdata = gguf_get_arr_data(mtp_metadata.get(), hid);
                            size_t esz = 0;
                            switch (hinfo.gt) {
                                case GGUF_TYPE_BOOL:    esz = sizeof(int8_t);  break;
                                case GGUF_TYPE_UINT32:
                                case GGUF_TYPE_INT32:   esz = sizeof(int32_t); break;
                                case GGUF_TYPE_UINT64:  esz = sizeof(uint64_t); break;
                                case GGUF_TYPE_FLOAT32: esz = sizeof(float);   break;
                                default: break;
                            }
                            if (esz == 0 || esz > sizeof(T)) {
                                throw std::runtime_error(format("key %s: unsupported grafted array element size", key.c_str()));
                            }
                            std::memcpy(&result[n - 1], (const char *) hdata + (size_t) (n - 1) * esz, esz);
                            return true;
                        }
                    }
                }
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


extern "C" void ggml_hy4c_set_codebooks(const float * csq8, const float * csq4, const float * vq4_128, const float * vq4_64);

// Layout-B packs store their codebooks as key-values (ARRAY[f32], or ARRAY[i8] with integer levels).  Read them
// once per file and hand them to the quants layer; a pack without them keeps whatever the caller set.
static void bind_layout_b_codebooks(gguf_context * ctx) {
    const auto read = [](gguf_context * g, const char * key, std::vector<float> & out) {
        const int kid = gguf_find_key(g, key);
        if (kid < 0 || gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) {
            return false;
        }
        const auto at = gguf_get_arr_type(g, kid);
        const uint64_t n = gguf_get_arr_n(g, kid);
        if (at == GGUF_TYPE_FLOAT32) {
            const float * d = (const float *) gguf_get_arr_data(g, kid);
            out.assign(d, d + n);
            return true;
        }
        if (at == GGUF_TYPE_INT8) {
            const int8_t * d = (const int8_t *) gguf_get_arr_data(g, kid);
            out.assign(n, 0.0f);
            for (uint64_t j = 0; j < n; ++j) {
                out[j] = (float) d[j];
            }
            return true;
        }
        return false;
    };

    std::vector<float> c8, c4, v128, v64;
    if (!read(ctx, "prism.csq8.codebook",    c8))   { return; }
    if (!read(ctx, "prism.csq4.codebook",    c4))   { return; }
    if (!read(ctx, "prism.vq4_128.codebook", v128)) { return; }
    if (!read(ctx, "prism.vq4_64.codebook",  v64))  { return; }
    ggml_hy4c_set_codebooks(c8.data(), c4.data(), v128.data(), v64.data());
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        const std::string & mtp_path)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        // The CSQ/VQ block types decode through four codebooks the pack carries as key-values.  The engine used to
        // register them itself, which left every other reader of a layout-B pack (quantize, perplexity, imatrix)
        // decoding against a zero table.  Registering them here means any tool that goes through the loader sees
        // the pack's own tables.
        bind_layout_b_codebooks(metadata);

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // A companion pack carries strata.companion = true in its own header and is passed as an extra file after
        // the base; its tensors then replace the base pack's same-named ones, which is what lets a requantised dense
        // group be tried without rewriting the whole pack (port/docs/PERFORMANCE.md section 5.0.1).  The marker is
        // required rather than inferred from file order, so a duplicate inside the base pack is still an error.
        const int  companion_key = gguf_find_key(metadata, "strata.companion");
        const bool companion     = companion_key >= 0 && gguf_get_val_bool(metadata, companion_key);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            auto existing = weights_map.find(tensor_name);
            if (existing != weights_map.end()) {
                if (!companion) {
                    throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                }
                // a companion replaces the base pack's tensor, so the totals follow it
                n_elements -= ggml_nelements(existing->second.tensor);
                n_bytes    -= ggml_nbytes(existing->second.tensor);
                weights_map.erase(existing);
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0,
                                                                 metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        // Packs assembled outside gguf-split carry no split.count; the shard count is only in the file name. Without this
        // the loader opens shard 0 alone and every tensor of the other shards is "not found".
        bool split_by_name = false;
        // A hy_v4_flash pack is split for a different reason: 00001 is the whole backbone and 00002 is the Engram
        // table, which the runtime streams on its own.  The name-based split below would open the Engram file as a
        // shard of the same model and then fail on its missing split keys.
        bool hy4_pack = false;
        {
            const int kid = gguf_find_key(metadata, "general.architecture");
            if (kid >= 0 && gguf_get_kv_type(metadata, kid) == GGUF_TYPE_STRING) {
                hy4_pack = std::string(gguf_get_val_str(metadata, kid)) == "hy_v4_flash";
            }
        }
        if (n_split <= 1 && !hy4_pack) {
            int idx_name = -1;
            int n_name   = -1;
            if (llama_split_from_name(fname, idx_name, n_name)) {
                if (idx_name != 0) {
                    throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split",
                                                    idx_name, fname.c_str()));
                }
                n_split = (uint16_t) n_name;
                split_by_name = true;
                LLAMA_LOG_WARN("%s: split.count is missing from %s; its name says %d shards, loading them\n",
                               __func__, fname.c_str(), (int) n_split);
            }
        }

        if (n_split > 1) {
            uint16_t idx = 0;
            if (!split_by_name) {
                get_key(kv_split_no, idx);
            }
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        const bool ple_external = std::getenv("STRATA_PLE_FILE") != nullptr;
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr && ple_external) {
                    // A PLE-only shard may have been replaced by the external table named on the command line.  The
                    // graph gets the table from STRATA_PLE_FILE, so the backbone does not need this file.
                    LLAMA_LOG_INFO("%s: GGUF split %s is absent and STRATA_PLE_FILE is set; the PLE table comes from the sidecar\n",
                                   __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                if (f == nullptr && skip_shard_order_validation) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                if (f != nullptr) {
                    fclose(f);
                }
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                // A companion pack overrides any tensor it carries, not just the PLE table: it announces itself with
                // strata.companion = true in its own header, which is what distinguishes it from a shard
                // (port/docs/PERFORMANCE.md section 5.0.1).
                const int  companion_key = gguf_find_key(ctx_gguf.get(), "strata.companion");
                const bool companion     = companion_key >= 0 && gguf_get_val_bool(ctx_gguf.get(), companion_key);
                allow_override_tensor = companion || is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            // Such a pack does not repeat split.tensors.count either; the per-shard sets are still merged, so the total
            // just cannot be checked here.
            const bool have_declared = gguf_find_key(metadata, llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
            int declared_tensors = gguf_get_n_tensors(metadata);
            if (!have_declared) {
                // No total was declared, so there is nothing to compare against: the per-shard sets are still merged and
                // de-duplicated above, which is what actually decides the model's tensor list.
                LLAMA_LOG_WARN("%s: split.tensors.count is missing; the total tensor count is not checked\n", __func__);
            } else {
                get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
                if (declared_tensors != (int) weights_map.size()) {
                    if (n_split > 1 && !has_extras) {
                        throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                    }
                    LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
                }
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // A companion pack carries strata.companion = true in its own header and is passed as an extra file after
        // the base; its tensors then replace the base pack's same-named ones, which is what lets a requantised dense
        // group be tried without rewriting the whole pack (port/docs/PERFORMANCE.md section 5.0.1).  The marker is
        // required rather than inferred from file order, so a duplicate inside the base pack is still an error.
        const int  companion_key = gguf_find_key(metadata, "strata.companion");
        const bool companion     = companion_key >= 0 && gguf_get_val_bool(metadata, companion_key);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            auto existing = weights_map.find(tensor_name);
            if (existing != weights_map.end()) {
                if (!companion) {
                    throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                }
                // a companion replaces the base pack's tensor, so the totals follow it
                n_elements -= ggml_nelements(existing->second.tensor);
                n_bytes    -= ggml_nbytes(existing->second.tensor);
                weights_map.erase(existing);
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0,
                                                                 metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    // A nextn-only GGUF is merged here: its tensors join the model's tensor set, so the layer builder finds the
    // appended block exactly where the architecture expects it.  Names the trunk already provides (a pack ships its own
    // copies of output/token_embd in the head file) keep the trunk's tensor.
    // Only an architecture that builds an appended nextn block can use the head: grafting tensors no builder asks
    // for would fail the "wrong number of tensors" check at the end of loading.  The architectures this pin has an MTP
    // block for are the ones common/speculative.cpp drives; a pack for any other grammar is refused here instead.
    const bool mtp_block_supported = arch_name == "qwen35" || arch_name == "qwen35moe" ||
                                     arch_name == "gemma4" || arch_name == "step35" ||
                                     arch_name == "qwen4exp";
    if (!mtp_path.empty() && !mtp_block_supported) {
        LLAMA_LOG_INFO("%s: no appended MTP block for architecture '%s'; the head from %s is not used\n",
                __func__, arch_name.c_str(), mtp_path.c_str());
    } else if (!mtp_path.empty()) {
        struct ggml_context * mtp_ctx = NULL;
        struct gguf_init_params mtp_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &mtp_ctx,
        };

        mtp_metadata.reset(gguf_init_from_file(mtp_path.c_str(), mtp_params));
        if (mtp_metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load the MTP head from %s", __func__, mtp_path.c_str()));
        }

        files.emplace_back(new llama_file(mtp_path.c_str(), "rb", use_direct_io));
        contexts.emplace_back(mtp_ctx);

        int n_added   = 0;
        int n_skipped = 0;
        for (ggml_tensor * cur = ggml_get_first_tensor(mtp_ctx); cur; cur = ggml_get_next_tensor(mtp_ctx, cur)) {
            const std::string tensor_name = cur->name;
            if (weights_map.find(tensor_name) != weights_map.end()) {
                ++n_skipped;
                continue;
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), (uint16_t) (files.size() - 1),
                                                                 mtp_metadata.get(), cur));
            ++n_added;
        }

        LLAMA_LOG_INFO("%s: grafted %d MTP tensor(s) from %s (%d already provided by the model)\n",
                __func__, n_added, mtp_path.c_str(), n_skipped);
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;

    // STRATA_EXPERTS_Q8: replace some of the pack's tensors with a side-car GGUF's (port/docs/PERFORMANCE.md section 18).  Set
    // here rather than through llama_model_params so that the whole change stays inside the overlay: the tensor type has to be
    // known when create_tensor() runs, and the data offset has to point into a file init_mappings() will map.
    if (const char * sidecar = std::getenv("STRATA_EXPERTS_Q8")) {
        if (sidecar[0] != '\0') {
            apply_sidecar(sidecar);
        }
    }
    // STRATA_LATENT_PACK: a latent pack (Edge0 145B / 120B), whose weights live beside the skeleton.  Bound here for
    // the same reason as the side-car above: the tensor table has to know about them before create_tensor() runs.
    if (const char * pack = std::getenv("STRATA_LATENT_PACK")) {
        if (pack[0] != '\0') {
            apply_latent_pack(pack);
        }
    }
}

void llama_model_loader::apply_sidecar(const std::string & path) {
    ggml_context * sctx = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &sctx };
    gguf_context * sgguf = gguf_init_from_file(path.c_str(), gp);
    if (sgguf == nullptr || sctx == nullptr) {
        throw std::runtime_error(format("%s: cannot read the side-car %s", __func__, path.c_str()));
    }
    const int64_t n = gguf_get_n_tensors(sgguf);
    const size_t data_off = gguf_get_data_offset(sgguf);
    // the side-car is one more file: init_mappings() maps it like the pack's own, so a weight that points at it needs no new path
    files.emplace_back(new llama_file(path.c_str(), "rb", use_direct_io));
    const uint16_t idx = (uint16_t) (files.size() - 1);
    size_t used = 0;
    for (int64_t i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(sgguf, i);
        const auto * w = get_weight(name);
        if (w == nullptr) {
            LLAMA_LOG_WARN("%s: side-car tensor %s is not in the model; ignored\n", __func__, name);
            continue;
        }
        const ggml_type type = gguf_get_tensor_type(sgguf, i);
        auto & weight = const_cast<llama_tensor_weight &>(*w);
        weight.idx  = idx;
        weight.offs = data_off + gguf_get_tensor_offset(sgguf, i);
        sidecar_type.emplace(name, type);
        used++;
    }
    gguf_free(sgguf);
    ggml_free(sctx);
    LLAMA_LOG_INFO("%s: %zu tensors come from the side-car %s\n", __func__, used, path.c_str());
    if (used == 0) {
        throw std::runtime_error(format("%s: the side-car %s shares no tensor with the model", __func__, path.c_str()));
    }
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

namespace {

bool read_text(const std::string & path, std::string & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { return false; }
    char buf[8192];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { out.append(buf, n); }
    std::fclose(f);
    return true;
}

size_t file_size_of(const std::string & path, bool & ok) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    ok = !ec;
    return ok ? (size_t) sz : 0;
}

}  // namespace

void llama_model_loader::apply_latent_pack(const std::string & dir) {
    std::string manifest;
    if (!read_text(dir + "/native_experts.txt", manifest)) {
        throw std::runtime_error(format("%s: %s/native_experts.txt is missing", __func__, dir.c_str()));
    }

    struct entry { int64_t layer; int32_t gu; int32_t dn; int64_t off; int64_t blob; };
    std::vector<entry> rows;
    int64_t declared_embd = 0, declared_ff = 0;
    {
        std::istringstream in(manifest);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) { continue; }
            if (line[0] == '#') {
                // the header states the expert widths when the writer knew them
                const size_t e = line.find("expert_embd ");
                const size_t f = line.find("expert_ff ");
                if (e != std::string::npos) { declared_embd = std::strtoll(line.c_str() + e + 12, nullptr, 10); }
                if (f != std::string::npos)   { declared_ff   = std::strtoll(line.c_str() + f + 10, nullptr, 10); }
                continue;
            }
            std::istringstream ls(line);
            entry e{};
            if (!(ls >> e.layer >> e.gu >> e.dn >> e.off >> e.blob)) { continue; }
            rows.push_back(e);
        }
    }
    if (rows.empty()) {
        throw std::runtime_error(format("%s: %s/native_experts.txt lists no layers", __func__, dir.c_str()));
    }
    const int64_t n_layers = (int64_t) rows.size();
    const int32_t gu_type  = rows[0].gu;
    const int32_t dn_type  = rows[0].dn;

    bool ok = false;
    const size_t labels_size = file_size_of(dir + "/labels.bin", ok);
    if (!ok || labels_size == 0) {
        throw std::runtime_error(format("%s: %s/labels.bin is missing", __func__, dir.c_str()));
    }
    const int64_t n_expert = (int64_t) (labels_size / (4 * n_layers));

    // the D/U format decides the row size; the q8 file is the one the released packs ship
    bool du_ok = false;
    size_t du_size = file_size_of(dir + "/latent_dense_q8.bin", du_ok);
    int row_b = 34;
    std::string du_name = "latent_dense_q8.bin";
    if (!du_ok) {
        du_size = file_size_of(dir + "/latent_dense_q4.bin", du_ok);
        row_b = 18;
        du_name = "latent_dense_q4.bin";
    }
    if (!du_ok) {
        throw std::runtime_error(format("%s: %s has no latent_dense_q8.bin or latent_dense_q4.bin", __func__, dir.c_str()));
    }

    // the model width comes from the skeleton's own metadata, the latent width from the manifest header
    if (gguf_find_key(metadata, "qwen4exp.embedding_length") < 0) {
        throw std::runtime_error(format("%s: the skeleton does not state its embedding length", __func__));
    }
    const int64_t n_embd = gguf_get_val_u32(metadata, gguf_find_key(metadata, "qwen4exp.embedding_length"));
    int64_t latent = declared_embd;
    int64_t n_ff   = declared_ff;
    if (!latent || !n_ff) {
        throw std::runtime_error(format("%s: native_experts.txt does not state expert_embd / expert_ff", __func__));
    }

    // one layer holds groups*latent rows of n_embd plus groups*n_embd rows of latent, and both row sizes are
    // (values per 32) * row_b, so the group count follows from the file size and is checked for exactness
    const int64_t per_layer = (int64_t) (du_size / (size_t) n_layers);
    const int64_t groups_times = per_layer * 32 / (2 * latent * n_embd * row_b);
    if (groups_times <= 0 || groups_times * 2 * latent * n_embd * row_b / 32 != per_layer) {
        throw std::runtime_error(format("%s: %s is not a whole number of layers at width %lld, latent %lld",
                                        __func__, du_name.c_str(), (long long) n_embd, (long long) latent));
    }
    const int64_t groups = groups_times;

    const int64_t d_row = (n_embd / 32) * row_b;
    const int64_t u_row = (latent / 32) * row_b;
    const int64_t du_per_layer = groups * latent * d_row + groups * n_embd * u_row;

    // the three files join the table, exactly as the side-car does
    files.emplace_back(new llama_file((dir + "/experts.bin").c_str(), "rb", use_direct_io));
    const uint16_t idx_exp = (uint16_t) (files.size() - 1);
    files.emplace_back(new llama_file((dir + "/" + du_name).c_str(), "rb", use_direct_io));
    const uint16_t idx_du = (uint16_t) (files.size() - 1);
    files.emplace_back(new llama_file((dir + "/labels.bin").c_str(), "rb", use_direct_io));
    const uint16_t idx_lab = (uint16_t) (files.size() - 1);

    ggml_init_params ip = { (size_t) (ggml_tensor_overhead() * 8 * n_layers + 16 * 1024 * 1024), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        throw std::runtime_error(format("%s: cannot allocate the tensor metadata", __func__));
    }
    contexts.emplace_back(ctx);

    const ggml_type du_type = row_b == 34 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    for (const auto & r : rows) {
        const std::string prefix = "blk." + std::to_string(r.layer) + ".";

        ggml_tensor * d = ggml_new_tensor_2d(ctx, du_type, n_embd, latent * groups);
        ggml_set_name(d, (prefix + "latent_d.weight").c_str());
        weights_map.emplace(prefix + "latent_d.weight",
                            llama_tensor_weight(idx_du, (size_t) (r.layer * du_per_layer), d));

        ggml_tensor * u = ggml_new_tensor_3d(ctx, du_type, latent, n_embd, groups);
        ggml_set_name(u, (prefix + "latent_u.weight").c_str());
        weights_map.emplace(prefix + "latent_u.weight",
                            llama_tensor_weight(idx_du, (size_t) (r.layer * du_per_layer + groups * latent * d_row), u));

        ggml_tensor * lab = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert);
        ggml_set_name(lab, (prefix + "latent_labels").c_str());
        weights_map.emplace(prefix + "latent_labels",
                            llama_tensor_weight(idx_lab, (size_t) (r.layer * n_expert * 4), lab));

        // one byte view of the layer's experts, which is what the op addresses inside.  `STRATA_LATENT_HOT` asks for the
        // first N layers to be named differently so the engine can place them on the graphics device: the block only
        // runs on the device when its blob lives in a device-visible buffer, and a 40 GiB mapping cannot.
        const int hot_layers = [] {
            const char * v = std::getenv("STRATA_LATENT_HOT");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        const bool hot = r.layer < hot_layers;
        const std::string blob_name = prefix + (hot ? "experts_blob_hot" : "experts_blob");
        ggml_tensor * blob = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, r.blob * n_expert);
        ggml_set_name(blob, blob_name.c_str());
        weights_map.emplace(blob_name,
                            llama_tensor_weight(idx_exp, (size_t) (r.layer * r.blob * n_expert), blob));
    }

    // The manifest's type codes belong to the pack's own enum, not to this tree's: `11` is the pack's Q3_K (its blob
    // arithmetic is 110 bytes per 256 values) while this tree's GGML_TYPE_Q3_K is a different number.  Casting the code
    // straight into ggml_type would pick Q5_K and read every expert row with the wrong stride, so the mapping is explicit.
    auto pack_type = [](int32_t code) -> ggml_type {
        switch (code) {
            case 11: return GGML_TYPE_Q3_K;    // 110 bytes per 256 values
            case 20: return GGML_TYPE_IQ4_NL;  // 18 bytes per 32 values
            case 2:  return GGML_TYPE_Q4_0;
            case 6:  return GGML_TYPE_Q8_0;
            case 0:  return GGML_TYPE_F32;
            case 1:  return GGML_TYPE_F16;
            default:
                throw std::runtime_error(format("%s: the pack uses expert type code %d, which this build does not map",
                                                __func__, code));
        }
    };

    latent_pack     = true;
    latent_tensors  = (int64_t) rows.size() * 4;      // d, u, labels and the blob view, per layer
    latent_gu_type  = (int32_t) pack_type(gu_type);
    latent_dn_type  = (int32_t) pack_type(dn_type);
    latent_dim      = latent;
    latent_n_ff     = n_ff;
    latent_n_expert = n_expert;
    latent_blob     = rows[0].blob;

    LLAMA_LOG_WARN("%s: latent pack %s: %lld layers, latent %lld, n_ff %lld, %lld experts, blob %lld bytes,"
                   " %lld groups, D/U %s (%d of 32 bytes per row)\n",
                   __func__, dir.c_str(), (long long) n_layers, (long long) latent, (long long) n_ff,
                   (long long) n_expert, (long long) rows[0].blob, (long long) groups, du_name.c_str(), row_b);
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    // A row-split tensor is deliberately smaller than the model expects: the rows from `keep_rows` on were moved to a
    // `<name>_low` sibling by the companion (STRATA_VK_ROW_SPLIT).  Accept that only when the sibling is right there
    // and the two row counts add up exactly, so a truncated or foreign file still fails loudly.
    const bool split_enabled = std::getenv("STRATA_VK_ROW_SPLIT") != nullptr ||
                               std::getenv("STRATA_VK_EXPERT_SPLIT") != nullptr;
    if (!is_ok && !allow_reshape && split_enabled) {
        const struct ggml_tensor * lo = get_tensor_meta((name + "_low").c_str());
        // row split: same ne0/ne2/ne3, fewer rows, sibling holds the rest
        if (lo != NULL && ne.size() == 2 && cur->ne[2] == 1 && cur->ne[3] == 1 &&
            cur->ne[0] == ne[0] && cur->ne[1] < ne[1] && lo->ne[0] == ne[0] && lo->ne[1] == ne[1] - cur->ne[1]) {
            return cur;
        }
        // expert split: same ne0/ne1, fewer experts, sibling holds the rest
        if (lo != NULL && ne.size() == 3 && cur->ne[0] == ne[0] && cur->ne[1] == ne[1] &&
            cur->ne[2] < ne[2] && cur->ne[3] == 1 && lo->ne[0] == ne[0] && lo->ne[1] == ne[1] &&
            lo->ne[2] == ne[2] - cur->ne[2]) {
            return cur;
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                // The probe has to match the weight's rank: `ggml_get_rows` requires `a->ne[2] == b->ne[1]` and
                // `a->ne[3] == b->ne[2]`, so a one-dimensional index tensor is only right for a 2-D weight and asserts
                // for a 3-D one (a latent pack's U projection, [latent, n_embd, n_groups], is such a weight).
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 512, w->ne[2], w->ne[3]);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_ext(ctx, w, b, s, nullptr);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    if (mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }

    // do not lazy-read small tensors, it has significant overhead and is not worth it
    constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
    }

    return true;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            // a pack also *creates* tensors the file does not declare - the latent block's D/U, labels and blob views
            // are four per layer - and they land in this context for whichever buffer type they were placed in.  With
            // the file's count as the only budget, placing them on the device overflowed by a single tensor slot.
            max_n_tensors += 64 + hparams.n_layer()*8;
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // The codes-only types keep their f32 scale plane in a `<name>.scale` companion, which bind_weight_scales()
        // attaches to the tensor when its data is read.  The buffer-type probe below runs on this data-less copy before
        // that, so it cannot see the binding and would keep the weight on the CPU.  Tell the probe that the scale will
        // exist: the check is the one the binding makes, so a pack without the companion still fails the load instead of
        // being placed on a device it cannot run on.
        if (t_meta->type == GGML_TYPE_CSQ8 || t_meta->type == GGML_TYPE_CSQ4 ||
                t_meta->type == GGML_TYPE_VQ4_128 || t_meta->type == GGML_TYPE_VQ4_64) {
            if (gguf_find_tensor(metadata, (tn.str() + ".scale").c_str()) >= 0) {
                static ggml_hy4c_scale_info probe_scale = {};
                t_meta->extra = &probe_scale;
            }
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta->type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    tn.str().c_str(), ggml_type_name(t_meta->type), scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (is_lazy) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu);
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            buft ? ggml_backend_buft_name(buft) : "none");
                    break;
                }
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    // A side-car tensor has a different type from the pack's (trellis -> Q8_0), so the size check below cannot hold for it.
    if (const auto sc = sidecar_type.find(tn.str()); sc != sidecar_type.end()) {
        t_meta.type = sc->second;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
        GGML_ASSERT(cur->ne[0] == t_meta.ne[0] && cur->ne[1] == t_meta.ne[1] && cur->ne[2] == t_meta.ne[2]);
    } else
    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            if (!created.count(scale_name)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    // the Hy4 blocks are codes-only; every quantised weight also has a `<name>.scale` tensor the model never creates,
    // so those are not "missing" tensors and do not count towards the expectation
    int64_t n_scale = 0;
    for (const auto & it : weights_map) {
        const std::string & n = it.first;
        if (n.size() > 6 && n.compare(n.size() - 6, 6, ".scale") == 0) {
            n_scale++;
        }
    }
    const int64_t n_expected = (int64_t) n_tensors - n_scale;
    // a latent pack's tensors are not in the model file, so they are counted separately rather than inflating n_created
    const int64_t n_created_own = (int64_t) n_created - latent_tensors;
    if (n_created_own > n_expected) {
        throw std::runtime_error(format("%s: too many tensors created; expected %lld, got %lld", __func__,
                                        (long long) n_expected, (long long) n_created_own));
    }
    // n_created also counts the latent pack's D/U/labels/blob tensors; n_created_own is the comparison that matters.
    // A second raw-count check would reject every latent pack (skeleton 1079 + 48*4 pack tensors).
    if (n_created_own < n_expected && getenv("STRATA_HY4_TRACE") != nullptr) {
        // which names the model never asked for: the file's map minus the tensors that exist in the contexts
        std::set<std::string> created;
        for (const auto & c : ctx_map) {
            for (ggml_tensor * t = ggml_get_first_tensor(c.second.get()); t != nullptr; t = ggml_get_next_tensor(c.second.get(), t)) {
                created.insert(ggml_get_name(t));
            }
        }
        for (const auto & it : weights_map) {
            if (created.count(it.first) == 0) {
                LLAMA_LOG_WARN("%s: file tensor not created: %s\n", __func__, it.first.c_str());
            }
        }
    }

    if (n_created_own < n_expected) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %lld, got %lld", __func__,
                                            (long long) n_expected, (long long) n_created_own));
        }
        LLAMA_LOG_INFO("%s: partial load - used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

// Scale planes read out of a file that is not memory-mapped have to stay alive for as long as the model does; the
// tensors only carry a raw pointer.  One deque holds them for the process lifetime, which is what the device-side
// record (t->extra) and the CPU name registry both point into.
static std::deque<std::vector<float>> & hy4c_scale_planes() {
    static std::deque<std::vector<float>> planes;
    return planes;
}

// A backend DLL has its own copy of the quants globals, so the CPU-side name registry is invisible to it; hand the
// plane over through the backend registry instead.
static void hy4c_register_with_backends(const char * name, const float * scales, size_t n_blocks, size_t nb_row,
                                        size_t blk_bytes) {
    const size_t nd = ggml_backend_dev_count();
    for (size_t i = 0; i < nd; ++i) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
        if (reg == nullptr) {
            continue;
        }
        auto fn = (void (*)(const char *, const float *, size_t, size_t, size_t))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_hy4c_register_scale");
        if (fn != nullptr) {
            fn(name, scales, n_blocks, nb_row, blk_bytes);
        }
    }
}

void llama_model_loader::bind_weight_scales(ggml_tensor * t, const uint8_t * file_base) const {
    switch (t->type) {
        case GGML_TYPE_CSQ8:
        case GGML_TYPE_CSQ4:
        case GGML_TYPE_VQ4_128:
        case GGML_TYPE_VQ4_64:
            break;
        default:
            return;
    }
    const std::string sname = std::string(ggml_get_name(t)) + ".scale";
    const int sid = gguf_find_tensor(metadata, sname.c_str());
    if (sid < 0) {
        throw std::runtime_error(format("%s: codes-only tensor '%s' has no scale tensor", __func__, ggml_get_name(t)));
    }
    const size_t s_offs = gguf_get_data_offset(metadata) + gguf_get_tensor_offset(metadata, sid);
    const size_t n_blocks_s = (size_t) (ggml_nelements(t) / ggml_blck_size(t->type));
    const float * scales_ptr = nullptr;
    if (file_base != nullptr) {
        scales_ptr = (const float *) (file_base + s_offs);
    } else if (!files.empty()) {
        // no mapping: the plane is a few hundred kilobytes at most, so a heap copy is cheaper than a mapping per tensor
        std::vector<float> plane(n_blocks_s);
        const auto & file = files.at(0);
        file->seek(s_offs, SEEK_SET);
        file->read_raw(plane.data(), plane.size() * sizeof(float));
        hy4c_scale_planes().push_back(std::move(plane));
        scales_ptr = hy4c_scale_planes().back().data();
    }
    if (scales_ptr == nullptr) {
        return;
    }
    const size_t n_blocks = (size_t) (ggml_nelements(t) / ggml_blck_size(t->type));
    const size_t nb_row = (size_t) (t->ne[0] / ggml_blck_size(t->type));
    const size_t blk_bytes = ggml_type_size(t->type);
    // The registry matches a row pointer, and that is unique only in host memory: a tensor in a device buffer has the
    // offset inside the buffer in `data`, so two tensors of different buffers can carry the same value.  Registering
    // such a tensor would bind unrelated rows to its scale plane.  Device tensors use the record below instead.
    // The name record is what a device backend can use: it has no host row pointer of its own, so the pointer-keyed
    // registry never matches there.  Registering by name for every tensor (host or device) is what lets a Vulkan
    // reader other than the engine - perplexity, imatrix, quantize - resolve the scale plane.
    ggml_hy4c_bind_scales(ggml_get_name(t), t->data, n_blocks, scales_ptr, nb_row, blk_bytes);
    hy4c_register_with_backends(ggml_get_name(t), scales_ptr, n_blocks, nb_row, blk_bytes);
    // The Vulkan backend is a separate DLL with its own copy of the ggml-quants globals, so the tensor carries the
    // scale plane itself.  One record per quantised tensor is a few hundred bytes over a whole pack.
    t->extra = new ggml_hy4c_scale_info{ scales_ptr, n_blocks, nb_row, blk_bytes };
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // host buffers owned by a non-CPU device (imported host memory): filled from the file, not from the mapping
    size_t n_direct_host = 0;
    size_t direct_host_bytes = 0;

    // STRATA_VK_MAP_TRACE: one line per mapped tensor saying whether the mapping itself is its storage or a copy
    const bool map_trace = std::getenv("STRATA_VK_MAP_TRACE") != nullptr;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    // allocated from the CPU buffer type, which uses vm_allocate on Apple platforms, so freeing it returns its pages to the OS right away
    ggml_backend_buffer_ptr read_buf;
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping = use_mmap || lazy.has(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            // Imported host weights live in a host buffer the mapping does not alias.  Read the file into that buffer
            // instead of copying the mapped view, so it is the only host copy and the mapped pages are never touched.
            // The loader cannot name the import type, so it recognises the shape: host memory owned by a non-CPU device.
            ggml_backend_buffer_type_t cur_buft = cur->buffer != nullptr ? ggml_backend_buffer_get_type(cur->buffer) : nullptr;
            ggml_backend_dev_t cur_dev = cur_buft != nullptr ? ggml_backend_buft_get_device(cur_buft) : nullptr;
            const bool direct_host = cur->buffer != nullptr && cur->buffer != buf_mmap && cur->data != nullptr && !lazy.has(cur) &&
                    ggml_backend_buffer_is_host(cur->buffer) && cur_dev != nullptr &&
                    ggml_backend_dev_type(cur_dev) != GGML_BACKEND_DEVICE_TYPE_CPU;

            if (direct_host) {
                const auto & file = files.at(weight->idx);
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                if (check_tensors && !ggml_validate_row_data(cur->type, cur->data, n_size)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                }
                n_direct_host++;
                direct_host_bytes += n_size;
                if (std::getenv("STRATA_VK_HOST_IMPORT_TRACE") != nullptr) {
                    fprintf(stderr, "[host-import] loader: read %s (%.1f MiB) from the file into %s, not through the mapping\n",
                            ggml_get_name(cur), n_size / 1024.0 / 1024.0, ggml_backend_buft_name(cur_buft));
                    fflush(stderr);
                }
            } else {
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                    }));
                }

                GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
                if (buf_mmap && cur->data == nullptr) {
                    ggml_backend_tensor_alloc(buf_mmap, cur, data);

                    // the buffer wraps the mapped range, so the tensor's storage is the mapping: this is the zero-copy
                    // path a CPU-buft weight takes, not an upload
                    if (ggml_backend_buffer_is_host(buf_mmap)) {
                        n_mapped_kept++;
                        mapped_kept_bytes += n_size;
                        if (map_trace) {
                            fprintf(stderr, "[mmap] %s (%.1f MiB) keeps the mapped pages (%s, file offset %zu)\n",
                                    ggml_get_name(cur), n_size / 1024.0 / 1024.0,
                                    ggml_backend_buft_name(ggml_backend_buffer_get_type(buf_mmap)), weight->offs);
                            fflush(stderr);
                        }
                    }

                    // locking a lazy tensor would fault all of it in, which is what lazy avoids
                    if (lmlocks && !lazy.has(cur)) {
                        const auto & lmlock = lmlocks->at(weight->idx);
                        lmlock->grow_to(weight->offs + n_size);
                    }

                    auto & mmap_used = mmaps_used[weight->idx];
                    mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                    mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
                } else {
                    // a host destination that is not the mapping holds a second copy of the weight in anonymous memory
                    if (cur->buffer != nullptr && ggml_backend_buffer_is_host(cur->buffer)) {
                        n_copied_cpu++;
                        copied_cpu_bytes += n_size;
                        if (map_trace) {
                            fprintf(stderr, "[mmap] copy %s (%.1f MiB) into %s instead of keeping the mapping\n",
                                    ggml_get_name(cur), n_size / 1024.0 / 1024.0,
                                    ggml_backend_buft_name(ggml_backend_buffer_get_type(cur->buffer)));
                            fflush(stderr);
                        }
                    }
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                }
            }

            bind_weight_scales(cur, (const uint8_t *) mapping->addr());
        } else {
            const auto & file = files.at(weight->idx);

            // Bind before the destination matters: a device tensor never reaches the host branch below, and its
            // scale plane is the one the Vulkan kernels resolve through t->extra.
            bind_weight_scales(cur, nullptr);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                // Same single copy as the mapped path: a host buffer owned by a non-CPU device is the destination, so
                // no byte goes through a mapping.  Without mmap there is no mapping to avoid; the trace still counts it.
                ggml_backend_buffer_type_t cur_buft = ggml_backend_buffer_get_type(cur->buffer);
                ggml_backend_dev_t cur_dev = cur_buft != nullptr ? ggml_backend_buft_get_device(cur_buft) : nullptr;
                if (cur->data != nullptr && cur_dev != nullptr &&
                        ggml_backend_dev_type(cur_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    n_direct_host++;
                    direct_host_bytes += n_size;
                    if (std::getenv("STRATA_VK_HOST_IMPORT_TRACE") != nullptr) {
                        fprintf(stderr, "[host-import] loader: read %s (%.1f MiB) from the file into %s, not through a "
                                "mapping\n", ggml_get_name(cur), n_size / 1024.0 / 1024.0, ggml_backend_buft_name(cur_buft));
                        fflush(stderr);
                    }
                }
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    const size_t read_buf_size = read_buf ? ggml_backend_buffer_get_size(read_buf.get()) : 0;
                    if (!read_buf || read_buf_size < buf_size || read_buf_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        read_buf.reset();
                        read_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
                        if (!read_buf) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(read_buf.get()), align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    if (n_direct_host > 0 && std::getenv("STRATA_VK_HOST_IMPORT_TRACE") != nullptr) {
        fprintf(stderr, "[host-import] loader: %zu tensor(s), %.1f MiB read from the file into imported host buffers; "
                "no byte of them went through a mapping\n", n_direct_host, direct_host_bytes / 1024.0 / 1024.0);
        fflush(stderr);
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}


