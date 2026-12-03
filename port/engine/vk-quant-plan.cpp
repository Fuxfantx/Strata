// vk-quant-plan.cpp - parse, resolve and record the opt-in quant plan (see vk-quant-plan.h).
//
// The plan is deliberately small: a list of name regexes with an effective type/format each, plus a per-layer expert
// remap.  It is resolved against the model header here, before the load, because the decisions it makes - the
// companion's tensor list, the codebook the process installs, the tier tables - have to exist before llama.cpp
// allocates a buffer or builds a graph.
#include "vk-quant-plan.h"

#include "gguf.h"
#include "vk-common.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <utility>

namespace strata {

namespace {

// ---------------------------------------------------------------------------------------------------------------
// A JSON subset: objects, arrays, strings, numbers, true/false/null.  The plan has no need for a general library,
// and keeping the parser here means the engine has no new dependency for one optional file.

struct Json {
    enum Kind : std::uint8_t { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool        b = false;
    double      num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json * get(const char * key) const {
        for (const auto & kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    bool is_num()  const { return kind == NUM; }
    bool is_str()  const { return kind == STR; }
    bool is_arr()  const { return kind == ARR; }
    bool is_obj()  const { return kind == OBJ; }
};

struct JsonParser {
    const std::string & s;
    size_t i = 0;
    std::string err;

    explicit JsonParser(const std::string & text) : s(text) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool fail(const char * what) {
        if (err.empty()) {
            err = std::string(what) + " at byte " + std::to_string(i);
        }
        return false;
    }
    bool lit(const char * word) {
        const size_t n = std::strlen(word);
        if (s.compare(i, n, word) != 0) return false;
        i += n;
        return true;
    }
    static void append_utf8(std::string & out, unsigned cp) {
        if (cp <= 0x7f) {
            out.push_back((char) cp);
        } else if (cp <= 0x7ff) {
            out.push_back((char) (0xc0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3f)));
        } else if (cp <= 0xffff) {
            out.push_back((char) (0xe0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char) (0x80 | (cp & 0x3f)));
        } else {
            out.push_back((char) (0xf0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3f)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char) (0x80 | (cp & 0x3f)));
        }
    }
    bool parse_string(std::string & out) {
        if (i >= s.size() || s[i] != '"') return fail("expected a string");
        ++i;
        while (i < s.size()) {
            const unsigned char c = (unsigned char) s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return fail("truncated escape");
                const char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > s.size()) return fail("truncated \\u escape");
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[i++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                            else return fail("bad \\u digit");
                        }
                        append_utf8(out, cp);
                    } break;
                    default: return fail("unknown escape");
                }
            } else {
                out.push_back((char) c);
            }
        }
        return fail("unterminated string");
    }
    bool parse_number(Json & out) {
        const size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i < s.size() && s[i] == '.') { ++i; while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i == start) return fail("expected a number");
        errno = 0;
        char * end = nullptr;
        const std::string text = s.substr(start, i - start);
        out.kind = Json::NUM;
        out.num  = std::strtod(text.c_str(), &end);
        if (end == text.c_str() || errno == ERANGE) return fail("bad number");
        return true;
    }
    bool parse_value(Json & out) {
        ws();
        if (i >= s.size()) return fail("unexpected end of file");
        const char c = s[i];
        if (c == '{') {
            ++i; out.kind = Json::OBJ; ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                Json v;
                if (!parse_value(v)) return false;
                out.obj.emplace_back(std::move(key), std::move(v));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i; out.kind = Json::ARR; ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (true) {
                Json v;
                if (!parse_value(v)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { out.kind = Json::STR; return parse_string(out.str); }
        if (c == 't') { if (!lit("true"))  return fail("bad literal"); out.kind = Json::BOOL; out.b = true;  return true; }
        if (c == 'f') { if (!lit("false")) return fail("bad literal"); out.kind = Json::BOOL; out.b = false; return true; }
        if (c == 'n') { if (!lit("null"))  return fail("bad literal"); out.kind = Json::NUL; return true; }
        return parse_number(out);
    }
    bool parse(Json & out) {
        if (!parse_value(out)) return false;
        ws();
        if (i != s.size()) return fail("trailing text after the document");
        return true;
    }
};

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    if (out.size() >= 3 && (unsigned char) out[0] == 0xef && (unsigned char) out[1] == 0xbb &&
        (unsigned char) out[2] == 0xbf) {
        out.erase(0, 3);   // a BOM from a Windows editor is not a parse error
    }
    return true;
}

std::string lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

// The type a rule name stands for.  `keep` (and the empty string) leaves the pack's type in place.  A hy4c type can
// be named to keep it explicitly; a *different* hy4c type has no encoder in the loader and is refused later.
bool parse_rule_type(const std::string & name, ggml_type & out, bool & is_keep, std::string & err) {
    const std::string n = lower(name);
    is_keep = false;
    if (n.empty() || n == "keep" || n == "pack" || n == "current") { is_keep = true; return true; }
    if (n == "f16" || n == "fp16")  { out = GGML_TYPE_F16;  return true; }
    if (n == "f32" || n == "fp32")  { out = GGML_TYPE_F32;  return true; }
    if (n == "q8_0" || n == "q8")   { out = GGML_TYPE_Q8_0; return true; }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (n == lower(ggml_type_name((ggml_type) t))) { out = (ggml_type) t; return true; }
    }
    err = "unknown type '" + name + "' (accepted: keep, f16, q8_0, f32, or a type name the pack already uses)";
    return false;
}

bool is_hy4c(ggml_type t) {
    return t == GGML_TYPE_CSQ8 || t == GGML_TYPE_CSQ4 || t == GGML_TYPE_VQ4_128 || t == GGML_TYPE_VQ4_64;
}

bool is_csq(ggml_type t) {
    return t == GGML_TYPE_CSQ8 || t == GGML_TYPE_CSQ4;
}

const char * csq_name(ggml_type t) {
    return t == GGML_TYPE_CSQ8 ? "csq8" : "csq4";
}

bool read_f32_array(gguf_context * g, const char * key, std::vector<float> & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_FLOAT32) {
        return false;
    }
    const size_t n = gguf_get_arr_n(g, id);
    const float * p = (const float *) gguf_get_arr_data(g, id);
    out.assign(p, p + n);
    return true;
}

// The 5.5 loader invariant for an int8-level codebook: integral, inside [-127, 127], gcd folded into the block scale.
bool int8_codebook(const std::vector<float> & c, std::string & why) {
    if (c.size() != 4 && c.size() != 8) {
        why = "expected 4 (csq4) or 8 (csq8) levels, found " + std::to_string(c.size());
        return false;
    }
    int g = 0;
    for (const float v : c) {
        if (!std::isfinite(v) || v != std::floor(v)) {
            why = "level " + std::to_string(v) + " is not integral";
            return false;
        }
        if (v < -127.0f || v > 127.0f) {
            why = "level " + std::to_string(v) + " is outside [-127, 127]";
            return false;
        }
        g = (int) std::gcd(g, std::abs((int) v));
    }
    if (g != 1) {
        why = "the levels' gcd is " + std::to_string(g) + ", not 1 (fold it into the block scale)";
        return false;
    }
    return true;
}

std::string json_type_error(const std::string & key, const char * want) {
    return "'" + key + "' must be " + want;
}

bool json_int_array(const Json & v, std::vector<int32_t> & out, std::string & err) {
    if (!v.is_arr()) { err = "expected an array of integers"; return false; }
    out.clear();
    for (const Json & e : v.arr) {
        if (!e.is_num() || e.num != std::floor(e.num) || e.num < -2147483648.0 || e.num > 2147483647.0) {
            err = "expected an array of 32-bit integers";
            return false;
        }
        out.push_back((int32_t) e.num);
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Parsing

bool load_quant_plan(const std::string & path, QuantPlan & out, std::string & err) {
    std::string text;
    if (!read_file(path, text)) {
        err = "cannot read " + path;
        return false;
    }
    Json root;
    JsonParser jp(text);
    if (!jp.parse(root)) {
        err = path + ": " + jp.err;
        return false;
    }
    // Accept the three shapes an expert-order file is written in: the full plan object, a bare `experts` array (what
    // --expert-order names), or a single expert entry with `layer` and `mode`.
    Json doc;
    if (root.is_arr()) {
        doc.kind = Json::OBJ;
        doc.obj.emplace_back("experts", std::move(root));
    } else if (root.is_obj() && root.get("layer") != nullptr && root.get("mode") != nullptr &&
               doc.get("experts") == nullptr && doc.get("rules") == nullptr) {
        Json one;
        one.kind = Json::ARR;
        one.arr.push_back(std::move(root));
        doc.kind = Json::OBJ;
        doc.obj.emplace_back("experts", std::move(one));
    } else {
        doc = std::move(root);
    }
    if (!doc.is_obj()) { err = path + ": the document is not a JSON object"; return false; }

    out = QuantPlan{};
    out.source = path;
    out.text = text;

    if (const Json * v = doc.get("version")) {
        if (!v->is_num() || v->num != std::floor(v->num)) { err = path + ": " + json_type_error("version", "an integer"); return false; }
        out.version = (int) v->num;
        if (out.version != 1) { err = path + ": unsupported version " + std::to_string(out.version) + " (this engine reads version 1)"; return false; }
    }
    if (const Json * v = doc.get("description")) {
        if (!v->is_str()) { err = path + ": " + json_type_error("description", "a string"); return false; }
        out.description = v->str;
    }
    const auto read_common = [&](const Json * v, std::string & dst, const char * key) -> bool {
        if (v == nullptr) return true;
        if (!v->is_str()) { err = path + ": " + json_type_error(key, "a string"); return false; }
        dst = lower(v->str);
        return true;
    };
    if (!read_common(doc.get("codebook"), out.codebook, "codebook")) return false;
    if (!read_common(doc.get("layout"),   out.layout,   "layout"))   return false;
    if (!read_common(doc.get("scale"),    out.scale,    "scale"))    return false;

    // `affine` at the top level: [a, s] for both CSQ types, or {"csq4": [a, s], "csq8": [a, s]}.  The line is a
    // per-type decision because the kernel keeps one codebook per type.
    if (const Json * v = doc.get("affine")) {
        if (v->is_arr()) {
            if (v->arr.size() != 2 || !v->arr[0].is_num() || !v->arr[1].is_num()) {
                err = path + ": 'affine' as an array is [a, s]";
                return false;
            }
            out.affine["csq4"] = { v->arr[0].num, v->arr[1].num };
            out.affine["csq8"] = { v->arr[0].num, v->arr[1].num };
        } else if (v->is_obj()) {
            for (const char * type : { "csq4", "csq8" }) {
                const Json * pair = v->get(type);
                if (pair == nullptr) continue;
                if (!pair->is_arr() || pair->arr.size() != 2 || !pair->arr[0].is_num() || !pair->arr[1].is_num()) {
                    err = path + ": 'affine." + type + "' is [a, s]";
                    return false;
                }
                out.affine[type] = { pair->arr[0].num, pair->arr[1].num };
            }
            if (out.affine.empty()) {
                err = path + ": 'affine' names neither csq4 nor csq8";
                return false;
            }
        } else {
            err = path + ": 'affine' is [a, s] or an object of those pairs";
            return false;
        }
    }

    // rules: the first matching rule wins, so specific promotions come before a broad default.
    if (const Json * rules = doc.get("rules")) {
        if (!rules->is_arr()) { err = path + ": 'rules' must be an array"; return false; }
        for (size_t r = 0; r < rules->arr.size(); ++r) {
            const Json & jr = rules->arr[r];
            const std::string where = path + ": rules[" + std::to_string(r) + "]";
            if (!jr.is_obj()) { err = where + " is not an object"; return false; }
            QuantRule rule;
            if (const Json * v = jr.get("pattern")) {
                if (!v->is_str() || v->str.empty()) { err = where + ": 'pattern' must be a non-empty string"; return false; }
                rule.pattern = v->str;
            } else {
                err = where + ": 'pattern' is required";
                return false;
            }
            if (const Json * v = jr.get("type")) {
                if (!v->is_str()) { err = where + ": 'type' must be a string"; return false; }
                rule.type = lower(v->str);
                ggml_type unused = GGML_TYPE_F32;
                bool keep = false;
                std::string why;
                if (!parse_rule_type(rule.type, unused, keep, why)) { err = where; err += ": "; err += why; return false; }
            }
            if (const Json * v = jr.get("codebook")) {
                if (!v->is_str()) { err = where + ": 'codebook' must be a string"; return false; }
                rule.codebook = lower(v->str);
            }
            if (const Json * v = jr.get("layout")) {
                if (!v->is_str()) { err = where + ": 'layout' must be a string"; return false; }
                rule.layout = lower(v->str);
            }
            if (const Json * v = jr.get("scale")) {
                if (!v->is_str()) { err = where + ": 'scale' must be a string"; return false; }
                rule.scale = lower(v->str);
            }
            if (const Json * v = jr.get("note")) {
                if (!v->is_str()) { err = where + ": 'note' must be a string"; return false; }
                rule.note = v->str;
            }
            if (const Json * v = jr.get("affine")) {
                if (!v->is_arr() || v->arr.size() != 2 || !v->arr[0].is_num() || !v->arr[1].is_num()) {
                    err = where + ": 'affine' is [a, s]";
                    return false;
                }
                rule.has_affine = true;
                rule.affine_a = v->arr[0].num;
                rule.affine_s = v->arr[1].num;
            }
            try {
                std::regex probe(rule.pattern);
                (void) probe;
            } catch (const std::regex_error & e) {
                err = where + ": pattern '" + rule.pattern + "' does not compile: " + e.what();
                return false;
            }
            out.rules.push_back(std::move(rule));
        }
    }

    // experts: per-layer permutation / tier map.
    if (const Json * experts = doc.get("experts")) {
        if (!experts->is_arr()) { err = path + ": 'experts' must be an array"; return false; }
        for (size_t r = 0; r < experts->arr.size(); ++r) {
            const Json & jr = experts->arr[r];
            const std::string where = path + ": experts[" + std::to_string(r) + "]";
            if (!jr.is_obj()) { err = where + " is not an object"; return false; }
            ExpertOrderRule rule;
            const Json * layer = jr.get("layer");
            if (layer == nullptr) { err = where + ": 'layer' is required (a block number or \"*\")"; return false; }
            if (layer->is_num() && layer->num == std::floor(layer->num)) {
                rule.layer = (int) layer->num;
            } else if (layer->is_str() && (layer->str == "*" || layer->str == "all")) {
                rule.layer = -1;
            } else {
                err = where + ": 'layer' is a block number or \"*\"";
                return false;
            }
            const Json * mode = jr.get("mode");
            if (mode == nullptr || !mode->is_str()) { err = where + ": 'mode' is required (permute or retier)"; return false; }
            rule.mode = lower(mode->str);
            if (rule.mode == "permutation" || rule.mode == "perm") {
                rule.mode = "permute";
            } else if (rule.mode == "reorder" || rule.mode == "remap" || rule.mode == "tier_remap") {
                rule.mode = "retier";
            }
            if (rule.mode == "permute") {
                const Json * perm = jr.get("perm");
                if (perm == nullptr) perm = jr.get("order");
                if (perm == nullptr) { err = where + ": 'perm' is required for permute"; return false; }
                std::string why;
                if (!json_int_array(*perm, rule.perm, why)) { err = where; err += ": 'perm' "; err += why; return false; }
            } else if (rule.mode == "retier") {
                const Json * nested = jr.get("tiers");
                for (const char * tier : { "hot", "warm", "cold" }) {
                    const Json * v = jr.get(tier);
                    if (v == nullptr && nested != nullptr && nested->is_obj()) v = nested->get(tier);
                    if (v == nullptr) { err = where; err += ": '"; err += tier; err += "' is required for retier"; return false; }
                    std::string why;
                    const size_t t = std::strcmp(tier, "hot") == 0 ? 0 : std::strcmp(tier, "warm") == 0 ? 1 : 2;
                    if (!json_int_array(*v, rule.tiers[t], why)) { err = where; err += ": '"; err += tier; err += "' "; err += why; return false; }
                }
            } else {
                err = where + ": 'mode' is permute or retier, not '" + rule.mode + "'";
                return false;
            }
            out.experts.push_back(std::move(rule));
        }
    }

    if (out.rules.empty() && out.experts.empty()) {
        err = path + ": the plan has no rules and no experts entries; it would change nothing";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Resolution against the pack header

namespace {

bool find_u32_meta(gguf_context * g, const char * suffix, uint32_t & out) {
    const int64_t n = gguf_get_n_kv(g);
    for (int64_t i = 0; i < n; ++i) {
        const char * key = gguf_get_key(g, i);
        if (key == nullptr) continue;
        const size_t klen = std::strlen(key);
        const size_t slen = std::strlen(suffix);
        if (klen < slen || std::strcmp(key + klen - slen, suffix) != 0) continue;
        const enum gguf_type t = gguf_get_kv_type(g, i);
        if (t == GGUF_TYPE_UINT32)      { out = gguf_get_val_u32(g, i); return true; }
        if (t == GGUF_TYPE_INT32)       { out = (uint32_t) gguf_get_val_i32(g, i); return true; }
        if (t == GGUF_TYPE_UINT16)      { out = gguf_get_val_u16(g, i); return true; }
        if (t == GGUF_TYPE_INT16)       { out = (uint32_t) gguf_get_val_i16(g, i); return true; }
        if (t == GGUF_TYPE_UINT8)       { out = gguf_get_val_u8(g, i); return true; }
    }
    return false;
}

}  // namespace

bool resolve_quant_plan(const QuantPlan & plan, const std::string & model_path,
                        QuantPlanResolution & out, std::string & err) {
    out = QuantPlanResolution{};
    out.rule_hits.assign(plan.rules.size(), 0);

    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*.no_alloc = */ true, /*.ctx = */ &meta };
    gguf_context * g = gguf_init_from_file(model_path.c_str(), gp);
    if (g == nullptr) {
        err = "cannot read the model header of " + model_path;
        return false;
    }

    uint32_t block_count = 0, n_expert = 0;
    find_u32_meta(g, ".block_count", block_count);
    find_u32_meta(g, ".expert_count", n_expert);
    out.n_block = (int) block_count;
    out.n_expert = (int) n_expert;

    std::vector<std::regex> patterns;
    patterns.reserve(plan.rules.size());
    for (const QuantRule & r : plan.rules) {
        try {
            patterns.emplace_back(r.pattern);
        } catch (const std::regex_error & e) {
            err = "rule pattern '" + r.pattern + "' does not compile: " + e.what();
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
    }

    // Per-type codebook requests: the kernel holds one codebook per type, so this map is the effective decision for
    // every tensor of that type in the process.  A request for two different codebooks on one type is a contradiction
    // the plan cannot honour and is refused here rather than mislabelled in the log.
    std::map<std::string, std::string> codebook_req;
    std::map<std::string, std::array<double, 2>> affine_pair;
    std::map<std::string, std::vector<std::string>> codebook_evidence;
    std::set<std::string> explicit_pack;      // types a rule names `codebook: pack` on purpose
    std::set<std::string> layouts;
    std::set<std::string> scales;
    std::map<std::string, size_t> csq_total;   // every tensor of the type in the pack
    std::map<std::string, size_t> csq_named;   // tensors the plan named with a codebook
    std::set<int> codebook_rules, codebook_hit;

    const int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(g, i);
        if (cname == nullptr) continue;
        const std::string name = cname;
        const ggml_type src = (ggml_type) gguf_get_tensor_type(g, i);
        const size_t tbytes = gguf_get_tensor_size(g, i);
        out.bytes_before += tbytes;
        out.bytes_after  += tbytes;
        if (is_csq(src)) csq_total[csq_name(src)]++;

        int rule_index = -1;
        for (size_t r = 0; r < patterns.size(); ++r) {
            if (std::regex_search(name, patterns[r])) { rule_index = (int) r; break; }   // the first matching rule wins
        }
        if (rule_index < 0) continue;
        ++out.matched;
        ++out.rule_hits[(size_t) rule_index];

        const QuantRule & rule = plan.rules[(size_t) rule_index];
        const bool is_weight = name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0;
        if (!is_weight) {
            ++out.skipped;   // a `.scale` companion or a norm selected by a broad pattern
            continue;
        }

        const std::string cbook = !rule.codebook.empty() ? rule.codebook : plan.codebook;
        const std::string layout = !rule.layout.empty() ? rule.layout : plan.layout;
        const std::string scale  = !rule.scale.empty()  ? rule.scale  : plan.scale;

        if (!layout.empty()) {
            if (layout != "v1" && layout != "int8") {
                err = "rule " + std::to_string(rule_index) + " ('" + rule.pattern + "'): layout '" + layout +
                      "' is not v1 or int8";
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
            layouts.insert(layout);
        }
        if (!scale.empty()) {
            if (scale != "block") {
                err = "rule " + std::to_string(rule_index) + " ('" + rule.pattern + "'): scale '" + scale +
                      "' is not in this pack format (one f32 block scale); per-row/per-channel needs a new layout";
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
            scales.insert(scale);
        }
        if (!cbook.empty() && cbook != "pack" && cbook != "affine" && cbook != "int8") {
            err = "rule " + std::to_string(rule_index) + " ('" + rule.pattern + "'): codebook '" + cbook +
                  "' is not pack, affine or int8";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }

        if (cbook == "pack" && is_csq(src)) {
            explicit_pack.insert(csq_name(src));
        }
        if (!cbook.empty() && cbook != "pack" && is_weight) {
            codebook_rules.insert(rule_index);
            if (is_csq(src)) codebook_hit.insert(rule_index);
        }
        if (!cbook.empty() && cbook != "pack" && is_csq(src)) {
            const std::string type = csq_name(src);
            auto it = codebook_req.find(type);
            if (it == codebook_req.end()) {
                codebook_req[type] = cbook;
                codebook_evidence[type].push_back(name);
                csq_named[type]++;
            } else if (it->second != cbook) {
                err = "rule "; err += std::to_string(rule_index); err += " ('"; err += rule.pattern; err += "'): "; err += type;
                err += " already asks for codebook '"; err += it->second; err += "' (first at '"; err += codebook_evidence[type].front();
                err += "'); the kernel holds one codebook per type, so '"; err += cbook; err += "' cannot be applied per tensor";
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            } else {
                csq_named[type]++;
            }
            if (cbook == "affine") {
                std::array<double, 2> pair{ 0.0, 0.0 };
                if (rule.has_affine) {
                    pair = { rule.affine_a, rule.affine_s };
                } else if (plan.affine.count(type)) {
                    pair = plan.affine.at(type);
                } else {
                    err = "rule " + std::to_string(rule_index) + ": codebook affine on " + type +
                          " has no line; add 'affine': [a, s] to the rule or the plan";
                    gguf_free(g);
                    if (meta != nullptr) ggml_free(meta);
                    return false;
                }
                if (affine_pair.count(type) && (affine_pair[type][0] != pair[0] || affine_pair[type][1] != pair[1])) {
                    err = "rule " + std::to_string(rule_index) + ": " + type +
                          " already asks for a different affine line; one line per type is what the kernel holds";
                    gguf_free(g);
                    if (meta != nullptr) ggml_free(meta);
                    return false;
                }
                affine_pair[type] = pair;
            }
        }

        // Effective type.  A target that differs from the pack's type has to be a type the companion writer can
        // produce; the four Hy4c codes-only types have no encoder, so a request to convert into one is refused.
        ggml_type want = src;
        bool keep = true;
        {
            std::string why;
            if (!parse_rule_type(rule.type, want, keep, why)) {
                err = "rule " + std::to_string(rule_index) + ": " + why;
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
        }
        if (keep) want = src;
        if (want != src && is_hy4c(want)) {
            err = "rule " + std::to_string(rule_index) + " ('" + rule.pattern + "'): converting " + name +
                  " to " + ggml_type_name(want) + " has no encoder in the loader; promotion targets are f16, q8_0 or f32";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }

        // The tensor dimensions are in the header; ggml_row_size needs ne0 for the target type's block size.
        int64_t ne[4] = { 1, 1, 1, 1 };
        {
            const int64_t * dims = gguf_get_tensor_ne(g, i);
            for (int d = 0; d < 4; ++d) ne[d] = dims[d];
        }
        if (ne[0] % ggml_blck_size(want) != 0) {
            err = "rule " + std::to_string(rule_index) + " ('" + rule.pattern + "'): " + name + " has row width " +
                  std::to_string(ne[0]) + ", not a multiple of " + ggml_type_name(want) + "'s block size";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
        const size_t before = tbytes;
        const size_t after  = ggml_row_size(want, ne[0]) * (size_t) (ne[1] * ne[2] * ne[3]);
        if (want != src) {
            QuantTensorMatch m;
            m.name = name;
            m.from = src;
            m.to   = want;
            m.bytes_from = before;
            m.bytes_to   = after;
            m.rule = rule_index;
            out.promotes.push_back(std::move(m));
            out.bytes_after += after;
            out.bytes_after -= before;
            ++out.promoted;
        }
    }

    // A requested codebook applies to the whole type.  Say so when the rule did not name every tensor of that type:
    // the tensors the plan did not mention keep their bytes but are decoded with the requested table as well.
    for (const std::string & type : explicit_pack) {
        if (codebook_req.count(type)) {
            err = "type " + type + " asks for both the pack codebook and '" + codebook_req[type] +
                  "'; the kernel holds one table per type";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
    }
    for (const auto & kv : codebook_req) {
        if (csq_total[kv.first] > csq_named[kv.first]) {
            out.warnings.push_back("codebook " + kv.first + "=" + kv.second + " is a per-term-process decision: it also "
                "decodes the " + std::to_string(csq_total[kv.first] - csq_named[kv.first]) + " tensor(s) of that type "
                "the plan did not name");
        }
    }
    for (const int r : codebook_rules) {
        if (!codebook_hit.count(r)) {
            out.warnings.push_back("rule " + std::to_string(r) + " asks for a codebook but matched no CSQ tensor; the "
                                   "request had no effect");
        }
    }

    // Layout: one value for the process.
    if (layouts.size() > 1) {
        err = "the plan asks for both layout v1 and layout int8; the loader runs one layout per process";
        gguf_free(g);
        if (meta != nullptr) ggml_free(meta);
        return false;
    }
    out.layout = layouts.empty() ? std::string() : *layouts.begin();
    if (out.layout == "int8") {
        if (codebook_req.count("csq4") && codebook_req["csq4"] == "affine") {
            err = "layout int8 needs the int8-level codebook on csq4, but the plan asks for the affine line";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
        if (codebook_req.count("csq8") && codebook_req["csq8"] == "affine") {
            err = "layout int8 needs the int8-level codebook on csq8, but the plan asks for the affine line";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
        for (const auto & kv : codebook_req) {
            if (kv.second == "pack") {
                err = "layout int8 needs the int8-level codebook, but " + kv.first + " is set to the pack's table";
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
        }
        for (const std::string & type : explicit_pack) {
            err = "layout int8 needs the int8-level codebook, but " + type + " is set to pack";
            gguf_free(g);
            if (meta != nullptr) ggml_free(meta);
            return false;
        }
        for (const auto & kv : csq_total) {
            if (!codebook_req.count(kv.first)) codebook_req[kv.first] = "int8";
        }
    }

    // Every int8-level request, whether it came from `layout: int8` or from `codebook: int8` directly, carries the same
    // loader invariant (5.5): 4/8 integral levels, [-127, 127], gcd 1.  Validate it once here.
    if (std::any_of(codebook_req.begin(), codebook_req.end(),
                    [](const auto & kv) { return kv.second == "int8"; })) {
        for (const auto & kv : codebook_req) {
            if (kv.second != "int8") continue;
            if (csq_total.find(kv.first) == csq_total.end()) continue;
            std::vector<float> cb;
            const std::string key = std::string("prism.") + kv.first + ".codebook";
            if (!read_f32_array(g, key.c_str(), cb)) {
                err = std::string("codebook int8 but the pack has no ") + key;
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
            std::string why;
            if (!int8_codebook(cb, why)) {
                err = "codebook int8 but "; err += key; err += " is not an int8-level table: "; err += why;
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
        }
        // The marker is what tells a reader the tensor data was encoded with the levels; without it this run is only
        // the codebook/layout arm.  Warn, do not fail: the level table is the invariant the kernel actually reads.
        const int64_t marker = gguf_find_key(g, "hy4f.csq.int8");
        bool marked = false;
        if (marker >= 0) {
            const enum gguf_type mt = gguf_get_kv_type(g, marker);
            if (mt == GGUF_TYPE_BOOL)        marked = gguf_get_val_bool(g, marker);
            else if (mt == GGUF_TYPE_UINT8)  marked = gguf_get_val_u8(g, marker) != 0;
            else if (mt == GGUF_TYPE_UINT32) marked = gguf_get_val_u32(g, marker) != 0;
            else if (mt == GGUF_TYPE_INT32)  marked = gguf_get_val_i32(g, marker) != 0;
        }
        if (!marked) {
            out.warnings.push_back("int8-level codebook on a pack without hy4f.csq.int8=1: the level table is integral "
                                   "but the tensor data was not encoded from it, so this run measures the layout decision only");
        }
    }

    for (const auto & kv : codebook_req) {
        out.codebook.emplace_back(kv.first, kv.second);
        if (kv.second == "affine") {
            out.affine.emplace_back(kv.first, affine_pair[kv.first]);
        }
    }

    // Expert rules: the arrays are checked against the header where the header knows the counts; the exact tier
    // membership is validated by the loader when it builds the tables (it has the pack's split there).
    std::set<int> layers;
    for (const ExpertOrderRule & rule : plan.experts) {
        ++out.expert_rules;
        const std::string where = rule.layer < 0 ? std::string("layer *") : ("layer " + std::to_string(rule.layer));
        if (rule.mode == "permute") {
            out.expert_permute = true;
            if (out.n_expert > 0 && rule.perm.size() != (size_t) out.n_expert) {
                err = "experts: permute for " + where + " has " +
                      std::to_string(rule.perm.size()) + " ids, the pack has " + std::to_string(out.n_expert) + " experts";
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
            std::vector<char> seen(rule.perm.size() > 0 ? rule.perm.size() : 1, 0);
            for (const int32_t id : rule.perm) {
                if (id < 0 || (size_t) id >= seen.size()) {
                    err = "experts: permute for " + where + " has id " + std::to_string(id) +
                          " outside 0.." + std::to_string((long long) seen.size() - 1);
                    gguf_free(g);
                    if (meta != nullptr) ggml_free(meta);
                    return false;
                }
                if (seen[(size_t) id]++) {
                    err = "experts: permute for " + where + " repeats id " + std::to_string(id) +
                          "; a permutation has each id exactly once";
                    gguf_free(g);
                    if (meta != nullptr) ggml_free(meta);
                    return false;
                }
            }
        } else {
            out.expert_retier = true;
            size_t total = 0;
            for (const auto & tier : rule.tiers) total += tier.size();
            if (out.n_expert > 0 && total != (size_t) out.n_expert) {
                err = "experts: retier for " + where + " covers " + std::to_string(total) +
                      " ids, the pack has " + std::to_string(out.n_expert);
                gguf_free(g);
                if (meta != nullptr) ggml_free(meta);
                return false;
            }
        }
        if (rule.layer >= 0) {
            layers.insert(rule.layer);
        } else if (out.n_block > 0) {
            for (int il = 1; il < out.n_block; ++il) layers.insert(il);
        }
    }
    out.expert_layers = (int) layers.size();

    gguf_free(g);
    if (meta != nullptr) ggml_free(meta);
    return true;
}

void log_quant_plan(const QuantPlan & plan, const QuantPlanResolution & res) {
    if (!plan.source.empty()) {
        logf("[quant-plan] %s", plan.source.c_str());
        if (!plan.description.empty()) logf(": %s", plan.description.c_str());
        logf("\n");
    } else {
        logf("[quant-plan] (no plan)\n");
    }
    logf("[quant-plan] %zu rule(s), %d tensor(s) matched, %d promoted, %d skipped (not a .weight); "
         "model bytes %.2f -> %.2f GiB (%+.2f GiB)\n",
         plan.rules.size(), res.matched, res.promoted, res.skipped,
         (double) res.bytes_before / 1073741824.0, (double) res.bytes_after / 1073741824.0,
         ((double) res.bytes_after - (double) res.bytes_before) / 1073741824.0);
    for (size_t r = 0; r < plan.rules.size(); ++r) {
        const QuantRule & rule = plan.rules[r];
        const int hits = r < res.rule_hits.size() ? res.rule_hits[r] : 0;
        logf("[quant-plan]   rule %zu '%s' -> type %s%s%s: %d tensor(s)%s\n", r, rule.pattern.c_str(),
             rule.type.c_str(),
             rule.codebook.empty() ? "" : ", codebook ",
             rule.codebook.empty() ? "" : rule.codebook.c_str(),
             hits, hits == 0 ? " (no match - check the name)" : "");
    }
    if (!res.promotes.empty()) {
        const size_t show = std::min<size_t>(res.promotes.size(), 8);
        for (size_t i = 0; i < show; ++i) {
            const QuantTensorMatch & m = res.promotes[i];
            logf("[quant-plan]   promote %s: %s -> %s (%.2f -> %.2f MiB)\n", m.name.c_str(),
                 ggml_type_name(m.from), ggml_type_name(m.to),
                 (double) m.bytes_from / 1048576.0, (double) m.bytes_to / 1048576.0);
        }
        if (res.promotes.size() > show) {
            logf("[quant-plan]   ... and %zu more promoted tensor(s)\n", res.promotes.size() - show);
        }
    }
    for (const auto & kv : res.codebook) {
        if (kv.second == "affine") {
            for (const auto & a : res.affine) {
                if (a.first != kv.first) continue;
                logf("[quant-plan]   codebook %s = affine level(k) = %.6f + %.6f*k (every %s tensor in the process)\n",
                     kv.first.c_str(), a.second[0], a.second[1], kv.first.c_str());
            }
        } else {
            logf("[quant-plan]   codebook %s = %s (every %s tensor in the process)\n",
                 kv.first.c_str(), kv.second.c_str(), kv.first.c_str());
        }
    }
    if (!res.layout.empty()) {
        logf("[quant-plan]   layout %s%s\n", res.layout.c_str(),
             res.layout == "int8" ? " (integral codebooks validated; no int8 LUT kernel is queued (H21 closed), so this load records "
                                    "the layout and keeps the f32-codebook arithmetic)" : "");
    }
    if (res.expert_rules > 0) {
        logf("[quant-plan]   experts: %d rule(s) over %d layer(s)%s%s\n", res.expert_rules, res.expert_layers,
             res.expert_permute ? "; permute gathers the router logits by the same map (exact)" : "",
             res.expert_retier ? "; retier re-maps the tier tables (no weight copy)" : "");
    }
    for (const std::string & w : res.warnings) {
        logf("[quant-plan]   note: %s\n", w.c_str());
    }
    logf("[quant-plan] the H3 ledger reports the committed bytes at load and first token; this line is the plan's own "
         "estimate and the baseline is the run without --quant-plan\n");
}

std::string quant_plan_hash(const std::string & plan_text, size_t pack_bytes) {
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    const auto eat = [&h](const unsigned char * p, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    };
    // The salt changes when the derived-artifact format does (the companion converter's output or the sidecar's
    // line grammar), so a cached companion from an older build is not reopened as if it were current.
    static const char * kArtifactVersion = "quant-plan-v4|";
    eat((const unsigned char *) kArtifactVersion, std::strlen(kArtifactVersion));
    eat((const unsigned char *) plan_text.data(), plan_text.size());
    char tail[32];
    const int n = std::snprintf(tail, sizeof(tail), "|%zu", pack_bytes);
    eat((const unsigned char *) tail, (size_t) n);
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return buf;
}

bool write_quant_plan_sidecar(const std::string & path, const QuantPlan & plan, const QuantPlanResolution & res,
                              std::string & err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "cannot write " + path; return false; }
    f << "# strata quant plan resolved v1\n";
    f << "# plan " << plan.source << "\n";
    for (const auto & kv : res.codebook) {
        f << "# codebook " << kv.first << " " << kv.second;
        if (kv.second == "affine") {
            for (const auto & a : res.affine) {
                if (a.first == kv.first) f << " " << a.second[0] << " " << a.second[1];
            }
        }
        f << "\n";
    }
    if (!res.layout.empty()) f << "# layout " << res.layout << "\n";
    for (const ExpertOrderRule & rule : plan.experts) {
        const int first = rule.layer < 0 ? 0 : rule.layer;
        const int last  = rule.layer < 0 ? 0 : rule.layer;   // a wildcard is one `*` line; the loader expands it
        for (int il = first; il <= last; ++il) {
            f << "expert " << (rule.layer < 0 ? "*" : std::to_string(il).c_str()) << " " << rule.mode;
            if (rule.mode == "permute") {
                f << " " << rule.perm.size();
                for (const int32_t id : rule.perm) f << " " << id;
            } else {
                for (const auto & tier : rule.tiers) {
                    f << " " << tier.size();
                    for (const int32_t id : tier) f << " " << id;
                }
            }
            f << "\n";
        }
    }
    f.flush();
    if (!f) { err = "cannot write " + path; return false; }
    return true;
}

} // namespace strata
