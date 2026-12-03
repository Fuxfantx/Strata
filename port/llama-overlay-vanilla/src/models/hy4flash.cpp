// Hy4-Flash (hy_v4_flash) is a variant of the Hy4 family this tree implements as hy_v4.  What differs:
//   - the routed experts are split into hot / warm / cold stacks (160 / 96 / 256, 512 on the MTP block);
//   - the stacks read a latent width (1536) with ffn_routed_{up,down} projecting in and out;
//   - two extra norms around attention and the feed-forward;
//   - an Engram group on the blocks listed in ple.layers, and output hyper-connections.
//
// The split is stored per block: hy4f.expert_split.<tier>_ids[<tier>_offsets[il] + j] is the global expert id of local
// expert j of that tier.  The model reads those lists so the graph can send a selected expert to the stack that owns it.
#include "models.h"
#include "ggml-backend.h"
#include "engram-compressed.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#endif

// the Engram block types take their scale from a table the quants code owns, and every Hy4 block type reads its
// codebook from one too
extern "C" void ggml_hy4c_set_engram_range(float lo, float hi);
extern "C" void ggml_hy4c_set_codebooks(const float * csq8, const float * csq4, const float * vq4_128, const float * vq4_64);

// the Engram block types take their scale from a table the quants code owns
extern "C" void ggml_hy4c_set_engram_range(float lo, float hi);

// How the Engram rows are read: `--ple-io direct` (the engine's default) opens the shard with FILE_FLAG_NO_BUFFERING and
// reads 4 KiB-aligned spans through a small ring; `--ple-io ram` (or a failed open) keeps the buffered stdio path.  The
// engine publishes its choice as STRATA_PLE_IO before the model loads.
static bool engram_direct_requested() {
    const char * e = std::getenv("STRATA_PLE_IO");
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    return std::strcmp(e, "ram") != 0 && std::strcmp(e, "buffered") != 0 && std::strcmp(e, "stdio") != 0 &&
           std::strcmp(e, "off") != 0 && std::strcmp(e, "0") != 0;
}

#if defined(_WIN32)
static std::wstring engram_wide(const std::string & path) {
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

static std::string engram_win_error(DWORD err) {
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
struct llama_model_hy4flash::engram_file::reader {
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
        const std::wstring wpath = engram_wide(path);
        if (wpath.empty()) {
            LLAMA_LOG_WARN("%s: %s is not valid UTF-8; the Engram rows fall back to buffered stdio\n", __func__,
                    path.c_str());
            return false;
        }
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: unbuffered open of %s failed (%s); the Engram rows fall back to buffered stdio\n",
                    __func__, path.c_str(), engram_win_error(GetLastError()).c_str());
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
                        __func__, engram_win_error(GetLastError()).c_str());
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
                            (unsigned long long) a0, engram_win_error(err).c_str());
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
                        engram_win_error(GetLastError()).c_str());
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

void llama_model_hy4flash::load_arch_hparams(llama_model_loader & ml) {
    llama_model_hy_v4::load_arch_hparams(ml);

    // The released pack is text-only and carries no rope sections, so the model runs the plain rope.  A picture needs
    // the M-RoPE layout the projector was trained with, so the engine publishes the four sections at run time only when
    // it is going to read pictures; a text-only run never sets it and keeps the plain rope and its token stream
    // (port/docs/features/VISION.md).  A pack that names its own sections keeps them.
    {
        std::array<int, 4> sections = { 0, 0, 0, 0 };
        const bool from_file = ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, sections, 4, false);
        const char * env = std::getenv("STRATA_HY4_ROPE_SECTIONS");
        if (!from_file && env != nullptr && env[0] != '\0') {
            int s[4] = { 0, 0, 0, 0 };
            char tail = '\0';
            if (std::sscanf(env, "%d,%d,%d,%d%c", &s[0], &s[1], &s[2], &s[3], &tail) == 4) {
                sections = { s[0], s[1], s[2], s[3] };
                LLAMA_LOG_WARN("%s: rope sections %d,%d,%d,%d from STRATA_HY4_ROPE_SECTIONS\n", __func__,
                        s[0], s[1], s[2], s[3]);
            } else {
                LLAMA_LOG_WARN("%s: STRATA_HY4_ROPE_SECTIONS='%s' is not four comma-separated integers; the plain rope "
                        "stays\n", __func__, env);
            }
        }
        if (sections[0] != 0 || sections[1] != 0 || sections[2] != 0 || sections[3] != 0) {
            const int64_t covered = 2 * ((int64_t) sections[0] + sections[1] + sections[2] + sections[3]);
            if (covered != (int64_t) hparams.n_rot()) {
                throw std::runtime_error(format("%s: rope sections %d,%d,%d,%d cover %lld of the %u rotated dims",
                            __func__, sections[0], sections[1], sections[2], sections[3], (long long) covered,
                            hparams.n_rot()));
            }
            hparams.rope_sections = sections;
            LLAMA_LOG_WARN("%s: M-RoPE rope sections %d,%d,%d,%d of %u rotated dims\n", __func__, sections[0],
                    sections[1], sections[2], sections[3], hparams.n_rot());
        } else {
            LLAMA_LOG_WARN("%s: no rope sections: the plain rope runs, text only\n", __func__);
        }
    }

    // The four codebooks the block types dequantise with are key-values, not tensors, and the quants code copies them
    // into place.  Without this every CSQ and VQ block converts to zeros, which is a whole-model zero and not a subtle
    // error: the token embedding itself would come back empty.
    {
        const auto read_f32 = [](gguf_context * g, const char * key, std::vector<float> & out) {
            const int kid = gguf_find_key(g, key);
            if (kid < 0 || gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) {
                return false;
            }
            if (gguf_get_arr_type(g, kid) != GGUF_TYPE_FLOAT32) {
                return false;
            }
            const uint64_t n = gguf_get_arr_n(g, kid);
            const float * d = (const float *) gguf_get_arr_data(g, kid);
            out.assign(d, d + n);
            return true;
        };

        std::vector<float> c8, c4, v128, v64;
        const bool ok = read_f32(ml.metadata, "prism.csq8.codebook",    c8)   &
                        read_f32(ml.metadata, "prism.csq4.codebook",    c4)   &
                        read_f32(ml.metadata, "prism.vq4_128.codebook", v128) &
                        read_f32(ml.metadata, "prism.vq4_64.codebook",  v64);
        if (ok) {
            // Static uniform-codebook correction, for the logits A/B of the affine fit: the file names a type and the
            // two line coefficients that replace its fitted codebook, `level(k) = a + s*k`.  Unset keeps the pack.
            if (const char * path = std::getenv("STRATA_HY4C_AFFINE")) {
                std::ifstream in(path);
                std::string line;
                while (std::getline(in, line)) {
                    if (line.empty() || line[0] == '#') {
                        continue;
                    }
                    std::istringstream ss(line);
                    std::string key;
                    float a = 0.0f, s = 0.0f;
                    if (!(ss >> key >> a >> s)) {
                        continue;
                    }
                    std::vector<float> * table = key == "csq8" ? &c8 : key == "csq4" ? &c4 : nullptr;
                    if (table == nullptr) {
                        continue;
                    }
                    for (size_t i = 0; i < table->size(); ++i) {
                        (*table)[i] = a + s * (float) i;
                    }
                    LLAMA_LOG_WARN("%s: %s codebook replaced by level(k) = %.6f + %.6f*k (%s)\n", __func__,
                            key.c_str(), (double) a, (double) s, path);
                }
            }
            ggml_hy4c_set_codebooks(c8.data(), c4.data(), v128.data(), v64.data());
            LLAMA_LOG_WARN("%s: codebooks set: csq8 %zu, csq4 %zu, vq4_128 %zu, vq4_64 %zu\n", __func__,
                    c8.size(), c4.size(), v128.size(), v64.size());
            // STRATA_VK_HY4C_LAYOUT: the --quant-plan layout decision (vk-quant-plan.cpp).  "int8" is the native
            // int8-level layout: the plan has already checked that both codebooks are integral, in [-127, 127], gcd 1.
            // No int8 LUT kernel is queued (H21 closed); the f32-codebook arithmetic reads the
            // same integral values, so the load is still the A/B's int8-codebook arm and says so here.
            if (const char * layout = std::getenv("STRATA_VK_HY4C_LAYOUT")) {
                if (std::strcmp(layout, "int8") == 0) {
                    LLAMA_LOG_WARN("%s: layout int8 selected (STRATA_VK_HY4C_LAYOUT): codebooks are integral levels; the "
                                   "no int8 LUT kernel is queued (H21 closed), this load decodes with the f32-codebook arithmetic\n", __func__);
                } else if (std::strcmp(layout, "v1") == 0) {
                    LLAMA_LOG_WARN("%s: layout v1 selected (STRATA_VK_HY4C_LAYOUT): the pack's float codebook\n", __func__);
                } else {
                    throw std::runtime_error(format("%s: STRATA_VK_HY4C_LAYOUT=%s is not v1 or int8", __func__, layout));
                }
            }
        } else {
            LLAMA_LOG_WARN("%s: codebooks missing; the block types would convert to zeros\n", __func__);
        }
    }

    // the Engram tables are resolved from the companion once the shape is known
    // The pack's hybrid attention: a window length, a per-block pattern, and a rope base for the windowed blocks.
    // hparams already carries all three fields (get_rope_freq_base picks the windowed base from is_swa), so this only
    // has to fill them in.
    {
        uint32_t n_swa = 0;
        if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, n_swa, false) && n_swa > 0) {
            hparams.n_swa = n_swa;
            // the window is a standard one: every position sees the last n_swa of them
            hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        }

        float freq_base_swa = 0.0f;
        if (ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, freq_base_swa, false) && freq_base_swa > 0.0f) {
            hparams.rope_freq_base_train_swa = freq_base_swa;
            LLAMA_LOG_WARN("%s: sliding window %u, windowed rope base %.1f\n", __func__, hparams.n_swa,
                    (double) hparams.rope_freq_base_train_swa);
        }

        // the pattern is stored in a narrow integer type the loader's typed helper rejects, so read it through the
        // metadata with the array's own element type
        std::vector<int32_t> pattern;
        {
            const int kid = gguf_find_key(ml.metadata, "hy_v4_flash.attention.sliding_window_pattern");
            LLAMA_LOG_WARN("%s: pattern key id %d, kv type %d, element type %d, n %llu\n", __func__, kid,
                    kid >= 0 ? (int) gguf_get_kv_type(ml.metadata, kid) : -1,
                    kid >= 0 && gguf_get_kv_type(ml.metadata, kid) == GGUF_TYPE_ARRAY ? (int) gguf_get_arr_type(ml.metadata, kid) : -1,
                    kid >= 0 && gguf_get_kv_type(ml.metadata, kid) == GGUF_TYPE_ARRAY ? (unsigned long long) gguf_get_arr_n(ml.metadata, kid) : 0ull);
            if (kid >= 0 && gguf_get_kv_type(ml.metadata, kid) == GGUF_TYPE_ARRAY) {
                const uint64_t n = gguf_get_arr_n(ml.metadata, kid);
                const enum gguf_type t = gguf_get_arr_type(ml.metadata, kid);
                const void * data = gguf_get_arr_data(ml.metadata, kid);
                pattern.resize((size_t) n);
                for (uint64_t i = 0; i < n; ++i) {
                    switch (t) {
                        // the pack writes this pattern as bools, one byte each
                        case GGUF_TYPE_BOOL:                          pattern[(size_t) i] = ((const uint8_t *) data)[i] ? 1 : 0; break;
                        case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  pattern[(size_t) i] = ((const int8_t *)  data)[i]; break;
                        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: pattern[(size_t) i] = ((const int16_t *) data)[i]; break;
                        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: pattern[(size_t) i] = ((const int32_t *) data)[i]; break;
                        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: pattern[(size_t) i] = (int32_t) ((const int64_t *) data)[i]; break;
                        default: pattern.clear(); break;
                    }
                    if (pattern.empty()) {
                        break;
                    }
                }
            }
        }

        if (!pattern.empty()) {
            const size_t n = std::min(pattern.size(), (size_t) hparams.n_layer_all);
            for (size_t i = 0; i < n; ++i) {
                hparams.is_swa_impl[i] = pattern[i] != 0 ? 1u : 0u;
            }
            LLAMA_LOG_WARN("%s: sliding window pattern read for %zu block(s)\n", __func__, n);
        }
    }

    // The router's scale multiplies every expert output; if it were meant to divide, or not to apply at all, the peak and
    // the gap would move, so it is one switch away.
    if (const char * no_scale = std::getenv("STRATA_HY4_MOE_NO_SCALE")) {
        if (no_scale[0] != '\0' && no_scale[0] != '0') {
            hparams.expert_weights_scale = 1.0f;
        }
    }

    // The router's weights may or may not be normalised over the selection before they are applied; the pack says they are,
    // and the switch is what measures whether that reading buys confidence.
    if (const char * no_norm = std::getenv("STRATA_HY4_MOE_NO_NORM")) {
        if (no_norm[0] != '\0' && no_norm[0] != '0') {
            hparams.expert_weights_norm = false;
        }
    }

    LLAMA_LOG_WARN("%s: moe config: scale %.4f, norm %d, gating %d\n", __func__,
            (double) hparams.expert_weights_scale, (int) hparams.expert_weights_norm,
            (int) hparams.expert_gating_func);


    LLAMA_LOG_WARN("%s: rope bases: train %.1f, windowed %.1f, n_swa %u, swa_type %d\n", __func__,
            (double) hparams.rope_freq_base_train, (double) hparams.rope_freq_base_train_swa,
            hparams.n_swa, (int) hparams.swa_type);

    engram_resolve(ml);

    ml.get_key("hy_v4_flash.expert_latent_length", hparams.n_expert_latent, false);
    ml.get_arr("hy_v4_flash.ple.layers", engram_layer_list, false);
    

    // the per-block tier maps; the id arrays are stored in a narrow integer type that get_arr does not accept, so they
    // are read through the gguf metadata with their own type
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

    // The eight n-gram heads' row ranges live only in the companion file (the second half of the pack), so open it next
    // to the backbone and read them from there.  The companion is not a split: it carries the Engram tables.
    {
        const std::string & backbone = ml.files.empty() ? std::string() : ml.files[0]->path();
        std::string companion = backbone;

        const size_t pos = companion.rfind("-00001-of-");
        if (pos != std::string::npos) {
            companion.replace(pos, std::string("-00001-of-").size(), "-00002-of-");
        }

        if (!companion.empty() && companion != backbone) {
            // metadata only: the companion holds tens of gigabytes of tables and none of them is read here
            gguf_init_params gp;
            gp.no_alloc = true;
            gp.ctx      = nullptr;

            gguf_context * gguf_c = gguf_init_from_file(companion.c_str(), gp);
            if (gguf_c != nullptr) {
                const auto read_from = [&](gguf_context * g, const char * key, std::vector<int32_t> & out) {
                    const int kid = gguf_find_key(g, key);
                    if (kid < 0 || gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) {
                        return false;
                    }
                    const uint64_t n   = gguf_get_arr_n(g, kid);
                    const enum gguf_type t = gguf_get_arr_type(g, kid);
                    const void * data  = gguf_get_arr_data(g, kid);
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
                            default:              out.clear(); return false;
                        }
                    }
                    return true;
                };

                std::vector<int32_t> head_off, head_vocab;
                const bool ok_off   = read_from(gguf_c, "hy_v4_flash.ple.head_offsets",    head_off);
                const bool ok_vocab = read_from(gguf_c, "hy_v4_flash.ple.head_vocab_sizes", head_vocab);
                if (!ok_off || !ok_vocab) {
                    LLAMA_LOG_WARN("%s: companion %s has no usable Engram head tables\n", __func__, companion.c_str());
                }

                gguf_free(gguf_c);
            } else {
                LLAMA_LOG_WARN("%s: cannot open companion %s\n", __func__, companion.c_str());
            }
        }
    }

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
                tier_counts = { t0, t1, t2 };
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
        tier_of_global.assign((size_t) std::max<int64_t>(n + 1, (int64_t) hparams.n_layer_all),
                std::vector<int32_t>((size_t) hparams.n_expert, -1));

        // The split describes the blocks that have experts, and block 0 does not: it is the dense block.  So entry i belongs to
        // block i+1, and reading entry i as block i puts every block's partition one block early - which shows up first as an
        // expert id that is larger than its own stack (the last entry describes the MTP block's 512 hot tier, while block 41
        // has 160).
        const auto fill = [&](int tier, const std::vector<int32_t> & off, const std::vector<int32_t> & ids) {
            for (int64_t il = 0; il < n && il < (int64_t) off.size() - 1; ++il) {
                const int64_t blk = il + 1;
                if (blk >= (int64_t) tier_of_global.size()) {
                    break;
                }
                for (int32_t j = off[il]; j < off[il + 1]; ++j) {
                    const int32_t g = ids[(size_t) j];
                    if (g >= 0 && g < (int32_t) hparams.n_expert) {
                        tier_of_global[(size_t) blk][(size_t) g] = tier;   // tier: 0 hot, 1 warm, 2 cold
                    }
                }
            }
        };
        fill(0, without_dense(hot_off),  hot_ids);
        fill(1, without_dense(warm_off), warm_ids);
        fill(2, without_dense(cold_off), cold_ids);

        // every expert of a block must belong to exactly one tier
        int64_t unmapped = 0;
        for (const auto & row : tier_of_global) {
            for (int32_t t : row) {
                if (t < 0) {
                    unmapped++;
                }
            }
        }
        // the tables the dispatch will use: each tier of each block must cover exactly its own expert count
        int64_t bad_blocks = 0;
        for (size_t il = 0; il < tier_of_global.size(); ++il) {
            for (int t = 0; t < 3; ++t) {
                const auto tab = tier_local_table((uint32_t) il, t);
                const int64_t used = (int64_t) std::count_if(tab.begin(), tab.end(), [](int32_t v) { return v >= 0 && v != 0; })
                                   + (std::find(tab.begin(), tab.end(), 0) != tab.end() ? 1 : 0);
                if (used == 0) {
                    bad_blocks++;
                }
            }
        }
        LLAMA_LOG_WARN("%s: expert tiers read for %lld block(s), %lld expert(s) without a tier, %lld empty tier(s)\n",
                __func__, (long long) tier_of_global.size(), (long long) unmapped, (long long) bad_blocks);
    }

    // Optional, default-off: the engine's --quant-plan expert section arrived as a resolved sidecar.  It only rewrites
    // the tier tables and records a permutation; every weight stays exactly where the pack put it.
    apply_expert_plan();
}

// The split stores, per block, which global experts live in which tier.  The dispatch needs them as two flat tables over
// the global ids: where each expert sits inside its tier, and whether it is there at all.  A global id that the tier does
// not own maps to -1, the marker the Vulkan expert kernels skip and zero; the router weight is multiplied by the tier
// mask (0) afterwards, so an owned tier never sees it.  Mapping it to local id 0 instead made every tier compute expert
// 0 for the other tiers' slots, which the mask then discarded.
std::vector<int32_t> llama_model_hy4flash::tier_local_table(uint32_t il, int tier) const {
    const size_t n = hparams.n_expert;
    std::vector<int32_t> out(n, -1);
    if (il >= tier_of_global.size()) {
        return out;
    }
    const auto & row = tier_of_global[il];
    int32_t local = 0;
    for (size_t g = 0; g < n && g < row.size(); ++g) {
        if (row[g] == tier) {
            out[g] = local++;
        }
    }
    // Retier mode: the plan names the physical slot each global id occupies in its tier (the pack's split lists are
    // in slot order).  Where the plan did not name an id, the pack's own local index above stays.
    if (il < expert_slot.size() && !expert_slot[il].empty()) {
        const auto & slot = expert_slot[il];
        for (size_t g = 0; g < n && g < slot.size(); ++g) {
            if (row[g] == tier && slot[g] >= 0) {
                out[g] = slot[g];
            }
        }
    }
    // Permute mode: logical id g is served by the pack expert perm[g], so its pack-tier/local entry is what the graph
    // must look up.  Applied after the pack table and the slot override, because a layer is never both.
    if (il < expert_perm.size() && !expert_perm[il].empty()) {
        const auto & perm = expert_perm[il];
        const std::vector<int32_t> pack = out;
        for (size_t g = 0; g < n && g < perm.size(); ++g) {
            const int32_t from = perm[g];
            out[g] = from >= 0 && (size_t) from < pack.size() ? pack[(size_t) from] : -1;
        }
    }
    return out;
}

std::vector<float> llama_model_hy4flash::tier_mask_table(uint32_t il, int tier) const {
    const size_t n = hparams.n_expert;
    std::vector<float> out(n, 0.0f);
    if (il >= tier_of_global.size()) {
        return out;
    }
    const auto & row = tier_of_global[il];
    for (size_t g = 0; g < n && g < row.size(); ++g) {
        out[g] = row[g] == tier ? 1.0f : 0.0f;
    }
    if (il < expert_perm.size() && !expert_perm[il].empty()) {
        const auto & perm = expert_perm[il];
        const std::vector<float> pack = out;
        for (size_t g = 0; g < n && g < perm.size(); ++g) {
            const int32_t from = perm[g];
            out[g] = from >= 0 && (size_t) from < pack.size() ? pack[(size_t) from] : 0.0f;
        }
    }
    return out;
}

namespace {

// One `expert` line of the plan's resolved sidecar (vk-quant-plan.h writes it).  A wildcard line (`expert * ...`) is
// expanded here: permute applies to every block with an expert table, retier only where the pack's tier widths match, so
// the in-pack nextn block (a single 512-wide hot stack) is skipped rather than rejected.
struct ExpertPlanLine {
    bool wildcard = false;
    int  layer = -1;
    bool permute = false;
    std::vector<int32_t> perm;
    std::array<std::vector<int32_t>, 3> tiers;
};

bool read_expert_plan(const std::string & path, std::vector<ExpertPlanLine> & out, std::string & err) {
    std::ifstream in(path);
    if (!in) { err = "cannot open " + path; return false; }
    std::string line;
    size_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        std::istringstream ss(line);
        std::string tag;
        if (!(ss >> tag)) continue;
        if (tag.empty() || tag[0] == '#') continue;
        const std::string where = path + ":" + std::to_string(lineno);
        if (tag != "expert") { err = where + ": unknown line '" + tag + "'"; return false; }
        ExpertPlanLine e;
        std::string layer;
        if (!(ss >> layer)) { err = where + ": missing layer"; return false; }
        if (layer == "*") {
            e.wildcard = true;
        } else {
            try {
                e.layer = std::stoi(layer);
            } catch (...) {
                err = where + ": layer '" + layer + "' is a block number or *";
                return false;
            }
        }
        std::string mode;
        if (!(ss >> mode)) { err = where + ": missing mode"; return false; }
        if (mode == "permute") {
            e.permute = true;
            size_t n = 0;
            if (!(ss >> n)) { err = where + ": permute needs a count"; return false; }
            e.perm.resize(n);
            for (size_t i = 0; i < n; ++i) {
                if (!(ss >> e.perm[i])) { err = where + ": permute lists " + std::to_string(i) + " of " + std::to_string(n) + " ids"; return false; }
            }
        } else if (mode == "retier") {
            for (int t = 0; t < 3; ++t) {
                size_t n = 0;
                if (!(ss >> n)) { err = where + ": retier needs the hot/warm/cold counts"; return false; }
                e.tiers[(size_t) t].resize(n);
                for (size_t i = 0; i < n; ++i) {
                    if (!(ss >> e.tiers[(size_t) t][i])) {
                        err = where + ": retier tier " + std::to_string(t) + " lists " + std::to_string(i) + " of " + std::to_string(n) + " ids";
                        return false;
                    }
                }
            }
        } else {
            err = where + ": mode '" + mode + "' is permute or retier";
            return false;
        }
        out.push_back(std::move(e));
    }
    return true;
}

}  // namespace

void llama_model_hy4flash::apply_expert_plan() {
    const char * env = std::getenv("STRATA_VK_EXPERT_PLAN");
    if (env == nullptr || env[0] == '\0') {
        return;   // default: the pack's own tables, byte for byte
    }
    std::vector<ExpertPlanLine> lines;
    std::string err;
    if (!read_expert_plan(env, lines, err)) {
        throw std::runtime_error(err);
    }
    const size_t n = (size_t) hparams.n_expert;
    const size_t blocks = tier_of_global.size();
    int permuted = 0, retiered = 0, skipped = 0;
    for (const ExpertPlanLine & e : lines) {
        const int first = e.wildcard ? 1 : e.layer;
        const int last  = e.wildcard ? (int) blocks - 1 : e.layer;
        if (first < 0 || last < 0) { ++skipped; continue; }
        for (int il = first; il <= last; ++il) {
            if ((size_t) il >= blocks) { ++skipped; continue; }
            bool has_experts = false;
            for (const int32_t t : tier_of_global[(size_t) il]) {
                if (t >= 0) { has_experts = true; break; }
            }
            if (!has_experts) {
                if (!e.wildcard) { ++skipped; }   // the dense lead block has no expert stack
                continue;
            }
            if (e.permute) {
                if (e.perm.size() != n) {
                    throw std::runtime_error("expert plan: layer " + std::to_string(il) + " permute has " +
                                             std::to_string(e.perm.size()) + " ids, the pack has " + std::to_string(n));
                }
                std::vector<char> seen(n, 0);
                for (const int32_t id : e.perm) {
                    if (id < 0 || (size_t) id >= n || seen[(size_t) id]) {
                        throw std::runtime_error("expert plan: layer " + std::to_string(il) +
                                                 " permute is not a bijection over the expert ids");
                    }
                    seen[(size_t) id] = 1;
                }
                if (expert_perm.size() < blocks) expert_perm.resize(blocks);
                expert_perm[(size_t) il] = e.perm;
                ++permuted;
            } else {
                std::array<size_t, 3> cur = { 0, 0, 0 };
                for (const int32_t t : tier_of_global[(size_t) il]) {
                    if (t >= 0 && t < 3) cur[(size_t) t]++;
                }
                bool widths_match = true;
                for (int t = 0; t < 3; ++t) {
                    if (e.tiers[(size_t) t].size() != cur[(size_t) t]) widths_match = false;
                }
                if (!widths_match) {
                    if (!e.wildcard) {
                        throw std::runtime_error("expert plan: layer " + std::to_string(il) +
                                                 " retier widths do not match the pack's tier widths");
                    }
                    ++skipped;   // the nextn block's single 512-wide hot stack
                    continue;
                }
                std::vector<int32_t> row(n, -1);
                std::vector<int32_t> slot(n, -1);
                std::vector<char> seen(n, 0);
                for (int t = 0; t < 3; ++t) {
                    for (size_t j = 0; j < e.tiers[(size_t) t].size(); ++j) {
                        const int32_t g = e.tiers[(size_t) t][j];
                        if (g < 0 || (size_t) g >= n || seen[(size_t) g]) {
                            throw std::runtime_error("expert plan: layer " + std::to_string(il) +
                                                     " retier assigns an id twice or outside 0.." + std::to_string(n - 1));
                        }
                        seen[(size_t) g] = 1;
                        row[(size_t) g] = t;
                        slot[(size_t) g] = (int32_t) j;
                    }
                }
                for (size_t g = 0; g < n; ++g) {
                    if (!seen[g]) {
                        throw std::runtime_error("expert plan: layer " + std::to_string(il) +
                                                 " retier does not assign expert " + std::to_string(g));
                    }
                }
                tier_of_global[(size_t) il] = std::move(row);
                if (expert_slot.size() < blocks) expert_slot.resize(blocks);
                expert_slot[(size_t) il] = std::move(slot);
                ++retiered;
            }
        }
    }
    LLAMA_LOG_WARN("%s: expert plan %s: %d permuted, %d retiered, %d skipped; no weight was copied\n",
                   __func__, env, permuted, retiered, skipped);
}

void llama_model_hy4flash::load_arch_tensors(llama_model_loader & ml) {
    // sized before the base table runs, because that is where on_expert_stack records every stack it creates
    tier_stacks.assign((size_t) hparams.n_layer_all, {});

    llama_model_hy_v4::load_arch_tensors(ml);

    const int64_t n_embd  = hparams.n_embd;
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t latent  = expert_in_embd();
    const int64_t idx     = hparams.indexer_head_size;
    const int64_t ple_enb = 96;

    for (int i = 0; i < (int) hparams.n_layer_all; ++i) {
        create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {latent, n_embd}, TENSOR_NOT_REQUIRED);
        create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, latent}, TENSOR_NOT_REQUIRED);

        create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_APE,   "weight", i), {idx, 4}, TENSOR_NOT_REQUIRED);
        create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_NORM,  "weight", i), {idx}, TENSOR_NOT_REQUIRED);
        create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_GATE,  "weight", i), {idx, idx}, TENSOR_NOT_REQUIRED);
        create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_VALUE, "weight", i), {idx, idx}, TENSOR_NOT_REQUIRED);

        create_tensor(tn(LLM_TENSOR_POST_ATTENTION_NORM, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        create_tensor(tn(LLM_TENSOR_POST_FFW_NORM,       "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);

        if (std::find(engram_layer_list.begin(), engram_layer_list.end(), i) != engram_layer_list.end()) {
            create_tensor(tn(LLM_TENSOR_ENGRAM_KV,          "weight", i), {n_embd/2, 15360}, TENSOR_NOT_REQUIRED);
            create_tensor(tn(LLM_TENSOR_ENGRAM_KV_B,        "weight", i), {n_embd, 5}, TENSOR_NOT_REQUIRED);
            create_tensor(tn(LLM_TENSOR_ENGRAM_GATE,        "weight", i), {n_embd, hc}, TENSOR_NOT_REQUIRED);
            create_tensor(tn(LLM_TENSOR_ENGRAM_LOOKUP_NORM, "weight", i), {ple_enb, 16}, TENSOR_NOT_REQUIRED);
            create_tensor(tn(LLM_TENSOR_ENGRAM_PRE_GAMMA,   "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
            create_tensor(tn(LLM_TENSOR_ENGRAM_HC_SCALE,    "weight", i), {n_embd, hc}, TENSOR_NOT_REQUIRED);
        }
    }

    // create_tensor returns the tensor it made; the draft block's four are stored on the layer like every other architecture does,
    // otherwise the graph finds them null even though the file has them and the loader answered.
    for (uint32_t i = (uint32_t) hparams.n_layer(); i < hparams.n_layer_all; ++i) {
        auto & layer = layers[i];
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, TENSOR_NOT_REQUIRED);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
    }
}

// Resolves the companion pack's five Engram tensors and the PLE arrays the hash needs.  Everything is read through the gguf
// metadata rather than the loader's typed helpers: the multipliers exceed 32 bits, and the head arrays are stored in a
// narrow integer type the helpers reject.
bool llama_model_hy4flash::engram_resolve(llama_model_loader & ml) const {
    if (engram.ready) {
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
            ple_multipliers.assign(mult.begin(), mult.end());
        }
        // the pad token is a scalar, not an array
        {
            const int kid = gguf_find_key(ml.metadata, "hy_v4_flash.engram.pad_token_id");
            if (kid >= 0 && gguf_get_kv_type(ml.metadata, kid) == GGUF_TYPE_UINT32) {
                engram_pad = (int32_t) gguf_get_val_u32(ml.metadata, kid);
            }
        }
        int64_t v = 0;
        if (gguf_find_key(ml.metadata, "hy_v4_flash.ple.ngram_size") >= 0) {
            v = (int64_t) gguf_get_val_u32(ml.metadata, gguf_find_key(ml.metadata, "hy_v4_flash.ple.ngram_size"));
            ple_ngram = (int32_t) v;
        }
        if (gguf_find_key(ml.metadata, "hy_v4_flash.ple.heads_per_ngram") >= 0) {
            v = (int64_t) gguf_get_val_u32(ml.metadata, gguf_find_key(ml.metadata, "hy_v4_flash.ple.heads_per_ngram"));
            ple_heads = (int32_t) v;
        }
    }

    // the companion is the backbone's sibling: the same name with the shard number replaced
    if (companion.empty()) {
        const std::string & backbone = ml.files.empty() ? std::string() : ml.files[0]->path();
        std::string path = backbone;
        const size_t pos = path.rfind("-00001-of-");
        if (pos != std::string::npos) {
            path.replace(pos, std::string("-00001-of-").size(), "-00002-of-");
        }
        if (path != backbone) {
            companion = path;
        }
    }

    if (const char * external = std::getenv("STRATA_PLE_FILE")) {
        if (external[0] != '\0') {
            companion = external;
        }
    }
    if (companion.empty()) {
        LLAMA_LOG_WARN("%s: no companion path, the Engram lookup stays off\n", __func__);
        return false;
    }
    if (engram_compressed::is_container(companion)) {
        engram.z = engram_compressed::open(companion);
        if (engram.z != nullptr) {
            LLAMA_LOG_INFO("%s: %s: block-compressed Engram container, %u B blocks\n", __func__, companion.c_str(),
                           engram.z->block_bytes);
        }
    }

    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx      = nullptr;
    gguf_context * g = gguf_init_from_file(companion.c_str(), gp);
    if (g == nullptr) {
        LLAMA_LOG_WARN("%s: cannot open %s\n", __func__, companion.c_str());
        return false;
    }

    // the Engram block types take their scale from exp(lo + q*(hi-lo)/255), and the range lives in this file; without it
    // the converters return zeros for every row
    {
        const int klo = gguf_find_key(g, "hy4f.engram.scale_lo");
        const int khi = gguf_find_key(g, "hy4f.engram.scale_hi");
        if (klo >= 0 && khi >= 0) {
            const float lo = gguf_get_val_f32(g, klo);
            const float hi = gguf_get_val_f32(g, khi);
            ggml_hy4c_set_engram_range(lo, hi);
            LLAMA_LOG_WARN("%s: engram scale range %.6f..%.6f\n", __func__, lo, hi);
        }
    }

    std::vector<uint64_t> off, voc;
    read_ints(g, "hy_v4_flash.ple.head_offsets",    off);
    read_ints(g, "hy_v4_flash.ple.head_vocab_sizes", voc);
    ple_head_off.assign(off.begin(), off.end());
    ple_head_vocab.assign(voc.begin(), voc.end());

    // The index's top two bits are 0 low, 1 high, 2 hot, 3 warm: sampling four thousand entries and checking each
    // against the four row counts leaves that assignment with no row beyond a table and every other with some.
    static const char * names[4] = { "engram_low.weight", "engram_high.weight", "engram_hot.weight", "engram_warm.weight" };
    for (int t = 0; t < 4; ++t) {
        const int64_t tid = gguf_find_tensor(g, names[t]);
        if (tid < 0) {
            continue;
        }
        engram.off_table[t] = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);

        // the pack writes its own type ids, which the reader remaps for the backbone; the same mapping applies here
        int32_t file_type = (int32_t) gguf_get_tensor_type(g, tid);
        switch (file_type) {
            case 148: file_type = GGML_TYPE_ENGRAM_Q4B12; break;
            case 149: file_type = GGML_TYPE_ENGRAM_Q6B12; break;
            case 150: file_type = GGML_TYPE_ENGRAM_Q2B12; break;
            case 43:  file_type = GGML_TYPE_F8_E4M3;      break;
            default: break;
        }
        engram.type[t]      = (ggml_type) file_type;
        engram.row_bytes[t] = ggml_row_size(engram.type[t], 96);
        engram.rows[t]      = (size_t) gguf_get_tensor_ne(g, tid)[1];

        LLAMA_LOG_WARN("%s: tier %d file type %d -> %s, row %zu\n", __func__, t,
                (int) gguf_get_tensor_type(g, tid), ggml_type_name(engram.type[t]), engram.row_bytes[t]);
    }

    const int64_t iid = gguf_find_tensor(g, "engram_index");
    if (iid >= 0) {
        engram.off_index = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, iid);
    }

    gguf_free(g);

    engram.ready = engram.off_index != 0 && engram.row_bytes[0] != 0 && !ple_multipliers.empty();

    LLAMA_LOG_WARN("%s: engram ready %d, ngram %d, heads %d, multipliers %zu, head offsets %zu, head vocab %zu, pad %d\n",
            __func__, (int) engram.ready, ple_ngram, ple_heads, ple_multipliers.size(), ple_head_off.size(),
            ple_head_vocab.size(), engram_pad);

    return engram.ready;
}

bool llama_model_hy4flash::engram_read(size_t offset, void * dst, size_t n) const {
    if (engram.z) {
        return engram.z->read_at_original(offset, n, (uint8_t *) dst);
    }
    if (engram.fp == nullptr) {
        return false;
    }
#if defined(_WIN32)
    if (_fseeki64(engram.fp, (long long) offset, SEEK_SET) != 0) {
        return false;
    }
#else
    if (fseek(engram.fp, (long) offset, SEEK_SET) != 0) {
        return false;
    }
#endif
    return fread(dst, 1, n, engram.fp) == n;
}

bool llama_model_hy4flash::engram_rows(int layer_slot, const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & prev, std::vector<float> & out) const {
    if (!engram.ready) {
        return false;
    }
    if (layer_slot < 0 || layer_slot >= (int) (ple_multipliers.size()/3)) {
        return false;
    }

    // The shard is opened once.  `--ple-io direct` (the engine's default) means an unbuffered handle and the ring; any
    // failure there, and `--ple-io ram`, keep the buffered stdio path the reader had before.
    if (!engram.io_tried) {
        engram.io_tried = true;
        if (engram_direct_requested()) {
            auto io = std::make_shared<engram_file::reader>();
            if (io->open(companion, true)) {
                engram.io = std::move(io);
            }
        } else {
            LLAMA_LOG_WARN("%s: --ple-io ram: the Engram rows are read through buffered stdio\n", __func__);
        }
    }
    const auto ensure_fp = [&]() -> bool {
        if (engram.fp == nullptr) {
            engram.fp = fopen(companion.c_str(), "rb");
        }
        return engram.fp != nullptr;
    };
    bool use_direct = engram.io != nullptr && engram.io->ok();
    if (!use_direct && !ensure_fp()) {
        return false;
    }

    const int n_gram = ple_ngram;
    const int n_head = ple_heads;
    const int n_cols = 2*n_head;

    out.assign(tokens.size()*1536u, 0.0f);

    const uint64_t * mult = ple_multipliers.data() + (size_t) layer_slot*n_gram;
    const uint32_t * voc  = ple_head_vocab.data()  + (size_t) layer_slot*n_cols;
    const uint32_t * offs = ple_head_off.data()    + (size_t) layer_slot*n_cols;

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

    for (size_t i = 0; i < tokens.size(); ++i) {
        uint64_t tk[4] = { 0, 0, 0, 0 };
        tk[0] = (uint64_t) tokens[i];
        for (int s = 1; s < n_gram; ++s) {
            const llama_token t = have_prev ? prev[i*(size_t) n_prev + (size_t) (n_prev - s)] : LLAMA_TOKEN_NULL;
            tk[s] = t < 0 ? (uint64_t) engram_pad : (uint64_t) t;
        }

        uint64_t rolling = tk[0]*mult[0];
        for (int o = 1; o < n_gram; ++o) {
            rolling ^= tk[o]*mult[o];
            for (int h = 0; h < n_head; ++h) {
                const int col = (o - 1)*n_head + h;
                const uint64_t row = rolling % voc[col] + offs[col];
                lookups.push_back({ engram.off_index + row*4 });
            }
        }
    }

    // The index entries.  A failed direct batch disables the reader and these are re-read through stdio; an entry the
    // stdio path cannot read leaves the zero column the old loop produced.
    std::vector<uint32_t> entries(lookups.size(), 0);
    std::vector<uint8_t>  entry_ok(lookups.size(), 0);
    bool entries_done = lookups.empty();
    if (use_direct && !lookups.empty()) {
        std::vector<engram_file::reader::request> reqs(lookups.size());
        for (size_t k = 0; k < lookups.size(); ++k) {
            reqs[k] = { lookups[k].off, 4, &entries[k] };
        }
        entries_done = engram.io->read_all(reqs.data(), reqs.size());
        use_direct = use_direct && entries_done && engram.io->ok();
    }
    if (entries_done) {
        std::fill(entry_ok.begin(), entry_ok.end(), (uint8_t) 1);
    } else {
        if (!ensure_fp()) {
            return false;
        }
        for (size_t k = 0; k < lookups.size(); ++k) {
            entry_ok[k] = engram_read(lookups[k].off, &entries[k], 4) ? (uint8_t) 1 : (uint8_t) 0;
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
        if (tier > 3 || engram.row_bytes[tier] == 0 || lrow >= engram.rows[tier]) {
            continue;
        }
        rows.push_back({ k, tier, lrow, engram.off_table[tier] + lrow*engram.row_bytes[tier], engram.row_bytes[tier] });
    }

    std::vector<uint8_t> raw(rows.size()*96u, 0);   // the widest Engram row is 96 bytes
    std::vector<uint8_t> row_ok(rows.size(), 0);
    bool rows_done = rows.empty();
    if (use_direct && !rows.empty()) {
        std::vector<engram_file::reader::request> reqs(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            reqs[r] = { rows[r].off, rows[r].bytes, raw.data() + r*96u };
        }
        rows_done = engram.io->read_all(reqs.data(), reqs.size());
    }
    if (rows_done) {
        std::fill(row_ok.begin(), row_ok.end(), (uint8_t) 1);
    } else {
        if (!ensure_fp()) {
            return false;
        }
        for (size_t r = 0; r < rows.size(); ++r) {
            row_ok[r] = engram_read(rows[r].off, raw.data() + r*96u, rows[r].bytes) ? (uint8_t) 1 : (uint8_t) 0;
        }
    }

    int64_t n_row_ok = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (!row_ok[r]) {
            continue;
        }
        const int tier = rows[r].tier;

        float v[96];
        const ggml_type_traits * tr = ggml_get_type_traits(engram.type[tier]);
        if (tr == nullptr || tr->to_float == nullptr) {
            continue;
        }
        tr->to_float(raw.data() + r*96u, v, 96);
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
        static const bool no_lookup_norm = [] {
            const char * e = std::getenv("STRATA_HY4_ENGRAM_NO_LOOKUP_NORM");
            return e != nullptr && e[0] != '0';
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
        const bool io_direct = engram.io != nullptr && engram.io->ok();
        const engram_file::reader::stats io_stats = engram.io != nullptr ? engram.io->get_stats()
                                                                        : engram_file::reader::stats{};
        LLAMA_LOG_WARN("%s: entries %lld, rows %lld, %s, ring %.2f MiB, lookahead %zu, hits %llu of %llu requests, "
                "reads %llu (%.2f MiB), index off %zu, row bytes %zu %zu %zu %zu\n", __func__,
                (long long) n_entry_ok, (long long) n_row_ok, io_direct ? "direct I/O" : "buffered stdio",
                io_direct ? (double) (engram_file::reader::ring_pages * engram_file::reader::page_size) / (1024.0 * 1024.0) : 0.0,
                io_direct ? engram_file::reader::lookahead : (size_t) 0,
                (unsigned long long) io_stats.hits, (unsigned long long) io_stats.reqs,
                (unsigned long long) io_stats.reads, (double) io_stats.bytes / (1024.0 * 1024.0),
                engram.off_index, engram.row_bytes[0], engram.row_bytes[1], engram.row_bytes[2], engram.row_bytes[3]);
    }
    return true;
}
