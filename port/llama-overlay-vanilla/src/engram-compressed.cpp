#include "engram-compressed.h"

#include "miniz_tinfl.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace {

constexpr char kMagic[8]    = { 'S','E','N','G','R','1','\0','\0' };
constexpr char kTrailer[8]  = { 'S','E','N','G','1','E','N','D' };

bool read_exact(FILE * f, void * dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

bool read_u32(FILE * f, uint32_t & v) {
    uint8_t b[4];
    if (!read_exact(f, b, sizeof(b))) return false;
    v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    return true;
}

bool read_u64(FILE * f, uint64_t & v) {
    uint8_t b[8];
    if (!read_exact(f, b, sizeof(b))) return false;
    v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
    return true;
}

bool seek(FILE * f, uint64_t off) {
    return _fseeki64(f, (long long) off, SEEK_SET) == 0;
}

} // namespace

engram_compressed::~engram_compressed() {
    if (fp != nullptr) {
        std::fclose(fp);
        fp = nullptr;
    }
}

bool engram_compressed::is_container(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    bool ok = false;
    if (_fseeki64(f, 0, SEEK_END) == 0) {
        const long long fsize = _ftelli64(f);
        char trailer[8] = {};
        if (fsize >= 24 && seek(f, (uint64_t) fsize - 24) && read_exact(f, trailer, 8) &&
            std::memcmp(trailer, kTrailer, 8) == 0) {
            ok = true;
        }
    }
    std::fclose(f);
    return ok;
}

std::unique_ptr<engram_compressed> engram_compressed::open(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return nullptr;
    auto out = std::unique_ptr<engram_compressed>(new engram_compressed());
    out->path = path;
    bool ok = false;
    do {
        if (_fseeki64(f, 0, SEEK_END) != 0) break;
        const long long fsize = _ftelli64(f);
        if (fsize < 24) break;
        if (!seek(f, (uint64_t) fsize - 24)) break;
        char trailer[8];
        uint64_t header_off = 0, header_len = 0;
        if (!read_exact(f, trailer, 8) || std::memcmp(trailer, kTrailer, 8) != 0) break;
        if (!read_u64(f, header_off) || !read_u64(f, header_len)) break;
        if (header_off > (uint64_t) fsize || header_len > (uint64_t) fsize ||
            header_off + header_len > (uint64_t) fsize) break;
        if (!seek(f, header_off)) break;
        char magic[8];
        uint32_t version = 0, n_tensors = 0, block_bytes = 0, fmt_len = 0;
        if (!read_exact(f, magic, 8) || std::memcmp(magic, kMagic, 8) != 0) break;
        if (!read_u32(f, version) || version != 1) break;
        if (!read_u32(f, n_tensors) || !read_u32(f, block_bytes) || !read_u32(f, fmt_len)) break;
        if (n_tensors == 0 || n_tensors > 4096 || block_bytes == 0 || fmt_len > 64) break;
        uint64_t scale_bits = 0;
        if (!read_u64(f, scale_bits)) break;
        std::memcpy(&out->scale, &scale_bits, sizeof(double));
        out->format.resize(fmt_len);
        if (fmt_len && !read_exact(f, out->format.data(), fmt_len)) break;
        out->block_bytes = block_bytes;
        bool header_ok = true;
        for (uint32_t i = 0; i < n_tensors && header_ok; ++i) {
            uint32_t name_len = 0;
            entry e;
            if (!read_u32(f, name_len) || name_len == 0 || name_len > (1u << 20)) { header_ok = false; break; }
            e.name.resize(name_len);
            if (!read_exact(f, e.name.data(), name_len)) { header_ok = false; break; }
            uint32_t type = 0;
            uint64_t ne0 = 0, nrows = 0, row_bytes = 0, n_blocks = 0, data_base = 0, index_off = 0, src_offset = 0;
            uint32_t block_rows = 0, pad = 0;
            if (!read_u32(f, type) || !read_u64(f, ne0) || !read_u64(f, nrows) || !read_u64(f, row_bytes) ||
                !read_u32(f, block_rows) || !read_u32(f, pad) || !read_u64(f, n_blocks) ||
                !read_u64(f, data_base) || !read_u64(f, index_off) || !read_u64(f, src_offset)) { header_ok = false; break; }
            e.type = (int32_t) type;
            e.ne0 = (int64_t) ne0;
            e.nrows = (int64_t) nrows;
            e.row_bytes = (size_t) row_bytes;
            e.block_rows = block_rows;
            e.n_blocks = n_blocks;
            e.data_base = data_base;
            e.index_off = index_off;
            e.src_offset = src_offset;
            if (e.nrows <= 0 || e.row_bytes == 0 || e.block_rows == 0 || e.n_blocks == 0 ||
                e.n_blocks != (uint64_t) ((e.nrows + e.block_rows - 1) / e.block_rows)) { header_ok = false; break; }
            if (e.index_off + (e.n_blocks + 1) * 8 > (uint64_t) fsize) { header_ok = false; break; }
            e.index.resize((size_t) e.n_blocks + 1);
            const long long after_entry = _ftelli64(f);
            if (!seek(f, e.index_off)) { header_ok = false; break; }
            uint64_t prev = 0;
            for (uint64_t b = 0; b <= e.n_blocks; ++b) {
                uint64_t v = 0;
                if (!read_u64(f, v) || (b == 0 && v != 0) || v < prev) { header_ok = false; break; }
                prev = v;
                e.index[(size_t) b] = v;
            }
            if (!header_ok) break;
            if (!seek(f, (uint64_t) after_entry)) { header_ok = false; break; }
            out->entries.push_back(std::move(e));
        }
        ok = header_ok && out->entries.size() == n_tensors;
    } while (false);
    std::fclose(f);
    if (!ok) return nullptr;
    return out;
}

int engram_compressed::find(const std::string & tensor_name) const {
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].name == tensor_name) return (int) i;
    }
    return -1;
}

bool engram_compressed::read_row(int index, int64_t row, uint8_t * dst) const {
    if (index < 0 || (size_t) index >= entries.size()) return false;
    const entry & e = entries[(size_t) index];
    if (row < 0 || row >= e.nrows) return false;
    const int64_t block = row / (int64_t) e.block_rows;
    // One decompressed block per thread.  The PLE gather and the Hy4 row pool read different rows on several
    // threads; a single shared cache would serialise them, while this keeps each thread's 64 KiB block hot.
    struct tls_cache {
        const entry * e = nullptr;
        int64_t       block = -1;
        std::vector<uint8_t> data;
    };
    static thread_local tls_cache cache;
    if (cache.e != &e || cache.block != block) {
        const uint64_t start = e.index[(size_t) block];
        const uint64_t end   = e.index[(size_t) block + 1];
        if (end < start || end - start > (uint64_t) 1 << 31) return false;
        std::vector<uint8_t> compressed((size_t) (end - start));
        {
            std::lock_guard<std::mutex> lk(file_mtx);
            if (fp == nullptr) {
                fp = std::fopen(path.c_str(), "rb");
                if (fp == nullptr) return false;
            }
            if (!seek(fp, e.data_base + start) || !read_exact(fp, compressed.data(), compressed.size())) {
                return false;
            }
        }
        const int64_t first = block * (int64_t) e.block_rows;
        const size_t rows = (size_t) std::min<int64_t>(e.block_rows, e.nrows - first);
        const size_t raw = rows * e.row_bytes;
        cache.data.resize(raw);
        const size_t got = tinfl_decompress_mem_to_mem(cache.data.data(), raw, compressed.data(), compressed.size(), 0);
        if (got != raw) return false;
        cache.e = &e;
        cache.block = block;
    }
    const size_t within = (size_t) (row % e.block_rows) * e.row_bytes;
    if (within + e.row_bytes > cache.data.size()) return false;
    std::memcpy(dst, cache.data.data() + within, e.row_bytes);
    return true;
}

bool engram_compressed::read_at_original(uint64_t offset, size_t n, uint8_t * dst) const {
    for (size_t i = 0; i < entries.size(); ++i) {
        const entry & e = entries[i];
        const uint64_t span = (uint64_t) e.nrows * e.row_bytes;
        if (offset >= e.src_offset && offset < e.src_offset + span) {
            const uint64_t local = offset - e.src_offset;
            const int64_t row = (int64_t) (local / e.row_bytes);
            const size_t within = (size_t) (local % e.row_bytes);
            if (within + n > e.row_bytes) return false;
            std::vector<uint8_t> tmp(e.row_bytes);
            if (!read_row((int) i, row, tmp.data())) return false;
            std::memcpy(dst, tmp.data() + within, n);
            return true;
        }
    }
    return false;
}
