#pragma once

// A seekable, block-compressed byte table for the on-disk Engram / PLE tables.
//
// The container is written by port/tools/engram-pack.py.  It stores the original row bytes of one or more GGUF
// tensors as independent raw-DEFLATE blocks plus a per-tensor block index, so a reader can fetch one row without
// mapping or expanding the whole table.  Nothing here knows what the bytes mean: the caller supplies the row size
// from the original tensor and dequantises as before.

#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct engram_compressed {
    struct entry {
        std::string name;
        int32_t     type       = -1;
        int64_t     ne0        = 0;
        int64_t     nrows      = 0;
        size_t      row_bytes  = 0;
        uint32_t    block_rows = 0;
        uint64_t    n_blocks   = 0;
        uint64_t    data_base  = 0;
        uint64_t    index_off  = 0;
        uint64_t    src_offset = 0;    // original GGUF data offset, for absolute-offset readers such as Hy4
        std::vector<uint64_t> index;    // n_blocks + 1 offsets, relative to data_base
        // The decompressed block cache is thread-local in the reader; keeping it per entry would serialise the
        // reader pool on one mutex.
    };

    std::string path;
    uint32_t    block_bytes = 0;
    std::string format;          // the source tensor's declared payload format (Edge0 PLE: f8_e4m3)
    double      scale = 1.0;     // the source table's global scale, when it had one
    std::vector<entry> entries;
    mutable std::FILE * fp = nullptr;   // kept open across row reads
    mutable std::mutex file_mtx;        // serialises seek+read on fp; decompression runs outside it

    // null when the file is not a container or is malformed
    ~engram_compressed();

    static std::unique_ptr<engram_compressed> open(const std::string & path);
    static bool is_container(const std::string & path);

    int find(const std::string & tensor_name) const;
    const entry & at(int index) const { return entries.at((size_t) index); }

    bool read_row(int index, int64_t row, uint8_t * dst) const;
    // Map an original GGUF file offset to a row and copy up to its end; used by the Hy4 Engram reader, which
    // asks for the index entries and the 96-byte tier rows by their file offsets.
    bool read_at_original(uint64_t offset, size_t n, uint8_t * dst) const;
};
