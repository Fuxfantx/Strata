# Engram / PLE lossless block compression

*Status: the container, the packer, the three readers and the front-end install path are wired.  The tables stay
byte-identical; only their on-disk representation changes.  The PLE second quantization is not part of this change.*

## 1. What is compressed

| family | on-disk table | row | before |
| --- | --- | ---: | ---: |
| Qwen3.8-Flash-Next | `per_layer_token_embd.weight` in shard 2 (type 20, IQ4_NL) | 90 B | 26.82 GB |
| Hy4 / Hy4c | the Engram companion shard (`engram_low/high/hot/warm`, index) | 4–96 B | 22.92 GB |
| Edge0 120B / 145B | `ple-fp8.gguf` (FP8 E4M3 in an I8 container) | 160 B | 47.68 GiB / 51.2 GB |

The table is read one row at a time and is never fully resident; compression is therefore block based, not a
whole-file archive.  A block is a run of rows whose raw bytes are compressed with raw DEFLATE (miniz on the reader
side, Python `zlib` in the packer).  Every block gets an entry in a per-tensor offset table, so a row fetch seeks to
one block, inflates it, and copies the row.

## 2. Container format (`SENGR1`)

```
compressed blocks       one independent raw-DEFLATE stream per block
per-tensor index        u64 offsets[n_blocks + 1], relative to data_base
header (at the end)     magic "SENGR1\0\0", version, n_tensors, block_bytes,
                        format string (f8_e4m3 or empty), global scale,
                        per tensor: name, type, ne0, nrows, row_bytes, block_rows,
                                   n_blocks, data_base, index_off, src_offset
trailer                 "SENG1END", header_off, header_len
```

`src_offset` is the tensor's byte offset in the original GGUF.  Hy4's reader asks for **file offsets** (four-byte
index entries and 96-byte tier rows), so it needs that mapping; Qwen/Edge0 ask by row number.

`--keep-header` copies the original GGUF header prefix before the blocks.  Qwen and Hy4 need this: their model code
still reads tensor names and shapes from the companion GGUF header, even though every row comes from the container.
Edge0's PLE is opened directly by `llama-ple-disk` and does not need the prefix.

## 3. Tools

```text
python port/tools/engram-pack.py --source ple-fp8.gguf --out ple-fp8.engram \
       --tensor per_layer_token_embd.weight

python port/tools/engram-pack.py --source shard-00002.gguf --out shard-00002.engram \
       --tensor per_layer_token_embd.weight --keep-header

python port/tools/engram-pack.py --source engram.gguf --out engram.engram --keep-header
```

`terminal/tools/engram_pack.py` is the packaged copy the installer runs, with `--verify` (inflate every block and
compare it with the source) before the original is removed.  It selects `*engram*` and `*per_layer_token_embd*` by
default; `--all` copies every tensor (the Hy4 companion carries all of its Engram tensors); `--dry-run` prints the
selection without writing.

Dependency footprint: the reader links **only `miniz_tinfl.c`** (inflate; `miniz_common.h`, `miniz_export.h` and
`miniz_tinfl.h` are the headers), not miniz's zlib/tdef/zip surface and not a system zlib.  The packer is Python
stdlib `zlib` plus a bounded `ThreadPoolExecutor`; there is no zstd, LZ4 or native compressor in the install.  No
standalone test binary is built; the installer runs the packer with --verify.

Measured compression on 64 MiB of the Edge0 table: **zlib level 6 = 1.218× (17.9% smaller)**, 4 KiB-block average
**1.201×**, byte entropy **6.49 bit/byte** (ideal ≈1.23×).  Expected sizes: Qwen **~22 GB**, Hy4 **~19 GB**, Edge0
**~42 GB**; the exact number is printed per tensor.

Blocks are independent, so the packer compresses them on every logical CPU (--jobs, default os.cpu_count()); the
reader is unchanged and still inflates one block at a time.  On this machine (Snapdragon X2 Elite Extreme, 18 logical
cores), a 0.5 GiB, 47-tensor test table took **14.2 s with one thread and 1.9 s with 18** (7.4×) at the same
**520,279,262-byte** output.  --level is 6 by default; level 4–6 are the useful range for this data.  A portable GPU
DEFLATE is not worth adding here: the block loop already saturates the CPU, and the formats that map well to a GPU
(LZ4) lose much more ratio than they gain in a one-time install.

## 4. Reader paths

- **Edge0**: `llama-ple-disk_open` detects the container by its trailer, reads the tensor metadata and FP8
  format/scale from the header, and `read_row` goes through `engram_compressed`.
- **Qwen3.8**: `--ple-gguf` publishes `STRATA_PLE_FILE`; `llama_model_loader` skips a missing PLE-only shard when
  that variable is set, and `qwen4exp` opens the container through the same `llama-ple-disk` path.  The compressed
  file keeps the GGUF header, so the tokenizer/size discovery can still parse it.
- **Hy4**: `engram_resolve` uses `STRATA_PLE_FILE` when given (otherwise its sibling), opens the container, and
  `engram_read` maps an original file offset to `(tensor, row)` through `src_offset` and `read_at_original`.
  The GGUF header prefix is what keeps the existing tensor-name/shape resolution unchanged.

## 5. Front-end workflow

`terminal/setup.py` compresses after a successful download/import and before writing the run config:

- **Edge0** (`install_pack_family`): compresses `ple-fp8.gguf` without a header, deletes the source only after the
  container exists, adds `--ple-gguf <container>`; a re-run sees `.engram` and does not download the 47 GB source
  again.
- **Qwen3.8**: compresses the PLE shard with `--keep-header`, deletes the shard, and the existing `--ple-gguf`
  argument points at the container; the loader's missing-PLE-shard path is what makes the deletion safe.
- **Hy4 import**: compresses the Engram companion with `--keep-header`, deletes it, adds `--ple-gguf <container>`;
  `find_imported_companion` also finds the `.engram` on a later run.

`STRATA_NO_ENGRAM_COMPRESS=1` disables the step for a machine that cannot spare the temporary copy.  The source is
never removed before the container is non-empty; a failed compression leaves the original and the ordinary path.

## 6. What is not done here

- The container reads through a buffered seek + inflate block cache.  It streams blocks and never maps the whole
  table, but it is not the 4 KiB Ring DIO path used by an uncompressed Engram shard.
- No quality test is needed for values (the bytes are identical), but a full **SHA-256 after decompression** on a
  production install is still a gate; the packer verifies the container structure and the install keeps the
  original until the container has been written.
- Hy4's compressed path is wired through `src_offset`; Qwen's missing-shard path depends on `--ple-gguf` being
  present in the run config.  Both are covered by the `MEMORY-BUDGET.md`-style log lines when a model is started.
