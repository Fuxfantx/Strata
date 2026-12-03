#!/usr/bin/env python3
"""Losslessly block-compress the Engram / PLE tensors of a GGUF into a seekable container.

The container keeps the original per-row bytes; it changes neither the type nor the values.  A reader fetches one
block at a time, so the direct-I/O row readers do not have to map or expand the whole table.

    python port/tools/engram-pack.py --source ple-fp8.gguf --out ple-fp8.engram
    python port/tools/engram-pack.py --source engram.gguf --all --out engram.engram
    python port/tools/engram-pack.py --source shard-00002.gguf --tensor per_layer_token_embd.weight --out qwen.ple.engram

Only the selected tensors are copied; the source file is left untouched.  The format is documented in
port/docs/features/ENGRAM-COMPRESSION.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import os
import struct
import sys
import zlib
from pathlib import Path

MAGIC = b"SENGR1\0\0"
TRAILER = b"SENG1END"

# GGUF value type sizes for the scalar KVs; arrays/strings have their own handling.
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise SystemExit("truncated GGUF header")
    return b


def _rstr(f):
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, n).decode("utf-8", "replace")


def _skip_value(f, t):
    if t == 8:
        _rstr(f)
    elif t == 9:
        at = struct.unpack("<I", _read_exact(f, 4))[0]
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        for _ in range(n):
            _skip_value(f, at)
    else:
        _read_exact(f, _SCALAR[t])


def read_tensors(path: Path):
    """Return (file_size, data_start, tensors, meta), meta = {ple.format, ple.scale}."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise SystemExit(f"{path}: unsupported GGUF version {version}")
        meta = {}
        for _ in range(n_kv):
            key = _rstr(f)
            t = struct.unpack("<I", _read_exact(f, 4))[0]
            if t in (6, 4) and key in ("strata.ple.scale", "strata.ple.format"):
                raw = _read_exact(f, 4)
                meta[key] = struct.unpack("<f", raw)[0] if t == 6 else struct.unpack("<I", raw)[0]
            elif t == 8 and key == "strata.ple.format":
                meta[key] = _rstr(f)
            else:
                _skip_value(f, t)
        raw = []
        for _ in range(n_tensors):
            name = _rstr(f)
            nd = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, _read_exact(f, 8 * nd)))
            ttype = struct.unpack("<I", _read_exact(f, 4))[0]
            off = struct.unpack("<Q", _read_exact(f, 8))[0]
            raw.append((name, ttype, dims, off))
        data_start = (f.tell() + 31) // 32 * 32
        size = path.stat().st_size
    # The tensor data region is ordered by offset; the distance to the next offset is its byte count.  This is
    # exact even for the custom CSQ/VQ/Engram types, whose row size the Python reader does not know.
    ordered = sorted(range(len(raw)), key=lambda i: raw[i][3])
    out = []
    for at, i in enumerate(ordered):
        name, ttype, dims, off = raw[i]
        end = raw[ordered[at + 1]][3] if at + 1 < len(ordered) else size - data_start
        nbytes = end - off
        if nbytes < 0:
            raise SystemExit(f"{path}: tensor {name} has a negative byte range")
        out.append((name, ttype, dims, data_start + off, nbytes))
    return size, data_start, out, meta


def select(tensors, want, all_tensors):
    if all_tensors:
        return list(tensors)
    if not want:
        want = ["*engram*", "*per_layer_token_embd*", "*ple*"]
    got = []
    for t in tensors:
        if any(fnmatch.fnmatch(t[0], p) or p in t[0] for p in want):
            got.append(t)
    # a name that matches nothing is an error, not a silent empty container
    for p in want:
        if not any(fnmatch.fnmatch(t[0], p) or p in t[0] for t in tensors):
            raise SystemExit(f"no tensor matches {p!r}")
    return got


def _compress_block(raw: bytes, level: int) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, -15)
    return c.compress(raw) + c.flush()


def write_container(src: Path, dst: Path, tensors, block_bytes: int, fmt: bytes, scale: float,
                    keep_header: bool = False, jobs: int = 1, level: int = 6) -> None:
    with open(src, "rb") as f, open(dst, "wb") as o:
        if keep_header:
            # The Hy4 Engram resolver opens the companion as a GGUF header; keeping the original header prefix lets it
            # read the tensor table while every row read goes through this container.
            size, data_start, _all, _meta = read_tensors(src)
            f.seek(0)
            o.write(f.read(data_start))
        else:
            o.write(b"\0" * 24)  # header placed at the end; this is only a placeholder
        entries = []
        for name, ttype, dims, data_off, nbytes in tensors:
            nrows = 1
            for d in dims[1:]:
                nrows *= int(d)
            if nrows <= 0 or nbytes <= 0 or nbytes % nrows != 0:
                raise SystemExit(f"{name}: {nbytes} bytes do not split into {nrows} rows")
            row_bytes = nbytes // nrows
            block_rows = max(1, block_bytes // max(1, row_bytes))
            n_blocks = (nrows + block_rows - 1) // block_rows
            data_base = o.tell()
            offsets = [0]
            raw_max = 0
            comp_total = 0
            f.seek(data_off)
            # Every block is an independent raw-DEFLATE stream, so the expensive part parallelises perfectly while the
            # output stays in row order (and the reader stays the single-threaded block inflater).  The queue keeps at
            # most two waves in memory, so a 47 GB table does not become a pile of unflushed block buffers.
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
                pending = []
                for b in range(n_blocks):
                    rows = min(block_rows, nrows - b * block_rows)
                    raw = f.read(rows * row_bytes)
                    if len(raw) != rows * row_bytes:
                        raise SystemExit(f"{name}: short read in source")
                    raw_max = max(raw_max, len(raw))
                    pending.append(pool.submit(_compress_block, raw, level))
                    if len(pending) >= max(2, jobs * 2):
                        blob = pending.pop(0).result()
                        comp_total += len(blob)
                        o.write(blob)
                        offsets.append(offsets[-1] + len(blob))
                    if (b + 1) % 65536 == 0:
                        print(f"  {name}: {b + 1:,}/{n_blocks:,} blocks", flush=True)
                for fut in pending:
                    blob = fut.result()
                    comp_total += len(blob)
                    o.write(blob)
                    offsets.append(offsets[-1] + len(blob))
            index_off = o.tell()
            for v in offsets:
                o.write(struct.pack("<Q", v))
            entries.append((name, ttype, dims[0], nrows, row_bytes, block_rows, n_blocks, data_base, index_off,
                            data_off, raw_max, comp_total))
            print(f"{name}: {nrows:,} rows x {row_bytes} B, {n_blocks:,} blocks, "
                  f"{nbytes / 2**30:.3f} GiB -> {comp_total / 2**30:.3f} GiB")

        header_off = o.tell()
        o.write(MAGIC)
        # Optional decode metadata for the Edge0 PLE container: the original GGUF declared its payload as f8_e4m3
        # and a global scale.  Qwen IQ4_NL and Hy4's custom row types carry no such fields.
        o.write(struct.pack("<IIII", 1, len(entries), block_bytes, len(fmt)))
        o.write(struct.pack("<d", scale))
        o.write(fmt)
        for name, ttype, ne0, nrows, row_bytes, block_rows, n_blocks, data_base, index_off, src_off, raw_max, comp_total in entries:
            nb = name.encode("utf-8")
            o.write(struct.pack("<I", len(nb)))
            o.write(nb)
            o.write(struct.pack("<IQQQIIQQQQ", ttype, ne0, nrows, row_bytes, block_rows, 0, n_blocks, data_base, index_off, src_off))
        header_len = o.tell() - header_off
        # move the leading placeholder out of the way: the data starts at 24, so shift is not needed if we keep it.
        o.write(TRAILER)
        o.write(struct.pack("<QQ", header_off, header_len))


def verify(src: Path, dst: Path, tensors, full: bool = False) -> bool:
    """Check the trailer, and with `full` inflate every block back against its source bytes.

    The structural check is cheap and always runs.  The full check is what makes deleting the source safe on an
    installed pack: it catches a wrong row size, a short block, or a stale index before the original is removed.
    """
    with open(dst, "rb") as f:
        f.seek(-24, 2)
        if f.read(8) != TRAILER:
            return False
        header_off, header_len = struct.unpack("<QQ", f.read(16))
        if header_off + header_len != dst.stat().st_size - 24:
            return False
        if not full:
            return True
        f.seek(header_off)
        magic = f.read(8)
        if magic != MAGIC:
            return False
        version, n_tensors, block_bytes, fmt_len = struct.unpack("<IIII", f.read(16))
        f.read(8)  # scale
        f.read(fmt_len)
        entries = []
        for _ in range(n_tensors):
            n = struct.unpack("<I", f.read(4))[0]
            name = f.read(n).decode("utf-8")
            (ttype, ne0, nrows, row_bytes, block_rows, _pad, n_blocks, data_base, index_off,
             src_off) = struct.unpack("<IQQQIIQQQQ", f.read(68))
            entries.append((name, ttype, nrows, row_bytes, block_rows, n_blocks, data_base, index_off, src_off))
    with open(src, "rb") as sf, open(dst, "rb") as df:
        for name, _ttype, nrows, row_bytes, block_rows, n_blocks, data_base, index_off, src_off in entries:
            df.seek(index_off)
            offsets = [struct.unpack("<Q", df.read(8))[0] for _ in range(n_blocks + 1)]
            for b in range(n_blocks):
                rows = min(block_rows, nrows - b * block_rows)
                sf.seek(src_off + b * block_rows * row_bytes)
                raw = sf.read(rows * row_bytes)
                df.seek(data_base + offsets[b])
                blob = df.read(offsets[b + 1] - offsets[b])
                got = zlib.decompress(blob, -15)
                if got != raw:
                    print(f"verification failed: {name} block {b}", file=sys.stderr)
                    return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, type=Path, help="the GGUF that holds the table")
    ap.add_argument("--out", type=Path, help="the .engram container (default: <source>.engram)")
    ap.add_argument("--tensor", action="append", default=[], help="tensor name / glob (repeatable)")
    ap.add_argument("--all", action="store_true", help="copy every tensor in the source")
    ap.add_argument("--block-bytes", type=int, default=65536, help="target raw bytes per block (default 65536; lower values trade ratio for finer random reads)")
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1),
                    help="compression threads (default: every logical CPU)")
    ap.add_argument("--level", type=int, default=6, choices=range(1, 10), help="DEFLATE level (default 6)")
    ap.add_argument("--keep-header", action="store_true",
                    help="keep the source GGUF header prefix (Hy4 reads its tensor table from it)")
    ap.add_argument("--format", default="", help="override the container payload format (e.g. f8_e4m3)")
    ap.add_argument("--scale", type=float, default=0.0, help="override the global payload scale")
    ap.add_argument("--dry-run", action="store_true", help="print the selection and savings, write nothing")
    ap.add_argument("--verify", action="store_true", help="inflate every block and compare it with the source")
    args = ap.parse_args()

    _size, _data_start, all_tensors, meta = read_tensors(args.source)
    chosen = select(all_tensors, args.tensor, args.all)
    if args.dry_run:
        total = sum(t[4] for t in chosen)
        print(f"{len(chosen)} tensor(s), {total / 2**30:.3f} GiB raw; compression ratio reported per tensor when written")
        return 0
    dst = args.out or Path(str(args.source) + ".engram")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format or str(meta.get("strata.ple.format", "")) or ""
    scale = args.scale or float(meta.get("strata.ple.scale", 0.0) or 0.0)
    write_container(args.source, dst, chosen, args.block_bytes, fmt.encode("utf-8"), scale, args.keep_header,
                    args.jobs, args.level)
    if not verify(args.source, dst, chosen, args.verify):
        print("container verification failed", file=sys.stderr)
        return 1
    print(f"wrote {dst} ({dst.stat().st_size / 2**30:.3f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
