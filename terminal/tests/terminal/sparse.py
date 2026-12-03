"""Files that have a size but no bytes behind most of it.

The tests that only need a file's *size* (a 22.8 GB model, a 899 MB picture reader) used ``f.truncate(size)``.  On Windows that
writes the extension out: 22.8 GB took 38 to 104 s here and left 22.8 GB on the disk, twice in one run of
test_progress_words.py.  A sparse file is what those tests say they make, and what this makes: on NTFS the file is marked sparse
(FSCTL_SET_SPARSE) and its size is set by writing the last byte, which allocates no clusters; on POSIX seek + write makes it
sparse already.  The file still reports the full size to ``stat()`` and a reader still sees ``head`` at its start.
"""
import os
from pathlib import Path

FSCTL_SET_SPARSE = 0x000900C4


def _mark_sparse(stream) -> None:
    """Tell NTFS that this file may have holes (no elevation needed, unlike fsutil's setflag)."""
    import ctypes
    import msvcrt

    handle = msvcrt.get_osfhandle(stream.fileno())
    returned = ctypes.c_uint32(0)
    if not ctypes.windll.kernel32.DeviceIoControl(
            ctypes.c_void_p(handle), FSCTL_SET_SPARSE, None, 0, None, 0,
            ctypes.byref(returned), None):
        raise ctypes.WinError()


def make_sparse(path, size: int, head: bytes = b"") -> Path:
    """Create ``path`` with exactly ``size`` bytes: ``head`` at the start, nothing written for the rest. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if size < len(head):
        raise ValueError("size %d is smaller than the %d header bytes" % (size, len(head)))
    with open(path, "wb") as stream:
        if head:
            stream.write(head)
        if size > len(head):
            if os.name == "nt":
                _mark_sparse(stream)
            stream.seek(size - 1)
            stream.write(b"\0")
    return path
