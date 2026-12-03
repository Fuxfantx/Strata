"""Which picture reader an engine folder gets: `strata-vision`, the one program.

`strata-vision` is llama.cpp's mtmd reader that the engine component builds beside the engine (`port/engine/CMakeLists.txt`,
`port/engine/strata-vision.cpp`): it opens the mmproj file, reads `ENC <image> <output>` lines and writes each picture's
embeddings.  Without `--gpu` it reads on the processor; with `--gpu` the tower runs on the Vulkan device.  A PC whose
driver cannot run it still has the processor, so the program is its own fallback: when the GPU start fails the server
(`serve/server.py`, `Vision`) starts the same file again without `--gpu`, with one log line and no question.

Pictures are ON by default (owner decision 2026-10-18), and the reader follows one rule: the processor under 24 GB of
graphics memory - the GPU half keeps about 1-1.4 GB that the experts would use (#2406) - and the GPU from 24 GB.  A
person can switch it per model (`--vision gpu` / `--vision cpu`, the Pictures step); what was asked for is kept.

`choose` is the whole decision; setup.py, `strata_control/pictures.py` and the launch screens call it, and
`tools/test_vision_reader.py` checks every branch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: The one picture reader this branch builds (port/engine/CMakeLists.txt): llama.cpp's mtmd on an mmproj file.  With
#: `--gpu` its tower runs on the Vulkan device, without it on the processor, so the one file is both readers.
CPU_READER = "strata-vision"

#: Owner decision 2026-10-18: pictures are ON by default, and the reader runs on the processor for a card under 24 GB
#: (the GPU half keeps about 1-1.4 GB of VRAM that the experts would use: a few % of decode, more on some PCs, #2406)
#: and on the GPU for 24 GB and above.  Owner rule 2026-11-01: the reader lives in RAM, not VRAM, so a GPU reader on
#: one card is started by the first picture and stopped when idle (serve/server.py apply_vision_defaults), with the
#: processor when the card has no room.
GPU_MIN_VRAM_GB = 23.5


def default_mode(vram_gb: float | None) -> str:
    """"cpu" or "gpu": the reader an unspecific "pictures on" gets on a card with this much memory (unknown memory: "gpu")."""
    vram = float(vram_gb or 0.0)
    return "cpu" if 0 < vram < GPU_MIN_VRAM_GB else "gpu"


def wanted(asked: str | None, vram_gb: float | None) -> str:
    """What is wanted for `asked` (None, "yes", "on", "gpu", "cpu", "no"/"none"/"off"): "gpu", "cpu" or "none".  Nothing asked and "yes" mean
    the default for this card; "gpu" and "cpu" are kept as asked."""
    a = (asked or "").lower()
    if a in ("no", "none", "off"):
        return "none"
    if a in ("gpu", "cpu"):
        return a
    return default_mode(vram_gb)


def reader_name(base: str, windows: bool) -> str:
    return base + (".exe" if windows else "")


def find(folder: Path | str, windows: bool) -> dict:
    """The reader in an engine folder: {"cpu": Path | None, "gpu": Path | None}.  One program is both - `strata-vision`
    reads on the processor and `strata-vision --gpu` on the Vulkan device - so the two keys name the same file."""
    folder = Path(folder)
    path = folder / reader_name(CPU_READER, windows)
    found = path if path.is_file() else None
    return {"cpu": found, "gpu": found}


@dataclass
class Reader:
    mode: str                     # "gpu" | "cpu" | "none"
    exe: Path | None = None       # the program the run config starts
    cpu_exe: Path | None = None   # the same program without --gpu, to fall back on when the GPU start fails (mode "gpu" only)
    note: str = ""                # one plain sentence for the setup output when it is not what was asked for


def choose(folder: Path | str, asked: str, *, windows: bool) -> Reader:
    """The reader for `asked` ("yes"/"on"/"gpu" = the best the folder has, "cpu", "no"/"none"/"off").

    The one program is the GPU reader with `--gpu` and the CPU reader without it (`cpu_exe`, the same file): a GPU start
    that fails is retried on the processor by the server, and nothing has to exist beside it."""
    asked = (asked or "").lower()
    if asked in ("no", "none", "off", ""):
        return Reader("none")
    have = find(folder, windows)
    if have["cpu"] is None:
        return Reader("none", note="this engine has no picture reader: pictures off")
    if asked == "cpu":
        return Reader("cpu", have["cpu"])
    # yes / on / gpu
    return Reader("gpu", have["gpu"], have["cpu"])


def vision_section(reader: Reader, base: dict) -> dict:
    """The run config's "vision" section for `reader` on top of `base` (mmproj, model, max_tokens ...): exe, gpu, and for the
    GPU reader the same program as the processor reader to fall back on."""
    out = dict(base)
    out["exe"] = str(reader.exe)
    out["gpu"] = reader.mode == "gpu"
    if reader.mode == "gpu" and reader.cpu_exe:
        out["cpu_exe"] = str(reader.cpu_exe)
    else:
        out.pop("cpu_exe", None)
    return out


def shared_memory_nvidia_host() -> bool:
    """Linux on Arm: the DGX Spark class (GB10: the GPU shares the system RAM, 121 GB), where the GPU reader stays loaded instead of starting with the first
    picture (owner 2026-11-11).  Measured on a Spark (IQ3_S, two starts per arm): the first picture after a start takes 0.84-0.89 s resident against 3.0-7.1 s on demand
    (the reader's start, and its context retry when the kernel has no free 2 MiB blocks), and again 2.2 s after every idle stop; the resident reader costs about 5 s of start
    time and about 1 GiB of the shared RAM, and no expert slot (every expert is resident there).  The same switch as the reader's on-demand start elsewhere: the
    reader starts with the server, before the engine; an explicit "elastic" key in the vision section wins either way."""
    import platform
    import sys
    return sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64")


#: A GPU reader's start that failed while it made its CUDA context on a Linux Arm machine with shared CPU / GPU memory (DGX Spark, GB10) is tried again.  Such a context needs
#: physically contiguous memory (2 MiB blocks); when the kernel has almost none free, ggml's cudaSetDevice answers "CUDA error: out of memory ... in function
#: ggml_cuda_init" and the reader aborts, although 20+ GiB are free.  The same start 1 to 5 s later works (the kernel compacts memory after the failed try; measured
#: on a Spark: three to five failed spawns in a row, then success: first failure to first success 9.6 to 14.6 s; one failed spawn takes 1.4 s, the pause is 1 s).  Without the
#: retry the picture reader falls back to the CPU for good (90 s for a large picture, 9.7 s against 2.0 s at 1,024 tokens on the card).
#: Bounded by time and by count: a new spawn may start only while less than CONTEXT_RETRY_BUDGET_S seconds have passed since the first spawn started (about 8 spawns at
#: 2.4 s a cycle; the five measured failures end at 12 s), and at most CONTEXT_RETRIES retries (fast attempts).  The worst wait before the CPU reader takes over is the
#: budget plus the last failed spawn, about 19.5 to 20 s.
CONTEXT_RETRIES = 12
CONTEXT_RETRY_WAIT_S = 1.0
CONTEXT_RETRY_BUDGET_S = 18.0


def retry_gpu_start(*, linux: bool, arm: bool, text: str, retries_done: int, next_start_s: float = 0.0) -> bool:
    """Should a failed GPU reader start be tried again?  Only for the context failure ("out of memory" in ggml_cuda_init / cudaSetDevice), only on
    Linux on Arm, at most CONTEXT_RETRIES times, and only if the next spawn would start less than CONTEXT_RETRY_BUDGET_S seconds after the first one (`next_start_s`: that
    time, the pause included).  A card another program filled says "cudaMalloc failed: out of memory" (a retry cannot help: reader_room reports it), every
    other error (no device, no kernel image, busy) is not this case.  `text`: what the failed start said (its message and the tail of the reader's log)."""
    if not linux or not arm or retries_done >= CONTEXT_RETRIES or next_start_s >= CONTEXT_RETRY_BUDGET_S:
        return False
    t = text.lower()
    if "out of memory" not in t or "cudamalloc failed" in t or "failed to allocate" in t:
        return False
    return "ggml_cuda_init" in t or "cudasetdevice" in t or "cannot use gpu" in t


def cpu_fallback(vision_cfg: dict, same_program: bool = False) -> dict | None:
    """The same section for the CPU reader, when the GPU reader has one to fall back on; None otherwise.  A section names it
    (`cpu_exe`: an engine folder from an older release, or the same program written twice); `same_program` takes the one program
    itself, without `--gpu` - the reader's own fallback, and the on-demand reader's start, which must read the picture whatever
    the card has left."""
    if not vision_cfg.get("gpu"):
        return None
    cpu = vision_cfg.get("cpu_exe")
    if not cpu and same_program:
        # one program: without --gpu it reads on the processor (same picture tokens, so the same answers)
        exe = str(vision_cfg.get("exe") or "")
        if Path(exe).name.lower() not in (CPU_READER, CPU_READER + ".exe"):
            return None
        cpu = exe
    if not cpu:
        return None
    out = {k: v for k, v in vision_cfg.items() if k not in ("cpu_exe", "elastic", "elastic_mib", "elastic_idle_s")}
    out["exe"], out["gpu"] = cpu, False
    return out
