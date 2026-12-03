"""Shared pack locations for the ad-hoc development tools in this folder.

These tools drive one GGUF through a measurement or a comparison; Strata does not ship the packs.  Point
`STRATA_MODELS_DIR` at the folder that holds them (the default is `models/` beside the checkout) and each tool names
its pack below that folder, so no tool carries one machine's absolute path.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("STRATA_MODELS_DIR") or ROOT / "models")


def pack(rel: str) -> Path:
    """A pack under STRATA_MODELS_DIR, e.g. pack("Qwen/3.8-27B-Q4/Qwen3.8-27B-Q4_0.gguf")."""
    return MODELS / rel
