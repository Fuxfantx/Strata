"""Import-only model families: the declaration both the library and the installer read.

`setup.py` is the installer and `strata_control` is the library layer above it; the library must not import the
installer just to learn which families exist (the installer acquires and installs, the library only reads).  This
module holds the declaration of the families this build can only **import** - a pack a person already has, never
downloaded - so both sides read one copy without creating that dependency.
"""

HY4_TRUNK = "Hy4-flash-Uncensored-Compact-00001-of-00002.gguf"
HY4_ENGRAM = "Hy4-flash-Uncensored-Compact-00002-of-00002.gguf"

FAMILIES = {
    "hy4": {
        "title": "Hy4 flash",
        "by": "Tencent Hy Team",
        "about": "220B total with 12B active per token, a 1M-token context, image input and a 5-layer drafter. This build "
                 "reads the Hy4-flash-Uncensored-Compact pack - a Compact repack of an uncensored derivative, not "
                 "Tencent's own files - and only when you point it at the files you already have.",
        "arch": "hy_v4_flash",
        "import_only": True,
        "file": HY4_TRUNK,
        "companion": HY4_ENGRAM,
        "models": {"Compact": {"about": "the Hy4-flash-Uncensored-Compact pack (two files: the trunk and its Engram table)",
                               "ram_gb": 64}},
        "name": "hy4-flash-uncensored-compact",
        "tag": "hy4-",
        # the pack carries its draft head inside itself; there is no separate draft layer to fetch, and a launch must
        # not look for one (the same word a model of the signed feed uses for the same reason)
        "drafter": "none",
        # the Compact pack is the two weight files: no mmproj travels with it, so a launch must not offer to fetch one
        "vision": False,
        "license": "Tencent Hy License: https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE",
    },
}
