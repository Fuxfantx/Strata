# Fetch the llama.cpp tree the engine is built from.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/fetch-llama.ps1
#
# Upstream llama.cpp is not vendored here: four thousand files of somebody else's source, 99% of them untouched, do not
# belong in a tree this small. What is kept is the part that is ours - `port/llama-overlay-vanilla/`, the files this port
# changes or adds, at their real paths - and this script, which downloads the pinned vanilla commit and copies the overlay
# over it. The result is `third_party/llama.cpp`, the tree `BUILD-WOA.md` builds from.
#
# The pin below is the commit the tree is verified on (tag b12870).  The measurements that used to be quoted here were
# taken on an older pin; they are kept in `port/docs/PERFORMANCE-LOG.md` with the commit they belong to, and are not a
# claim about this pin. `port/docs/MAINTAINER.md` has the composition and the pitfalls.
#
# The overlay can only add or replace files, so the upstream files this branch drops are listed in $Prune below and
# deleted after the overlay is copied. `port/docs/UPSTREAM-PATCHES.md` says why each one goes.
#
# `-Verify` runs the feature checker and a CMake configure so a broken tree says so instead of printing "ready".

param(
    [string]$Pin = "c2d2fc6a1066f773b57ff63d4aaec32132240186",   # tag b12870
    [string]$Repo = "ggml-org/llama.cpp",
    [string]$Dest = "",
    [string]$Overlay = "port\llama-overlay-vanilla",
    [switch]$Verify,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Dest) { $Dest = Join-Path $root "third_party\llama.cpp" }

# Upstream files this branch does not carry: the overlay cannot express a deletion, so they are removed here.
$prune = @(
    # b12870's cooperative-matrix convolution. No model this branch carries builds a CONV_2D/CONV_3D node, and the
    # shader costs a coopmat pipeline set on every Vulkan device that reports the extension. The older conv2d_mm /
    # conv3d_mm path stays, so the ops themselves are still dispatched.
    "ggml\src\ggml-vulkan\vulkan-shaders\conv_halo.comp",
    # qwen35moe only served Qwen3.6-35B-A3B and Ornith-1.5, both retired in favour of qwen4exp / qwen35 (Bonsai).
    "src\models\qwen35moe.cpp",
    # The original Vulkan flash-attention kernel and the shaders only its dispatch used.  Its K/V scan loop cannot
    # execute on this Adreno driver (the dispatch never retires and the next submit fails with
    # VK_ERROR_INITIALIZATION_FAILED), so the backend reports FLASH_ATTN_EXT unsupported and attention runs on the
    # dense / tiled non-flash op; the CPU flash kernel is kept.  See port/docs/KNOWN-ISSUES.md.
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_base.glsl",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_cm1.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_cm1_flip.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_cm2.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_decode_phase_1.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_decode_phase_2.comp",
    # flash_attn_dequant.glsl stays: the lightning indexer includes its dequantize4 helper.
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_mask_opt.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_mmq_funcs.glsl",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_prefill.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_sparse_compact.comp",
    "ggml\src\ggml-vulkan\vulkan-shaders\flash_attn_split_k_reduce.comp",
    # Unused mtmd model graphs.  The overlay fixes the mtmd source list, the graph factory and the projector
    # registry at the set this branch carries (qwen3vl and hy_v4_flash; qwen2vl.cpp stays as qwen3vl's base class).
    # These sources have no builder, registration or caller left.  The audio/TTS sources that are still compiled
    # are the link closure of the shared mtmd generation helpers and are listed in port/docs/features/VISION.md.
    "tools\mtmd\models\chatterbox-gen.cpp",
    "tools\mtmd\models\chatterbox-spkenc.cpp",
    "tools\mtmd\models\cogvlm.cpp",
    "tools\mtmd\models\conformer.cpp",
    "tools\mtmd\models\deepseek4v.cpp",
    "tools\mtmd\models\deepseekocr.cpp",
    "tools\mtmd\models\deepseekocr2.cpp",
    "tools\mtmd\models\dots3note.cpp",
    "tools\mtmd\models\dotsocr.cpp",
    "tools\mtmd\models\exaone4_5.cpp",
    "tools\mtmd\models\fish-s2-gen.cpp",
    "tools\mtmd\models\fish-s2-spkenc.cpp",
    "tools\mtmd\models\gemma4ua.cpp",
    "tools\mtmd\models\gemma4uv.cpp",
    "tools\mtmd\models\gemma4v.cpp",
    "tools\mtmd\models\glm4v.cpp",
    "tools\mtmd\models\granite-speech.cpp",
    "tools\mtmd\models\granite4-vision.cpp",
    "tools\mtmd\models\hunyuanvl.cpp",
    "tools\mtmd\models\inkling2v.cpp",
    "tools\mtmd\models\internvl.cpp",
    "tools\mtmd\models\kimik25.cpp",
    "tools\mtmd\models\kimivl.cpp",
    "tools\mtmd\models\lfm3vl.cpp",
    "tools\mtmd\models\ling3vl.cpp",
    "tools\mtmd\models\llama4.cpp",
    "tools\mtmd\models\llava.cpp",
    "tools\mtmd\models\magevl.cpp",
    "tools\mtmd\models\mimo-audio.cpp",
    "tools\mtmd\models\mimovl.cpp",
    "tools\mtmd\models\minicpmv.cpp",
    "tools\mtmd\models\minimax-m3.cpp",
    "tools\mtmd\models\mobilenetv5.cpp",
    "tools\mtmd\models\music3-gen.cpp",
    "tools\mtmd\models\muse-glimmer.cpp",
    "tools\mtmd\models\muse-spark-audio.cpp",
    "tools\mtmd\models\nemotron-omni.cpp",
    "tools\mtmd\models\nemotron-v2-vl.cpp",
    "tools\mtmd\models\paddleocr.cpp",
    "tools\mtmd\models\parakeet.cpp",
    "tools\mtmd\models\pixtral.cpp",
    "tools\mtmd\models\qwen3a.cpp",
    "tools\mtmd\models\qwen3tts-spkenc.cpp",
    "tools\mtmd\models\sensenova-u1.cpp",
    "tools\mtmd\models\siglip.cpp",
    "tools\mtmd\models\snake-vae.cpp",
    "tools\mtmd\models\step3vl.cpp",
    "tools\mtmd\models\voxcpm2-spkenc.cpp",
    "tools\mtmd\models\voxtral-rt.cpp",
    "tools\mtmd\models\whisper-enc.cpp",
    "tools\mtmd\models\yasa2.cpp",
    "tools\mtmd\models\youtuvl.cpp",
    "tools\mtmd\models\yue2-gen.cpp",
    "tools\mtmd\models\zonos3-spkenc.cpp"
)

$overlay = Join-Path $root $Overlay
if (-not (Test-Path $overlay)) { throw "missing $overlay" }
if (Test-Path (Join-Path $Dest "ggml\CMakeLists.txt")) {
    Write-Host "already fetched: $Dest (delete it to fetch again)"
    exit 0
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("llama-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$tar = Join-Path $tmp "llama.tar.gz"
$url = "https://codeload.github.com/$Repo/tar.gz/$Pin"

Write-Host "downloading $Repo at $Pin"
# curl first: Windows PowerShell's Invoke-WebRequest goes through schannel and returns an empty stream from codeload
# often enough that it cannot be the only path.  The fallback forces TLS 1.2, which is the other half of that failure.
$downloaded = $false
if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
    # -sS: no progress meter on stderr. With $ErrorActionPreference = Stop a native command's stderr becomes a terminating
    # error when the caller pipes the script's output, which aborted the download two seconds in.
    & curl.exe -fsSL --retry 3 --retry-delay 2 -o $tar $url
    $downloaded = ($LASTEXITCODE -eq 0) -and (Test-Path $tar) -and ((Get-Item $tar).Length -gt 1MB)
}
if (-not $downloaded) {
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $tar -UseBasicParsing
        $downloaded = (Test-Path $tar) -and ((Get-Item $tar).Length -gt 1MB)
    } catch {
        throw "download failed ($url): $($_.Exception.Message)"
    }
}
if (-not $downloaded) { throw "download produced no usable archive from $url" }

Write-Host "extracting"
& tar -xzf $tar -C $tmp
$src = Get-ChildItem $tmp -Directory | Where-Object { Test-Path (Join-Path $_.FullName "CMakeLists.txt") } | Select-Object -First 1
if (-not $src) { throw "the archive did not contain a llama.cpp tree" }

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
Copy-Item (Join-Path $src.FullName "*") $Dest -Recurse -Force

Write-Host "applying $Overlay"
Copy-Item (Join-Path $overlay "*") $Dest -Recurse -Force

foreach ($rel in $prune) {
    $full = Join-Path $Dest $rel
    if (Test-Path $full) {
        Remove-Item $full -Force
        Write-Host "pruned: $rel"
    }
}

Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "ready: $Dest"

if ($Verify) {
    Write-Host "checking the four feature groups survived the overlay"
    & $Python (Join-Path $root "port\tools\check-fork-features.py") $Dest
    if ($LASTEXITCODE -ne 0) { throw "the overlay is missing a feature marker (see above)" }

    $probe = Join-Path ([IO.Path]::GetTempPath()) ("llama-cfg-" + [guid]::NewGuid().ToString("N"))
    Write-Host "configuring $probe"
    # the overlay's CMake helper (strata_hot_sources) is included by the build through CMAKE_PROJECT_INCLUDE; the probe
    # has to pass the same include or ggml/src/CMakeLists.txt stops at the first call to it.  The path is made absolute
    # because CMake resolves a relative CMAKE_PROJECT_INCLUDE against the source tree, not the working directory.
    $flags = (Resolve-Path (Join-Path $Dest "cmake\strata-build-flags.cmake")).Path
    # Upstream's top-level CMakeLists prints CMAKE_BUILD_TYPE with a non-STATUS message(), i.e. on stderr.  Under
    # $ErrorActionPreference = Stop that native stderr record would terminate the script even though cmake succeeds, and
    # when the caller pipes the script, an escaped native stderr record turns the caller's command into a failure too.
    # So the configure runs with Continue and merges the streams; its own exit code decides.
    $eap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & cmake -S $Dest -B $probe -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
        "-DCMAKE_PROJECT_INCLUDE=$flags" `
        -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF `
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF 2>&1 | Out-Host
    $configured = $LASTEXITCODE -eq 0
    $ErrorActionPreference = $eap
    if (-not $configured) { throw "the fetched tree does not configure" }
    Write-Host "configures; the full build is BUILD-WOA.md"
    Remove-Item $probe -Recurse -Force -ErrorAction SilentlyContinue
}

exit 0
