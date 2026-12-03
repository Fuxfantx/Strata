# Hy4c uniform-codebook A/B on the real pack: logits Pearson/RMS/text, TTFT/decode, and the probe us/op.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File port/tools/hy4c-affine-ab.ps1 -Pack C:\path\pack.gguf
#
# The correction measured here is the *codebook only*: STRATA_HY4C_AFFINE swaps the CSQ4/CSQ8 codebooks for the fitted
# line, and the existing f32 kernels do the arithmetic.  That isolates the quality of the correction.  Do NOT set
# STRATA_VK_HY4C_DP4A for this run: the engine does not stage q8_1 yet, so the integer-dot pipeline would read the f32
# activation as packed bytes.  The dp4a us/op are measured with hy4c-probe separately (step 5).
param(
    [Parameter(Mandatory = $true)][string]$Pack,
    [string]$Tokens = '9707',
    [int]$N = 32,
    [string]$OutDir = 'build\hy4c-affine\ab',
    [string]$Engine = 'build\bin\strata-vk.exe',
    [string]$Probe = 'build\bin\hy4c-probe.exe',
    [int]$Repeat = 300,
    [switch]$SkipBench,
    [switch]$SkipProbe
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
Set-Location $root
New-Item -ItemType Directory -Force $OutDir | Out-Null
$sidecar = Join-Path $OutDir 'affine.txt'

function Section($text) { Write-Host ''; Write-Host "=== $text ===" }

if (-not (Test-Path $sidecar)) {
    Section 'fit the uniform codebook and write the engine sidecar'
    python port/tools/hy4-affine-fit.py --pack $Pack --rows 16 --types csq4,csq8 --emit-engine $sidecar
    if ($LASTEXITCODE -ne 0) { throw "fit failed ($LASTEXITCODE)" }
}
Write-Host "sidecar: $sidecar"
Get-Content $sidecar | ForEach-Object { Write-Host "  $_" }

$baseLog = Join-Path $OutDir 'base.log'
$corrLog = Join-Path $OutDir 'corrected.log'
$baseBin = Join-Path $OutDir 'base.bin'
$corrBin = Join-Path $OutDir 'corrected.bin'

Section 'baseline logits'
& $Engine --native $Pack --tokens $Tokens --n $N --logits-file $baseBin *> $baseLog
Write-Host "exit $LASTEXITCODE -> $baseLog"

Section 'uniform-codebook logits'
$env:STRATA_HY4C_AFFINE = (Resolve-Path $sidecar).Path
try {
    & $Engine --native $Pack --tokens $Tokens --n $N --logits-file $corrBin *> $corrLog
} finally {
    Remove-Item Env:STRATA_HY4C_AFFINE -ErrorAction SilentlyContinue
}
Write-Host "exit $LASTEXITCODE -> $corrLog"

Section 'logits: Pearson / RMS / top-k'
python port/tools/logit-agree.py $baseBin $corrBin -k 5
python port/tools/logit-diff.py $baseBin $corrBin --k 10

Section 'text: the two continuations (timing lines removed)'
$strip = { param($p) Get-Content $p | Where-Object { $_ -notmatch 'ms\b|tok/s|t/s|seconds|it/s' } }
$baseText = & $strip $baseLog
$corrText = & $strip $corrLog
if ($baseText -join '' -ceq $corrText -join '') {
    Write-Host 'continuation identical after timing lines are removed'
} else {
    Write-Host 'continuation differs:'
    Compare-Object $baseText $corrText | Select-Object -First 40 | Format-Table -AutoSize | Out-String | Write-Host
}

if (-not $SkipBench) {
    Section 'TTFT / decode (base then corrected, one run each)'
    foreach ($tag in 'base', 'corr') {
        if ($tag -eq 'corr') { $env:STRATA_HY4C_AFFINE = (Resolve-Path $sidecar).Path }
        try {
            Write-Host "-- $tag --"
            & $Engine --native $Pack --bench-pp 512 2>&1 | Select-String 'pp|prefill|tok' | Select-Object -First 3
            & $Engine --native $Pack --bench-tg 64 --bench-ctx 1024 --max-context 1024 --kv f16 2>&1 |
                Select-String 'tg|decode|tok' | Select-Object -First 3
        } finally {
            Remove-Item Env:STRATA_HY4C_AFFINE -ErrorAction SilentlyContinue
        }
    }
}

if (-not $SkipProbe) {
    Section 'us/op: current kernel vs dp4a (same affine line as the sidecar)'
    $a4 = (Get-Content $sidecar | Where-Object { $_ -match '^csq4 ' }) -split '\s+'
    $a8 = (Get-Content $sidecar | Where-Object { $_ -match '^csq8 ' }) -split '\s+'
    $cases = @(
        @{ name = 'csq4 expert 16 slots'; type = 'csq4'; shape = @('--k','1536','--m','1536','--n','1','--ids','--experts','16','--use','16','--act-rows','1'); aff = @('--affine-csq4', $a4[1], $a4[2]) },
        @{ name = 'csq8 expert 16 slots'; type = 'csq8'; shape = @('--k','1536','--m','1536','--n','1','--ids','--experts','16','--use','16','--act-rows','1'); aff = @('--affine-csq8', $a8[1], $a8[2]) },
        @{ name = 'csq8 dense m=1024';    type = 'csq8'; shape = @('--k','3072','--m','1024','--n','1'); aff = @('--affine-csq8', $a8[1], $a8[2]) },
        @{ name = 'csq8 dense m=8192';    type = 'csq8'; shape = @('--k','3072','--m','8192','--n','1'); aff = @('--affine-csq8', $a8[1], $a8[2]) }
    )
    foreach ($c in $cases) {
        $common = @('--type', $c.type) + $c.shape + $c.aff + @('--repeat', "$Repeat")
        $b = (& $Probe @common 2>&1 | Select-String 'bench' | Select-Object -First 1).Line
        $q = (& $Probe @($common + @('--q8')) 2>&1 | Select-String 'bench' | Select-Object -First 1).Line
        Write-Host "$($c.name):"
        Write-Host "  base  $b"
        Write-Host "  dp4a  $q"
    }
}

Section 'artifacts'
Get-ChildItem $OutDir | Select-Object Name, Length | Format-Table -AutoSize | Out-String | Write-Host
Write-Host 'Judgement: Pearson r and top-1 near the baseline, RMS well below the base logit std, and an identical stream'
Write-Host 'are the pass condition for a correction.  A layer whose corrected logits fail this goes back to f32.'
