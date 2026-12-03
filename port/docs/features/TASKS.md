# Where the work stands

This page lists only open engine-side work. The pack-side format and the Runtime Harness pairs are in
`C:\Users\Fuxfantx\A-Works\Hy4-Works\RUNTIME-TUNING-PLAN.md` (Chinese); that plan does not ask the new session to
edit this tree. The Hy4 reference pack is
`C:\Users\Fuxfantx\C-Res\Qwen\Hy4-Flash-Compact\`; copies under `Hy4-Works\out\` are not the reference.

## P0. Runtime dependencies (the quantization tuning harness first)

The harness (per-tensor plan, expert order, PPL/divergence/layout report) is built and smoke-tested on the current
pack; those rows are gone from this table because they have no further work. What remains is the int8 layout probe
(P0.4), the BF16 subset + encode (P0.5, blocked on the network window) and the hardening/performance rows. The
int8-cooperative-matrix path (H21) is closed and is not queued: its evidence is kept in
[`H21-INT8-COOPMAT.md`](H21-INT8-COOPMAT.md).

| id | task | status | evidence | next |
|---|---|---|---|---|
| P0.5 | BF16 subset hydration, then native-int8 encode | **blocked: hydration needs 12.6-23.5 h at the measured 1.15-2.24 MiB/s; the encode starts only after the harness smoke and Q0/Q1 in plan 2.4/3** | plan 1.2/1.5/3: 139 shards, 9,187 coalesced ranges, 106,461,659,136 B (106.46 GB, not 438.79 GB); `src\bf16` is empty; the MTP block is `src\mtp` (7.35 GB) or shard 148 + 36 manifest entries | plan T16: `tools\bf16_subset_plan.py` + `hf_download.py --subset --ranges`; plan T17: level fit, layout-B encoder, backbone copy, then Q0-Q8 |

## A. The Hy4 pack: read it, prove it, measure it

| id | task | status | evidence | next |
|---|---|---|---|---|
| A8 | A gate with a judgeable answer. The pack's own chat template still answers `1 + 1 =` with unrelated fragments, on the CPU and on Vulkan | **blocked on an independent runtime: no public implementation of this Compact pack exists** | `project-maya@4c7cc48` (the pack README's suggested runtime) is CUDA-only (`maya-hy4f` exists only with `STRATA_ENABLE_CUDA`), and its source has zero occurrences of `CSQ8/CSQ4/VQ4_128/VQ4_64` or `prism.*`; the local Compact pack is CSQ/VQ4 (151-154) plus Engram types 148-150, and its own README says Project Maya does not implement them ("bring your own runtime"). Strata CPU and Vulkan fail the same turn, but they share this tree's Hy4 implementation. | either implement an independent reader for types 151-154/148-150 or accept A8 as unadjudicable on this pack; do not call CPU-vs-Vulkan an independent oracle |
| A11 | The three measurements the handoff asks for: gate, perplexity on a fixed corpus, divergence against an f16-KV run | **PPL and divergence measured; the judgeable gate is blocked with A8** | f16 vs production q4_0 at 1024/262144: Pearson 0.379956/0.379940, RMS 2.0815/2.0816, top-10 0/10, first stream divergence at position 1; within-type context controls 0.999999894 (f16) / 1.0 (q4_0). A9's perplexity is 81619 over 31 tokens, a harness number. | gate waits on A8's independent runtime; no quality claim from either KV arm |

## H. Memory, bandwidth and CPU/GPU division

The source is `STRATA-VK-HANDOFF.md`; its numbers are a handoff snapshot, not a new measurement. The tasks below are the
parts that touch this branch's runtime, ordered by the handoff's own priority (single copy, Engram SSD ring, Hy4 prefill).
Per the maintainer's rule, the handoff's bandwidth/A-B measurements are **skipped in this conversation**: a change that is
formally better is kept without a benchmark, and only correctness/structural evidence is required. The “measure” wording
in the handoff is therefore a future option, not a gate on landing the change.

| id | task | status | evidence | next |
|---|---|---|---|---|

## H23. NPU (Hexagon), split into small tasks

The 2026-12-02 restore of Hexagon SDK 6.7.0.0 (3,585.5 MiB, 11,555 files, at
`C:\Users\Fuxfantx\C-Res\hexagon-sdk\6.7.0.0`) and the already-staged Microsoft-signed GenieX skels gave a working HTP
session and one op end to end, so the old single "NPU offload" row is six small tasks. None of them runs a model yet.
The closed H20/H21/H22 routes do not gate any of them.

| id | task | status | evidence | next |
|---|---|---|---|---|
| H23.4 | Signing/key path for a new skel | **blocked: no usable local signing path on this machine; a rebuilt skel needs a Microsoft WHCP-signed catalog** | The shipped `build\bin\libggml-htp.cat` is a 6-file driver catalog (the INF plus `libggml-htp-v73/v75/v79/v81/v85.so`); `signtool verify /kp /c` reports `Successfully verified` for all six; on the v81, `/v` adds the chain `CN=Microsoft Windows Hardware Compatibility Publisher`, issuer `CN=Microsoft Windows Third Party Component CA 2014`, root `CN=Microsoft Root Certificate Authority 2010`, expires 2027-05-12, timestamp 2026-11-13. The skel has no embedded signature: both the signed v81 and the SWIV-stamped rebuilt v81 carry only the 16-byte SWIV CRC section (`htp-swiv.py`: `SWIV` + crc32 + zero padding), so the catalog is the signature. The rebuilt `h23-libggml-htp-v81-swiv.so` (1,887,048 B, sha256 `A70AAC17...`) is not in the catalog (`signtool verify /kp /c ...` -> `File not found in the specified catalog`, 0 verified / 1 error; the signed v81 is 1,002,504 B, sha256 `A628F42C...`, sha1 `211D6E19...`). A/B FastRPC probe in a temp folder with the same shipped cat beside each skel, cwd = that folder and the `file:///` URI: signed v81 -> `AEE_SUCCESS`; rebuilt -> `0x80000406` = `AEE_EUNABLETOLOAD` (`AEE_EOFFSET 0x80000400 + 0x006`, `incs\stddef\AEEStdErr.h`). No local code-signing key exists: `HEXAGON_HTP_CERT` empty and CMake `GGML_HEXAGON_HTP_CERT:PATH=`; `inf2cat.exe` absent from Windows Kits 10.0.26100.0 (only `signtool`/`makecat`/`makecert`/`pvk2pfx`); no GGML/HTP `.pfx`/`.pvk` under `C-Res`, the tree or the user folders; `CurrentUser\My` holds only `CN=localhost` (no EKU), `LocalMachine\{My,TrustedPublisher}` empty; `bcdedit` cannot open the store non-elevated, `UEFISecureBootEnabled=1`, VBS running and CI enforced, `SystemStartOptions` has no TESTSIGNING. `utils/scripts/signer.py` is an adb TestSig script only, this trimmed SDK has no `tools/elfsigner`, and `htp-swiv.py` is a CRC, not a signature. Host protocol: the signed skel pairs with the 11/19 497,664 B host; the current-source 532,480 B host + signed skel answers `INVAL-PARAMS` (H23.1), so a rebuilt skel also needs its matching host, which is not cataloged. | Stop local signing work: no command on this machine can produce a skel the driver accepts. The test-signing recipe in the pin's `docs/backend/snapdragon/windows.md` (not carried: the pin's `docs/backend/` tree is pruned; personal cert in Root/TrustedPublisher, `bcdedit /set TESTSIGNING ON`, Secure Boot off, WDK `inf2cat`) is a boot-policy change this non-elevated session did not attempt; the earlier test-cert attempt recorded in `NPU.md` reached `0x200` (`AEE_ERPC`), not a session. If H23.5 is still wanted, submit the rebuilt five-skel package to Microsoft WHCP/attestation signing (Hardware Dev Center, EV cert, network) and keep the returned catalog beside the skels; otherwise leave H23.5 deferred and keep the signed GenieX pair in `build\bin`. Do not copy a rebuilt skel or a locally signed catalog into `build\bin`. |
| H23.5 | Custom Skel (new ops) | **deferred** | A newly written Skel has no signing conditions (user report), and H23.4 confirms it: the SDK builds the DSP side, but a rebuilt skel is a new hash outside the WHCP catalog and opens no session (`0x80000406`). | do not build a custom skel until H23.4 closes; the prebuilt host already speaks the signed skel's iface |

## 当前顺序

1. A8: the pack's own chat turn still fails on CPU and Vulkan; the template/BOS/EOG/sampling are excluded. The remaining condition is an independent runtime on the same pack, not another front end sharing this `llama_model`.
2. A11: the perplexity and f16-KV divergence legs are done; the judgeable gate still waits for A8. The q4_0-vs-f16 divergence is Pearson 0.38 at both 1024 and 262144, a different realization rather than a quality score.
3. P0.5: the BF16 subset/encode is blocked on the network window and the full-BF16 codebook decision; the int8-level probe is ready.
4. H23.4/H23.5: no local signing path; a rebuilt skel needs a Microsoft WHCP-signed catalog. Keep the signed GenieX pair and leave the NPU off by default.
## About the numbers on this page

The 57.8 GB pack size, the 36 GB of free memory, the 0.3 to 1.2 s load time and the ~10 s per token prefill are the
quantiser's measurements, on this machine, and are quoted from their handoff. The earlier-recorded load time and exit
code were measured here, on the CPU build. Everything marked done is a commit in this tree, except the H23 rows measured
on 2026-12-02, which are recorded here and in `features/NPU.md`. Everything else is a reading of the code, not a
measurement.

## Backends, as the repository states them

The public wording lists inference backends in one table, `docs/AI_REFERENCE.md`, and names the install path for each.
Those pages are upstream's documentation tree, which this branch does not carry (`AGENTS.md`); only the port's own
`port/docs/` is present.  As of this commit:

| Backend | Where the repository documents it |
|---|---|
| NVIDIA RTX / CUDA | `INSTALL.md` |
| AMD Radeon / HIP | `AMD_HIP.md`, with a note that RX 6000 validation differs from newer cards |
| Apple Silicon / Metal | `MAC.md` |
| NVIDIA DGX Spark, Linux ARM64 | `INSTALL.md`; Terminal only, no desktop app |

**Vulkan is not an inference backend in that list.** It appears in `docs/IMAGES.md`, as one of the choices for
`--image-backend cuda|hip|vulkan|cpu`, which is the image path. So the Vulkan engine this port works on is not part of
the documented inference matrix, and no row here should read as if it were.

This machine is Windows on ARM64. That combination is not in the lists above: the only ARM64 entry is DGX Spark, and
that one is Linux and CUDA. The branch's Vulkan engine runs Hy4 on this machine (A13, C2, C4) but is still not a public
backend row in the upstream matrix, so none of the rows above should read as if it were. An earlier note in this file
said the CPU path was the only one that worked and that `--geometry` stopped with `terminate: bad allocation`; that was
superseded by the Vulkan model evidence and the geometry path was not rechecked.
