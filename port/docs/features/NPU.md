# The Hexagon NPU, and the capture tools on this machine

*Status: a record, updated 2026-12-02 after the SDK restore. The conclusion is in [KNOWN-ISSUES.md](../KNOWN-ISSUES.md);
this page merges the three former NPU and capture notes.*

## Where the NPU stands (2026-12-02)

- **The SDK is restored at the path the build expects.** `C:\Users\Fuxfantx\C-Res\Hexagon SDK.tar.xz` (900,461,020 B)
  was extracted to `C:\Users\Fuxfantx\C-Res\hexagon-sdk\6.7.0.0`: 3,585.5 MiB in 11,555 files, 61.9 s, with 287 GiB
  free after the extraction (the SDK itself is 3,585.5 MiB; other sessions were writing at the same time). `hexagon_sdk.json` names build 6.7.0.1 and tools `HEXAGON_Tools/21.0.04`;
  `hexagon-clang --version` answers `QuIC LLVM Hexagon Clang version 21.0.04`, and `qaic --version` answers `01.00.51`.
  The target directory did not exist before the extraction, so nothing unrelated was overwritten. The tar carries the
  toolchain, the SDK sources and `utils/scripts/signer.py`; it carries no prebuilt skel.
- **A session opens with the Microsoft-signed GenieX skel, and an op runs.** The five `libggml-htp-v*.so` and
  `libggml-htp.cat` beside `build\bin` were staged from GenieX Windows SDK v0.11.0 by
  [`port/tools/fetch-signed-htp.ps1`](../../tools/fetch-signed-htp.ps1). On 2026-12-02, with the prebuilt
  `build\bin\ggml-hexagon.dll` (497,664 B, 2026-11-19) and `build\bin\libggml-htp-v81.so` (sha256
  `A628F42C50788CB6C9AB797EE155C84F...`), `test-backend-ops -b HTP0 -o ADD` passed **87/87 tests** and printed
  `Backend HTP0: OK` (17.3 s on the first run, 3.1 s on a repeat). The log shows `hwinfo: threads 10, hvx 8, hmx 1,
  vtcm 8 MB`, a session handle, the opqueue allocation (`batch-size 2048 depth 8`), and `MUL_MAT`, `GET_ROWS`, `REPEAT`
  and `ADD` execute-op lines. `llama-cli --list-devices` lists `HTP0: Hexagon (0 MiB, 0 MiB free)`, and
  `strata-vk --npu-probe` lists `device 1: HTP0 | GPU | HTP | Hexagon` (exit 1 because `--npu auto` reports instead of
  activating).
- **A build from this tree: the host side builds, but does not interoperate with the signed skel.** CMake configure
  needs `-DPREBUILT_LIB_DIR=toolv21_v81` (without it the SDK's `hexagon_fun.cmake` runs `string(FIND` on an empty
  variable and CMake 4.3.1 stops); configure took 21.5 s and `cmake --build build --target ggml-hexagon` 7 s, producing a
  532,480 B `build\bin\ggml-hexagon.dll`. Against the signed v81 skel its first `MUL_MAT` batch answers
  `dsp-rsp INVAL-PARAMS`; with `GGML_HEXAGON_RT_REPACK=0` an f16 `ADD` answers `NO-SUPPORT`; the harness then exits
  0xC0000409. The 11/19 prebuilt dll (no `htp-lower` pass) is the only host that passes the ADD set with the signed skel,
  so `build\bin` keeps it and the new dll is kept as `build\h23-ggml-hexagon-new.dll`. The DSP side does build:
  `cmake --build build --target htp-v81` compiled and linked the v81 skel (1,886,992 B) with the restored toolchain, but
  the post-build SWIV step failed twice with `PermissionError: [WinError 5]` on `os.replace`; running `htp-swiv.py` to a
  fresh output path appended the SWIV section (1,887,048 B).
- **A locally built skel still cannot open a session.** `remote_handle64_open` returns `AEE_ERPC (0x200)` for every
  module name tried, including one that is in no allow-list and including Qualcomm's own host library from the GenieX
  package. A signed catalog was built with `HEXAGON_HTP_CERT` + `inf2cat` + `signtool` (and `bcdedit /set TESTSIGNING ON`,
  certificate in both trust stores); the result was the same `0x200`, so the allow-list explanation is refuted. The
  2026-12-02 build measured the current error on this driver: a freshly linked, SWIV-stamped v81 skel answers
  `error 0x80000406` at session open, and restoring the signed skel brings the 87/87 ADD run back.
- **The `dspqueue_create` wall is gone for the signed skel.** The 2026-12-02 run allocated the opqueue and executed op
  batches; the old `dspqueue_create: 0x14` with `threads 0, hvx 0, hmx 0, vtcm 0 MB` belongs to the locally built skel
  era, before GenieX's signed `libggml-htp-v81.so` was staged beside the exe.
- **The working skel is signed by Microsoft, and that is the condition a new skel lacks.** `signtool verify /kp
  /c build\bin\libggml-htp.cat build\bin\libggml-htp-v81.so` reports `Successfully verified`; the catalog's signer is
  `CN=Microsoft Windows Hardware Compatibility Publisher` (valid 2026-05-14 to 2027-05-12). The SDK build only appends a
  SWIV section (a CRC over the loadable segments), not a signature; `utils/scripts/signer.py` generates a TestSig over
  adb for an attached device, not a Windows driver catalog. `GGML_HEXAGON_HTP_CERT` is empty, `inf2cat.exe` is absent
  from the installed Windows Kits, no GGML/Qualcomm certificate is in `LocalMachine\TrustedPublisher` or
  `LocalMachine\Root`, and `bcdedit` shows no TESTSIGNING entry. The CMake signing branch therefore cannot run, and a
  rebuilt skel has a different hash and falls outside the signed catalog. That is the exact blocker: custom-skel work
  waits for a key path, not for the SDK.
- **The hardware and the driver are fine.** The machine ships the QNN stack Microsoft provides for it - a signed
  `libQnnHtpV81Skel.so` in the driver store, `QnnHtp.dll`, `QnnSystem.dll`, `onnxruntime_providers_qnn.dll` - and the
  GenieX package runs GGUF models through `ggml-hexagon.dll` plus its own signed `libggml-htp-v81.so`. The DSP is
  reachable through QNN as well as through the raw FastRPC door this port uses.
- **When sessions did open, the path was slower than the GPU.** Qwen3.6-35B-A3B: 12.5 against 36.4 tok/s decode
  (0.34x), prefill 139.8 against 148.6; the tiled "fast" path hung on both skel builds (`GGML_HEXAGON_ARCH=79` answers
  one token then hangs on a 512-token prefill, v81 never answers). No model placement has been re-measured with the
  signed skel; the engine still refuses it by default (see below). Keeping the NPU off is therefore not a loss.

## What is in the tree

- `third_party/llama.cpp/ggml/src/ggml-hexagon/` - the DSP backend: HVX/HMX tiled matmuls, flash attention, GDN, SSM
  scan, lightning indexer, `dsv4-hc`, allreduce, repack, elementwise ops. Its type table covers Q1_0...Q8_0, IQ2_XXS,
  IQ4_NL, MXFP4, NVFP4 - **not** the trellis types, so trellis experts cannot run there without a repack.
- `build\bin\libggml-htp-v*.so` + `libggml-htp.cat` - the working, Microsoft-signed GenieX v0.11.0 skels. Preserve
  them: they are the only signed copy on the machine, and `port/tools/fetch-signed-htp.ps1` needs the network to fetch
  them again (the GenieX SDK cache path no longer exists).
- `build\h23-ggml-hexagon-new.dll` - the 2026-12-02 host build (current source + restored SDK). It does not interoperate
  with the signed skel, so it is kept out of `build\bin`; the v81 skel it matches would need a signature.
- `port/engine/vk-devices.cpp` builds the NPU plan and places dense tensors for `--npu dense`; the MTP head is grafted
  into the decoding model and follows that model's placement, so there is no separate switch for it.
- `port/engine/vk-devices.cpp` still requires `STRATA_VK_NPU_FORCE=1` for any placement, and turns
  `GGML_HEXAGON_RT_REPACK` off: the DSP never answered the first tiled batch in the model runs, so the untiled path is
  the only one the engine asks for.

## What not to repeat

1. Do not expect a signed catalog to unblock the raw FastRPC door with a locally built skel - it was built and measured,
   same `0x200`. The signed GenieX catalog is a different mechanism: it covers Qualcomm's skel bytes, not ours.
2. Do not run `cmake --install` (or a full `ninja install`) after rebuilding the HTP skels while the GenieX skels are the
   only working copy: the install step copies the freshly built unsigned `libggml-htp-v*.so` over `build\bin`, and the
   signed catalog no longer covers those bytes. Copy the signed set aside first. A rebuild of `ggml-hexagon` also
   replaces `build\bin\ggml-hexagon.dll` with the current-source host, which does not interoperate with the signed skel;
   keep the 11/19 prebuilt dll (`build\bin-base\ggml-hexagon.dll`) aside before any rebuild.
3. Do not treat `utils/scripts/signer.py` as a Windows catalog signer. It drives adb and a device TestSig; the Windows
   path is `GGML_HEXAGON_HTP_CERT` + `inf2cat` + `signtool`, and it needs the WDK and a certificate this machine does
   not have.
4. Do not expect the SDK alone to produce a loadable skel: the SDK is necessary to build one, the Microsoft signature is
   what the driver accepts.
5. Do not measure NPU throughput with GPU utilisation counters: this port's GPU counter reads a pipeline it does not
   use, and the NPU has no Windows utilisation counter.
6. Do not place dense tensors on the NPU to "fill an idle device": every placement measured before the session broke
   was slower than the Adreno, and the device boundary costs more than the offload saves.

## Capture tools on this machine

| What | Where / state |
| --- | --- |
| RenderDoc 1.47 (x86-64 only) | `tools\rdoc\RenderDoc_1.47_64` (a second copy at `C:\strata-nospace\tools\rdoc`), byte-identical between the two; not in Add/Remove Programs |
| ARM64 RenderDoc | one binary exists on the machine; a capture of this process has **not** been validated on this driver |
| `STRATA_VK_RDC*` | loads the layer and reports what it finds; treat any capture as unverified |
| Qualcomm assets | `C:\Users\Fuxfantx\C-Res\hexagon-sdk\6.7.0.0` (SDK restored 2026-12-02; build 6.7.0.1, tools 21.0.04); GenieX v0.11.0's Microsoft-signed skels staged in `build\bin` (the GenieX SDK cache directory itself is gone) |

The practical consequence for profiling: on this machine there is no working frame capture of the Vulkan process, so
attribution comes from the timing buckets and the per-family counters described in [USAGE.md §4](../USAGE.md), not from
a capture.
