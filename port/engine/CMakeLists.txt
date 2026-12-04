# The Strata-compatible engine (`strata-vk`) on ggml's Vulkan backend.
#
# Added to a llama.cpp checkout at Strata's ggml pin (third_party/strata-ggml's UPSTREAM.md: 3cf03257) by
# `-DSTRATA_VK_DIR=<this folder>`; lc/examples/CMakeLists.txt adds this directory.  Building it inside that tree is
# what gives it the llama/ggml targets and the Vulkan shader build without a second, divergent copy of ggml.

set(STRATA_VK_SOURCES
    vk-common.cpp
    vk-options.cpp
    vk-devices.cpp
    vk-companion.cpp
    vk-quant-plan.cpp
    vk-engine.cpp
    vk-engine-load.cpp
    vk-mtp.cpp
    vk-mem-audit.cpp
    vk-rdc.cpp
    vk-serve.cpp
    vk-main.cpp)

set(TARGET strata-vk)
add_executable(${TARGET} ${STRATA_VK_SOURCES})

# Release profile: /Ox (clang-cl's -O3-class level) on the hot engine translation units, and /fp:fast (its -ffast-math
# spelling) only on the units that contain no model arithmetic at all - logging, option parsing, the RenderDoc hook and
# the serve protocol.  Every value-carrying unit keeps the default fp model, because text identity is a hard gate.
set(STRATA_VK_HOT vk-engine.cpp vk-engine-load.cpp vk-companion.cpp vk-devices.cpp vk-mtp.cpp)
set(STRATA_VK_NONNUMERIC vk-common.cpp vk-options.cpp vk-rdc.cpp vk-serve.cpp)
foreach(f IN LISTS STRATA_VK_HOT)
  set_source_files_properties(${f} PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:/Ox>")
endforeach()
foreach(f IN LISTS STRATA_VK_NONNUMERIC)
  set_source_files_properties(${f} PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:/Ox;/fp:fast>")
endforeach()
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
# llama-ext.h (the staging API: llama_set_embeddings_nextn and friends) lives next to the sources, not in include/.
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
if (MSVC)
  target_compile_options(${TARGET} PRIVATE /utf-8)
endif()

# RenderDoc's in-application capture API (STRATA_VK_RDC=<step>).  The header is vendored next to the sources so an
# ordinary build does not need the RenderDoc SDK; the DLL is loaded at run time and a build without it simply reports
# that no capture can be taken.
target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(${TARGET} PRIVATE STRATA_HAVE_RDC=1)
if (WIN32)
  target_link_libraries(${TARGET} PRIVATE)
endif()

# The NPU half is compiled into the engine, not built here: ggml-hexagon comes from the llama.cpp tree
# (`-DGGML_HEXAGON=ON` plus HEXAGON_SDK_ROOT).  The engine finds the device at run time and moves the dense tensors
# onto it (vk-devices.cpp), so a tree without the backend is a complete engine that simply reports `npu=none`.

# strata-vision: the picture reader the front end spawns (serve/server.py, class Vision).  It is llama.cpp's mtmd on
# the mmproj file, speaking "ENC <image> <output>" -> "OK <n_tokens>" and writing the .sve record the engine reads on
# its GENI/BGENI line (port/docs/features/VISION.md).  Built only when the tree carries mtmd (LLAMA_BUILD_TOOLS), and
# opt-in at run time: an engine started without --mmproj behaves exactly as before.
# Not "if (TARGET mtmd)": examples/ is configured before tools/, so the target does not exist yet at this point in
# the configure; the source file does, and the link line is resolved after every subdirectory has been added.
if (LLAMA_BUILD_TOOLS AND EXISTS ${CMAKE_SOURCE_DIR}/tools/mtmd/mtmd.cpp)
  add_executable(strata-vision strata-vision.cpp)
  target_link_libraries(strata-vision PRIVATE mtmd llama ${CMAKE_THREAD_LIBS_INIT})
  target_compile_features(strata-vision PRIVATE cxx_std_17)
  if (MSVC)
    target_compile_options(strata-vision PRIVATE /utf-8)
  endif()
  install(TARGETS strata-vision RUNTIME)
else()
  message(STATUS "strata-vision: not built (this llama.cpp tree has no mtmd target; configure with LLAMA_BUILD_TOOLS=ON)")
endif()

# mm-probe: one mul_mat shape, one backend, timed in isolation.  Every kernel decision in this port is measured with it
# (port/docs/ADRENO.md), because the backend's own per-op table brackets more than the kernel.
# requant-tensor: write a companion GGUF with a few tensors requantised, since llama-quantize cannot filter what it
# writes (PERFORMANCE.md section 5.0.1).
add_executable(requant-tensor ${CMAKE_CURRENT_SOURCE_DIR}/../probe/requant-tensor.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vk-companion.cpp)
target_include_directories(requant-tensor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(requant-tensor PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(requant-tensor PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(requant-tensor PRIVATE /utf-8)
endif()

add_executable(mm-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/mm-probe.cpp)

# conv-probe: one GGML_OP_CONV_2D at a carried projector shape, on the mm path and on each conv_x290 fragment variant,
# interleaved inside one engine process, with the CPU backend as the reference.  This is the conv gate (PERFORMANCE.md).
add_executable(conv-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/conv-probe.cpp)
target_link_libraries(conv-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(conv-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(conv-probe PRIVATE /utf-8)
endif()

# hy4c-probe: one Hy4c MUL_MAT on the CPU backend and a device backend, element by element.  The types are codes-only,
# so the probe binds a deterministic `<name>.scale` plane the way the loader does; the activation is integer-valued so
# the kernel's q8_1 staging is exact and the device result has to equal the f32 reference to float rounding.
add_executable(hy4c-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/hy4c-probe.cpp)
target_link_libraries(hy4c-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(hy4c-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(hy4c-probe PRIVATE /utf-8)
endif()

# hc-probe: run one GGML_OP_DSV4_HC_PRE on two backends and compare element by element, at the shape the
# product model actually uses (n_embd = 2560, hc = 4, n_tokens = 1).
add_executable(hc-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/hc-probe.cpp)
target_link_libraries(hc-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(hc-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(hc-probe PRIVATE /utf-8)
endif()

# cpy-probe: copy f32 into a quantised destination on two backends and print the raw block bytes, which says whether
# the copy wrote nothing, only the scale, or the nibbles in the wrong order.
add_executable(cpy-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/cpy-probe.cpp)
target_link_libraries(cpy-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(cpy-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(cpy-probe PRIVATE /utf-8)
endif()

# setrows-probe: write rows into a quantised cache through a view, the way the model stores K/V during prefill.
add_executable(setrows-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/setrows-probe.cpp)
target_link_libraries(setrows-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(setrows-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(setrows-probe PRIVATE /utf-8)
endif()

# engram-probe: read one row of one Engram tier table from the companion pack and dequantise it.
add_executable(engram-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/engram-probe.cpp)
target_link_libraries(engram-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(engram-probe PRIVATE cxx_std_17)
if (MSVC)
    target_compile_options(engram-probe PRIVATE /utf-8)
endif()

# latent-probe: run one GGML_OP_LATENT_MOE on a repacked companion and compare it with the numpy reference
# (port/tools/latent-ref.py), value for value, on the same input vectors.
add_executable(latent-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/latent-probe.cpp)
target_link_libraries(latent-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(latent-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(latent-probe PRIVATE /utf-8)
endif()

# dsa-union-probe: the DSA sparse-prefill union and remapped mask against a host reference, and the gathered attention
# against the dense masked attention at a union smaller than the cache (port/docs/UPSTREAM-PATCHES.md).
add_executable(dsa-union-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/dsa-union-probe.cpp)
target_link_libraries(dsa-union-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(dsa-union-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(dsa-union-probe PRIVATE /utf-8)
endif()

# topk-moe-probe: the sigmoid/softmax router subgraph the Hy4 packs build, fused and unfused, value for value.
add_executable(topk-moe-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/topk-moe-probe.cpp)
target_link_libraries(topk-moe-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(topk-moe-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(topk-moe-probe PRIVATE /utf-8)
endif()

# head-argmax-probe (H18): the LM head's sampling tail.  A block-local max plus a deterministic global pass
# against llama_sampler_sample()'s own greedy scan on the 120832-wide rows earlier runs left behind, on
# adversarial tie/NaN rows, and on the sampler's top-k.  Links llama for the real sampler rather than a copy
# of its loop; --gpu adds the Vulkan ARGMAX op and a synthetic head-shaped MUL_MAT, and is never implied.
add_executable(head-argmax-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/head-argmax-probe.cpp)
target_link_libraries(head-argmax-probe PRIVATE llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(head-argmax-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(head-argmax-probe PRIVATE /utf-8)
endif()
# attn-tiled-probe: GGML_OP_ATTN_TILED against a double-precision reference at the engine's prefill and update shapes.
add_executable(attn-tiled-probe ${CMAKE_CURRENT_SOURCE_DIR}/../probe/attn-tiled-probe.cpp)
target_link_libraries(attn-tiled-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(attn-tiled-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(attn-tiled-probe PRIVATE /utf-8)
endif()
target_link_libraries(mm-probe PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
# renderdoc_app.h for the one-dispatch capture (STRATA_VK_RDC_PROBE), vendored next to the engine sources
target_include_directories(mm-probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(mm-probe PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(mm-probe PRIVATE /utf-8)
endif()
