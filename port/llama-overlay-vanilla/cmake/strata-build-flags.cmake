# Strata build-profile flags, included through -DCMAKE_PROJECT_INCLUDE by port/tools/build-engine.ps1.
#
# Upstream's build files are never edited.  Everything that can be expressed on the CMake command line lives there:
#
#     Release:  -O2 /Gy /Gw -flto        (/Gy = -ffunction-sections, /Gw = -fdata-sections - clang-cl's CL
#                                         spellings; -flto emits LLVM bitcode that the lld-link this tree links
#                                         with consumes directly, so no linker-side flag is needed)
#     Debug:    /Od /Zi /Gy /Gw          (/DEBUG on the link)
#
# What cannot be expressed on the command line is a per-file optimisation level.  CMake source-file properties are
# scoped to the directory that sets them, so the marking functions below are called from the overlay CMakeLists that
# own each target (ggml/src, ggml/src/ggml-vulkan, src, common).
#
# Two tiers:
#
#   /Ox                       clang-cl's -O3-class level (there is no -O3 in CL mode).  Used for every llama.cpp
#                             translation unit on a runtime path: kernels, codecs, graph/model builders, the Vulkan
#                             dispatch layer and the host library.
#   /fp:fast                  the -ffast-math spelling.  Only where floating point cannot reach the token stream:
#                             the metadata/text layer (GGUF reading, vocabulary, chat templates, argument parsing,
#                             logging) and the Vulkan host dispatch (sizes and casts, no model arithmetic).  The
#                             numeric layer - ggml.c's type traits, ggml-quants, the CPU kernels, graph/model/context,
#                             sampling, the model loader's tensor conversion - keeps the default fp model, because
#                             text identity against the CPU backend is this port's observable gate.
#
# The four engine bookkeeping units that may use fast-math are flagged in port/engine/CMakeLists.txt.

function(strata_hot_sources)
    if (NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR ARGC EQUAL 0)
        return()
    endif()
    set(_hot)
    foreach(f IN LISTS ARGN)
        if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
            list(APPEND _hot "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
        endif()
    endforeach()
    if (_hot)
        set_source_files_properties(${_hot} PROPERTIES COMPILE_OPTIONS "/Ox")
        list(LENGTH _hot _n)
        message(STATUS "strata: Release /Ox on ${_n} file(s) in ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endfunction()

function(strata_fast_math_sources)
    if (NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR ARGC EQUAL 0)
        return()
    endif()
    set(_fast)
    foreach(f IN LISTS ARGN)
        if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
            list(APPEND _fast "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
        endif()
    endforeach()
    if (_fast)
        set_source_files_properties(${_fast} PROPERTIES COMPILE_OPTIONS "/Ox;/fp:fast")
        list(LENGTH _fast _n)
        message(STATUS "strata: Release /fp:fast on ${_n} file(s) in ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endfunction()
