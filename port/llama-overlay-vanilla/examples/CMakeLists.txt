# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# No upstream example program is carried by this branch.  `fetch-llama.ps1` deletes `examples/*` (it cannot express a
# deletion through the overlay) and the only target left under this directory is the Strata engine component.  It is
# added here, not in tools/, because examples/ is the first subdirectory the top-level CMakeLists processes after
# common/; port/engine links mtmd, which tools/ defines later, and CMake resolves target links at generate time.

# Strata: the Windows-on-ARM Vulkan engine component (port/engine).  Off unless STRATA_VK_DIR is given.
if (STRATA_VK_DIR)
    add_subdirectory(${STRATA_VK_DIR} strata-vk)
endif()
