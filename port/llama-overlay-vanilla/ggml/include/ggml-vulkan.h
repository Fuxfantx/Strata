#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_VK_NAME "Vulkan"
#define GGML_VK_MAX_DEVICES 16

// The memory the backend holds right now, for the engine's resident-memory ledger (STRATA_VK_MEM_AUDIT=1).
// Every field is bytes.  heap_* describe the device-local heap, which is where this integrated GPU charges both
// imports and ordinary device buffers.
struct ggml_backend_vk_mem_audit {
    size_t heap_index;
    size_t heap_size;
    size_t heap_used;
    size_t heap_budget;
    size_t imported_bytes;        // every host import: arena chunks plus private imports
    size_t import_arena_bytes;    // chunk allocations, including the ranges no tensor uses
    size_t import_arena_chunks;
    size_t import_ranges;
    size_t import_range_bytes;    // bytes of the chunks that are bound to tensor buffers
    size_t import_private_count;  // imports made outside the arena (one per buffer)
    size_t staging_bytes;         // sync staging buffers, device level and context level
    size_t prealloc_bytes;        // x + y + split_k + add_rms
    size_t prealloc_x_bytes;
    size_t prealloc_y_bytes;
    size_t prealloc_split_k_bytes;
    size_t prealloc_add_rms_bytes;
    size_t param_block_bytes;
    size_t hy4c_scale_bytes;      // Hy4c codebook plus the per-tensor scale planes
    size_t repack_bytes;          // q2_0 -> q4_0 cache: persistent plus transient
};

GGML_BACKEND_API bool ggml_backend_vk_mem_audit_get(size_t dev_num, struct ggml_backend_vk_mem_audit * out);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init(size_t dev_num);

GGML_BACKEND_API bool ggml_backend_is_vk(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_vk_get_device_count(void);
GGML_BACKEND_API void ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void);

#ifdef  __cplusplus
}
#endif
