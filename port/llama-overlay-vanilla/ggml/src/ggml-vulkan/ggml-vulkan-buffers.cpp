#include "ggml-vulkan-common.h"

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <shared_mutex>

static void * portable_aligned_malloc(size_t align, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

static void portable_aligned_free(void * ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// VK_EXT_memory_budget: the heap usage the driver reports.  An imported page is charged to the memory type's heap,
// which on this iGPU is the device-local heap; the arena trace needs this number to tell a heap ceiling from RAM.
void ggml_vk_heap_usage(vk_device & device, uint32_t heap_index, size_t & used, size_t & budget) {
    used = 0;
    budget = 0;
    if ((size_t) device->idx >= vk_instance.device_supports_membudget.size() ||
            !vk_instance.device_supports_membudget[device->idx]) {
        return;
    }
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget_props;
    vk::PhysicalDeviceMemoryProperties2 props;
    props.pNext = &budget_props;
    device->physical_device.getMemoryProperties2(&props);
    if (heap_index < budget_props.heapUsage.size()) {
        used = (size_t) budget_props.heapUsage[heap_index];
        budget = (size_t) std::min<vk::DeviceSize>(budget_props.heapBudget[heap_index],
                props.memoryProperties.memoryHeaps[heap_index].size);
    }
}

namespace {

constexpr size_t kAuditContextMax = 16;

std::mutex g_vk_audit_mutex;
ggml_backend_vk_context * g_vk_audit_contexts[kAuditContextMax] = {};
size_t g_vk_audit_context_count = 0;

void add_buffer_bytes(size_t & total, const vk_buffer & buffer) {
    if (buffer != nullptr) {
        total += buffer->size;
    }
}

} // namespace

void ggml_vk_audit_register(ggml_backend_vk_context * ctx) {
    std::lock_guard<std::mutex> guard(g_vk_audit_mutex);
    for (size_t i = 0; i < g_vk_audit_context_count; ++i) {
        if (g_vk_audit_contexts[i] == ctx) {
            return;
        }
    }
    if (g_vk_audit_context_count < kAuditContextMax) {
        g_vk_audit_contexts[g_vk_audit_context_count++] = ctx;
    }
}

void ggml_vk_audit_unregister(ggml_backend_vk_context * ctx) {
    std::lock_guard<std::mutex> guard(g_vk_audit_mutex);
    for (size_t i = 0; i < g_vk_audit_context_count; ++i) {
        if (g_vk_audit_contexts[i] != ctx) {
            continue;
        }
        g_vk_audit_contexts[i] = g_vk_audit_contexts[g_vk_audit_context_count - 1];
        g_vk_audit_contexts[g_vk_audit_context_count - 1] = nullptr;
        --g_vk_audit_context_count;
        return;
    }
}

// The ledger's backend half: the device-local heap the driver charges, the import arena, and the buffers each live
// context owns (prealloc, staging, parameter block, Hy4c scale planes).  Everything is read, nothing is allocated.
bool ggml_backend_vk_mem_audit_get(size_t dev_num, struct ggml_backend_vk_mem_audit * out) {
    if (out == nullptr) {
        return false;
    }
    *out = {};
    ggml_vk_instance_init();
    if (dev_num >= static_cast<size_t>(ggml_vk_get_device_count())) {
        return false;
    }
    vk_device device = ggml_vk_get_device(dev_num);
    if (device == nullptr) {
        return false;
    }

    const vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();
    size_t best_heap_size = 0;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if (!(mem_props.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
            continue;
        }
        const uint32_t heap = mem_props.memoryTypes[i].heapIndex;
        if (mem_props.memoryHeaps[heap].size > best_heap_size) {
            best_heap_size = mem_props.memoryHeaps[heap].size;
            out->heap_index = heap;
            out->heap_size = best_heap_size;
        }
    }
    if (out->heap_size > 0) {
        ggml_vk_heap_usage(device, static_cast<uint32_t>(out->heap_index), out->heap_used, out->heap_budget);
    }

    out->import_arena_chunks = device->import_arena.size();
    out->import_private_count = device->import_arena_private;
    out->imported_bytes = device->host_import_bytes;
    out->import_ranges = device->import_arena_ranges;
    out->import_range_bytes = device->import_arena_range_bytes;
    for (const vk_import_chunk & chunk : device->import_arena) {
        out->import_arena_bytes += chunk.size;
    }

    add_buffer_bytes(out->staging_bytes, device->sync_staging);

    {
        std::lock_guard<std::mutex> guard(g_vk_audit_mutex);
        for (size_t i = 0; i < g_vk_audit_context_count; ++i) {
            ggml_backend_vk_context * ctx = g_vk_audit_contexts[i];
            if (ctx == nullptr || ctx->device != device) {
                continue;
            }
            add_buffer_bytes(out->prealloc_x_bytes, ctx->prealloc_x);
            add_buffer_bytes(out->prealloc_y_bytes, ctx->prealloc_y);
            add_buffer_bytes(out->prealloc_split_k_bytes, ctx->prealloc_split_k);
            add_buffer_bytes(out->prealloc_add_rms_bytes, ctx->prealloc_add_rms_partials);
            add_buffer_bytes(out->staging_bytes, ctx->sync_staging);
            add_buffer_bytes(out->param_block_bytes, ctx->param_block);
            add_buffer_bytes(out->hy4c_scale_bytes, ctx->hy4c_codebook);
            for (const auto & entry : ctx->hy4c_scales) {
                add_buffer_bytes(out->hy4c_scale_bytes, entry.second);
            }
        }
    }
    out->prealloc_bytes = out->prealloc_x_bytes + out->prealloc_y_bytes + out->prealloc_split_k_bytes +
                          out->prealloc_add_rms_bytes;
    out->repack_bytes = ggml_vk_repack_audit_bytes();
    return true;
}

ggml_backend_buffer_type_i ggml_backend_vk_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_vk_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_vk_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_vk_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_vk_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_vk_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

static std::vector<uint32_t> ggml_vk_find_memory_properties(const vk::PhysicalDeviceMemoryProperties* mem_props, vk::MemoryRequirements* mem_req, vk::MemoryPropertyFlags flags) {
    std::vector<uint32_t> indices;

    for (uint32_t i = 0; i < mem_props->memoryTypeCount; ++i) {
        vk::MemoryType memory_type = mem_props->memoryTypes[i];
        if ((mem_req->memoryTypeBits & ((uint64_t)1 << i)) &&
            (flags & memory_type.propertyFlags) == flags &&
            mem_props->memoryHeaps[memory_type.heapIndex].size >= mem_req->size) {
            indices.push_back(i);
        }
    }
    return indices;
}

// Import host pages as one device allocation.  req_bits restrict the memory types to the ones the buffers bound to the
// allocation accept, or 0 when it is imported before its buffers exist.  Returns false when the driver refuses the
// pointer or no type matches.
static bool ggml_vk_import_host_memory(vk_device & device, void * host_ptr, size_t size, uint32_t req_bits,
                                       vk::DeviceMemory & memory, uint32_t & memory_type,
                                       vk::MemoryPropertyFlags & memory_flags, std::string & last_error) {
    if (!device->external_memory_host) {
        last_error = "VK_EXT_external_memory_host is not enabled";
        return false;
    }

    vk::MemoryHostPointerPropertiesEXT host_pointer_props;
    try {
        host_pointer_props = device->device.getMemoryHostPointerPropertiesEXT(
                vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT, host_ptr);
    } catch (vk::SystemError & e) {
        last_error = e.what();
        return false;
    }

    // The imported allocation has to be a whole multiple of the alignment the driver reports.  The host pages are
    // anonymous, so rounding up stays inside the allocation.
    const size_t host_align = std::max<size_t>(device->min_imported_host_pointer_alignment, 1);
    const size_t import_size = (size + host_align - 1) / host_align * host_align;

    const vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();

    const vk::MemoryPriorityAllocateInfoEXT mem_priority_info { 1.0f };
    vk::MemoryAllocateFlagsInfo mem_flags_info { device->buffer_device_address
            ? vk::MemoryAllocateFlags(vk::MemoryAllocateFlagBits::eDeviceAddress) : vk::MemoryAllocateFlags() };
    if (device->memory_priority) {
        mem_flags_info.setPNext(&mem_priority_info);
    }

    // The driver names the types that can carry imported memory.  Take the first type that matches a preference
    // exactly, device-local first: on this iGPU the import is the same physical page the CPU reads.
    const vk::MemoryPropertyFlags import_preferences[] = {
        vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
        vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        vk::MemoryPropertyFlagBits::eHostVisible,
    };

    for (const vk::MemoryPropertyFlags & want : import_preferences) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (!(host_pointer_props.memoryTypeBits & (1u << i))) {
                continue;
            }
            if (req_bits != 0 && !(req_bits & (1u << i))) {
                continue;
            }
            if ((mem_props.memoryTypes[i].propertyFlags & want) != want) {
                continue;
            }
            vk::ImportMemoryHostPointerInfoEXT import_info;
            import_info.handleType = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
            import_info.pHostPointer = host_ptr;
            import_info.setPNext(&mem_flags_info);
            try {
                memory = device->device.allocateMemory({ import_size, i, &import_info });
            } catch (const vk::SystemError & e) {
                last_error = e.what();
                continue;
            }
            memory_type = i;
            memory_flags = mem_props.memoryTypes[i].propertyFlags;
            return true;
        }
    }
    fprintf(stderr, "[host-import] reject %zu bytes at %p: host_bits=0x%x req_bits=0x%x last=%s\n",
            size, host_ptr, (unsigned) host_pointer_props.memoryTypeBits, (unsigned) req_bits,
            last_error.empty() ? "(no type matched the flags)" : last_error.c_str());
    fflush(stderr);
    return false;
}

static vk_buffer ggml_vk_create_buffer(vk_device& device, size_t size, const std::initializer_list<vk::MemoryPropertyFlags> & req_flags_list,
                                       void *import_ptr = nullptr) {
    VK_LOG_DEBUG("ggml_vk_create_buffer(" << device->name << ", " << size << ", " << to_string(req_flags_list.begin()[0]) << ", " << to_string(req_flags_list.begin()[req_flags_list.size()-1]) << ")");
    if (size > device->max_buffer_size) {
        throw vk::OutOfDeviceMemoryError("Requested buffer size exceeds device buffer size limit");
    }

    vk_buffer buf = std::make_shared<vk_buffer_struct>();

    if (size == 0) {
        buf->size = 0;
        return buf;
    }

    vk::BufferUsageFlags usage_flags = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst;
    vk::MemoryAllocateFlags mem_flags {};
    if (device->buffer_device_address) {
        usage_flags |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
        mem_flags |= vk::MemoryAllocateFlagBits::eDeviceAddress;
    }

    vk::BufferCreateInfo buffer_create_info{
        vk::BufferCreateFlags(),
        size,
        usage_flags,
        vk::SharingMode::eExclusive,
        0,
        nullptr,
    };

    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
    if (import_ptr) {
        external_memory_bci.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
        buffer_create_info.setPNext(&external_memory_bci);
    }

    buf->buffer = device->device.createBuffer(buffer_create_info);

    // The address is what the buffer reference shaders use; without it every such dispatch would read address 0.
    if (device->buffer_device_address) {
        VkBufferDeviceAddressInfo address_info = {};
        address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        address_info.buffer = buf->buffer;
        buf->bda_addr = vkGetBufferDeviceAddress(device->device, &address_info);
    }

    vk::MemoryRequirements mem_req = device->device.getBufferMemoryRequirements(buf->buffer);

    vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();

    const vk::MemoryPriorityAllocateInfoEXT mem_priority_info { 1.0f };

    vk::MemoryAllocateFlagsInfo mem_flags_info { mem_flags };

    if (device->memory_priority) {
        mem_flags_info.setPNext(&mem_priority_info);
    }

    uint32_t memory_type_idx = UINT32_MAX;

    if (import_ptr) {
        std::string last_error;
        if (!ggml_vk_import_host_memory(device, import_ptr, size, mem_req.memoryTypeBits, buf->device_memory,
                                        memory_type_idx, buf->memory_property_flags, last_error)) {
            device->device.destroyBuffer(buf->buffer);
            return {};
        }
        fprintf(stderr, "[host-import] %.1f MiB at %p -> memory type %u (flags 0x%x)\n", size / 1024.0 / 1024.0,
                import_ptr, memory_type_idx, (unsigned) mem_props.memoryTypes[memory_type_idx].propertyFlags);
        fflush(stderr);
        buf->imported = true;
    } else {
        for (auto it = req_flags_list.begin(); it != req_flags_list.end(); it++) {
            const auto & req_flags = *it;

            const std::vector<uint32_t> memory_type_indices = ggml_vk_find_memory_properties(&mem_props, &mem_req, req_flags);

            if (memory_type_indices.empty()) {
                continue;
            }

            bool done = false;

            for (auto mtype_it = memory_type_indices.begin(); mtype_it != memory_type_indices.end(); mtype_it++) {
                try {
                    buf->device_memory = device->device.allocateMemory({ mem_req.size, *mtype_it, &mem_flags_info });
                    buf->memory_property_flags = mem_props.memoryTypes[*mtype_it].propertyFlags;
                    done = true;
                    break;
                } catch (const vk::SystemError& e) {
                    // loop and retry
                    // during last attempt throw the exception
                    if (it + 1 == req_flags_list.end() && mtype_it + 1 == memory_type_indices.end()) {
                        device->device.destroyBuffer(buf->buffer);
                        throw e;
                    }
                }
            }

            if (done) {
                break;
            }
        }
    }

    if (!buf->device_memory) {
        device->device.destroyBuffer(buf->buffer);
        throw vk::OutOfDeviceMemoryError("No suitable memory type found");
    }

    buf->ptr = nullptr;

    if (import_ptr) {
        buf->ptr = import_ptr;
    } else {
        if (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
            buf->ptr = device->device.mapMemory(buf->device_memory, 0, VK_WHOLE_SIZE);
        }
    }

    device->device.bindBufferMemory(buf->buffer, buf->device_memory, 0);

    buf->device = device;
    buf->size = size;

    if (device->buffer_device_address) {
        const vk::BufferDeviceAddressInfo addressInfo(buf->buffer);
        buf->bda_addr = device->device.getBufferAddress(addressInfo);
    }

    device->memory_logger->log_allocation(buf, size);

    return buf;
}

vk_buffer ggml_vk_create_buffer_check(vk_device& device, size_t size, vk::MemoryPropertyFlags req_flags, vk::MemoryPropertyFlags fallback_flags) {
    try {
        return ggml_vk_create_buffer(device, size, {req_flags, fallback_flags});
    } catch (const vk::SystemError& e) {
        std::cerr << "ggml_vulkan: Memory allocation of size " << size << " failed." << '\n';
        std::cerr << "ggml_vulkan: " << e.what() << '\n';
        throw e;
    }
}

vk_buffer ggml_vk_create_buffer_device(vk_device& device, size_t size) {
    if (std::getenv("STRATA_VK_TEARDOWN_TRACE") != nullptr) { fprintf(stderr, "[alloc] create_buffer_device size=%zu uma=%d rebar=%d hostmem=%d\n", size, (int) device->uma, (int) device->rebar, (int) device->prefer_host_memory); fflush(stderr); }
    vk_buffer buf;
    try {
        if (device->prefer_host_memory) {
            buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                                                       vk::MemoryPropertyFlagBits::eDeviceLocal});
        } else if (device->uma) {
            // On UMA, prefer host-visible memory so direct tensor borrowing works.
            // If unavailable, fall back to device-local memory.
            buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                                                       vk::MemoryPropertyFlagBits::eDeviceLocal,
                                                       vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent});
        } else if (!device->rebar || device->disable_host_visible_vidmem) {
            if (device->allow_sysmem_fallback) {
                buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal,
                                                           vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent});
            } else {
                buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal});
            }
        } else {
            // use rebar if available, otherwise fallback to device only visible memory
            if (device->allow_sysmem_fallback) {
                buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                                                           vk::MemoryPropertyFlagBits::eDeviceLocal,
                                                           vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent});
            } else {
                buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                                                           vk::MemoryPropertyFlagBits::eDeviceLocal});
            }
        }
    } catch (const vk::SystemError& e) {
        std::cerr << "ggml_vulkan: Device memory allocation of size " << size << " failed." << '\n';
        std::cerr << "ggml_vulkan: " << e.what() << '\n';
        throw e;
    }

    return buf;
}

// One import per chunk instead of one per tensor buffer.  A chunk is one anonymous allocation, imported once; its
// buffers are bound at aligned offsets.  A chunk starts at 64 MiB and grows with the class: the next chunk is sized
// for the range that needs it plus up to as much again, and the size target doubles per chunk up to the driver's
// per-allocation limit (1 GiB on this device).  A range the cap cannot hold falls back to one import of its own.
static constexpr size_t vk_import_chunk_min      = 64ull * 1024 * 1024;
static constexpr size_t vk_import_chunk_rounding =  4ull * 1024 * 1024;
static constexpr size_t vk_import_chunk_cap      = 1024ull * 1024 * 1024;

// Return [offset, offset + size) to a chunk and coalesce it with its neighbours.
static void ggml_vk_import_chunk_give(vk_import_chunk & chunk, size_t offset, size_t size) {
    size_t pos = 0;
    while (pos < chunk.free_ranges.size() && chunk.free_ranges[pos].offset < offset) {
        pos++;
    }
    chunk.free_ranges.insert(chunk.free_ranges.begin() + (long) pos, { offset, size });
    if (pos + 1 < chunk.free_ranges.size() &&
        chunk.free_ranges[pos].offset + chunk.free_ranges[pos].size == chunk.free_ranges[pos + 1].offset) {
        chunk.free_ranges[pos].size += chunk.free_ranges[pos + 1].size;
        chunk.free_ranges.erase(chunk.free_ranges.begin() + (long) (pos + 1));
    }
    if (pos > 0 && chunk.free_ranges[pos - 1].offset + chunk.free_ranges[pos - 1].size == chunk.free_ranges[pos].offset) {
        chunk.free_ranges[pos - 1].size += chunk.free_ranges[pos].size;
        chunk.free_ranges.erase(chunk.free_ranges.begin() + (long) pos);
    }
}

// Take the first free range that fits size bytes at an offset aligned to align.
static bool ggml_vk_import_chunk_take(vk_import_chunk & chunk, size_t size, size_t align, size_t & offset) {
    for (size_t i = 0; i < chunk.free_ranges.size(); i++) {
        const vk_import_range range = chunk.free_ranges[i];
        const size_t begin = (range.offset + align - 1) / align * align;
        if (begin + size > range.offset + range.size) {
            continue;
        }
        chunk.free_ranges.erase(chunk.free_ranges.begin() + (long) i);
        size_t insert_at = i;
        if (begin > range.offset) {
            chunk.free_ranges.insert(chunk.free_ranges.begin() + (long) insert_at, { range.offset, begin - range.offset });
            insert_at++;
        }
        if (begin + size < range.offset + range.size) {
            chunk.free_ranges.insert(chunk.free_ranges.begin() + (long) insert_at,
                                     { begin + size, range.offset + range.size - (begin + size) });
        }
        offset = begin;
        return true;
    }
    return false;
}

vk_buffer ggml_vk_import_arena_buffer(vk_device & device, size_t size) {
    if (size == 0 || size > device->max_buffer_size) {
        return {};
    }

    std::lock_guard<std::mutex> guard(device->import_arena_mutex);

    // The buffer object comes first: its memory requirements decide the alignment and the memory types it accepts.
    vk::BufferUsageFlags usage_flags = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc |
                                       vk::BufferUsageFlagBits::eTransferDst;
    if (device->buffer_device_address) {
        usage_flags |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
    }
    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
    external_memory_bci.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
    vk::BufferCreateInfo buffer_create_info{ vk::BufferCreateFlags(), size, usage_flags, vk::SharingMode::eExclusive, 0, nullptr };
    buffer_create_info.setPNext(&external_memory_bci);

    vk::Buffer buffer;
    try {
        buffer = device->device.createBuffer(buffer_create_info);
    } catch (const vk::SystemError & e) {
        fprintf(stderr, "[host-import] arena: createBuffer for %.1f MiB failed (%s)\n", size / 1024.0 / 1024.0, e.what());
        fflush(stderr);
        return {};
    }

    const vk::MemoryRequirements mem_req = device->device.getBufferMemoryRequirements(buffer);

    const size_t host_align = std::max<size_t>(device->min_imported_host_pointer_alignment, 4096);
    const size_t align = std::max(std::max(host_align, (size_t) mem_req.alignment), (size_t) 4096);
    // The driver can round the requirement up past the buffer size; the chunk has to keep the rounded range.
    const size_t span = std::max<size_t>(size, (size_t) mem_req.size);

    // One imported allocation cannot be larger than the driver's per-allocation limit, and this port caps it at 1 GiB
    // on purpose.  A range past the cap is not imported as a chunk; the caller gets the private-import fallback.
    const size_t cap = std::min<size_t>(vk_import_chunk_cap, device->max_memory_allocation_size);
    const size_t cap_aligned = cap / host_align * host_align;
    if (span > cap_aligned) {
        device->device.destroyBuffer(buffer);
        if (device->import_arena_fallbacks++ == 0) {
            fprintf(stderr, "[host-import] arena: a %.1f MiB range is past the %.1f MiB per-import cap; importing each "
                    "buffer on its own\n", span / 1024.0 / 1024.0, cap_aligned / 1024.0 / 1024.0);
            fflush(stderr);
        }
        return {};
    }

    size_t chunk_index = SIZE_MAX;
    size_t offset = 0;
    for (size_t i = 0; i < device->import_arena.size(); i++) {
        vk_import_chunk & chunk = device->import_arena[i];
        if (!(mem_req.memoryTypeBits & (1u << chunk.memory_type))) {
            continue;
        }
        if (ggml_vk_import_chunk_take(chunk, span, align, offset)) {
            chunk_index = i;
            break;
        }
    }

    if (chunk_index == SIZE_MAX) {
        // Grow with the class, but never reserve more than twice the range that needs the chunk: an import class can
        // end at any buffer, and bytes reserved for buffers that never come are bytes the rest of the load cannot use.
        const size_t need = (span + vk_import_chunk_rounding - 1) / vk_import_chunk_rounding * vk_import_chunk_rounding;
        const size_t headroom = need > cap_aligned / 2 ? cap_aligned : need * 2;
        size_t chunk_size = std::max(need, std::min(device->import_arena_chunk_target, headroom));
        chunk_size = (chunk_size + host_align - 1) / host_align * host_align;
        chunk_size = std::min(chunk_size, cap_aligned);
        if (chunk_size < span) {
            // span <= cap_aligned and need >= span, so this cannot happen.
            device->device.destroyBuffer(buffer);
            return {};
        }

        void * host_ptr = portable_aligned_malloc(host_align, chunk_size);
        if (host_ptr == nullptr) {
            device->device.destroyBuffer(buffer);
            if (device->import_arena_fallbacks++ == 0) {
                fprintf(stderr, "[host-import] arena: no host memory for a %.1f MiB chunk; importing each buffer on its own\n",
                        chunk_size / 1024.0 / 1024.0);
                fflush(stderr);
            }
            return {};
        }

        vk::DeviceMemory memory;
        uint32_t memory_type = UINT32_MAX;
        vk::MemoryPropertyFlags flags;
        std::string last_error;
        if (!ggml_vk_import_host_memory(device, host_ptr, chunk_size, mem_req.memoryTypeBits, memory, memory_type,
                                        flags, last_error)) {
            portable_aligned_free(host_ptr);
            device->device.destroyBuffer(buffer);
            if (device->import_arena_fallbacks++ == 0) {
                size_t u0 = 0, b0 = 0, u1 = 0, b1 = 0;
                ggml_vk_heap_usage(device, 0, u0, b0);
                ggml_vk_heap_usage(device, 1, u1, b1);
                fprintf(stderr, "[host-import] arena: chunk import failed (%s) after %.1f MiB in %zu chunk(s); "
                        "heap0 %.0f/%.0f MiB, heap1 %.0f/%.0f MiB; importing each buffer on its own\n",
                        last_error.empty() ? "driver refused" : last_error.c_str(),
                        device->host_import_bytes / 1024.0 / 1024.0, device->import_arena.size(),
                        u0 / 1024.0 / 1024.0, b0 / 1024.0 / 1024.0, u1 / 1024.0 / 1024.0, b1 / 1024.0 / 1024.0);
                fflush(stderr);
            }
            return {};
        }

        vk_import_chunk chunk;
        chunk.ptr = host_ptr;
        chunk.size = chunk_size;
        chunk.memory = memory;
        chunk.flags = flags;
        chunk.memory_type = memory_type;
        chunk.free_ranges.push_back({ 0, chunk_size });
        device->import_arena.push_back(std::move(chunk));
        chunk_index = device->import_arena.size() - 1;
        device->host_import_bytes += chunk_size;
        device->import_arena_imports++;
        device->import_arena_chunk_target = std::min(cap_aligned,
                std::max(vk_import_chunk_min, device->import_arena_chunk_target * 2));
        // The heap matters: an imported page is charged to the memory type's heap, which on this iGPU is the
        // device-local one (24379 MiB), not the whole 48 GiB of RAM.
        const vk::PhysicalDeviceMemoryProperties mem_props = device->physical_device.getMemoryProperties();
        const uint32_t heap_index = mem_props.memoryTypes[memory_type].heapIndex;
        size_t heap_used = 0;
        size_t heap_budget = 0;
        ggml_vk_heap_usage(device, heap_index, heap_used, heap_budget);
        fprintf(stderr, "[host-import] arena chunk %zu: %.1f MiB at %p -> memory type %u (heap %u, %.0f MiB, "
                "used %.0f/%.0f MiB, flags 0x%x); %zu chunk(s), %zu import(s), %.1f MiB imported, next target %.0f MiB\n",
                chunk_index, chunk_size / 1024.0 / 1024.0, host_ptr, memory_type, heap_index,
                mem_props.memoryHeaps[heap_index].size / 1024.0 / 1024.0, heap_used / 1024.0 / 1024.0,
                heap_budget / 1024.0 / 1024.0, (unsigned) flags, device->import_arena.size(),
                device->import_arena_imports, device->host_import_bytes / 1024.0 / 1024.0,
                device->import_arena_chunk_target / 1024.0 / 1024.0);
        fflush(stderr);

        if (!ggml_vk_import_chunk_take(device->import_arena[chunk_index], span, align, offset)) {
            // A fresh chunk is at least the rounded requirement and offset 0 is aligned, so this cannot happen.
            device->device.destroyBuffer(buffer);
            return {};
        }
    }

    vk_import_chunk & chunk = device->import_arena[chunk_index];
    try {
        device->device.bindBufferMemory(buffer, chunk.memory, offset);
    } catch (const vk::SystemError & e) {
        ggml_vk_import_chunk_give(chunk, offset, span);
        device->device.destroyBuffer(buffer);
        if (device->import_arena_fallbacks++ == 0) {
            fprintf(stderr, "[host-import] arena: bind of %.1f MiB at chunk %zu offset %zu failed (%s); "
                    "importing each buffer on its own\n", size / 1024.0 / 1024.0, chunk_index, offset, e.what());
            fflush(stderr);
        }
        return {};
    }

    vk_buffer buf = std::make_shared<vk_buffer_struct>();
    buf->buffer          = buffer;
    buf->device_memory   = chunk.memory;
    buf->memory_property_flags = chunk.flags;
    buf->ptr             = (uint8_t *) chunk.ptr + offset;
    buf->size            = size;
    buf->imported        = true;
    buf->imported_shared = true;
    buf->memory_offset   = offset;
    buf->memory_span     = span;
    buf->device          = device;

    if (device->buffer_device_address) {
        const vk::BufferDeviceAddressInfo address_info(buffer);
        buf->bda_addr = device->device.getBufferAddress(address_info);
    }

    device->memory_logger->log_allocation(buf, size);
    device->host_import_dirty = true;
    device->import_arena_ranges++;
    device->import_arena_range_bytes += span;
    fprintf(stderr, "[host-import] arena range %.1f MiB at %p (chunk %zu offset %zu) -> %zu chunk(s), %zu range(s), "
            "%.1f MiB in ranges\n", size / 1024.0 / 1024.0, buf->ptr, chunk_index, offset,
            device->import_arena.size(), device->import_arena_ranges, device->import_arena_range_bytes / 1024.0 / 1024.0);
    fflush(stderr);

    return buf;
}

void vk_device_struct::import_arena_free_range(vk::DeviceMemory memory, size_t offset, size_t size) {
    std::lock_guard<std::mutex> guard(import_arena_mutex);
    for (vk_import_chunk & chunk : import_arena) {
        if (chunk.memory != memory) {
            continue;
        }
        ggml_vk_import_chunk_give(chunk, offset, size);
        if (import_arena_ranges > 0) {
            import_arena_ranges--;
        }
        if (import_arena_range_bytes >= size) {
            import_arena_range_bytes -= size;
        }
        return;
    }
}

void vk_device_struct::import_arena_destroy() {
    std::lock_guard<std::mutex> guard(import_arena_mutex);
    if (import_arena.empty() && import_arena_private == 0) {
        return;
    }

    size_t imported = 0;
    for (vk_import_chunk & chunk : import_arena) {
        imported += chunk.size;
        device.freeMemory(chunk.memory);
        portable_aligned_free(chunk.ptr);
    }
    fprintf(stderr, "[host-import] arena release: %zu chunk(s), %zu import(s), %zu private import(s), %zu range(s) "
            "still bound (%.1f MiB), %zu fallback(s), %.1f MiB imported in chunks\n", import_arena.size(),
            import_arena_imports, import_arena_private, import_arena_ranges, import_arena_range_bytes / 1024.0 / 1024.0,
            import_arena_fallbacks, imported / 1024.0 / 1024.0);
    fflush(stderr);
    import_arena.clear();
    import_arena_ranges = 0;
    import_arena_range_bytes = 0;
}

void ggml_vk_destroy_buffer(vk_buffer& buf) {
    if (buf == nullptr) {
        return;
    }

    if (std::getenv("STRATA_VK_TEARDOWN_TRACE") != nullptr) {
        fprintf(stderr, "[buf] destroy %p size=%zu\n", (void *) buf.get(), (size_t) buf->size);
        fflush(stderr);
    }

    if (buf->device != nullptr) {
        buf->device->memory_logger->log_deallocation(buf);
    }
    if (std::getenv("STRATA_VK_TEARDOWN_TRACE") != nullptr) {
        fprintf(stderr, "[buf]   logged, resetting\n");
        fflush(stderr);
    }

    buf.reset();

    if (std::getenv("STRATA_VK_TEARDOWN_TRACE") != nullptr) {
        fprintf(stderr, "[buf]   reset done\n");
        fflush(stderr);
    }
}

// caller must hold host_allocations_mutex
static size_t ggml_vk_host_allocation_find(const void * ptr) {
    for (size_t i = 0; i < vk_instance.host_allocations.size(); i++) {
        const uint8_t * base = (const uint8_t *) vk_instance.host_allocations[i].base;
        if (ptr >= base && ptr < base + vk_instance.host_allocations[i].size) {
            return i;
        }
    }
    return SIZE_MAX;
}

void * ggml_vk_host_malloc(size_t size) {
    VK_LOG_MEMORY("ggml_vk_host_malloc(" << size << ")");

    ggml_vk_instance_init();

    if (vk_instance.multi_device) {
        const size_t align      = std::max<size_t>(vk_instance.host_import_alignment, TENSOR_ALIGNMENT);
        const size_t alloc_size = (size + align - 1) / align * align;

        void * ptr = portable_aligned_malloc(align, alloc_size);
        if (ptr == nullptr) {
            return nullptr;
        }
        vk_host_allocation entry;
        entry.base = ptr;
        entry.size = alloc_size;

        std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
        vk_instance.host_allocations.push_back(std::move(entry));
        return ptr;
    }

    vk_device dev0 = ggml_vk_get_device(0);
    vk_buffer buf;
    try {
        buf = ggml_vk_create_buffer(dev0, size,
            {vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
             vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent});
    } catch (vk::SystemError&) {
        return nullptr;
    }

    if (!(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible)) {
        fprintf(stderr, "WARNING: failed to allocate %.2f MB of pinned memory\n", size / 1024.0 / 1024.0);
        ggml_vk_destroy_buffer(buf);
        return nullptr;
    }

    vk_host_allocation entry;
    entry.base             = buf->ptr;
    entry.size             = size;
    entry.views[dev0->idx] = buf;

    std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
    vk_instance.host_allocations.push_back(std::move(entry));
    return buf->ptr;
}

void ggml_vk_host_free(void * ptr) {
    if (ptr == nullptr) {
        return;
    }
    VK_LOG_MEMORY("ggml_vk_host_free(" << ptr << ")");

    vk_host_allocation entry;
    {
        std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
        const size_t index = ggml_vk_host_allocation_find(ptr);
        if (index == SIZE_MAX) {
            fprintf(stderr, "WARNING: failed to free pinned memory: memory not in map\n");
            return;
        }
        entry = std::move(vk_instance.host_allocations[index]);
        vk_instance.host_allocations.erase(vk_instance.host_allocations.begin() + index);
    }

    for (auto & view : entry.views) {
        ggml_vk_destroy_buffer(view);
    }
    if (vk_instance.multi_device) {
        portable_aligned_free(entry.base);
    }
}

void ggml_vk_host_get(const vk_device& device, const void * ptr, vk_buffer& buf, size_t& buf_offset) {
    buf = nullptr;
    buf_offset = 0;

    std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);

    const size_t index = ggml_vk_host_allocation_find(ptr);
    if (index == SIZE_MAX) {
        return;
    }
    vk_host_allocation & entry = vk_instance.host_allocations[index];

    if (entry.views[device->idx] == nullptr) {
        const uint32_t bit = 1u << device->idx;
        if (!vk_instance.multi_device || !vk_instance.device_host_buffer_import[device->idx] || (vk_instance.host_import_failed & bit)) {
            return;
        }
        GGML_ASSERT(device->external_memory_host);
        // const only propagates from the const context; the pointee is mutable
        entry.views[device->idx] = ggml_vk_buffer_from_host_ptr(const_cast<vk_device&>(device), entry.base, entry.size);
        if (entry.views[device->idx] == nullptr) {
            vk_instance.host_import_failed |= bit;
            GGML_LOG_WARN("ggml_vulkan: %s: host memory import failed, using staging\n", device->name.c_str());
            return;
        }
    }

    buf = entry.views[device->idx];
    buf_offset = (const uint8_t *) ptr - (const uint8_t *) entry.base;
}

void ggml_vk_ensure_sync_staging_buffer(vk_device& device, size_t size) {
    if (device->sync_staging == nullptr || device->sync_staging->size < size) {
        VK_LOG_MEMORY("ggml_vk_ensure_sync_staging_buffer(" << size << ")");
        ggml_vk_destroy_buffer(device->sync_staging);
        device->sync_staging = ggml_vk_create_buffer_check(device, size,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }
}

void ggml_vk_ensure_sync_staging_buffer(ggml_backend_vk_context * ctx, size_t size) {
    if (ctx->sync_staging == nullptr || ctx->sync_staging->size < size) {
        VK_LOG_MEMORY("ggml_vk_ensure_sync_staging_buffer(" << size << ")");
        ggml_vk_destroy_buffer(ctx->sync_staging);
        ctx->sync_staging = ggml_vk_create_buffer_check(ctx->device, size,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }
}

static vk_context ggml_vk_begin_sync_ctx(vk_device & device, vk_command_pool & pool) {
    vk_context subctx = ggml_vk_create_temporary_context(pool);
    ggml_vk_ctx_begin(device, subctx);
    return subctx;
}

static void ggml_vk_submit_sync(vk_device & device, vk_context & subctx) {
    ggml_vk_ctx_end(subctx);

    for (auto & cpy : subctx->in_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }

    for (auto & mset : subctx->memsets) {
        memset(mset.dst, mset.val, mset.n);
    }

    ggml_vk_submit(subctx, device->fence);
    VK_CHECK(device->device.waitForFences({ device->fence }, true, UINT64_MAX), "vk_submit_sync waitForFences", device);
    device->device.resetFences({ device->fence });
    ggml_vk_queue_command_pools_cleanup(device);

    for (auto & cpy : subctx->out_memcpys) {
        memcpy(cpy.dst, cpy.src, cpy.n);
    }
}

static void ggml_vk_buffer_write_nc_async(ggml_backend_vk_context * ctx, vk_context& subctx, vk_buffer& dst, size_t offset, const ggml_tensor * tensor, bool sync_staging = false) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_nc_async(" << tensor << ")");
    GGML_ASSERT(!ggml_is_contiguous(tensor));
    // Buffer is already mapped
    if(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
        std::cerr << "ggml_vulkan: buffer_write_nc_async dst buffer is host_visible. Use synchronous write." << '\n';
        GGML_ABORT("fatal error");
    }
    // Check if src is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(ctx->device, tensor->data, buf, buf_offset);

    const uint64_t ne0 = tensor->ne[0];
    const uint64_t ne1 = tensor->ne[1];
    const uint64_t ne2 = tensor->ne[2];
    const uint64_t ne3 = tensor->ne[3];
    const uint64_t nb0 = tensor->nb[0];
    const uint64_t nb1 = tensor->nb[1];
    const uint64_t nb2 = tensor->nb[2];
    const uint64_t nb3 = tensor->nb[3];
    const ggml_type type = tensor->type;
    const uint64_t ts = ggml_type_size(type);
    const uint64_t bs = ggml_blck_size(type);

    const uint64_t dstnb0 = ts;
    const uint64_t dstnb1 = dstnb0*(ne0/bs);
    const uint64_t dstnb2 = dstnb1*ne1;
    const uint64_t dstnb3 = dstnb2*ne2;

    const uint64_t ne = ggml_nelements(tensor);

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        std::vector<vk::BufferCopy> slices;

        for (uint64_t i3 = 0; i3 < ne3; i3++) {
            for (uint64_t i2 = 0; i2 < ne2; i2++) {
                // Find longest contiguous slice
                if (ne1*nb1 == dstnb2) {
                    slices.push_back({ buf_offset + i3*nb3 + i2*nb2, offset + i3*dstnb3 + i2*dstnb2, dstnb2 });
                } else {
                    for (uint64_t i1 = 0; i1 < ne1; i1++) {
                        if (ne0*nb0/bs == dstnb1) {
                            slices.push_back({ buf_offset + i3*nb3 + i2*nb2 + i1*nb1, offset + i3*dstnb3 + i2*dstnb2 + i1*dstnb1, dstnb1 });
                        } else {
                            const uint64_t s_off = buf_offset + i3*nb3 + i2*nb2 + i1*nb1;
                            const uint64_t d_off = offset + i3*dstnb3 + i2*dstnb2 + i1*dstnb1;
                            for (uint64_t i0 = 0; i0 < ne0; i0++) {
                                slices.push_back({ s_off + i0*nb0, d_off + i0*dstnb0, dstnb0 });
                            }
                        }
                    }
                }
            }
        }

        ggml_vk_sync_buffers(ctx, subctx);
        subctx->s->buffer->buf.copyBuffer(buf->buffer, dst->buffer, slices);
        return;
    }

    if (!sync_staging) {
        GGML_ABORT("Asynchronous write to non-pinned memory not supported");
    }

    // Staging buffer required
    vk_buffer& staging = ctx->device->sync_staging;
    const uint64_t copy_size = ts*ne/bs;
    ggml_vk_ensure_sync_staging_buffer(ctx->device, copy_size);
    VkBufferCopy buf_copy{ 0, offset, copy_size };

    ggml_vk_sync_buffers(ctx, subctx);
    vkCmdCopyBuffer(subctx->s->buffer->buf, (VkBuffer)staging->buffer, (VkBuffer)dst->buffer, 1, &buf_copy);

    for (uint64_t i3 = 0; i3 < ne3; i3++) {
        for (uint64_t i2 = 0; i2 < ne2; i2++) {
            // Find longest contiguous slice
            if (ne1*nb1 == dstnb2) {
                deferred_memcpy((uint8_t *)staging->ptr + i3*dstnb3 + i2*dstnb2, (const uint8_t *) tensor->data + buf_offset + i3*nb3 + i2*nb2, dstnb2, &subctx->in_memcpys);
            } else {
                for (uint64_t i1 = 0; i1 < ne1; i1++) {
                    if (ne0*nb0/bs == dstnb1) {
                        deferred_memcpy((uint8_t *)staging->ptr + i3*dstnb3 + i2*dstnb2 + i1*dstnb1, (const uint8_t *) tensor->data + buf_offset + i3*nb3 + i2*nb2 + i1*nb1, dstnb1, &subctx->in_memcpys);
                    } else {
                        const uint64_t s_off = buf_offset + i3*nb3 + i2*nb2 + i1*nb1;
                        const uint64_t d_off = i3*dstnb3 + i2*dstnb2 + i1*dstnb1;
                        for (uint64_t i0 = 0; i0 < ne0; i0++) {
                            deferred_memcpy((uint8_t *)staging->ptr + d_off + i0*dstnb0, (const uint8_t *) tensor->data + s_off + i0*nb0, dstnb0, &subctx->in_memcpys);
                        }
                    }
                }
            }
        }
    }
}

bool ggml_vk_buffer_write_2d_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_2d_async(" << width << ", " << height << ")");
    // Check if src is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(dst->device, src, buf, buf_offset);

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        std::vector<vk::BufferCopy> slices(1);
        if (width == spitch && width == dpitch) {
            // Only do single write if stride is equal
            slices[0].srcOffset = buf_offset;
            slices[0].dstOffset = offset;
            slices[0].size = width * height;
        } else {
            slices.resize(height);
            for (size_t i = 0; i < height; i++) {
                slices[i].srcOffset = buf_offset + i * spitch;
                slices[i].dstOffset = offset + i * dpitch;
                slices[i].size = width;
            }
        }

        ggml_vk_sync_buffers(nullptr, subctx);
        subctx->s->buffer->buf.copyBuffer(buf->buffer, dst->buffer, slices);
        return true;
    }
    VK_LOG_DEBUG("STAGING");

    if (!sync_staging) {
        // copy was not handled caller needs to fall back
        return false;
    }

    // Staging buffer required
    const size_t staging_size = width * height;
    ggml_vk_ensure_sync_staging_buffer(dst->device, staging_size);

    vk_buffer& staging_buffer = dst->device->sync_staging;

    std::vector<vk::BufferCopy> slices(1);
    if (width == dpitch) {
        slices[0].srcOffset = 0;
        slices[0].dstOffset = offset;
        slices[0].size = staging_size;
    } else {
        slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            slices[i].srcOffset = i * width;
            slices[i].dstOffset = offset + i * dpitch;
            slices[i].size = width;
        }
    }

    ggml_vk_sync_buffers(nullptr, subctx);
    subctx->s->buffer->buf.copyBuffer(staging_buffer->buffer, dst->buffer, slices);

    if (width == spitch) {
        deferred_memcpy((uint8_t *)staging_buffer->ptr, src, staging_size, &subctx->in_memcpys);
    } else {
        for (size_t i = 0; i < height; i++) {
            deferred_memcpy((uint8_t *)staging_buffer->ptr + i * width, (const uint8_t *) src + i * spitch, width, &subctx->in_memcpys);
        }
    }
    return true;
}

bool ggml_vk_buffer_write_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t size, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_async(" << size << ")");
    return ggml_vk_buffer_write_2d_async(subctx, dst, offset, src, size, size, size, 1, sync_staging);
}

void ggml_vk_buffer_write_2d(vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_2d(" << width << ", " << height << ")");
    // Buffer is already mapped
    if(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
        GGML_ASSERT(dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);

        if (width == spitch && width == dpitch) {
            memcpy((uint8_t *)dst->ptr + offset, src, width * height);
        } else {
            for (size_t i = 0; i < height; i++) {
                memcpy((uint8_t *)dst->ptr + offset + i * dpitch, (const uint8_t *) src + i * spitch, width);
            }
        }
        if (dst->imported) {
            dst->device->host_import_dirty = true;
        }
    } else {
        std::lock_guard<std::recursive_mutex> guard(dst->device->mutex);

        vk_context subctx = ggml_vk_begin_sync_ctx(dst->device, dst->device->transfer_queue->cmd_pool);
        bool ret = ggml_vk_buffer_write_2d_async(subctx, dst, offset, src, spitch, dpitch, width, height, true);
        GGML_ASSERT(ret);
        ggml_vk_submit_sync(dst->device, subctx);
    }
}

void ggml_vk_buffer_write(vk_buffer& dst, size_t offset, const void * src, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_write(" << size << ")");
    ggml_vk_buffer_write_2d(dst, offset, src, size, size, size, 1);
}

bool ggml_vk_buffer_read_2d_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_2d_async(offset=" << offset << ", width=" << width << ", height=" << height << ")");
    GGML_ASSERT(width > 0);
    GGML_ASSERT(height > 0);
    GGML_ASSERT(src != nullptr);

    // TODO: staging_offset is not used

    // Check if dst is pinned memory
    vk_buffer buf = nullptr;
    size_t buf_offset = 0;
    ggml_vk_host_get(src->device, dst, buf, buf_offset);

    std::vector<vk::BufferCopy> slices(1);
    if (width == spitch && width == dpitch) {
        // Only do single write if stride is equal
        slices[0].srcOffset = offset;
        slices[0].dstOffset = buf_offset;
        slices[0].size = width * height;
    } else {
        slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            slices[i].srcOffset = offset + i * spitch;
            slices[i].dstOffset = buf_offset + i * dpitch;
            slices[i].size = width;
        }
    }

    if (buf != nullptr) {
        // Memory is pinned, use as staging buffer
        ggml_vk_sync_buffers(nullptr, subctx);
        subctx->s->buffer->buf.copyBuffer(src->buffer, buf->buffer, slices);

        return true;
    }
    VK_LOG_DEBUG("STAGING");

    if (!sync_staging) {
        // copy was not handled caller needs to fall back
        return false;
    }

    // Fall back to staging buffer
    const size_t staging_size = width * height;
    ggml_vk_ensure_sync_staging_buffer(src->device, staging_size);

    vk_buffer& staging_buffer = src->device->sync_staging;

    std::vector<vk::BufferCopy> staging_slices(1);
    if (width == spitch) {
        staging_slices[0].srcOffset = offset;
        staging_slices[0].dstOffset = 0;
        staging_slices[0].size = staging_size;
    } else {
        staging_slices.resize(height);
        for (size_t i = 0; i < height; i++) {
            staging_slices[i].srcOffset = offset + i * spitch;
            staging_slices[i].dstOffset = i * width;
            staging_slices[i].size = width;
        }
    }

    ggml_vk_sync_buffers(nullptr, subctx);
    subctx->s->buffer->buf.copyBuffer(src->buffer, staging_buffer->buffer, staging_slices);

    if (width == dpitch) {
        deferred_memcpy(dst, staging_buffer->ptr, staging_size, &subctx->out_memcpys);
    } else {
        for (size_t i = 0; i < height; i++) {
            deferred_memcpy((uint8_t *) dst + i * dpitch, (const uint8_t *) staging_buffer->ptr + i * width, width, &subctx->out_memcpys);
        }
    }
    return true;
}

static bool ggml_vk_buffer_read_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t size, bool sync_staging = false) {
    return ggml_vk_buffer_read_2d_async(subctx, src, offset, dst, size, size, size, 1, sync_staging);
}

static bool ggml_vk_buffer_host_read_direct(const vk_buffer & buf) {
    // If the device is not an UMA device the memory is host-accessible through rebar. While writing
    // through PCIe is sufficient fast reading back data from PCIe is slower than going through
    // the HW device to host copy path.
    // UMA: uncached host-visible memory is write-combined, CPU reads are slow (except Nvidia, based on benchmarks)
    const bool slow_host_read = buf->device->vendor_id != VK_VENDOR_ID_NVIDIA &&
                                !(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCached);
    return (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) && buf->device->uma && !slow_host_read;
}

void ggml_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_2d(" << src->buffer << ", " << offset << ", " << width << ", " << height << ")");

    if (ggml_vk_buffer_host_read_direct(src)) {
        GGML_ASSERT(src->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);

        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);
        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->compute_queue->cmd_pool);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            { { vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eHostRead } },
            {}, {});
        ggml_vk_submit_sync(src->device, subctx);

        if (width == spitch && width == dpitch) {
            memcpy(dst, (const uint8_t *) src->ptr + offset, width * height);
        } else {
            for (size_t i = 0; i < height; i++) {
                memcpy((uint8_t *) dst + i * dpitch, (const uint8_t *) src->ptr + offset + i * spitch, width);
            }
        }
    } else {
        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);

        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->transfer_queue->cmd_pool);
        bool ret = ggml_vk_buffer_read_2d_async(subctx, src, offset, dst, spitch, dpitch, width, height, true);
        GGML_ASSERT(ret);
        ggml_vk_submit_sync(src->device, subctx);
    }
}

void ggml_vk_buffer_read(vk_buffer& src, size_t offset, void * dst, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_read(" << src->buffer << ", " << offset << ", " << size << ")");
    ggml_vk_buffer_read_2d(src, offset, dst, size, size, size, 1);
}

void ggml_vk_buffer_copy_async(vk_context& ctx, vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_async(" << size << ")");
    // Make sure both buffers are on same device
    GGML_ASSERT(src->device == dst->device);

    VkBufferCopy bc{ src_offset, dst_offset, size };

    vkCmdCopyBuffer(ctx->s->buffer->buf, (VkBuffer)src->buffer, (VkBuffer)dst->buffer, 1, &bc);
}

void ggml_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size) {
    if (src->device == dst->device) {
        std::lock_guard<std::recursive_mutex> guard(src->device->mutex);
        VK_LOG_DEBUG("ggml_vk_buffer_copy(SINGLE_DEVICE, " << size << ")");
        // Copy within the device
        vk_context subctx = ggml_vk_begin_sync_ctx(src->device, src->device->transfer_queue->cmd_pool);
        ggml_vk_buffer_copy_async(subctx, dst, dst_offset, src, src_offset, size);
        ggml_vk_submit_sync(src->device, subctx);
    } else {
        VK_LOG_DEBUG("ggml_vk_buffer_copy(MULTI_DEVICE, " << size << ")");
        // Copy device to device
        ggml_vk_ensure_sync_staging_buffer(src->device, size);

        // Copy to src staging buffer
        ggml_vk_buffer_copy(src->device->sync_staging, 0, src, src_offset, size);
        // Copy to dst buffer
        ggml_vk_buffer_write(dst, dst_offset, src->device->sync_staging->ptr, size);
    }
}

void ggml_vk_buffer_memset_async(vk_context& ctx, vk_buffer& dst, size_t offset, uint32_t c, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_memset_async(" << offset << ", " << c << ", " << size << ")");

    if (dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible &&
        dst->device->uma) {
        deferred_memset((uint8_t*)dst->ptr + offset, c, size, &ctx->memsets);
        return;
    }

    // Fall back to GPU fillBuffer for non-UMA or non-host-visible buffers
    ctx->s->buffer->buf.fillBuffer(dst->buffer, offset, size, c);
}

void ggml_vk_buffer_memset(vk_buffer& dst, size_t offset, uint32_t c, size_t size) {
    VK_LOG_DEBUG("ggml_vk_buffer_memset(" << offset << ", " << c << ", " << size << ")");

    if (dst->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible &&
        dst->device->uma) {
        memset((uint8_t*)dst->ptr + offset, c, size);
        return;
    }

    // vkCmdFillBuffer requires a 4-byte aligned offset and size, so write the unaligned ends from the matching bytes of c
    const size_t end           = offset + size;
    const size_t begin_aligned = std::min(GGML_PAD(offset, 4), end);
    const size_t end_aligned   = std::max(end - end % 4, begin_aligned);

    const uint8_t * c_bytes = (const uint8_t *) &c;
    if (begin_aligned > offset) {
        ggml_vk_buffer_write(dst, offset, c_bytes + offset % 4, begin_aligned - offset);
    }
    if (end > end_aligned) {
        ggml_vk_buffer_write(dst, end_aligned, c_bytes, end - end_aligned);
    }
    if (end_aligned == begin_aligned) {
        return;
    }

    std::lock_guard<std::recursive_mutex> guard(dst->device->mutex);
    vk_context subctx = ggml_vk_begin_sync_ctx(dst->device, dst->device->transfer_queue->cmd_pool);
    subctx->s->buffer->buf.fillBuffer(dst->buffer, begin_aligned, end_aligned - begin_aligned, c);
    ggml_vk_submit_sync(dst->device, subctx);
}

static size_t ggml_vk_staging_size_n(const vk_device & device, const std::vector<vk_buffer_region> & regions) {
    size_t total = 0;
    size_t max   = 0;
    for (const auto & r : regions) {
        vk_buffer pinned;
        size_t pinned_offset;
        ggml_vk_host_get(device, r.host, pinned, pinned_offset);
        if (pinned != nullptr) {
            continue;
        }
        total += r.size;
        max = std::max(max, r.size);
    }
    return std::max(max, std::min(total, (size_t) device->suballocation_block_size));
}

// returns number of regions recorded, stops when staging is full
size_t ggml_vk_buffer_write_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging, size_t * staging_offset) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    size_t i = 0;
    for (; i < n; i++) {
        const vk_buffer_region & r = regions[i];

        vk_buffer pinned = nullptr;
        size_t pinned_offset = 0;
        ggml_vk_host_get(r.buf->device, r.host, pinned, pinned_offset);

        if (pinned != nullptr) {
            subctx->s->buffer->buf.copyBuffer(pinned->buffer, r.buf->buffer, { vk::BufferCopy{ pinned_offset, r.offset, r.size } });
            continue;
        }

        if (staging == nullptr || *staging_offset + r.size > (*staging)->size) {
            break;
        }

        subctx->s->buffer->buf.copyBuffer((*staging)->buffer, r.buf->buffer, { vk::BufferCopy{ *staging_offset, r.offset, r.size } });
        deferred_memcpy((uint8_t *) (*staging)->ptr + *staging_offset, r.host, r.size, &subctx->in_memcpys);
        *staging_offset += r.size;
    }
    return i;
}

// returns number of regions recorded, stops when staging is full
size_t ggml_vk_buffer_read_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging, size_t * staging_offset) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    size_t i = 0;
    for (; i < n; i++) {
        const vk_buffer_region & r = regions[i];

        vk_buffer pinned = nullptr;
        size_t pinned_offset = 0;
        ggml_vk_host_get(r.buf->device, r.host, pinned, pinned_offset);

        if (pinned != nullptr) {
            subctx->s->buffer->buf.copyBuffer(r.buf->buffer, pinned->buffer, { vk::BufferCopy{ r.offset, pinned_offset, r.size } });
            continue;
        }

        if (staging == nullptr || *staging_offset + r.size > (*staging)->size) {
            break;
        }

        subctx->s->buffer->buf.copyBuffer(r.buf->buffer, (*staging)->buffer, { vk::BufferCopy{ r.offset, *staging_offset, r.size } });
        deferred_memcpy(r.host, (const uint8_t *) (*staging)->ptr + *staging_offset, r.size, &subctx->out_memcpys);
        *staging_offset += r.size;
    }
    return i;
}

void ggml_vk_buffer_copy_n_async(vk_context& subctx, const vk_buffer_copy_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_n_async(" << n << ")");
    ggml_vk_sync_buffers(nullptr, subctx);

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_copy_region & r = regions[i];
        GGML_ASSERT(r.src->device == r.dst->device);
        subctx->s->buffer->buf.copyBuffer(r.src->buffer, r.dst->buffer, { vk::BufferCopy{ r.src_offset, r.dst_offset, r.size } });
    }
}

void ggml_vk_buffer_write_n(const vk_buffer_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_write_n(" << n << ")");
    std::vector<vk_buffer_region> pending;

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_region & r = regions[i];
        if (r.size == 0) {
            continue;
        }
        if (r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
            GGML_ASSERT(r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);
            memcpy((uint8_t *) r.buf->ptr + r.offset, r.host, r.size);
            continue;
        }
        GGML_ASSERT(pending.empty() || r.buf->device == pending[0].buf->device);
        pending.push_back(r);
    }

    if (pending.empty()) {
        return;
    }

    vk_device device = pending[0].buf->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    const size_t staging_size = ggml_vk_staging_size_n(device, pending);
    if (staging_size > 0) {
        ggml_vk_ensure_sync_staging_buffer(device, staging_size);
    }

    for (size_t i = 0; i < pending.size();) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
        size_t staging_offset = 0;
        const size_t recorded = ggml_vk_buffer_write_n_async(subctx, pending.data() + i, pending.size() - i, &device->sync_staging, &staging_offset);
        GGML_ASSERT(recorded > 0);
        ggml_vk_submit_sync(device, subctx);
        i += recorded;
    }
}

void ggml_vk_buffer_read_n(const vk_buffer_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_read_n(" << n << ")");
    std::vector<vk_buffer_region> direct;
    std::vector<vk_buffer_region> pending;

    for (size_t i = 0; i < n; i++) {
        const vk_buffer_region & r = regions[i];
        if (r.size == 0) {
            continue;
        }
        GGML_ASSERT((direct.empty() && pending.empty()) || r.buf->device == (direct.empty() ? pending[0] : direct[0]).buf->device);
        if (ggml_vk_buffer_host_read_direct(r.buf)) {
            GGML_ASSERT(r.buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);
            direct.push_back(r);
        } else {
            pending.push_back(r);
        }
    }

    if (direct.empty() && pending.empty()) {
        return;
    }

    vk_device device = (direct.empty() ? pending[0] : direct[0]).buf->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);

    if (!direct.empty()) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->compute_queue->cmd_pool);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            { { vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eHostRead } },
            {}, {});
        ggml_vk_submit_sync(device, subctx);

        for (const auto & r : direct) {
            memcpy(r.host, (const uint8_t *) r.buf->ptr + r.offset, r.size);
        }
    }

    if (pending.empty()) {
        return;
    }

    const size_t staging_size = ggml_vk_staging_size_n(device, pending);
    if (staging_size > 0) {
        ggml_vk_ensure_sync_staging_buffer(device, staging_size);
    }

    for (size_t i = 0; i < pending.size();) {
        vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
        size_t staging_offset = 0;
        const size_t recorded = ggml_vk_buffer_read_n_async(subctx, pending.data() + i, pending.size() - i, &device->sync_staging, &staging_offset);
        GGML_ASSERT(recorded > 0);
        ggml_vk_submit_sync(device, subctx);
        i += recorded;
    }
}

void ggml_vk_buffer_copy_n(const vk_buffer_copy_region * regions, size_t n) {
    VK_LOG_DEBUG("ggml_vk_buffer_copy_n(" << n << ")");
    std::vector<vk_buffer_copy_region> same_device;

    for (size_t i = 0; i < n; i++) {
        vk_buffer_copy_region r = regions[i];
        if (r.size == 0) {
            continue;
        }
        if (r.src->device != r.dst->device) {
            ggml_vk_buffer_copy(r.dst, r.dst_offset, r.src, r.src_offset, r.size);
            continue;
        }
        GGML_ASSERT(same_device.empty() || r.dst->device == same_device[0].dst->device);
        same_device.push_back(std::move(r));
    }

    if (same_device.empty()) {
        return;
    }

    vk_device device = same_device[0].dst->device;
    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    vk_context subctx = ggml_vk_begin_sync_ctx(device, device->transfer_queue->cmd_pool);
    ggml_vk_buffer_copy_n_async(subctx, same_device.data(), same_device.size());
    ggml_vk_submit_sync(device, subctx);
}

ggml_backend_buffer_i ggml_backend_vk_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_vk_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_vk_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_vk_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_vk_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_vk_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_vk_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_vk_buffer_cpy_tensor_n,
};

vk_buffer ggml_vk_buffer_from_host_ptr(vk_device & device, void * ptr, size_t size) {
    if (!device->external_memory_host || size == 0) {
        return {};
    }

    const size_t host_align = std::max<size_t>(device->min_imported_host_pointer_alignment, 1);
    if (reinterpret_cast<uintptr_t>(ptr) & (host_align - 1)) {
        return {};
    }

    const vk::MemoryPropertyFlags property_flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached;

    vk_buffer buf {};
    try {
        buf = ggml_vk_create_buffer(device, size, { property_flags }, ptr);
    } catch (vk::SystemError& e) {
        GGML_LOG_WARN("ggml_vulkan: Failed ggml_vk_create_buffer (%s)\n", e.what());
    }

    if (buf) {
        device->host_import_bytes += size;
        // the pages were filled by the file mapping, so the first graph has to order those writes before reading them
        device->host_import_dirty = true;
        fprintf(stderr, "[host-import] %.1f MiB at %p (%.2f GiB imported)\n", size / 1024.0 / 1024.0, ptr,
                device->host_import_bytes / 1024.0 / 1024.0 / 1024.0);
        fflush(stderr);
    }

    return buf;
}

// One page is imported and dropped: a driver that refuses the alignment or the memory type would fail the whole
// model load otherwise, and the loader has no way to ask for a copy per range.
// Host memory for a buffer the device reads in place.  The driver only accepts private (VirtualAlloc-style) pages
// for VK_EXT_external_memory_host: a file mapping view is rejected with OUT_OF_DEVICE_MEMORY, so the weights are
// copied here once instead of being wrapped in the mmap.
void * ggml_vk_host_import_alloc(vk_device & device, size_t size) {
    const size_t align = std::max<size_t>(device->min_imported_host_pointer_alignment, 4096);
    const size_t alloc_size = (size + align - 1) / align * align;
    return portable_aligned_malloc(align, alloc_size);
}

void ggml_vk_host_import_free(void * ptr) {
    if (ptr != nullptr) {
        portable_aligned_free(ptr);
    }
}

// One host-write barrier, submitted once after the weights are mapped.  The CPU fills the imported pages outside
// Vulkan, so the first shader read needs the writes made available; the new command buffer is ordered after every
// earlier submission on the queue.
void ggml_vk_host_import_flush(ggml_backend_vk_context * ctx) {
    vk_device & device = ctx->device;
    if (!device->host_import_dirty) {
        return;
    }

    std::lock_guard<std::recursive_mutex> guard(device->mutex);
    vk_context subctx = ggml_vk_begin_sync_ctx(device, device->compute_queue->cmd_pool);
    const vk::MemoryBarrier from_host {
        vk::AccessFlagBits::eHostWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead,
    };
    subctx->s->buffer->buf.pipelineBarrier(vk::PipelineStageFlagBits::eHost,
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            {}, { from_host }, {}, {});
    ggml_vk_submit_sync(device, subctx);

    device->host_import_dirty = false;
    VK_LOG_DEBUG("ggml_vk_host_import_flush()");
}


