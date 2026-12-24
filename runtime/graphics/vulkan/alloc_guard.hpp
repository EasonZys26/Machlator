#pragma once

// Allocation budget guard (VkContext::alloc_memory, Metal new_mtl_buffer / new_texture_plain).
//
// On handhelds and phones GPU memory is host RAM, and a shared buffer is shmem/dma-buf that the kernel cannot swap.
// One oversized request from a game - a bug (uninitialized dimensions), a probe of the device's limits, or a desktop
// workload sized for a larger machine - otherwise takes the whole device into the OOM killer, along with the
// compositor and Steam. Metal and Vulkan have a defined answer for that (nil / VK_ERROR_OUT_OF_DEVICE_MEMORY); these
// rules decide when to give it before the kernel is in trouble. Game-agnostic: the thresholds come from the driver's
// own limits and the machine's RAM, with MACHLATOR_MEM_RESERVE_MIB / MACHLATOR_MAX_GPU_MEM_MIB /
// MACHLATOR_ALLOW_HUGE_ALLOC as escape hatches.
//
// Header only and without Vulkan: built and tested on a PC by tests/test_metal_logic/run_metal_logic_test.py.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace machlator::gfx::vk {

struct AllocBudgetInput {
    uint64_t request_bytes = 0;
    uint64_t max_alloc_bytes = 0;     // the driver's maxMemoryAllocationSize (0 = unknown)
    uint64_t device_total_bytes = 0;  // VkContext::memory_stats().device_total()
    uint64_t ram_total_bytes = 0;     // /proc/meminfo MemTotal (0 = unknown)
    uint64_t ram_avail_bytes = 0;     // /proc/meminfo MemAvailable (0 = not read: headroom rule not applied)
    uint64_t reserve_bytes = 0;       // headroom that stays free for the compositor, Steam and the rest of the OS
    uint64_t hard_gpu_cap_bytes = 0;  // cap on device_total + request (0 = ram_total - reserve)
    bool allow_huge_single = false;   // MACHLATOR_ALLOW_HUGE_ALLOC=1: a single request may exceed half of the RAM
};

enum class AllocRefuse : uint8_t {
    kAllow = 0,
    kOverDriverLimit,       // above the driver's maxMemoryAllocationSize
    kOverSingleAllocShare,  // above half of the device's RAM in one request
    kOverGpuCap,            // device memory + request above the device cap (RAM - reserve)
    kUnderRamHeadroom,      // request + reserve above MemAvailable
};

constexpr uint64_t kDefaultAllocReserveMin = 512ULL << 20;
constexpr uint64_t kDefaultAllocReserveMax = 1536ULL << 20;

// The OS headroom that stays free: RAM / 8, between 512 MiB and 1.5 GiB (an 8 GB phone: 1 GiB; a 15 GB handheld:
// 1.5 GiB).
inline uint64_t default_alloc_reserve(uint64_t ram_total_bytes) {
    if (ram_total_bytes == 0) return kDefaultAllocReserveMin;
    return std::clamp<uint64_t>(ram_total_bytes / 8, kDefaultAllocReserveMin, kDefaultAllocReserveMax);
}

inline AllocRefuse check_alloc_budget(const AllocBudgetInput& in) {
    if (in.max_alloc_bytes != 0 && in.request_bytes > in.max_alloc_bytes) return AllocRefuse::kOverDriverLimit;
    if (!in.allow_huge_single && in.ram_total_bytes != 0 && in.request_bytes > in.ram_total_bytes / 2) {
        return AllocRefuse::kOverSingleAllocShare;
    }
    const uint64_t hard_cap = in.hard_gpu_cap_bytes != 0
                                  ? in.hard_gpu_cap_bytes
                                  : (in.ram_total_bytes > in.reserve_bytes ? in.ram_total_bytes - in.reserve_bytes : 0);
    if (hard_cap != 0 && in.device_total_bytes + in.request_bytes > hard_cap) return AllocRefuse::kOverGpuCap;
    if (in.ram_avail_bytes != 0 &&
        (in.ram_avail_bytes <= in.reserve_bytes || in.request_bytes > in.ram_avail_bytes - in.reserve_bytes)) {
        return AllocRefuse::kUnderRamHeadroom;
    }
    return AllocRefuse::kAllow;
}

inline const char* alloc_refuse_reason(AllocRefuse r) {
    switch (r) {
        case AllocRefuse::kAllow: return "allowed";
        case AllocRefuse::kOverDriverLimit: return "over the driver's maxMemoryAllocationSize";
        case AllocRefuse::kOverSingleAllocShare: return "over half of the device's RAM";
        case AllocRefuse::kOverGpuCap: return "over the device's GPU memory cap";
        case AllocRefuse::kUnderRamHeadroom: return "under the RAM headroom reserved for the system";
    }
    return "refused";
}

// A MACHLATOR_*_MIB variable: a non-negative number of MiB. False: not set or not a number.
inline bool parse_env_mib(const char* value, uint64_t& out_bytes) {
    if (!value || !*value) return false;
    char* end = nullptr;
    const long long mib = std::strtoll(value, &end, 10);
    if (end == value || (end && *end != '\0') || mib < 0) return false;
    out_bytes = static_cast<uint64_t>(mib) << 20;
    return true;
}

}  // namespace machlator::gfx::vk
