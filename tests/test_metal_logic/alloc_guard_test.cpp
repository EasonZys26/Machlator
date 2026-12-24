// Allocation budget guard (runtime/graphics/vulkan/alloc_guard.hpp), on a PC. Built and run by
// run_metal_logic_test.py.
#include <stdint.h>
#include <stdio.h>

#include <cstring>

#include "../../runtime/graphics/vulkan/alloc_guard.hpp"

using namespace machlator::gfx::vk;

static int g_bad = 0;
#define CHECK(c)                                          \
    do {                                                  \
        if (!(c)) {                                       \
            printf("FAILED line %d: %s\n", __LINE__, #c); \
            ++g_bad;                                      \
        }                                                 \
    } while (0)

constexpr uint64_t K = 1024, M = 1024 * K, G = 1024 * M;

static AllocBudgetInput base_input() {
    // A 15 GB handheld, 3 GB of GPU memory up, 11 GB available.
    AllocBudgetInput in;
    in.request_bytes = 1 * M;
    in.max_alloc_bytes = 4 * G - 1;  // Turnip's 0xffffffff
    in.device_total_bytes = 3 * G;
    in.ram_total_bytes = 15 * G;
    in.ram_avail_bytes = 11 * G;
    in.reserve_bytes = default_alloc_reserve(15 * G);  // 1.5 GiB
    return in;
}

int main() {
    // Default reserve: RAM/8 clamped to 512 MiB .. 1.5 GiB.
    CHECK(default_alloc_reserve(0) == 512 * M);
    CHECK(default_alloc_reserve(4 * G) == 512 * M);
    CHECK(default_alloc_reserve(8 * G) == 1 * G);
    CHECK(default_alloc_reserve(10 * G) == 1280 * M);
    CHECK(default_alloc_reserve(12 * G) == 1536 * M);
    CHECK(default_alloc_reserve(16 * G) == 1536 * M);

    // Normal allocations pass.
    {
        const AllocBudgetInput in = base_input();
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        CHECK(std::strcmp(alloc_refuse_reason(AllocRefuse::kAllow), "allowed") == 0);
    }

    // The driver's ceiling for one allocation.
    {
        AllocBudgetInput in = base_input();
        in.request_bytes = 8 * G;  // Factorio's 8094768512 bytes (7.5 GiB)
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverDriverLimit);
        in.max_alloc_bytes = 0;  // unknown driver limit: next rule applies
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverSingleAllocShare);
    }
    // Exactly at the driver's limit is allowed (only above it is refused).
    {
        AllocBudgetInput in = base_input();
        in.request_bytes = 2 * G;
        in.max_alloc_bytes = 2 * G;
        in.device_total_bytes = 1 * G;
        in.ram_avail_bytes = 10 * G;
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
    }

    // One request may not take more than half of the RAM (MACHLATOR_ALLOW_HUGE_ALLOC skips the rule).
    {
        AllocBudgetInput in = base_input();
        in.max_alloc_bytes = 0;
        in.ram_total_bytes = 8 * G;
        in.request_bytes = 4 * G + 1;
        in.device_total_bytes = 0;
        in.ram_avail_bytes = 7 * G;
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverSingleAllocShare);
        in.request_bytes = 4 * G;
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        in.request_bytes = 4 * G + 1;
        in.allow_huge_single = true;
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        in.allow_huge_single = false;
        in.ram_total_bytes = 0;  // unknown RAM: no share rule
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
    }

    // The GPU memory cap: device memory + request against RAM - reserve (or MACHLATOR_MAX_GPU_MEM_MIB).
    {
        AllocBudgetInput in = base_input();
        in.request_bytes = 10 * G;  // over half of 15 GB: allow_huge to reach this rule
        in.allow_huge_single = true;
        in.max_alloc_bytes = 0;
        in.device_total_bytes = 4 * G;
        // hard cap 15 - 1.5 = 13.5 GiB; 4 + 10 = 14 > 13.5
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverGpuCap);
        in.request_bytes = 9 * G;  // 4 + 9 = 13 <= 13.5
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        in.hard_gpu_cap_bytes = 12 * G;  // explicit cap
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverGpuCap);
        in.request_bytes = 8 * G;  // 4 + 8 = 12 <= 12
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
    }

    // The RAM headroom: request + reserve must fit within MemAvailable.
    {
        AllocBudgetInput in = base_input();
        in.max_alloc_bytes = 0;
        in.ram_total_bytes = 64 * G;  // large machine, so the share/cap rules do not fire
        in.reserve_bytes = 1536 * M;
        in.ram_avail_bytes = 2 * G;
        in.device_total_bytes = 1 * G;
        in.request_bytes = 1024 * M;  // 1 GiB + 1.5 GiB reserve > 2 GiB avail
        CHECK(check_alloc_budget(in) == AllocRefuse::kUnderRamHeadroom);
        in.request_bytes = 512 * M;  // 512 MiB + 1.5 GiB == 2 GiB: fits exactly
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        in.request_bytes = 512 * M + 1;
        CHECK(check_alloc_budget(in) == AllocRefuse::kUnderRamHeadroom);
        // Already under the reserve: any request refuses.
        in.ram_avail_bytes = 1 * G;
        in.request_bytes = 64 * K;
        CHECK(check_alloc_budget(in) == AllocRefuse::kUnderRamHeadroom);
        // Not read (0): headroom rule not applied.
        in.ram_avail_bytes = 0;
        in.max_alloc_bytes = 4 * G;
        in.request_bytes = 1 * M;
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        // Reserve 0 (MACHLATOR_MEM_RESERVE_MIB=0): request may use all of MemAvailable.
        in.reserve_bytes = 0;
        in.ram_avail_bytes = 1 * G;
        in.request_bytes = 1 * G;
        CHECK(check_alloc_budget(in) == AllocRefuse::kAllow);
        in.request_bytes = 1 * G + 1;
        CHECK(check_alloc_budget(in) == AllocRefuse::kUnderRamHeadroom);
    }

    // The exact Factorio launch request: 7719.8 MiB on the 15 GB Odin 3 with the driver limits Turnip reports.
    {
        AllocBudgetInput in = base_input();
        in.request_bytes = 8094768512ULL;
        in.max_alloc_bytes = 0xffffffffULL;  // maxMemoryAllocationSize on Turnip/Mesa 26.3.1
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverDriverLimit);
        in.max_alloc_bytes = 4 * G;  // Vulkan 1.3 maxBufferSize 0x100000000
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverDriverLimit);
        in.max_alloc_bytes = 1 * G;  // Metal maxBufferLength
        CHECK(check_alloc_budget(in) == AllocRefuse::kOverDriverLimit);
    }

    // Every refusal has a reason string.
    for (const AllocRefuse r : {AllocRefuse::kOverDriverLimit, AllocRefuse::kOverSingleAllocShare,
                                AllocRefuse::kOverGpuCap, AllocRefuse::kUnderRamHeadroom}) {
        const char* s = alloc_refuse_reason(r);
        CHECK(s != nullptr && *s && std::strcmp(s, "allowed") != 0);
    }

    // Environment variable parsing (MiB).
    {
        uint64_t bytes = 123;
        CHECK(parse_env_mib("1024", bytes) && bytes == 1 * G);
        CHECK(parse_env_mib("0", bytes) && bytes == 0);
        CHECK(parse_env_mib("16384", bytes) && bytes == 16 * G);
        CHECK(!parse_env_mib("", bytes));
        CHECK(!parse_env_mib(nullptr, bytes));
        CHECK(!parse_env_mib("abc", bytes));
        CHECK(!parse_env_mib("100x", bytes));
        CHECK(!parse_env_mib("-1", bytes));
    }

    if (g_bad == 0) printf("alloc_guard: all checks passed\n");
    return g_bad ? 1 : 0;
}

