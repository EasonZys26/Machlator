#pragma once

// Which GPU and which driver the runtime runs on, worked out once from what the driver itself reports
// (VkContext::init), and the choices that follow from it. Everything that depends on the vendor, the GPU's generation
// or the driver asks this instead of comparing vendor numbers and names of its own.
//
// Two rules:
//  - A profile never turns a feature ON that the device did not offer: it may only choose between ways that all work, or
//    keep an offered one out. What the device offers is asked with Vulkan's queries (vk_context.cpp).
//  - A GPU or driver that is not recognised gets kUnknown / kOther and the ways every driver can do.
//
// No Vulkan headers here: the rules are tested on the PC (tests/test_metal_logic/gpu_profile_test.cpp).

#include <cstdint>
#include <string>

namespace machlator::gfx::vk {

enum class GpuVendor : uint8_t { kOther, kQualcomm, kArm };

// VkDriverId values of the drivers the runtime tells apart.
enum class GpuDriver : uint8_t { kOther, kQualcomm, kTurnip, kArm, kPanVK };

enum class GpuArch : uint8_t { kUnknown };

// What the driver reports (VkPhysicalDeviceProperties, VkPhysicalDeviceDriverProperties).
struct GpuFacts {
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t driver_id = 0;  // VkDriverId, 0 = the driver does not say
    uint32_t driver_version = 0;
    std::string device_name;
    std::string driver_name;
    std::string driver_info;
};

struct GpuProfile {
    GpuVendor vendor = GpuVendor::kOther;
    GpuArch arch = GpuArch::kUnknown;
    GpuDriver driver = GpuDriver::kOther;

    bool adreno() const { return vendor == GpuVendor::kQualcomm; }
    bool mali() const { return vendor == GpuVendor::kArm; }
    bool turnip() const { return driver == GpuDriver::kTurnip; }
    bool panvk() const { return driver == GpuDriver::kPanVK; }
    bool qualcomm_driver() const { return driver == GpuDriver::kQualcomm; }
    bool arm_driver() const { return driver == GpuDriver::kArm; }
    bool mesa() const { return turnip() || panvk(); }
};

inline GpuProfile make_gpu_profile(const GpuFacts& f) {
    GpuProfile p;
    p.vendor = f.vendor_id == 0x5143   ? GpuVendor::kQualcomm
               : f.vendor_id == 0x13B5 ? GpuVendor::kArm
                                       : GpuVendor::kOther;
    switch (f.driver_id) {
        case 8: p.driver = GpuDriver::kQualcomm; break;  // VK_DRIVER_ID_QUALCOMM_PROPRIETARY
        case 9: p.driver = GpuDriver::kArm; break;       // VK_DRIVER_ID_ARM_PROPRIETARY
        case 18: p.driver = GpuDriver::kTurnip; break;   // VK_DRIVER_ID_MESA_TURNIP
        case 20: p.driver = GpuDriver::kPanVK; break;    // VK_DRIVER_ID_MESA_PANVK
        default: break;
    }
    return p;
}

}  // namespace machlator::gfx::vk
