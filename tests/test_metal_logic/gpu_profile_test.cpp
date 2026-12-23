// The GPU profile (runtime/graphics/vulkan/gpu_profile.hpp): vendor, architecture and driver from what a driver reports.

#include <cstdio>

#include "graphics/vulkan/gpu_profile.hpp"

using namespace machlator::gfx::vk;

namespace {
int g_checks = 0, g_failed = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED: %s\n", what);
}

GpuProfile of(uint32_t vendor, uint32_t device, uint32_t driver, const char* name) {
    GpuFacts f;
    f.vendor_id = vendor;
    f.device_id = device;
    f.driver_id = driver;
    f.device_name = name;
    return make_gpu_profile(f);
}
}  // namespace

int main() {
    const GpuProfile turnip = of(0x5143, 0x44050a31, 18, "Turnip Adreno (TM) 840");
    check(turnip.adreno() && turnip.turnip() && turnip.mesa() && !turnip.mali(), "Turnip on an Adreno");
    const GpuProfile qcom = of(0x5143, 0x43050a01, 8, "Adreno (TM) 740");
    check(qcom.adreno() && qcom.qualcomm_driver() && !qcom.mesa(), "Qualcomm's own driver");
    const GpuProfile arm = of(0x13B5, 0, 9, "Mali-G68");
    check(arm.mali() && arm.arm_driver() && !arm.mesa() && !arm.adreno(), "Arm's own driver");
    const GpuProfile panvk = of(0x13B5, 0, 20, "Mali-G615");
    check(panvk.mali() && panvk.panvk() && panvk.mesa(), "PanVK");
    const GpuProfile other = of(0x10005, 0, 13, "llvmpipe");
    check(!other.mali() && !other.adreno() && other.driver == GpuDriver::kOther, "neither vendor");
    std::printf("gpu_profile: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
