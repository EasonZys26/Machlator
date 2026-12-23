#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace machlator::gfx::metal {

// Byte offsets, inside the push constant block, of the members the patch appends.
struct UniformInstanceLayout {
    uint32_t attr_addr_offset;      // one u64 buffer address per attribute location, 8 bytes apart
    uint32_t instance_offset;       // u32 that replaces InstanceIndex
    uint32_t base_instance_offset;  // u32 that replaces BaseInstance
};

// Rewrites a vertex shader so that InstanceIndex, BaseInstance and the listed per-instance
// attributes come from push constants instead of shader inputs, which lets the driver treat
// them as uniform over the draw. attr_locations[k] reads its value through the address at
// attr_addr_offset + 8*k. The module must already use PhysicalStorageBuffer64 addressing.
// Returns false and sets `why` (leaving `out` empty) when the module cannot be patched.
// Thread safe; does not throw.
bool spirv_make_uniform_instance(const std::vector<uint32_t>& in, const std::vector<uint32_t>& attr_locations,
                                 const UniformInstanceLayout& l, std::vector<uint32_t>& out, std::string& why);

}  // namespace machlator::gfx::metal
