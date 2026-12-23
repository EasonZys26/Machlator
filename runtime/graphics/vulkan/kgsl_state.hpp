#pragma once

// What the kernel's side of an Adreno (KGSL, /dev/kgsl-3d0) can say after a lost device, whichever driver runs: which of
// the driver's calls it refused and with what error, how many GPU faults it counted for a context, and how far that
// context had got. Vulkan passes on a bare DEVICE_LOST for all of it: Turnip returns it for every refused submission, and
// Assassin's Creed Shadows was lost three times on Qualcomm's drivers with an empty fault report and no command buffer
// unfinished (2026-12-23). UAPI: msm_kgsl.h. Only C headers: the hook library has no libc++.

#include <errno.h>
#include <stdint.h>
#include <sys/ioctl.h>

namespace machlator::gfx::vk::kgsl {

enum class Call { kOther, kSubmit, kMemory };

constexpr unsigned kIoctlType = 0x09;

// The kind of a call by its ioctl request (the number in bits 0-7, the driver's letter in 8-15; the sizes above them differ
// between kernels).
constexpr Call call_of(unsigned request) {
    if (((request >> 8) & 0xFFu) != kIoctlType) return Call::kOther;
    switch (request & 0xFFu) {
        case 0x10:  // RINGBUFFER_ISSUEIBCMDS
        case 0x3D:  // SUBMIT_COMMANDS
        case 0x4A:  // GPU_COMMAND
        case 0x55:  // GPU_SPARSE_COMMAND
        case 0x57:  // GPU_AUX_COMMAND
            return Call::kSubmit;
        case 0x15:  // MAP_USER_MEM
        case 0x2F:  // GPUMEM_ALLOC
        case 0x34:  // GPUMEM_ALLOC_ID
        case 0x45:  // GPUOBJ_ALLOC
        case 0x48:  // GPUOBJ_IMPORT
        case 0x50:  // SPARSE_PHYS_ALLOC
        case 0x52:  // SPARSE_VIRT_ALLOC
        case 0x54:  // SPARSE_BIND
        case 0x56:  // GPUMEM_BIND_RANGES
            return Call::kMemory;
        default:
            return Call::kOther;
    }
}

// Not a refusal: the driver repeats the call itself.
constexpr bool repeated(int err) { return err == EINTR || err == EAGAIN; }

// What a refused submission's error usually stands for in Qualcomm's kernel driver.
constexpr const char* submit_error_meaning(int err) {
    switch (err) {
        case EPROTO: return "a GPU fault in an earlier submission; the kernel skipped that one and went on";
        case EDEADLK: return "the kernel gave the context up after a GPU fault or a hang";
        case ENOENT: return "the context is gone";
        case ENOMEM: return "the kernel had no memory left for it";
        case EINVAL: return "the kernel did not accept its contents: a buffer it does not know, a size or a sync point";
        case ETIMEDOUT: return "the context's queue stayed full, the GPU did not get on";
        default: return "no usual meaning known";
    }
}

// How often calls of one kind were refused, the first and the last time.
struct Refusals {
    uint64_t count;
    int first_error, last_error;
    uint32_t first_call, last_call;  // ioctl number
};

// Any thread. The first refusal's fields are written once, by the thread that counted it.
inline void note_refusal(Refusals& r, unsigned request, int err) {
    if (__atomic_fetch_add(&r.count, 1, __ATOMIC_ACQ_REL) == 0) {
        __atomic_store_n(&r.first_call, request & 0xFFu, __ATOMIC_RELAXED);
        __atomic_store_n(&r.first_error, err, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&r.last_call, request & 0xFFu, __ATOMIC_RELAXED);
    __atomic_store_n(&r.last_error, err, __ATOMIC_RELEASE);
}
inline Refusals read_refusals(const Refusals& r) {
    Refusals out{};
    out.count = __atomic_load_n(&r.count, __ATOMIC_ACQUIRE);
    out.first_error = __atomic_load_n(&r.first_error, __ATOMIC_ACQUIRE);
    out.last_error = __atomic_load_n(&r.last_error, __ATOMIC_ACQUIRE);
    out.first_call = __atomic_load_n(&r.first_call, __ATOMIC_RELAXED);
    out.last_call = __atomic_load_n(&r.last_call, __ATOMIC_RELAXED);
    return out;
}

// ---- Questions about a context, answered to the file descriptor that made it -----------------------------------------

struct DeviceGetProperty {
    unsigned int type;
    void* value;
    size_t sizebytes;
};
struct ContextProperty {
    uint64_t data;
    uint32_t size;
    uint32_t type;
    uint32_t contextid;
};
struct ContextFaults {
    int32_t faults;      // since the context was made
    uint32_t timestamp;  // of the last submission that faulted
};
struct ReadTimestamp {
    unsigned int context_id;
    unsigned int type;
    unsigned int timestamp;
};
constexpr unsigned long kGetProperty = _IOWR(kIoctlType, 0x2, DeviceGetProperty);
constexpr unsigned long kReadTimestamp = _IOWR(kIoctlType, 0x16, ReadTimestamp);
constexpr unsigned int kPropContextProperty = 0x28;
constexpr uint32_t kContextPropFaults = 1;
constexpr unsigned int kStarted = 1, kFinished = 2, kQueued = 3;  // enum kgsl_timestamp_type
constexpr uint32_t kMaxContextId = 1024;  // the kernel numbers them from 1; its table holds a few hundred

static_assert(sizeof(ContextProperty) == 24 && sizeof(ContextFaults) == 8 && sizeof(ReadTimestamp) == 12);

// How many submissions lie between two of a context's timestamps (they wrap round).
constexpr int32_t behind(uint32_t newer, uint32_t older) { return static_cast<int32_t>(newer - older); }

}  // namespace machlator::gfx::vk::kgsl
