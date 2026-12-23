// The report of a lost GPU: kgsl_state.hpp (which kernel calls were refused, and what that means) and
// metal_runtime_submit_note.hpp (what a submission held besides shaders).
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "graphics/metal/metal_runtime_submit_note.hpp"
#include "graphics/vulkan/kgsl_state.hpp"

namespace kgsl = machlator::gfx::vk::kgsl;
namespace note = machlator::gfx::metal::submit_note;

static int g_ok = 0, g_fail = 0;
static void check(bool ok, const char* what) {
    ok ? ++g_ok : ++g_fail;
    if (!ok) std::printf("FAIL: %s\n", what);
}
static void same(const std::string& got, const std::string& want, const char* what) {
    check(got == want, what);
    if (got != want) std::printf("  got  \"%s\"\n  want \"%s\"\n", got.c_str(), want.c_str());
}

struct GpuCommand {  // struct kgsl_gpu_command, only its size matters here
    uint64_t f[14];
};

int main() {
    using kgsl::Call;
    // ---- which calls count
    check(kgsl::call_of(_IOWR(0x09, 0x4A, GpuCommand)) == Call::kSubmit, "GPU_COMMAND is a submission");
    check(kgsl::call_of(_IOWR(0x09, 0x4A, uint64_t)) == Call::kSubmit, "whatever the size of its struct");
    check(kgsl::call_of(_IOWR(0x09, 0x57, GpuCommand)) == Call::kSubmit, "GPU_AUX_COMMAND too");
    check(kgsl::call_of(_IOWR(0x09, 0x45, uint64_t)) == Call::kMemory, "GPUOBJ_ALLOC asks for memory");
    check(kgsl::call_of(_IOWR(0x09, 0x56, uint64_t)) == Call::kMemory, "and so does GPUMEM_BIND_RANGES");
    check(kgsl::call_of(kgsl::kGetProperty) == Call::kOther, "a property the kernel does not know is no refusal");
    check(kgsl::call_of(_IOW(0x09, 0x7, uint64_t)) == Call::kOther, "nor is a wait that ran out");
    check(kgsl::call_of(_IOWR(0x0A, 0x4A, GpuCommand)) == Call::kOther, "another driver's call of the same number");
    check(kgsl::repeated(EINTR) && kgsl::repeated(EAGAIN) && !kgsl::repeated(ENOMEM), "interrupted calls are repeated");

    // ---- the first and the last refusal
    kgsl::Refusals r{};
    check(kgsl::read_refusals(r).count == 0, "none at first");
    kgsl::note_refusal(r, _IOWR(0x09, 0x57, uint64_t), EPROTO);
    kgsl::note_refusal(r, _IOWR(0x09, 0x4A, GpuCommand), EDEADLK);
    const kgsl::Refusals got = kgsl::read_refusals(r);
    check(got.count == 2 && got.first_error == EPROTO && got.first_call == 0x57 && got.last_error == EDEADLK && got.last_call == 0x4A,
          "the first one stays, the last one follows");
    check(std::strcmp(kgsl::submit_error_meaning(EPROTO), kgsl::submit_error_meaning(ENOMEM)) != 0 &&
              std::strstr(kgsl::submit_error_meaning(12345), "no usual meaning"),
          "each known error has its own meaning");
    {
        kgsl::Refusals many{};
        std::vector<std::thread> t;
        for (int k = 0; k < 4; ++k) {
            t.emplace_back([&many] {
                for (int i = 0; i < 1000; ++i) kgsl::note_refusal(many, _IOWR(0x09, 0x4A, uint64_t), ENOMEM);
            });
        }
        for (auto& x : t) x.join();
        const kgsl::Refusals m = kgsl::read_refusals(many);
        check(m.count == 4000 && m.first_error == ENOMEM && m.last_call == 0x4A, "from several threads at once");
    }
    check(kgsl::behind(1240, 1234) == 6 && kgsl::behind(3, 0xFFFFFFFEu) == 5, "distance of timestamps, also over the wrap");

    // ---- what a command buffer held
    note::WorkNote w;
    same(note::work_text(w), "", "nothing besides shaders");
    w.passes = 2;
    w.buffer_copies.buffer(3 * 1024 * 1024);
    w.buffer_copies.buffer(512 * 1024);
    w.fills.buffer(4096);
    w.uploads.picture(256, 256);
    w.uploads.picture(2048, 1024);
    w.uploads.picture(1024, 1024);
    w.mipmaps.picture(512, 512);
    same(note::work_text(w),
         "2 render passes, 2 buffer copies (3.5 MiB), 1 buffer fills (4.0 KiB), 3 texture uploads (largest 2048x1024), "
         "1 mipmap chains (largest 512x512)",
         "each kind with its number and size");

    // ---- what a batch of new resources held
    note::InitBatchNote b;
    same(note::batch_text(b), "nothing", "an empty batch");
    b.new_images = 5;
    b.cleared = 1;
    b.uploads.picture(4096, 4096);
    b.converted = 1;
    b.staging_bytes = 16 * 1024 * 1024;
    b.zeroed.buffer(64ull * 1024 * 1024);
    b.zeroed.buffer(5ull * 1024 * 1024 * 1024);
    same(note::batch_text(b),
         "5 new textures (1 cleared), 1 texture uploads (largest 4096x4096), 1 unpacked by a shader, 16.0 MiB of upload buffers, "
         "2 memory ranges zeroed (5184.0 MiB)",
         "textures, uploads and zeroed memory");

    std::printf("%d checks, %d failed\n", g_ok + g_fail, g_fail);
    return g_fail != 0;
}
