// Cronos: The New Dawn (Unreal Engine 5.6.1, Mac build of 2025): changes to the engine's own code that shorten the time
// the GPU waits for the CPU. Each is behind its switch (machlator_env.txt) and is written only where the whole group of
// words is found, so another build of the game, or another game, is left alone.
//
//   MACHLATOR_UE_EARLY_SUBMIT=1  FRHICommandListImmediate::QueueAsyncCommandListSubmit passes ERHISubmitFlags::SubmitToGPU
//                                instead of None. The engine queues the lists for the RHI but hands them to the GPU only
//                                with a later flush: ~10 ms of finished GPU work lay there for ~8 ms of every frame while
//                                the GPU had nothing to do. The order stays the engine's own (its submit pipe).
//   MACHLATOR_UE_SHORT_SPIN=1    LowLevelTasks::FScheduler::WorkerLoop looks 13 times for new work before it sleeps, not
//                                53: the spin was 11-14 % of the workers' CPU time.

#include <strings.h>
#include <unistd.h>

#include <cstdlib>
#include <iterator>
#include <string>

#include "../../core/logger.hpp"
#include "../../game/engine_module.hpp"
#include "../../game/verified_patch.hpp"
#include "../../loader/macho_mapper.hpp"

namespace machlator::profiles::cronos {
namespace {

constexpr const char* kTag = "MLR_CRONOS";
constexpr uint64_t kImageBase = 0x100000000;  // __TEXT of the executable; the addresses below are the file's

// Words that stay as they are only prove that this is the function meant.
constexpr game::VerifiedInsnPatch kEarlySubmit[] = {
    {"QueueAsyncCommandListSubmit: count", 0x1016c6bb0 - kImageBase, 0x2a0003e2, 0x2a0003e2},       // mov w2, w0
    {"QueueAsyncCommandListSubmit: flags", 0x1016c6bc0 - kImageBase, 0x52800003, 0x52800023},       // mov w3, #0 -> #1
    {"QueueAsyncCommandListSubmit: call", 0x1016c6bc4 - kImageBase, 0x97fffd18, 0x97fffd18},        // bl Submit
};
constexpr game::VerifiedInsnPatch kShortSpin[] = {
    {"WorkerLoop: yield", 0x100abc92c - kImageBase, 0xd503203f, 0xd503203f},
    {"WorkerLoop: rounds", 0x100abc93c - kImageBase, 0x7100d51f, 0x7100351f},                       // cmp w8, #53 -> #13
    {"WorkerLoop: next round", 0x100abc940 - kImageBase, 0x54ffff01, 0x54ffff01},                   // b.ne
};

bool on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

void on_image_mapped(loader::LoadedImage& img, const game::RunnerConfig&) {
    // The game's libraries come here as well, and before the executable.
    const std::string& path = img.parsed.path;
    const size_t slash = path.rfind('/');
    if (path.compare(slash == std::string::npos ? 0 : slash + 1, std::string::npos, "Cronos-Mac-Shipping") != 0) return;
    if (on("MACHLATOR_UE_EARLY_SUBMIT")) {
        const bool ok = game::apply_patch_group(img.base, kEarlySubmit, std::size(kEarlySubmit), "ue_early_submit");
        MLR_LOGI(kTag, "Early submit: %s", ok ? "on" : "not this build of the game");
    }
    if (on("MACHLATOR_UE_SHORT_SPIN")) {
        const bool ok = game::apply_patch_group(img.base, kShortSpin, std::size(kShortSpin), "ue_short_spin");
        MLR_LOGI(kTag, "Short worker spin: %s", ok ? "on" : "not this build of the game");
    }
}

// The Shader Model 5 renderer: the one every shader of is translated and its frame rate was measured with. A renderer
// the player chose (-sm4, -sm5, -sm6) stays.
void add_launch_args(game::LaunchArgs& la) {
    if (la.contents_dir.find("Cronos") == std::string::npos) return;
    if (::access((la.contents_dir + "/MacOS/Cronos-Mac-Shipping").c_str(), F_OK) != 0) return;
    for (const std::string& a : *la.args) {
        if (a.size() == 4 && ::strncasecmp(a.c_str(), "-sm", 3) == 0) return;
    }
    la.args->push_back("-sm5");
    MLR_LOGI(kTag, "Game argument added: -sm5");
}

game::ImageHookRegistration g_registration(&on_image_mapped);
game::LaunchArgsHookRegistration g_args_registration(&add_launch_args);

}  // namespace
}  // namespace machlator::profiles::cronos
