// What a program's start hook (game::StartProgram) says about the way it uses Metal, as far as it is no part of metal_api.hpp:
// that file counts towards the shader translator's version, and a change to it empties every game's shader cache.
#pragma once

namespace machlator::gfx::metal {

// The program makes a render pipeline only when a draw of the frame it is working on needs it, on whichever thread, and that
// frame waits for the call: once there are frames, newRenderPipelineState returns at once (PsoCreateWait). Before the program
// starts.
void set_pipelines_made_for_draws(bool on);
// This program makes its shaders long before it draws with them, and its pipelines only at the draw: the driver compiles
// each shader in the background as soon as it is made (metal_runtime_shaders_ahead.inl).
void compile_shaders_ahead(bool on);

}  // namespace machlator::gfx::metal
