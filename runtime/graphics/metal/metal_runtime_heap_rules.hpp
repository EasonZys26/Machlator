#pragma once
// Which buffers of a sparse placement heap get memory for all they cover (metal_runtime_mem_heaps.inl, place_sparse).
// Device-free: tests/test_metal_logic/heap_rules_test.cpp.
//
// A program that places its resources itself (MTLHeapTypePlacement) often makes one buffer over the whole heap first, to
// reach any byte of it. Memory for that buffer would be memory for the whole heap, which sparse heaps are there to save.
// Up to 0.5.88 every buffer over half its heap was taken for such a one. Assassin's Creed Shadows places real buffers of
// that size: 48 MiB in a heap of 64, 96 in 128, 290 in 320, even 64 in 64, right after the heap's own buffer. Its shaders
// reach them through addresses in tables, where nothing here sees which part they use. So what they wrote was dropped and
// they read zeros: the scene's database, the arguments of its indirect draws, its textures' staging pool (2026-12-23).

#include <cstdint>

namespace machlator::gfx::metal {

struct SparseHeapView {
    uint64_t declared = 0;  // the size the program asked for
    bool gpu_only = false;  // MTLStorageModePrivate: only the GPU writes there
    bool own_seen = false;  // the heap's own buffer is alive
};

// The heap's own buffer: the first one from its beginning to its end. One that comes while it is alive is a real buffer.
constexpr bool heap_own_buffer(const SparseHeapView& h, uint64_t off, uint64_t size) {
    return h.gpu_only && !h.own_seen && off == 0 && size >= h.declared;
}

// A buffer that gets no memory by itself, only what other resources, copies and shader bindings bring. In a heap the CPU
// sees, that is still every buffer over half of it: the CPU's first touch brings the memory there.
constexpr bool heap_buffer_spans(const SparseHeapView& h, uint64_t off, uint64_t size) {
    return h.gpu_only ? heap_own_buffer(h, off, size) : size >= h.declared / 2;
}

// Bytes backed at a time. Larger pieces for large GPU-only heaps: a buffer of 290 MiB would be 4640 allocations of 64 KiB.
constexpr uint64_t heap_chunk_bytes(bool cpu_sees, uint64_t declared) {
    constexpr uint64_t kKiB = 1024, kLarge = 64 * kKiB * kKiB;
    return cpu_sees || declared >= kLarge ? 256 * kKiB : 64 * kKiB;
}

// A spanning buffer bound to a shader: how far from the offset memory is brought, as the shader's reach is not known. The
// CPU's touches bring the rest of a heap it sees.
constexpr uint64_t heap_bound_reach(bool gpu_only) { return gpu_only ? 1024 * 1024 : 1; }

}  // namespace machlator::gfx::metal
