// Which buffers of a sparse placement heap get memory of their own (metal_runtime_heap_rules.hpp), on a PC. Built and run
// by run_metal_logic_test.py.
#include <stdint.h>
#include <stdio.h>

#include <initializer_list>

#include "../../runtime/graphics/metal/metal_runtime_heap_rules.hpp"

using namespace machlator::gfx::metal;

static int g_bad = 0;
#define CHECK(c)                                          \
    do {                                                  \
        if (!(c)) {                                       \
            printf("FAILED line %d: %s\n", __LINE__, #c); \
            ++g_bad;                                      \
        }                                                 \
    } while (0)

constexpr uint64_t K = 1024, M = 1024 * K;

int main() {
    // GPU-only heaps as Assassin's Creed Shadows makes them: the heap's own buffer, then the real ones.
    struct Real {
        uint64_t heap, size, off;
    };
    for (const Real& r : {Real{64 * M, 48 * M, 0}, Real{224 * M, 200 * M, 0}, Real{128 * M, 96 * M, 0}, Real{96 * M, 64 * M, 0},
                          Real{160 * M, 128 * M, 0}, Real{320 * M, 290 * M, 0}, Real{64 * M, 64 * M, 0},
                          Real{96 * M, 96 * M, 0}, Real{32 * M, 16 * M, 8 * M}, Real{32 * M, 20 * M, 12 * M}}) {
        SparseHeapView h{r.heap, /*gpu_only=*/true, /*cpu_reads=*/false, /*own_seen=*/false};
        CHECK(heap_own_buffer(h, 0, r.heap));
        CHECK(heap_buffer_spans(h, 0, r.heap));
        h.own_seen = true;
        CHECK(!heap_buffer_spans(h, r.off, r.size));
        // Its memory requirement may be rounded up past the heap's end.
        CHECK(!heap_buffer_spans(h, 0, r.heap + 64 * K));
    }
    // A real buffer before the own one: only one that covers all of the heap is taken for it.
    const SparseHeapView fresh{64 * M, true, false, false};
    CHECK(!heap_buffer_spans(fresh, 0, 48 * M));
    CHECK(!heap_buffer_spans(fresh, 64 * K, 64 * M));
    CHECK(heap_buffer_spans(fresh, 0, 64 * M + 64 * K));

    // What the CPU fills, and large heaps it reads: every buffer from half the heap on, whatever came before.
    for (const bool reads : {false, true}) {
        for (const bool seen : {false, true}) {
            const SparseHeapView h{608 * M, false, reads, seen};
            CHECK(heap_buffer_spans(h, 0, 608 * M));
            CHECK(heap_buffer_spans(h, 128 * M, 304 * M));
            CHECK(!heap_buffer_spans(h, 0, 304 * M - 1));
            CHECK(!heap_own_buffer(h, 0, 608 * M));
        }
    }
    // Filled by the CPU at any size; read by it up to 64 MiB: there the real buffers get memory for what the GPU writes.
    CHECK(heap_buffer_spans(SparseHeapView{32 * M, false, false, true}, 0, 32 * M));
    CHECK(heap_buffer_spans(SparseHeapView{32 * M, false, true, false}, 0, 32 * M));
    CHECK(!heap_buffer_spans(SparseHeapView{32 * M, false, true, true}, 0, 32 * M));
    CHECK(!heap_buffer_spans(SparseHeapView{64 * M, false, true, true}, 8 * M, 40 * M));
    CHECK(heap_buffer_spans(SparseHeapView{64 * M + 1, false, true, true}, 8 * M, 40 * M));

    // Small heaps, as the game makes them by the thousand (4 to 96 KiB, two buffers over the whole of each): memory for all.
    for (const uint64_t size : {4 * K, 8 * K, 96 * K, 256 * K}) {
        for (const bool gpu : {false, true}) {
            for (const bool seen : {false, true}) {
                const SparseHeapView h{size, gpu, !gpu, seen};
                CHECK(!heap_buffer_spans(h, 0, size));
                CHECK(!heap_own_buffer(h, 0, size));
            }
        }
        CHECK(heap_chunk_bytes(true, size) == 64 * K);
        CHECK(heap_chunk_bytes(false, size) == 64 * K);
    }
    CHECK(heap_buffer_spans(SparseHeapView{384 * K, true, false, false}, 0, 384 * K));

    CHECK(heap_chunk_bytes(true, 4 * M) == 256 * K);
    CHECK(heap_chunk_bytes(false, 32 * M) == 64 * K);
    CHECK(heap_chunk_bytes(false, 64 * M) == 256 * K);
    CHECK(heap_bound_reach(true) == M);
    CHECK(heap_bound_reach(false) == 1);

    printf(g_bad ? "%d checks FAILED\n" : "heap rules: all checks passed\n", g_bad);
    return g_bad ? 1 : 0;
}
