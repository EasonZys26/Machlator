// Page-cache warming ahead of the game's positional reads (MACHLATOR_IO_WARM=1).
//
// UE5 IoStore streams compressed chunks of its .ucas/.pak archives with pread() of mostly 64 KiB pieces from a few
// threads. On the handheld's flash a random 64 KiB pread costs ~200 us of latency-bound waiting: one thread tops at
// ~310 MiB/s, and the measured in-game aggregate of ~645 MiB/s is exactly that ceiling times the thread count —
// while the same flash serves large sequential spans at 2-4 GiB/s and cache hits at ~9 GiB/s (measured on the Odin 3,
// 2026-12-21). readahead(2) works through Android's FUSE here and returns without blocking, so a read the game has
// not done yet can be made cache-hot before it asks.
//
// When the game reads at X, the MiB-sized slots around X are warmed on a helper thread: each slot once per file,
// tracked in a bitmap keyed by path (the pak reader re-opens the same files dozens of times a second, so keying by
// fd would forget everything). Warming only fills the page cache — what the game's own read returns, errors
// included, never depends on this, and a warm job for a file gone or reused fails harmlessly.
#pragma once

#include <cstddef>

namespace machlator::darwin {

// After a successful open: starts tracking the file when it is a large regular one.
void io_warm_note_open(int fd, const char* host_path);
// Before close: forgets the fd alias (the path's warming state survives re-open).
void io_warm_note_close(int fd);
// After the game's pread of [off, off+len): warms the slots around it that are cold.
void io_warm_note_pread(int fd, long long off, size_t len);
// After a plain read() of len bytes: the same around the file position it consumed (the game's archive reads
// come by read/fread, not pread - measured 2026-12-21: the pread hook alone never fired in a whole session).
void io_warm_note_read(int fd, size_t len);

}  // namespace machlator::darwin
