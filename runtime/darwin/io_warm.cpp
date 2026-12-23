#include "io_warm.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../core/logger.hpp"

namespace machlator::darwin {
namespace {

constexpr const char* kTag = "MLR_FS";
constexpr long long kMinFile = 32ll << 20;   // smaller files: not worth a bitmap, the kernel copes
constexpr long long kSlot = 1ll << 20;       // warming granularity: 1 MiB slots of the file
constexpr size_t kMaxQueue = 128;            // deeper = the disk is busy anyway; the slots retry on later reads
constexpr size_t kMaxEntries = 48;           // distinct large files tracked at once, the coldest evicted

bool warm_on() {
    static const bool on = [] {
        const char* v = std::getenv("MACHLATOR_IO_WARM");
        return v && *v == '1';
    }();
    return on;
}

// Slots ahead of the read's last slot to warm (MACHLATOR_IO_WARM_AHEAD, default 3, clamped 0..15): with one slot
// behind, a read of one 64 KiB piece warms a window of about 5 MiB around the streaming front.
int warm_ahead() {
    static const int ahead = [] {
        const char* v = std::getenv("MACHLATOR_IO_WARM_AHEAD");
        const int n = v ? std::atoi(v) : 3;
        return std::max(0, std::min(n, 15));
    }();
    return ahead;
}

struct Entry {
    int fd = -1;                       // our own open of the path: immune to the game's close/reopen churn
    long long size = 0;
    std::vector<uint64_t> bits;        // one bit per MiB slot: warmed or enqueued already
    uint64_t touched = 0;              // last use clock for eviction
};

struct Job {
    Entry* e;
    long long slot;
};

std::mutex g_mtx;
std::condition_variable g_work;
std::unordered_map<std::string, Entry> g_by_path;
std::unordered_map<int, Entry*> g_by_fd;
std::deque<Job> g_jobs;
std::atomic<uint64_t> g_clock{0};
std::atomic<uint64_t> g_slots_enqueued{0}, g_reads_seen{0}, g_reads_in_warm{0}, g_dropped{0};
bool g_thread_started = false;

void warm_loop() {
    pthread_setname_np(pthread_self(), "mlr-io-warm");
    std::unique_lock lock(g_mtx);
    while (true) {
        g_work.wait(lock, [] { return !g_jobs.empty(); });
        Job j = g_jobs.front();
        g_jobs.pop_front();
        const int fd = j.e->fd;  // entries are never freed (eviction only closes our fd), safe to read locked
        const long long off = j.slot * kSlot;
        lock.unlock();
        if (fd >= 0) ::syscall(SYS_readahead, fd, off, static_cast<size_t>(kSlot));
        lock.lock();
    }
}

// g_mtx held: the entry for a path, creating it with our own fd when first seen. Entries stay forever once made:
// warm jobs in flight reference them raw, and a re-opened archive keeps its bitmap across the game's fd churn.
Entry* entry_for_path_locked(const std::string& path, long long size) {
    auto it = g_by_path.find(path);
    if (it != g_by_path.end()) return &it->second;
    if (g_by_path.size() >= kMaxEntries) return nullptr;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    Entry e;
    e.fd = fd;
    e.size = size;
    e.bits.resize(static_cast<size_t>((size + kSlot - 1) / kSlot + 63) / 64, 0);
    const auto [pos, inserted] = g_by_path.emplace(path, std::move(e));
    return &pos->second;
}

void enqueue_slot_locked(Entry* e, long long slot) {
    const size_t word = static_cast<size_t>(slot) / 64, bit = static_cast<size_t>(slot) % 64;
    if (word >= e->bits.size()) return;
    const uint64_t mask = 1ull << bit;
    if (e->bits[word] & mask) return;
    if (g_jobs.size() >= kMaxQueue) {
        g_dropped.fetch_add(1, std::memory_order_relaxed);
        return;  // bit not set on purpose: a later read nearby tries again
    }
    e->bits[word] |= mask;
    g_slots_enqueued.fetch_add(1, std::memory_order_relaxed);
    g_jobs.push_back(Job{e, slot});
    g_work.notify_one();
}

void report() {
    static std::atomic<int64_t> s_next{0};
    const int64_t t = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t next = s_next.load(std::memory_order_relaxed);
    if (t < next || !s_next.compare_exchange_strong(next, t + 20)) return;
    if (next == 0) return;
    const uint64_t rs = g_reads_seen.exchange(0), rw = g_reads_in_warm.exchange(0),
                   se = g_slots_enqueued.exchange(0), dr = g_dropped.exchange(0);
    if (rs == 0 && se == 0) return;
    MLR_LOGI(kTag,
             "IO warm: %llu reads on tracked files (%llu already inside warmed slots), %llu MiB slots warmed, %llu dropped",
             static_cast<unsigned long long>(rs), static_cast<unsigned long long>(rw),
             static_cast<unsigned long long>(se), static_cast<unsigned long long>(dr));
}

}  // namespace

void io_warm_note_read(int fd, size_t len) {
    if (!warm_on()) return;
    {
        std::unique_lock lock(g_mtx);
        if (g_by_fd.find(fd) == g_by_fd.end()) return;  // untracked: no lseek spent on it
    }
    const off_t pos = ::lseek(fd, 0, SEEK_CUR);  // after the read: the window belongs ahead of it
    if (pos <= 0) return;
    io_warm_note_pread(fd, pos - static_cast<off_t>(len), len);
}

void io_warm_note_open(int fd, const char* host_path) {
    if (!warm_on() || fd < 0 || !host_path) return;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < kMinFile) return;
    std::unique_lock lock(g_mtx);
    Entry* e = entry_for_path_locked(host_path, st.st_size);
    if (!e) return;
    e->touched = g_clock.fetch_add(1, std::memory_order_relaxed);
    g_by_fd[fd] = e;
    static std::once_flag once;
    std::call_once(once, [] {
        MLR_LOGI(kTag, "IO warming on (MACHLATOR_IO_WARM): large archives warm ahead of the game's reads");
    });
}

void io_warm_note_close(int fd) {
    if (!warm_on()) return;
    std::unique_lock lock(g_mtx);
    g_by_fd.erase(fd);  // the path entry stays: re-opening the same archive keeps the warm bitmap
}

void io_warm_note_pread(int fd, long long off, size_t len) {
    if (!warm_on()) return;
    std::unique_lock lock(g_mtx);
    const auto it = g_by_fd.find(fd);
    if (it == g_by_fd.end()) return;
    Entry* e = it->second;
    if (e->fd < 0) return;
    if (!g_thread_started) {
        g_thread_started = true;
        std::thread(warm_loop).detach();
    }
    e->touched = g_clock.fetch_add(1, std::memory_order_relaxed);
    g_reads_seen.fetch_add(1, std::memory_order_relaxed);
    const long long cap = (e->size + kSlot - 1) / kSlot;  // valid slots: [0, cap)
    const long long read_first = off / kSlot;
    const long long read_last = (off + static_cast<long long>(len) - 1) / kSlot;
    const long long first = std::max(0ll, read_first - 1);
    const long long last = std::min(cap - 1, read_last + warm_ahead());
    if (read_first < cap) {
        const size_t word = static_cast<size_t>(read_first) / 64;
        if (word < e->bits.size() && (e->bits[word] & (1ull << (static_cast<size_t>(read_first) % 64))))
            g_reads_in_warm.fetch_add(1, std::memory_order_relaxed);
    }
    for (long long s = first; s <= last; s++) enqueue_slot_locked(e, s);
    report();
}

}  // namespace machlator::darwin
