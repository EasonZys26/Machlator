#pragma once
// Which staging buffers stay for the next uploads (metal_runtime_submit_cmd_pools.inl). Device-free: the caller makes and
// destroys the buffers and holds the lock. Tested by tests/test_metal_logic/staging_pool_test.cpp.
//
// Up to 0.5.85 a returned buffer was destroyed when the kept ones already filled the limit, and nothing ever left them.
// So the small buffers of a loading screen could fill it for good. NBA 2K26 Arcade Edition made and freed 10 to 21 buffers
// of 16 MiB a second in a match. Now the ones that waited longest make room.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace machlator::gfx::metal {

template <typename Buffer>  // copyable, with a `size` in bytes
class StagingPool {
public:
    StagingPool(uint64_t min_bytes, uint64_t max_buffer_bytes, uint64_t max_kept_bytes)
        : min_(min_bytes), max_buffer_(max_buffer_bytes), max_kept_(max_kept_bytes) {}

    // The smallest kept buffer that holds `need` bytes and is not more than four times as large; false = none.
    bool take(uint64_t need, Buffer& out) {
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < kept_.size(); ++i) {
            const uint64_t size = kept_[i].buffer.size;
            if (size >= need && (best == SIZE_MAX || size < kept_[best].buffer.size)) best = i;
        }
        if (best == SIZE_MAX || kept_[best].buffer.size > std::max(need * 4, min_)) return false;
        out = remove(best);
        return true;
    }

    // Keeps `b` for the next upload. What has to be destroyed for it, `b` itself when it is too large to keep, is added
    // to `gone`.
    void put(const Buffer& b, std::vector<Buffer>& gone) {
        if (b.size > max_buffer_ || b.size > max_kept_) {
            gone.push_back(b);
            return;
        }
        while (kept_bytes_ + b.size > max_kept_) {
            size_t oldest = 0;
            for (size_t i = 1; i < kept_.size(); ++i) {
                if (kept_[i].since < kept_[oldest].since) oldest = i;
            }
            gone.push_back(remove(oldest));
        }
        kept_.push_back({b, ++clock_});
        kept_bytes_ += b.size;
    }

    uint64_t kept_bytes() const { return kept_bytes_; }
    size_t kept() const { return kept_.size(); }

private:
    struct Kept {
        Buffer buffer;
        uint64_t since;  // the order of put()
    };

    Buffer remove(size_t i) {
        Buffer b = kept_[i].buffer;
        kept_bytes_ -= b.size;
        if (i + 1 != kept_.size()) kept_[i] = std::move(kept_.back());
        kept_.pop_back();
        return b;
    }

    uint64_t min_, max_buffer_, max_kept_;
    std::vector<Kept> kept_;
    uint64_t kept_bytes_ = 0;
    uint64_t clock_ = 0;
};

}  // namespace machlator::gfx::metal
