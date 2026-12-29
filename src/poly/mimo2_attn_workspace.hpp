// Device-independent ownership policy for MiMo's captured Split-K partials.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {
class Mimo2Partials {
public:
    Mimo2Partials() = default;
    Mimo2Partials(const Mimo2Partials&) = delete;
    Mimo2Partials& operator=(const Mimo2Partials&) = delete;

    // A cold capture and a failed allocation both take the direct kernel.
    // The allocator returns null only for an expected memory-budget failure.
    template <class Allocate>
    float* get(size_t need, bool capturing, Allocate allocate) {
        if (need <= capacity_) return current_;
        if (capturing) return nullptr;

        // Reserve ownership before acquiring a device pointer; update the
        // pointer/capacity pair only when allocation succeeds. Older addresses
        // are still in executable graphs, so only teardown may release them.
        owned_.reserve(owned_.size() + 1);
        // Keep the number of retained generations logarithmic for a workload
        // whose prompt/window widths grow one row at a time.
        const size_t growth = capacity_ && (need - capacity_ < capacity_)
            ? (capacity_ <= SIZE_MAX / 2 ? capacity_ * 2 : need) : need;
        size_t granted = growth;
        float* p = allocate(granted);
        if (!p && growth != need) { granted = need; p = allocate(granted); }
        if (p) {
            owned_.push_back(p);
            current_ = p;
            capacity_ = granted;
        }
        return p;
    }

    template <class Release>
    void release(Release free) noexcept {
        for (auto* p : owned_) free(p);
        owned_.clear();
        current_ = nullptr;
        capacity_ = 0;
    }

private:
    // The allocation's success and the capacity it granted are a single
    // transaction; keep the most recent address and all retired graph owners.
    float* current_ = nullptr;
    size_t capacity_ = 0;
    std::vector<float*> owned_;
};
} // namespace strata::poly
