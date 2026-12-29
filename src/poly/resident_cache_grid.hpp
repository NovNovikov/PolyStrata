#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>

namespace strata::poly {

// Index two existing disjoint device allocations. Staging indices and the
// exchange scratch at index zero do not move.
struct ResidentCacheGrid {
    uint8_t* stage = nullptr;
    uint8_t* rows = nullptr;
    size_t slot_bytes = 0, staging_slots = 0, row_slots = 0;

    size_t size() const { return staging_slots + row_slots; }
    bool row_slot(size_t i) const { return i >= staging_slots && i < size(); }
    uint8_t* at(size_t i) const {
        if (i < staging_slots) return stage + i * slot_bytes;
        if (row_slot(i)) return rows + (i - staging_slots) * slot_bytes;
        throw std::logic_error("no-disk: invalid disposable expert slot");
    }
    size_t index(const uint8_t* p) const {
        const auto find = [&](const uint8_t* base, size_t count) {
            if (!count) return size();
            const auto addr = reinterpret_cast<uintptr_t>(p);
            const auto start = reinterpret_cast<uintptr_t>(base);
            if (addr < start) return size();
            const auto offset = addr - start;
            if (offset >= count * slot_bytes || offset % slot_bytes) return size();
            return static_cast<size_t>(offset / slot_bytes);
        };
        const size_t a = find(stage, staging_slots);
        if (a < staging_slots) return a;
        const size_t b = find(rows, row_slots);
        return b < row_slots ? staging_slots + b : size();
    }
};

// The residual-transfer stream is independent of staging and expert upload.
// Set pending before the prefill submits anything. Even a canceled or failed
// read must pass this boundary before the region can be reused. Synchronization
// failure poisons the loan; later requests cannot write through unknown readers.
class ResidentRowsFence {
public:
    bool failed() const noexcept { return failed_; }
    void poison() noexcept { failed_ = true; }
    void check() const {
        if (failed_) throw std::runtime_error("no-disk: read rows synchronization failed; engine disabled");
    }
    template<class Drain> void drain(Drain wait) {
        check();
        if (!pending_) return;
        try {
            wait();
            pending_ = false;
        } catch (...) {
            failed_ = true;
            throw;
        }
    }
    template<class Drain, class Reclaim> void begin_prefill(Drain wait, Reclaim reclaim) {
        drain(wait);
        try {
            reclaim();
            pending_ = true;
        } catch (...) {
            failed_ = true;
            throw;
        }
    }
private:
    bool pending_ = false, failed_ = false;
};

// Protect the whole submitting operation, not just its waits. A CUDA error
// can escape before an event is recorded or between two copies. Destruction
// latches a failure without allocating (also safe while handling bad_alloc).
class ResidentRowsFailureScope {
public:
    explicit ResidentRowsFailureScope(ResidentRowsFence* fence)
        : fence_(fence), exceptions_(fence ? std::uncaught_exceptions() : 0) {
        if (fence_) fence_->check();
    }
    ResidentRowsFailureScope(const ResidentRowsFailureScope&) = delete;
    ResidentRowsFailureScope& operator=(const ResidentRowsFailureScope&) = delete;
    ~ResidentRowsFailureScope() {
        if (fence_ && std::uncaught_exceptions() > exceptions_) fence_->poison();
    }
private:
    ResidentRowsFence* fence_;
    int exceptions_;
};

} // namespace strata::poly
