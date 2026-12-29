#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash {

// Each group is passed to the CUDA launch by value. Source offsets are into
// one immutable, mapped full-RAM allocation, never into GGUF mmap or a bounce
// buffer. Destination slots belong to a single layer's TierPool.
constexpr unsigned kMappedExpertGatherJobs = 32;
struct MappedExpertGather {
    struct Job { uint64_t source; int32_t slot; };
    Job jobs[kMappedExpertGatherJobs]{};
    uint64_t bytes[3]{}, source_plane[3]{}, dest_plane[3]{}, dest_stride[3]{};
    unsigned count = 0;
};
static_assert(sizeof(MappedExpertGather) < 1024, "must fit the by-value CUDA kernel arguments");

template<class Misses, class Offset>
bool plan_mapped_expert_gather(MappedExpertGather& plan, const Misses& misses, int capacity,
                             uint64_t source_bytes, uint64_t dest_bytes,
                             const std::size_t sizes[3], const std::size_t planes[3],
                             const std::size_t strides[3], Offset offset) {
    plan = {};
    if (misses.empty() || misses.size() > kMappedExpertGatherJobs || capacity <= 0) return false;
    uint64_t source_plane = 0;
    for (int r = 0; r < 3; ++r) {
        if (!sizes[r] || sizes[r] > strides[r] || source_plane > source_bytes ||
            strides[r] > source_bytes - source_plane || planes[r] > dest_bytes ||
            sizes[r] > dest_bytes - planes[r] || ((source_plane | planes[r] | strides[r]) & 15u))
            return false;
        plan.bytes[r] = sizes[r];
        plan.source_plane[r] = source_plane;
        plan.dest_plane[r] = planes[r];
        plan.dest_stride[r] = strides[r];
        source_plane += strides[r];
        // One CTA set per role, so distinct roles may not overlap even if the
        // supplied geometry was malformed. Pool planes are contiguous or padded.
        if (r > 0 && (planes[r] < planes[r - 1] ||
                uint64_t(capacity) > (planes[r] - planes[r - 1]) / strides[r - 1]))
            return false;
    }
    for (const auto& m : misses) {
        uint64_t src = 0;
        if (m.slot < 0 || m.slot >= capacity || !offset(m.expert, src) || (src & 15u) ||
            src > source_bytes || source_plane > source_bytes - src) return false;
        for (unsigned j = 0; j < plan.count; ++j)
            if (plan.jobs[j].slot == m.slot) return false; // serial DMA preserves last writer
        for (int r = 0; r < 3; ++r)
            if (uint64_t(m.slot) > (dest_bytes - planes[r] - sizes[r]) / strides[r]) return false;
        plan.jobs[plan.count++] = {src, m.slot};
    }
    return true;
}

} // namespace strata::hy4_flash
