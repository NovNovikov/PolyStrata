#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::hy4_flash {

// Full-layer banks are indexed by expert ID. Compact banks advertise their
// immutable ID->physical-row map. A priority ordering is NEVER a source row.
inline int prefill_admit_source(int expert, int source_rows, const std::vector<int32_t>* compact) {
    if (expert < 0 || (compact && std::size_t(expert) >= compact->size())) return -1;
    const int row = compact ? (*compact)[std::size_t(expert)] : expert;
    return row >= 0 && row < source_rows ? row : -1;
}

// A pitched copy may only span consecutive slots from the same pin allocation.
// Check every actual host offset, not just the first and last: swaps can move
// one middle expert while leaving the endpoints looking contiguous.
inline bool prefill_pitched_offsets(const std::vector<uint64_t>& offsets, std::size_t first,
                                   std::size_t rows, std::size_t width, std::size_t pitch,
                                   std::size_t max_pitch) {
    if (rows < 2 || !width || width > pitch || pitch > max_pitch ||
        first >= offsets.size() || rows > offsets.size() - first) return false;
    const uint64_t base = offsets[first];
    if (base == std::numeric_limits<uint64_t>::max() ||
        rows - 1 > (std::numeric_limits<uint64_t>::max() - base) / pitch) return false;
    for (std::size_t r = 1; r < rows; ++r)
        if (offsets[first + r] != base + r * pitch) return false;
    return offsets[first + rows - 1] < std::numeric_limits<uint64_t>::max() - width;
}

constexpr int kPrefillSparseMaxPrompt = 4352; // covers the actual 4091/4109-token benchmark
constexpr int kPrefillSparseMaxChunk = 512;
inline bool prefill_sparse_extent(std::size_t history, int base, std::size_t rows) {
    return history > 0 && history <= kPrefillSparseMaxPrompt && base >= 0 &&
           std::size_t(base) <= history && rows > 0 && rows <= history - std::size_t(base);
}

constexpr int kPrefillRouteHeatTail = 128;
inline bool prefill_route_histogram_add(uint16_t* counts, int experts, const int32_t* ids, int top_k) {
    for (int i = 0; i < top_k; ++i)
        if (ids[i] < 0 || ids[i] >= experts) return false;
    for (int i = 0; i < top_k; ++i)
        if (counts[ids[i]] != std::numeric_limits<uint16_t>::max()) ++counts[ids[i]];
    return true;
}
inline int prefill_route_heat_begin(int prompt_end, int base, int rows) {
    if (rows <= 0 || base < 0 || prompt_end < base || rows > prompt_end - base)
        return rows > 0 ? rows : 0;
    return std::clamp(prompt_end - kPrefillRouteHeatTail - base, 0, rows);
}

} // namespace strata::hy4_flash
