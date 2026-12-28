#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::hy4_flash {

// Pack an exclusive resident expert's three planes for a peer upload. Prefer
// the existing RAM complement; if a plane is not there, positioned IO can
// fill just that slice of the existing staging buffer. No mapped source is
// passed to this helper, and a partial read must not be uploaded.
template <class RamPlane, class PositionedRead>
bool stage_resident_peer_expert(std::vector<uint8_t>& staging,
                                const uint64_t (&base)[3], const std::size_t (&stride)[3],
                                uint64_t expert, RamPlane&& ram, PositionedRead&& pread) {
    std::size_t total = 0;
    for (int role = 0; role < 3; ++role) {
        const auto n = stride[role];
        if (!n || n > (std::numeric_limits<std::size_t>::max)() - total ||
            (expert && n > ((std::numeric_limits<uint64_t>::max)() - base[role]) / expert)) return false;
        total += n;
    }
    staging.resize(total);
    std::size_t pos = 0;
    for (int role = 0; role < 3; ++role) {
        const auto n = stride[role];
        auto* const dst = staging.data() + pos;
        if (const void* src = ram(role)) std::memcpy(dst, src, n);
        else if (!pread(base[role] + expert * n, dst, n)) return false;
        pos += n;
    }
    return true;
}

} // namespace strata::hy4_flash
