#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::hy4_flash::detail {

// Reserve host bookkeeping before attempting to map device pages. Publish new handles/counts
// only after all planes grow successfully: the caller's token watermark must remain exact on OOM.
// map() owns cleanup of the one chunk it fails to acquire; discard() rolls back successful chunks.
template<class Buffer, class Handle, class Map, class Discard, class Ready>
bool grow_kv_vmm(std::vector<Buffer>& latent, std::size_t lat_chunks,
                 std::vector<Buffer>& rope, std::size_t rope_chunks,
                 Map&& map, Discard&& discard, Ready&& ready) {
    struct Pending {
        Buffer* buffer;
        std::size_t index;
        Handle handle;
    };
    std::size_t count = 0;
    auto reserve = [&](std::vector<Buffer>& buffers, std::size_t want) {
        for (auto& b : buffers) {
            b.handles.reserve(want);
            count += want - std::min(want, b.mapped_chunks);
        }
    };
    reserve(latent, lat_chunks);
    reserve(rope, rope_chunks);
    std::vector<Pending> pending;
    pending.reserve(count);
    auto grow = [&](std::vector<Buffer>& buffers, std::size_t want) {
        for (auto& b : buffers) {
            for (std::size_t i = b.mapped_chunks; i < want; ++i) {
                Handle handle{};
                if (!map(b, i, handle)) return false;
                pending.push_back({&b, i, handle});
            }
        }
        return true;
    };
    const auto rollback = [&] {
        for (auto i = pending.rbegin(); i != pending.rend(); ++i)
            discard(*i->buffer, i->index, i->handle);
    };
    try {
        if (!grow(latent, lat_chunks) || !grow(rope, rope_chunks) || (!pending.empty() && !ready())) {
            rollback();
            return false;
        }
    } catch (...) {
        rollback();
        throw;
    }
    for (const auto& p : pending) {
        p.buffer->handles.push_back(p.handle);
        ++p.buffer->mapped_chunks;
    }
    return true;
}

}  // namespace strata::hy4_flash::detail
