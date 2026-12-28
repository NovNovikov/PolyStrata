#pragma once

#include "strata/hy4flash_gguf/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <vector>

namespace strata::hy4_flash {

// Private, host-only snapshots of the overwritten part of KV. Sparse MLA rows
// and completed indexer pools are append-only and can be streamed out later.
// One object covers at most one prefill superchunk (up to five semantic marks).
class PrefillCheckpointCapture {
public:
    static constexpr std::size_t kMaxResidentBytes = std::size_t(96) << 20;
    static constexpr std::size_t kMaxMarks = 5;

    void clear() { *this = {}; }

    bool prepare(const KvCache& c, const std::vector<int>& depths,
                 std::size_t host_limit = kMaxResidentBytes) {
        clear();
        if (depths.empty()) return true;
        if (depths.size() > kMaxMarks) return false;
        host_limit = std::min(host_limit, kMaxResidentBytes);
        lat_bytes_ = kv_cache_lat_row_bytes(c.kv_lora, kv_format(c));
        pe_bytes_ = kv_cache_pe_row_bytes(c.n_rot, kv_format(c));
        const auto row = lat_bytes_ + pe_bytes_ + sizeof(int32_t);
        const auto limit_per_mark = host_limit / depths.size();
        for (int b = 0; b < c.n_blocks; ++b) {
            if (!c.block_is_ring(b)) continue;
            const int cap = c.capacity_of(b);
            if (cap <= 0 || std::size_t(cap) > (limit_per_mark - ring_bytes_) / row) {
                clear();
                return false;
            }
            layers_.push_back({b, cap, ring_bytes_});
            ring_bytes_ += std::size_t(cap) * row;
        }
        for (int d : depths) {
            Mark m;
            m.depth = d;
            m.bytes.resize(ring_bytes_);
            m.captured.resize(layers_.size());
            for (const auto& layer : layers_) {
                auto* tags = m.bytes.data() + layer.offset + std::size_t(layer.cap) * (lat_bytes_ + pe_bytes_);
                for (int slot = 0; slot < layer.cap; ++slot)
                    std::memcpy(tags + std::size_t(slot) * sizeof(int32_t), &KvCache::kInvalidPos, sizeof(int32_t));
            }
            marks_.push_back(std::move(m));
        }
        return true;
    }

    bool active() const { return !marks_.empty(); }
    int begin = 0, end = 0;  // outer successful forward, not an individual compute tile
    std::size_t bytes() const { return marks_.size() * ring_bytes_; }
    std::size_t marks() const { return marks_.size(); }
    bool needs(int base, int nt) const {
        return std::any_of(marks_.begin(), marks_.end(),
            [=](const Mark& m) { return !m.invalid && base < m.depth && m.depth <= base + nt; });
    }
    bool complete(int depth) const {
        const auto* m = mark(depth);
        return m && !m->invalid && m->done == layers_.size();
    }
    bool contains(int depth) const { return mark(depth) != nullptr; }
    std::span<const uint8_t> image(int depth) const {
        const auto* m = mark(depth);
        return m && !m->invalid && m->done == layers_.size() ? std::span<const uint8_t>(m->bytes)
                                                             : std::span<const uint8_t>();
    }

    // 'staged' is the same decision as SWA's normal append. For a long tile,
    // the packed new rows are still in stage_lat/pe/pos and the predecessor
    // ring has not been overwritten. For a short tile, append used the ring
    // directly; the extra verify margin preserves the required predecessors.
    // Wait must synchronize the producer before any download. Download must
    // be synchronous (the host arena is pageable and has request lifetime).
    template <class Wait, class Copy>
    bool capture(const KvCache& c, int block, int base, int nt, bool staged,
                 Wait&& wait, Copy&& copy) {
        auto li = std::find_if(layers_.begin(), layers_.end(),
            [=](const Layer& l) { return l.block == block; });
        if (li == layers_.end() || !needs(base, nt)) return true;
        if (!wait()) return false;
        const auto layer_idx = std::size_t(li - layers_.begin());
        const int cap = li->cap;
        const int prev = std::min(base, std::max(0, c.swa_window - 1));
        const std::size_t lat_plane = std::size_t(cap) * lat_bytes_;
        const std::size_t pe_plane = std::size_t(cap) * pe_bytes_;
        const std::size_t row_bytes[] = {lat_bytes_, pe_bytes_, sizeof(int32_t)};
        const void* const ring[] = {c.kv_cmpr[block], c.k_pe[block], c.ring_kv_pos[block]};
        const void* const stage[] = {c.stage_lat, c.stage_pe, c.stage_pos};

        for (auto& m : marks_) {
            if (m.invalid || m.captured[layer_idx] || m.depth <= base || m.depth > base + nt) continue;
            auto* start = m.bytes.data() + li->offset;
            uint8_t* out[] = {start, start + lat_plane, start + lat_plane + pe_plane};
            const int first = std::max(0, m.depth - cap);
            // Do not save unrelated/future ring slots. Normalize dead slots;
            // names and disk layout stay compatible with ordinary disk saves.
            for (int p = first; p < m.depth;) {
                const bool new_rows = staged && p >= base;
                const int src = new_rows ? prev + p - base : p % cap;
                const int dst = p % cap;
                const int n = std::min(cap - dst, staged && !new_rows ? base - p : m.depth - p);
                const auto* planes = new_rows ? stage : ring;
                for (int plane = 0; plane < 3; ++plane) {
                    const auto rb = row_bytes[plane];
                    if (!planes[plane] ||
                        !copy(out[plane] + std::size_t(dst) * rb,
                              static_cast<const uint8_t*>(planes[plane]) + std::size_t(src) * rb,
                              std::size_t(n) * rb)) return false;
                }
                p += n;
            }
            const int needed = std::max(0, m.depth - std::max(0, c.swa_window - 1));
            for (int p = first; p < m.depth; ++p) {
                const auto slot = std::size_t(p % cap);
                auto* tag = out[2] + slot * sizeof(int32_t);
                int32_t value;
                std::memcpy(&value, tag, sizeof(value));
                if (value == p) continue;
                if (p >= needed) m.invalid = true;
                std::memcpy(tag, &KvCache::kInvalidPos, sizeof(value));
                std::memset(out[0] + slot * lat_bytes_, 0, lat_bytes_);
                std::memset(out[1] + slot * pe_bytes_, 0, pe_bytes_);
            }
            m.captured[layer_idx] = 1;
            ++m.done;
        }
        return true;
    }

private:
    struct Layer { int block, cap; std::size_t offset; };
    struct Mark {
        int depth = 0;
        bool invalid = false;
        std::size_t done = 0;
        std::vector<uint8_t> bytes, captured;
    };
    const Mark* mark(int depth) const {
        const auto it = std::find_if(marks_.begin(), marks_.end(), [=](const Mark& m) { return m.depth == depth; });
        return it == marks_.end() ? nullptr : &*it;
    }
    std::size_t lat_bytes_ = 0, pe_bytes_ = 0, ring_bytes_ = 0;
    std::vector<Layer> layers_;
    std::vector<Mark> marks_;
};

} // namespace strata::hy4_flash
