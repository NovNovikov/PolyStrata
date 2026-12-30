// The MiMo DFlash drafter's context is only the input-derived tail, not its speculative noise.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "checkpoint_identity.hpp"

namespace strata::poly::mimo_dflash {

inline constexpr int kLayers = 5, kHidden = 4096, kHeads = 64, kKvHeads = 8, kDim = 128,
                     kFfn = 16384, kRotate = 64, kWindow = 1024, kBlock = 8, kVocab = 152576;
inline constexpr int kKv = kKvHeads * kDim, kFeatures = kLayers * kHidden;
inline constexpr std::array<int, kLayers> kTaps{1, 12, 24, 36, 48}; // target block INPUT ids, not output ids
inline constexpr int kRing = kWindow + kBlock; // proposal block may never overwrite committed context
inline constexpr int kBandCap = 8;
inline constexpr size_t kStateBytes = size_t(kLayers) * 2 * kWindow * kKv * sizeof(uint16_t);

// Deliberate changes to the target numerical path start a distinct DFlash cache scope. Do not
// key on the instantaneous heat map, free memory, or on mutable profile contents / their path:
// they change during an otherwise compatible session, with the same model and routing policy.
template<class Options>
void stamp_policy(CheckpointKey& key, const Options& o, int requested_reserve_mib, bool frozen) {
    key.number(o.draft_vocab);
    key.number(o.graphs);
    key.number(o.compact_scratch);
    key.number(o.rows_vram);
    key.number(o.gpu_experts);
    key.number(o.kv_grow);
    key.number(o.vram_pool);
    key.number(o.stage_mib);
    key.number(o.stage_mib_explicit);
    key.number(o.stage_read_mib);
    key.number(o.stage_ahead);
    key.float_bits(o.cpu_share);
    key.number(o.expert_swaps);
    key.number(o.coalesce_expert_dma);
    key.number(o.no_disk_expert_exchange);
    key.number(o.no_disk_exchange_cache);
    key.number(o.no_disk_exchange_cache_rows);
    key.number(o.exchange_max);
    key.number(o.exchange_cooldown);
    key.float_bits(o.exchange_budget_pct);
    key.number(o.no_disk_vram_margin_mib);
    key.number(o.ram_limit_mib);
    key.number(requested_reserve_mib);
    key.number(frozen);
    key.number(!o.profile.empty());
}

struct Span {
    int64_t lo = 0, hi = 0;
    size_t off = 0;
};

// Merge the tails of sorted requested checkpoints and the real prefill end. The storage translates absolute
// positions to compact scratch indices; reads between far-apart marks never grow this to full prompt size.
struct Capture {
    std::array<Span, kBandCap> spans{};
    size_t rows = 0;
    int count = 0;
    bool add(int64_t start, int64_t end) {
        const int64_t lo = std::max(start, end - kWindow);
        if (lo >= end) return true;
        if (count && lo <= spans[count - 1].hi) {
            Span& s = spans[count - 1];
            if (end > s.hi) {
                rows += size_t(end - s.hi);
                s.hi = end;
            }
            return rows <= size_t(kBandCap) * kWindow;
        }
        if (count == kBandCap) return false;
        spans[count++] = {lo, end, rows};
        rows += size_t(end - lo);
        return rows <= size_t(kBandCap) * kWindow;
    }
    template<class F>
    void each(int64_t lo, int64_t hi, F&& f) const {
        for (int j = 0; j < count; ++j) {
            const Span& s = spans[j];
            const int64_t a = std::max(lo, s.lo);
            const int64_t b = std::min(hi, s.hi);
            if (a < b) f(a, int(b - a), s.off + size_t(a - s.lo));
        }
    }
};

// A mark/guess may only consume a contiguous committed tail. A discarded draft has no caller here.
struct Coverage {
    int64_t lo = 0, hi = 0;
    static constexpr int64_t first(int64_t end) { return end > kWindow ? end - kWindow : 0; }
    void restore(int64_t end) { lo = first(end); hi = end; }
    void commit(int64_t at, int n) {
        if (at != hi) lo = at;
        hi = at + n;
        lo = std::max(lo, first(hi));
    }
    bool ready(int64_t end) const { return hi == end && lo <= first(end); }
};

// Fixed-size cache serialization is chronological and zero-padded on its left, not a raw ring dump.
template<class F>
void state_runs(int64_t end, F&& run) {
    for (int64_t p = Coverage::first(end); p < end;) {
        const int at = int(p % kRing);
        const int n = int(std::min<int64_t>(end - p, kRing - at));
        run(int(p - (end - kWindow)), at, n);
        p += n;
    }
}

} // namespace strata::poly::mimo_dflash
