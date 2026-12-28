// Optional SAVE admission: free reconstructible host caches, never the live device state.
#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"

#include <algorithm>

namespace strata::core {

struct SessionSaveReclaimed {
    size_t checkpoints = 0, parked = 0, bytes = 0;
};

// Called BEFORE session_save_checkpoints selects a pointer into chain. Probe after each
// eviction: freed capacity is not necessarily physical RAM returned by the allocator.
// No allocation is needed here. Unknown telemetry / sizes cannot justify cache eviction.
// Preserve explicit pins and the required semantic set (or the legacy choice for a non-semantic SAVE).
template<class Probe>
SessionSaveReclaimed session_save_reclaim(std::vector<ConversationCheckpoint>& chain,
                                        ConversationCache& cache, const SessionSaveLive& live,
                                        uint64_t floor, Probe available,
                                        const std::vector<int64_t>& semantic_anchors = {},
                                        bool stream_save = false, bool manual_subset = false,
                                        int64_t semantic_tail = -1) {
    SessionSaveReclaimed out;
    const auto* selected = semantic_anchors.empty() ? session_deepest_checkpoint(chain) : nullptr;
    if (manual_subset && !stream_save && !semantic_anchors.empty()) {
        // Match the first checkpoint the copying manual writer attempts (explicit pin,
        // then deepest selected mark/tail). Do not evict other conversations to buy
        // space for marks the writer can omit under RAM pressure.
        for (const auto& c : chain) {
            const auto pos = (int64_t)c.ids.size();
            if (pos != semantic_tail && !std::binary_search(semantic_anchors.begin(), semantic_anchors.end(), pos)) continue;
            if (!selected || (c.pinned != selected->pinned ? c.pinned : c.ids.size() > selected->ids.size())) selected = &c;
        }
    }
    const uint64_t need = stream_save ? session_stream_peak_bytes(live)
                        : manual_subset || semantic_anchors.empty() ? session_save_peak_bytes(selected, live)
                                                                     : session_save_required_peak_bytes(chain, live, semantic_anchors);
    auto room = available();
    auto done = [&] { return !room || need == UINT64_MAX || conversation_memory_admit(room, need, floor); };
    if (done()) return out;
    if (cache.retained_bytes()) {
        out.bytes += cache.retained_bytes();
        { auto unused = cache.take_reuse(); }
        room = available();
        if (done()) return out;
    }
    while (true) {
        const size_t before = cache.bytes();
        if (!cache.evict_oldest()) break; // pinned conversations stay parked
        ++out.parked;
        out.bytes += before - cache.bytes();
        room = available();
        if (done()) return out;
    }
    size_t keep = selected ? size_t(selected - chain.data()) : chain.size();
    // Erase from the back to preserve order, ties and the selected checkpoint's storage.
    for (size_t i = chain.size(); i-- > 0;) {
        if (i == keep || chain[i].pinned ||
            std::binary_search(semantic_anchors.begin(), semantic_anchors.end(), int64_t(chain[i].ids.size()))) continue;
        out.bytes += chain[i].bytes();
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < keep) --keep;
        ++out.checkpoints;
        room = available();
        if (done()) break;
    }
    return out;
}

} // namespace strata::core
