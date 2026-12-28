// Match a DF2P index to the target before touching accelerator state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/tap_plan.hpp"

namespace strata::core {

struct Dflash2Target {
    int64_t hidden = 0;
    int64_t vocab = 0;
    int64_t layer_count = 0;
    bool require_increasing_taps = false;
};

/// Zero-valued dimensions mean the standalone drafter has no target to match.
/// Validation never reorders the taps: the pack's FC columns use this exact order.
inline bool dflash2_target_matches(int64_t pack_hidden, int64_t pack_vocab, const std::vector<int>& taps,
                                  Dflash2Target target, std::string& err) {
    if (target.hidden > 0 && pack_hidden != target.hidden) {
        err = "dflash2: pack hidden=" + std::to_string(pack_hidden) +
              " does not match target n_embd=" + std::to_string(target.hidden);
        return false;
    }
    if (target.vocab > 0 && pack_vocab != target.vocab) {
        err = "dflash2: pack vocabulary=" + std::to_string(pack_vocab) +
              " does not match target n_vocab=" + std::to_string(target.vocab);
        return false;
    }
    for (int layer : taps) {
        if (layer < 0 || (target.layer_count > 0 && layer >= target.layer_count - 1)) {
            err = "dflash2: tap layer " + std::to_string(layer) + " is outside the target trunk (" +
                  std::to_string(target.layer_count) + " layers)";
            return false;
        }
    }
    if (taps.empty()) {
        err = "dflash2: the pack has no target tap layers";
        return false;
    }
    if (target.require_increasing_taps) {
        if (!tap_plan::ordered_targets(taps)) {
            err = "dflash2: target tap layers must be strictly increasing";
            return false;
        }
    } else {
        auto sorted = taps;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            err = "dflash2: target tap layers must be distinct";
            return false;
        }
    }
    return true;
}

}  // namespace strata::core
