// Select a Qwen4 draft source before opening or allocating model/drafter state.
#pragma once

#include "strata/core/geometry.hpp"

#include <string_view>

namespace strata::core {

inline constexpr bool qwen4_dflash2_target(const ModelGeometry& g) {
    return g.family == ModelFamily::Qwen4Exp && g.n_embd == 2048;
}

// The generic LoRA engine does not have a transaction that rolls back a partially
// initialized Qwen4 drafter before entering MTP. Keep those launch modes separate.
inline constexpr bool dflash2_launch_policy_allows(const ModelGeometry& g, std::string_view draft,
                                                    bool draft_auto, std::string_view fallback) {
    return !qwen4_dflash2_target(g) || draft != "dflash2" || (!draft_auto && fallback != "mtp");
}

// Entered only for a DFlash-only request. The legacy Flash-Next split chooser
// could drop its drafter on low VRAM; Qwen4's explicit no-fallback launch
// must instead refuse to start.
inline constexpr bool dflash2_split_spill_may_disable(const ModelGeometry& g) {
    return !qwen4_dflash2_target(g);
}

}  // namespace strata::core
