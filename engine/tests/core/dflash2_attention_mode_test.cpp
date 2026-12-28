#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/dflash2_launch_policy.hpp"
#include "strata/core/dflash2_target.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/kernels/dflash2_mask.hpp"
#include "strata/kernels/dflash2.hpp"

#include <type_traits>

using AttentionSignature = void (*)(const float*, const float*, const float*, const float*, const float*, const int32_t*,
                                    int, int, float*, void*, float*, void*, const int64_t*, const int32_t*, bool);
using AttentionGeomSignature = void (*)(const float*, const float*, const float*, const float*, const float*, const int32_t*,
                                        int, int, int, int, float*, void*, float*, void*, const int64_t*, const int32_t*, bool);
static_assert(std::is_same<decltype(static_cast<AttentionSignature>(&strata::kernels::df2_attention)), AttentionSignature>::value &&
              std::is_same<decltype(static_cast<AttentionGeomSignature>(&strata::kernels::df2_attention)), AttentionGeomSignature>::value,
              "Update the attention call when the shared interface changes");

int main() {
    using strata::core::dflash2_causal_attention;
    using strata::core::dflash2_launch_policy_allows;
    strata::core::ModelGeometry flash_next;
    auto q4 = flash_next;
    q4.n_embd = 2048;
    if (strata::core::dflash2_split_spill_may_disable(q4) ||
        !strata::core::dflash2_split_spill_may_disable(flash_next)) return 1;
    if (dflash2_launch_policy_allows(q4, "dflash2", true, "") ||
        dflash2_launch_policy_allows(q4, "dflash2", false, "mtp") ||
        dflash2_launch_policy_allows(q4, "dflash2", true, "none") ||
        !dflash2_launch_policy_allows(q4, "dflash2", false, "none") ||
        !dflash2_launch_policy_allows(q4, "dflash2", false, "") ||
        !dflash2_launch_policy_allows(q4, "mtp", false, "") ||
        !dflash2_launch_policy_allows(flash_next, "dflash2", true, "mtp")) return 1;
    using strata::kernels::df2_block_key_visible;
    if (dflash2_causal_attention("", "flash_next") ||
        !dflash2_causal_attention("", "q4_lite") ||
        !dflash2_causal_attention("causal", "flash_next") ||
        dflash2_causal_attention("noncausal", "q4_lite") ||
        dflash2_causal_attention("invalid", "flash_next") ||
        !dflash2_causal_attention("invalid", "q4_lite")) return 1;
    using strata::core::tap_plan::ordered_targets;
    if (!ordered_targets({19, 23, 27, 31, 35}) || ordered_targets({19, 27, 23, 31, 35}) ||
        ordered_targets({19, 19, 27}) || ordered_targets({-1, 23}) || ordered_targets({})) return 1;
    using strata::core::Dflash2Target;
    using strata::core::dflash2_target_matches;
    std::string err;
    const std::vector<int> q4_taps{19, 23, 27, 31, 35};
    const std::vector<int> legacy_taps{25, 5, 35, 15, 45};
    const Dflash2Target q4_target{2048, 248320, 40, true};
    const Dflash2Target flash_target{2560, 248320, 48, false};
    const Dflash2Target flash_split{2560, 248320, 48, true};

    // The CUDA loader calls this metadata check before its first GPU operation.
    if (!dflash2_target_matches(2048, 248320, q4_taps, q4_target, err) ||
        dflash2_target_matches(2048, 248320, q4_taps, flash_target, err) || err.find("hidden=") == std::string::npos ||
        dflash2_target_matches(2048, 248321, q4_taps, q4_target, err) || err.find("vocabulary=") == std::string::npos ||
        dflash2_target_matches(2048, 248320, {19, 39}, q4_target, err) || err.find("outside") == std::string::npos ||
        !dflash2_target_matches(2048, 248320, {0, 38}, q4_target, err) ||
        dflash2_target_matches(2048, 248320, {23, 19}, q4_target, err) ||
        !dflash2_target_matches(2560, 248320, legacy_taps, flash_target, err) ||
        legacy_taps != std::vector<int>{25, 5, 35, 15, 45} ||
        dflash2_target_matches(2560, 248320, legacy_taps, flash_split, err) ||
        dflash2_target_matches(2560, 248320, {25, 5, 25}, flash_target, err) ||
        dflash2_target_matches(2560, 248320, {-1}, flash_target, err) ||
        dflash2_target_matches(2560, 248320, {}, flash_target, err)) return 1;

    for (int row = 0; row < 8; ++row) {
        for (int key = 0; key < 8; ++key) {
            if (!df2_block_key_visible(false, row, key) ||
                df2_block_key_visible(true, row, key) != (key <= row)) return 1;
        }
    }
}
