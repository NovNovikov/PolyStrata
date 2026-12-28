#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>

namespace strata::hy4_flash {
// Only the serving paths which can actually use a resident layer-major
// workspace should charge it to the permanent expert pool.
inline bool durable_prefill_allowed(bool serving,bool resident,bool fixed_kv,bool single_gpu,
                                     bool explicit_lm_off,bool diagnostic,bool host_override) {
    return serving && resident && fixed_kv && single_gpu &&
           !explicit_lm_off && !diagnostic && !host_override;
}
struct PrefillReservePlan {
    std::size_t state=0, layer=0, fixed=0, scratch=0, free_target=0, min_pool=0, max_pool=0;
    bool admitted=false;
};
inline std::size_t reserve_add(std::size_t a,std::size_t b) {
    return b>std::numeric_limits<std::size_t>::max()-a ? std::numeric_limits<std::size_t>::max() : a+b;
}
inline std::size_t tier_headroom_for_prefill(std::size_t old_guard,std::size_t planned_headroom,
                                               std::size_t explicit_fallback_headroom) {
    return planned_headroom?std::max(old_guard,planned_headroom):
                            reserve_add(old_guard,explicit_fallback_headroom);
}
inline std::size_t reserve_mul(std::size_t a,std::size_t b) {
    return a && b>std::numeric_limits<std::size_t>::max()/a ? std::numeric_limits<std::size_t>::max() : a*b;
}
inline std::size_t reserve_aligned(std::size_t bytes,std::size_t alignment=256) {
    if (!alignment) return bytes;
    const auto remainder=bytes%alignment;
    return reserve_add(bytes,remainder?alignment-remainder:0);
}
inline std::size_t prefill_packed_layer(std::size_t gate,std::size_t up,std::size_t down) {
    // All three planes are loaded contiguously; round the total allocation,
    // not every expert slot (tier padding is a different representation).
    return reserve_aligned(reserve_add(reserve_add(gate,up),down));
}
inline PrefillReservePlan prefill_reserve_plan(std::size_t free,std::size_t budget_cap,
        std::size_t state,std::size_t layer,std::size_t fixed,std::size_t scratch,
        std::size_t free_target,std::size_t min_pool) {
    PrefillReservePlan p{state,layer,fixed,scratch,free_target,min_pool};
    const auto reserved=reserve_add(reserve_add(state,layer),
                        reserve_add(fixed,reserve_add(scratch,free_target)));
    const auto available=free>reserved?free-reserved:0;
    p.max_pool=std::min(budget_cap,available);
    p.admitted=state>0 && layer>0 && p.max_pool>=min_pool;
    return p;
}
enum class PrefillReserveResult { not_admitted, state_failed, layer_failed, headroom_failed, committed };
// Real allocations are an atomic pair from the caller's point of view. If the
// driver cannot provide either, or live free VRAM changed during allocation,
// release both before the existing dynamic expert admission is attempted.
template<class Allocate,class Release,class Verify>
PrefillReserveResult acquire_prefill_reserve(const PrefillReservePlan& p,Allocate allocate,
                                             Release release,Verify verify) {
    if(!p.admitted)return PrefillReserveResult::not_admitted;
    if(!allocate(true,p.state)){release();return PrefillReserveResult::state_failed;}
    if(!allocate(false,p.layer)){release();return PrefillReserveResult::layer_failed;}
    if(!verify()){release();return PrefillReserveResult::headroom_failed;}
    return PrefillReserveResult::committed;
}
inline bool retry_tier_without_pair(bool pair_active,bool tier_published,
                                    bool memory_error,bool device_drained) {
    return pair_active && !tier_published && memory_error && device_drained;
}
inline bool prefill_loan_drain_ok(bool poisoned,bool copy_drained,bool device_drained) {
    return !poisoned && copy_drained && device_drained;
}
inline bool valid_prefill_headroom_mib(std::size_t n) {
    return n <= (std::size_t(1)<<20); // a 1 TiB bound is beyond any supported GPU here
}
struct PrefillRingLoan {
    std::size_t bank_bytes=0,total_bytes=0;
    bool fits=false;
};
inline PrefillRingLoan prefill_ring_loan(std::size_t capacity,std::size_t stride_sum,
                                         int slots,bool pipelined,std::size_t guard) {
    if(slots<=0)return {};
    const int width=pipelined?slots/2:slots;
    if(width<=0)return {};
    const auto raw=reserve_add(reserve_mul(stride_sum,static_cast<std::size_t>(width)),guard);
    const auto one=reserve_aligned(raw);
    const auto total=reserve_mul(one,pipelined?2:1);
    return {one,total,total<=capacity && total>0};
}
inline bool prefill_second_bank_fits(std::size_t free,std::size_t bank,std::size_t fixed,
                                      std::size_t planned_scratch,std::size_t allocated_scratch,
                                      std::size_t free_target,std::size_t legacy_guard) {
    // CUDA free already excludes the live scratch. Charge only predicted
    // growth plus the explicit idle target, never a second full scratch plan.
    const auto remaining=planned_scratch>allocated_scratch?planned_scratch-allocated_scratch:0;
    const auto guard=std::max(legacy_guard,reserve_add(remaining,free_target));
    return free>reserve_add(reserve_add(bank,fixed),guard);
}
inline bool prefill_reserved_state_fits(std::size_t allocated,std::size_t requested,
                                        std::size_t layer_capacity,std::size_t required_layer) {
    return requested>0 && requested<=allocated && required_layer<=layer_capacity && layer_capacity>0;
}
} // namespace strata::hy4_flash
