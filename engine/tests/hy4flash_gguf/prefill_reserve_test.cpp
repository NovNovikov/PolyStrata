#include "strata/hy4flash_gguf/prefill_reserve.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
using namespace strata::hy4_flash;
namespace {
void require(bool v,const char* why){if(!v){std::fprintf(stderr,"%s\n",why);std::exit(1);}}
constexpr std::size_t MiB=1ull<<20;
constexpr std::size_t GiB=1ull<<30;
}
int main() {
    require(durable_prefill_allowed(true,true,true,true,false,false,false),"usable resident LM");
    require(!durable_prefill_allowed(true,true,true,true,true,false,false),"explicit LM off allocates nothing");
    require(!durable_prefill_allowed(true,true,true,true,false,true,false),"poison/diagnostic route allocates nothing");
    require(!durable_prefill_allowed(true,true,true,true,false,false,true),"explicit host allocates nothing");
    require(!durable_prefill_allowed(false,true,true,true,false,false,false),"one-shot diagnostics retain legacy route");
    require(!durable_prefill_allowed(true,true,false,true,false,false,false),"elastic route not reserved");
    require(!durable_prefill_allowed(true,true,true,false,false,false,false),"peer route not reserved");
    require(tier_headroom_for_prefill(3072*MiB,0,768*MiB)==3840*MiB,"explicit fallback headroom kept beside legacy scratch");
    require(tier_headroom_for_prefill(3072*MiB,4096*MiB,768*MiB)==4096*MiB,"committed plan avoids double target");
    require(prefill_second_bank_fits(6*GiB,2*GiB,0,4*GiB,3*GiB,768*MiB,512*MiB),"ample true headroom preserves auto ping-pong");
    require(!prefill_second_bank_fits(3*GiB,2*GiB,0,4*GiB,3*GiB,768*MiB,512*MiB),"don't steal planned growth/target");
    require(prefill_second_bank_fits(3*GiB,2*GiB,0,4*GiB,4*GiB,768*MiB,512*MiB),"warm scratch not double charged");
    require(!prefill_second_bank_fits(3*GiB,2*GiB,512*MiB,4*GiB,4*GiB,768*MiB,512*MiB),"remaining dense also charged");
    require(retry_tier_without_pair(true,false,true,true),"tier OOM after pair permits one rollback");
    require(!retry_tier_without_pair(false,false,true,true),"never retry absent pair");
    require(!retry_tier_without_pair(true,true,true,true),"never retry published tier");
    require(!retry_tier_without_pair(true,false,false,true),"fatal CUDA error not retried");
    require(!retry_tier_without_pair(true,false,true,false),"unconfirmed drain not retried");
    require(prefill_loan_drain_ok(false,true,true),"both drains confirmed before reuse");
    require(!prefill_loan_drain_ok(false,false,true),"failed copy drain poisons short loan");
    require(!prefill_loan_drain_ok(false,true,false),"failed device drain poisons short loan even after cancellation");
    require(!prefill_loan_drain_ok(true,true,true),"latched fatal requires restart; future request never borrows");
    require(valid_prefill_headroom_mib(768) && !valid_prefill_headroom_mib(SIZE_MAX>>20),"reject huge headroom before arithmetic");
    const auto loan=prefill_ring_loan(3*GiB,5ull*MiB,256,true,4096);
    require(loan.fits && loan.bank_bytes%256==0 && loan.total_bytes==2*loan.bank_bytes,"two aligned short banks fit idle layer");
    require(!prefill_ring_loan(512*MiB,5ull*MiB,256,true,4096).fits,"undersized layer never aliases bank");
    require(prefill_ring_loan(3*GiB,5ull*MiB,32,false,4096).fits,"single short bank fits");

    // User's Q5_K_M log: 3.15 GiB tier (609 slots), 48 KiB/token.
    const std::size_t actual_pool=3377627136ull;
    const auto state=reserve_aligned(16384ull*3072*4*sizeof(float));
    const auto small_state=reserve_aligned(12464ull*3072*4*sizeof(float));
    require(state==805306368 && small_state==612630528,"reported residual bytes");
    const auto layer=prefill_packed_layer(950ull*MiB+17,950ull*MiB+11,820ull*MiB+3);
    require(layer%256==0 && layer>=2720ull*MiB,"packed true layer allocation");
    const auto fixed=8003226624ull+863ull*MiB+192ull*MiB+192ull*MiB;
    const auto scratch=4096ull*MiB;
    for(const bool dfly:{false,true})for(const bool cvec:{false,true})for(const bool checkpoint:{false,true}) {
        // CVEC/Draft physical bytes already allocated are carried in free
        // or fixed exactly once. Disk cache does not reserve a second KV.
        // The log measures fixed KV as 1018.5 MiB. Real free depends on
        // WDDM/other processes: test a post-KV calculation and lower free
        // pressures rather than treating nominal 24 GiB as available.
        const auto free=24ull*GiB-1280*MiB-(1018*MiB+MiB/2)-(cvec?2*MiB:0);
        const auto unloaded=fixed-(dfly?0:1055ull*MiB);
        auto plan=prefill_reserve_plan(free,actual_pool,state,layer,unloaded,scratch,768*MiB,176*MiB);
        require(plan.admitted && plan.max_pool==actual_pool,"explicit cap fits beside both reserves");
        auto automatic=prefill_reserve_plan(free,24*GiB,state,layer,unloaded,scratch,768*MiB,176*MiB);
        require(automatic.admitted && automatic.max_pool<24*GiB,"auto tier bounded by reserve");
        require(prefill_reserved_state_fits(plan.state,state,plan.layer,layer),"warm 16K uses already allocated state");
        require(prefill_reserved_state_fits(plan.state,small_state,plan.layer,layer),"warm 12.5K uses same state");
        require(!prefill_reserved_state_fits(plan.state,state+1,plan.layer,layer),"oversized prompt takes fallback");
        require(!prefill_reserved_state_fits(plan.state,state,0,layer),"no state-only route");
        require(!prefill_reserved_state_fits(plan.state,state,plan.layer,layer+256),"no undersized weight bank");
        auto tight=prefill_reserve_plan(17*GiB,actual_pool,state,layer,unloaded,scratch,768*MiB,176*MiB);
        if(tight.admitted)require(tight.max_pool<=actual_pool && tight.max_pool>=176*MiB,"tight reduces cap not staging");
        auto reject=prefill_reserve_plan(10*GiB,actual_pool,state,layer,unloaded,scratch,768*MiB,176*MiB);
        require(!reject.admitted,"insufficient memory safe fallback");
        // Checkpointing adds no second GPU KV allocation.
        if(checkpoint)require(plan.max_pool==prefill_reserve_plan(free,actual_pool,state,layer,unloaded,scratch,768*MiB,176*MiB).max_pool,"checkpoint does not change resident budget");
    }
    const auto plan=prefill_reserve_plan(22*GiB,actual_pool,state,layer,fixed,scratch,768*MiB,176*MiB);
    std::size_t owned=0;int calls=0;
    auto release=[&]{owned=0;};
    auto alloc=[&](bool,std::size_t bytes){++calls;owned+=bytes;return true;};
    require(acquire_prefill_reserve(plan,alloc,release,[]{return true;})==PrefillReserveResult::committed,"cold allocation");
    for(int warm=0;warm<5;++warm) {
        require(prefill_reserved_state_fits(state,warm%2?small_state:state,layer,layer),"warm 16K/12.5K route");
        require(calls==2 && owned==state+layer,"warm views do not allocate or free");
    }
    release();
    auto fail_bank=[&](bool is_state,std::size_t bytes){if(!is_state)return false;owned+=bytes;return true;};
    require(acquire_prefill_reserve(plan,fail_bank,release,[]{return true;})==PrefillReserveResult::layer_failed && owned==0,"bank failure rolls back state");
    require(acquire_prefill_reserve(plan,alloc,release,[]{return false;})==PrefillReserveResult::headroom_failed && owned==0,"late VRAM change rolls back both");
    require(!prefill_reserve_plan(24*GiB,32*MiB,state,layer,fixed,scratch,768*MiB,176*MiB).admitted,"routing minimum");
    require(!prefill_reserve_plan(24*GiB,actual_pool,state,layer,SIZE_MAX,scratch,768*MiB,176*MiB).admitted,"overflow rejected");
    std::puts("Hy4 resident prefill reserve: cap, cold/warm, actual 16K/12.5K, DFly/cvec/checkpoint, alignment and fallback PASS");
}
