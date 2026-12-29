#include "strata/hy4flash_gguf/resident_full_ram.hpp"
#include "strata/hy4flash_gguf/deferred_expert_admission.hpp"
#include <cstdio>
#include <set>
#include <vector>

using namespace strata::hy4_flash;
#define CHECK(x) do { if(!(x)) {std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);return 1;} } while(0)

int main() {
    // All widths (anchor only through 7 drafts), all commit depths,
    // repetitive epochs, and mixed resident/staged/CPU routed experts.
    DeferredStageOwnership<2,32> stage;
    using Ledger=DeferredWindowRoutes<8,16>;
    using Result=DeferredAdmission::Result;
    for(int width=1;width<=8;++width)for(int accepted=0;accepted<=width;++accepted)
        for(int epoch=0;epoch<8;++epoch) {
            Ledger ledger;ledger.tokens=width;
            stage.clear();
            std::vector<int32_t> slot_of(512,-1), key_of(40,-1);
            std::vector<uint8_t> used(40,0);
            std::vector<uint32_t> claimed(40,0);
            std::vector<int> payload(40,-1), overflow(32,-1);
            ExpertHeat heat;heat.reset(slot_of.size());int next=40, hand=0;
            for(int i=0;i<40;++i){slot_of[i]=i;key_of[i]=i;payload[i]=i;}
            int staging_count=0;
            std::set<int> seen, expected, actual;
            for(int i=0;i<width*16;++i) {
                const int id=(i%16<4)?i%4:(i%16<8)?40+i%4:(epoch*16+i)%300+100;
                const WindowRoute kind=id<40?WindowRoute::hit:id<100?WindowRoute::cpu:WindowRoute::staged;
                ledger.ids[i]=id;ledger.source[i]=kind;
                if(kind==WindowRoute::staged && seen.insert(id).second) {
                    const int at=staging_count++%32;
                    overflow[at]=id;stage.wrote(0,at,id);
                    if(i<accepted*16)expected.insert(id);
                }
            }
            // Verification had only transient writes. Permanent owner and
            // payload metadata are identical before the acceptance decision.
            for(int i=0;i<40;++i)CHECK(slot_of[i]==i && key_of[i]==i && payload[i]==i && !used[i]);
            for(int i=0;i<accepted*16;++i) {
                const int key=ledger.ids[i];
                heat.observe(key);
                if(slot_of[key]>=0){claimed[slot_of[key]]=1;used[slot_of[key]]=1;}
            }
            uint64_t fresh=0,d2d=0,staged=0;
            bool failed=false;
            const auto stats=ledger.commit(accepted,[&](int id) {
                actual.insert(id);
                const auto result=commit_deferred_expert(id,0,40,next,hand,true,heat,slot_of,key_of,used,claimed,1,
                    [&](int slot,int old){
                        if(payload[slot]!=old){failed=true;return false;}
                        const int live=stage.find(0,id);
                        if(live>=0) {
                            if(overflow[live]!=id){failed=true;return false;}
                            ++d2d;payload[slot]=overflow[live];
                        } else {++fresh;payload[slot]=id;}
                        return true;
                    });
                if(result.result==Result::admitted)++staged;
                if(result.result==Result::failed)failed=true;
            });
            CHECK(!failed && actual==expected);
            CHECK(stats.accepted_hits+stats.accepted_misses==uint64_t(accepted*16));
            CHECK(stats.speculative_hits+stats.speculative_misses==uint64_t((width-accepted)*16));
            CHECK(stats.accepted_staged==expected.size());
            CHECK(stats.accepted_staged+stats.speculative_staged==seen.size());
            CHECK(fresh+d2d==staged);
            for(int s=0;s<40;++s)CHECK(slot_of[key_of[s]]==s && payload[s]==key_of[s]);
            for(int id:seen)if(!expected.count(id))CHECK(slot_of[id]<0);
            if(!accepted)for(int i=0;i<40;++i)CHECK(slot_of[i]==i && key_of[i]==i && !used[i]);
            ledger.reset();stage.clear();
            for(int id:seen)CHECK(stage.find(0,id)<0);
            CHECK(ledger.commit(8,[&](int){failed=true;}).accepted_staged==0 && !failed);
        }
    // A transfer failure may overwrite its physical destination, but never
    // publishes new metadata. The real caller poisons/restarts the worker.
    ExpertHeat heat;heat.reset(3);heat.observe(2);heat.observe(2);
    std::vector<int32_t> slots{0,1,-1},keys{0,1};std::vector<uint8_t> used(2);
    std::vector<uint32_t> claimed{7,0};int next=2,hand=0;
    auto r=commit_deferred_expert(2,0,2,next,hand,true,heat,slots,keys,used,claimed,7,
                                  [](int,int){return false;});
    CHECK(r.result==Result::failed && slots[2]<0 && keys[0]==0 && keys[1]==1 && next==2);
    // Actual deferred replay wraps its promotion callback in this same
    // transaction, including live staged D2D, complement victim D2H and
    // fresh H2D reload. A failed operation must not publish metadata;
    // unconfirmed DMA prevents subsequent use and source destruction.
    for(int fail_plane:{0,1,2})for(bool clean_drain:{true,false}) {
        std::atomic<bool> retain_sources{false};
        int submits=0,drains=0;
        auto transfer=[&](int,int) {
            return resident_promotion_transaction(retain_sources,[&] {
                // Three representative submissions: old victim D2H,
                // staged D2D, fresh H2D; inject each independently.
                for(int op=0;op<3;++op){++submits;if(op==fail_plane)return false;}
                return true;
            },[&]{++drains;return clean_drain;});
        };
        r=commit_deferred_expert(2,0,2,next,hand,true,heat,slots,keys,used,claimed,7,transfer);
        CHECK(r.result==Result::failed && slots[2]<0 && keys[0]==0 && keys[1]==1 && next==2);
        CHECK(submits==fail_plane+1 && drains==1 && retain_sources.load()==!clean_drain);
        if(!clean_drain) {
            const int prior=submits;
            CHECK(!transfer(0,0)&&submits==prior&&drains==1);
        }
    }
    // Free slots, hot disabled, and an independent physical pool.
    std::vector<int32_t> s2{-1}, k2{-1,-1,-1};std::vector<uint8_t> use2(3);
    std::vector<uint32_t> claim2(3);next=0;hand=0;
    r=commit_deferred_expert(0,2,1,next,hand,false,heat,s2,k2,use2,claim2,1,
                             [](int slot,int old){return slot==0&&old==-1;});
    CHECK(r.result==Result::admitted && r.free_slot && next==1 && k2[2]==0);
    stage.wrote(0,0,42);stage.wrote(1,0,43);
    CHECK(stage.find(0,42)==0 && stage.find(0,43)<0 && stage.find(1,43)==0);
    stage.wrote(0,0,44);
    CHECK(stage.find(0,42)<0 && stage.find(0,44)==0);
    std::puts("PASS deferred DFly routes, accepted-only cache transactions, stage epochs, all widths/depths, cancellation and DMA failure");
}
