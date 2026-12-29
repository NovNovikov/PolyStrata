#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include "strata/hy4flash_gguf/expert_heat.hpp"

namespace strata::hy4_flash {

// Host-side ledger shared by the real mailbox supply path and its CPU oracle.
// Owns no GPU pointer: a reusable overflow slot is valid only for the last
// exact layer/expert key written in the current verification epoch.
enum class WindowRoute : uint8_t { hit, cpu, staged };
struct WindowRouteCounts {
    uint64_t accepted_hits=0, speculative_hits=0;
    uint64_t accepted_misses=0, speculative_misses=0;
    uint64_t accepted_staged=0, speculative_staged=0;
};
template<int Rows, int TopK>
struct DeferredWindowRoutes {
    std::array<int, Rows*TopK> ids{};
    std::array<WindowRoute, Rows*TopK> source{};
    int tokens=0;
    void reset() { tokens=0; }
    template<class Visitor>
    WindowRouteCounts commit(int rows, Visitor&& gpu_miss) const {
        WindowRouteCounts c;
        rows=std::clamp(rows,0,tokens);
        const int accepted=rows*TopK, count=tokens*TopK;
        for(int i=0;i<count;++i) {
            const bool yes=i<accepted;
            if(source[i]==WindowRoute::hit) {
                ++(yes?c.accepted_hits:c.speculative_hits);
                continue;
            }
            ++(yes?c.accepted_misses:c.speculative_misses);
            if(source[i]!=WindowRoute::staged) continue;
            bool first=true;
            for(int j=0;j<i;++j) if(ids[j]==ids[i]) {first=false;break;}
            if(!first) continue;
            ++(yes?c.accepted_staged:c.speculative_staged);
            if(yes) gpu_miss(ids[i]);
        }
        return c;
    }
};
// Permanent cache transaction. The transfer adapter must finish all source
// reads and victim writes before true. Failed transfers never publish a new
// owner; the caller treats the affected device as poisoned.
struct DeferredAdmission {
    enum class Result { already, denied, failed, admitted } result;
    int victim=-1;
    bool free_slot=false;
};
template<class Copy>
DeferredAdmission commit_deferred_expert(int key,int g0,int permanent,int& next_free,int& hot_hand,bool hot,
    ExpertHeat& heat,std::vector<int32_t>& slot_of,std::vector<int32_t>& key_of,
    std::vector<uint8_t>& used,std::vector<uint32_t>& claimed,uint32_t mark,Copy&& copy) {
    using Result=DeferredAdmission::Result;
    if(slot_of.at(key)>=0)return {Result::already};
    const bool free=next_free<permanent;
    const int slot=free?next_free:hot?heat.victim(key,g0,permanent,hot_hand,key_of,claimed,mark):-1;
    if(slot<0)return {Result::denied};
    const int old=key_of.at(g0+slot);
    if(!copy(slot,old))return {Result::failed};
    if(free)++next_free;
    if(old>=0)slot_of.at(old)=-1;
    slot_of.at(key)=slot;key_of.at(g0+slot)=key;
    claimed.at(g0+slot)=mark;used.at(g0+slot)=1;
    return {Result::admitted,old,free};
}

template<int Pools, int Slots>
struct DeferredStageOwnership {
    std::array<std::array<int,Slots>,Pools> keys{};
    DeferredStageOwnership() { clear(); }
    void clear() { for(auto& row:keys) row.fill(-1); }
    void wrote(int pool,int slot,int key) { keys.at(pool).at(slot)=key; }
    int find(int pool,int key) const {
        const auto& row=keys.at(pool);
        const auto it=std::find(row.begin(),row.end(),key);
        return it==row.end()?-1:int(it-row.begin());
    }
};
}
