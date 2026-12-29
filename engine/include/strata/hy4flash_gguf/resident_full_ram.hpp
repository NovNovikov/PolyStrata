#pragma once
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::hy4_flash {
// An immutable host layout: every expert of every covered block owns a
// disjoint padded slot for the entire worker lifetime, independent of GPU
// admission/eviction. Non-expert blocks have no host offset.
struct FullRamLayout {
    static constexpr uint64_t absent=std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> offsets;
    std::size_t bytes=0,experts=0;
};
inline bool full_ram_layout(const std::vector<int>& block_pool,int experts,
                            const std::vector<std::size_t>& pool_bytes,FullRamLayout& out) {
    out={};
    if(experts<=0 || block_pool.size()>std::numeric_limits<std::size_t>::max()/std::size_t(experts))return false;
    out.offsets.assign(block_pool.size()*std::size_t(experts),FullRamLayout::absent);
    for(std::size_t b=0;b<block_pool.size();++b) {
        const int p=block_pool[b];if(p<0)continue;
        if(std::size_t(p)>=pool_bytes.size() || !pool_bytes[p] ||
           pool_bytes[p]>std::numeric_limits<std::size_t>::max()/std::size_t(experts))return false;
        const auto block=pool_bytes[p]*std::size_t(experts);
        if(block>std::numeric_limits<std::size_t>::max()-out.bytes)return false;
        for(int e=0;e<experts;++e)out.offsets[b*std::size_t(experts)+e]=out.bytes+std::size_t(e)*pool_bytes[p];
        out.bytes+=block;out.experts+=std::size_t(experts);
    }
    return out.bytes>0;
}
// Production startup reader for a disjoint range of experts in one tensor
// plane. It writes directly into the final owning slot; the caller provides
// only a direct GGUF positional read, never a mapped source.
template<class Destination,class Read>
bool full_ram_read_plane(int begin,int end,std::size_t per,std::size_t stride,uint64_t from,
                         Destination destination,Read read) {
    if(begin<0 || end<begin || !per || per>stride ||
       (end>0 && uint64_t(end)>(std::numeric_limits<uint64_t>::max()-from)/per))return false;
    for(int e=begin;e<end;++e) {
        auto* dst=destination(e);
        if(!dst || !read(from+uint64_t(e)*per,dst,per))return false;
        if(per<stride)std::memset(dst+per,0,stride-per);
    }
    return true;
}
// A plan may already have changed its host owner map before DMA. A failed
// plane submission is fatal even if the outstanding copies subsequently drain:
// the old and new GPU bytes cannot both be trusted. The production planner
// refuses every later hit/transfer until a new worker constructs a new state.
struct FullRamSupplyState {
    std::atomic<bool> poisoned{false};
    bool usable() const {return !poisoned.load(std::memory_order_acquire);}
    void poison(){poisoned.store(true,std::memory_order_release);}
    bool check_drain(bool drained,std::atomic<bool>& retain_sources) {
        if(!drained) {poison();retain_sources.store(true,std::memory_order_release);}
        return drained;
    }
    template<class Drain> bool check_fence(bool ok,std::atomic<bool>& retain_sources,Drain drain) {
        if(!ok) {poison();check_drain(drain(),retain_sources);}
        return ok;
    }
};
// A failed deferred promotion may have submitted D2D, H2D or victim
// D2H before returning. Drain all supplier streams before the owner can
// be destroyed. Even if they drain, the caller must poison the worker:
// the physical victim may no longer correspond to its published key.
template<class Transfer,class Drain>
bool resident_promotion_transaction(std::atomic<bool>& retain_sources,Transfer transfer,Drain drain) {
    if(retain_sources.load(std::memory_order_acquire))return false;
    if(transfer())return true;
    if(!drain())retain_sources.store(true,std::memory_order_release);
    return false;
}
struct FullRamUploadStats {uint64_t h2d=0,evictions=0;};
// Production supply transaction, shared by ordinary fetch, async and DFly
// window. The only possible data direction is host -> device. All source
// pointers must remain immutable through submission and drain. A staged
// caller drains each expert before reusing its bounded pinned bounce buffer.
// Publication of the device owner map belongs to the caller, ONLY on success.
template<class Misses,class Source,class Submit,class Drain>
bool full_ram_upload_group(FullRamSupplyState& supply,int layer,int experts,int capacity,const std::size_t sizes[3],
                           const Misses& misses,bool direct,Source source,Submit submit,
                           Drain drain,FullRamUploadStats& stats) {
    stats={};
    if(!supply.usable())return false;
    struct Guard {FullRamSupplyState& supply;bool complete=false;~Guard(){if(!complete)supply.poison();}} guard{supply};
    if(layer<0 || experts<=0 || capacity<=0 || !sizes[0] || !sizes[1] || !sizes[2] ||
       std::size_t(layer)>std::numeric_limits<std::size_t>::max()/std::size_t(experts))return false;
    const auto base=std::size_t(layer)*std::size_t(experts);
    // Validate the entire plan before the first DMA. No victim needs a host
    // write or an ownership change, not even a repeated/overflow victim.
    for(const auto& m:misses) {
        if(m.expert<0 || m.expert>=experts || m.slot<0 || m.slot>=capacity)return false;
        for(int r=0;r<3;++r)if(!source(base+std::size_t(m.expert),r))return false;
    }
    FullRamUploadStats done;
    for(const auto& m:misses) {
        for(int r=0;r<3;++r)if(!submit(m.slot,r,source(base+std::size_t(m.expert),r),sizes[r])) {
            (void)drain();return false;
        }
        if(!direct && !drain())return false;
        done.h2d+=sizes[0]+sizes[1]+sizes[2];
        done.evictions+=m.outgoing_key>=0;
    }
    if(direct && !drain())return false;
    stats=done;guard.complete=true;
    return true;
}
} // namespace strata::hy4_flash
