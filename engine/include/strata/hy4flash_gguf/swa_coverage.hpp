#pragma once
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <utility>
#include <vector>

namespace strata::hy4_flash {
// Inclusive intervals of logical prefix depths for which every predecessor
// row required by the next SWA token physically exists at its modulo slot.
// A positive prefix can be valid even when a newer portion has a hole; do
// not infer coverage from the logical length or the oldest tag alone.
using SwaCoverage = std::vector<std::pair<int,int>>;
inline SwaCoverage swa_intersect(const SwaCoverage& a,const SwaCoverage& b) {
    SwaCoverage out;
    for(size_t i=0,j=0;i<a.size()&&j<b.size();) {
        const int lo=std::max(a[i].first,b[j].first),hi=std::min(a[i].second,b[j].second);
        if(lo<=hi)out.emplace_back(lo,hi);
        if(a[i].second<b[j].second)++i;else ++j;
    }
    return out;
}
inline SwaCoverage swa_tag_coverage(const std::vector<int32_t>& tags,int window,int limit) {
    if(limit<=0)return {};
    const int need=std::max(0,window-1);
    if(!need)return {{1,limit}};
    if(tags.empty())return {};
    std::vector<int> valid;
    for(size_t slot=0;slot<tags.size();++slot) {
        const int p=tags[slot];
        if(p>=0 && p<limit && size_t(p)%tags.size()==slot) valid.push_back(p);
    }
    std::sort(valid.begin(),valid.end());
    SwaCoverage out;
    for(size_t i=0;i<valid.size();) {
        const int start=valid[i];int end=start+1;
        while(++i<valid.size() && valid[i]==end)++end;
        if(start==0)out.emplace_back(1,end);
        else if(end-start>=need)out.emplace_back(start+need,end);
    }
    return out;
}
inline int swa_best_depth(const SwaCoverage& coverage,int limit,int group) {
    if(limit<=0)return 0;
    group=std::max(1,group);
    for(auto i=coverage.rbegin();i!=coverage.rend();++i) {
        int n=std::min(limit,i->second);n-=n%group;
        if(n>=i->first)return n;
    }
    return 0;
}
// Caller drains the previous compute stream before reading device tags.
inline bool swa_read_coverage(const KvCache& kv,int limit,SwaCoverage& coverage) {
    coverage=limit>0?SwaCoverage{{1,limit}}:SwaCoverage{};
    for(int b=0;b<kv.n_blocks && !coverage.empty();++b)if(kv.block_is_ring(b)) {
        const int cap=kv.capacity_of(b);
        if(cap<=0 || !kv.ring_kv_pos[size_t(b)])return false;
        std::vector<int32_t> pos(size_t(cap),KvCache::kInvalidPos);
        if(cudaMemcpy(pos.data(),kv.ring_kv_pos[size_t(b)],pos.size()*sizeof(int32_t),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;
        coverage=swa_intersect(coverage,swa_tag_coverage(pos,kv.swa_window,limit));
    }
    return true;
}
} // namespace strata::hy4_flash
