// Safe host-backed lending of the DeepSeek expert tail in strict full-RAM mode.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>

namespace strata::ds4 {
struct TailLoan {
    size_t b0=0,len=0,cover_b0=0,backup_base=0,first_step=0,last_step=0;
    bool valid=false;
};
inline size_t tail_whole_steps(size_t total,size_t step,size_t budget) {
    return step ? (std::min(total,budget)/step)*step : 0;
}
inline size_t tail_after_reclaim(size_t total,size_t step,size_t cap,double deficit) {
    if(!step || !(deficit>0.0))return cap;
    if(deficit >= double(cap))return 0;
    return tail_whole_steps(total,step,cap-size_t(std::ceil(deficit)));
}
inline TailLoan tail_loan(size_t total,size_t step,size_t cap,size_t need) {
    TailLoan l;
    if(!step || !total || total%step || !need || need>total || total-need<256) return l;
    l.b0=(total-need)&~size_t{255};
    l.len=total-l.b0;
    l.cover_b0=(l.b0/step)*step;
    l.backup_base=total-std::min(total,cap);
    l.first_step=l.cover_b0/step;
    l.last_step=total/step;
    l.valid=cap>=total-l.cover_b0;
    return l;
}
inline size_t tail_needed_backing(size_t total,size_t step,size_t cap,size_t need) {
    const auto loan=tail_loan(total,step,cap,need);
    return loan.valid?total-loan.cover_b0:0;
}
template<class Fits>
inline int bounded_chunk_limit(int requested,Fits fits) {
    if(requested<=0)return 0;
    int lo=0,hi=requested;
    while(lo<hi) {
        const int mid=lo+(hi-lo+1)/2;
        if(fits(mid))lo=mid;
        else hi=mid-1;
    }
    // Preserve an explicitly small chunk if it fits. On larger requests use
    // windows instead of a pathological sub-256-row borrowed prefill.
    if(lo<requested && requested>=256)lo=(lo/256)*256;
    return lo;
}
template<class Scratch>
inline int tail_chunk_limit(int requested,size_t total,size_t step,size_t cap,Scratch scratch) {
    return bounded_chunk_limit(requested,[&](int n){return tail_loan(total,step,cap,scratch(n)).valid;});
}
template<class Scratch>
inline int own_chunk_limit(int requested,size_t budget,Scratch scratch) {
    return bounded_chunk_limit(requested,[&](int n){return scratch(n)<=budget;});
}
// The whole-row intersection for a member's gate/up with one NUMA part.
// Every byte is copied verbatim; source and destination row order unchanged.
struct RowSlice {size_t src=0,dst=0,n=0;};
inline RowSlice split_rows(size_t total,size_t parts,size_t part,size_t begin,size_t count) {
    if(!parts || total%parts || part>=parts || begin>total || count>total-begin)return {};
    const size_t per=total/parts,base=part*per;
    const size_t a=std::max(base,begin),b=std::min(base+per,begin+count);
    return b>a?RowSlice{a-base,a-begin,b-a}:RowSlice{};
}
inline size_t staged_member_offset(bool strict_copy,size_t member_offset) {
    return strict_copy?member_offset:0;
}
inline bool strict_pinned_matrix_source(bool pinned,bool copy_mode,int parts) {
    return pinned && (!copy_mode || parts==1);
}
inline bool strict_peer_threaded(bool strict_peers,bool requested_threads,int tp) {
    return !strict_peers && (requested_threads || tp>1);
}
inline bool strict_drain_permitted(bool completed,int pending) {
    return completed && pending==0;
}
enum class FillStatus {ready,pending,error};
inline FillStatus fill_status(bool ready,bool not_ready) {
    return ready?FillStatus::ready:not_ready?FillStatus::pending:FillStatus::error;
}
// Back up every dirty step in the loan's rounded coverage. Caller must confirm
// transfers have completed before exposing the scratch, and discard metadata on
// any failure. A clean step is still owned by the same live experts.
template<class Clean,class Copy>
inline bool tail_backup_steps(const TailLoan& l,size_t step,Clean& clean,Copy copy) {
    if(!l.valid || !step || l.first_step>=clean.size() || l.last_step!=clean.size())return false;
    for(size_t st=l.first_step;st<clean.size();) {
        if(clean[st]){++st;continue;}
        size_t end=st+1;
        while(end<clean.size()&&!clean[end])++end;
        const size_t off=st*step,len=(end-st)*step;
        if(!copy(off,off-l.backup_base,len))return false;
        for(size_t k=st;k<end;++k)clean[k]=1;
        st=end;
    }
    return true;
}
// All borrowing devices must have valid completed backups before any slot is
// hidden/overwritten. If a later device mutation fails, recover the whole loan.
template<class Prepare,class Begin,class Mutate,class Recover>
inline bool strict_tail_transaction(size_t devices,Prepare prepare,Begin begin,Mutate mutate,Recover recover) {
    for(size_t d=0;d<devices;++d)if(!prepare(d))return false;
    begin();
    for(size_t d=0;d<devices;++d)if(!mutate(d)){recover();return false;}
    return true;
}
template<class Pairs>
inline void strict_table_append(Pairs& pairs,unsigned long long address,unsigned long long value) {
    // GPU tab_set dispatches pairs concurrently. Last host update to an
    // address must win even when a newly adopted recent expert is evicted
    // within the same tick. No extra storage or duplicate device writes.
    for(size_t n=pairs.size()/2;n>0;--n)
        if(pairs[2*(n-1)]==address){pairs[2*(n-1)+1]=value;return;}
    pairs.push_back(address);pairs.push_back(value);
}
inline bool strict_table_batch_fits(size_t words,size_t capacity) {
    return words%2==0 && words/2<=capacity;
}
template<class Select,class Update>
inline bool strict_publish_pair(Select select,Update update) {
    return select() && update(0) && update(1);
}
inline bool strict_swap_publish(bool in_ok,bool out_ok,int ram_slot) {
    return in_ok&&out_ok&&ram_slot>=0;
}
} // namespace strata::ds4
