#pragma once

#include "strata/hy4flash_gguf/resident_full_ram.hpp"
#include "strata/hy4flash_gguf/expert_heat.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::hy4_flash {

struct DecodeExtraCacheStats {
    uint64_t hits=0, misses=0, read_d2d=0, fills=0, write_d2d=0, evicted=0, reclaimed=0;
};

// A disposable L2 backing for the existing expert tier. Only the supplier
// sees this pointer; GPU evaluation and all captures keep their original
// primary/overflow slots. Each L2 slot can hold the widest pool layout. A key
// determines its pool and therefore its three original plane strides.
// Exactly one drained host owner (main, T1, or window supplier) at a time.
class DecodeExtraCache {
    struct Slot { int key=-1, prev=-1, next=-1; };
    std::vector<Slot> slots_;
    std::vector<int> by_key_, free_;
    std::vector<unsigned> claims_;
    std::vector<uint16_t> ordinary_counts_;
    std::vector<int> ordinary_keys_;
    bool ordinary_tracking_=false;
    ExpertHeat reuse_;
    uint8_t* bank_=nullptr;
    std::size_t pitch_=0;
    int head_=-1, tail_=-1;
    unsigned loans_=0;

    void unlink(int i) {
        auto& s=slots_[i];
        if(s.prev>=0)slots_[s.prev].next=s.next;else head_=s.next;
        if(s.next>=0)slots_[s.next].prev=s.prev;else tail_=s.prev;
        s.prev=s.next=-1;
    }
    void push_head(int i) {
        auto& s=slots_[i];s.prev=-1;s.next=head_;
        if(head_>=0)slots_[head_].prev=i;else tail_=i;
        head_=i;
    }
    void clear() {
        while(tail_>=0)forget(slots_[tail_].key);
    }
public:
    DecodeExtraCacheStats totals{};
    bool bind(void* bank,std::size_t bytes,std::size_t pitch,std::size_t keys) {
        if(bank_ || !bank || !pitch || !keys || keys>std::size_t(std::numeric_limits<int>::max()))return false;
        const auto count=bytes/pitch;
        if(!count || count>std::size_t(std::numeric_limits<int>::max()))return false;
        slots_.resize(count);by_key_.assign(keys,-1);free_.reserve(count);
        claims_.assign(keys,0);reuse_.reset(keys);
        ordinary_counts_.assign(keys,0);ordinary_keys_.reserve(keys);
        for(std::size_t i=count;i>0;--i)free_.push_back(int(i-1));
        pitch_=pitch;bank_=static_cast<uint8_t*>(bank);
        return true;
    }
    void* bank() const { return bank_; }
    bool active() const { return bank_ && !loans_; }
    std::size_t capacity() const {return slots_.size();}
    std::size_t occupied() const { return slots_.size()-free_.size(); }
    void advance(uint64_t rows) { if(active())reuse_.advance_tokens(rows); }
    void note_use(int key) {
        if(!active() || !valid_key(key))return;
        reuse_.observe(std::size_t(key));
        touch(find(key));
    }
    bool ordinary_tracking() const { return ordinary_tracking_; }
    void discard_ordinary() {
        for(int key:ordinary_keys_)ordinary_counts_[key]=0;
        ordinary_keys_.clear();
        ordinary_tracking_=false;
    }
    void begin_ordinary() {
        discard_ordinary();
        ordinary_tracking_=active();
    }
    // Called exactly once by the validated ordinary slot planner (both
    // synchronous and async, including the GPU all-hit mirror path).
    bool stage_ordinary_group(int layer,int experts,const int32_t* ids,int count) {
        if(!ordinary_tracking_)return true;
        if(!active() || layer<0 || experts<=0 || count<0 || !ids ||
           layer>(std::numeric_limits<int>::max()-(experts-1))/experts)return false;
        for(int i=0;i<count;++i) {
            if(ids[i]<0 || ids[i]>=experts || !valid_key(layer*experts+ids[i]))return false;
        }
        for(int i=0;i<count;++i) {
            const int key=layer*experts+ids[i];
            auto& count=ordinary_counts_[key];
            if(!count)ordinary_keys_.push_back(key);
            if(count<std::numeric_limits<uint16_t>::max())++count;
        }
        return true;
    }
    void commit_ordinary(uint64_t rows) {
        if(ordinary_tracking_ && active()) {
            reuse_.advance_tokens(rows);
            for(int key:ordinary_keys_) {
                reuse_.observe(std::size_t(key),ordinary_counts_[key]);
                touch(find(key));
            }
        }
        discard_ordinary();
    }
    void protect(int key) { if(valid_key(key))++claims_[key]; }
    void unprotect(int key) { if(valid_key(key))--claims_[key]; }
    std::size_t bytes() const {return slots_.size()*pitch_;}
    bool valid_key(int key) const {return key>=0 && std::size_t(key)<by_key_.size();}
    int find(int key) const {return active() && valid_key(key)?by_key_[key]:-1;}
    void touch(int i) {if(i>=0 && i!=head_){unlink(i);push_head(i);}}
    void forget(int key) {
        if(!valid_key(key) || by_key_[key]<0)return;
        const int i=by_key_[key];by_key_[key]=-1;unlink(i);slots_[i]={};free_.push_back(i);
    }
    int admit(int key,int protected_slot=-1,uint64_t* evicted=nullptr) {
        if(!active() || !valid_key(key))return -1;
        const int have=find(key);if(have>=0){touch(have);return have;}
        int i=-1;
        if(!free_.empty()){i=free_.back();free_.pop_back();}
        else {
            i=tail_;
            while(i>=0 && (i==protected_slot || claims_[slots_[i].key]))i=slots_[i].prev;
            if(i<0)return -1;
            by_key_[slots_[i].key]=-1;unlink(i);
            if(evicted)++*evicted;
        }
        slots_[i].key=key;by_key_[key]=i;push_head(i);
        return i;
    }
    // A seen-once route is not evidence that moving its weights will pay off.
    // Prefer keeping a protected group's reads and a more frequently reused
    // resident over inserting a second, less useful candidate.
    int admit_useful(int key,int protected_slot,unsigned& budget,uint64_t* evicted) {
        if(!budget || !active() || !valid_key(key) || find(key)>=0)return -1;
        const auto count=reuse_.score(std::size_t(key));
        if(count<2)return -1;
        if(free_.empty()) {
            int victim=tail_;
            while(victim>=0 && (victim==protected_slot || claims_[slots_[victim].key]))
                victim=slots_[victim].prev;
            if(victim<0 || count<reuse_.score(std::size_t(slots_[victim].key)))return -1;
        }
        const int slot=admit(key,protected_slot,evicted);
        if(slot>=0)--budget;
        return slot;
    }
    uint8_t* plane(int i,std::size_t offset,std::size_t bytes) const {
        if(!active() || i<0 || std::size_t(i)>=slots_.size() || offset>pitch_ || bytes>pitch_-offset)return nullptr;
        return bank_+std::size_t(i)*pitch_+offset;
    }
    // Loan only after supplying streams have completed. End only once all
    // prompt writers/readers have drained. A nested loan never restores L2
    // availability while another writer still owns the bank.
    void lend() {if(!loans_++){discard_ordinary();totals.reclaimed+=slots_.size()-free_.size();clear();}}
    void release() {if(loans_)--loans_;}
};

// Protect every incoming reader through all of a group’s staging phases.
template<class Misses>
struct DecodeExtraClaims {
    DecodeExtraCache* extra;
    int base;
    const Misses& misses;
    DecodeExtraClaims(DecodeExtraCache& cache,int first,const Misses& group)
        : extra(cache.active()?&cache:nullptr),base(first),misses(group) {
        if(extra)for(const auto& m:misses)extra->protect(base+m.expert);
    }
    void release() {
        if(extra)for(const auto& m:misses)extra->unprotect(base+m.expert);
        extra=nullptr;
    }
    ~DecodeExtraClaims() { release(); }
    DecodeExtraClaims(const DecodeExtraClaims&)=delete;
    DecodeExtraClaims& operator=(const DecodeExtraClaims&)=delete;
};

struct DecodeExtraUploadStats { FullRamUploadStats ram; DecodeExtraCacheStats extra; };

// Complete the ordinary full-RAM miss plan using L2 on exact-key hits. A
// relocated victim remains recoverable from immutable RAM even if L2 declines
// it. Metadata is private to the issuer until the caller's existing fence
// and device-map publication. Any failure poisons the same resident supply.
template<class Misses,class Source,class Primary,class Upload,class DeviceCopy,class Drain>
bool decode_extra_upload_group(DecodeExtraCache& extra,FullRamSupplyState& supply,int layer,int experts,
                               int capacity,int permanent,const std::size_t strides[3],const std::size_t sizes[3],
                               const Misses& misses,bool direct,bool admit,Source source,Primary primary,
                               Upload upload,DeviceCopy d2d,Drain drain,DecodeExtraUploadStats& published,
                               bool verify=false,unsigned* group_budget=nullptr) {
    published={};
    if(!extra.active() || !supply.usable())return false;
    struct Guard {FullRamSupplyState& s;bool ok=false;~Guard(){if(!ok)s.poison();}} guard{supply};
    if(layer<0 || experts<=0 || capacity<=0 || permanent<0 || permanent>capacity ||
       layer>(std::numeric_limits<int>::max()-(experts-1))/experts)return false;
    const int base=layer*experts;
    std::size_t offsets[3]{},sum=0;
    for(int r=0;r<3;++r){
        if(!sizes[r] || sizes[r]>strides[r] || strides[r]>std::numeric_limits<std::size_t>::max()-sum)return false;
        offsets[r]=sum;sum+=strides[r];
    }
    if(!extra.plane(0,0,sum))return false;
    for(const auto& m:misses){
        if(m.expert<0 || m.expert>=experts || m.slot<0 || m.slot>=capacity ||
           !extra.valid_key(base+m.expert) ||
           (m.outgoing_key>=0 && (!extra.valid_key(m.outgoing_key) || m.slot>=permanent || m.outgoing_key==base+m.expert)))return false;
        for(int r=0;r<3;++r)if(!source(base+m.expert,r) || !primary(m.slot,r))return false;
    }
    const DecodeExtraClaims guard_reads(extra,base,misses);
    unsigned local_budget=1;
    unsigned& fill_budget=group_budget?*group_budget:local_budget;
    const auto fail=[&]{(void)drain();return false;};
    DecodeExtraUploadStats out;
    bool pending=false;
    for(const auto& m:misses) {
        pending=true;
        const int key=base+m.expert;
        if(!verify && admit && !extra.ordinary_tracking())extra.note_use(key);
        const int found=extra.find(key);
        // Protect the incoming L2 slot while preserving any primary victim.
        if(admit && m.outgoing_key>=0 && extra.find(m.outgoing_key)<0) {
            const int dst=extra.admit_useful(m.outgoing_key,found,fill_budget,&out.extra.evicted);
            if(dst>=0) {
                for(int r=0;r<3;++r) {
                    if(!d2d(extra.plane(dst,offsets[r],strides[r]),primary(m.slot,r),strides[r]))return fail();
                    out.extra.write_d2d+=strides[r];
                }
                ++out.extra.fills;
            }
        }
        const bool from_l2=found>=0;
        for(int r=0;r<3;++r) {
            auto* dst=primary(m.slot,r);
            if(from_l2) {
                if(!d2d(dst,extra.plane(found,offsets[r],sizes[r]),sizes[r]))return fail();
                out.extra.read_d2d+=sizes[r];
            } else {
                if(!upload(dst,r,source(key,r),sizes[r]))return fail();
                out.ram.h2d+=sizes[r];
            }
        }
        if(from_l2) {
            ++out.extra.hits;
            // Avoid wasting supplemental capacity on a permanent duplicate.
            if(m.slot<permanent)extra.forget(key);else if(admit && !verify)extra.touch(found);
        } else {
            ++out.extra.misses;
        }
        // An uncommitted verification row must never introduce its expert
        // into L2. A proven-use victim can be preserved before overwrite.
        if(!from_l2 && admit && !verify && m.slot>=permanent) {
            const int dst=extra.admit_useful(key,-1,fill_budget,&out.extra.evicted);
            if(dst>=0) {
                for(int r=0;r<3;++r) {
                    if(!d2d(extra.plane(dst,offsets[r],sizes[r]),primary(m.slot,r),sizes[r]))return fail();
                    out.extra.write_d2d+=sizes[r];
                }
                ++out.extra.fills;
            }
        }
        if(m.outgoing_key>=0)++out.ram.evictions;
        if(!direct && !from_l2) {
            if(!drain())return false; // before reusing the pinned bounce storage
            pending=false;
        }
    }
    // Even an all-L2 group has device copies, including on pageable backing.
    if(pending && !drain())return false;
    extra.totals.hits+=out.extra.hits;extra.totals.misses+=out.extra.misses;
    extra.totals.read_d2d+=out.extra.read_d2d;extra.totals.fills+=out.extra.fills;
    extra.totals.write_d2d+=out.extra.write_d2d;extra.totals.evicted+=out.extra.evicted;
    published=out;guard.ok=true;return true;
}
} // namespace strata::hy4_flash
