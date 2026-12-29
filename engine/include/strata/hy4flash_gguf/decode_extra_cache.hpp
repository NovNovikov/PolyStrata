#pragma once

#include "strata/hy4flash_gguf/resident_full_ram.hpp"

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
        for(std::size_t i=count;i>0;--i)free_.push_back(int(i-1));
        pitch_=pitch;bank_=static_cast<uint8_t*>(bank);
        return true;
    }
    void* bank() const { return bank_; }
    bool active() const { return bank_ && !loans_; }
    std::size_t capacity() const {return slots_.size();}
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
            if(i>=0 && i==protected_slot)i=slots_[i].prev;
            if(i<0)return -1;
            by_key_[slots_[i].key]=-1;unlink(i);
            if(evicted)++*evicted;
        }
        slots_[i].key=key;by_key_[key]=i;push_head(i);
        return i;
    }
    uint8_t* plane(int i,std::size_t offset,std::size_t bytes) const {
        if(!active() || i<0 || std::size_t(i)>=slots_.size() || offset>pitch_ || bytes>pitch_-offset)return nullptr;
        return bank_+std::size_t(i)*pitch_+offset;
    }
    // Loan only after supplying streams have completed. End only once all
    // prompt writers/readers have drained. A nested loan never restores L2
    // availability while another writer still owns the bank.
    void lend() {if(!loans_++){totals.reclaimed+=slots_.size()-free_.size();clear();}}
    void release() {if(loans_)--loans_;}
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
                               Upload upload,DeviceCopy d2d,Drain drain,DecodeExtraUploadStats& published) {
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
    const auto fail=[&]{(void)drain();return false;};
    DecodeExtraUploadStats out;
    bool pending=false;
    for(const auto& m:misses) {
        pending=true;
        const int key=base+m.expert;
        const int found=extra.find(key);
        // Protect the incoming L2 slot while preserving any primary victim.
        if(admit && m.outgoing_key>=0 && extra.find(m.outgoing_key)<0) {
            const int dst=extra.admit(m.outgoing_key,found,&out.extra.evicted);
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
            if(m.slot<permanent)extra.forget(key);else if(admit)extra.touch(found);
        } else {
            ++out.extra.misses;
        }
        if(!from_l2 && admit && m.slot>=permanent) {
            const int dst=extra.admit(key,-1,&out.extra.evicted);
            if(dst<0)return fail();
            for(int r=0;r<3;++r) {
                if(!d2d(extra.plane(dst,offsets[r],sizes[r]),primary(m.slot,r),sizes[r]))return fail();
                out.extra.write_d2d+=sizes[r];
            }
            ++out.extra.fills;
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
