#include "strata/hy4flash_gguf/decode_extra_cache.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::hy4_flash;
namespace {
void require(bool ok,const char* why) {
    if(!ok){std::fprintf(stderr,"%s\n",why);std::exit(1);}
}
struct Miss { int expert,slot,outgoing_key=-1; };
constexpr int np=2,n=4,cap=3,keep=1;
constexpr size_t pitch=28;
constexpr size_t stride[np][3]={{8,8,4},{8,12,8}};
constexpr size_t size[np][3]={{5,7,3},{6,11,4}};
using Slot=std::array<uint8_t,pitch>;
using Pool=std::array<Slot,cap>;
constexpr size_t offset(int p,int r) {
    return r==0?0:r==1?stride[p][0]:stride[p][0]+stride[p][1];
}
uint8_t expected(int key,int r,size_t j) {
    return uint8_t(1+(key*29+r*7+j)%251);
}

void test(bool direct,bool clean_failed_drain) {
    std::array<Slot,np*n> host{};
    for(int p=0;p<np;++p)for(int e=0;e<n;++e)for(int r=0;r<3;++r)
        for(size_t j=0;j<size[p][r];++j) host[p*n+e][offset(p,r)+j]=expected(p*n+e,r,j);
    const auto frozen=host;
    // Canary surrounds the entire loan, including the unusable tail.
    std::array<uint8_t,3*pitch+5> bank;
    bank.fill(0x7d);
    DecodeExtraCache cache;
    require(cache.bind(bank.data()+1,3*pitch+2,pitch,np*n),"same physical bank");
    require(cache.capacity()==3 && cache.bytes()==3*pitch,"bounded mixed-quant layout");
    require(!cache.plane(0,pitch,1) && !cache.plane(3,0,1),"out-of-bounds slots rejected");
    FullRamSupplyState supply;
    std::array<Pool,np> primary{};
    std::array<int,np> owners{-1,-1};
    const auto source=[&](int key,int r){return host[key].data()+offset(key/n,r);};
    struct Pending { uint8_t* d;const uint8_t* s;size_t bytes; };
    std::vector<Pending> pending;
    int calls=0,fault=-1,drains=0,local_copies=0;
    Slot bounce{};
    const auto enqueue=[&](void* d,const void* s,size_t bytes) {
        if(++calls==fault)return false;
        require(d && s && bytes,"nonempty in-range transfer");
        pending.push_back({static_cast<uint8_t*>(d),static_cast<const uint8_t*>(s),bytes});return true;
    };
    const auto drain=[&] {
        ++drains;
        for(auto p:pending)std::memcpy(p.d,p.s,p.bytes);
        pending.clear();return fault<0 || clean_failed_drain;
    };
    const auto dst=[&](int p,int slot,int r){return primary[p][slot].data()+offset(p,r);};
    const auto submit=[&](int p,const std::vector<Miss>& plan,bool admit,DecodeExtraUploadStats& s) {
        return decode_extra_upload_group(cache,supply,p,n,cap,keep,stride[p],size[p],plan,direct,admit,source,
            [&](int slot,int r){return dst(p,slot,r);},
            [&](void* dest,int r,const uint8_t* from,size_t bytes) {
                if(direct)return enqueue(dest,from,bytes);
                auto* stage=bounce.data()+offset(p,r);
                std::memcpy(stage,from,bytes);return enqueue(dest,stage,bytes);
            },[&](void* d,const void* from,size_t bytes){++local_copies;return enqueue(d,from,bytes);},drain,s);
    };
    const auto verify=[&](int p,int e,int slot) {
        for(int r=0;r<3;++r)for(size_t j=0;j<size[p][r];++j)
            require(dst(p,slot,r)[j]==expected(p*n+e,r,j),"supplier consumed mismatched expert bytes");
        require(host==frozen,"authoritative host stays immutable");
        require(bank.front()==0x7d && bank.back()==0x7d && bank[1+3*pitch]==0x7d,"guard and bank tail remain intact");
    };
    DecodeExtraUploadStats s;
    const auto load=[&](int p,int e,int slot,bool admit=true) {
        int old=slot<keep?owners[p]:-1;
        require(submit(p,{{e,slot,old}},admit,s),"native overlay transaction");
        if(slot<keep)owners[p]=p*n+e;
        verify(p,e,slot);
    };
    // Two physical pool layouts and the exact native ownership rules.
    load(0,0,0);load(1,0,0);
    load(0,1,0);require(cache.find(0)>=0 && s.extra.fills==1 && s.extra.write_d2d==20,"pool 0 victim saved");
    load(1,1,0);require(cache.find(4)>=0 && s.extra.fills==1 && s.extra.write_d2d==28,"pool 1 victim saved");
    load(0,0,0);require(s.extra.hits==1 && s.extra.misses==0 && s.ram.h2d==0 && s.extra.read_d2d==15 && cache.find(0)<0,"promoted old victim, no duplicate");
    load(1,0,2);require(s.extra.hits==1 && s.extra.read_d2d==21 && cache.find(4)>=0,"mixed pool overflow L2 hit");
    load(0,2,1,false);require(s.extra.misses==1 && s.extra.fills==0 && cache.find(2)<0,"rejected speculative miss never pollutes L2");
    load(0,2,1);require(s.extra.fills==1 && cache.find(2)>=0 && s.extra.evicted==0,"ordinary overflow consumes the final free slot");
    load(0,2,2,false);require(s.extra.hits==1 && s.ram.h2d==0 && !s.extra.fills,"speculative staging hits without replacement");
    // Requests can change DFly width: fixed primary/overflow addresses, with
    // two queued pageable host uploads and each staging recycle fenced.
    require(submit(1,{{2,1},{3,2}},true,s),"multiple window misses");
    verify(1,2,1);verify(1,3,2);
    require(s.ram.h2d==42 && s.extra.misses==2 && s.extra.fills==2 && s.extra.evicted==2,"truthful byte accounting");
    const auto writes=cache.totals.write_d2d;
    require(writes>0 && cache.totals.hits==3 && cache.totals.reclaimed==0,"warm supplemental cache");
    for(bool full:{false,true}) {
        cache.lend();
        require(!cache.active() && cache.find(2)<0,"loan invalidates keys before writes");
        if(full)cache.lend();
        std::fill_n(bank.data()+1,full?3*pitch:pitch+2,uint8_t(0xEE));
        if(full){cache.release();require(!cache.active(),"nested loan remains exclusive");}
        cache.release();
        require(cache.active(),"observably unchanged bank address after the barrier");
        load(1,3,1);
        require(s.extra.misses==1 && s.extra.hits==0 && !s.extra.read_d2d && s.ram.h2d==21,"returned ring never hits overwritten data");
    }
    require(cache.totals.reclaimed==4,"full and short loan invalidation counted");
    // A transfer can fail after submitting a victim's first plane. Do not
    // publish any byte stats or reuse the already-mutated host owner map.
    const auto before=cache.totals.fills;const auto before_drains=drains;
    fault=calls+2;
    require(!submit(0,{{2,0,owners[0]}},true,s),"partial failure used production guard");
    require(!supply.usable() && cache.totals.fills==before && !s.ram.h2d && drains==before_drains+1,"poison and bounded failure drain");
    const auto blocked_calls=calls;
    require(!submit(1,{{0,1}},false,s) && calls==blocked_calls,"cannot reuse after poisoned request");
    require(local_copies>0,"D2D branch exercised");
}
}
int main() {
    for(bool direct:{false,true})for(bool clean_drain:{false,true})test(direct,clean_drain);
    std::puts("decode extra cache byte/loan oracle passed (4 copy/failure variants)");
}
