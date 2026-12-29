#include "strata/hy4flash_gguf/decode_extra_cache.hpp"
#include "strata/hy4flash_gguf/window_cpu_policy.hpp"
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
    const auto submit=[&](int p,const std::vector<Miss>& plan,bool admit,DecodeExtraUploadStats& s,bool verify_round=false) {
        return decode_extra_upload_group(cache,supply,p,n,cap,keep,stride[p],size[p],plan,direct,admit,source,
            [&](int slot,int r){return dst(p,slot,r);},
            [&](void* dest,int r,const uint8_t* from,size_t bytes) {
                if(direct)return enqueue(dest,from,bytes);
                auto* stage=bounce.data()+offset(p,r);
                std::memcpy(stage,from,bytes);return enqueue(dest,stage,bytes);
            },[&](void* d,const void* from,size_t bytes){++local_copies;return enqueue(d,from,bytes);},drain,s,verify_round);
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
    for(int p=0;p<2;++p) {
        const int32_t ids[]={0};
        cache.begin_ordinary();
        require(cache.stage_ordinary_group(p,n,ids,1),"validated ordinary planner routes");
        load(p,0,0);
        cache.commit_ordinary(1);
        unsigned budget=1;
        require(cache.admit_useful(p*n,-1,budget,nullptr)<0,
                "planner plus miss upload counts exactly one committed use");
        cache.begin_ordinary();
        for(int i=0;i<32;++i)require(cache.stage_ordinary_group(p,n,ids,1),"provisional all-hit routes");
        cache.discard_ordinary();
        require(cache.admit_useful(p*n,-1,budget,nullptr)<0,"discarded ordinary routes do not train reuse");
        // Real ordinary slot planner calls stage_ordinary_group even for
        // all-hit groups; no transfer is necessary until eviction.
        for(int i=0;i<32;++i) {
            cache.begin_ordinary();
            require(cache.stage_ordinary_group(p,n,ids,1),"all-hit ordinary group");
            cache.commit_ordinary(1);
        }
    }
    load(0,1,0);require(cache.find(0)>=0 && s.extra.fills==1 && s.extra.write_d2d==20,"pool 0 victim saved");
    load(1,1,0);require(cache.find(4)>=0 && s.extra.fills==1 && s.extra.write_d2d==28,"pool 1 victim saved");
    load(0,0,0);require(s.extra.hits==1 && s.extra.misses==0 && s.ram.h2d==0 && s.extra.read_d2d==15 && cache.find(0)<0,"promoted old victim, no duplicate");
    load(1,0,2);require(s.extra.hits==1 && s.extra.read_d2d==21 && cache.find(4)>=0,"mixed pool overflow L2 hit");
    load(0,2,1,false);require(s.extra.misses==1 && s.extra.fills==0 && cache.find(2)<0,"rejected speculative miss never pollutes L2");
    load(0,2,1);require(s.extra.fills==0 && cache.find(2)<0,"one observed use is only probation");
    cache.note_use(2);
    require(submit(0,{{2,1}},true,s,true),"verify transfer with legacy primary admissions");
    require(s.extra.fills==0 && cache.find(2)<0,"speculative overflow cannot enter L2 even with history");
    load(0,2,1);require(s.extra.fills==1 && cache.find(2)>=0 && s.extra.evicted==0,"committed reused overflow can enter L2");
    load(0,2,2,false);require(s.extra.hits==1 && s.ram.h2d==0 && !s.extra.fills,"speculative staging hits without replacement");
    // Requests can change DFly width: fixed primary/overflow addresses, with
    // two queued pageable host uploads and each staging recycle fenced.
    cache.note_use(6);cache.note_use(7);
    require(submit(1,{{2,1},{3,2}},true,s),"multiple ordinary misses");
    verify(1,2,1);verify(1,3,2);
    require(s.ram.h2d==42 && s.extra.misses==2 && s.extra.fills==1 && s.extra.evicted==0,"bounded writes and truthful byte accounting");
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
        cache.note_use(7);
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
void test_future_readers() {
    std::array<uint8_t,2*pitch> bank{};
    DecodeExtraCache cache;
    require(cache.bind(bank.data(),bank.size(),pitch,8),"two-slot cache");
    unsigned budget=4;
    for(int key:{1,2,3}){cache.note_use(key);cache.note_use(key);}
    require(cache.admit_useful(1,-1,budget,nullptr)==0,"seed older slot");
    require(cache.admit_useful(2,-1,budget,nullptr)==1,"seed newer slot");
    const std::vector<Miss> later{{1,1},{2,2}};
    {
        const DecodeExtraClaims all_phases(cache,0,later);
        require(cache.admit_useful(3,-1,budget,nullptr)<0 && budget==2,"cannot write over a later phase's read");
        {
            const DecodeExtraClaims current_phase(cache,0,later);
            require(cache.admit_useful(3,-1,budget,nullptr)<0,"nested claims still protected");
        }
        require(cache.admit_useful(3,-1,budget,nullptr)<0,"inner completion does not release outer reads");
    }
    cache.advance(100);
    require(cache.admit_useful(3,-1,budget,nullptr)<0,"expired proof of reuse does not admit");
    cache.note_use(3);
    require(cache.admit_useful(3,-1,budget,nullptr)==0 && cache.find(1)<0 && cache.find(2)==1,
            "release after last phase permits the least-recent valid victim");
}

// The production async selector passes this exact source mask into plan_slots,
// then transfer_full_ram uses the same upload/claim routine below. Reproduce
// the review's eight primary, four RAM, four L2 route group, including an
// admission victim that would otherwise evict a later L2 reader.
void test_ordinary_sources(bool direct) {
    constexpr int experts=32,slots=16,bytes=12;
    const std::size_t widths[3]={4,4,4};
    std::array<std::array<uint8_t,bytes>,experts> host{};
    std::array<std::array<uint8_t,bytes>,slots> primary{};
    std::array<uint8_t,4*bytes> bank{};
    DecodeExtraCache cache;
    require(cache.bind(bank.data(),bank.size(),bytes,experts),"ordinary L2 bound");
    for(int key=0;key<experts;++key)for(int b=0;b<bytes;++b)host[key][b]=uint8_t(key*7+b);
    for(int j=0;j<slots;++j)primary[j]=host[j<8?j:16+j-8];
    for(int key=12;key<16;++key) {
        const int slot=cache.admit(key);
        std::memcpy(cache.plane(slot,0,bytes),host[key].data(),bytes);
    }
    for(int j=0;j<8;++j){cache.note_use(16+j);cache.note_use(16+j);}
    int32_t ids[16];for(int j=0;j<16;++j)ids[j]=j;
    const auto classify=[&]{return OrdinarySupplierSources::classify(ids,16,experts,
        [](int id){return id<8;},[&](int id){return cache.find(id)>=0;});};
    const auto source=classify();
    require(source.missing==8 && source.l2_count==4 && source.ram_count==4,"exact ordinary source counts");
    int owner[32],distinct[16];
    for(int j=0;j<32;++j){owner[j]=j%16;if(j<16)distinct[j]=j;}
    const auto window_check=[&](uint32_t expected,bool active) {
        for(bool cold:{false,true})for(bool width:{false,true})for(int cap:{1,4}) {
            std::array<WindowCpuCandidate,32> candidates{};
            std::array<int,33> rows{};
            int l2=0;
            const int count=window_ram_candidates(candidates,distinct,16,owner,32,16,
                [](int i){return i<8;},[&](int i){return active && cache.find(i)>=0;},
                [](int){return uint16_t(0);},l2);
            const int room[2]={cap,cap};
            const int legal=window_cpu_fitting_prefix(candidates,count,8,room,cold,rows);
            WindowWidthFit fit;
            const int n=width?(active?fit.choose_supplier(8,l2,legal,legal,rows,1,1,true,0):
                                          fit.choose(8,legal,legal,rows,0)):legal;
            uint32_t mask=0;
            for(int j=0;j<n;++j) {
                require(candidates[j].rows==3 && candidates[j].row_count==2,"both repeated expert rows share one CPU job");
                mask|=1u<<candidates[j].owner;
            }
            require((mask&~expected)==0 && n==cap && rows[n]==2*cap && l2==(active?4:0),
                    "all window policies keep L2 off CPU and respect both explicit row caps");
        }
    };
    window_check(0x0f00u,true);
    const int cap=source.capacity(4,0);
    const int ratio=std::min(cap,source.missing-int(source.missing*.5));
    const auto mask=source.cpu_mask(ratio,16,true,[](int){return uint16_t(0);});
    require(mask==0x0f00 && source.cpu_mask(cap,16,false,[](int){return uint16_t(0);})==mask,
            "ordinary mixed layer keeps all L2 hits, four CPU RAM routes");
    require(source.capacity(4,6)==2 && source.capacity(0,0)==0,"cache-first and explicit cap remain legal");
    std::vector<Miss> plan;
    for(int j=8;j<16;++j)if(!(mask&(1u<<j)))plan.push_back({j,8+int(plan.size()),16+int(plan.size())});
    FullRamSupplyState supply;
    DecodeExtraUploadStats stats;
    cache.begin_ordinary();
    require(cache.stage_ordinary_group(0,experts,ids,16),"committed ordinary planner");
    int uploads=0,copies=0;
    const auto submit=[&](const std::vector<Miss>& jobs) {
        return decode_extra_upload_group(cache,supply,0,experts,slots,slots,widths,widths,jobs,direct,true,
            [&](int key,int r){return host[key].data()+4*r;},
            [&](int slot,int r){return primary[slot].data()+4*r;},
            [&](void* dst,int,const uint8_t* src,size_t n){++uploads;std::memcpy(dst,src,n);return true;},
            [&](void* dst,const void* src,size_t n){++copies;std::memcpy(dst,src,n);return true;},
            []{return true;},stats);
    };
    require(submit(plan) && stats.ram.h2d==0 && stats.extra.hits==4 && stats.extra.read_d2d==4*bytes && uploads==0,
            "actual ordinary full-RAM overlay serves four D2D jobs, zero H2D jobs");
    for(const auto& miss:plan)require(primary[miss.slot]==host[miss.expert],"exact ordinary expert payload");
    for(int j=0;j<8;++j)require(primary[j]==host[j],"primary hits unchanged");
    cache.commit_ordinary(1);
    require(copies>=12,"all three L2 planes read");
    cache.lend();
    window_check(0xf000u,false);
    const auto loan=classify();
    require(loan.missing==8 && loan.ram_count==8 && loan.l2_count==0 &&
            loan.cpu_mask(4,16,true,[](int){return uint16_t(0);})==0xf000,"loan fallback old last-rank CPU order");
    cache.release();
    require(classify().l2_count==0,"reclaimed bank must cold-miss, not serve stale hits");
    plan.clear();for(int j=8;j<12;++j)plan.push_back({j,j,16+j-8});
    require(submit(plan) && stats.ram.h2d==4*bytes && stats.extra.hits==0,
            "actual ordinary cold L2 fallback uploads from immutable RAM");
    for(const auto& miss:plan)require(primary[miss.slot]==host[miss.expert],"cold fallback bytes exact");
}

}
int main() {
    for(bool direct:{false,true})for(bool clean_drain:{false,true})test(direct,clean_drain);
    test_future_readers();
    for(bool direct:{false,true})test_ordinary_sources(direct);
    std::puts("decode extra cache byte/loan oracle passed (4 copy/failure variants)");
}
