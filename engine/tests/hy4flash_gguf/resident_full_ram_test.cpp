#include "strata/hy4flash_gguf/resident_full_ram.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
using namespace strata::hy4_flash;
namespace {
void require(bool ok,const char* why){if(!ok){std::fprintf(stderr,"%s\n",why);std::exit(1);}}
struct Miss {int expert,slot,outgoing_key;};
constexpr int n=4,cap=2;
constexpr size_t sizes[3]={5,7,3},strides[3]={8,8,4},slot_bytes=20;
constexpr size_t offs[3]={0,8,16};
uint8_t expected(int key,int r,size_t j){return uint8_t(1+(key*29+r*7+j)%251);}
}
int main(){
    FullRamLayout layout;
    require(full_ram_layout({0,-1,1},n,{slot_bytes,32},layout),"build full all-expert layout");
    require(layout.bytes==n*(slot_bytes+32) && layout.experts==2*n,"exact host allocation includes initial GPU hits");
    require(layout.offsets[0]==0 && layout.offsets[3]==3*slot_bytes && layout.offsets[4]==FullRamLayout::absent &&
        layout.offsets[8]==n*slot_bytes && layout.offsets[11]==n*slot_bytes+3*32,"nonoverlapping block/key offsets");
    FullRamLayout reject;
    require(!full_ram_layout({0},n,{SIZE_MAX},reject),"overflow rejected");
    require(!full_ram_layout({1},n,{slot_bytes},reject),"invalid pool rejected");
    require(!full_ram_layout({0},n,{0},reject),"zero plane rejected");
    std::vector<uint8_t> host(layout.bytes,0xa9);
    // Synthetic two-shard positional file, read once per weight payload.
    std::vector<uint8_t> file;std::vector<int> reads;
    auto ptr=[&](size_t key,int r)->uint8_t* {
        return key<layout.offsets.size()&&layout.offsets[key]!=FullRamLayout::absent?host.data()+layout.offsets[key]+offs[r]:nullptr;
    };
    for(int layer:{0,2})for(int r=0;r<3;++r){
        const size_t start=file.size();
        for(int e=0;e<n;++e)for(size_t j=0;j<sizes[r];++j)file.push_back(expected(layer*n+e,r,j));
        reads.resize(file.size());
        // Two workers directly fill disjoint owning slots, simulation crosses a shard boundary.
        auto load=[&](int lo,int hi){return full_ram_read_plane(lo,hi,sizes[r],strides[r],start,
            [&](int e){return ptr(layer*n+e,r);},[&](uint64_t from,void* dst,size_t count){
                if(from+count>file.size())return false;
                auto* out=static_cast<uint8_t*>(dst);
                for(size_t j=0;j<count;++j){out[j]=file[from+j];++reads[from+j];}return true;
            });};
        bool a=false,b=false;std::thread t([&]{a=load(0,2);});b=load(2,n);t.join();
        require(a&&b,"actual startup reader fills final host slots");
    }
    require(std::all_of(reads.begin(),reads.end(),[](int c){return c==1;}),"every payload byte read exactly once");
    for(int layer:{0,2})for(int e=0;e<n;++e)for(int r=0;r<3;++r){
        const auto* p=ptr(layer*n+e,r);
        for(size_t j=0;j<sizes[r];++j)require(p[j]==expected(layer*n+e,r,j),"host payload exact");
        for(size_t j=sizes[r];j<strides[r];++j)require(p[j]==0,"padding normalized");
    }
    const auto frozen=host;const auto offsets=layout.offsets;
    const auto source=[&](size_t key,int role)->const uint8_t*{return ptr(key,role);};
    for(bool direct:{true,false}){
        std::array<std::array<uint8_t,slot_bytes>,cap> gpu{},reference{};
        std::array<int,cap> map{-1,-1};
        std::atomic<bool> stop=false,corrupt=false;
        std::thread reader([&]{while(!stop.load())if(host!=frozen)corrupt=true;});
        FullRamSupplyState supply;
        uint64_t h2d=0,evicted=0;int syncs=0;
        for(int i=0;i<32;++i){
            const int layer=(i/3)%2?2:0,e=i%n,slot=i%cap,key=layer*n+e;
            const std::vector<Miss> group{{e,slot,map[slot]}};
            FullRamUploadStats st;
            auto upload=[&](int at,int r,const uint8_t* data,size_t count){std::copy_n(data,count,gpu[at].data()+offs[r]);return true;};
            require(full_ram_upload_group(supply,layer,n,cap,sizes,group,direct,source,upload,[&]{++syncs;return true;},st),"production H2D-only transaction");
            for(int r=0;r<3;++r)std::copy_n(ptr(key,r),sizes[r],reference[slot].data()+offs[r]);
            require(gpu==reference,"GPU bytes equal reference after repeated eviction across layers");
            evicted+=map[slot]>=0;map[slot]=key;h2d+=st.h2d;
            require(st.h2d==sizes[0]+sizes[1]+sizes[2] && st.evictions==(i>=cap),"completed transfer accounting");
        }
        stop=true;reader.join();require(!corrupt&&host==frozen&&layout.offsets==offsets,"concurrent read and immutable host ownership");
        require(h2d==32*(sizes[0]+sizes[1]+sizes[2]) && evicted==30 && syncs==32,"A/B transfer accounting without victim D2H");
        FullRamUploadStats st;int enqueued=0,drained=0;
        const std::vector<Miss> failure{{1,0,map[0]},{2,1,map[1]}};
        // Real plan_slots publishes its host owner map before the DMA.
        // Simulate that same ordering: plane 0 writes the replacement, plane
        // 1 fails, drain succeeds. A worker that looked up map[0] next would
        // claim a hit on mixed bytes. Sticky production supply admission
        // must forbid even a subsequent otherwise-valid group.
        map[0]=1;map[1]=2;
        bool ok=full_ram_upload_group(supply,0,n,cap,sizes,failure,direct,source,
            [&](int at,int r,const uint8_t* src,size_t count){
                if(++enqueued==2)return false;std::copy_n(src,count,gpu[at].data()+offs[r]);return true;
            },[&]{++drained;return true;},st);
        require(!ok && drained==1 && !st.h2d && !supply.usable() && host==frozen,"partial enqueue poisons prepublished map even with clean drain");
        enqueued=0;
        ok=full_ram_upload_group(supply,0,n,cap,sizes,failure,direct,source,
            [&](int,int,const uint8_t*,size_t){++enqueued;return true;},[]{return true;},st);
        require(!ok&&!enqueued&&!supply.usable(),"second request cannot hit/transfer through poisoned planner state");
        // A failed index upload or arena/group event is just as fatal as
        // a partial weight transfer once plan_slots published the map.
        // Confirmed drain allows memory reclamation, but cannot undo the
        // publication, while failed drains must retain all source storage.
        for(bool clean:{true,false}) {
            FullRamSupplyState fence_failure;
            std::atomic<bool> retain_sources{false};
            int waits=0;
            require(!fence_failure.check_fence(false,retain_sources,[&]{++waits;return clean;}),
                "failed index/event fence rejected");
            require(waits==1&&!fence_failure.usable()&&retain_sources.load()==!clean,
                "poison distinct from unconfirmed DMA retention");
            enqueued=0;
            ok=full_ram_upload_group(fence_failure,0,n,cap,sizes,failure,direct,source,
                [&](int,int,const uint8_t*,size_t){++enqueued;return true;},[]{return true;},st);
            require(!ok&&!enqueued,"fence failure cannot leak a subsequent fetch");
        }
        {
            FullRamSupplyState prefill_failure;std::atomic<bool> retain_sources{false};
            require(!prefill_failure.check_drain(false,retain_sources)&&retain_sources.load()&&
                 !prefill_failure.usable(),"short/long prefill unconfirmed drain retains source");
            require(prefill_failure.check_drain(true,retain_sources)&&retain_sources.load()&&
                !prefill_failure.usable(),"destructor later drain does not clear poison/retention");
        }
        FullRamSupplyState completion_failure;
        ok=full_ram_upload_group(completion_failure,0,n,cap,sizes,failure,direct,source,
            [](int,int,const uint8_t*,size_t){return true;},[]{return false;},st);
        require(!ok&&!st.h2d&&!completion_failure.usable()&&host==frozen,"failed completion never publishes");
        FullRamSupplyState invalid;enqueued=0;
        ok=full_ram_upload_group(invalid,1,n,cap,sizes,failure,direct,source,
            [&](int,int,const uint8_t*,size_t){++enqueued;return true;},[]{return true;},st);
        require(!ok&&!enqueued&&!invalid.usable(),"invalid absent block rejected before first DMA");
    }
    std::puts("Hy4 immutable full-RAM startup, exact H2D-only cache transaction, concurrent reads, repeated eviction and failure PASS");
}
