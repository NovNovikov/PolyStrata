// CPU memory oracle for the production DiskCheckpoints adapter. No model or GPU;
// the test links the same conversation_cache.cpp and uses host buffers in place of device memory.
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/prefill_checkpoint.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/swa_coverage.hpp"
#include "strata/core/conversation_memory.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <chrono>
using namespace strata::hy4_flash;
namespace {
IndexerCache* fake_idx=nullptr;
int reset_count=0;
bool fail_sync=false;
int sync_count=0;
void require(bool b,const char* why) { if(!b)throw std::runtime_error(why); }
}
extern "C" cudaError_t cudaMemcpy(void* dst,const void* src,size_t n,cudaMemcpyKind) {
    std::memcpy(dst,src,n); return cudaSuccess;
}
extern "C" cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) { ++sync_count;return fail_sync?cudaErrorUnknown:cudaSuccess; }
extern "C" cudaError_t cudaGetDevice(int* d) { *d=0; return cudaSuccess; }
extern "C" cudaError_t cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t cudaGetLastError() { return cudaSuccess; }
extern "C" const char* cudaGetErrorString(cudaError_t) { return "test cuda error"; }
namespace strata::core { std::optional<uint64_t> available_host_bytes(){return 8ull<<30;} }
namespace strata::hy4_flash {
KvCache::~KvCache()=default;
IndexerCache::~IndexerCache()=default;
DenseResidency::~DenseResidency()=default;
IndexerCache* forward_indexer(DenseResidency&) { return fake_idx; }
bool forward_checkpoint_indexer(DenseResidency&,const Geometry&,KvCache&,std::string&) { return true; }
bool indexer_cache_rewind(IndexerCache& c,int n) {
    if(n>c.valid_pos)return false;
    c.valid_pos=n;c.n_pool=n/c.kpool;c.carry=n%c.kpool;
    const int pair[]={c.carry,c.n_pool};std::memcpy(c.counters,pair,sizeof(pair));return true;
}
bool kv_cache_reset(KvCache& c,void*) {
    c.len=0;c.rb_base=-1;c.rb_count=0;
    for(int b=0;b<c.n_blocks;++b)if(c.block_is_ring(b))
        std::fill_n(c.ring_kv_pos[b],c.capacity_of(b),KvCache::kInvalidPos);
    return true;
}
int Mtp::position() const {throw std::runtime_error("unexpected MTP in CPU oracle");}
KvCache& Mtp::kv_cache(){throw std::runtime_error("unexpected MTP in CPU oracle");}
IndexerCache& Mtp::indexer_cache(){throw std::runtime_error("unexpected MTP in CPU oracle");}
void Mtp::forget_speculation(){throw std::runtime_error("unexpected MTP in CPU oracle");}
bool kv_cache_swa_truncate(KvCache& c,int n,void*) {
    for(int b=0;b<c.n_blocks;++b)if(c.block_is_ring(b))
        for(int i=0;i<c.capacity_of(b);++i) if(c.ring_kv_pos[b][i]>=n)c.ring_kv_pos[b][i]=KvCache::kInvalidPos;
    return true;
}
DflyResetResult dfly_abort_reset(DenseResidency&,KvCache& k,std::string&) {
    ++reset_count; k.len=0; fake_idx->valid_pos=0; fake_idx->carry=0; fake_idx->n_pool=0;
    return DflyResetResult::clean;
}
}

namespace {
struct OnePassOracle {
    static constexpr int kCap = 528, kWindow = 512, kMax = 262144, kPool = 4;
    KvCache kv;
    IndexerCache idx;
    Geometry g;
    DenseResidency dense;
    ForwardOptions fo;
    ServeState s;
    std::array<std::vector<uint8_t>,4> lat, pe;
    std::array<std::vector<int32_t>,4> tags;
    std::vector<uint8_t> stage_lat, stage_pe;
    std::vector<int32_t> stage_pos;
    std::vector<float> pools;
    std::array<int,2> counters{};
    std::string dir, model, empty, draft;
    std::size_t lat_row = 0, pe_row = 0;

    OnePassOracle(const std::filesystem::path& base, const std::string& model_path, bool dfly)
        : dir(base.string()), model(model_path), draft(dfly ? model_path : "") {
        kv.n_blocks=4; kv.kv_lora=32; kv.n_rot=2; kv.max_tokens=kMax; kv.swa_window=kWindow;
        kv.format=kKvQ8; kv.block_cap={kMax,kCap,kMax,kCap}; kv.is_ring={0,1,0,1};
        lat_row=kv_cache_lat_row_bytes(kv.kv_lora,kv.format);
        pe_row=kv_cache_pe_row_bytes(kv.n_rot,kv.format);
        for (int b=0;b<kv.n_blocks;++b) {
            lat[b].resize(kv.capacity_of(b)*lat_row);
            pe[b].resize(kv.capacity_of(b)*pe_row);
            if (kv.block_is_ring(b)) tags[b].resize(kCap,KvCache::kInvalidPos);
            kv.kv_cmpr.push_back(lat[b].data()); kv.k_pe.push_back(pe[b].data());
            kv.ring_kv_pos.push_back(tags[b].data());
        }
        idx.key_dim=2;idx.kpool=kPool;idx.max_pool=kMax/kPool;idx.n_layers=1;
        pools.resize(kMax/kPool*2);idx.pooled={pools.data()};idx.counters=counters.data();
        g.idx_key_dim=2;g.idx_kpool=kPool;fo.cache=&kv;fo.dense=&dense;
        s.g=&g;s.cache=&kv;s.fo=&fo;s.gguf=&model;s.pack=&empty;s.max_context=kMax;
        s.dfly_model=dfly ? &draft : nullptr;
        s.checkpoint_model_identity=checkpoint_models_fingerprint(model,draft,empty);
        s.checkpoint_dir=dir;s.checkpoint_identity=dfly ? "one-pass with draft" : "one-pass without draft";
        s.checkpoint_mib=96;s.checkpoint_count=5;
        fake_idx=&idx;
    }

    static uint8_t expected(int p,int b,std::size_t j) {
        return uint8_t((uint64_t(p)*29 + b*71 + j)%251);
    }
    void fill(uint8_t* a,uint8_t* r,int p,int b) {
        for (size_t j=0;j<lat_row;++j) a[j]=expected(p,b,j);
        for (size_t j=0;j<pe_row;++j) r[j]=expected(p,b,j+lat_row);
    }
    void row(int p,int b,int slot) { fill(lat[b].data()+slot*lat_row,pe[b].data()+slot*pe_row,p,b); }
    void set_position(int n) {kv.len=idx.valid_pos=n;idx.carry=n%kPool;idx.n_pool=n/kPool;counters={idx.carry,idx.n_pool};}
    void cold() {
        for(int b=0;b<kv.n_blocks;++b) {
            std::fill(lat[b].begin(),lat[b].end(),0xfb);
            std::fill(pe[b].begin(),pe[b].end(),0xfb);
            std::fill(tags[b].begin(),tags[b].end(),KvCache::kInvalidPos);
        }
        std::fill(pools.begin(),pools.end(),-1.f);
        set_position(0);
    }
    void initial(int n) {
        for(int b=0;b<kv.n_blocks;++b) {
            if(kv.block_is_ring(b)) {
                std::fill(tags[b].begin(),tags[b].end(),KvCache::kInvalidPos);
                for(int p=std::max(0,n-kCap);p<n;++p) { row(p,b,p%kCap);tags[b][p%kCap]=p; }
            } else for(int p=0;p<n;++p) row(p,b,p);
        }
        for(int i=0;i<n/kPool*2;++i)pools[i]=i+123.f;
        set_position(n);
    }
    void tile(int b,int base,int nt,PrefillCheckpointCapture& capture) {
        if (!kv.block_is_ring(b)) {
            for(int p=base;p<base+nt;++p) row(p,b,p);
            return;
        }
        const bool staged=nt>KvCache::kSwaVerifyMargin;
        const int prev=std::min(base,kWindow-1);
        if (staged) {
            stage_lat.resize((prev+nt)*lat_row);stage_pe.resize((prev+nt)*pe_row);stage_pos.resize(prev+nt);
            for (int i=0;i<prev;++i) {
                const int slot=(base-prev+i)%kCap;
                std::memcpy(stage_lat.data()+i*lat_row,lat[b].data()+slot*lat_row,lat_row);
                std::memcpy(stage_pe.data()+i*pe_row,pe[b].data()+slot*pe_row,pe_row);
                stage_pos[i]=tags[b][slot];
            }
            for (int i=0;i<nt;++i) {
                fill(stage_lat.data()+(prev+i)*lat_row,stage_pe.data()+(prev+i)*pe_row,base+i,b);
                stage_pos[prev+i]=base+i;
            }
            kv.stage_lat=stage_lat.data();kv.stage_pe=stage_pe.data();kv.stage_pos=stage_pos.data();
        } else {
            for (int p=base;p<base+nt;++p) {row(p,b,p%kCap);tags[b][p%kCap]=p;}
        }
        require(capture.capture(kv,b,base,nt,staged,[]{return true;},[](void* dst,const void* src,size_t len) {
            std::memcpy(dst,src,len);return true;
        }),"capture tile transfer");
        if(staged) for(int i=std::max(0,prev+nt-kCap);i<prev+nt;++i) {
            const int slot=(base-prev+i)%kCap;
            std::memcpy(lat[b].data()+slot*lat_row,stage_lat.data()+i*lat_row,lat_row);
            std::memcpy(pe[b].data()+slot*pe_row,stage_pe.data()+i*pe_row,pe_row);
            tags[b][slot]=stage_pos[i];
        }
    }
    void pass(int begin,int end,PrefillCheckpointCapture& capture) {
        // Production layer order, fixed 2048 compute tile, variable outer span.
        for(int b=0;b<kv.n_blocks;++b)
            for(int base=begin;base<end;base+=2048)
                tile(b,base,std::min(2048,end-base),capture);
        for(int i=begin/kPool*2;i<end/kPool*2;++i)pools[i]=i+123.f;
        set_position(end);
    }
    void check(int n) {
        require(kv.len==n && idx.valid_pos==n && idx.n_pool==n/kPool && idx.carry==0,"restored aligned cursor");
        for(int b=0;b<kv.n_blocks;++b) {
            const bool ring=kv.block_is_ring(b);
            for(int p=ring ? std::max(0,n-kCap) : 0;p<n;++p) {
                const int slot=ring ? p%kCap : p;
                if(ring)require(tags[b][slot]==p,"exact physical SWA tag");
                for(std::size_t j=0;j<lat_row;++j)require(lat[b][slot*lat_row+j]==expected(p,b,j),"exact packed latent bytes");
                for(std::size_t j=0;j<pe_row;++j)require(pe[b][slot*pe_row+j]==expected(p,b,j+lat_row),"exact rotary bytes");
            }
        }
        for(int i=0;i<n/kPool*2;++i)require(pools[i]==i+123.f,"exact completed indexer groups");
    }
};

void one_pass_case(const std::filesystem::path& root, const std::string& model, bool dfly,
                   int prior, int n, const std::vector<int>& marks, int expect_legacy_heavy) {
    std::vector<int32_t> ids(n);
    for(int i=0;i<n;++i)ids[i]=i+123;
    OnePassOracle o(root,model,dfly);
    bool keep=true;
    {
        DiskCheckpoints disk(o.s);
        require(disk.enabled(),"enable one-pass disk cache");
        o.initial(prior);
        int passes=0,heavy=0,old_heavy=0;
        for(int old_done=prior;old_done<n;) {
            int end=std::min(n,old_done+16384);
            for(int mark:marks)if(old_done<mark && mark<end)end=mark;
            old_heavy+=end-old_done>512; old_done=end;
        }
        for(int done=prior;done<n;) {
            PrefillCheckpointCapture c;
            const int natural=std::min(n,done+16384);
            const int end=disk.plan_prefill(o.s,ids,done,natural,marks,c);
            require(end==natural,"semantic mark did not cut normal traversal");
            o.pass(done,end,c);
            disk.save_prefill(o.s,ids,end,marks,c,[&]{return keep;});
            ++passes; heavy+=end-done>512; done=end;
        }
        require(passes==(n-prior+16383)/16384,"ordinary traversal count");
        if(expect_legacy_heavy)require(old_heavy==expect_legacy_heavy && heavy==1,"whole-bank pass count regression");
        PrefillCheckpointCapture duplicates;
        require(disk.plan_prefill(o.s,ids,prior,std::min(n,prior+16384),marks,duplicates)==std::min(n,prior+16384) &&
                !duplicates.active(),"already saved marks do not allocate or cut a pass");
    }
    // Restart and diverge just after each mark, independently. Complete ring
    // bytes and pooled rows must match a forward stopped exactly at that mark.
    DiskCheckpoints disk(o.s);
    for(int m:marks) {
        auto edited=ids;edited[m]=-1;
        o.cold();
        require(disk.restore(o.s,edited,0,[]{return true;})==m,"exact deepest semantic match at restart/edit");
        o.check(m);
    }
    std::printf("one-pass oracle: prior=%d N=%d draft_identity=%d marks=%zu legacy_weight_sweeps=%d\n",
                prior,n,int(dfly),marks.size(),expect_legacy_heavy);
}

void cancelled_capture(const std::filesystem::path& root,const std::string& model) {
    OnePassOracle o(root,model,false);
    std::vector<int32_t> ids(13013,1);
    const std::vector<int> marks{13012,11932,8332};
    DiskCheckpoints disk(o.s);
    PrefillCheckpointCapture c;
    require(disk.plan_prefill(o.s,ids,0,int(ids.size()),marks,c)==int(ids.size()),"cancel oracle plan");
    o.pass(0,int(ids.size()),c);
    disk.save_prefill(o.s,ids,int(ids.size()),marks,c,[]{return false;});
    o.cold();
    require(disk.restore(o.s,ids,0,[]{return true;})==0,"cancel before publish leaves no snapshot");

    require(!c.prepare(o.kv,marks,512),"partial arena must reject before allocation");
    require(!c.active() && c.bytes()==0,"failed arena remains empty");
    // The operator's split A/B route must stop at the earliest mark even
    // though semantic marks are passed in priority order, not time order.
#ifdef _WIN32
    _putenv_s("STRATA_HY4_FLASH_CHECKPOINT_SPLIT","1");
#else
    setenv("STRATA_HY4_FLASH_CHECKPOINT_SPLIT","1",1);
#endif
    require(disk.plan_prefill(o.s,ids,0,int(ids.size()),marks,c)==8332 && !c.active(),
            "explicit exact split route");
#ifdef _WIN32
    _putenv_s("STRATA_HY4_FLASH_CHECKPOINT_SPLIT","");
#else
    unsetenv("STRATA_HY4_FLASH_CHECKPOINT_SPLIT");
#endif
    require(c.prepare(o.kv,{520}),"short-ring capture prepare");
    o.initial(515);
    // Seed a missing required position; both native forward and this oracle
    // must not label a result as an exact checkpoint in this situation.
    o.tags[1][10]=KvCache::kInvalidPos;
    o.pass(515,523,c);
    require(!c.complete(520),"missing predecessor suppresses checkpoint");
    require(c.prepare(o.kv,{524}),"failed transfer capture prepare");
    require(!c.capture(o.kv,1,523,2,false,[]{return false;},[](void*,const void*,std::size_t) {
        return true;
    }),"producer synchronization failure propagated");
    require(!c.complete(524),"failed producer never publishes");
}
} // namespace

int main() try {
    auto root=std::filesystem::temp_directory_path()/("hy4-disk-oracle-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup { std::filesystem::path path; ~Cleanup(){std::error_code e;std::filesystem::remove_all(path,e);} } cleanup{root};
    KvCache kv;
    kv.n_blocks=2;kv.kv_lora=2;kv.n_rot=1;kv.max_tokens=64;kv.swa_window=4;
    kv.format=kKvF32;kv.block_cap={64,8};kv.is_ring={0,1};
    std::array<float,128> global{}; std::array<float,64> rotary{};
    std::array<float,16> ring{};std::array<float,8> ring_rot{};
    std::array<int32_t,8> pos{};
    kv.kv_cmpr={global.data(),ring.data()};kv.k_pe={rotary.data(),ring_rot.data()};kv.ring_kv_pos={nullptr,pos.data()};
    IndexerCache idx;idx.key_dim=2;idx.kpool=4;idx.max_pool=16;idx.n_layers=1;
    std::array<float,32> pools{};std::array<int,2> counters{};
    idx.pooled={pools.data()};idx.counters=counters.data();fake_idx=&idx;
    Geometry g;g.idx_key_dim=2;g.idx_kpool=4;
    DenseResidency dense; ForwardOptions fo;fo.cache=&kv;fo.dense=&dense;
    const std::string empty;
    std::filesystem::create_directories(root);
    const auto model=(root/"model.gguf").string();
    {std::ofstream f(model,std::ios::binary);f<<"synthetic model";}
    const auto model_identity=checkpoint_models_fingerprint(model,empty,empty);
    require(!model_identity.empty(),"initial model identity");
    ServeState s;s.g=&g;s.cache=&kv;s.fo=&fo;s.gguf=&model;s.pack=&empty;s.max_context=64;
    s.checkpoint_model_identity=model_identity;
    s.checkpoint_dir=root.string();s.checkpoint_identity="synthetic exact model and vector";
    s.checkpoint_mib=1;s.checkpoint_count=5;
    std::vector<int32_t> ids(32); for(int i=0;i<32;++i)ids[i]=i+100;
    auto state=[&](int n) {
        kv.len=idx.valid_pos=n;idx.carry=0;idx.n_pool=n/4;counters={0,n/4};
        for(int i=0;i<n;++i){global[i*2]=i+0.25f;global[i*2+1]=i+0.5f;rotary[i]=i+0.75f;}
        for(int i=0;i<n/4*2;++i)pools[i]=i+123.f;
        for(int i=n-8;i<n;++i)if(i>=0){int k=i%8;ring[k*2]=i+2.f;ring[k*2+1]=i+3.f;ring_rot[k]=i+4.f;pos[k]=i;}
    };
    auto clear=[&] { global.fill(-1);rotary.fill(-1);ring.fill(-1);ring_rot.fill(-1);pos.fill(-1);pools.fill(-1);kv.len=idx.valid_pos=0; };
    auto poll=[] {return true;};
    {
        DiskCheckpoints disk(s);require(disk.enabled(),"disk enable");
        DiskCheckpoints other(s);require(!other.enabled(),"exclusive ownership");
        state(8);disk.save(s,ids,8,{24,16,12,8},poll);
        // Existing live donor ends at 17 (unpooled carry=1); its aligned reuse
        // is 16. L=16 and prior=12 both have intact SWA tags, even though no
        // checkpoint existed when these marks were originally evaluated.
        state(17);idx.carry=1;counters={1,4};kv.len=16;
        disk.save_available(s,ids,16,{24,16,12,8},poll);
        require(idx.valid_pos==16 && idx.carry==0 && counters[0]==0,"live donor carry rewound");
        state(24);disk.save(s,ids,24,{24,16,12,8},poll);
        require(disk.restore(s,ids,24,poll)==24,"don't replace equal live prefix");
    }
    clear();
    {
        DiskCheckpoints disk(s);require(disk.restore(s,ids,0,poll)==24,"restart correct P");
        require(kv.len==24 && idx.valid_pos==24 && counters[1]==6,"committed positions");
        for(int i=0;i<24;i++)require(global[i*2]==i+0.25f && rotary[i]==i+0.75f,"exact global");
        for(int i=16;i<24;i++)require(pos[i%8]==i && ring[(i%8)*2]==i+2.f,"exact wrapped ring");
        for(int i=0;i<12;i++)require(pools[i]==i+123.f,"exact pooled");
        auto edited=ids;edited[16]=999;
        clear();require(disk.restore(s,edited,0,poll)==16,"edit preceding assistant reuses L");
        auto older=ids;older[13]=999;
        clear();require(disk.restore(s,older,0,poll)==12,"materialized earlier mark");
        for(int i=9;i<12;++i)require(pos[i%8]==i,"earlier mark ring needed tags");
        for(int v:pos)require(v<12 || v==KvCache::kInvalidPos,"future tags invalidated");
        auto truncated=ids;truncated.resize(12);
        clear();require(disk.restore(s,truncated,0,poll)==8,"truncate older prefix");
        clear();require(disk.restore(s,ids,0,[] {return false;})==0,"cancel before transfer");
    }
    // A changed identity cannot restore any snapshot. Test a corrupt payload
    // and fallback to the next valid shorter mark on a cold process.
    auto other=s;other.checkpoint_identity="changed vector";
    {DiskCheckpoints disk(other);clear();require(disk.restore(other,ids,0,poll)==0,"identity mismatch");}
    for(const auto& item:std::filesystem::directory_iterator(root/"strata-hy4-v1")) {
        if(item.path().filename().string().starts_with("mkv1-24-")) {
            std::fstream f(item.path(),std::ios::binary|std::ios::in|std::ios::out);
            f.seekg(-1,std::ios::end);char x;f.get(x);f.seekp(-1,std::ios::end);f.put(char(x^1));
        }
    }
    {DiskCheckpoints disk(s);clear();require(disk.restore(s,ids,0,poll)==16,"corrupt P fallback");require(reset_count==1,"invalidate partially uploaded payload");}
    // A replacement of the same size and bytes still changes file identity.
    // The pre-load fingerprint would not agree with the post-load fingerprint.
    { DiskCheckpoints disk(s); require(disk.enabled(),"identity valid prior to swap");
      const auto tmp=(root/"replacement").string();
      {std::ofstream f(tmp,std::ios::binary);f<<"synthetic model";}
      std::filesystem::rename(tmp,model);
      require(checkpoint_models_fingerprint(model,empty,empty)!=model_identity,"detect same-size replacement during load");
      clear();require(disk.restore(s,ids,0,poll)==0 && !disk.enabled(),"invalidate worker disk on loaded path replacement");
    }
    // Exercise the real RAM conversation adapter, not merely its coverage
    // arithmetic. Physical 528 rings, W512 and indexer alignment match Hy4.
    constexpr int cap=528, limit=1200;
    KvCache livekv;livekv.n_blocks=3;livekv.kv_lora=2;livekv.n_rot=1;livekv.max_tokens=limit;livekv.swa_window=512;
    livekv.format=kKvF32;livekv.block_cap={limit,cap,cap};livekv.is_ring={0,1,1};
    std::vector<float> global_lat(2*limit),global_pe(limit),ring1(2*cap),ring2(2*cap),pe1(cap),pe2(cap),idx_rows(limit);
    std::vector<int32_t> tags1(cap),tags2(cap);
    livekv.kv_cmpr={global_lat.data(),ring1.data(),ring2.data()};livekv.k_pe={global_pe.data(),pe1.data(),pe2.data()};
    livekv.ring_kv_pos={nullptr,tags1.data(),tags2.data()};
    IndexerCache li;li.key_dim=2;li.kpool=4;li.max_pool=limit/4;li.n_layers=1;li.pooled={idx_rows.data()};li.counters=counters.data();fake_idx=&li;
    auto ls=s;ls.cache=&livekv;ls.max_context=limit;fo.cache=&livekv;
    std::vector<int32_t> original(1000);for(int i=0;i<1000;++i)original[i]=i+10;
    auto next=original;next[988]=99999;auto second=next;second[980]=99998;
    auto reset_live=[&] {
        livekv.len=li.valid_pos=1000;li.n_pool=250;li.carry=0;
        for(int p=472;p<1000;++p){tags1[p%cap]=tags2[p%cap]=p;ring1[2*(p%cap)]=p+0.125f;ring2[2*(p%cap)]=p+0.5f;}
    };
    auto append_one=[&] {
        livekv.len=li.valid_pos=989;li.n_pool=247;li.carry=1;
        tags1[988%cap]=tags2[988%cap]=988;
    };
    for(bool parked:{false,true}) {
        reset_live();ConversationCache ram(parked?2:0,parked?2:0);
        if(parked) {
            require(ram.resume(ls,nullptr,original,{999999,999998},true)==0 && ram.parked_count()==1,"park actual SWA image");
            li.valid_pos=0;
            require(ram.resume(ls,nullptr,{},next,true)==988,"restore aligned older parked donor");
            require(tags1[988%cap]==KvCache::kInvalidPos && tags2[988%cap]==KvCache::kInvalidPos,"parked restore invalidates future tags");
        } else {
            require(ram.resume(ls,nullptr,original,next,true)==988,"first 1000->988 edit retains exact SWA");
        }
        append_one();auto live_ids=next;live_ids.resize(989);
        require(ram.resume(ls,nullptr,live_ids,second,true)==0,"second edit to 980: missing 469-471 must never hit live or parked");
        require(livekv.len==0,"invalid SWA is reset before next request");
    }
    reset_live();tags2[480%cap]=KvCache::kInvalidPos;
    {ConversationCache ram(0,0);require(ram.resume(ls,nullptr,original,next,true)==0,"hole in any ring rejects prefix");}
    reset_live();{
        ConversationCache ram(0,0);const int before=sync_count;fail_sync=true;
        bool failed=false;try{(void)ram.resume(ls,nullptr,original,next,true);}catch(const std::runtime_error&){failed=true;}
        fail_sync=false;require(failed && sync_count>before,"checked truncate drain before returning usable prefix");
    }
    std::puts("Hy4 production RAM adapter: repeated edits/live/parked/holes/per-block tags/checked stream completion passed");
    std::puts("Hy4 production disk adapter: append/edit/truncate/restart/ring/indexer/lock/identity/cancel/corruption/live carry/file replacement passed");
    one_pass_case(root/"one-pass-13k",model,false,0,13013,{13012,12984,11932,8332},3);
    one_pass_case(root/"one-pass-10k",model,true,0,10707,{10704,10684,7088},2);
    one_pass_case(root/"one-pass-76k",model,true,0,75901,{75900,75824,61616},0);
    one_pass_case(root/"one-pass-180k",model,false,160000,180017,{180016,180000,176384,174008,160532},0);
    one_pass_case(root/"one-pass-262k",model,true,180000,262129,{262128,260128,247296,220532,180012},0);
    cancelled_capture(root/"one-pass-cancel",model);
    std::puts("Hy4 production disk adapter: append/edit/truncate/restart/ring/indexer/lock/identity/cancel/corruption/live carry/file replacement and one-pass marks passed");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
