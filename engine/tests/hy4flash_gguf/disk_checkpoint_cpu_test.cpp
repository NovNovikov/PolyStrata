// CPU memory oracle for the production DiskCheckpoints adapter. No model or GPU;
// the test links the same conversation_cache.cpp and uses host buffers in place of device memory.
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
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
void require(bool b,const char* why) { if(!b)throw std::runtime_error(why); }
}
extern "C" cudaError_t cudaMemcpy(void* dst,const void* src,size_t n,cudaMemcpyKind) {
    std::memcpy(dst,src,n); return cudaSuccess;
}
extern "C" cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t cudaGetDevice(int* d) { *d=0; return cudaSuccess; }
extern "C" cudaError_t cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t cudaGetLastError() { return cudaSuccess; }
extern "C" const char* cudaGetErrorString(cudaError_t) { return "test cuda error"; }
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
    std::puts("Hy4 production disk adapter: append/edit/truncate/restart/ring/indexer/lock/identity/cancel/corruption/live carry/file replacement passed");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
