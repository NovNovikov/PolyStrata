// CPU memory oracle for the production DiskCheckpoints adapter. No model or GPU;
// the test links the same semantic_cache.cpp and uses host buffers in place of device memory.
#include "strata/hy4flash_gguf/semantic_cache.hpp"
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/checkpoint_env.hpp"
#include "strata/hy4flash_gguf/prefill_checkpoint.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/serve_protocol.hpp"
#include "../../src/hy4flash_gguf/picture_bundle.hpp"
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
IndexerCache* forward_ensure_indexer(DenseResidency&,const Geometry&,int,int){return fake_idx;}
void forward_export_heat(const DenseResidency&,std::vector<uint16_t>& out){out.clear();}
void forward_import_heat(DenseResidency&,const std::vector<uint16_t>&){}
bool forward_checkpoint_indexer(DenseResidency&,const Geometry&,KvCache&,std::string&) { return true; }
bool indexer_cache_rewind(IndexerCache& c,int n) {
    if(n>c.valid_pos)return false;
    c.valid_pos=n;c.n_pool=n/c.kpool;c.carry=n%c.kpool;
    const int pair[]={c.carry,c.n_pool};std::memcpy(c.counters,pair,sizeof(pair));return true;
}
// Model the CUDA rebuild as a reproducible fingerprint of authoritative FP32 rows.
bool indexer_rebuild_derived(IndexerCache& c,int pos,void*) {
    if(pos==0 || (!c.cert132_enabled && !c.legacy_hmma_enabled))return true;
    if(pos<0||pos%c.kpool||pos/c.kpool>c.max_pool)return false;
    for(size_t layer=0;layer<c.pooled.size();++layer) {
        const auto* exact=static_cast<const float*>(c.pooled[layer]);
        if(c.cert132_enabled) {
            if(c.pooled.size()!=c.pooled_132.size())return false;
            auto* cert=static_cast<float*>(c.pooled_132[layer]);
            for(int p=0;p<pos/c.kpool;++p)cert[p]=exact[p*c.key_dim];
        }
        if(c.legacy_hmma_enabled && c.legacy_env[layer].pool_l2)
            for(int p=0;p<pos/c.kpool;++p)c.legacy_env[layer].pool_l2[p]=exact[p*c.key_dim];
    }
    return true;
}
bool kv_cache_ensure_mapped(KvCache&,int,std::string&){return true;}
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
    for(int b=0;b<c.n_blocks;++b) {
        if(c.block_is_ring(b)) {
            for(int i=0;i<c.capacity_of(b);++i) if(c.ring_kv_pos[b][i]>=n)c.ring_kv_pos[b][i]=KvCache::kInvalidPos;
        } else if(c.resident_streaming && b<int(c.res_l1_pos.size()) && c.res_l1_pos[b]) {
            for(int i=0;i<c.res_l1_cells;++i) if(c.res_l1_pos[b][i]>=n)c.res_l1_pos[b][i]=KvCache::kInvalidPos;
        }
    }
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
    std::vector<uint32_t> image_salt;
    void image_state(const ImageSpans& spans,int n) {
        image_salt.resize(n);size_t i=0;uint32_t salt=0;
        for(int p=0;p<n;++p) {
            if(i<spans.size()&&p==spans[i].begin) {
                for(auto v:spans[i].digest)salt=(salt*16777619u)^v;
                ++i;
            }
            image_salt[p]=salt;
        }
    }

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

    uint8_t expected(int p,int b,std::size_t j) const {
        return uint8_t((uint64_t(p)*29 + b*71 + j+(p<int(image_salt.size())?image_salt[p]:0))%251);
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

// Same boundary traversal and publication hooks as native semantic serve.
void semantic_pass(OnePassOracle& o,DiskCheckpoints& disk,const std::vector<int32_t>& ids,int begin,int limit,
                   const std::vector<int>& marks,const std::function<bool()>& poll,CacheDiagnostics* d=nullptr) {
    disk.begin_prompt();
    for(int done=begin;done<limit;) {
        PrefillCheckpointCapture c;
        const int natural=prefill_natural_end(done,limit,16384,false);
        const int end=disk.plan_prefill(o.s,ids,done,natural,marks,c,d);
        require(done<end&&end<=natural,"valid split boundary");
        o.pass(done,end,c);
        if(end<int(ids.size()))disk.save_available(o.s,ids,end,marks,poll,d);
        disk.save_prefill(o.s,ids,end,marks,c,poll,d);
        done=end;
    }
}
// Use the real planner around stock P10 natural-width decisions. Test
// required and existing semantic marks both before the natural end and in
// the absorbed tail, with a restart after saving the previously missing mark.
void tail_merge_case(const std::filesystem::path& root,const std::string& model) {
    constexpr int n=16500, chunk=16384;
    require(prefill_natural_end(0,n,chunk,false)==n,"P10 116-token tail merged");
    require(prefill_natural_end(0,16640,chunk,false)==16640,"P10 inclusive 256-token tail");
    require(prefill_natural_end(0,16641,chunk,false)==chunk,"P10 >256 splits");
    require(prefill_natural_end(0,4100,4096,false)==4100,"P10 threshold");
    require(prefill_natural_end(0,2100,2048,false)==2048,"P10 below threshold splits");
    require(prefill_natural_end(0,513,512,true)==512,"vision strict cap");
    require(prefill_natural_end(0,4200,4096,true)==4096,"vision never pads");
    require(prefill_natural_end(128,n+128,chunk,false)==n+128,"resume near tail");
    std::vector<int32_t> ids(n);
    for(int i=0;i<n;++i)ids[i]=i+123;
    for(bool dfly:{false,true}) {
        OnePassOracle o(root/(dfly?"dfly":"plain"),model,dfly);
        {
            DiskCheckpoints disk(o.s);
            require(disk.enabled(),"P10 semantic disk ready");
            PrefillCheckpointCapture empty_capture;
            require(!disk.needs_tail_publication(empty_capture),"text read-only/no-write does not need final logits D2H");
            o.initial(0);
            PrefillCheckpointCapture c;
            const int natural=prefill_natural_end(0,n,chunk,false);
            require(disk.plan_prefill(o.s,ids,0,natural,{},c)==n,"no required marks: one sweep");
            const std::vector<int> marks{16488,16380};
            require(disk.plan_prefill(o.s,ids,0,natural,marks,c)==16380,"required mark before chunk end divides exactly");
            require(disk.plan_prefill(o.s,ids,0,natural,{16488},c)==16488,"required mark in merged tail divides exactly once");
            const int next=prefill_natural_end(16380,n,chunk,false);
            require(disk.plan_prefill(o.s,ids,16380,next,marks,c)==16488,"second mark inside tail stays exact");
            semantic_pass(o,disk,ids,0,n,marks,[]{return true;});
            require(disk.plan_prefill(o.s,ids,0,natural,marks,c)==n,"existing marks do not disable P10");
        }
        DiskCheckpoints restart(o.s);
        o.cold();
        require(restart.restore(o.s,ids,0,[]{return true;})==16488,"P10 exact tail checkpoint restart");
        o.check(16488);
    }
    std::puts("Hy4 P10 stock/semantic no-drafter and DFly natural tail, existing/required marks and restart oracle passed");
}
void light_ring_case(const std::filesystem::path& root,const std::string& model) {
    using K=SemanticConversationCache::RingKind;
    OnePassOracle o(root,model,false);
    std::vector<int32_t> live(1128);for(int i=0;i<1128;++i)live[i]=100+i;
    auto prompt=live;prompt.resize(1000);
    // Exact prompt-end ring snapshot recovers the stock swipe after generation
    // has overwritten all 128 physical ring rows needed at prompt end.
    SemanticConversationCache ram(0,0);
    o.initial(300);
    require(ram.checkpoint_rings(o.s,300,live,{},K::system),"capture system light rings");
    o.initial(1000);
    require(ram.checkpoint_rings(o.s,1000,prompt,{},K::prompt),"capture prompt light rings without RAM parking");
    o.initial(1128);
    require(ram.checkpoint_rings(o.s,1128,live,{},K::turn_end),"capture turn-end light rings");
    CacheDiagnostics diag;
    require(ram.resume(o.s,nullptr,live,prompt,true,{},{},&diag)==996,"long answer swipe restores light prompt ring to last-token replay");
    require(o.kv.len==996&&o.idx.valid_pos==996&&diag.live_best==0&&std::string(diag.source)=="live","exact light donor updates cursor and diagnostics");
    for(int b=0;b<o.kv.n_blocks;++b)if(o.kv.block_is_ring(b))
        for(int p=485;p<996;++p)require(o.tags[b][p%o.kCap]==p,"light donor restores every physically required predecessor");
    SemanticConversationCache turns(0,0);
    o.initial(1000);
    require(turns.checkpoint_rings(o.s,1000,prompt,{},K::turn_end),"retain previous turn-end rings");
    o.initial(1128);
    require(turns.resume(o.s,nullptr,live,prompt,true)==996,"prior turn-end ring restores after later overwrite");
    // A second swipe after another response must use the same donor.
    o.initial(1128);
    require(ram.resume(o.s,nullptr,live,prompt,true)==996,"repeated long answer swipe");
    o.initial(1128);
    auto edited=prompt;edited[302]=9999;
    require(ram.resume(o.s,nullptr,live,edited,true)==300,"edited user after system uses exact system rings");
    // Switching the live sparse ancestor must reject the old prompt ring.
    auto other=live;other[10]=99999;o.initial(1128);
    require(ram.resume(o.s,nullptr,other,prompt,true)==0,"ring-only donor cannot restore into different sparse ancestor");
    // Same placeholder/geometry but different image identity must clip or
    // reject a snapshot; an identical image permits exact replay.
    ImageSpan image{400,440,{}};image.digest[0]=1;
    ImageSpan changed=image;changed.digest[31]=2;
    SemanticConversationCache vision(0,0);
    o.initial(1000);
    require(vision.checkpoint_rings(o.s,1000,prompt,{image},K::prompt),"capture exact image prompt ring");
    o.initial(1128);
    require(vision.resume(o.s,nullptr,live,prompt,true,{image},{image})==996,"same SHA image permits ring reuse");
    o.initial(1128);
    require(vision.resume(o.s,nullptr,live,prompt,true,{changed},{image})==0,"changed live SHA cannot reuse ring-only sparse ancestor");
    o.initial(1128);
    require(vision.resume(o.s,nullptr,live,prompt,true,{image},{changed})==0,"changed requested image cannot graft old ring");
    o.initial(420);
    require(!vision.checkpoint_rings(o.s,420,prompt,{image},K::prompt),"partial image snapshot refused");
    // Missing physical tag in any block invalidates the snapshot; after clear
    // it must not be used, e.g. after a nonfinite/cancelled request.
    ram.clear();o.initial(1000);o.tags[1][985%o.kCap]=KvCache::kInvalidPos;
    require(!ram.checkpoint_rings(o.s,1000,prompt,{},K::prompt),"corrupt ring coverage cannot be saved");
    o.initial(1128);
    require(ram.resume(o.s,nullptr,live,prompt,true)==0,"no rejected ring donor after overwrite");
    // Long sparse prefix stays in place. Only bounded SWA rings are moved.
    std::vector<int32_t> longlive(180145);for(int i=0;i<int(longlive.size());++i)longlive[i]=i+100;
    auto longprompt=longlive;longprompt.resize(180017);
    o.initial(180017);
    require(ram.checkpoint_rings(o.s,180017,longprompt,{},K::prompt),"capture long prompt ring");
    o.initial(180145);
    require(ram.resume(o.s,nullptr,longlive,longprompt,true)==180016,"long-context aligned ring reuse");
    std::puts("Hy4 semantic prompt/system/turn light SWA exact ancestry, swipe, images, corruption, long context, zero RAM quota PASS");
}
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
        semantic_pass(o,disk,ids,prior,n,marks,[&]{return keep;});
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
        CacheDiagnostics diag;disk.describe(diag);
        require(disk.restore(o.s,edited,0,[]{return true;},&diag)==m,"exact deepest semantic match at restart/edit");
        require(diag.disk_key_depth==m && diag.disk_exact_depth==m && diag.disk_restored==m &&
                std::string(diag.source)=="disk","DFly/non-DFly exact diagnostic");
        o.check(m);
    }
    std::printf("split-boundary oracle: prior=%d N=%d draft_identity=%d marks=%zu legacy_weight_sweeps=%d\n",
                prior,n,int(dfly),marks.size(),expect_legacy_heavy);
}

void cancelled_text_transaction(const std::filesystem::path& root,const std::string& model) {
    OnePassOracle o(root,model,false);o.s.checkpoint_count=1;
    auto poll=[] {return true;};
    std::vector<int32_t> old_ids(113,1),new_ids(145,2);
    {
        DiskCheckpoints disk(o.s);o.initial(112);
        disk.save(o.s,old_ids,112,{112},poll);
        o.cold();require(disk.restore(o.s,old_ids,0,poll)==112,"initial one-slot text P");
        o.cold();CacheDiagnostics d;d.set_marks({144});
        semantic_pass(o,disk,new_ids,0,144,{144},poll,&d);
        require(d.mark_text(true).find("saved")!=std::string::npos,"staged new text mark");
        disk.abort_prompt(&d);
        require(d.mark_text(true).find("commit_rolled_back")!=std::string::npos,"diagnostic reports rollback before DONE");
        disk.describe(d);require(d.disk_files==1,"old text slot restored before reporting");
    }
    DiskCheckpoints disk(o.s);o.cold();
    require(disk.restore(o.s,new_ids,0,poll)==0,"cancelled text new P never visible after restart");
    require(disk.restore(o.s,old_ids,0,poll)==112,"cancelled text old P preserved after restart");
    std::puts("Hy4 partial text STOP rolls back staged mark before diagnostics");
}
void cancelled_capture(const std::filesystem::path& root,const std::string& model) {
    OnePassOracle o(root,model,false);
    std::vector<int32_t> ids(13013,1);
    const std::vector<int> marks{13012,11932,8332};
    DiskCheckpoints disk(o.s);
    PrefillCheckpointCapture c;
    semantic_pass(o,disk,ids,0,int(ids.size()),marks,[]{return false;});
    disk.set_picture(nullptr);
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
namespace cp=strata::glimmer::checkpoint;
namespace pb=strata::hy4_flash::picture_bundle;
constexpr int projection_dim=128;
struct CpuPicturePrompt final:VisionPrompt {
    std::vector<cp::PreparedImageProjection> prepared;
    pb::Layout layout;
    void embed(float*,int,int,void*) override{}
    bool persist(cp::Store& store,const std::string& dir,int depth,uint64_t kv,const std::string& name,
                 std::vector<std::string>& protect,uint64_t& bytes,const VisionPoll& poll,const std::vector<std::string>& preferred) const override {
        return cp::persist_working_set(store,std::filesystem::u8path(dir),prepared,projection_dim,
            depth,kv,name,protect,bytes,poll,preferred)==cp::RestartProjectionStatus::Complete;
    }
    bool working_set(int depth,uint64_t& bytes,size_t& count)const override {
        return cp::projection_working_set_size(prepared,depth,bytes,count);
    }
    bool compatible(cp::Store& store,int depth)const override {
        for(const auto& image:prepared)if(image.span.end<=depth&&store.projection_conflicts(image.projection_key,image.span.digest))return false;
        return true;
    }
};
template<class T> void put(std::ofstream& out,T value){out.write(reinterpret_cast<const char*>(&value),sizeof(value));}
std::vector<int32_t> bundle(const std::filesystem::path& path,const std::vector<int>& keys,int tail=65,int shape_swap=-1) {
    std::vector<int32_t> ids(64,7);
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write("DSI1",4);put(out,int32_t(keys.size()));
    for(size_t i=0;i<keys.size();++i) {
        // Equal row count at a different geometry (6 rows): same placeholder
        // IDs must not alias a different normalized image and RoPE layout.
        const int w=int(i)==shape_swap?160:64,h=int(i)==shape_swap?32:64;
        put(out,int64_t(ids.size()));put(out,int32_t(w));put(out,int32_t(h));
        std::vector<uint8_t> rgb(size_t(w)*h*3,uint8_t(keys[i]));
        out.write(reinterpret_cast<const char*>(rgb.data()),rgb.size());
        ids.insert(ids.end(),(h/32)*(w/32+1),120120);
        ids.insert(ids.end(),64,11);
    }
    ids.insert(ids.end(),tail,13);
    return ids;
}
std::unique_ptr<CpuPicturePrompt> prepare_bundle(OnePassOracle& o,DiskCheckpoints& disk,cp::ProjectionCache& cache,
    const std::filesystem::path& file,const std::vector<int32_t>& ids,int& encodes,cp::ProjectionPreparation& stats,
    const std::string& context="exact-projector",const VisionPoll& poll=[] {return true;},bool write=false) {
    // Use the real native GENI parser before the actual bundle reader and
    // common projection coordinator. Only projector math is a synthetic oracle.
    std::string wire="GENI 1 hck=read image_bundle_hex=";
    const auto path=file.u8string();constexpr char hex[]="0123456789abcdef";
    for(auto ch:path){const auto b=uint8_t(ch);wire+=hex[b>>4];wire+=hex[b&15];}
    wire+=" ";for(auto id:ids)wire+=std::to_string(id)+",";wire.pop_back();
    int max_new=0;SamplerConfig sc;bool keep=true,reuse=true,ignore=false,use_disk=false;
    std::vector<int> marks;std::vector<int32_t> parsed;std::string parsed_file,err;
    require(parse_gen(wire,max_new,sc,keep,reuse,ignore,false,marks,use_disk,parsed,parsed_file,err)
        && parsed==ids&&use_disk,"native GENI dispatcher syntax");
    std::ifstream in(std::filesystem::u8path(parsed_file),std::ios::binary);
    auto images=pb::pictures(in,parsed,poll);
    auto encode=[&](const std::vector<uint8_t>& bytes,cp::ImageProjection& image,std::string&) {
        int w,h;std::memcpy(&w,bytes.data(),4);std::memcpy(&h,bytes.data()+4,4);
        image.nx=w/32+1;image.ny=h/32;image.tokens=image.nx*image.ny;image.dim=projection_dim;
        const int epoch=++encodes;
        image.rows.resize(size_t(image.tokens)*image.dim);
        // Deliberately non-repeatable FP32 if any old image is re-encoded.
        for(size_t i=0;i<image.rows.size();++i)image.rows[i]=float(bytes[8])*0.125f+float(epoch)*0.0001f+float(i)*0.001f;
        return true;
    };
    auto p=std::make_unique<CpuPicturePrompt>();
    constexpr uint64_t image_bytes=6*projection_dim*sizeof(float);
    if(!pb::prepare(cache,in,images,context,projection_dim,disk.projection_directory(),uint64_t(o.s.checkpoint_mib)<<20,
        o.s.checkpoint_count,disk.projection_store(),poll,encode,20*image_bytes,100*image_bytes,
        write,true,p->prepared,stats,err))return nullptr;
    p->layout=pb::layout(int(ids.size()),images,p->prepared);p->spans=p->layout.spans;p->image_mask=p->layout.mask;
    return p;
}
void vision_case(const std::filesystem::path& root,const std::string& model,int mib) {
    OnePassOracle o(root,model,true);
    o.s.checkpoint_mib=mib;o.s.vision_shard=model;o.s.vision_identity="exact vision fingerprint";
    o.s.checkpoint_model_identity=checkpoint_models_fingerprint(model,o.draft,model);
    std::filesystem::create_directories(root);
    const auto file=root/"normalized bundle.dsi";
    constexpr uint64_t bytes=6*projection_dim*sizeof(float);
    cp::ProjectionCache cache(20*bytes);
    int encodes=0;std::vector<int> keys;
    for(int n=0;n<63;++n)keys.push_back(n+1);
    ImageSpans stable;
    std::vector<int32_t> final_ids;
    std::vector<int> final_keys=keys;final_keys.push_back(keys[4]); // exact duplicate
    int final_depth=0;
    {
        DiskCheckpoints disk(o.s);require(disk.enabled(),"vision uses locked real store");
        cp::Store another(disk.projection_directory(),uint64_t(mib)<<20,5);require(!another.ok(),"concurrent worker cannot claim same cache");
        for(int count:{42,43,63,64}) {
            const std::vector<int> subset(final_keys.begin(),final_keys.begin()+count);
            auto ids=bundle(file,subset);
            cp::ProjectionPreparation st;
            const int before=encodes;
            auto pic=prepare_bundle(o,disk,cache,file,ids,encodes,st);
            require(bool(pic),"native bundle projection prepare");
            require(st.encoded==size_t(count==42?42:count==43?1:count==63?20:0),"only new unique pictures encoded under pressure");
            require(encodes-before==int(st.encoded),"actual encoder call count");
            require(std::equal(stable.begin(),stable.end(),pic->spans.begin()),"old exact FP32/ordered position digests unchanged");
            if(count==64)require(st.duplicate==1 && pic->spans[4].digest==pic->spans.back().digest,"duplicate content shares exact rows");
            stable=pic->spans;
            require(pic->layout.axes[0]==0&&pic->layout.axes[63]==63,"pre-image RoPE equals text");
            require(pic->layout.axes[ids.size()-1]==int(ids.size()-1)+pic->layout.delta,"post-image RoPE offset");
            const int n=int(ids.size()),depth=(n-1)/4*4;
            const std::vector<int> marks{depth,depth-64,64,depth-132};
            CacheDiagnostics diag;disk.describe(diag);diag.set_marks(marks);
            disk.set_picture(pic.get());disk.prepare_vision(o.s,ids,marks,[] {return true;},&diag);
            require(diag.projection_planned_depth==depth && diag.projection_persisted_depth==0 && diag.projection_approved_marks>=1,
                    "read-only vision planning does not claim persistence");
            o.image_state(pic->spans,n);
            PrefillCheckpointCapture capture;
            const int begin=disk.restore(o.s,ids,0,[] {return true;},&diag);
            require(begin>=0&&begin<depth,"disk lookup remains exact before new append");
            semantic_pass(o,disk,ids,begin,n,marks,[] {return true;},&diag);
            disk.describe(diag);
            require(diag.projection_files>0 && diag.projection_bytes>0,"projection occupancy is accounted separately");
            require(diag.projection_persisted_depth==depth && diag.vision_commit_ms>=0 &&
                    std::string(diag.vision_commit_status)=="commit_finished","only completed prompt publishes exact image dependencies");
            o.cold();CacheDiagnostics restart;
            require(disk.restore(o.s,ids,0,[] {return true;},&restart)==depth,"newest P and exact image dependencies retained");
            require(restart.disk_key_depth==depth && restart.disk_exact_depth==depth && restart.disk_restored==depth &&
                    std::string(restart.source)=="disk","vision snapshot identity verified before reuse");
            o.check(depth);
            final_ids=ids;final_depth=depth;
            disk.set_picture(nullptr);
            std::printf("vision oracle count=%d unique_encodes=%zu old_exact=%zu disk_reused=%d spill=%zu quota_mib=%d\n",
                count,st.encoded,stable.size()-st.encoded,begin,st.retained_spill,mib);
        }
        // Live and parked state must discriminate geometry/content/order;
        // the most recent unchanged prefix can resume exactly after appending.
        o.initial(final_depth);SemanticConversationCache ram(2,2);
        auto append=final_ids;append.insert(append.end(),12,17);
        CacheDiagnostics same;
        require(ram.resume(o.s,nullptr,final_ids,append,true,stable,stable,&same)==final_depth,"live append retains all valid image rows");
        require(same.live_lcp==int(final_ids.size())&&same.image_common==same.live_lcp&&
                same.live_image_limit==final_depth&&std::string(same.image_status)=="matched","same-size exact images share semantic prefix");
        auto different=stable;different.back().digest[0]^=1;
        const int cap=different.back().begin/4*4;
        CacheDiagnostics changed;
        require(ram.resume(o.s,nullptr,final_ids,append,true,stable,different,&changed)<=cap,"same-size changed image cannot reuse through it");
        require(changed.live_lcp==int(final_ids.size())&&changed.image_common==different.back().begin&&
                std::string(changed.image_status)=="diverged"&&changed.live_best<=cap,"identical placeholders cannot disguise changed image");
        o.initial(final_depth);ram.clear();
        require(ram.resume(o.s,nullptr,final_ids,{999999,999998},true,stable,{})==0&&ram.parked_count()==1,"park actual image-bearing KV");
        CacheDiagnostics parked;
        require(ram.resume(o.s,nullptr,{},append,true,{},stable,&parked)==final_depth,"parked matching image prefix exact");
        require(parked.ram_donor_image_common==final_depth&&std::string(parked.ram_image_status)=="matched"&&
                std::string(parked.source)=="ram","actual parked image donor reported");
        // A cancelled prefill can leave the committed token sequence inside
        // the final image. The retained span is explicit, never a partial hit.
        const int boundary=stable.back().begin;
        const int interrupted=boundary+1;
        o.initial(interrupted);
        std::vector<int32_t> partial_ids(final_ids.begin(),final_ids.begin()+interrupted);
        SemanticConversationCache partial_cache(0,0);CacheDiagnostics partial;
        require(partial_cache.resume(o.s,nullptr,partial_ids,append,true,stable,stable,&partial)<=boundary,
                "cancelled mid-image prefix is clipped");
        require(partial.live_lcp==interrupted&&partial.image_common==boundary&&
                std::string(partial.image_status)=="partial","partial image reason reflects actual interrupted tokens");
        auto missing_span=stable;missing_span.pop_back();o.initial(final_depth);
        CacheDiagnostics missing;
        require(partial_cache.resume(o.s,nullptr,final_ids,append,true,missing_span,stable,&missing)<=boundary,
                "placeholder-only history cannot claim a missing image identity");
        require(missing.live_lcp==int(final_ids.size())&&missing.image_common==boundary&&
                std::string(missing.image_status)=="missing","missing span reason");
    }
    // P+L consume almost all of the 1 MiB quota. A missing S is an
    // honest cold miss; a false image-bearing hit would always be wrong.
    const int preimage_expected=mib==1?0:64;
    // A brand new process RAM cache and disk store lock; no synthetic
    // encoder invocation is allowed for previously persisted projections.
    {
        DiskCheckpoints disk(o.s);cp::ProjectionCache cold(20*bytes);cp::ProjectionPreparation st;
        const int before=encodes;
        auto pic=prepare_bundle(o,disk,cold,file,final_ids,encodes,st);
        require(pic&&encodes==before&&st.disk==63&&pic->spans==stable,"cold exact rows from persisted shared-store sidecars");
        disk.set_picture(pic.get());o.cold();
        require(disk.restore(o.s,final_ids,0,[] {return true;})==final_depth,"cold restart restores P");
        o.check(final_depth);
        int touched=0;
        pb::overlaps(pic->prepared,final_depth,64,[&](const auto&,int,int){++touched;});
        require(touched==0,"actual chunk embed overlap excludes every old image after reused P");
        auto edited=final_ids;edited[final_depth-10]=73;
        o.cold();
        require(disk.restore(o.s,edited,0,[] {return true;})==final_depth-64,"edit of last post reuses L, not full context");
        o.check(final_depth-64);
        auto appended_ids=bundle(file,final_keys,129);
        auto same=prepare_bundle(o,disk,cold,file,appended_ids,encodes,st);
        require(same&&encodes==before&&same->spans==stable,"repeated text after images does not encode");
        disk.set_picture(same.get());o.cold();
        require(disk.restore(o.s,appended_ids,0,[] {return true;})==final_depth,"text append reuses prior exact P");
        disk.set_picture(nullptr);o.image_state({},int(final_ids.size()));o.cold();
        require(disk.restore(o.s,final_ids,0,[] {return true;})==preimage_expected,"text placeholder-only request may use only pre-image S or cold miss");
        o.check(preimage_expected);
        auto reordered=final_keys;std::swap(reordered[0],reordered[1]);
        auto same_ids=bundle(file,reordered);
        require(same_ids==final_ids,"reordered equal-size image keeps all placeholder ids");
        auto swap=prepare_bundle(o,disk,cold,file,same_ids,encodes,st);
        require(swap&&swap->spans!=stable&&encodes==before,"reordered canonical rows reused but ordered identity changes");
        disk.set_picture(swap.get());o.cold();
        require(disk.restore(o.s,same_ids,0,[] {return true;})==preimage_expected,"reordering cannot falsely restore image KV");
        auto geometry_ids=bundle(file,final_keys,65,0);require(geometry_ids==final_ids,"different geometry has equal token span");
        auto geometry=prepare_bundle(o,disk,cold,file,geometry_ids,encodes,st);
        require(geometry&&geometry->spans[0]!=stable[0]&&geometry->layout.delta!=pic->layout.delta,"different geometry changes positional identity");
        disk.set_picture(geometry.get());o.cold();
        require(disk.restore(o.s,geometry_ids,0,[] {return true;})==preimage_expected,"same token span different geometry misses safely");
        // Cancel before encoding an unseen image, without publishing any
        // partial checkpoint or losing the existing persistent image rows.
        auto cancel_keys=final_keys;cancel_keys[0]=200;
        auto cancel_ids=bundle(file,cancel_keys);const int pre=encodes;
        bool cancelled=false;try{(void)prepare_bundle(o,disk,cold,file,cancel_ids,encodes,st,"exact-projector",[]{return false;});}
        catch(const std::runtime_error&){cancelled=true;}
        require(cancelled&&encodes==pre,"cancelled native bundle before projection");
        // Corrupt first sidecar's payload (leave its digest and name intact).
        // A fresh cache cannot inherit bad rows and a new digest must miss P.
        const auto sidecar=std::filesystem::u8path(disk.projection_directory())/
            cp::Store::projection_file_name(pic->prepared.front().projection_key);
        {std::fstream corrupt(sidecar,std::ios::in|std::ios::out|std::ios::binary);require(bool(corrupt),"sidecar exists");
         corrupt.seekg(90);char v=0;corrupt.read(&v,1);v^=char(0x5a);corrupt.seekp(90);corrupt.write(&v,1);}
        auto original_ids=bundle(file,final_keys);
        cp::ProjectionCache corrupt_cache(20*bytes);
        auto recovered=prepare_bundle(o,disk,corrupt_cache,file,original_ids,encodes,st);
        require(recovered&&recovered->spans[0].digest!=stable[0].digest,"corruption forces fresh exact rows, never aliases");
        disk.set_picture(recovered.get());o.cold();
        require(disk.restore(o.s,original_ids,0,[] {return true;})==preimage_expected,"corrupt projection cannot recreate false disk hit");
        // The projector is part of every image identity, even when token
        // IDs and the canonical replacement rows happen to be identical.
        o.s.vision_identity+="changed";
        disk.set_picture(pic.get());o.cold();
        require(disk.restore(o.s,final_ids,0,[] {return true;})==preimage_expected,"changed projector identity prevents image KV hit");
        disk.set_picture(nullptr);
    }
    std::printf("Hy4 GENI CPU vision exact row/identity oracle PASS, quota_mib=%d (scaled width=%d)\n",mib,projection_dim);
}
void vision_cancel_case(const std::filesystem::path& root,const std::string& model) {
    OnePassOracle o(root,model,false);
    o.s.checkpoint_count=1;o.s.checkpoint_mib=1;o.s.vision_shard=model;o.s.vision_identity="single-slot projector";
    o.s.checkpoint_model_identity=checkpoint_models_fingerprint(model,"",model);
    std::filesystem::create_directories(root);
    const auto file=root/"cancel.dsi";
    constexpr uint64_t bytes=6*projection_dim*sizeof(float);
    cp::ProjectionCache cache(20*bytes);cp::ProjectionPreparation st;
    std::vector<int> old_keys(42),new_keys(42);
    for(int i=0;i<42;++i){old_keys[i]=i+1;new_keys[i]=i+101;}
    auto old_ids=bundle(file,old_keys);int encodes=0;
    ImageSpans old_spans;const int n=int(old_ids.size()),depth=(n-1)/4*4;
    const std::vector<int> marks{depth};
    {
        DiskCheckpoints disk(o.s);
        auto old=prepare_bundle(o,disk,cache,file,old_ids,encodes,st);
        require(old&&st.encoded==42,"old P projection fixture");old_spans=old->spans;
        disk.set_picture(old.get());disk.prepare_vision(o.s,old_ids,marks,[] {return true;});
        o.image_state(old_spans,n);PrefillCheckpointCapture c;
        semantic_pass(o,disk,old_ids,0,n,marks,[] {return true;});
        o.cold();require(disk.restore(o.s,old_ids,0,[] {return true;})==depth,"old P saved");
        o.check(depth);
        for(bool cancel_at_final:{false,true}) {
            auto new_ids=bundle(file,new_keys);require(new_ids==old_ids,"new images same placeholders");
            auto newer=prepare_bundle(o,disk,cache,file,new_ids,encodes,st);
            require(newer&&newer->spans!=old_spans,"different exact replacement rows");
            disk.set_picture(newer.get());o.cold();o.image_state(newer->spans,n);
            require(disk.restore(o.s,new_ids,0,[] {return true;})==0,"replacement cold miss");
            // Planning the new P under a one-slot quota MUST NOT evict
            // the older P or any of its projection dependencies.
            CacheDiagnostics diag;disk.describe(diag);diag.set_marks(marks);
            disk.prepare_vision(o.s,new_ids,marks,[] {return true;},&diag);
            require(diag.projection_planned_depth==depth&&diag.projection_persisted_depth==0,
                    "read-only image plan cannot claim published rows");
            const int end=cancel_at_final?n:depth;
            PrefillCheckpointCapture pending;
            semantic_pass(o,disk,new_ids,0,end,marks,[&]{return !cancel_at_final;},&diag);
            if(!cancel_at_final) {
                require(diag.mark_text(true).find(":captured_pending")!=std::string::npos,"completed interior capture not yet published");
                // The native serving cancellation path closes outstanding diagnostics.
                diag.vision_commit_status="cancelled_before_commit";
                diag.close_pending("cancelled_before_commit");
            }
            disk.describe(diag);
            require(diag.mark_text(true).find(":cancelled_before_commit")!=std::string::npos &&
                    diag.projection_persisted_depth==0&&diag.disk_evicted_now==0&&diag.projection_evicted_now==0 &&
                    std::string(diag.vision_commit_status)=="cancelled_before_commit",
                    "cancelled replacement reports no publication or eviction");
            // Cancellation after a completed boundary, before full prompt,
            // or immediately after tail success but before commit.
            disk.set_picture(nullptr);
            auto original=bundle(file,old_keys);
            cp::ProjectionCache restart(20*bytes);const int pre=encodes;
            auto recovered=prepare_bundle(o,disk,restart,file,original,encodes,st);
            require(recovered&&recovered->spans==old_spans&&encodes==pre&&st.disk==42,
                    "cancelled replacement must leave every original sidecar");
            disk.set_picture(recovered.get());o.cold();o.image_state(old_spans,n);
            require(disk.restore(o.s,original,0,[] {return true;})==depth,"cancelled replacement must leave old P");
            o.check(depth);
        }
        disk.set_picture(nullptr);
    }
    std::puts("Hy4 vision cancellation after read-only plan and completed partial/full prefill preserves previous one-slot P and all 42 projections");
}
void vision_nonfinite_case(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto file=root/"nan.dsi";auto ids=bundle(file,{1});
    std::ifstream in(file,std::ios::binary);auto images=pb::pictures(in,ids,[]{return true;});
    std::vector<uint8_t> source;std::string err;require(pb::source(in,images[0],source,err),"normalized finite fixture source");
    cp::ProjectionCache cache;cp::Store store(root/"cache",uint64_t{4}<<20,2);
    cp::ProjectionKey key;require(cp::projection_key("finite",source,key,[]{return true;}),"source key");
    auto bad=[](const std::vector<uint8_t>&,cp::ImageProjection& image,std::string&) {
        image.tokens=6;image.nx=3;image.ny=2;image.dim=projection_dim;
        image.rows.assign(6*projection_dim,1.f);image.rows[0]=std::numeric_limits<float>::quiet_NaN();return true;
    };
    cp::ProjectionPreparation stats;std::vector<cp::PreparedImageProjection> prepared;
    const auto poll=[] {return true;};
    require(!pb::prepare(cache,in,images,"finite",projection_dim,store.directory().string(),uint64_t{4}<<20,2,
        &store,poll,bad,100000,100000,false,true,prepared,stats,err),"nonfinite new projection rejected");
    auto infinite=[&](const std::vector<uint8_t>& src,cp::ImageProjection& image,std::string& why) {
        bad(src,image,why);image.rows[0]=std::numeric_limits<float>::infinity();return true;
    };
    require(!pb::prepare(cache,in,images,"finite",projection_dim,store.directory().string(),uint64_t{4}<<20,2,
        &store,poll,infinite,100000,100000,false,true,prepared,stats,err),"infinite new projection rejected");
    cp::ImageProjection poisoned;require(bad(source,poisoned,err)&&cp::projection_digest(poisoned,source,poisoned.digest,poll),
        "construct valid checksummed nonfinite legacy record");
    require(store.save_projection(key,poisoned,poll),"store synthetic invalid sidecar");
    int encoded=0;
    auto good=[&](const std::vector<uint8_t>& src,cp::ImageProjection& image,std::string& why){
        ++encoded;bad(src,image,why);image.rows[0]=2.f;return true;
    };
    require(pb::prepare(cache,in,images,"finite",projection_dim,store.directory().string(),uint64_t{4}<<20,2,
        &store,poll,good,100000,100000,false,true,prepared,stats,err)&&encoded==1&&stats.encoded==1,
        "nonfinite cached projection discarded and encoded afresh");
    require(prepared[0].rows&&(*prepared[0].rows)[0]==2.f,"finite canonical replacement only");
    require(!store.projection_conflicts(key,prepared[0].span.digest),"invalid projection file removed");
    std::puts("Hy4 vision rejects checksummed NaN/Inf projection rows on encode and native sidecar read");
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
    std::array<float,16> rebuilt{};
    idx.pooled={pools.data()};idx.pooled_132={rebuilt.data()};idx.cert132_enabled=true;
    idx.counters=counters.data();fake_idx=&idx;
    Geometry g;g.idx_key_dim=2;g.idx_kpool=4;
    DenseResidency dense; ForwardOptions fo;fo.cache=&kv;fo.dense=&dense;
    const std::string empty;
    std::filesystem::create_directories(root);
    const auto model=(root/"model.gguf").string();
    {std::ofstream f(model,std::ios::binary);f<<"synthetic model";}
    {
        const auto packdir=(root/"sample-pack").string();
        std::filesystem::create_directories(packdir);
        const auto tokenmap=std::filesystem::path(packdir)/"engram_token_map.bin";
        {std::ofstream f(tokenmap,std::ios::binary);f<<"abcd";}
        const auto first=checkpoint_models_fingerprint(model,empty,empty,empty,packdir);
        {std::ofstream f(tokenmap,std::ios::binary);f<<"efgh";}
        const auto next=checkpoint_models_fingerprint(model,empty,empty,empty,packdir);
        require(!first.empty()&&!next.empty()&&first!=next,"same-path pack token map replacement changes numerical identity");
    }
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
    {
        CacheDiagnostics timer;
        timer.finish_prefill(42.125,true);
        timer.first_output_ms=999.0; // lazy DFly load or sampling may occur here
        timer.finish_prefill(1000.0,false);
        require(timer.prefill_complete && timer.compute_ms==42.125 &&
                timer.save_line().find("first_output_ms=999.000")!=std::string::npos,"completed prefill is independent of first-output time");
        CacheDiagnostics cancelled;
        cancelled.computed=4096;cancelled.finish_prefill(233.5,false);
        require(!cancelled.prefill_complete && cancelled.compute_ms==233.5 &&
                cancelled.first_output_ms==-1 && cancelled.computed==4096,"partial cancellation has measured prompt-phase time but no first output");
    }
    auto poll=[] {return true;};
    {
        auto canonical=[](std::vector<std::string> raw,bool win) {
            std::vector<char*> vars;
            for(auto& text:raw)vars.push_back(text.data());
            vars.push_back(nullptr);
            std::vector<std::string> out;
            const bool valid=hy4_checkpoint_env(vars.data(),win,out);
            return std::pair{valid,out};
        };
        auto identity=[&](std::vector<std::string> raw,bool win) {
            auto [ok,values]=canonical(std::move(raw),win);
            require(ok,"canonical environment");
            cp::NumericalIdentity id;
            id.string("mock-hy4-model-and-vector");
            if(win)id.string(hy4_checkpoint_env_schema(true));
            for(auto& v:values)id.string(v);
            return id.bytes;
        };
        const std::string low="strata_hy4_flash_prefill_sparse=0",mixed="Strata_Hy4_Flash_Prefill_Sparse=0";
        const std::string high="STRATA_HY4_FLASH_PREFILL_SPARSE=0",different="strata_hy4_flash_prefill_sparse=1";
        require(identity({low},true)==identity({mixed},true) && identity({low},true)==identity({high},true) &&
                identity({low},true)!=identity({different},true),"Windows names folded but values distinct");
        require(identity({"hy4_flash_alias=AbC","strata_df_pdl=0"},true)!=
                identity({"HY4_FLASH_ALIAS=abc","STRATA_DF_PDL=0"},true),"values preserve case across aliases");
        require(canonical({high,low},true).first && identity({high,low},true)==identity({high},true) &&
                !canonical({high,different},true).first,"duplicate equal aliases collapse, conflicts disable store");
        require(identity({low},false)!=identity({high},false) && identity({low},false)==identity({different},false) &&
                *hy4_checkpoint_env_schema(false)=='\0',"Linux legacy case sensitivity and schema unchanged");
        // Old Windows behavior used the unsalted, case-sensitive raw
        // vector. Verify an existing real disk mark is a cold miss.
        auto w=s;w.checkpoint_dir=(root/"env-identity").string();
        w.checkpoint_identity=identity({low},false);
        {DiskCheckpoints disk(w);state(16);disk.save(w,ids,16,{16},poll);}
        w.checkpoint_identity=identity({low},true);
        {DiskCheckpoints disk(w);clear();require(disk.restore(w,ids,0,poll)==0,"old Windows identity cold miss");
            state(16);disk.save(w,ids,16,{16},poll);}
        w.checkpoint_identity=identity({mixed},true);
        {DiskCheckpoints disk(w);clear();require(disk.restore(w,ids,0,poll)==16,"restart with case-alias restores exact mark");}
        w.checkpoint_identity=identity({different},true);
        {DiskCheckpoints disk(w);clear();CacheDiagnostics d;require(disk.restore(w,ids,0,poll,&d)==0 && d.disk_files==2,
            "changed flag cold miss, both old files retained");}
        clear();
    }
    {
        DiskCheckpoints disk(s);require(disk.enabled(),"disk enable");
        DiskCheckpoints other(s);require(!other.enabled(),"exclusive ownership");
        CacheDiagnostics lock,save;other.describe(lock);disk.describe(save);
        require(std::string(lock.disk_store)=="locked","lock diagnostic is not a cache miss");
        save.set_marks({24,16,12,8});
        state(8);disk.save(s,ids,8,{24,16,12,8},poll,&save);
        require(save.mark_text(true).find("8:saved")!=std::string::npos,"save outcome");
        // Existing live donor ends at 17 (unpooled carry=1); its aligned reuse
        // is 16. L=16 and prior=12 both have intact SWA tags, even though no
        // checkpoint existed when these marks were originally evaluated.
        state(17);idx.carry=1;counters={1,4};kv.len=16;
        disk.save_available(s,ids,16,{24,16,12,8},poll,&save);
        require(idx.valid_pos==16 && idx.carry==0 && counters[0]==0,"live donor carry rewound");
        state(24);disk.save(s,ids,24,{24,16,12,8},poll,&save);
        disk.describe(save);
        require(save.disk_files==4 && save.disk_evicted_now==0 && save.mark_text(true)=="24:saved,16:saved,12:saved,8:saved","save summary");
        CacheDiagnostics d;
        require(disk.restore(s,ids,24,poll,&d)==24,"don't replace equal live prefix");
        require(std::string(d.disk_status)=="live_or_ram_wins" && d.disk_key_depth==24 && d.disk_attempted==0,"equal live depth reason");
    }
    clear();
    {
        DiskCheckpoints disk(s);CacheDiagnostics restart;disk.describe(restart);
        require(disk.restore(s,ids,0,poll,&restart)==24,"restart correct P");
        require(restart.disk_files==4 && restart.disk_key_matches==4 && restart.disk_exact_depth==24 &&
                restart.disk_restored==24 && restart.disk_attempted==1,"restart exact depth and counts");
        restart.reused=24;restart.prompt=32;
        require(restart.restore_line().find("recalc_planned=8")!=std::string::npos &&
                restart.restore_line().find(s.checkpoint_identity)==std::string::npos &&
                restart.restore_line().find(s.checkpoint_dir)==std::string::npos,"numeric-only diagnostic output");
        require(kv.len==24 && idx.valid_pos==24 && counters[1]==6,"committed positions");
        for(int i=0;i<6;++i)require(rebuilt[i]==pools[2*i],"derived certified indexer refreshed after disk read");
        for(int i=0;i<24;i++)require(global[i*2]==i+0.25f && rotary[i]==i+0.75f,"exact global");
        for(int i=16;i<24;i++)require(pos[i%8]==i && ring[(i%8)*2]==i+2.f,"exact wrapped ring");
        for(int i=0;i<12;i++)require(pools[i]==i+123.f,"exact pooled");
        auto edited=ids;edited[16]=999;
        CacheDiagnostics edit;clear();require(disk.restore(s,edited,0,poll,&edit)==16,"edit preceding assistant reuses L");
        require(edit.disk_deepest==24 && edit.disk_key_depth==16 && edit.disk_exact_depth==16,"edit disk match depth");
        auto older=ids;older[13]=999;
        clear();require(disk.restore(s,older,0,poll)==12,"materialized earlier mark");
        for(int i=9;i<12;++i)require(pos[i%8]==i,"earlier mark ring needed tags");
        for(int v:pos)require(v<12 || v==KvCache::kInvalidPos,"future tags invalidated");
        auto truncated=ids;truncated.resize(12);
        CacheDiagnostics trunc;clear();require(disk.restore(s,truncated,0,poll,&trunc)==8,"truncate older prefix");
        require(trunc.disk_eligible==1 && trunc.disk_restored==8,"truncation diagnostic");
        CacheDiagnostics cancel;clear();require(disk.restore(s,ids,0,[] {return false;},&cancel)==0,"cancel before transfer");
        require(std::string(cancel.disk_status)=="cancelled" && cancel.disk_attempted==0,"cancel reason");
    }
    // A changed identity cannot restore any snapshot. Test a corrupt payload
    // and fallback to the next valid shorter mark on a cold process.
    auto other=s;other.checkpoint_identity="changed vector";
    {DiskCheckpoints disk(other);CacheDiagnostics mismatch;clear();require(disk.restore(other,ids,0,poll,&mismatch)==0,"identity mismatch");
     require(std::string(mismatch.disk_status)=="identity_or_prefix_mismatch" && mismatch.disk_eligible==4 &&
             mismatch.disk_key_matches==0 && mismatch.disk_attempted==0,"name mismatch is not verified payload");}
    for(const auto& item:std::filesystem::directory_iterator(root/"strata-hy4-v2")) {
        if(item.path().filename().string().starts_with("mkv1-24-")) {
            std::fstream f(item.path(),std::ios::binary|std::ios::in|std::ios::out);
            f.seekg(-1,std::ios::end);char x;f.get(x);f.seekp(-1,std::ios::end);f.put(char(x^1));
        }
    }
    {DiskCheckpoints disk(s);CacheDiagnostics corrupt;clear();require(disk.restore(s,ids,0,poll,&corrupt)==16,"corrupt P fallback");require(reset_count==1,"invalidate partially uploaded payload");
     require(corrupt.disk_key_depth==24 && corrupt.disk_exact_depth==24 && corrupt.disk_restored==16 &&
             corrupt.disk_rejected==1 && corrupt.disk_last_failed_depth==24 &&
             std::string(corrupt.disk_failure)=="checksum_mismatch","corrupt payload and fallback diagnostics");}
    {auto q=s;q.checkpoint_dir=(root/"quota").string();q.checkpoint_count=1;
     DiskCheckpoints disk(q);CacheDiagnostics save;disk.describe(save);save.set_marks({8,16});
     state(8);disk.save(q,ids,8,{8},poll,&save);
     state(16);disk.save(q,ids,16,{16},poll,&save);disk.describe(save);
     require(save.disk_evictions==1 && save.disk_evicted_now==1 && save.disk_files==1,"observed quota eviction");
     auto old=ids;old.resize(12);CacheDiagnostics miss;disk.describe(miss);
     clear();require(disk.restore(q,old,0,poll,&miss)==0 && std::string(miss.disk_status)=="no_shorter_mark" &&
             miss.disk_evictions==1 && miss.disk_evicted_now==0,"observed eviction not claimed as historical miss cause");}
    {auto q=s;q.checkpoint_dir.clear();DiskCheckpoints disk(q);CacheDiagnostics d;disk.describe(d);
     require(std::string(d.disk_store)=="unconfigured","disabled store");}
    {auto q=s;q.checkpoint_identity.clear();DiskCheckpoints disk(q);CacheDiagnostics d;disk.describe(d);
     require(std::string(d.disk_store)=="unsupported_profile","unsupported profile store");}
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
        reset_live();SemanticConversationCache ram(parked?2:0,parked?2:0);
        if(parked) {
            require(ram.resume(ls,nullptr,original,{999999,999998},true)==0 && ram.parked_count()==1,"park actual SWA image");
            li.valid_pos=0;
            CacheDiagnostics d;
            require(ram.resume(ls,nullptr,{},next,true,{},{},&d)==988,"restore aligned older parked donor");
            require(d.ram_lcp==988 && d.ram_best==988 && std::string(d.source)=="ram","parked LCP and source");
            require(tags1[988%cap]==KvCache::kInvalidPos && tags2[988%cap]==KvCache::kInvalidPos,"parked restore invalidates future tags");
        } else {
            CacheDiagnostics d;
            require(ram.resume(ls,nullptr,original,next,true,{},{},&d)==988,"first 1000->988 edit retains exact SWA");
            require(d.live_lcp==988 && d.live_best==988 && std::string(d.source)=="live","live LCP and source");
        }
        append_one();auto live_ids=next;live_ids.resize(989);
        CacheDiagnostics d;
        require(ram.resume(ls,nullptr,live_ids,second,true,{},{},&d)==0,"second edit to 980: missing 469-471 must never hit live or parked");
        require(d.live_lcp==980 && d.live_aligned==980 && d.live_best==0 &&
                std::string(d.live_status)=="swa_gap" && std::string(d.source)=="none","raw LCP is not feasible SWA");
        require(livekv.len==0,"invalid SWA is reset before next request");
    }
    reset_live();tags2[480%cap]=KvCache::kInvalidPos;
    {SemanticConversationCache ram(0,0);require(ram.resume(ls,nullptr,original,next,true)==0,"hole in any ring rejects prefix");}
    reset_live();{
        SemanticConversationCache ram(0,0);const int before=sync_count;fail_sync=true;
        bool failed=false;try{(void)ram.resume(ls,nullptr,original,next,true);}catch(const std::runtime_error&){failed=true;}
        fail_sync=false;require(failed && sync_count>before,"checked truncate drain before returning usable prefix");
    }
    for(bool parked:{false,true}) {
        reset_live();ConversationCache stock(parked?2:0,parked?2:0);
        if(parked) {
            require(stock.resume(ls,nullptr,original,{999999,999998},true)==0,"stock park actual SWA image");
            li.valid_pos=0;
            require(stock.resume(ls,nullptr,{},next,true)==988,"stock parked exact first edit");
        } else {
            require(stock.resume(ls,nullptr,original,next,true)==988,"stock live exact first edit");
        }
        append_one();
        auto short_live=std::vector<int32_t>(next.begin(),next.begin()+989);
        require(stock.resume(ls,nullptr,short_live,second,true)==0,"stock second edit rejects missing 469–471 physical rows");
    }
    reset_live();tags2[480%cap]=KvCache::kInvalidPos;
    {ConversationCache stock(0,0);require(stock.resume(ls,nullptr,original,next,true)==0,"stock per-layer hole rejects prefix");}
    reset_live();{
        ConversationCache stock(0,0);
        ImageSpanHash a{900,40,1},b{900,40,1};a.digest[0]=1;b.digest[0]=2;
        require(stock.checkpoint_prompt_rings(ls,1000,original,{a}),"stock retains valid image prompt ring checkpoint");
        auto request=original;request.push_back(1);
        require(stock.resume(ls,nullptr,original,request,true,{b},{a})==0,"stock rejects A rings mixed with B sparse state despite same truncated hash");
    }
    reset_live();{
        // Stock Tier-2 A -> B -> edit A: B has the same absolute key positions, but
        // different KV values and legacy summaries. Neither may survive restoring A.
        std::vector<float> legacy_bounds(limit/4,-7.0f);
        std::vector<float> host_lat(2*limit,31.0f),host_pe(limit,43.0f);
        std::array<int32_t,4> old_l1={8,9,10,11};
        livekv.resident_streaming=true;
        livekv.res_l1_cells=4;livekv.res_l1_pos={old_l1.data(),nullptr,nullptr};
        livekv.host_kv_cmpr={host_lat.data(),nullptr,nullptr};livekv.host_k_pe={host_pe.data(),nullptr,nullptr};
        li.legacy_hmma_enabled=true;li.legacy_env.resize(1);li.legacy_env[0].pool_l2=legacy_bounds.data();
        // Keep cert132 off: these are specifically the legacy derived bounds on SM70/75.
        for(int p=0;p<250;++p)idx_rows[2*p]=float(p+79);
        ConversationCache stock(2,2);
        require(stock.resume(ls,nullptr,original,{999999,999998},true)==0,"park donor A with resident host KV");
        std::fill(idx_rows.begin(),idx_rows.end(),-7.0f);
        std::fill(host_lat.begin(),host_lat.end(),-8.0f);
        std::fill(host_pe.begin(),host_pe.end(),-9.0f);
        li.valid_pos=0;
        require(stock.resume(ls,nullptr,{},next,true)==988,"restore exact donor A from Tier-2 into B's device");
        require(host_lat[400]==31.0f && host_pe[200]==43.0f,"load exact resident host backing, not a CUDA alias");
        require(legacy_bounds[245]==324.0f,"legacy envelope rebuilt from exact restored keys");
        for(int tag:old_l1)require(tag==KvCache::kInvalidPos,"donor swap discards prior branch's cached L1 tags");
        li.legacy_hmma_enabled=false;li.legacy_env.clear();
        livekv.resident_streaming=false;livekv.res_l1_cells=0;livekv.res_l1_pos.clear();
        livekv.host_kv_cmpr.clear();livekv.host_k_pe.clear();
    }
    reset_live();{
        // E12 has only a compact resident host ring, not a linear archive of all sparse rows.
        // Tier 2/3 must not take it, while an in-place continuation remains reusable.
        livekv.ssd_spill=true;
        ConversationCache stock(2,2);
        require(stock.resume(ls,nullptr,original,next,true)==988,"SSD spill keeps valid live SWA reuse");
        require(stock.resume(ls,nullptr,original,{999999,999998},true)==0,"SSD spill never parks compact sparse rows");
        li.valid_pos=0;
        require(stock.resume(ls,nullptr,{},next,true)==0,"no incomplete SSD-spill donor exists");
        livekv.ssd_spill=false;
    }
    std::puts("Hy4 stock live/RAM parking repeated edit physical SWA, mixed-image and SSD spill ring oracle passed");
    std::puts("Hy4 production RAM adapter: repeated edits/live/parked/holes/per-block tags/checked stream completion passed");
    std::puts("Hy4 production disk adapter: append/edit/truncate/restart/ring/indexer/lock/identity/cancel/corruption/live carry/file replacement passed");
    one_pass_case(root/"one-pass-13k",model,false,0,13013,{13012,12984,11932,8332},3);
    one_pass_case(root/"one-pass-10k",model,true,0,10707,{10704,10684,7088},2);
    one_pass_case(root/"one-pass-76k",model,true,0,75901,{75900,75824,61616},0);
    one_pass_case(root/"one-pass-180k",model,false,160000,180017,{180016,180000,176384,174008,160532},0);
    one_pass_case(root/"one-pass-262k",model,true,180000,262129,{262128,260128,247296,220532,180012},0);
    tail_merge_case(root/"tail-merge",model);
    light_ring_case(root/"light-rings",model);
    cancelled_text_transaction(root/"text-transaction-cancel",model);
    cancelled_capture(root/"one-pass-cancel",model);
    vision_case(root/"vision-wide",model,96);
    vision_case(root/"vision-tight",model,1);
    vision_cancel_case(root/"vision-cancel",model);
    vision_nonfinite_case(root/"vision-nonfinite");
    std::puts("Hy4 production disk adapter: append/edit/truncate/restart/ring/indexer/lock/identity/cancel/corruption/live carry/file replacement and split-boundary marks passed");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
