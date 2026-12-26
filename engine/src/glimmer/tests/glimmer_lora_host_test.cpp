#undef NDEBUG
#include "glimmer_lora.hpp"
#include "glimmer_planner.hpp"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

using namespace strata::glimmer;
namespace fs = std::filesystem;
using Bytes=std::vector<uint8_t>;
template<class T> void add(Bytes& a,T v) {
    auto p=reinterpret_cast<const uint8_t*>(&v);
    a.insert(a.end(),p,p+sizeof v);
}
void text(Bytes& a,const std::string& s) {
    add(a,uint64_t(s.size())); a.insert(a.end(),s.begin(),s.end());
}
void align(Bytes& a) { a.resize((a.size()+31)/32*32); }
struct Fixture {
    Bytes kv, ti, data;
    uint64_t nk=0, nt=0;
    void str(const std::string& k,const std::string& v) {
        text(kv,k);add(kv,uint32_t(8));text(kv,v);++nk;
    }
    void f32(const std::string& k,float v) { text(kv,k);add(kv,uint32_t(6));add(kv,v);++nk; }
    void u32(const std::string& k,uint32_t v) {text(kv,k);add(kv,uint32_t(4));add(kv,v);++nk;}
    void tensor(const std::string& n,uint64_t x,uint64_t y,int type,float value,bool flatten=false) {
        align(data);text(ti,n);add(ti,uint32_t(flatten?1:2));add(ti,x);if(!flatten)add(ti,y);add(ti,uint32_t(type));
        add(ti,uint64_t(data.size()));++nt;
        for(uint64_t i=0;i<x*y;++i) {
            if(type==0)add(data,value);
            else if(type==1)add(data,strata::kernels::f16_from_f32(value));
            else { uint32_t f;std::memcpy(&f,&value,4);add(data,uint16_t(f>>16)); }
        }
    }
    void write(fs::path p) {
        Bytes h{'G','G','U','F'};add(h,uint32_t(3));add(h,nt);add(h,nk);
        h.insert(h.end(),kv.begin(),kv.end());h.insert(h.end(),ti.begin(),ti.end());align(h);
        std::ofstream out(p,std::ios::binary);
        out.write(reinterpret_cast<const char*>(h.data()),h.size());
        out.write(reinterpret_cast<const char*>(data.data()),data.size());
        assert(out.good());
    }
};
Fixture adapter() {
    Fixture f; f.str("general.architecture","muse-glimmer");f.str("general.type","adapter");
    f.str("adapter.type","lora");f.f32("adapter.lora.alpha",4.0f);return f;
}
void pair(Fixture& f,const std::string& n,int i,int o,int rank,int type,float val) {
    f.tensor(n+".lora_a",i,rank,type,val);
    f.tensor(n+".lora_b",rank,o,type,val);
}
template<class F> void rejects(F run) {
    bool rejected=false;try {run();} catch (const std::exception&) {rejected=true;} assert(rejected);
}
int main(int argc,char** argv) {
    using namespace muse_lora;
    {
        AtomicOwner first, second;
        assert(first.acquire());
        assert(!first.acquire());   // same instance
        assert(!second.acquire());  // same thread, distinct instance
        std::thread release([&] {first.release();});
        release.join();             // ownership can be released by a different thread
        assert(second.acquire());
        second.release();
        assert(first.acquire());
    }                              // destructor is also a release
    { AtomicOwner after; assert(after.acquire()); }
    if(argc==3) {
        auto a=load(GgufReader::open(argv[1],false),{{argv[2],1.0f}});
        assert(a.sites>0); std::cout<<a.sites<<" sites loaded\n";return 0;
    }
    const auto dir=fs::temp_directory_path()/("muse-lora-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Guard {fs::path p;~Guard(){std::error_code e;fs::remove_all(p,e);}} guard{dir};
    Fixture base; base.str("general.architecture","muse-glimmer");base.u32("muse-glimmer.block_count",1);
    auto f=adapter();
    for(int s=0;s<Sites;++s) {
        const std::string n="blk.0."+std::string(names[s])+".weight";
        base.tensor(n,4,6,0,0);
        pair(f,n,4,6,2,s%3==0?0:s%3==1?1:30,1.0f);
    }
    base.tensor("token_embd.weight",4,6,0,0); // tied head accepted as output.weight
    pair(f,"output.weight",4,6,2,0,1.0f);
    base.write(dir/"base.gguf");f.write(dir/"a.gguf");
    fs::copy_file(dir/"a.gguf",dir/"same.gguf");
    const auto b=GgufReader::open((dir/"base.gguf").string(),false);
    auto a=load(b,{{(dir/"a.gguf").string(),0.5f}});
    auto same=load(b,{{(dir/"same.gguf").string(),0.5f}});
    assert(a.identity==same.identity&&a.sites==9&&a.ffn(0)&&a.rank_max==2);
    for(const auto& l:a.layers) {
        assert(l.rank==2&&l.n_in==4&&l.n_out==6);
        for(float x:l.a)assert(x==1.0f);
        for(float x:l.b)assert(x==1.0f); // alpha/r * 0.5
    }
    auto rankone=adapter();
    for(int s=0;s<Sites;++s) pair(rankone,"blk.0."+std::string(names[s])+".weight",4,6,1,s%3==0?0:s%3==1?1:30,1);
    pair(rankone,"output.weight",4,6,1,0,1);
    rankone.write(dir/"rank1.gguf");
    auto r1=load(b,{{(dir/"rank1.gguf").string(),0.25f}});
    assert(r1.sites==9 && r1.rank_max==1);
    for(const auto& l:r1.layers) assert(l.rank==1 && l.a.size()==4 && l.b.size()==6 && l.b[0]==1);
    auto zero=load(b,{{(dir/"a.gguf").string(),0.0f}}); assert(!zero.sites&&zero.identity!=a.identity);
    auto neg=load(b,{{(dir/"a.gguf").string(),-0.5f}}); assert(neg.layers[0].b[0]==-1&&neg.identity!=a.identity);
    auto stack=load(b,{{(dir/"a.gguf").string(),0.5f},{(dir/"a.gguf").string(),1.0f}});
    auto swap=load(b,{{(dir/"a.gguf").string(),1.0f},{(dir/"a.gguf").string(),0.5f}});
    assert(stack.identity!=swap.identity&&stack.layers[0].rank==4);
    assert(stack.layers[0].b[0]==1&&stack.layers[0].b[2]==2);
    auto changed=adapter();pair(changed,"blk.0.attn_q.weight",4,6,2,0,2.0f);changed.write(dir/"changed.gguf");
    auto diff=load(b,{{(dir/"changed.gguf").string(),0.5f}});assert(diff.identity!=a.identity);
    for(int test=0;test<5;++test) {
        auto invalid=adapter();
        if(test==0)pair(invalid,"blk.0.attn_norm.weight",4,6,2,0,1);
        if(test==1)pair(invalid,"blk.0.attn_q.weight",5,6,2,0,1);
        if(test==2)invalid.tensor("blk.0.attn_q.weight.lora_a",4,2,0,1);
        if(test==3)pair(invalid,"blk.0.attn_q.weight",4,6,2,0,std::numeric_limits<float>::quiet_NaN());
        if(test==4) {
            invalid.tensor("blk.0.attn_q.weight.lora_a",4,1,0,1,true); // true 1D tensor, not a rank-one matrix
            invalid.tensor("blk.0.attn_q.weight.lora_b",1,6,0,1);
        }
        invalid.write(dir/"invalid.gguf");
        rejects([&]{return load(b,{{(dir/"invalid.gguf").string(),0.f}});});
    }
    GlimmerPlacementRequest req;
    req.n_gpus=1;req.sm_major=8;req.sm_minor=9;req.vram_bytes[0]=48ull*kGiB;
    req.output_weight_qtype=8;
    req.requested_ctx=4096;
    req.layer_ffn_bytes.fill(200ull*kMiB);
    req.layer_non_ffn_bytes.fill(50ull*kMiB);
    assert(plan_glimmer_placement(req).enable_bitplane_head);
    req.allow_bitplane_head=false;
    assert(!plan_glimmer_placement(req).enable_bitplane_head);
    std::cout<<"Muse GGUF LoRA all eight sites and tied head, dtype, stack, scale, identity and reject checks passed\n";
}
