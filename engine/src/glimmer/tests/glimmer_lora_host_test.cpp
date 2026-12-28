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
// The initial vision-enabled engine and native reader shared this layout.
// LoRA-specific rank preservation must not append a descriptor field.
struct LegacyTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    int qtype;
    uint64_t offset;
};
static_assert(sizeof(GgufTensorInfo)==sizeof(LegacyTensorInfo));
static_assert(alignof(GgufTensorInfo)==alignof(LegacyTensorInfo));
template<class T> void add(Bytes& a,T v) {
    auto p=reinterpret_cast<const uint8_t*>(&v);
    a.insert(a.end(),p,p+sizeof v);
}
void text(Bytes& a,const std::string& s) {
    add(a,uint64_t(s.size())); a.insert(a.end(),s.begin(),s.end());
}
void align(Bytes& a,size_t n) { a.resize((a.size()+n-1)/n*n); }
struct Fixture {
    Bytes kv, ti, data;
    uint64_t nk=0, nt=0;
    size_t alignment=32;
    void str(const std::string& k,const std::string& v) {
        text(kv,k);add(kv,uint32_t(8));text(kv,v);++nk;
    }
    void f32(const std::string& k,float v) { text(kv,k);add(kv,uint32_t(6));add(kv,v);++nk; }
    void u32(const std::string& k,uint32_t v) {text(kv,k);add(kv,uint32_t(4));add(kv,v);++nk;}
    void tensor(const std::string& n,uint64_t x,uint64_t y,int type,float value,bool flatten=false,
                std::vector<uint64_t> trailing={}) {
        align(data,alignment);text(ti,n);add(ti,uint32_t(flatten?1:2+trailing.size()));add(ti,x);if(!flatten)add(ti,y);
        uint64_t elems=x*y;
        for(uint64_t axis:trailing) { add(ti,axis); elems*=axis; }
        add(ti,uint32_t(type));add(ti,uint64_t(data.size()));++nt;
        for(uint64_t i=0;i<elems;++i) {
            if(type==0)add(data,value);
            else if(type==1)add(data,strata::kernels::f16_from_f32(value));
            else { uint32_t f;std::memcpy(&f,&value,4);add(data,uint16_t(f>>16)); }
        }
    }
    void write(fs::path p) {
        Bytes h{'G','G','U','F'};add(h,uint32_t(3));add(h,nt);add(h,nk);
        h.insert(h.end(),kv.begin(),kv.end());h.insert(h.end(),ti.begin(),ti.end());align(h,alignment);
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
void pair(Fixture& f,const std::string& n,int i,int o,int rank,int type,float val,
          std::vector<uint64_t> trailing={}) {
    f.tensor(n+".lora_a",i,rank,type,val,false,trailing);
    f.tensor(n+".lora_b",rank,o,type,val,false,trailing);
}
template<class F> std::string rejection(F run) {
    try {run();} catch (const std::exception& e) {return e.what();}
    assert(false && "expected a rejection");
    return {};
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
        assert(a.sites>0); std::cout<<a.sites<<" sites loaded, embedding rank "<<a.embedding.rank<<"\n";return 0;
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
    const auto normal=GgufReader::open((dir/"rank1.gguf").string(),false);
    const auto full=GgufReader::open((dir/"rank1.gguf").string(),false,true);
    const std::string rank1_a="blk.0.attn_q.weight.lora_a";
    assert(normal.find_tensor(rank1_a)->dims==std::vector<uint64_t>({4}));
    assert(full.find_tensor(rank1_a)->dims==std::vector<uint64_t>({4,1}));
    assert(r1.sites==9 && r1.rank_max==1);
    for(const auto& l:r1.layers) assert(l.rank==1 && l.a.size()==4 && l.b.size()==6 && l.b[0]==1);
    // Current GGUF writers may preserve the two rightmost singleton axes.
    // The logical content and checkpoint identity must be unchanged, even
    // with an explicit, different valid data alignment.
    for(int rank:{1,2}) {
        auto padded=adapter();
        padded.alignment=64;
        padded.u32("general.alignment",64);
        for(int s=0;s<Sites;++s) pair(padded,"blk.0."+std::string(names[s])+".weight",
            4,6,rank,s%3==0?0:s%3==1?1:30,1,{1,1});
        pair(padded,"output.weight",4,6,rank,0,1,{1,1});
        padded.write(dir/"padded.gguf");
        const auto loaded=load(b,{{(dir/"padded.gguf").string(),rank==1?0.25f:0.5f}});
        assert(loaded.identity==(rank==1?r1.identity:a.identity));
        assert(loaded.sites==9 && loaded.rank_max==rank);
    }
    {
        auto short_file=adapter();
        const std::string target="blk.0.attn_output.weight";
        pair(short_file,target,4,6,1,1,1);
        short_file.write(dir/"short.gguf");
        const auto whole=fs::file_size(dir/"short.gguf");
        fs::resize_file(dir/"short.gguf",whole-1);
        const auto err=rejection([&]{return load(b,{{(dir/"short.gguf").string(),1.f}});});
        assert(err.find("Out-of-bounds GGUF tensor: "+target+".lora_b")!=std::string::npos);
        assert(err.find("short.gguf; file_bytes="+std::to_string(whole-1))!=std::string::npos);
        assert(err.find("data_start="+std::to_string(whole-44))!=std::string::npos);
        assert(err.find("alignment=32, tensor_offset=32, tensor_bytes=12, type=F16")!=std::string::npos);
        auto mapped=GgufReader::open((dir/"short.gguf").string(),true);
        size_t shard=0;
        const auto* t=mapped.find_tensor(target+".lora_b",&shard);
        assert(t && !mapped.shard(shard).tensor_ptr(*t));
        const auto vision_err=rejection([&]{
            mapped.shard(shard).checked_payload_bytes(*t,"mmproj tensor out of bounds: ");
        });
        assert(vision_err.find("mmproj tensor out of bounds: "+target+".lora_b")==0);
        assert(vision_err.substr(vision_err.find(" ("))==err.substr(err.find(" (")));
    }
    auto zero=load(b,{{(dir/"a.gguf").string(),0.0f}}); assert(!zero.sites&&zero.identity!=a.identity);
    auto neg=load(b,{{(dir/"a.gguf").string(),-0.5f}}); assert(neg.layers[0].b[0]==-1&&neg.identity!=a.identity);
    auto stack=load(b,{{(dir/"a.gguf").string(),0.5f},{(dir/"a.gguf").string(),1.0f}});
    auto swap=load(b,{{(dir/"a.gguf").string(),1.0f},{(dir/"a.gguf").string(),0.5f}});
    assert(stack.identity!=swap.identity&&stack.layers[0].rank==4);
    assert(stack.layers[0].b[0]==1&&stack.layers[0].b[2]==2);
    {
        const std::string n="token_embd.weight";
        auto embed_fixture=[&](int rank, float origin, const fs::path& path) {
            auto f=adapter();
            auto factor=[&](const std::string& name, int rows, float step) {
                f.tensor(name,rank,rows,0,0,false,{1,1});
                const size_t start=f.data.size()-size_t(rank)*rows*sizeof(float);
                for (int i=0;i<rows*rank;++i) {
                    const float x=origin+float(i)*step;
                    std::memcpy(f.data.data()+start+size_t(i)*sizeof(x),&x,sizeof(x));
                }
            };
            factor(n+".lora_a",6,0.125f);
            factor(n+".lora_b",4,-0.0625f);
            f.write(path);
        };
        embed_fixture(1,0.25f,dir/"emb1.gguf");
        embed_fixture(2,-0.375f,dir/"emb2.gguf");
        const auto p1=(dir/"emb1.gguf").string(), p2=(dir/"emb2.gguf").string();
        auto e=load(b,{{p1,0.5f},{p2,-0.5f}});
        assert(e.count==2 && e.sites==1 && e.embedding.rank==3);
        assert(e.bytes==uint64_t(6+4)*3*sizeof(float));
        assert(e.embedding.vocab==6 && e.embedding.hidden==4);
        assert(!e.covers(head(1))); // shared base tensor does not tie LoRA sites
        for (int id=-1; id<7; ++id) {
            const int tok=id<0||id>=6?0:id;
            float row[4]={1.0f,-2.0f,3.0f,4.0f};
            float expected[4];
            for(int j=0;j<4;++j) {
                // Independent sum over each adapter, using original unscaled factors.
                const double r1=(0.25+tok*0.125)*(0.25-j*0.0625);
                double r2=0;
                for(int k=0;k<2;++k)
                    r2+=(-0.375+(2*tok+k)*0.125)*(-0.375-(2*j+k)*0.0625);
                expected[j]=float(double(row[j])+2*r1-r2);
            }
            e.embedding.add_row(id,row);
            for (int j=0;j<4;++j) assert(std::abs(row[j]-expected[j])<1e-6f);
        }
        auto both=load(b,{{p1,0.5f},{(dir/"a.gguf").string(),0.5f}});
        assert(both.sites==10 && both.embedding.rank==1 && both.covers(head(1)));
        auto zero=load(b,{{p1,0.f}});
        float row[4]={-0.f,1.f,2.f,3.f}, orig[4];
        std::memcpy(orig,row,sizeof(row));
        zero.embedding.add_row(1,row);
        assert(!zero.sites && !zero.embedding.rank && std::memcmp(orig,row,sizeof(row))==0);
        const auto rev=load(b,{{p2,-0.5f},{p1,0.5f}});
        assert(rev.identity!=e.identity);
        auto bad=adapter();
        bad.tensor(n+".lora_a",2,4,0,1); // ordinary linear layout, not a token table
        bad.tensor(n+".lora_b",2,4,0,1);
        bad.write(dir/"bad-embed.gguf");
        assert(rejection([&]{return load(b,{{(dir/"bad-embed.gguf").string(),1.0f}});})
               .find("incompatible LoRA shape "+n)!=std::string::npos);
    }
    auto changed=adapter();pair(changed,"blk.0.attn_q.weight",4,6,2,0,2.0f);changed.write(dir/"changed.gguf");
    auto diff=load(b,{{(dir/"changed.gguf").string(),0.5f}});assert(diff.identity!=a.identity);
    for(int test=0;test<7;++test) {
        auto invalid=adapter();
        if(test==0)pair(invalid,"blk.0.attn_norm.weight",4,6,2,0,1);
        if(test==1)pair(invalid,"blk.0.attn_q.weight",5,6,2,0,1);
        if(test==2)invalid.tensor("blk.0.attn_q.weight.lora_a",4,2,0,1);
        if(test==3)pair(invalid,"blk.0.attn_q.weight",4,6,2,0,std::numeric_limits<float>::quiet_NaN());
        if(test==4) {
            invalid.tensor("blk.0.attn_q.weight.lora_a",4,1,0,1,true); // true 1D tensor, not a rank-one matrix
            invalid.tensor("blk.0.attn_q.weight.lora_b",1,6,0,1);
        }
        if(test==5)pair(invalid,"blk.0.attn_q.weight",4,6,1,0,1,{1,2}); // not a matrix
        if(test==6)pair(invalid,"blk.0.attn_q.weight",4,6,1,0,1,{1,1,1}); // invalid GGUF rank
        invalid.write(dir/"invalid.gguf");
        (void)rejection([&]{return load(b,{{(dir/"invalid.gguf").string(),0.f}});});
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
    std::cout<<"Muse GGUF LoRA all eight sites, input embeddings and tied head, dtype, stack, scale, identity, padded rank and truncation checks passed\n";
}
