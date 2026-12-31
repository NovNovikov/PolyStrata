#include "ds4_gguf_cpu.hpp"
#include "ds4_pcie.hpp"
#include "strata/quant/types.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <array>
#include <filesystem>
#include <thread>
#include <vector>

namespace gg=strata::ds4::gguf;
namespace sq=strata::quant;
using sq::Type;
using Rows=std::vector<std::vector<float>>;
static void check(bool ok,const char* why) { if(!ok){ std::fprintf(stderr,"FAIL: %s\n",why); std::exit(1); } }
static std::mt19937 rng(12345);
static float rf(){return (int(rng()%2047)-1023)/1024.f;}
static std::vector<uint8_t> weights(Type ty,int k,int rows) {
    auto info=sq::type_info(ty);
    std::vector<uint8_t> x(sq::row_bytes(int(ty),k)*rows);
    for(auto& b:x)b=uint8_t(rng());
    for(size_t i=0;i<x.size();i+=info->bytes){
        auto h=strata::kernels::f16_from_f32(rf()*.03f);
        if(ty==Type::IQ1_M) {
            for(int j=0;j<4;++j) {
                uint16_t q;
                std::memcpy(&q,x.data()+i+48+2*j,2);
                q=uint16_t((q&0xfff)|(((h>>(4*j))&15)<<12));
                std::memcpy(x.data()+i+48+2*j,&q,2);
            }
        } else std::memcpy(x.data()+i,&h,2);
    }
    return x;
}
static std::vector<std::vector<uint8_t>> acts(int k,int nt,bool extreme) {
    std::vector<std::vector<uint8_t>> v(nt,std::vector<uint8_t>(sq::row_bytes(int(Type::Q8_K),k)));
    std::vector<float> x(k);
    for(int t=0;t<nt;++t) {
        for(auto& s:x)s=rf();
        gg::iq_cpu_quant(int(Type::Q8_K),x.data(),k,v[t].data());
        if(extreme) {
            for(int b=0;b<k/256;++b) {
                auto* raw=v[t].data()+b*sq::kBlockQ8_K;
                auto* qs=(int8_t*)(raw+4);
                qs[(t+b)%256]=-128;
                for(int j=0;j<16;++j){
                    int16_t sum=0; for(int z=0;z<16;++z)sum+=qs[16*j+z];
                    std::memcpy(raw+260+2*j,&sum,2);
                }
            }
        }
    }
    return v;
}
static void oracle(Type ty,const uint8_t* w,size_t rb,int k,const void* const* a,int nt,float* const* y,int r0,int r1) {
    auto ar=sq::default_arith();
    auto* dot=sq::checked_dot_kernel(ty,ar);
    auto* mt=sq::dot_mt_kernel(ty,ar);
    auto* x4=sq::dot_x4_kernel(ty,ar);
    check(dot&&dot->fn,"oracle dot not available");
    if(nt>=2&&mt&&mt->fn){mt->fn(k,w,rb,a,nt,y,r0,r1,1.f);return;}
    if(nt==1&&x4&&x4->fn){
        int r=r0; for(;r+4<=r1;r+=4)x4->fn(k,y[0]+r,w+(size_t)r*rb,rb,a[0]);
        for(;r<r1;++r)dot->fn(k,&y[0][r],w+(size_t)r*rb,a[0]);
        return;
    }
    for(int r=r0;r<r1;++r)for(int t=0;t<nt;++t)dot->fn(k,&y[t][r],w+(size_t)r*rb,a[t]);
}
static std::vector<float*> ptrs(Rows& r) {
    std::vector<float*> p;for(auto& x:r)p.push_back(x.data());return p;
}
static void equal(const Rows&a,const Rows&b,const char* label,Type tg,Type td,int k,int nt) {
    for(size_t t=0;t<a.size();++t)for(size_t r=0;r<a[t].size();++r)if(std::memcmp(&a[t][r],&b[t][r],4)!=0) {
        std::fprintf(stderr,"FAIL %s tg=%d td=%d dim=%d nt=%d pos=%zu/%zu %a vs %a\n",label,int(tg),int(td),k,nt,t,r,a[t][r],b[t][r]);
        std::exit(1);
    }
}
static void run(Type tg,Type td,int e,int f,int nt,bool extreme,bool bench,bool evaluation=true,bool concurrent=false) {
    gg::IqCpu fmt;std::string err;
    check(gg::iq_cpu_fmt(int(tg),int(td),e,f,fmt,err),"format");
    auto g=weights(tg,e,f),u=weights(tg,e,f),d=weights(td,f,e);
    auto x=acts(e,nt,extreme);
    std::vector<const void*> ap(nt);for(int t=0;t<nt;++t)ap[t]=x[t].data();
    const float limit = extreme ? 0.f:7.f;
    const int rb_test=64;
    Rows h(nt,std::vector<float>(f,991.f)),ref=h,ur=h;
    auto hp=ptrs(h),rp=ptrs(ref),up=ptrs(ur);
    // Production CPU workers write disjoint absolute row intervals in each NUMA-local matrix.
    auto ranges=[&](int first,int end,auto fn){
        if(!concurrent) { for(int r=first;r<end;r+=rb_test) fn(r,std::min(r+rb_test,end)); return; }
        std::array<std::thread,6> threads;
        for(int w=0;w<6;++w)threads[w]=std::thread([&,w]{
            for(int r=first+w*rb_test;r<end;r+=6*rb_test)fn(r,std::min(r+rb_test,end));
        });
        for(auto& t:threads)t.join();
    };
    auto native_gu=[&]{ranges(1,f-2,[&](int r,int hi){gg::iq_cpu_gate_up(fmt,g.data(),u.data(),ap.data(),nt,hp.data(),r,hi,limit,evaluation);});};
    auto ref_gu=[&]{
        for(int r=1;r<f-2;r+=rb_test){
            oracle(tg,g.data(),fmt.gu_row,e,ap.data(),nt,rp.data(),r,std::min(r+rb_test,f-2));
            oracle(tg,u.data(),fmt.gu_row,e,ap.data(),nt,up.data(),r,std::min(r+rb_test,f-2));
        }
        for(int t=0;t<nt;++t)for(int r=1;r<f-2;++r){
            float a=ref[t][r],b=ur[t][r];
            if(limit>0){a=a<limit?a:limit;b=b<-limit?-limit:b>limit?limit:b;}
            ref[t][r]=a/(1.f+std::exp(-a))*b;
        }
    };
    ref_gu();native_gu();equal(h,ref,"gate/up",tg,td,e,nt);
    std::vector<std::vector<uint8_t>> hq(nt,std::vector<uint8_t>(fmt.h_bytes));
    for(int t=0;t<nt;++t){gg::iq_cpu_quant(fmt.d_act,h[t].data(),f,hq[t].data());ap[t]=hq[t].data();}
    Rows y(nt,std::vector<float>(e,991.f)),ry=y;auto yp=ptrs(y),yp2=ptrs(ry);
    // Compare the actual down call including tails and nonzero row offsets.
    auto native_dn=[&]{ranges(3,e-1,[&](int r,int hi){gg::iq_cpu_down(fmt,d.data(),ap.data(),nt,yp.data(),r,hi,evaluation);});};
    auto ref_dn=[&]{for(int r=3;r<e-1;r+=rb_test)oracle(td,d.data(),fmt.d_row,f,ap.data(),nt,yp2.data(),r,std::min(r+rb_test,e-1));};
    ref_dn();native_dn();equal(y,ry,"down",tg,td,e,nt);
    if(bench) {
        auto time=[&](auto fn){auto t0=std::chrono::steady_clock::now();for(int i=0;i<5;++i)fn();return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/5;};
        // Half-batch warmup / A-B-B-A with identical weights and inputs.
        const double a=time(ref_dn),b=time(native_dn),b2=time(native_dn),a2=time(ref_dn);
        for(int t=0;t<nt;++t)ap[t]=x[t].data();
        const double ga=time(ref_gu),gb=time(native_gu),gb2=time(native_gu),ga2=time(ref_gu);
        std::printf("bench tg=%d td=%d E=%d FF=%d nt=%d GU ms %.4f/%.4f DN ms %.4f/%.4f (oracle/native)\n",int(tg),int(td),e,f,nt,(ga+ga2)*.5,(gb+gb2)*.5,(a+a2)*.5,(b+b2)*.5);
    }
}
static bool eligible(Type ty) {
    auto* k=sq::checked_dot_kernel(ty,sq::default_arith());
    return k && k->arith==sq::Arith::Avx2 && k->isa==sq::Isa::Avx2;
}
static unsigned expected_mask() {
    auto on=[](const char* n){const char* v=std::getenv(n);return v&&std::strcmp(v,"1")==0;};
    return (on("DS4_CPU_IQ_GATE_FUSE")&&(eligible(Type::IQ1_M)||eligible(Type::IQ1_S))?1u:0u)
         | (on("DS4_CPU_IQ1M_RANGE")&&eligible(Type::IQ1_M)?2u:0u)
         | (on("DS4_CPU_IQ2S_BATCH")&&eligible(Type::IQ2_S)?4u:0u);
}
static void calibration_keys() {
    namespace p=strata::ds4::pcie;
    // Real persistence functions, with independent classes and whole-device verdicts.
    const std::string file=(std::filesystem::temp_directory_path()/("ds4-iq-cal-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+"-"+std::to_string(std::random_device{}())+".txt")).string();
    auto replace=[](const std::string& a,const std::string& b){
        std::error_code ec;
        std::filesystem::remove(b,ec);
        std::filesystem::rename(a,b,ec);
        return !ec;
    };
    auto key=[](unsigned m){return p::cal_iq_key("model | GPU | g1",m);};
    auto lane=[&](unsigned m){return key(m)+" | lane";};
    auto cls=[&](unsigned m){return key(m)+" | IQ1_M/IQ1_M/IQ2_S | 6 threads, 2 readers";};
    check(key(0)=="model | GPU | g1","legacy zero timing key");
    p::cal_put(file,lane(0),"off",replace);
    p::cal_put(file,cls(0),"0.08 0 0.4 0 0.003 3",replace);
    for(unsigned m=1;m<=7;++m){
        check(p::cal_get(file,lane(m)).empty()&&p::cal_get(file,cls(m)).empty(),"enabled mask may not reuse old calibration");
        p::cal_put(file,lane(m),"on",replace);
        p::cal_put(file,cls(m),std::to_string(0.9+m*0.1)+" 0 0.4 0 0.003 3",replace);
    }
    for(unsigned m=0;m<=7;++m){
        check(p::cal_get(file,lane(m))==(m?"on":"off"),"whole-device off/on isolation");
        p::Costs c;
        auto vals=p::cal_get(file,cls(m));
        check(std::sscanf(vals.c_str(),"%lf %lf %lf %lf %lf %lf",&c.c,&c.oc,&c.p,&c.op,&c.g,&c.disk)==6,"class timing persisted");
        check(std::abs(c.c-(m?0.9+m*0.1:0.08))<1e-8,"isolated class timing");
        check((p::split(c,3,0,3)!=0)==(m!=0),"placement can differ with independent timing");
    }
    // Changing a measured verdict cannot overwrite another arm on restart.
    p::cal_put(file,lane(7),"off",replace);
    check(p::cal_get(file,lane(0))=="off"&&p::cal_get(file,lane(1))=="on"&&p::cal_get(file,lane(7))=="off","verdict write isolation");
    std::remove(file.c_str());
}
int main(int argc,char** argv){
    using T=Type;
    const bool bench=argc>1&&std::strcmp(argv[1],"--bench")==0;
    const unsigned expect=expected_mask();
    check(gg::gg_cpu_iq_experiment_mask()==expect,"effective timing mask");
    calibration_keys();
    for(int nt:{1,3}){
        run(T::IQ1_M,T::IQ1_M,512,512,nt,false,false,false);
        run(T::IQ1_S,T::IQ2_S,512,512,nt,false,false,false);
        run(T::IQ2_S,T::IQ2_S,512,512,nt,false,false,false);
    }
    check(gg::gg_cpu_iq_used(false,false)==expect,"startup single dispatch mask");
    check(gg::gg_cpu_iq_used(false,true)==(expect&5u),"startup multi dispatch mask");
    check(!gg::gg_cpu_iq_used(true,false)&&!gg::gg_cpu_iq_used(true,true),"startup is not evaluation");
    for(auto tg:{T::IQ1_S,T::IQ1_M,T::IQ2_S,T::IQ2_XXS})
        for(auto td:{T::IQ1_M,T::IQ2_S,T::IQ1_S,T::IQ2_XXS})
            for(int nt:{1,2,3,4,5,8,9})
                for(bool ex:{false,true})run(tg,td,256,512,nt,ex,false);
    for(int nt:{1,3,5})for(auto tg:{T::IQ1_M,T::IQ2_S,T::IQ1_S})run(tg,T::IQ2_S,5120,2304,nt,false,bench);
    for(int nt:{1,3})run(T::IQ1_M,T::IQ1_M,5120,2304,nt,false,bench);
    for(auto ty:{T::IQ1_M,T::IQ1_S,T::IQ2_S,T::IQ2_XXS}){
        const auto generic=sq::ds4_iq_ops(ty,sq::Arith::Generic);
        check(!generic.rows&&!generic.gate_up,"generic fallback");
    }
    // Odd counts, fallback prep >64 blocks and nt>64 (small row count to bound test).
    run(T::IQ1_M,T::IQ1_S,16640,256,1,true,false);
    run(T::IQ1_S,T::IQ1_M,256,256,65,false,false);
    // Six worker tasks independently write disjoint rows, like the production pool.
    for(int nt:{1,5})run(T::IQ1_M,T::IQ2_S,5120,2304,nt,false,false,true,true);
    check(gg::gg_cpu_iq_used(true,false)==expect,"evaluation single dispatch mask");
    check(gg::gg_cpu_iq_used(true,true)==(expect&5u),"evaluation multi dispatch mask");
    std::puts("DS4 CPU IQ expert lane parity PASS");
}
