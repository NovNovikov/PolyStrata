#include "ds4_pool.hpp"
#include "ds4_pcie.hpp"
#include "ds4_gguf_cpu.hpp"
#include "ds4_q10_cpu.hpp"
#include "strata/quant/types.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

using namespace strata::ds4;
namespace gg=strata::ds4::gguf;
namespace sq=strata::quant;
static void check(bool b,const char* why){if(!b){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}}
static LegacyMetricValue get(const LegacyDiagSnapshot& s,LegacyMetric m){return s[static_cast<unsigned>(m)];}
static bool empty(const LegacyDiagSnapshot& s){for(auto x:s)if(x.ns||x.calls||x.items)return false;return true;}
struct LayerFixture {
    int n_exp=5,rc_n=4,rc_base=5;
    std::vector<int> slot={1,0,5,-1,2};
    std::vector<int> rc_fill={-1,4,-1,-1},rc_land={-1,-1,7,-1},rc_exp={0,1,2,4};
    std::vector<unsigned> rc_stamp={9,1,2,6},hp_last={0,1,2,3,4};
    std::vector<float> heat={1,1,0,0,3},hp_heat={1,2,3,4,5};
};
static void victim_test(){
    LayerFixture l;
    check(legacy_permanent_victim(l)==0,"legacy permanent heat tie/ignore recent and nonresident");
    l.slot[0]=-1;check(legacy_permanent_victim(l)==1,"legacy permanent fallback");
    l.slot={-1,-1,5,-1,-1};check(legacy_permanent_victim(l)==-1,"no permanent candidate");
    check(legacy_recent_victim(l,[](int){return true;})==3,"oldest available excludes fill/landing");
    check(legacy_recent_victim(l,[](int e){return e!=4;})==0,"landing excludes routed expert");
    l.rc_exp[0]=-1;check(legacy_recent_victim(l,[](int){return true;})==0,"empty first");
    l.rc_fill[0]=1;l.rc_land[3]=3;check(legacy_recent_victim(l,[](int){return true;})==-1,"all slots owned");
}
static unsigned requested_mask(){
    auto on=[](const char* n){const char* v=std::getenv(n);return v&&std::strcmp(v,"1")==0;};
    return (on("DS4_LEGACY_EVICTION")?1u:0u)|(on("DS4_LEGACY_H_QUANT_SERIAL")?2u:0u)|(on("DS4_LEGACY_POOL_SPIN")?4u:0u);
}
static void calibration_test(){
    namespace p=strata::ds4::pcie;
    auto key=[](unsigned iq,unsigned legacy){return legacy_decode_key(p::cal_iq_key("model | GPU | g1",iq),legacy);};
    check(key(0,0)=="model | GPU | g1","default key exact");
    check(key(3,0)==p::cal_iq_key("model | GPU | g1",3),"old IQ namespace unchanged");
    auto file=(std::filesystem::temp_directory_path()/("ds4-legacy-cal-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+"-"+std::to_string(std::random_device{}())+".txt")).string();
    auto replace=[](const std::string&a,const std::string&b){
        std::error_code ec;std::filesystem::remove(b,ec);std::filesystem::rename(a,b,ec);return !ec;
    };
    for(unsigned iq=0;iq<8;++iq)for(unsigned legacy=0;legacy<8;++legacy){
        const auto k=key(iq,legacy);
        check(p::cal_get(file,k+" | lane").empty(),"namespace collision");
        p::cal_put(file,k+" | lane",(iq||legacy)?"on":"off",replace);
        p::cal_put(file,k+" | class",std::to_string(iq*8+legacy),replace);
    }
    for(unsigned iq=0;iq<8;++iq)for(unsigned legacy=0;legacy<8;++legacy){
        const auto k=key(iq,legacy);
        check(p::cal_get(file,k+" | lane")==((iq||legacy)?"on":"off"),"verdict isolation");
        check(p::cal_get(file,k+" | class")==std::to_string(iq*8+legacy),"class timing isolation");
    }
    std::remove(file.c_str());
}
static void pool_work(Pool& pool,bool evaluation,bool worker_only){
    std::array<std::atomic<int>,32> count{};
    const std::function<void(int)> f=[&](int i){count[(size_t)i].fetch_add(1);};
    pool.start(0,f,evaluation);pool.help();pool.wait();
    for(int k=0;k<32;++k){
        pool.start(32,f,evaluation);
        if(!worker_only)pool.help();
        pool.wait();
        for(auto& c:count)check(c.load()==k+1,"every job exactly once");
    }
}
static void h_quant(Pool* pool,int n,bool q10,bool evaluation){
    const int k=512;
    const auto at=q10?sq::Type::Q8_0:sq::Type::Q8_K;
    const size_t rb=sq::row_bytes(int(at),k),lb=q10?gg::q10_act_lut_bytes(k):0;
    const size_t stride=(lb+63u)&~size_t{63u};
    std::vector<float> x((size_t)k*n);
    for(size_t i=0;i<x.size();++i)x[i]=std::sin((float)i*0.17f);
    std::vector<uint8_t> v(rb*n),ref(rb*n),lut(stride*n+63),lref(stride*n+63);
    auto align=[](uint8_t* p){return (uint8_t*)(((uintptr_t)p+63u)&~uintptr_t{63u});};
    auto* lp=align(lut.data()); auto* lr=align(lref.data());
    auto quant=[&](int j,uint8_t* d,uint8_t* l){
        gg::iq_cpu_quant(int(at),x.data()+(size_t)j*k,k,d+(size_t)j*rb);
        if(q10)gg::q10_prepare_act_lut(d+(size_t)j*rb,k,l+(size_t)j*stride);
    };
    for(int i=0;i<n;++i)quant(i,ref.data(),lr);
    quantize_h_rows(pool,n,q10,legacy_decode_flags().h_quant_serial,evaluation,[&](int i){quant(i,v.data(),lp);});
    check(v==ref,"exact h-quant bytes");
    for(int i=0;i<n;++i)if(q10)check(std::memcmp(lp+i*stride,lr+i*stride,lb)==0,"exact Q1_0 LUT bytes");
}
int main(){
    const unsigned expect=requested_mask();
    check(legacy_decode_flags().mask()==expect,"requested legacy mask");
    victim_test();calibration_test();
    Pool pool(5,{},0);
    Pool spin(1,{},20000);
    Pool only_caller(0,{},200);
    std::vector<LayerFixture> layers(2);
    std::atomic<unsigned> clock{10};
    hot_history_tick(!legacy_decode_flags().eviction,clock,layers,0.98f,false);
    check(clock.load()==(legacy_decode_flags().eviction?10u:11u),"actual heat clock mode");
    check(layers[0].hp_heat[0]==(legacy_decode_flags().eviction?1.0f:0.98f),"actual heat update mode");
    pool_work(pool,false,true);
    h_quant(&pool,3,false,false);
    check(!legacy_decode_activity().load(),"startup is not positive evaluation");
    const auto base=legacy_diag_snapshot();
    check(empty(base),"startup diagnostic counters empty");
    {
        LegacyDiagRequest req;
        req.begin_decode(0);
        hot_history_tick(!legacy_decode_flags().eviction,clock,layers,0.98f,true);
        {
            LegacyHeatCount route(LegacyMetric::HeatRouteUpdates,!legacy_decode_flags().eviction);
            route.add();route.add();route.add();
            LegacyHeatCount adopt(LegacyMetric::HeatAdoptUpdates,!legacy_decode_flags().eviction);
            adopt.add();adopt.add();
        }
        h_quant(&pool,3,false,true);
        h_quant(&pool,3,true,true);
        h_quant(&pool,1,false,true);
        h_quant(nullptr,3,false,true);
        pool_work(pool,true,true);
        pool_work(spin,true,false);
        pool_work(only_caller,true,false);
        const auto d=legacy_diag_delta(base,legacy_diag_snapshot());
        if(legacy_diag_requested()){
            check(get(d,LegacyMetric::HeatTick).calls==(legacy_decode_flags().eviction?0u:1u),"only active heat counted");
            check(get(d,LegacyMetric::HeatRouteUpdates).items==(legacy_decode_flags().eviction?0u:3u),"routed metadata writes counted without clocks");
            check(get(d,LegacyMetric::HeatAdoptUpdates).items==(legacy_decode_flags().eviction?0u:2u),"adopted metadata writes counted without clocks");
            check(get(d,LegacyMetric::HQuantEligible).calls==1u&&get(d,LegacyMetric::HQuantEligible).items==3u,"eligible non-Q1 rows counted");
            check(get(d,LegacyMetric::HQuantPooled).calls==(legacy_decode_flags().h_quant_serial?1u:2u),"actual pooled h-quant");
            check(get(d,LegacyMetric::HQuantSerial).calls==(legacy_decode_flags().h_quant_serial?3u:2u),"actual serial h-quant");
            check(get(d,LegacyMetric::HPoolSubmit).calls==get(d,LegacyMetric::HQuantPooled).calls,"h-quant pool submission");
            check(get(d,LegacyMetric::HPoolWait).calls==get(d,LegacyMetric::HPoolSubmit).calls,"h-quant pool wait paired");
            check(get(d,LegacyMetric::PoolSubmit).calls==96u&&get(d,LegacyMetric::PoolWait).calls==96u,"pool batches exactly counted");
            check(get(d,LegacyMetric::PoolClaim).calls>=32u&&get(d,LegacyMetric::PoolClaim).calls<=64u,"worker-only first claim observed, no fake caller claim");
        }else check(empty(d),"diagnostic off no counters");
        // Scope exit without finish models a stopped/failed request.
    }
    const auto cancelled=legacy_diag_snapshot();
    check(!legacy_diag_active(),"cancel disables measurement");
    pool_work(pool,true,true);
    h_quant(&pool,3,false,true);
    check(empty(legacy_diag_delta(cancelled,legacy_diag_snapshot())),"idle not counted");
    {
        LegacyDiagRequest req;
        req.begin_decode(0);
        req.finish(0);
    }
    check(empty(legacy_diag_delta(cancelled,legacy_diag_snapshot())),"next empty request has no leaked measurements");
    check(legacy_decode_activity().load()==expect,"positive legacy modes");
    std::puts("DS4 legacy decode policy, pool, h-quant and diagnostic PASS");
}
