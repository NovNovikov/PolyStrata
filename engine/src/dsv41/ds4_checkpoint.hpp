#pragma once
#include "../glimmer/glimmer_checkpoint.hpp"
#include <map>
#include <set>
#include <sstream>
#if !defined(_WIN32)
extern char **environ;
#endif

namespace strata::ds4::semantic {
namespace ck = strata::glimmer::checkpoint;
using Key = ck::ProjectionKey;

struct Options {
    std::string dir;
    uint64_t mib=32768;
    size_t files=32;
};

inline std::string digest(const std::string& value) {
    ck::Sha256 sha;
    sha.update(value.data(),value.size());
    const auto out=sha.final();
    return std::string(reinterpret_cast<const char*>(out.data()),out.size());
}

inline std::string environment() {
    std::map<std::string,std::string> vars;
#if defined(_WIN32)
    auto env=GetEnvironmentStringsA();
    if (!env) return {};
    for (const char* p=env;*p;p+=std::strlen(p)+1) {
#else
    for (auto pp=::environ; pp && *pp; ++pp) {
        const char* p=*pp;
#endif
        std::string kv(p);
        const auto n=kv.find('=');
        if(n==std::string::npos) continue;
        auto name=kv.substr(0,n);
#ifdef _WIN32
        for(char& c:name)if(c>='a'&&c<='z')c=char(c-'a'+'A');
#endif
        const std::string value=kv.substr(n+1);
        // Only these exact "1" opt-ins are normalized. A disabled
        // option is numerically identical to absent. The host-clock diagnostic
        // changes neither model arithmetic nor stored state; timing variation
        // is already permitted by the adaptive lane and loaded-layout identity.
        if(name=="DS4_LEGACY_DIAG") continue;
        if((name=="DS4_LEGACY_EVICTION" || name=="DS4_LEGACY_H_QUANT_SERIAL" || name=="DS4_LEGACY_POOL_SPIN" ||
            name=="DS4_DSPARK_HEAD_PREFIX" || name=="DS4_CPU_IQ_GATE_FUSE" ||
            name=="DS4_CPU_IQ1M_RANGE" || name=="DS4_CPU_IQ2S_BATCH") && value!="1")
            continue;
        if(name.starts_with("DS4_") || name.starts_with("STRATA_") ||
           name.starts_with("OMP_") || name.starts_with("CUDA_") || name.starts_with("HIP_"))
            vars[name]=value;
    }
#if defined(_WIN32)
    FreeEnvironmentStringsA(env);
#endif
    ck::NumericalIdentity id;
    for(const auto& [key,v]:vars){id.string(key);id.string(v);}
    return digest(id.bytes);
}

inline bool legacy_cache_publication(bool request_off) { return !request_off; }

inline bool payload_fits(uint64_t bytes,uint64_t disk_budget,uint64_t ram,uint64_t commit) {
    constexpr uint64_t safety=uint64_t{1}<<30;
    return bytes>0 && bytes<=disk_budget && ram!=~uint64_t{0} &&
        ram>safety && bytes<=(ram-safety)/2 && commit>=bytes;
}

inline bool decode_path(std::string& path){
    if(!path.starts_with("hex:"))return true;
    const auto text=path.substr(4);
    if(text.empty()||text.size()%2||text.size()>65536)return false;
    std::string raw;
    for(size_t i=0;i<text.size();i+=2){
        unsigned n=0; auto [p, ec]=std::from_chars(text.data()+i,text.data()+i+2,n,16);
        if(ec!=std::errc{}||p!=text.data()+i+2||!n)return false;
        raw.push_back(char(n));
    }
    path=std::move(raw);return true;
}
inline bool parse_marks(const std::string& value, std::vector<int64_t>& marks, bool& enabled) {
    marks.clear(); enabled=true;
    if(value=="read")return true;
    if(value=="off"){enabled=false;return true;}
    std::stringstream ss(value); std::string part;
    while(std::getline(ss,part,',')) {
        int64_t n=0;
        auto [p, ec]=std::from_chars(part.data(),part.data()+part.size(),n);
        if(ec!=std::errc{} || p!=part.data()+part.size() || n<=0 || marks.size()>=5) return false;
        if(std::find(marks.begin(),marks.end(),n)==marks.end()) marks.push_back(n);
    }
    return !marks.empty();
}

struct Image {
    int64_t start=0;
    size_t len=0;
    Key key{},digest{};
};

inline std::string prefix_identity(const std::string& base, int64_t depth,const std::vector<Image>& images) {
    if(base.empty() || depth<=0) return {};
    ck::NumericalIdentity id; id.string(base);
    for(const auto& x:images) {
        if(x.start>=depth)break;
        if(x.start<0 || !x.len || uint64_t(depth-x.start)<x.len)return {};
        id.numbers(x.start,x.len);
        id.bytes.append(reinterpret_cast<const char*>(x.key.data()),x.key.size());
        id.bytes.append(reinterpret_cast<const char*>(x.digest.data()),x.digest.size());
    }
    return id.bytes;
}

inline bool to_projection(const std::vector<uint16_t>& bits,int dim,ck::ImageProjection& out) {
    if(dim<=0 || bits.empty() || bits.size()%dim || bits.size()>ck::kMaxProjectedRowsBytes/sizeof(float))return false;
    out.tokens=int(bits.size()/dim); out.nx=out.tokens;out.ny=1;out.dim=dim;out.rows.resize(bits.size());
    for(size_t i=0;i<bits.size();++i){uint32_t u=uint32_t(bits[i])<<16;std::memcpy(&out.rows[i],&u,4);}
    return out.finite() && out.valid();
}
inline bool from_projection(const ck::ImageProjection& p,std::vector<uint16_t>& bits) {
    if(!p.valid() || !p.finite())return false;
    bits.resize(p.rows.size());
    for(size_t i=0;i<bits.size();++i){uint32_t u;std::memcpy(&u,&p.rows[i],4);if(u&65535u)return false;bits[i]=uint16_t(u>>16);}
    return true;
}
}
