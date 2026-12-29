#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
namespace strata::hy4_flash::vision_weights {
inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

struct Tensor {
    const TensorInfo* info;
    size_t elements,bytes;
};
inline Tensor check_tensor(const GgufFile& file,const std::string& name,const std::vector<uint64_t>& dims,bool matrix) {
    const auto* t=file.find(name);
    if(!t)throw std::runtime_error("missing or incompatible mmproj tensor: "+name);
    auto shape=t->shape;
    while(shape.size()>dims.size()&&shape.back()==1)shape.pop_back();
    size_t n=1;
    for(auto d:dims) {
        if(!d||d>std::numeric_limits<size_t>::max()/n)throw std::runtime_error("invalid mmproj tensor extent: "+name);
        n*=size_t(d);
    }
    const bool type_ok=t->type==0||t->type==1||t->type==30||(matrix&&t->type==8&&n%32==0);
    if(shape!=dims||!type_ok||n>std::numeric_limits<size_t>::max()/4)
        throw std::runtime_error("missing or incompatible mmproj tensor: "+name);
    const size_t bytes=t->type==0?n*4:t->type==8?n/32*34:n*2;
    const auto start=file.data_start(),size=file.file_size();
    if(start>size||t->offset>size-start||bytes>size-start-t->offset)
        throw std::runtime_error("truncated mmproj tensor: "+name);
    return {t,n,bytes};
}
inline std::vector<float> convert_vector(const uint8_t* src,size_t n,uint32_t type) {
    std::vector<float> out(n);
    if(type==0)std::memcpy(out.data(),src,n*sizeof(float));
    else if(type==1||type==30)for(size_t i=0;i<n;++i) {
        uint16_t bits;std::memcpy(&bits,src+2*i,2);
        out[i]=type==1?fp16_to_f32(bits):bf16_to_f32(bits);
    } else throw std::runtime_error("unsupported mmproj vector type");
    return out;
}
// Some Hy4 matrices have an input width of 4304, not divisible by 32.
// GGUF Q8_0 scales apply to a flattened block, not to an arbitrary row.
inline float dot_q8(const float* x,const uint8_t* w,size_t offset,int width) {
    float sum=0;
    for(int i=0;i<width;) {
        const size_t at=offset+size_t(i),within=at%32;
        const auto* block=w+(at/32)*34;
        uint16_t bits;std::memcpy(&bits,block,2);
        const float scale=fp16_to_f32(bits);
        const int run=std::min(width-i,int(32-within));
        for(int j=0;j<run;++j)sum+=x[i+j]*(scale*float(static_cast<int8_t>(block[2+within+j])));
        i+=run;
    }
    return sum;
}
} // namespace strata::hy4_flash::vision_weights
