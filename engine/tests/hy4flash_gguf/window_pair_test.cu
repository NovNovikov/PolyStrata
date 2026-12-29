#include "strata/hy4flash_gguf/own_decode.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Buffer {void* p=nullptr;explicit Buffer(size_t n){check(cudaMalloc(&p,n));}~Buffer(){cudaFree(p);}};
int main() try {
    using namespace strata::hy4_flash::own;
    cudaStream_t s;check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    const int ni=1536,no=1536,slots=32;
    const size_t stride=(size_t)ni*no/256*144;
    std::vector<uint8_t> weights(2*slots*stride);
    uint32_t rng=12345;for(auto& b:weights){rng=1664525*rng+1013904223;b=rng>>24;}
    for(size_t i=0;i<weights.size();i+=144){uint16_t d=0x1800,m=0x1000;std::memcpy(weights.data()+i,&d,2);std::memcpy(weights.data()+i+2,&m,2);}
    Buffer w(weights.size());check(cudaMemcpyAsync(w.p,weights.data(),weights.size(),cudaMemcpyHostToDevice,s));
    const auto xb=act_size(ni,1);
    for(int t:{1,2,3,4,7,8})for(int mode=0;mode<3;++mode) {
        const int n=t*16;std::vector<int32_t> ids(n);std::vector<float> x((size_t)n*ni);
        for(int i=0;i<n;++i)ids[i]=mode==0?-1:(mode==1?i%16:((i%5==0)?-1:((i%16)+(i/16)%2*16)));
        for(auto& v:x){rng=1664525*rng+1013904223;v=(int(rng>>16)-32768)/32768.f;}
        Buffer dx(x.size()*4),q(n*xb),di(n*4),a(n*no*4),b(n*no*4),c(n*no*4),d(n*no*4);
        check(cudaMemcpyAsync(dx.p,x.data(),x.size()*4,cudaMemcpyHostToDevice,s));check(cudaMemcpyAsync(di.p,ids.data(),n*4,cudaMemcpyHostToDevice,s));
        for(void* p:{a.p,b.p,c.p,d.p})check(cudaMemsetAsync(p,0x42,n*no*4,s));
        quantize_act((float*)dx.p,q.p,ni,n,s);
        if(!mmvq_grouped_pair(12,w.p,stride,(char*)w.p+slots*stride,stride,q.p,xb,(float*)a.p,(float*)b.p,ni,no,n,s,(int32_t*)di.p,1))return 2;
        if(!mmvq_window_pair(12,w.p,stride,(char*)w.p+slots*stride,stride,q.p,xb,(float*)c.p,(float*)d.p,ni,no,n,(int32_t*)di.p,t,s))return 2;
        check(cudaStreamSynchronize(s));std::vector<float> ref(n*no),got(n*no);
        for(auto pair:{std::make_pair(a.p,c.p),std::make_pair(b.p,d.p)}) {
            check(cudaMemcpy(ref.data(),pair.first,ref.size()*4,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(got.data(),pair.second,got.size()*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(ref.data(),got.data(),ref.size()*4)){std::fprintf(stderr,"mismatch T=%d mode=%d\n",t,mode);return 1;}
        }
        for(int stripes:{1,2,4,8,16,32}) {
            check(cudaMemsetAsync(c.p,0x42,n*no*4,s));check(cudaMemsetAsync(d.p,0x42,n*no*4,s));
            if(!mmvq_window_striped_pair(12,w.p,stride,(char*)w.p+slots*stride,stride,
                q.p,xb,(float*)c.p,(float*)d.p,ni,no,n,s,(int32_t*)di.p,stripes))return 2;
            check(cudaStreamSynchronize(s));
            for(auto pair:{std::make_pair(a.p,c.p),std::make_pair(b.p,d.p)}) {
                check(cudaMemcpy(ref.data(),pair.first,ref.size()*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(got.data(),pair.second,got.size()*4,cudaMemcpyDeviceToHost));
                if(std::memcmp(ref.data(),got.data(),ref.size()*4)){std::fprintf(stderr,"stripe GU mismatch T=%d mode=%d stripes=%d\n",t,mode,stripes);return 1;}
            }
        }
        // Both down types, including masked entries, against the original grouped kernel.
        for(int type:{12,14}) {
            const size_t ds=(size_t)ni*no/256*(type==12?144:210);
            std::vector<uint8_t> dw(slots*ds);
            for(auto& v:dw){rng=1664525*rng+1013904223;v=rng>>24;}
            for(size_t i=0;i<dw.size();i+=(type==12?144:210)) {
                uint16_t scale=0x1800;std::memcpy(dw.data()+i+(type==12?0:208),&scale,2);
                if(type==12){uint16_t m=0x1000;std::memcpy(dw.data()+i+2,&m,2);}
            }
            Buffer wd(dw.size());check(cudaMemcpyAsync(wd.p,dw.data(),dw.size(),cudaMemcpyHostToDevice,s));
            check(cudaMemsetAsync(a.p,0x42,n*no*4,s));
            mmvq_grouped_context(type,wd.p,ds,q.p,xb,(float*)a.p,ni,no,n,s,(int32_t*)di.p,1);
            check(cudaStreamSynchronize(s));check(cudaMemcpy(ref.data(),a.p,ref.size()*4,cudaMemcpyDeviceToHost));
            for(int stripes:{1,2,4,8,16,32}) {
                check(cudaMemsetAsync(c.p,0x42,n*no*4,s));
                if(!mmvq_window_striped(type,wd.p,ds,q.p,xb,(float*)c.p,ni,no,n,s,(int32_t*)di.p,stripes))return 2;
                check(cudaStreamSynchronize(s));check(cudaMemcpy(got.data(),c.p,got.size()*4,cudaMemcpyDeviceToHost));
                if(std::memcmp(ref.data(),got.data(),ref.size()*4)){std::fprintf(stderr,"stripe down mismatch type=%d T=%d mode=%d stripes=%d\n",type,t,mode,stripes);return 1;}
            }
        }
        std::printf("T=%d mode=%d exact\n",t,mode);
    }
    // The W1 verifier's optimized input is a single Q8 row with zero
    // group stride. Exercise the same grouped, paired and striped routines
    // as the real window; skipped ranks must stay byte-for-byte unchanged.
    for(int type:{12,13,14}) {
        // Q5_K_M uses Q5_K/Q6_K as well as Q4_K in mixed tensors.
        const size_t block=type==12?144:type==13?176:210;
        const size_t sw=(size_t)ni*no/256*block;
        std::vector<uint8_t> ww(2*slots*sw);
        for(auto& v:ww){rng=1664525*rng+1013904223;v=rng>>24;}
        for(size_t j=0;j<ww.size();j+=block) {
            uint16_t scale=0x1800,min_scale=0x1000;
            std::memcpy(ww.data()+j+(type==14?208:0),&scale,2);
            if(type!=14)std::memcpy(ww.data()+j+2,&min_scale,2);
        }
        Buffer wb(ww.size());
        check(cudaMemcpyAsync(wb.p,ww.data(),ww.size(),cudaMemcpyHostToDevice,s));
        constexpr int entries=16;
        std::vector<float> x((size_t)entries*ni);
        for(int i=0;i<ni;++i){rng=1664525*rng+1013904223;x[i]=(int(rng>>16)-32768)/32768.f;}
        for(int j=1;j<entries;++j)std::memcpy(x.data()+j*ni,x.data(),ni*sizeof(float));
        std::vector<int32_t> ids(entries);
        for(int i=0;i<entries;++i)ids[i]=i%3==0?-1:(i*7)%slots;
        Buffer dx(x.size()*4),many(entries*xb),one(xb),di(entries*4);
        Buffer a(entries*no*4),b(entries*no*4),c(entries*no*4),d(entries*no*4);
        check(cudaMemcpyAsync(dx.p,x.data(),x.size()*4,cudaMemcpyHostToDevice,s));
        check(cudaMemcpyAsync(di.p,ids.data(),ids.size()*4,cudaMemcpyHostToDevice,s));
        check(cudaMemsetAsync(many.p,0,entries*xb,s));
        check(cudaMemsetAsync(one.p,0,xb,s));
        quantize_act((float*)dx.p,many.p,ni,entries,s);
        quantize_act((float*)dx.p,one.p,ni,1,s);
        std::vector<uint8_t> all_x(entries*xb),single_x(xb);
        check(cudaStreamSynchronize(s));
        check(cudaMemcpy(all_x.data(),many.p,all_x.size(),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(single_x.data(),one.p,single_x.size(),cudaMemcpyDeviceToHost));
        for(int j=0;j<entries;++j)
            if(std::memcmp(all_x.data()+j*xb,single_x.data(),xb))return 3;
        for(int mode=0;mode<4;++mode) {
            for(void* p:{a.p,b.p,c.p,d.p})check(cudaMemsetAsync(p,0x42,entries*no*4,s));
            const auto go=[&](void* arg,size_t xs,void* out,void* up) {
                if(mode==0) {
                    mmvq_grouped_context(type,wb.p,sw,arg,xs,(float*)out,ni,no,entries,s,(int32_t*)di.p,1);
                    return true;
                }
                if(mode==1)return mmvq_grouped_pair(type,wb.p,sw,(char*)wb.p+slots*sw,sw,
                    arg,xs,(float*)out,(float*)up,ni,no,entries,s,(int32_t*)di.p,1);
                if(mode==2)return mmvq_window_pair(type,wb.p,sw,(char*)wb.p+slots*sw,sw,
                    arg,xs,(float*)out,(float*)up,ni,no,entries,(int32_t*)di.p,1,s);
                return mmvq_window_striped_pair(type,wb.p,sw,(char*)wb.p+slots*sw,sw,
                    arg,xs,(float*)out,(float*)up,ni,no,entries,s,(int32_t*)di.p,4);
            };
            if(!go(many.p,xb,a.p,b.p)||!go(one.p,0,c.p,d.p))return 2;
            check(cudaStreamSynchronize(s));
            std::vector<float> ref(entries*no),got(entries*no);
            for(auto pair:{std::make_pair(a.p,c.p),std::make_pair(b.p,d.p)}) {
                check(cudaMemcpy(ref.data(),pair.first,ref.size()*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(got.data(),pair.second,got.size()*4,cudaMemcpyDeviceToHost));
                if(std::memcmp(ref.data(),got.data(),ref.size()*4)) {
                    std::fprintf(stderr,"W1 broadcast mismatch type=%d mode=%d\n",type,mode);return 3;
                }
            }
        }
        for(bool window:{false,true}) {
            const size_t out_bytes=entries*act_size(no,1);
            Buffer qref(out_bytes),qgot(out_bytes);
            check(cudaMemsetAsync(qref.p,0x42,out_bytes,s));
            check(cudaMemsetAsync(qgot.p,0x42,out_bytes,s));
            const auto go=[&](void* arg,size_t xs,void* out) {
                if(window)return mmvq_window_pair_swiglu_quant(type,wb.p,sw,(char*)wb.p+slots*sw,sw,
                    arg,xs,out,ni,no,entries,7.f,(int32_t*)di.p,1,s);
                return mmvq_grouped_pair_swiglu_quant(type,wb.p,sw,(char*)wb.p+slots*sw,sw,
                    arg,xs,out,ni,no,entries,7.f,(int32_t*)di.p,s);
            };
            const bool baseline=go(many.p,xb,qref.p),fast=go(one.p,0,qgot.p);
            if(baseline!=fast)return 3;
            if(!baseline)continue; // a build may not support the fused experiment
            check(cudaStreamSynchronize(s));
            std::vector<uint8_t> ref(out_bytes),got(out_bytes);
            check(cudaMemcpy(ref.data(),qref.p,out_bytes,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(got.data(),qgot.p,out_bytes,cudaMemcpyDeviceToHost));
            if(ref!=got){std::fprintf(stderr,"W1 fused broadcast mismatch type=%d window=%d\n",type,int(window));return 3;}
        }
        std::printf("W1 zero-stride quantized activation type=%d: exact\n",type);
    }
    check(cudaStreamDestroy(s));return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
