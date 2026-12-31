// CUDA + CPU-fallback image encoder for the hy4-flash mmproj GGUF.
// Auto selects from live post-model free VRAM and the actual image geometry.
// The projector and its scratch never outlive a request.
#include "strata/hy4flash_gguf/vision.hpp"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cublas_v2.h>
#include <math_constants.h>
#include "vision_kernels.cuh"
#include "vision_weights.hpp"
#include "picture_bundle.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "own/device.hpp"
#include <thread>
#include <limits>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <map>
#include <stdexcept>

namespace strata::hy4_flash {

const char* vision_mode_name(VisionMode m) {
    switch (m) {
        case VisionMode::Auto: return "auto";
        case VisionMode::Cpu:  return "cpu";
        case VisionMode::Gpu:  return "gpu";
    }
    return "auto";
}

bool parse_vision_mode(const char* s, VisionMode& out) {
    if (!s) return false;
    if (std::strcmp(s, "auto") == 0) { out = VisionMode::Auto; return true; }
    if (std::strcmp(s, "cpu") == 0)  { out = VisionMode::Cpu;  return true; }
    if (std::strcmp(s, "gpu") == 0)  { out = VisionMode::Gpu;  return true; }
    return false;
}

VisionMode resolve_vision_mode(VisionMode requested) {
    if (requested != VisionMode::Auto) return requested;
    // Startup cannot know the eventual image geometry or post-drafter
    // headroom; defer the actual decision to the first missing projection.
    return VisionMode::Auto;
}

namespace {
using namespace vision;

struct VisionAllocationError : std::runtime_error {using std::runtime_error::runtime_error;};
void check(cudaError_t status) {
    if(status==cudaErrorMemoryAllocation)throw VisionAllocationError("hy4-flash vision GPU allocation failed");
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("hy4-flash vision CUDA: ") + cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if(status==CUBLAS_STATUS_ALLOC_FAILED)throw VisionAllocationError("hy4-flash vision cuBLAS allocation failed");
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hy4-flash vision cuBLAS status " + std::to_string(status));
}

template <class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n = 0) {
        if (n)
            check(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const T* src, size_t n) { check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

struct Blas {
    cublasHandle_t handle;
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

int blocks(int size) { return (size + threads - 1) / threads; }

__global__ void q8_0_to_half(const unsigned char* src, __half* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int blk = i >> 5;
    int off = i & 31;
    const unsigned char* p = src + size_t(blk) * 34;
    unsigned short dh = static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8));
    float d = __half2float(__ushort_as_half(dh));
    int8_t q = static_cast<int8_t>(p[2 + off]);
    dst[i] = __float2half_rn(d * static_cast<float>(q));
}

__global__ void f16_to_float(const __half* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void bf16_u16_to_float(const uint16_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
}

// A probe validates each operand's shape, storage and file extent before starting CUDA.
struct Weights {
    GgufFile file;
    float epsilon;
    std::map<std::string, std::unique_ptr<Buffer<float>>> vectors;
    std::map<std::string, std::unique_ptr<Buffer<__half>>> matrices;

    explicit Weights(const std::string& path, bool load) : file(path) {
        auto meta = [&](const std::string& key) -> const MetaValue& {
            auto v = file.get(key);
            if (!v)
                throw std::runtime_error("mmproj missing metadata: " + key);
            return *v;
        };
        if (meta("general.architecture").s != "clip" || meta("clip.projector_type").s != "hy_v4_flash")
            throw std::runtime_error("hy4-flash requires a hy_v4_flash mmproj GGUF");
        for (auto [key, value] : std::map<std::string, int>{{"patch_size", 16},
                                                            {"image_size", 2048},
                                                            {"embedding_length", hidden},
                                                            {"block_count", layers},
                                                            {"attention.head_count", heads},
                                                            {"feed_forward_length", ffn},
                                                            {"projection_dim", output},
                                                            {"spatial_merge_size", 2},
                                                            {"image_min_pixels", 4096},
                                                            {"image_max_pixels", 4194304}}) {
            if (meta("clip.vision." + key).num() != value)
                throw std::runtime_error("unsupported hy4-flash mmproj " + key);
        }
        for (auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
            const auto& v = meta(key);
            if (v.count != 3 ||
                !std::all_of(v.items.begin(), v.items.end(), [](auto& i) { return i.num() == 0.5; }))
                throw std::runtime_error("unsupported hy4-flash mmproj image normalization");
        }
        epsilon = meta("clip.vision.attention.layer_norm_epsilon").num();
        if (!(epsilon > 0 && std::isfinite(epsilon)) || !meta("clip.use_gelu").u)
            throw std::runtime_error("unsupported hy4-flash mmproj normalization or activation");

        auto tensor = [&](const std::string& name, std::vector<uint64_t> dims, bool matrix = false) {
            const auto validated=vision_weights::check_tensor(file,name,dims,matrix);
            const auto* t=validated.info;
            const int n=int(validated.elements);
            const size_t bytes=validated.bytes;
            if (!load)
                return;
            auto src = file.tensor_data(*t);
            if (!matrix) {
                auto dst = std::make_unique<Buffer<float>>(n);
                if (t->type == 0) {
                    dst->upload(reinterpret_cast<const float*>(src), n);
                } else {
                    Buffer<unsigned char> raw(bytes);
                    raw.upload(src, bytes);
                    if (t->type == 1)
                        f16_to_float<<<blocks(n), threads>>>(reinterpret_cast<const __half*>(raw.ptr), dst->ptr, n);
                    else
                        bf16_u16_to_float<<<blocks(n), threads>>>(reinterpret_cast<const uint16_t*>(raw.ptr), dst->ptr, n);
                    check(cudaGetLastError());
                }
                vectors.emplace(name, std::move(dst));
            } else {
                auto dst = std::make_unique<Buffer<__half>>(n);
                if (t->type == 1)
                    dst->upload(reinterpret_cast<const __half*>(src), n);
                else {
                    Buffer<unsigned char> raw(bytes);
                    raw.upload(src, bytes);
                    if (t->type == 0)
                        as_half<<<blocks(n), threads>>>(reinterpret_cast<const float*>(raw.ptr), dst->ptr, n);
                    else if (t->type == 8)
                        q8_0_to_half<<<blocks(n), threads>>>(raw.ptr, dst->ptr, n);
                    else
                        bf16_u16_to_half<<<blocks(n), threads>>>(reinterpret_cast<const uint16_t*>(raw.ptr), dst->ptr,
                                                                 n);
                    check(cudaGetLastError());
                }
                matrices.emplace(name, std::move(dst));
            }
        };
        tensor("v.patch_embd.weight", {16, 16, 3, hidden}, true);
        tensor("v.patch_embd.bias", {hidden});
        tensor("v.position_embd.weight", {hidden, edge * edge});
        for (int i = 0; i < layers; ++i) {
            auto prefix = "v.blk." + std::to_string(i) + ".";
            for (auto name : {"ln1", "ln2"}) {
                tensor(prefix + name + ".weight", {hidden});
                tensor(prefix + name + ".bias", {hidden});
            }
            for (auto name : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
                uint64_t in = !strcmp(name, "ffn_down") ? ffn : hidden;
                uint64_t out = !strcmp(name, "ffn_up") ? ffn : hidden;
                tensor(prefix + name + ".weight", {in, out}, true);
                tensor(prefix + name + ".bias", {out});
            }
        }
        tensor("mm.pre_norm.weight", {hidden});
        tensor("mm.0.weight", {2, 2, hidden, 4 * hidden}, true);
        tensor("mm.0.bias", {4 * hidden});
        tensor("mm.2.weight", {1, 1, 4 * hidden, output}, true);
        tensor("mm.2.bias", {output});
        tensor("v.image_newline", {output});
    }
    const float* vec(const std::string& name) const { return vectors.at(name)->ptr; }
};

struct Encoder {
    const Weights& w;
    Blas blas;

    void linear(const std::string& name, const __half* x, float* y, int rows, int in, int out,
                Activation activation = Activation::linear, bool residual = false) {
        const float one = 1, beta = residual ? 1.f : 0.f;
        check(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one,
                           w.matrices.at(name + ".weight")->ptr, CUDA_R_16F, in, x, CUDA_R_16F, in, &beta, y,
                           CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        epilogue<<<blocks(rows * out), threads>>>(y, w.vec(name + ".bias"), rows * out, out, activation);
    }

    void attention(const float* q, const float* k, const float* v, float* result, int n, float* scores) {
        constexpr int head_dim = hidden / heads;
        const float scale = 1.f / std::sqrt(float(head_dim)), zero = 0, one = 1;
        // Tile the query axis so even a 2048x2048 image needs O(patches) scratch.
        for (int offset = 0; offset < n; offset += 64) {
            int queries = std::min(64, n - offset);
            int stride = queries * n;
            check(cublasSgemmStridedBatched(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, queries, head_dim, &scale, k,
                                            hidden, head_dim, q + offset * hidden, hidden, head_dim, &zero, scores,
                                            n, stride, heads));
            softmax<<<queries * heads, threads>>>(scores, n);
            check(cublasSgemmStridedBatched(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, queries, n, &one, v,
                                            hidden, head_dim, scores, n, stride, &zero, result + offset * hidden,
                                            hidden, head_dim, heads));
        }
    }

    void image(const unsigned char* rgb, size_t rgb_size, int width, int height, float* result,const VisionPoll& poll) {
        int gw = width / 16, gh = height / 16, n = gw * gh, rows = n / 4;
        Buffer<float> x(n * hidden);
        Buffer<__half> input(n * ffn);
        {
            Buffer<unsigned char> pixels(rgb_size);
            pixels.upload(rgb, rgb_size);
            patchify<<<n, threads>>>(pixels.ptr, input.ptr, width);
            linear("v.patch_embd", input.ptr, x.ptr, n, 768, hidden);
            add_position<<<n, threads>>>(x.ptr, w.vec("v.position_embd.weight"), gh, gw);
        }
        {
            Buffer<float> q(n * hidden), k(n * hidden), v(n * hidden), work(n * ffn);
            Buffer<float> scores(size_t(heads) * std::min(n, 64) * n);
            for (int i = 0; i < layers; ++i) {
                if(poll&&!poll()){check(cudaStreamSynchronize(nullptr));throw std::runtime_error("cancelled");}
                auto p = "v.blk." + std::to_string(i) + ".";
                normalize<<<n, threads>>>(x.ptr, w.vec(p + "ln1.weight"), w.vec(p + "ln1.bias"), input.ptr,
                                          w.epsilon, gw);
                linear(p + "attn_q", input.ptr, q.ptr, n, hidden, hidden);
                linear(p + "attn_k", input.ptr, k.ptr, n, hidden, hidden);
                linear(p + "attn_v", input.ptr, v.ptr, n, hidden, hidden);
                attention(q.ptr, k.ptr, v.ptr, work.ptr, n, scores.ptr);
                as_half<<<blocks(n * hidden), threads>>>(work.ptr, input.ptr, n * hidden);
                linear(p + "attn_out", input.ptr, x.ptr, n, hidden, hidden, Activation::linear, true);
                normalize<<<n, threads>>>(x.ptr, w.vec(p + "ln2.weight"), w.vec(p + "ln2.bias"), input.ptr,
                                          w.epsilon, gw);
                linear(p + "ffn_up", input.ptr, work.ptr, n, hidden, ffn, Activation::gelu_erf);
                as_half<<<blocks(n * ffn), threads>>>(work.ptr, input.ptr, n * ffn);
                linear(p + "ffn_down", input.ptr, x.ptr, n, ffn, hidden, Activation::linear, true);
            }
        }
        normalize<<<n, threads>>>(x.ptr, w.vec("mm.pre_norm.weight"), nullptr, input.ptr, w.epsilon, gw);
        Buffer<float> intermediate(rows * 4 * hidden), projected(rows * output);
        linear("mm.0", input.ptr, intermediate.ptr, rows, 4 * hidden, 4 * hidden, Activation::gelu_erf);
        as_half<<<blocks(n * hidden), threads>>>(intermediate.ptr, input.ptr, n * hidden);
        linear("mm.2", input.ptr, projected.ptr, rows, 4 * hidden, output);
        add_newlines<<<rows + gh / 2, threads>>>(projected.ptr, w.vec("v.image_newline"), result, gw / 2);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
    }
};

namespace cp=strata::glimmer::checkpoint;
using picture_bundle::Picture;

// Includes the F16 projector (27 ViT blocks), F32 norm/position vectors,
// largest image attention/FFN scratch, projected rows, and cuBLAS overhead.
// No GPU model weights are retained between requests.
uint64_t gpu_need(const Picture& p) {
    const uint64_t h=hidden,f=ffn,n=uint64_t(p.width/16)*(p.height/16);
    const uint64_t weights=2*(uint64_t(layers)*(4*h*h+2*h*f)+768*h+16*h*h+4*h*output)
        +4*(uint64_t(edge)*edge*h+uint64_t(layers)*(10*h+f)+8*h+2*output);
    const uint64_t scratch=4*n*(4*h+f)+2*n*f+4*uint64_t(heads)*std::min(n,uint64_t(64))*n;
    const uint64_t projected=4*n*h+2*n*f+4*(n/4)*(4*h+output)+uint64_t(p.rows())*output*4;
    return weights+std::max(scratch,projected)+uint64_t(p.rows())*output*4+(uint64_t{256}<<20);
}
struct PicturePrompt final : VisionPrompt {
    Buffer<int> axes;
    std::vector<cp::PreparedImageProjection> prepared;
    PicturePrompt(int n,std::vector<cp::PreparedImageProjection> images):axes(3*size_t(n)),prepared(std::move(images)) {}
    void embed(float* state,int base,int count,void* stream_ptr) override {
        const auto stream=static_cast<cudaStream_t>(stream_ptr);
        picture_bundle::overlaps(prepared,base,count,[&](const auto& image,int lo,int hi) {
            // Matched old image: no materialization or scratch read.
            const size_t at=size_t(lo-image.span.begin)*output,n=size_t(hi-lo)*output;
            std::vector<float> materialized;
            const float* src=nullptr;
            if(image.rows)src=image.rows->data()+at;
            else {
                materialized.resize(n);
                if(!image.read||!image.read(at,materialized.data(),n))
                    throw std::runtime_error("exact vision scratch read failed");
                src=materialized.data();
            }
            // Only rows intersecting this forward chunk enter VRAM. The
            // source and staging are retained until the consumer drains.
            Buffer<float> staging(n);
            check(cudaMemcpy(staging.ptr,src,n*sizeof(float),cudaMemcpyHostToDevice));
            embed_image_rows<<<hi-lo,threads,0,stream>>>(state+size_t(lo-base)*4*output,staging.ptr);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
        });
    }
    bool persist(cp::Store& store,const std::string& dir,int depth,uint64_t checkpoint_bytes,
                 const std::string& name,std::vector<std::string>& protect,uint64_t& bytes,const VisionPoll& poll,
                 const std::vector<std::string>& preferred) const override {
        return cp::persist_working_set(store,std::filesystem::u8path(dir),prepared,output,depth,
                                       checkpoint_bytes,name,protect,bytes,poll,preferred)==cp::RestartProjectionStatus::Complete;
    }
    bool working_set(int depth,uint64_t& bytes,size_t& count)const override {
        return cp::projection_working_set_size(prepared,depth,bytes,count);
    }
    bool compatible(cp::Store& store,int depth) const override {
        for(const auto& image:prepared) {
            if(image.span.end>depth)break;
            if(store.projection_conflicts(image.projection_key,image.span.digest))return false;
        }
        return true;
    }
};
} // namespace

bool probe_vision(const std::string& path, std::string& error) {
    try {
        Weights weights(path, false);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

struct VisionCache::Impl {
    cp::ProjectionCache cache;
    uint64_t ram;
    explicit Impl(uint64_t bytes):cache(bytes),ram(std::min(bytes,cp::kMaxProjectedRowsBytes)){}
};
VisionCache::VisionCache(uint64_t bytes):impl_(std::make_unique<Impl>(bytes)){}
VisionCache::~VisionCache()=default;
std::unique_ptr<VisionPrompt> VisionCache::prepare(const std::string& shard,const std::string& path,
    const std::vector<int32_t>& ids,const std::string& context,std::string& error,VisionMode mode,
    size_t headroom,const std::string& disk_dir,uint64_t disk_bytes,size_t disk_count,
    cp::Store* borrowed,const VisionPoll& poll,bool retain,const VisionLendHooks& lend) {
    try {
        std::ifstream in(std::filesystem::u8path(path),std::ios::binary);
        auto images=picture_bundle::pictures(in,ids,poll);
        cp::NumericalIdentity key_context;
        key_context.string("hy4-normalized-rgb-projection-f32-v1");
        key_context.string(context);key_context.numbers(int(mode),std::thread::hardware_concurrency());
        uint64_t required=0;
        for(const auto& p:images)required=std::max(required,gpu_need(p));
        std::size_t free=0,all=0;
        const bool room=own::mem_info(&free,&all)==cudaSuccess&&free>=headroom&&free-headroom>=required;
        const bool can_lend=bool(lend.borrow)&&bool(lend.restore);
        struct VisionLoan {
            const VisionLendHooks& hooks;
            bool active=false;
            void release() {
                if (!active) return;
                active=false;
                hooks.restore();
            }
            ~VisionLoan() noexcept {
                if (active) {
                    try { release(); } catch (...) { std::terminate(); }
                }
            }
        } loan{lend};
        VisionMode resolved=mode==VisionMode::Auto?(room||can_lend?VisionMode::Gpu:VisionMode::Cpu):mode;
        std::unique_ptr<Weights> gpu_weights;
        std::unique_ptr<Encoder> gpu;
        std::unique_ptr<CpuVisionEncoder> cpu;
        int encoded_gpu=0,encoded_cpu=0;
        auto encode=[&](const std::vector<uint8_t>& bytes,cp::ImageProjection& image,std::string& err) {
            int w=0,h=0;
            if(bytes.size()<8){err="invalid normalized pixels";return false;}
            std::memcpy(&w,bytes.data(),4);std::memcpy(&h,bytes.data()+4,4);
            if(w<32||h<32||w%32||h%32||uint64_t(w)*h*3!=bytes.size()-8){err="invalid normalized geometry";return false;}
            CpuPictureInput input{w,h,bytes.data()+8};
            image.nx=w/32+1; image.ny=h/32;image.tokens=input.rows();image.dim=output;
            if(resolved==VisionMode::Gpu) {
                try {
                    if(!gpu_weights) {
                        if (!room && can_lend && required <= SIZE_MAX-headroom)
                            loan.active=lend.borrow(size_t(required)+headroom-std::min(free,size_t(required)+headroom));
                        gpu_weights=std::make_unique<Weights>(shard,true);
                        gpu.reset(new Encoder{*gpu_weights,{}});
                    }
                    image.rows.resize(size_t(image.tokens)*output);
                    Buffer<float> device_rows(image.rows.size());
                    gpu->image(input.rgb,bytes.size()-8,w,h,device_rows.ptr,poll);
                    check(cudaMemcpy(image.rows.data(),device_rows.ptr,image.rows.size()*sizeof(float),cudaMemcpyDeviceToHost));
                    ++encoded_gpu;return true;
                } catch(const VisionAllocationError&) {
                    if(mode!=VisionMode::Auto)throw;
                    gpu.reset();gpu_weights.reset();loan.release();cudaGetLastError();
                    // A fatal device error must not be hidden as CPU fallback.
                    check(own::device_sync());
                    resolved=VisionMode::Cpu;
                }
            }
            if(!cpu)cpu=make_cpu_vision_encoder(shard,err);
            if(!cpu||!cpu->encode(input,image.rows,err,poll))return false;
            ++encoded_cpu;return true;
        };
        cp::ProjectionPreparation stats;
        std::vector<cp::PreparedImageProjection> prepared;
        const uint64_t scratch=disk_bytes?std::min(uint64_t{8}<<30,std::max(uint64_t{1}<<30,cp::projection_budget(disk_bytes))):uint64_t{8}<<30;
        const auto begin=std::chrono::steady_clock::now();
        if(!picture_bundle::prepare(impl_->cache,in,images,key_context.bytes,output,disk_dir,disk_bytes,disk_count,
             borrowed,poll,encode,impl_->ram,scratch,false,retain,prepared,stats,error))return nullptr;
        // The projection scan is read-only on disk. Publishing sidecars
        // belongs to DiskCheckpoints::prepare_vision, jointly reserving
        // them with a real P/L/S/F snapshot. A cancelled/uncommitted image
        // scan must not evict an existing P's dependencies.
        // Projector state is never kept beside model/DFly prefill buffers.
        gpu.reset();gpu_weights.reset();loan.release();cpu.reset();
        if(poll&&!poll()){error="cancelled";return nullptr;}
        int n=int(ids.size());
        auto layout=picture_bundle::layout(n,images,prepared);
        auto result=std::make_unique<PicturePrompt>(n,std::move(prepared));
        result->image_mask=std::move(layout.mask);result->spans=std::move(layout.spans);
        result->prepared_encoded=int(stats.encoded);result->prepared_ram_hits=int(stats.ram);
        result->prepared_disk_hits=int(stats.disk);result->prepared_retained_spill=int(stats.retained_spill);
        result->prepared_duplicates=int(stats.duplicate);
        result->axes.upload(layout.axes.data(),layout.axes.size());
        result->rope={result->axes.ptr,n,layout.delta};
        const int total=layout.total;
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        std::fprintf(stderr,"HY4_FLASH_VISION pictures=%zu rows=%d encoded=%zu ram_hits=%zu disk_hits=%zu retained_spill=%zu duplicates=%zu encode_s=%.3f backend=%s live_free=%zu required=%llu\n",
            images.size(),total,stats.encoded,stats.ram,stats.disk,stats.retained_spill,stats.duplicate,elapsed,
            encoded_gpu?(encoded_cpu?"mixed":"gpu"):(encoded_cpu?"cpu":"cache"),free,(unsigned long long)required);
        return result;
    } catch(const std::exception& e){error=e.what();return nullptr;}
}
std::unique_ptr<VisionPrompt> encode_pictures(const std::string& shard,const std::string& file,
        const std::vector<int32_t>& ids,std::string& error,VisionMode mode,std::size_t headroom,const VisionPoll& poll,bool retain,const std::string& context,const std::string& disk_dir,uint64_t disk_bytes,cp::Store* borrowed,const VisionLendHooks& lend) {
    static thread_local VisionCache cache;
    std::unique_ptr<VisionCache> isolated;
    if(!retain)isolated=std::make_unique<VisionCache>();
    auto& chosen=isolated?*isolated:cache;
    auto p=chosen.prepare(shard,file,ids,context.empty()?shard:context,error,mode,headroom,disk_dir,disk_bytes,disk_bytes?1:0,borrowed,poll,retain,lend);
    if(p)for(const auto& image:p->spans){
        uint64_t hash=0;std::memcpy(&hash,image.digest.data(),sizeof(hash));
        p->image_hashes.push_back({image.begin,image.end-image.begin,hash,image.digest});
    }
    return p;
}
} // namespace strata::hy4_flash
