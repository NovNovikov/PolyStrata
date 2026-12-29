// Host planner can also run without a CUDA SDK:
//   c++ -std=c++20 -x c++ -Iengine/include .../mapped_expert_gather_test.cu -o /tmp/gather-test
#include "strata/hy4flash_gguf/mapped_expert_gather.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::hy4_flash;
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include "../../src/hy4flash_gguf/mapped_expert_gather.inc"
#endif

static void require(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why); std::exit(1); }
}
struct Miss { int expert, slot; };
static constexpr int cap = 4;
static constexpr std::size_t stride[3] = {128,64,96};
static constexpr std::size_t payload[3] = {113,31,96}; // odd tail, short tail, exact vector
static constexpr std::size_t dest_plane[3] = {64,64+cap*128,64+cap*(128+64)};
static constexpr uint64_t pitch = 128+64+96;
static constexpr uint64_t src_bytes = 16 + cap * pitch;
static constexpr uint64_t dst_bytes = dest_plane[2] + cap*96 + 32;
static const auto offset = [](int expert, uint64_t& src) {
    if (expert < 0 || expert >= cap) return false;
    src = 16 + uint64_t(expert) * pitch; return true;
};

int main() {
    MappedExpertGather plan;
    const auto make = [&](const std::vector<Miss>& m, uint64_t src = src_bytes, uint64_t dst = dst_bytes) {
        return plan_mapped_expert_gather(plan,m,cap,src,dst,payload,dest_plane,stride,offset);
    };
    const std::vector<Miss> misses = {{2,3}, {0,0}, {2,1}};
    require(make(misses) && plan.count == 3, "shuffled mixed-plane group, repeated source is allowed");
    auto ok_plan = plan;
    require(!make({{1,1},{2,1}}), "duplicate destination must stay ordered in DMA route");
    require(!make({{1,4}}), "out-of-range slot");
    require(!make({{-1,0}}), "out-of-range expert");
    require(!make({}), "empty group");
    require(!make({{3,3}}, src_bytes - 1), "source extent checked");
    require(!make({{3,3}}, src_bytes, dst_bytes - 33), "destination extent checked");
    std::size_t overlap[3] = {64, 64+cap*128-16, dest_plane[2]};
    require(!plan_mapped_expert_gather(plan, misses,cap,src_bytes,dst_bytes,payload,overlap,stride,offset),
            "role overlap rejected before any kernel");
    std::size_t unaligned[3] = {65, dest_plane[1], dest_plane[2]};
    require(!plan_mapped_expert_gather(plan,misses,cap,src_bytes,dst_bytes,payload,unaligned,stride,offset),
            "unaligned vector access never submitted");
    constexpr uint64_t high = uint64_t(6) << 30;
    auto large_offset = [](int expert, uint64_t& src) { if (!offset(expert,src)) return false; src += high; return true; };
    require(plan_mapped_expert_gather(plan,misses,cap,src_bytes+high,dst_bytes,payload,dest_plane,stride,large_offset)
            && plan.jobs[0].source == high + 16 + 2*pitch, "64-bit host offset above 4GiB");
    constexpr int n = int(kMappedExpertGatherJobs);
    std::vector<Miss> wide;
    for (int i = 0; i < n; ++i) wide.push_back({i,i});
    const std::size_t wide_planes[] = {0,n*128,n*(128+64)};
    auto wide_src = [](int i, uint64_t& src) { src = uint64_t(i)*pitch; return true; };
    require(plan_mapped_expert_gather(plan,wide,n,n*pitch,n*pitch,payload,wide_planes,stride,wide_src)
            && plan.count == n, "max by-value group accepted");
    wide.push_back({n,n});
    require(!plan_mapped_expert_gather(plan,wide,n,n*pitch,n*pitch,payload,wide_planes,stride,wide_src),
            "larger group must fall back before launch");

    std::vector<uint8_t> source(src_bytes);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = uint8_t((i*37 + 91) % 251);
    std::vector<uint8_t> expected(dst_bytes, 0xd7), actual(expected);
    for (const auto& m : misses) {
        uint64_t src = 0; require(offset(m.expert,src), "reference source");
        std::size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            std::memcpy(expected.data()+dest_plane[r]+m.slot*stride[r],source.data()+src+off,payload[r]);
            off += stride[r];
        }
    }
#ifdef __CUDACC__
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::puts("PASS planner; SKIP mapped kernel (no CUDA device)");
        return 77;
    }
    void* host = nullptr; void* alias = nullptr;
    uint8_t* dst = nullptr;
    cudaStream_t stream{};
    require(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking) == cudaSuccess, "supplier stream");
    require(cudaHostAlloc(&host,src_bytes,cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&alias,host,0) == cudaSuccess, "mapped storage alias");
    std::memcpy(host,source.data(),src_bytes);
    require(cudaMalloc(&dst,dst_bytes) == cudaSuccess &&
            cudaMemsetAsync(dst,0xd7,dst_bytes,stream) == cudaSuccess, "device destination canaries");
    const auto* src = static_cast<const uint8_t*>(alias);
    void* args[] = {&src, &dst, &ok_plan};
    require(cudaLaunchKernel((const void*)hy4_gather_experts_k,dim3(8,ok_plan.count,3),dim3(128),args,0,stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess &&
            cudaMemcpy(actual.data(),dst,dst_bytes,cudaMemcpyDeviceToHost) == cudaSuccess, "actual gather and completion");
    require(cudaFree(dst) == cudaSuccess && cudaFreeHost(host) == cudaSuccess &&
            cudaStreamDestroy(stream) == cudaSuccess, "resources drain before release");
#else
    for (unsigned j = 0; j < ok_plan.count; ++j)
        for (int r = 0; r < 3; ++r)
            std::memcpy(actual.data()+ok_plan.dest_plane[r]+ok_plan.jobs[j].slot*ok_plan.dest_stride[r],
                        source.data()+ok_plan.jobs[j].source+ok_plan.source_plane[r],ok_plan.bytes[r]);
#endif
    require(actual == expected,"every payload byte equal, including tails and untouched padding/slots");
    std::puts("PASS mapped gather plan, fallback boundaries, mixed strides, exact payload and canaries");
}
