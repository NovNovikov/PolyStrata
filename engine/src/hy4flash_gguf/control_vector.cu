// SPDX-License-Identifier: MIT
// Projection math adapted from Tundra's engine/include/strata/tp/cvec_tp.hpp,
// copyright (c) 2026 Alexey Fateev (alesha-pro) and Strata contributors.
#include "strata/hy4flash_gguf/control_vector.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
constexpr int kThreads = 512;
constexpr int kItems = kControlWidth / kThreads;
static_assert(kItems * kThreads == kControlWidth);

__global__ void project_rows(float* state, ControlVectorSlice cv) {
    __shared__ float partial[kThreads / 32];
    const int lane = threadIdx.x & 31;
    const auto i = threadIdx.x;
    float x[kItems], delta[kItems]{};
    auto* row = state + static_cast<std::size_t>(blockIdx.x) * kControlWidth + i;
#pragma unroll
    for (int j = 0; j < kItems; ++j) x[j] = row[j * kThreads];
    for (int r = 0; r < cv.rank; ++r) {
        float dot = 0.f, u[kItems];
#pragma unroll
        for (int j = 0; j < kItems; ++j) {
            u[j] = cv.basis[r * kControlWidth + j * kThreads + i];
            dot = __fmaf_rn(x[j], u[j], dot);
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (!lane) partial[i >> 5] = dot;
        __syncthreads();
        dot = lane < kThreads / 32 ? partial[lane] : 0.f;
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kItems; ++j) delta[j] = __fmaf_rn(dot, u[j], delta[j]);
    }
#pragma unroll
    for (int j = 0; j < kItems; ++j)
        row[j * kThreads] = __fmaf_rn(-cv.scale, delta[j], x[j]);
}

[[noreturn]] void gpu_error(const char* stage, cudaError_t code) {
    throw std::runtime_error(std::string("Hy4.1 control vector ") + stage + ": " + cudaGetErrorString(code));
}
}  // namespace

DeviceControlVector::DeviceControlVector(const ControlVectorFile& file) {
    if (file.scale == 0.f) return;
    std::vector<float> joined;
    joined.reserve(file.directions() * kControlWidth);
    for (const auto& layer : file.basis) joined.insert(joined.end(), layer.begin(), layer.end());
    if (joined.empty()) return;
    const auto bytes = joined.size() * sizeof(float);
    const auto allocated = cudaMalloc(&buffer_, bytes);
    if (allocated != cudaSuccess) gpu_error("allocation failed", allocated);
    const auto copied = cudaMemcpy(buffer_, joined.data(), bytes, cudaMemcpyHostToDevice);
    if (copied != cudaSuccess) {
        cudaFree(buffer_);
        buffer_ = nullptr;
        gpu_error("upload failed", copied);
    }
    std::size_t at = 0;
    for (int i = 0; i < kControlLayers; ++i) {
        const auto cells = file.basis[i].size();
        if (cells) views_[i] = {buffer_ + at, static_cast<int>(cells / kControlWidth), file.scale};
        at += cells;
    }
}

DeviceControlVector::~DeviceControlVector() {
    if (buffer_) cudaFree(buffer_);
}

void project_control_rows(float* state, int rows, ControlVectorSlice cv, void* stream) {
    if (!cv.basis) return;
    project_rows<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(state, cv);
    // Do not clear errors: the caller's graph recovery inspects capture status.
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) gpu_error("launch failed", status);
}
}  // namespace strata::hy4_flash
