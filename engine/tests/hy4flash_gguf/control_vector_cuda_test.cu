// SPDX-License-Identifier: MIT
#include "strata/hy4flash_gguf/control_vector.hpp"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::hy4_flash;
namespace {
void verify(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Buffers {
    float *work = nullptr, *input = nullptr, *result = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Buffers() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (input) cudaFree(input);
        if (work) cudaFree(work);
        if (result) cudaFree(result);
    }
};
}  // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("no CUDA device: control-vector residual/graph oracle skipped");
        return 77;
    }
    constexpr int one = kControlStreams, window = 7 * one, prompt = 85 * one;
    constexpr size_t n = size_t(prompt) * kControlWidth;
    const auto bytes = n * sizeof(float);
    ControlVectorFile file;
    file.scale = 0.3f;
    // Three orthonormal, dense-within-disjoint-support directions.
    auto& basis = file.basis[3];
    basis.resize(3 * kControlWidth);
    for (int j = 0; j < kControlWidth; ++j)
        basis[(j % 3) * kControlWidth + j] = ((j / 3) & 1 ? -1.f : 1.f) / 32.f;
    DeviceControlVector device(file);
    ControlVectorFile off;
    off.scale = 0;
    off.basis[3] = basis;
    DeviceControlVector zero(off);
    Buffers b;
    verify(cudaMalloc(&b.input, bytes));
    verify(cudaMalloc(&b.work, bytes));
    verify(cudaMalloc(&b.result, bytes));
    verify(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));

    std::vector<float> input(n), result(n);
    auto check = [&](int rows, float scale) {
        for (int r = 0; r < prompt; ++r) {
            const size_t at = size_t(r) * kControlWidth;
            double dot[3]{};
            for (int j = 0; j < kControlWidth && r < rows; ++j) {
                const int k = j % 3;
                dot[k] += double(input[at+j]) * basis[k * kControlWidth + j];
            }
            for (int j = 0; j < kControlWidth; ++j) {
                const int k = j % 3;
                const double expect = input[at+j] - scale * dot[k] * basis[k*kControlWidth+j];
                if (!std::isfinite(result[at+j]) || std::abs(result[at+j] - expect) > 2e-6)
                    throw std::runtime_error("projection differs from F64 oracle or touched a row beyond its range");
            }
        }
    };
    auto prepare = [&](int salt) {
        for (size_t j = 0; j < n; ++j) input[j] = float(int((j * 17 + salt) % 97) - 48) / 32;
        verify(cudaMemcpy(b.input, input.data(), bytes, cudaMemcpyHostToDevice));
    };
    auto run = [&](int rows, ControlVectorSlice v) {
        verify(cudaMemcpyAsync(b.work, b.input, bytes, cudaMemcpyDeviceToDevice, b.stream));
        project_control_rows(b.work, rows, v, b.stream);
        verify(cudaMemcpyAsync(b.result, b.work, bytes, cudaMemcpyDeviceToDevice, b.stream));
    };
    const auto read = [&] {
        verify(cudaStreamSynchronize(b.stream));
        verify(cudaMemcpy(result.data(), b.result, bytes, cudaMemcpyDeviceToHost));
    };

    prepare(1);
    for (int rows : {one, window, prompt}) {
        run(rows, device.at(3)); read(); check(rows, file.scale);
    }
    run(prompt, device.at(2)); read();
    if (result != input) throw std::runtime_error("inactive layer changed data");
    run(prompt, zero.at(3)); read();
    if (result != input) throw std::runtime_error("zero-scale profile changed data");

    verify(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal));
    run(window, device.at(3));
    verify(cudaStreamEndCapture(b.stream, &b.graph));
    verify(cudaGraphInstantiate(&b.exec, b.graph, 0));
    for (int salt : {2, 3, 5}) {
        prepare(salt);
        verify(cudaGraphLaunch(b.exec, b.stream)); read(); check(window, file.scale);
    }
    std::puts("one-token / verification window / prefill / CUDA replay match F64 residual oracle");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
