// SPDX-License-Identifier: MIT
// Hy4.1 control-vector file and CLI compatibility adapted from Tundra
// (alesha-pro/Tundra c5d5249016a5cf1e0450a1e9e31a6c623c18f889).
#pragma once
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace strata::hy4_flash {
inline constexpr int kControlLayers = 42;
inline constexpr int kControlWidth = 3072;
inline constexpr int kControlStreams = 4;
inline constexpr int kControlMaxRank = 64;

struct ControlVectorOptions {
    std::string path;
    float scale = 1.f;
    std::optional<std::string> layers;
    bool check = false;
};

// One startup profile. No files or changes are accepted from inference requests.
ControlVectorOptions control_vector_options(int argc, char** argv);
void validate_control_vector_launch(int argc, char** argv);

struct ControlVectorFile {
    std::array<std::vector<float>, kControlLayers> basis;
    float scale = 1.f;
    static ControlVectorFile load(const ControlVectorOptions& opts);
    int layers() const;
    std::string layer_ranges() const;
    std::size_t directions() const;
};

struct ControlVectorSlice {
    const float* basis = nullptr;
    int rank = 0;
    float scale = 1.f;
};

// Lifetime is the worker lifetime, including all of its CUDA graphs and RAM KV.
// Do not replace these addresses while any such state can refer to them.
class DeviceControlVector {
public:
    explicit DeviceControlVector(const ControlVectorFile& file);
    ~DeviceControlVector();
    DeviceControlVector(const DeviceControlVector&) = delete;
    DeviceControlVector& operator=(const DeviceControlVector&) = delete;
    const ControlVectorSlice& at(int layer) const { return views_[layer]; }

private:
    float* buffer_ = nullptr;
    std::array<ControlVectorSlice, kControlLayers> views_{};
};

// Each row is one HC stream of one token. All projections in a basis use the
// original row, not the result of earlier projections.
void project_control_rows(float* state, int rows, ControlVectorSlice cv, void* stream);
}  // namespace strata::hy4_flash
