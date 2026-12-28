// SPDX-License-Identifier: MIT
// File semantics and basis normalization adapted from alesha-pro/Tundra
// (MIT; downstream/hy41/src/hy4flash_gguf/cvec_load.hpp).
#include "strata/hy4flash_gguf/control_vector.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace strata::hy4_flash {
namespace {
[[noreturn]] void reject(const std::string& why) {
    throw std::invalid_argument("Hy4.1 control vector: " + why);
}

std::filesystem::path utf8_path(const std::string& path) {
#if defined(__cpp_char8_t)
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
#else
    return std::filesystem::u8path(path);
#endif
}

float read_scale(std::string_view value) {
    const std::string str(value);
    char* end = nullptr;
    errno = 0;
    const float x = std::strtof(str.c_str(), &end);
    if (str.empty() || end == str.data() || end != str.data() + str.size() ||
        str.find_first_of(" \t\r\n") != std::string::npos || errno == ERANGE || !std::isfinite(x))
        reject("expected a finite scale");
    return x;
}

int read_layer(std::string_view s) {
    int value = -1;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (ec != std::errc{} || end != s.data() + s.size() || value < 0 || value >= kControlLayers)
        reject("layer must be in 0..41");
    return value;
}

void orthonormalize(std::vector<float>& basis, int rank) {
    // Re-orthogonalized modified Gram-Schmidt. Use the original F32 data in
    // double and round to F32 only after each completed basis row is normalized.
    std::vector<double> x(basis.begin(), basis.end());
    for (int r = 0; r < rank; ++r) {
        double* row = x.data() + r * kControlWidth;
        double original = 0.0;
        for (int j = 0; j < kControlWidth; ++j) original += row[j] * row[j];
        if (!std::isfinite(original) || original == 0.0) reject("nonfinite or zero basis row");
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < r; ++k) {
                const double* prev = x.data() + k * kControlWidth;
                double dot = 0.0;
                for (int j = 0; j < kControlWidth; ++j) dot += row[j] * prev[j];
                for (int j = 0; j < kControlWidth; ++j) row[j] -= dot * prev[j];
            }
        }
        double norm = 0.0;
        for (int j = 0; j < kControlWidth; ++j) norm += row[j] * row[j];
        if (!std::isfinite(norm) || norm <= original * 1e-12) reject("dependent basis rows");
        norm = std::sqrt(norm);
        for (int j = 0; j < kControlWidth; ++j)
            basis[r * kControlWidth + j] = static_cast<float>(row[j] /= norm);
    }
}
}  // namespace

ControlVectorOptions control_vector_options(int argc, char** argv) {
    ControlVectorOptions opt;
    std::optional<float> explicit_scale;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--cvec-check") {
            if (opt.check) reject("duplicate --cvec-check");
            opt.check = true;
            continue;
        }
        if (flag != "--cvec" && flag != "--cvec-scale" && flag != "--cvec-layers") {
            if (flag.rfind("--cvec=", 0) == 0 || flag.rfind("--cvec-scale=", 0) == 0 ||
                flag.rfind("--cvec-layers=", 0) == 0)
                reject("write the option and its value as two arguments");
            continue;
        }
        if (++i == argc || !*argv[i] || std::string_view(argv[i]).rfind("--", 0) == 0)
            reject(std::string(flag) + " needs a value");
        if (flag == "--cvec") {
            if (!opt.path.empty()) reject("only one --cvec file per worker is supported");
            opt.path = argv[i];
        } else if (flag == "--cvec-scale") {
            if (explicit_scale) reject("duplicate --cvec-scale");
            explicit_scale = read_scale(argv[i]);
        } else {
            if (opt.layers) reject("duplicate --cvec-layers");
            opt.layers = argv[i];
        }
    }
    if (opt.path.empty()) {
        if (explicit_scale || opt.layers || opt.check) reject("specify --cvec FILE.gguf");
        return opt;
    }
    // A drive colon (C:\\...) or a colon in an existing filename is not a
    // scale. Explicit --cvec-scale avoids all ambiguity on Windows.
    std::error_code ec;
    const auto last = opt.path.rfind(':');
    const auto slash = opt.path.find_last_of("/\\");
    if (last != std::string::npos && last != 1 && (slash == std::string::npos || slash < last) &&
        !std::filesystem::is_regular_file(utf8_path(opt.path), ec)) {
        if (explicit_scale) reject("use FILE:SCALE or --cvec-scale, not both");
        opt.scale = read_scale(std::string_view(opt.path).substr(last + 1));
        opt.path.resize(last);
        if (opt.path.empty()) reject("specify --cvec FILE.gguf");
    } else if (explicit_scale) {
        opt.scale = *explicit_scale;
    }
    return opt;
}

void validate_control_vector_launch(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view raw(argv[i]);
        const auto sep = raw.find('=');
        const auto flag = raw.substr(0, sep);
        const std::string_view val = sep != std::string_view::npos ? raw.substr(sep + 1) :
                                     i + 1 < argc ? argv[i + 1] : "";
        const bool slots = flag == "--slots" || flag == "--batch";
        if (flag == "--hy4-peer-device" || flag == "--layer-split" ||
            (flag == "--gpu-mode" && val != "single") ||
            (flag == "--gpus" && (val.empty() || val.find(',') != std::string_view::npos)) ||
            (flag == "--parallel" && val != "1") || (slots && val != "0" && val != "1"))
            reject("control vectors are supported on one CUDA GPU and one slot per worker");
    }
    if (const char* peer = std::getenv("STRATA_HY4_FLASH_PEER_DEVICE"); peer && *peer)
        reject("unset STRATA_HY4_FLASH_PEER_DEVICE: control vectors require one CUDA GPU");
}

ControlVectorFile ControlVectorFile::load(const ControlVectorOptions& opt) {
    // A control-vector file is small; read it once into a bounded buffer. Unlike
    // a model GGUF it does not need mmap, split shards, or large metadata arrays.
    constexpr auto max_file = 32 * 1024 * 1024;
    std::ifstream in(utf8_path(opt.path), std::ios::binary | std::ios::ate);
    if (!in) reject("cannot open " + opt.path);
    const auto bytes = in.tellg();
    if (bytes < 24 || bytes > max_file) reject("expected a GGUF v3 file of at most 32 MiB");
    std::vector<uint8_t> data(static_cast<std::size_t>(bytes));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())))
        reject("cannot read " + opt.path);

    Cursor c(data.data(), data.size());
    if (c.read<uint32_t>() != 0x46554747u || c.read<uint32_t>() != 3)
        reject("expected GGUF v3");
    const auto tensors = c.read<uint64_t>(), keys = c.read<uint64_t>();
    if (!tensors || tensors > kControlLayers || keys > 256)
        reject("invalid number of tensors or metadata entries");
    std::map<std::string, MetaValue> metadata;
    for (uint64_t i = 0; i < keys; ++i) {
        auto key = c.str();
        const auto type = static_cast<MetaType>(c.read<uint32_t>());
        if (type == MetaType::ARRAY) reject("unexpected metadata array");
        if (!metadata.emplace(std::move(key), read_value(c, type)).second)
            reject("duplicate metadata key");
    }
    const auto get = [&](const char* key) -> const MetaValue* {
        const auto it = metadata.find(key);
        return it == metadata.end() ? nullptr : &it->second;
    };
    const auto* arch = get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "controlvector")
        reject("expected general.architecture=controlvector");
    if (const auto* n = get("controlvector.layer_count");
        n && (n->type != MetaType::U32 || n->u != kControlLayers))
        reject("controlvector.layer_count does not match Hy4.1");
    if (const auto* hint = get("controlvector.model_hint"); hint &&
        (hint->type != MetaType::STRING ||
         (hint->s != "hy_v4" && hint->s != "hy_v4_flash" && hint->s != "hy4-flash")))
        reject("controlvector.model_hint does not name Hy4.1");
    const auto* defaults = get("controlvector.layers");
    if (defaults && defaults->type != MetaType::STRING) reject("invalid controlvector.layers");
    const std::string span = opt.layers ? *opt.layers : defaults ? defaults->s : "1:41";
    const auto sep = span.find(':');
    if (sep == std::string::npos) reject("expected an inclusive first:last layer range");
    const int first = read_layer(std::string_view(span).substr(0, sep));
    const int last = read_layer(std::string_view(span).substr(sep + 1));
    if (first > last) reject("layer range is reversed");

    struct Tensor { int rank = 0; uint64_t offset = 0; };
    std::array<Tensor, kControlLayers> entries{};
    for (uint64_t i = 0; i < tensors; ++i) {
        const std::string name = c.str();
        if (name.rfind("direction.", 0) != 0) reject("unexpected tensor " + name);
        const int layer = read_layer(std::string_view(name).substr(10));
        const auto nd = c.read<uint32_t>();
        if (nd < 1 || nd > 2 || c.read<uint64_t>() != kControlWidth)
            reject("expected tensors of shape [3072] or [3072, rank]");
        const uint64_t rank = nd == 2 ? c.read<uint64_t>() : 1;
        if (!rank || rank > kControlMaxRank || c.read<uint32_t>() != 0 || entries[layer].rank)
            reject("expected unique F32 tensors of rank 1..64");
        entries[layer] = {static_cast<int>(rank), c.read<uint64_t>()};
    }
    uint64_t alignment = 32;
    if (const auto* a = get("general.alignment")) {
        alignment = a->u;
        if (a->type != MetaType::U32 || !alignment || alignment > 4096 || (alignment & (alignment - 1)))
            reject("invalid GGUF alignment");
    }
    const uint64_t start = (c.pos() + alignment - 1) & ~(alignment - 1);
    if (start > data.size()) reject("truncated tensor directory");
    const uint64_t available = data.size() - start;

    ControlVectorFile out;
    out.scale = opt.scale;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (int i = 0; i < kControlLayers; ++i) {
        const auto [rank, offset] = entries[i];
        if (!rank) continue;
        const auto count = static_cast<std::size_t>(rank) * kControlWidth;
        const auto payload = count * sizeof(float);
        if (offset > available || payload > available - offset)
            reject("truncated direction." + std::to_string(i));
        if (offset % alignment) reject("misaligned tensor payload");
        spans.emplace_back(offset, offset + payload);
        auto& dst = out.basis[i];
        dst.resize(count);
        std::memcpy(dst.data(), data.data() + start + offset, payload);
        orthonormalize(dst, rank);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i-1].second) reject("overlapping vector payloads");

    // A Maya global direction is stored once at direction.1; its fit layer is
    // provenance, not its application range. Other sparse files stay sparse.
    if (get("maya.ablate.fit_layer")) {
        if (tensors != 1 || entries[1].rank != 1) reject("invalid Maya global direction");
        for (auto& row : out.basis) row = out.basis[1];
    }
    for (int i = 0; i < kControlLayers; ++i)
        if (i < first || i > last) out.basis[i].clear();
    if (!out.layers()) reject("no directions in the selected layers");
    return out;
}

int ControlVectorFile::layers() const {
    return static_cast<int>(std::count_if(basis.begin(), basis.end(), [](const auto& r) { return !r.empty(); }));
}

std::string ControlVectorFile::layer_ranges() const {
    std::string ranges;
    for (int i = 0; i < kControlLayers; ++i) {
        if (basis[i].empty()) continue;
        const int lo = i;
        while (i + 1 < kControlLayers && !basis[i+1].empty()) ++i;
        if (!ranges.empty()) ranges += ',';
        ranges += std::to_string(lo);
        if (i != lo) ranges += ':' + std::to_string(i);
    }
    return ranges;
}

std::size_t ControlVectorFile::directions() const {
    std::size_t n = 0;
    for (const auto& row : basis) n += row.size() / kControlWidth;
    return n;
}
}  // namespace strata::hy4_flash
