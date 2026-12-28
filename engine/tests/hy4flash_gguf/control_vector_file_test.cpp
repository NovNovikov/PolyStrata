// SPDX-License-Identifier: MIT
#include "strata/hy4flash_gguf/control_vector.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace strata::hy4_flash;
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> void add(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof(T));
}
void str(std::string& out, std::string_view value) {
    add(out, uint64_t(value.size()));
    out.append(value);
}
void kv(std::string& out, const char* key, const char* val) {
    str(out, key);
    add(out, uint32_t(8));
    str(out, val);
}
struct Tensor {
    std::string name;
    int rank = 1;
    int width = kControlWidth;
    uint32_t type = 0;
    bool dependent = false, nan = false;
    bool overlap = false;
};
std::string artifact(std::vector<Tensor> entries, bool maya = false, bool bad_hint = false) {
    std::string out("GGUF"), payload;
    add(out, uint32_t(3));
    add(out, uint64_t(entries.size()));
    add(out, uint64_t(maya ? 5 : 4));
    kv(out, "general.architecture", "controlvector");
    kv(out, "controlvector.model_hint", bad_hint ? "qwen4exp" : "hy_v4");
    kv(out, "controlvector.layers", "1:41");
    str(out, "controlvector.layer_count");
    add(out, uint32_t(4));
    add(out, uint32_t(kControlLayers));
    if (maya) {
        str(out, "maya.ablate.fit_layer");
        add(out, uint32_t(4));
        add(out, uint32_t(7));
    }
    for (const auto& t : entries) {
        str(out, t.name);
        add(out, uint32_t(t.rank == 1 ? 1 : 2));
        add(out, uint64_t(t.width));
        if (t.rank != 1) add(out, uint64_t(t.rank));
        add(out, t.type);
        add(out, uint64_t(t.overlap ? 0 : payload.size()));
        for (int r = 0; r < t.rank; ++r)
            for (int w = 0; w < t.width; ++w) {
                float x = w == (t.dependent ? 0 : r) ? 2.f : w == 0 ? 1.f : 0.f;
                if (t.nan && w == 0) x = std::numeric_limits<float>::quiet_NaN();
                add(payload, x);
            }
        payload.resize((payload.size() + 31) & ~size_t(31), '\0');
    }
    out.resize((out.size() + 31) & ~size_t(31), '\0');
    return out + payload;
}
struct Temp {
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("strata-hy4-cvec-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() { require(std::filesystem::create_directory(dir), "could not create fixture directory"); }
    ~Temp() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    std::string write(std::string_view content) const {
        const auto p = dir / "neutral vector.gguf";
        std::ofstream out(p, std::ios::binary);
        out.write(content.data(), content.size());
        require(bool(out), "could not write fixture");
        return p.string();
    }
};
ControlVectorOptions parse(std::vector<std::string> strings) {
    std::vector<char*> argv;
    for (auto& s : strings) argv.push_back(s.data());
    return control_vector_options(static_cast<int>(argv.size()), argv.data());
}
template<class F> void refuses(F run, std::string_view needle) {
    try { run(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(needle) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("accepted invalid input: " + std::string(needle));
}
}  // namespace

int main(int argc, char** argv) try {
    Temp f;
    auto path = f.write(artifact({{"direction.0"}, {"direction.3", 3}, {"direction.41"}}));
    auto o = parse({"strata-hy4", "--cvec", path + ":0.5"});
    require(o.path == path && o.scale == .5f, "path:scale parse");
    o = parse({"strata-hy4", "--cvec", "C:\\Models\\neutral vector.gguf", "--cvec-scale", "-0.5"});
    require(o.path == "C:\\Models\\neutral vector.gguf" && o.scale == -.5f, "drive colon parse");
    o = parse({"strata-hy4", "--cvec", path, "--cvec-scale", "0"});
    require(o.scale == 0.f, "explicit no-op scale");
    auto model = ControlVectorFile::load(o);
    require(model.layers() == 2 && model.directions() == 4 && model.basis[0].empty(), "defaults ignore layer zero");
    require(model.layer_ranges() == "3,41", "sparse profile display ranges");
    const auto& basis = model.basis[3];
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) {
            double dot = 0;
            for (int j = 0; j < kControlWidth; ++j) dot += double(basis[r*kControlWidth+j]) * basis[k*kControlWidth+j];
            require(std::abs(dot - (r == k)) < 1e-6, "not orthonormal");
        }

    o.layers = "0:0";
    require(ControlVectorFile::load(o).basis[0].size() == kControlWidth, "explicit layer zero");
    o.layers = "2:2";
    refuses([&] { ControlVectorFile::load(o); }, "no directions");
    o.layers = "41:1";
    refuses([&] { ControlVectorFile::load(o); }, "reversed");
    o.layers = "1:42";
    refuses([&] { ControlVectorFile::load(o); }, "0..41");
    o.layers.reset();

    const auto load = [&](std::string data) {
        return ControlVectorFile::load({f.write(data), 1.f, std::nullopt, false});
    };
    refuses([&] { load(artifact({{"direction.1", 1, 128}})); }, "shape");
    refuses([&] { load(artifact({{"direction.1", 1, kControlWidth, 1}})); }, "F32");
    refuses([&] { load(artifact({{"direction.1"}, {"direction.01"}})); }, "unique");
    refuses([&] { load(artifact({{"direction.1", 65}})); }, "rank");
    refuses([&] { load(artifact({{"direction.2", 3, kControlWidth, 0, true}})); }, "dependent");
    refuses([&] { load(artifact({{"direction.2", 1, kControlWidth, 0, false, true}})); }, "nonfinite");
    refuses([&] { auto bytes = artifact({{"direction.1"}}); bytes.pop_back(); load(bytes); }, "truncated");
    refuses([&] { load(artifact({{"direction.1"}, {"direction.2", 1, kControlWidth, 0, false, false, true}})); }, "overlapping");
    refuses([&] { load(artifact({{"direction.1"}}, false, true)); }, "model_hint");
    const auto global = load(artifact({{"direction.1"}}, true));
    require(global.layers() == 41 && global.basis[1] == global.basis[41], "Maya global placement");
    require(global.layer_ranges() == "1:41", "contiguous profile display range");
    refuses([&] { load(artifact({{"direction.2"}}, true)); }, "Maya");
    refuses([&] { parse({"prog", "--cvec-scale", "1"}); }, "specify");
    refuses([&] { parse({"prog", "--cvec", "--serve"}); }, "needs a value");
    refuses([&] { parse({"prog", "--cvec", "a", "--cvec", "b"}); }, "one --cvec");
    refuses([&] { parse({"prog", "--cvec", "a.gguf:1", "--cvec-scale", "2"}); }, "not both");
    refuses([&] { parse({"prog", "--cvec", path, "--cvec-scale", "nan"}); }, "finite");
    refuses([&] { parse({"prog", "--cvec", path, "--cvec-scale", "inf"}); }, "finite");
    refuses([&] { parse({"prog", "--cvec=ignored"}); }, "two arguments");
    refuses([&] { parse({"prog", "--cvec", ":1.0"}); }, "specify");
    {
        for (auto flag : {"--gpu-mode=peer", "--parallel=2", "--batch=2", "--slots=4"}) {
            std::string opt(flag), exe("prog");
            char* raw[]{exe.data(), opt.data()};
            refuses([&] { validate_control_vector_launch(2, raw); }, "one CUDA GPU");
        }
    }
    if (argc > 1) {
        const auto example = ControlVectorFile::load({argv[1], 1.f, std::nullopt, false});
        std::cout << "Example GGUF: " << example.layers() << " layers, " << example.directions() << " directions\n";
    }
    std::cout << "Control-vector GGUF/CLI validation and F64 basis oracle passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
