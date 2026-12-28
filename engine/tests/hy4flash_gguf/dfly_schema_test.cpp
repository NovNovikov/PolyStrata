// Confirm that the real GGUF reader normalizes both DFly2.1 converter variants.
#include "../core/gguf_fixture.hpp"
#include "strata/hy4flash_gguf/dfly21_schema.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace schema = strata::hy4_flash::dfly_schema;
using fixture::Kv;

namespace {
int fails = 0;
const std::string A = schema::kPrefix;
void check(bool valid, const char* label) {
    std::printf("%s: %s\n", label, valid ? "ok" : "FAIL");
    if (!valid) ++fails;
}

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("strata-dfly-schema-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directories(path); }
    ~TempDir() { std::error_code e; fs::remove_all(path, e); }
};

void set(std::vector<Kv>& keys, Kv value) {
    auto it = std::find_if(keys.begin(), keys.end(), [&](const Kv& k) { return k.key == value.key; });
    if (it != keys.end()) *it = std::move(value);
    else keys.push_back(std::move(value));
}
void remove_field(std::vector<Kv>& keys, const std::string& field) {
    keys.erase(std::remove_if(keys.begin(), keys.end(), [&](const Kv& k) { return k.key == A + field; }), keys.end());
}

struct Result {
    schema::V2Correction opts;
    std::vector<std::string> errors;
    bool has(const std::string& part) const {
        return std::any_of(errors.begin(), errors.end(), [&](const std::string& e) { return e.find(part) != e.npos; });
    }
};

Result read(const fs::path& path, const std::vector<Kv>& keys, bool is_v2 = true) {
    fixture::write(path, keys, {});
    const strata::GgufFile f(path.string());
    Result r;
    if (is_v2) r.opts = schema::read_v2_correction(f, 3072, 8, r.errors);
    for (const auto& kv : f.metadata()) {
        if (kv.first.rfind(A, 0) != 0) continue;
        if (!schema::known_arch_key(kv.first.substr(A.size()), is_v2)) r.errors.push_back("unknown key " + kv.first);
    }
    return r;
}

bool valid(const Result& r, uint64_t width = 3072) {
    return r.errors.empty() && r.opts.length == width && r.opts.rank == 128 && r.opts.slots == 7 &&
           r.opts.enabled && r.opts.confidence_with_lc;
}
}  // namespace

int main() {
    const TempDir tmp;
    const auto path = tmp.path / "draft.gguf";
    const std::vector<Kv> common = {
        fixture::str("general.architecture", schema::kArch),
        fixture::u32(A + "schema_version", 2),
        fixture::u32(A + "logit_correction_rank", 128),
        fixture::u32(A + "logit_correction_num_slots", 7),
        fixture::boolean(A + "confidence_head_with_lc", true),
        fixture::boolean(A + "sample_from_anchor", true),
    };
    auto legacy = common;
    for (const auto& k : {
        fixture::boolean(A + "attn_post_proj_norm", true),
        fixture::boolean(A + "enable_logit_correction", true),
        fixture::u32(A + "logit_correction_intermediate_size", 3072),
        fixture::boolean(A + "enable_hidden_correction", false),
        fixture::boolean(A + "use_mtp_fuse012", true),
        fixture::u32(A + "hidden_correction_length", 3072),
    }) legacy.push_back(k);
    check(valid(read(path, legacy)), "legacy 0.2.41 converter: all five keys");

    auto modern = common;
    for (const auto& k : {
        fixture::boolean(A + "has_logit_correction", true),
        fixture::boolean(A + "has_hidden_correction", false),
        fixture::u32(A + "logit_correction_length", 3072),
    }) modern.push_back(k);
    check(valid(read(path, modern)), "canonical 0.2.44 converter");

    auto mixed = legacy;
    for (const auto& k : modern) set(mixed, k);
    check(valid(read(path, mixed)), "agreeing aliases");

    auto width = legacy;
    remove_field(width, "hidden_correction_length");
    set(width, fixture::u32(A + "logit_correction_intermediate_size", 4096));
    check(valid(read(path, width), 4096), "legacy intermediate size drives tensor width");
    auto missing = common;
    remove_field(missing, "logit_correction_num_slots");
    remove_field(missing, "confidence_head_with_lc");
    check(valid(read(path, missing)), "existing v2 fallbacks remain active");

    for (const auto& k : {
        fixture::boolean(A + "has_logit_correction", false),
        fixture::u32(A + "logit_correction_length", 4096),
        fixture::u32(A + "hidden_correction_length", 4096),
    }) {
        auto bad = mixed;
        set(bad, k);
        check(read(path, bad).has("conflicting "), ("reject conflicting alias: " + k.key).c_str());
    }
    for (const auto& k : {
        fixture::u32(A + "enable_logit_correction", 1),
        fixture::boolean(A + "logit_correction_intermediate_size", true),
        fixture::u32(A + "enable_hidden_correction", 0),
        fixture::u32(A + "attn_post_proj_norm", 1),
        fixture::u32(A + "use_mtp_fuse012", 1),
    }) {
        auto bad = legacy;
        set(bad, k);
        check(read(path, bad).has(k.key + " has the wrong type"), ("reject malformed " + k.key).c_str());
    }
    for (const auto& k : {
        fixture::boolean(A + "enable_hidden_correction", true),
        fixture::boolean(A + "has_hidden_correction", true),
        fixture::boolean(A + "attn_post_proj_norm", false),
        fixture::boolean(A + "use_mtp_fuse012", false),
    }) {
        auto bad = legacy;
        set(bad, k);
        check(read(path, bad).has(k.key + " must be "), ("reject unsupported " + k.key).c_str());
    }

    auto unknown = legacy;
    unknown.push_back(fixture::boolean(A + "unsupported_feature", true));
    check(read(path, unknown).has("unknown key " + A + "unsupported_feature"), "unknown architecture keys stay strict");
    auto v1 = legacy;
    set(v1, fixture::u32(A + "schema_version", 1));
    check(read(path, v1, false).has("unknown key " + A + "attn_post_proj_norm"), "v1 does not accept v2 legacy keys");
    return fails ? 1 : 0;
}
