#pragma once

// The native CUDA GGUF wire contract (not the older .strata shape runner).
#include "strata/hy4flash_gguf/sampler.hpp"

#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace strata::hy4_flash {

template <typename Number>
inline bool gen_number(std::string_view text, Number& out) {
    if (text.empty()) return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size()) return false;
    if constexpr (std::is_floating_point_v<Number>) return std::isfinite(out);
    return true;
}

inline bool gen_bit(std::string_view text, bool& out) {
    if (text != "0" && text != "1") return false;
    out = text == "1";
    return true;
}

inline bool decode_image_bundle(std::string_view hex, std::string& path) {
    if (hex.empty() || hex.size() % 2 || hex.size() > 2 * 131072) return false;
    const auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    path.clear();
    path.reserve(hex.size() / 2);
    for (std::size_t n = 0; n < hex.size(); n += 2) {
        const int hi = digit(hex[n]), lo = digit(hex[n + 1]);
        if (hi < 0 || lo < 0) return false;
        const int c = hi * 16 + lo;
        if (c == 0) return false;
        path.push_back((char) c);
    }
    return true;
}

// GEN [keys] <id,...>; GENI additionally puts image_bundle_hex=<UTF-8
// path bytes in hex> immediately before ids. Accept the old single-field
// GENI path as well, but never confuse an image on GEN with text inference.
inline bool parse_gen(const std::string& line, int& max_new, SamplerConfig& sc, bool& keep_turn,
                      bool& reuse_prompt, bool& ignore_eos, bool cvec_active, std::vector<int>& marks,
                      bool& use_disk, std::vector<std::int32_t>& ids, std::string& picture_path,
                      std::string& err, std::vector<std::int32_t>* predictions=nullptr) {
    if(predictions)predictions->clear();
    std::vector<std::string_view> f;
    const std::string_view input = line;
    for (std::size_t i = 0; i < input.size();) {
        while (i < input.size() && input[i] == ' ') ++i;
        const auto start = i;
        while (i < input.size() && input[i] != ' ') ++i;
        if (i > start) f.push_back(input.substr(start, i - start));
    }
    if (f.size() < 3 || (f[0] != "GEN" && f[0] != "GENI")) {
        err = "GEN needs a token count and ids";
        return false;
    }
    if (!gen_number(f[1], max_new) || max_new < 1) {
        err = "GEN max_new must be a positive integer";
        return false;
    }
    const bool picture = f[0] == "GENI";
    std::size_t option_end = f.size() - 1;
    picture_path.clear();
    if (picture) {
        if (f.size() < 4) { err = "GENI needs a picture bundle"; return false; }
        const auto path_arg = f[--option_end];
        constexpr std::string_view tag = "image_bundle_hex=";
        if (path_arg.substr(0, tag.size()) == tag) {
            if (!decode_image_bundle(path_arg.substr(tag.size()), picture_path)) {
                err = "GENI invalid image_bundle_hex";
                return false;
            }
        } else {
            // Compatibility with old server.py (no escaping; one positional path).
            picture_path.assign(path_arg);
        }
    }

    std::vector<std::string_view> seen;
    for (std::size_t i = 2; i < option_end; ++i) {
        const auto eq = f[i].find('=');
        if (eq == std::string_view::npos || eq == 0) { err = "GEN expected key=value"; return false; }
        const auto k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (std::find(seen.begin(), seen.end(), k) != seen.end()) {
            err = "GEN duplicate key " + std::string(k);
            return false;
        }
        seen.push_back(k);
        bool valid = true;
        if (k == "temperature") valid = gen_number(v, sc.temperature) && sc.temperature >= 0;
        else if (k == "top_p") valid = gen_number(v, sc.top_p) && sc.top_p >= 0 && sc.top_p <= 1;
        else if (k == "top_k") {
            valid = gen_number(v, sc.top_k) && sc.top_k >= -1;
            if (sc.top_k == -1) sc.top_k = 0;
        }
        else if (k == "min_p") valid = gen_number(v, sc.min_p) && sc.min_p >= 0 && sc.min_p <= 1;
        else if (k == "penalty_repeat") valid = gen_number(v, sc.repeat_penalty) && sc.repeat_penalty > 0;
        else if (k == "penalty_freq") valid = gen_number(v, sc.frequency_penalty);
        else if (k == "penalty_present") valid = gen_number(v, sc.presence_penalty);
        else if (k == "penalty_last_n") valid = gen_number(v, sc.repeat_last) && sc.repeat_last >= -1;
        else if (k == "cache_prompt") valid = gen_bit(v, reuse_prompt);
        else if (k == "ignore_eos") valid = gen_bit(v, ignore_eos);
        else if (k == "ckpt") valid = gen_bit(v, keep_turn);
        else if (k == "seed") valid = gen_number(v, sc.seed);
        else if(k=="prediction" && predictions){
            for(std::size_t at=0;at<v.size();){
                auto end=v.find(',',at);if(end==std::string_view::npos)end=v.size();
                int32_t id=0;if(!gen_number(v.substr(at,end-at),id)||id<0){err="GEN invalid prediction";return false;}
                predictions->push_back(id);at=end+1;
            }
            if(v.empty()||v.back()==','){err="GEN invalid prediction";return false;}
        }
        else if (k == "hck") {
            use_disk = true;
            if (v != "read") {
                std::size_t at = 0;
                while (at < v.size()) {
                    auto end = v.find(',', at);
                    if (end == std::string_view::npos) end = v.size();
                    int n = 0;
                    if (!gen_number(v.substr(at, end - at), n) || n <= 0 || marks.size() >= 5) {
                        err = "invalid hck checkpoint depths"; return false;
                    }
                    marks.push_back(n);
                    at = end + 1;
                }
                if (marks.empty() || v.back() == ',') { err = "empty hck depth"; return false; }
            }
        } else if (k == "cvec") {
            bool enabled = false;
            valid = gen_bit(v, enabled);
            if (valid && cvec_active != enabled) {
                err = cvec_active
                    ? "Hy4.1 control vector is fixed for this worker: restart without --cvec to disable it"
                    : "Hy4.1 control vector is not active: restart with --cvec to enable it";
                return false;
            }
        } else {
            err = "GEN unsupported key " + std::string(k);
            return false;
        }
        if (!valid) { err = "GEN invalid " + std::string(k); return false; }
    }

    ids.clear();
    const auto last = f.back();
    for (std::size_t i = 0; i < last.size();) {
        auto end = last.find(',', i);
        if (end == std::string_view::npos) end = last.size();
        std::int32_t id = 0;
        if (!gen_number(last.substr(i, end - i), id) || id < 0) {
            err = "GEN invalid token id";
            return false;
        }
        ids.push_back(id);
        i = end + 1;
    }
    if (ids.empty() || last.back() == ',') { err = "GEN invalid ids"; return false; }
    // Preserve native Hy4's historical interpretation: 0 is another way to turn nucleus off.
    if (sc.top_p == 0.0f) sc.top_p = 1.0f;
    return true;
}

}  // namespace strata::hy4_flash
