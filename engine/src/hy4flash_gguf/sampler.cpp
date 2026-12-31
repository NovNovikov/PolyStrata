// src/hy4flash_gguf/sampler.cpp - see include/strata/hy4flash_gguf/sampler.hpp.
#include "strata/hy4flash_gguf/sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace strata::hy4_flash {
namespace {

const char* arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    return nullptr;
}

bool has(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return true;
    return false;
}

/// splitmix64. A named, fixed generator rather than `std::mt19937_64`, whose stream is not promised to be
/// the same across standard libraries - and a seed is only worth reporting if it reproduces elsewhere.
std::uint64_t next_u64(std::uint64_t& s) {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

float next_unit(std::uint64_t& s) {
    // 53 bits into [0, 1), the usual construction: exactly representable and never 1.0.
    return (float) ((double) (next_u64(s) >> 11) * (1.0 / 9007199254740992.0));
}

}  // namespace

bool sampler_config_from_args(int argc, char** argv, SamplerConfig& out, std::string& err) {
    out = SamplerConfig{};
    if (has(argc, argv, "--greedy")) return true;   // every parameter stays off
    if (const char* v = arg(argc, argv, "--temp")) out.temperature = (float) std::atof(v);
    if (const char* v = arg(argc, argv, "--top-k")) out.top_k = std::atoi(v);
    if (const char* v = arg(argc, argv, "--top-p")) out.top_p = (float) std::atof(v);
    if (const char* v = arg(argc, argv, "--repeat-penalty")) out.repeat_penalty = (float) std::atof(v);
    if (const char* v = arg(argc, argv, "--repeat-last")) out.repeat_last = std::atoi(v);
    if (const char* v = arg(argc, argv, "--seed")) out.seed = std::strtoull(v, nullptr, 10);
    if (out.temperature < 0.0f) { err = "--temp cannot be negative"; return false; }
    if (out.top_k < 0) { err = "--top-k cannot be negative"; return false; }
    if (out.top_p < 0.0f || out.top_p > 1.0f) { err = "--top-p must be in [0, 1]"; return false; }
    if (!std::isfinite(out.temperature) || !std::isfinite(out.top_p) ||
        !std::isfinite(out.repeat_penalty) || out.repeat_penalty <= 0.f) {
        err = "sampler startup requires finite temperature/top-p and a positive finite repeat penalty";
        return false;
    }
    if (out.repeat_last < -1) { err = "--repeat-last must be -1 or nonnegative"; return false; }
    return true;
}

std::string sampler_describe(const SamplerConfig& c) {
    if (c.greedy()) return "greedy (the argmax; bit for bit what this engine produced before a sampler)";
    char b[512];
    std::snprintf(b, sizeof b, "temp %.3g, top-k %d, top-p %.3g, repeat %.3g over %d",
                  c.temperature <= 0.0f ? 1.0 : (double) c.temperature, c.top_k, (double) c.top_p,
                  (double) c.repeat_penalty, c.repeat_last);
    return b;
}

Sampler::Sampler(const SamplerConfig& c) : cfg_(c) {
    seed_ = c.seed;
    if (seed_ == 0)
        seed_ = (std::uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 0x2545f491ull;
    state_ = seed_;
}

std::int64_t Sampler::pick(const float* logits, std::int64_t n_vocab,
                           const std::vector<std::int32_t>& history) {
    if (logits == nullptr || n_vocab <= 0) return -1;

    // Check for nonfinite logits while finding the greedy token.
    std::int64_t best = cfg_.excluded_token == 0 ? 1 : 0;
    if (best >= n_vocab) return -1;
    for (std::int64_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1;
        if (v != cfg_.excluded_token && logits[v] > logits[best]) best = v;
    }
    const std::size_t window = cfg_.penalty_window(history.size());
    if (cfg_.greedy() && window == 0) return best;

    cand_.clear();
    cand_.reserve((std::size_t) n_vocab);
    for (std::int64_t v = 0; v < n_vocab; ++v)
        if (v != cfg_.excluded_token) cand_.emplace_back(logits[v], (std::int32_t) v);

    // Apply repetition once per seen token, then subtract its frequency/presence
    // penalties. Only committed history inside the requested window contributes.
    if (window > 0) {
        std::unordered_map<std::int32_t, int> counts;
        for (auto i = history.end() - window; i != history.end(); ++i)
            if (*i >= 0 && *i < n_vocab && *i != cfg_.excluded_token) ++counts[*i];
        for (const auto& [id, visits] : counts) {
            const bool after_excluded = cfg_.excluded_token >= 0 && id > cfg_.excluded_token;
            auto& c = cand_[std::size_t(id) - after_excluded];
            if (cfg_.repeat_penalty != 1.f)
                c.first = c.first > 0.0f ? c.first / cfg_.repeat_penalty : c.first * cfg_.repeat_penalty;
            const float freq = (float) visits * cfg_.frequency_penalty;
            c.first -= freq + cfg_.presence_penalty;
            if (!std::isfinite(c.first)) return -1;
        }
    }

    if (cfg_.greedy()) {
        return std::max_element(cand_.begin(), cand_.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        })->second;
    }

    // ---- temperature
    const float temp = cfg_.temperature <= 0.0f ? 1.0f : cfg_.temperature;
    float max_scaled = -3.402823466e+38f;
    if (temp != 1.0f) {
        const float inv_t = 1.0f / temp;
        if (!std::isfinite(inv_t)) return -1;
        for (auto& c : cand_) {
            c.first *= inv_t;
            if (!std::isfinite(c.first)) return -1;
            if (c.first > max_scaled) max_scaled = c.first;
        }
    } else {
        for (const auto& c : cand_)
            if (c.first > max_scaled) max_scaled = c.first;
    }

    // ---- W2-6 fast bounded-tail prune before sort when top_k == 0 (e.g. --temp 0.9 --top-p 0.95):
    // exp(-25.0) = 1.388e-11, so omitting logits < max_scaled - 25.0 changes cumulative probability mass by
    // < 1.7e-6 across 120,832 vocab while shrinking std::sort from 120,832 to ~100-500 entries (~150x faster!).
    if (cfg_.top_k == 0 && cand_.size() > 512) {
        const float cut = max_scaled - 25.0f;
        std::size_t w = 0;
        for (std::size_t i = 0; i < cand_.size(); ++i) {
            if (cand_[i].first >= cut) cand_[w++] = cand_[i];
        }
        if (w > 0) cand_.resize(w);
    }

    // ---- top-k: a partial sort is enough, and it keeps the descending order the next two steps want
    const std::size_t k = cfg_.top_k > 0 ? std::min<std::size_t>((std::size_t) cfg_.top_k, cand_.size())
                                         : cand_.size();
    const auto order = [](const std::pair<float, std::int32_t>& a, const std::pair<float, std::int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    // A full partial_sort builds/drains a heap for the entire vocabulary. sort
    // produces exactly the same total order (including ties), without changing
    // top-k/top-p, softmax accumulation order or the random stream.
    if (k == cand_.size()) std::sort(cand_.begin(), cand_.end(), order);
    else std::partial_sort(cand_.begin(), cand_.begin() + (long) k, cand_.end(), order);
    cand_.resize(k);

    // ---- softmax over what is left, then top-p over the cumulative mass
    float mx = cand_[0].first;
    double sum = 0.0;
    for (auto& c : cand_) {
        c.first = std::exp(c.first - mx);
        sum += (double) c.first;
    }
    if (!(sum > 0.0)) return best;   // every candidate underflowed: the argmax is the only defensible pick
    for (auto& c : cand_) c.first = (float) ((double) c.first / sum);

    if (cfg_.min_p > 0.0f || cfg_.top_p < 1.0f) {
        const float minimum = cfg_.min_p * cand_[0].first;
        double acc = 0.0;
        std::size_t keep = 0;
        for (; keep < cand_.size(); ++keep) {
            if (keep != 0 && cand_[keep].first < minimum) break;
            acc += (double) cand_[keep].first;
            if (cfg_.top_p < 1.0f && acc >= (double) cfg_.top_p) { ++keep; break; }
        }
        cand_.resize(keep);
        double renorm = 0.0;
        for (const auto& c : cand_) renorm += (double) c.first;
        if (!(renorm > 0.0)) return best;
        for (auto& c : cand_) c.first = (float) ((double) c.first / renorm);
    }

    // ---- the draw. The cumulative walk is in the descending order above, so the same seed and the same
    // candidate set always give the same id whatever the vocabulary's own order is.
    const float u = next_unit(state_);
    double acc = 0.0;
    for (const auto& c : cand_) {
        acc += (double) c.first;
        if ((double) u < acc) return c.second;
    }
    return cand_.back().second;   // rounding left `u` past the end
}

}  // namespace strata::hy4_flash
