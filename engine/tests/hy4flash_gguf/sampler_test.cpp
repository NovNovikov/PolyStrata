#include "strata/hy4flash_gguf/sampler.hpp"
#include "strata/hy4flash_gguf/serve_protocol.hpp"
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>
#include <cstdint>

int main() {
    using namespace strata::hy4_flash;
    const float logits[]={0.f,0.1f,0.2f};
    SamplerConfig c;c.seed=42;c.temperature=1.f;
    Sampler random(c);std::set<int64_t> seen;
    for(int i=0;i<100;++i)seen.insert(random.pick(logits,3,{}));
    if(seen.size()!=3)return 1;
    c.temperature=0;c.top_p=0.9f;
    Sampler greedy(c);
    for(int i=0;i<100;++i)if(greedy.pick(logits,3,{})!=2)return 2;
    SamplerConfig masked = c;
    masked.excluded_token = 2;
    if (Sampler(masked).pick(logits, 3, {}) != 1) return 7;
    masked.temperature = 1;
    Sampler masked_draw(masked);
    for (int i = 0; i < 100; ++i) if (masked_draw.pick(logits, 3, {}) == 2) return 8;
    c.repeat_penalty=4;
    Sampler penalty(c);
    if(penalty.pick(logits,3,{2})!=1)return 3;

    // Speculative sample-and-match must draw exactly once per committed row,
    // retaining the rejection token. No extra RNG draw for drafts or rejection.
    c.temperature=.7f;c.repeat_penalty=1;c.top_p=1;
    Sampler plain(c), speculative(c);
    int accepted=0,rejected=0;
    for(int window=0;window<1000;++window) {
        for(int row=0;row<4;++row) {
            auto a=plain.pick(logits,3,{}), b=speculative.pick(logits,3,{});
            if(a!=b)return 4;
            const int draft=(window+row)%3;
            if(row==3)break;
            if(b!=draft){++rejected;break;}
            ++accepted;
        }
    }
    if(!accepted||!rejected)return 5;
    // Exercise the real GGUF GEN parser, including overrides of non-neutral
    // startup defaults and the strict, single-word wire format for pictures.
    int n = 0;
    bool keep = true, read = true, eos = false, disk = false;
    std::vector<int> marks;
    std::vector<int32_t> ids;
    std::string path, error;
    SamplerConfig request;
    request.temperature = 0.9f;
    request.top_p = 0.3f;
    request.top_k = 17;
    auto parse = [&](const char* line) {
        return parse_gen(line, n, request, keep, read, eos, false, marks, disk, ids, path, error);
    };
    if (!parse("GEN 8 temperature=0 top_p=1 top_k=100 min_p=0.25 penalty_repeat=1.5 "
               "penalty_freq=0.2 penalty_present=-0.3 penalty_last_n=-1 cache_prompt=0 ckpt=0 seed=4294967297 12,13")
        || n != 8 || request.temperature != 0 || request.top_p != 1 || request.top_k != 100
        || request.min_p != .25f || request.repeat_penalty != 1.5f || request.repeat_last != -1
        || request.frequency_penalty != .2f || request.presence_penalty != -.3f
        || keep || read || request.seed != 4294967297ull || ids != std::vector<int32_t>{12, 13}) return 10;
    if (!parse("GENI 4 temperature=0 top_k=-1 image_bundle_hex=433a5c686920d0b02e647369 3,120120,9")
        || path != "C:\\hi \xd0\xb0.dsi" || request.top_k != 0) return 11;
    if (!parse("GENI 4 C:\\old.dsi 3,120120,9") || path != "C:\\old.dsi") return 12;
    for (const auto* invalid: {"GEN 1 seed=-1 2", "GEN 1 top_k=100oops 2",
                              "GEN 1 temperature=NaN 2", "GEN 1 min_p=1.1 2",
                              "GEN 1 penalty_last_n=-2 2", "GEN 1 cache_prompt=yes 2",
                              "GEN 1 penalty_repeat=0 2", "GEN 1 image=oops 2", "GEN 1 cvec=1 2",
                              "GEN 1 top_k=0 top_k=3 2", "GEN 1 1,,2", "GEN 1 1,",
                              "GENI 1 image_bundle_hex=00 2", "GENI 1 image_bundle_hex=abc 2",
                              "GENI 1 image_bundle_hex=xx 2"}) {
        if (parse(invalid)) return 13;
    }
    if (!parse("GEN 1 cvec=0 2")) return 20;
    auto active_cvec = [&](const char* line) {
        return parse_gen(line, n, request, keep, read, eos, true, marks, disk, ids, path, error);
    };
    if (!active_cvec("GEN 1 cvec=1 2") || active_cvec("GEN 1 cvec=0 2")) return 21;
    const float wide[] = {.0f, .8f, 1.6f};
    c = {};
    c.frequency_penalty = .6f;
    c.repeat_last = 1;
    if (Sampler(c).pick(wide, 3, {2,2,2}) != 2) return 14;
    c.repeat_last = -1;
    if (Sampler(c).pick(wide, 3, {2,2,2}) != 1) return 15;
    c.repeat_last = 0;
    if (Sampler(c).pick(wide, 3, {2,2,2}) != 2) return 16;
    c.repeat_last = -1;
    c.frequency_penalty = 0;
    c.presence_penalty = .3f;
    c.repeat_penalty = 1.5f;
    if (Sampler(c).pick(wide, 3, {2}) != 1) return 17;
    c = {};
    c.temperature = 1.f;
    c.min_p = .5f;
    c.seed = 42;
    Sampler min_prob(c);
    for (int i = 0; i < 100; ++i) if (min_prob.pick(wide, 3, {}) != 2) return 18;
    c.min_p = 0.f;
    std::vector<float> wide_flat(111, 1.f);
    auto check_shortlist = [&](int top_k) {
        c.top_k = top_k;
        Sampler pick(c);
        int64_t hi = -1;
        for (int i = 0; i < 1000; ++i) hi = std::max(hi, pick.pick(wide_flat.data(), wide_flat.size(), {}));
        return hi;
    };
    if (check_shortlist(0) != 110 || check_shortlist(64) != 63 || check_shortlist(100) != 99) return 19;
    std::puts("PASS native GEN/GENI parsing, sampler overrides, full vocabulary, min-p, history penalties and speculative RNG continuity");
}
