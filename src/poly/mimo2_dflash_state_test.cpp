#include "mimo2_dflash_state.hpp"
#include "mimo2_dflash_vocab.hpp"

#include <cstdlib>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

namespace df = strata::poly::mimo_dflash;

// Release builds must still test invariants.
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (false)

using Tail = std::array<int64_t, df::kWindow>;
struct State {
    df::Coverage coverage;
    std::array<int64_t, df::kRing> ring{};
    void ingest(int64_t at, int n, int salt) {
        coverage.commit(at, n);
        for (int j = 0; j < n; ++j) ring[(at + j) % df::kRing] = at + j + salt;
    }
    void speculate(int64_t at, int n) {
        for (int i = 0; i < n; ++i) ring[(at + i) % df::kRing] = -1;
    }
    Tail save(int64_t end) const {
        CHECK(coverage.ready(end));
        Tail out{};
        df::state_runs(end, [&](int dst, int src, int n) {
            CHECK(dst >= 0 && dst + n <= df::kWindow);
            CHECK(src >= 0 && src + n <= df::kRing);
            std::copy_n(ring.begin() + src, n, out.begin() + dst);
        });
        return out;
    }
    void restore(int64_t end, const Tail& src) {
        coverage.restore(end);
        df::state_runs(end, [&](int off, int at, int n) { std::copy_n(src.begin() + off, n, ring.begin() + at); });
    }
};

static Tail oracle(int64_t end, int64_t edit = INT64_MAX, int salt = 1) {
    Tail ref{};
    for (int64_t j = std::max<int64_t>(0, end - df::kWindow); j < end; ++j)
        ref[size_t(j - end + df::kWindow)] = j + (j < edit ? 1 : salt);
    return ref;
}

static int plans() {
    int tested = 0;
    std::mt19937 rng(651239);
    for (int it = 0; it < 880; ++it) {
        const int64_t start = (rng() % 3 == 0 ? 0 : rng() % 209715);
        const int64_t end = start + 1 + rng() % 262144;
        const int marks = 1 + rng() % df::kBandCap;
        std::set<int64_t> checkpoints{end};
        while (checkpoints.size() < size_t(marks) && end - start >= marks) checkpoints.insert(start + 1 + rng() % (end - start));
        std::set<int64_t> ref;
        df::Capture plan;
        for (auto p : checkpoints) {
            CHECK(plan.add(start, p));
            for (auto j = std::max(start, p - df::kWindow); j < p; ++j) ref.insert(j);
        }
        CHECK(plan.rows == ref.size());
        std::vector<std::array<int64_t, df::kLayers>> features(ref.size());
        for (int l = 0; l < df::kLayers; ++l) {
            const int chunk = 1 + rng() % 4096;
            for (int64_t at = start; at < end; at += chunk)
                plan.each(at, std::min(end, at + chunk), [&](int64_t p, int n, size_t off) {
                    CHECK(off + n <= features.size());
                    for (int j = 0; j < n; ++j) features[off + j][l] = 5 * (p + j) + l;
                });
        }
        size_t row = 0;
        for (int64_t p : ref) {
            for (int l = 0; l < df::kLayers; ++l) CHECK(features[row][l] == 5 * p + l);
            ++row;
        }
        State s;
        s.restore(start, oracle(start));
        int64_t prev = start;
        for (int64_t boundary : checkpoints) {
            plan.each(prev, boundary, [&](int64_t at, int n, size_t) { s.ingest(at, n, 1); });
            CHECK(s.save(boundary) == oracle(boundary));
            prev = boundary;
        }
        ++tested;
    }
    df::Capture cap;
    for (int j = 1; j <= df::kBandCap; ++j) CHECK(cap.add(0, 3 * j * df::kWindow));
    CHECK(!cap.add(0, 3 * (df::kBandCap + 1) * df::kWindow));
    CHECK(cap.rows == df::kBandCap * df::kWindow);
    return tested;
}

static int lifecycle() {
    int tested = 0;
    for (int64_t end : {0, 1, 13, 991, 1023, 1024, 1025, 1031, 1032, 1033, 10240, 75000, 180000, 262144, 1048568}) {
        for (int accept = 0; accept <= 8; ++accept) {
            State resumed;
            resumed.restore(end, oracle(end));
            const auto prior = resumed.save(end);
            for (int i = 1; i <= 8; ++i) {
                resumed.speculate(end, i);
                CHECK(resumed.save(end) == prior);  // discarded noise cannot dirty the committed tail
            }
            resumed.ingest(end, accept, 55);
            CHECK(resumed.save(end + accept) == oracle(end + accept, end, 55));
            // Return to an earlier logical prompt checkpoint after editing the last historical user.
            const auto earlier = std::max<int64_t>(0, end - 17);
            resumed.restore(earlier, oracle(earlier));
            resumed.ingest(earlier, int(end - earlier + 3), 91);
            CHECK(resumed.save(end + 3) == oracle(end + 3, earlier, 91));
            ++tested;
        }
    }
    df::Coverage gap;
    gap.commit(4001, df::kWindow - 1);
    CHECK(!gap.ready(gap.hi));
    gap.commit(gap.hi, 1);
    CHECK(gap.ready(gap.hi));
    CHECK(!gap.ready(gap.hi - 1));
    return tested;
}

static void policy_stamp() {
    struct Opt {
        int draft_vocab = -1, stage_mib = 0, stage_read_mib = -1, stage_ahead = 1024, expert_swaps = 64;
        int exchange_max = 1, exchange_cooldown = 0, no_disk_vram_margin_mib = 512;
        int64_t ram_limit_mib = 0;
        float cpu_share = -1.f, exchange_budget_pct = 10.f;
        bool graphs = true, compact_scratch = false, rows_vram = true, gpu_experts = true, kv_grow = true;
        bool vram_pool = false, stage_mib_explicit = false, coalesce_expert_dma = false;
        bool no_disk_expert_exchange = true, no_disk_exchange_cache = true, no_disk_exchange_cache_rows = true;
        std::string profile = "profile-original.bin";
    };
    const auto stamp = [](const Opt& o = {}, int reserve = -1, bool frozen = false) {
        strata::poly::CheckpointKey key;
        df::stamp_policy(key, o, reserve, frozen);
        return key.data();
    };
    const auto baseline = stamp();
    Opt same;
    same.profile = "same-profile-copy.bin";
    CHECK(stamp(same) == baseline);
    CHECK(stamp({}, 1536) != baseline);
    CHECK(stamp({}, -1, true) != baseline);
    Opt gpu;
    gpu.gpu_experts = false;
    CHECK(stamp(gpu) != baseline);
    Opt staging;
    staging.stage_mib = 2048;
    staging.stage_mib_explicit = true;
    CHECK(stamp(staging) != baseline);
    Opt cpu;
    cpu.cpu_share = .5f;
    CHECK(stamp(cpu) != baseline);
    Opt exchange;
    exchange.no_disk_exchange_cache_rows = false;
    CHECK(stamp(exchange) != baseline);
}

static void vocabulary_hashes() {
    for (int n=0; n<8; ++n) {
        const auto v = df::table_layout(n&1, n&2, n&4);
        CHECK(v == (n==3 ? df::TableLayout::private_tables : n==4 ? df::TableLayout::borrowed_target : df::TableLayout::invalid));
    }
    const auto hex = [](const auto& a) {
        std::string h;
        for (auto v : a) { static constexpr char digits[] = "0123456789abcdef"; h += digits[v >> 4]; h += digits[v & 15]; }
        return h;
    };
    const auto sha = [&](std::string s) {
        df::VocabSha256 state;
        for (size_t i = 0; i < s.size(); i += 17)
            state.update(reinterpret_cast<const uint8_t*>(s.data() + i), std::min<size_t>(17, s.size() - i));
        return hex(state.finish());
    };
    CHECK(sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(sha(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

int main() {
    const int a = plans(), b = lifecycle();
    policy_stamp();
    vocabulary_hashes();
    CHECK(df::kStateBytes == 20 * (1u << 20));
    std::printf("MiMo DFlash production state helpers: %d band/mark cases, %d wrap/reject/restore/edit cases and policy/vocabulary/layout identity checks\n", a, b);
}
