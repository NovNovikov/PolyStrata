// src/poly/exchange_cache_test.cpp - Do the expert exchange and its staging copy cache survive in one breath?
// The engine opens --no-disk with both the exchange and --no-disk-exchange-cache, payload verification on for
// both paths (STRATA_VERIFY_EXCHANGE, STRATA_VERIFY_STAGE_CACHE), reads a short prompt and then decodes, which
// is where follow_resident() fills the staging slots and follow_exchange() trades permanent ones. After every
// 32 tokens the test asks where every expert's weights stand: a permanent slot must have no host twin, a
// staging copy must have one, stand on the slot grid above the swap's scratch slot and be named by its owner
// entry, and an owner entry must not outlive its copy (Engine::check_resident_ownership_for_test). At the end
// both mechanisms must have done something - exchanges completed, copies standing - and nothing failed.
//
//   poly_exchange_cache_test MODEL.gguf [STEPS] [--rows-loan [BATCH [DRAFT.gguf]] [--fault=drop|claim|copy|embed]]
// The optional experiment uses a small staging cache to reliably reach the row slots.
// It compares repeated multi-call reads, cancels after a real card_rows turn, and retries.
// BATCH defaults to 256; 4096 exercises the same >8192-uncached-token shape as production.
//
// Needs the model file, a card and the RAM to lock the experts, so it is run by hand. Verification reads every
// exchanged and copied payload twice: the run is slower than an untuned decode, which is the point.
// Exit 0: pass; 1: an invariant broke or a mechanism stayed idle; 2: an error or a bad argument; 3: SKIP.
#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using strata::poly::Engine;
using strata::poly::Options;

namespace {

void verify_env(const char* name, const char* value) {
#ifdef _WIN32
    const std::string kv = std::string(name) + "=" + value;
    _putenv(kv.c_str());
#else
    setenv(name, value, 1);
#endif
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_rows_handoff(Engine& engine, int steps) {
    const int n = 2 * engine.max_rows() + 1;
    require(n <= engine.max_read(), "need one native READ with three calls");
    std::vector<int32_t> text((size_t) n + 2);
    for (size_t j = 0; j < text.size(); ++j)
        text[j] = 1000 + (int32_t) ((7919 * j + j / 5) % 100000);
    const auto warm = [&](int32_t token) {
        for (int j = 0; j < steps; ++j) {
            engine.eval(&token, 1, true);
            token = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
            if (engine.check_resident_ownership_for_test().row_copies > 0) return;
        }
        throw std::runtime_error("row loan never acquired a disposable expert");
    };
    if (!engine.check_resident_ownership_for_test().row_copies) warm(text[0]);
    engine.print_memory("row loan before uncached read");  // also verifies device copy payloads and zero tails
    engine.refreeze_experts(); // keeps the permanent placements and the CPU/GPU addition order fixed for parity
    const auto hot = engine.check_resident_ownership_for_test().hot;
    const auto first = engine.resident_rows_stats_for_test();
    const auto read = [&] {
        engine.reset();
        const auto before = engine.resident_rows_stats_for_test();
        require(engine.read(text.data(), n), "multi-call READ unexpectedly stopped");
        engine.end_read();
        require(engine.resident_rows_stats_for_test().read_passes == before.read_passes + 1,
                "allocated read rows but did not exercise the card_rows path");
        const auto own = engine.check_resident_ownership_for_test();
        require(own.row_copies == 0 && own.staging == 0 && own.hot == hot, "prefill did not reclaim only copies");
        return own;
    };
    read();
    require(engine.resident_rows_stats_for_test().reclaims > first.reclaims, "no live borrowed copies returned");
    const auto tail = [&] {
        std::vector<uint8_t> state(engine.state_bytes()), rows(engine.row_bytes() * 4);
        engine.save_state(state.data());
        engine.save_rows(n - 4, 4, rows.data());
        engine.eval(text.data() + n, 1, true);
        std::vector<float> logits(engine.logits(), engine.logits() + engine.n_vocab());
        require(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }),
                "non-finite logits after prefill");
        return std::make_tuple(std::move(state), std::move(rows), std::move(logits));
    };
    const auto expected = tail();
    read(); // no copied experts on entry, same uncached tokens and frozen placement
    require(tail() == expected, "prefill state, KV rows or logits differ after a loan was returned");

    engine.unfreeze_experts();
    warm(text[(size_t) n + 1]);
    engine.refreeze_experts();
    engine.reset();
    const auto before = engine.resident_rows_stats_for_test();
    const std::function<bool(int, int)> stop = [](int, int) { return false; };
    require(!engine.read(text.data(), n, nullptr, 0, &stop), "read did not stop at an actual card_rows turn");
    require(engine.resident_rows_stats_for_test().read_passes == before.read_passes + 1 &&
            engine.resident_rows_stats_for_test().reclaims > before.reclaims &&
            !engine.check_resident_ownership_for_test().row_copies, "cancel skipped loan reclaim");
    engine.reset();
    require(engine.read(text.data(), n), "worker could not retry after cancellation");
    require(engine.resident_rows_stats_for_test().read_passes == before.read_passes + 2,
            "retry did not take the same card_rows path as the canceled prefill");
    const auto after_cancel = tail();
    read(); // fresh reference with the same permanent assignment frozen during retry
    require(tail() == after_cancel, "post-cancel retry state, KV rows or logits differ from a fresh read");
    engine.unfreeze_experts();
    warm(text[(size_t) n + 1]);
    engine.print_memory("row loan after cancelled prefill and retry");
    std::fprintf(stderr, "PASS: short decode, uncached %d-token / 3-call prefill, exact state/rows/logits, "
                         "cancel/retry and a second decode loan in one worker\n", n);
}

void check_rows_fault(Engine& engine, Engine::ResidentRowsFault fault, int steps) {
    using Fault = Engine::ResidentRowsFault;
    const bool decode_fault = fault == Fault::after_claim || fault == Fault::after_copy;
    const int n = 2 * engine.max_rows() + 1;
    require(n <= engine.max_read(), "need one native READ with three calls");
    std::vector<int32_t> text((size_t) n);
    for (size_t j = 0; j < text.size(); ++j) text[j] = 1000 + (int32_t) ((7919 * j) % 100000);
    engine.reset();
    engine.eval(text.data(), 16, true);
    if (decode_fault) engine.arm_resident_rows_fault_for_test(fault);
    bool injected = false;
    try {
        int32_t token = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        for (int j = 0; j < steps; ++j) {
            engine.eval(&token, 1, true);
            token = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
            if (!decode_fault && engine.check_resident_ownership_for_test().row_copies) break;
        }
        if (!decode_fault) {
            require(engine.check_resident_ownership_for_test().row_copies > 0, "could not populate an actual row slot");
            engine.arm_resident_rows_fault_for_test(fault);
            engine.reset();
            engine.read(text.data(), n);
        }
    } catch (const std::exception& e) {
        if (std::strcmp(e.what(), "injected read-row loan fault")) throw;
        injected = true;
    }
    require(injected && engine.resident_rows_loan_failed(), "actual production fault did not poison the loan");
    const auto blocked = [&](auto work) {
        bool rejected = false;
        try { work(); } catch (const std::exception& e) {
            if (!std::strstr(e.what(), "engine disabled")) throw;
            rejected = true;
        }
        require(rejected, "poisoned worker accepted more GPU work");
    };
    const int seq = 0;
    blocked([&] { engine.eval(text.data(), 1, true); });
    blocked([&] { (void) engine.read(text.data(), 1); });
    blocked([&] { engine.step(&seq, text.data(), 1); });
    blocked([&] { engine.window(text.data(), 1); });
    if (engine.drafts()) blocked([&] { float p; (void) engine.draft(text[0], 0, &p); });
    std::fprintf(stderr, "PASS: actual read-row loan fault %d rejected all subsequent work\n", (int) fault);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [STEPS] [--rows-loan [BATCH [DRAFT.gguf]] [--fault=drop|claim|copy|embed]]\n", argv[0]);
        return 2;
    }
    int steps = 400;
    if (argc > 2) {
        char* end = nullptr;
        const long v = std::strtol(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || v < 64 || v > 100000) {
            std::fprintf(stderr, "STEPS is a whole number from 64 to 100000, not '%s'\n", argv[2]);
            return 2;
        }
        steps = (int) v;
    }
    using Fault = Engine::ResidentRowsFault;
    Fault fault = Fault::none;
    if (argc > 3 && !std::strncmp(argv[argc - 1], "--fault=", 8)) {
        const std::string mode(argv[--argc] + 8);
        if (mode == "drop") fault = Fault::early_drop;
        else if (mode == "claim") fault = Fault::after_claim;
        else if (mode == "copy") fault = Fault::after_copy;
        else if (mode == "embed") fault = Fault::initial_rows;
        else return 2;
    }
    const bool rows_loan = argc > 3 && std::strcmp(argv[3], "--rows-loan") == 0;
    if ((argc > 3 && !rows_loan) || argc > 6 || (fault != Fault::none && !rows_loan)) return 2;
    int batch = 256;
    if (argc > 4) {
        char* end = nullptr;
        const long v = std::strtol(argv[4], &end, 10);
        if (end == argv[4] || *end != '\0' || v < 256 || v > 4096) return 2;
        batch = (int) v;
    }
    if (rows_loan) verify_env("STRATA_FREEZE_EXPERTS", "1"); // warm loops explicitly lift it
    verify_env("STRATA_VERIFY_EXCHANGE", "1");      // both payloads of every exchange, hashed on card and host
    verify_env("STRATA_VERIFY_STAGE_CACHE", "1");   // every staging copy against its RAM twin
    Options o;
    o.model = argv[1];
    o.no_disk = true;
    o.no_disk_expert_exchange = true;
    o.no_disk_exchange_cache = true;
    o.expert_swaps = 8;                 // the uploads in flight and the gate follow_exchange() shares
    o.max_context = 200 + steps + 64;   // the read plus the decoded tail
    o.prompt_batch = batch;
    if (rows_loan) {
        o.no_disk_exchange_cache_rows = true;
        o.rows_vram = true;
        o.max_context = std::max(o.max_context, 32768);
        o.read_chunk_tokens = 32768;
        o.stage_ahead = batch;
        o.stage_mib = 64;
        o.stage_mib_explicit = true;
        o.vram_reserve_mib = 1024;
        o.no_disk_vram_margin_mib = 256;
        o.coalesce_expert_dma = true;
        o.compact_scratch = true;
        o.window = 2;
        if (argc > 5) o.draft_model = argv[5];
    }
    const int n = 200;
    std::vector<int32_t> text((size_t) n);
    for (int i = 0; i < n; ++i) text[(size_t) i] = 1000 + (53 * i + i / 9) % 100000;
    try {
        auto e = Engine::open(o);
        Engine& engine = *e;
        if (rows_loan) engine.unfreeze_experts();
        if (engine.cached_experts() == 0) {
            std::fprintf(stderr, "SKIP: no expert got a permanent slot (VRAM too tight for the hot arena?)\n");
            return 3;
        }
        engine.bind(0);
        if (fault != Fault::none) {
            check_rows_fault(engine, fault, steps);
            return 0;
        }
        for (int i = 0; i < n; i += engine.max_rows()) {
            const int m = std::min(n - i, engine.max_rows());
            engine.eval(text.data() + i, m, i + m == n);
        }
        int32_t t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        const strata::poly::ExchangeStats before = engine.exchange_stats();
        for (int i = 0; i < steps; ++i) {
            engine.eval(&t, 1, true);
            t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
            if ((i & 31) == 31) {
                const auto r = engine.check_resident_ownership_for_test();
                std::fprintf(stderr, "token %d: hot %d, ram %d, staging copies %d, free slots %d\n",
                             i + 1, r.hot, r.ram, r.staging, r.staging_free);
            }
        }
        const auto r = engine.check_resident_ownership_for_test();
        const strata::poly::ExchangeStats& now = engine.exchange_stats();
        std::fprintf(stderr, "final: hot %d, ram %d, staging copies %d, free slots %d; exchanges completed %llu "
                             "of %llu, failed %llu, restored %llu\n", r.hot, r.ram, r.staging, r.staging_free,
                     (unsigned long long) (now.completed - before.completed), (unsigned long long) now.completed,
                     (unsigned long long) now.failed, (unsigned long long) now.restored);
        engine.print_exchange_stats(before);
        int bad = 0;
        if (now.failed != 0) { std::fprintf(stderr, "FAIL: %llu exchange(s) failed\n", (unsigned long long) now.failed); ++bad; }
        if (now.completed == before.completed) {
            std::fprintf(stderr, "FAIL: the exchange completed nothing in %d decoded tokens\n", steps); ++bad;
        }
        if (r.staging == 0) { std::fprintf(stderr, "FAIL: no copy stood on staging at the end\n"); ++bad; }
        if (rows_loan && !bad) check_rows_handoff(engine, steps);
        std::fprintf(stderr, "%s: %d decoded tokens, ownership %s\n", bad ? "FAIL" : "PASS", steps,
                     bad ? "or activity check failed" : "and activity checks held");
        return bad ? 1 : 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 2;
    }
}
