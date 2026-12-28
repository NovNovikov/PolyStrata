// CPU only: pressure is injected through telemetry, not by exhausting the host.
#include "strata/core/session_save_reclaim.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>

static bool deny_alloc = false;
void* operator new(std::size_t n) {
    if (deny_alloc) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace strata::core;
static int checks_run = 0;
static void check(bool ok, const char* label) {
    ++checks_run;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
static ConversationCheckpoint checkpoint(size_t n, bool pinned = false) {
    ConversationCheckpoint c;
    c.ids.assign(n, 42); c.imgs = {{1, 99}};
    c.gdn.assign(4096, 1); c.ple = {2}; c.tails = {3}; c.dead = {4}; c.block_pos = {5};
    c.used = n; c.pinned = pinned;
    return c;
}
static bool same(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple &&
           a.tails == b.tails && a.dead == b.dead && a.block_pos == b.block_pos &&
           a.used == b.used && a.pinned == b.pinned && a.stage_parts.size() == b.stage_parts.size();
}
static void park(ConversationCache& cache, int tokens, bool pin = false) {
    SavedConversation c; c.live = checkpoint(tokens);
    c.checkpoints.push_back(checkpoint(tokens - 1, pin));
    // Distinct histories, so put() does not remove superseded entries.
    c.live.ids[0] = tokens; c.checkpoints[0].ids[0] = tokens;
    check(cache.put(std::move(c)), "fixture parked");
}
int main() {
    SessionSaveLive live; live.state_bytes = 1000; live.tokens = 100; live.images = 1; live.kv_layers = 2;
    const uint64_t floor = 1u << 20;
    // Every selected position, first-tie preference, and explicit pins (a pin can be shallower).
    for (size_t selected = 0; selected < 4; ++selected) for (bool pin : {false, true}) {
        std::vector<ConversationCheckpoint> chain;
        for (size_t i = 0; i < 4; ++i) chain.push_back(checkpoint(i == selected ? 300 : 100, pin && i == selected));
        if (pin) chain[(selected + 1) % 4].ids.resize(500); // deeper, unpinned
        auto before = *session_deepest_checkpoint(chain);
        const auto* storage = session_deepest_checkpoint(chain)->gdn.data();
        ConversationCache cache(1u << 20, 10);
        park(cache, 10); park(cache, 20, true); park(cache, 30);
        std::vector<ConversationKv> kv(1); kv[0].k.resize(16384); cache.retain(std::move(kv), 100);
        const size_t bytes_before = cache.bytes();
        size_t chain_bytes = 0; for (const auto& c : chain) chain_bytes += c.bytes();
        deny_alloc = true;
        auto freed = session_save_reclaim(chain, cache, live, floor, [] { return std::optional<uint64_t>(0); });
        deny_alloc = false;
        check(chain.size() == 1 && same(chain[0], before), "selected checkpoint unchanged under pressure");
        check(chain[0].gdn.data() == storage, "checkpoint moved without copying storage");
        check(freed.checkpoints == 3 && freed.parked == 2 && cache.size() == 1, "pins survive, other entries reclaimed");
        check(cache.evictions() == 2 && cache.retained_bytes() == 0, "cache accounting and retained buffers");
        check(freed.bytes == bytes_before - cache.bytes() + chain_bytes - chain[0].bytes(), "released byte accounting");
        check(session_deepest_checkpoint(chain)->ids == before.ids, "same file selection after reclaim");
        auto again = session_save_reclaim(chain, cache, live, floor, [] { return std::optional<uint64_t>(0); });
        check(again.bytes == 0 && again.checkpoints == 0 && again.parked == 0, "exhausted reclaim is idempotent");
    }
    // No-pressure path, unknown telemetry, overflowed estimate: no cache mutation.
    for (int mode = 0; mode < 4; ++mode) {
        std::vector<ConversationCheckpoint> chain{checkpoint(100), checkpoint(300)};
        ConversationCache cache(1u << 20, 10); park(cache, 10);
        const auto before = chain;
        const auto bytes = cache.bytes(); auto sl = live;
        if (mode == 2) sl.state_bytes = UINT64_MAX;
        const uint64_t need = session_save_peak_bytes(session_deepest_checkpoint(chain), sl);
        auto r = session_save_reclaim(chain, cache, sl, floor, [&]() -> std::optional<uint64_t> {
            if (mode == 1) return std::nullopt;
            return mode == 2 ? 0 : need + floor + (mode == 3 ? 1 : 0);
        });
        check(!r.bytes && !r.parked && !r.checkpoints && cache.bytes() == bytes, "no eviction without known pressure");
        check(chain.size() == 2 && same(chain[0], before[0]) && same(chain[1], before[1]), "unchanged order/content");
    }
    // Admit after any individual step; never clear the whole cache when one release suffices.
    for (int sufficient_after = 1; sufficient_after <= 4; ++sufficient_after) {
        std::vector<ConversationCheckpoint> chain{checkpoint(100), checkpoint(300), checkpoint(300)};
        auto* selected_storage = chain[1].gdn.data();
        ConversationCache cache(1u << 20, 10); park(cache, 10); park(cache, 20);
        std::vector<ConversationKv> kv(1); kv[0].v.resize(100); cache.retain(std::move(kv), 100);
        const auto need = session_save_peak_bytes(session_deepest_checkpoint(chain), live);
        int probes = 0;
        auto r = session_save_reclaim(chain, cache, live, floor, [&]() -> std::optional<uint64_t> {
            return probes++ >= sufficient_after ? need + floor : 0;
        });
        check(probes == sufficient_after + 1, "stop immediately once RAM meets unchanged floor");
        check(r.parked == size_t(std::min(sufficient_after - 1, 2)), "one-at-a-time parked eviction");
        check(r.checkpoints == size_t(sufficient_after == 4), "checkpoint eviction only after parked cache");
        check(session_deepest_checkpoint(chain)->gdn.data() == selected_storage, "first deepest tie retained");
    }
    {
        std::vector<ConversationCheckpoint> chain{checkpoint(100, true), checkpoint(300, true), checkpoint(500)};
        ConversationCache cache(0, 0);
        auto r = session_save_reclaim(chain, cache, live, floor, [] { return std::optional<uint64_t>(0); });
        check(r.checkpoints == 1 && chain.size() == 2 && chain[0].pinned && chain[1].pinned, "all pins survive in original order");
        std::vector<ConversationCheckpoint> out; std::string why;
        check(!session_save_checkpoints(chain, live, [](uint64_t, std::string& w) { w = "low RAM"; return false; }, out, why)
              && out.empty() && why == "low RAM", "still refused before copying when reclamation is insufficient");
    }
    {
        std::vector<ConversationCheckpoint> chain{
            checkpoint(100), checkpoint(200), checkpoint(300, true),
            checkpoint(400), checkpoint(500), checkpoint(600)};
        const std::vector<int64_t> anchors{100, 400};
        const auto* anchor_storage = chain[3].gdn.data();
        ConversationCache cache(1u << 20, 10);
        park(cache, 10);
        const uint64_t base = session_save_peak_bytes(nullptr, live);
        const uint64_t needed = base + 2 * (chain[0].bytes() + chain[3].bytes());
        check(session_save_required_peak_bytes(chain, live, anchors) == needed,
              "reclaim estimates both required checkpoint copies, not just the legacy selection");
        check(session_save_required_peak_bytes(chain, live, {100, 999}) == UINT64_MAX,
              "reclaim cannot estimate a missing required checkpoint");
        unsigned probes = 0;
        const uint64_t one_fits = session_save_peak_bytes(&chain[3], live) + floor;
        deny_alloc = true;
        const auto r = session_save_reclaim(chain, cache, live, floor, [&]() -> std::optional<uint64_t> {
            // At first RAM fits either anchor alone, but not the full set. Reclaim until both fit.
            return ++probes < 5 ? one_fits : needed + floor;
        }, anchors);
        deny_alloc = false;
        check(probes == 5 && r.checkpoints == 3 && r.parked == 1 && chain.size() == 3,
              "reclaim continues until the entire required set fits, dropping the unrelated deepest checkpoint");
        check(chain[0].ids.size() == 100 && chain[1].ids.size() == 300 && chain[1].pinned &&
              chain[2].ids.size() == 400 && chain[2].gdn.data() == anchor_storage && !chain[2].pinned,
              "all semantic anchors and explicit pins survive in order without copying or retagging");
        std::vector<ConversationCheckpoint> out; std::string why;
        check(session_save_checkpoints(chain, live, [&](uint64_t bytes, std::string&) { return bytes <= needed; },
                                       out, why, 5, anchors) &&
              out.size() == 2 && out.front().ids.size() == 400 && out.back().ids.size() == 100,
              "both required anchors reach copying SAVE after reclaim, even when the explicit pin cannot fit");
        const auto streamed = session_save_reclaim(chain, cache, live, floor, [&] {
            return std::optional<uint64_t>(session_stream_peak_bytes(live) + floor);
        }, anchors, true);
        check(streamed.checkpoints == 0 && streamed.bytes == 0, "streaming does not reclaim for nonexistent copies");
    }
    {
        // The last GEN planned 2, 4 and 20, but was cancelled at 9 (or failed to capture 4).
        // Both normal SAVE paths must use the materialized list, not the failed/unfinished plan.
        const std::vector<ConversationCheckpoint> chain{checkpoint(2), checkpoint(3, true), checkpoint(6)};
        const auto marks = session_materialized_anchors(chain, {2,4,20}, 9);
        check(marks == std::vector<int64_t>({2,3}),
              "manual SAVE keeps captured point and pin, omits missing and unreached marks");
        check(session_materialized_anchors(chain, {}, 9).empty() &&
              session_materialized_anchors({checkpoint(6)}, {4,20}, 9).empty(),
              "without any materialized marks the ordinary checkpoint cache remains eligible");
        check(session_materialized_anchors({checkpoint(2),checkpoint(20)}, {2,20}, 9) == std::vector<int64_t>({2}),
              "manual SAVE cannot select anything beyond its actual live prefix");
        std::vector<ConversationCheckpoint> out;
        std::string why;
        check(session_save_checkpoints(chain, live, {}, out, why, 6, marks, 30, false) &&
              out.size() == 2 && out[0].pinned && out[1].ids.size() == 2,
              "copying manual SAVE takes the real subset despite an incomplete GEN plan");
        const uint64_t room = session_save_peak_bytes(&chain[1], live);
        check(session_save_checkpoints(chain, live, [&](uint64_t needed, std::string&) { return needed <= room; },
                                      out, why, 6, marks, 30, false) &&
              out.size() == 1 && out[0].pinned,
              "copying manual SAVE can admit a smaller subset under RAM pressure");
    }
    {
        std::vector<ConversationCheckpoint> chain{checkpoint(2),checkpoint(3,true),checkpoint(6),checkpoint(8)};
        const auto marks=session_materialized_anchors(chain,{2,6,20},9);
        const uint64_t room=session_save_peak_bytes(&chain[1],live)+floor; // first choice (pin), not the full set
        ConversationCache cache(1u << 20,10);
        park(cache,10);
        const auto parked_bytes=cache.bytes();
        unsigned probes=0;
        const auto freed=session_save_reclaim(chain,cache,live,floor,[&] {
            ++probes;
            return std::optional<uint64_t>(room);
        },marks,false,true,8);
        check(!freed.parked && !freed.checkpoints && !freed.bytes && probes==1 &&
              cache.size()==1 && cache.bytes()==parked_bytes && chain.size()==4,
              "manual SAVE reclaims nothing when the first eligible copy fits but the full set doesn't");
        std::vector<ConversationCheckpoint> out;
        std::string why;
        check(session_save_checkpoints(chain,live,[&](uint64_t needed,std::string&) { return needed <= room-floor; },
                                      out,why,6,marks,8,false) &&
              out.size()==1 && out[0].pinned,
              "manual SAVE succeeds with the very same RAM baseline and no unrelated eviction");
        // A materialized tail can be the first candidate without itself being a requested mark.
        // Under genuine pressure reclaim must keep that candidate's storage too.
        std::vector<ConversationCheckpoint> no_pin{checkpoint(2),checkpoint(3),checkpoint(6),checkpoint(8)};
        ConversationCache empty(0,0);
        const auto drops=session_save_reclaim(no_pin,empty,live,floor,[] {
            return std::optional<uint64_t>(0);
        },{2,6},false,true,8);
        check(drops.checkpoints==1 && no_pin.size()==3 && no_pin.back().ids.size()==8,
              "reclaim preserves the first candidate when it is the optional tail");
    }
    {
        std::vector<ConversationCheckpoint> chain;
        ConversationCache cache(0, 0);
        auto r = session_save_reclaim(chain, cache, live, floor, [] { return std::optional<uint64_t>(0); });
        check(!r.bytes && !r.checkpoints && !r.parked, "empty chain and disabled cache");
    }
    std::printf("session_save_reclaim: %d checks passed\n", checks_run);
}
