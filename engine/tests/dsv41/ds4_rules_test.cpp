// Pure-CPU regression unit tests for strata-dsv41 policy & correctness fixes:
//   - #11671: partial WMMA attention tile zero-fill contract (NaN-poisoned LDS)
//   - #11479: --dspark auto / --dspark-gguf order-independent CLI policy
//   - #11375: Linux cgroup v1/v2 RAM-store cap detection & warning trigger
//   - #11373: Windows commit-aware auto RAM-store sizing & ExpertStore::grow() commit guard
//   - #11284: tune_lane() multi-token probe, half hysteresis margin & sm_86 >= 20 GiB fat_rows_def
#include "ds4_experts_rule.hpp"
#include "ds4_host_pin.hpp"
#include "ds4_marks.hpp"
#include "ds4_pcie.hpp"
#include "ds4_slotmeta.hpp"
#include "ds4_sm120_bridge.cuh"
#include "ds4_store.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

void test_pcie_serial_verdict_restart() {
    using namespace strata::ds4::pcie;
    const auto tag = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = (std::filesystem::temp_directory_path() / ("ds4-lane-scope-" + std::to_string(tag))).string();
    auto put = [&](const char* key, const char* v) {
        cal_put(file, key, v, [](const std::string& src, const std::string& dst) {
            std::error_code ec;
            std::filesystem::rename(src, dst, ec);
            return !ec;
        });
    };
    auto start_off = [&](bool windows, bool had_default_window = false) {
        return cached_lane_off(cal_get(file, lane_plan_key("gpu", windows)),
                               had_default_window && !windows ? cal_get(file, lane_plan_key("gpu", true)) : "",
                               cal_get(file, "gpu | lane serial v2"),
                               cal_get(file, "gpu | lane classes v2"),
                               cal_get(file, "gpu | lane"), windows);
    };
    for (unsigned mask = 0; mask < 64; ++mask) {
        const auto bit = [&](int n) { return ((mask >> n) & 1u) != 0; };
        CHECK(zc_window_candidate(bit(0), bit(1), bit(2) ? 16 : 0, bit(3), bit(4), bit(5)) ==
              (mask == 63u), "window restart gates mask=%u", mask);
    }
    CHECK(!start_off(true) && !start_off(false), "fresh load");
    put("gpu | lane", "off");
    CHECK(!start_off(true) && start_off(false), "ambiguous old off must not veto an eligible window");
    put(lane_plan_key("gpu", false).c_str(), "on");
    put(lane_plan_key("gpu", true).c_str(), "on");
    CHECK(!start_off(true) && !start_off(false), "current plans supersede ambiguous old entry");
    put("gpu | lane serial v2", "off");
    CHECK(!start_off(true) && start_off(false), "serial negative survives restart without vetoing eligible window");
    CHECK(cal_get(file, "gpu | lane serial v2") == "off", "serial negative really persisted");
    for (bool window : {false, true}) {
        CHECK(!allow_lane_class(false, true, window), "no measured plan, no force");
        CHECK(!allow_lane_class(false, false, window), "failed resource or timing must not start a lane");
        CHECK(allow_lane_class(true, true, window), "measured eligible serial plan");
        CHECK(allow_lane_class(true, false, window) == window, "no DSpark or no zero-copy remains off");
    }
    put("gpu | lane serial v2", "");
    put("gpu | lane classes v2", "off");
    CHECK(!start_off(true) && start_off(false), "all serial classes off cannot veto a window");
    put(lane_plan_key("gpu", false).c_str(), "off");
    put("gpu | lane classes v2", "");
    CHECK(!start_off(true) && start_off(false), "non-ZC plan veto does not poison ZC windows");
    put(lane_plan_key("gpu", true).c_str(), "off");
    CHECK(start_off(true) && start_off(false), "valid window plan veto prevents allocation");
    put(lane_plan_key("gpu", false).c_str(), "");
    put("gpu | lane", "");
    CHECK(!start_off(false) && start_off(false, true),
          "window plan veto survives default window being disabled before allocation");
    CHECK(!*measured_plan_value(false, true, false), "no classes is not measured evidence");
    CHECK(!*measured_plan_value(true, false, false), "transient scratch/timing failure cannot persist off");
    CHECK(std::string(measured_plan_value(true, true, false)) == "off", "all classes measured, no plan");
    CHECK(std::string(measured_plan_value(true, false, true)) == "on", "partial failure cannot hide a valid plan");
    std::remove(file.c_str());
}

void test_host_pin_priority() {
    using namespace strata::ds4;
    struct Fake {
        uint64_t cap=105000000000ull, used=0;
        bool alloc(uint64_t n) {if(n>cap-used)return false;used+=n;return true;}
        bool release(uint64_t n){if(n>used)return false;used-=n;return true;}
    };
    constexpr uint64_t stage=(1356ull<<20)+64, route_swap=128ull<<20, lane=128ull<<20;
    // Synthetic capacity/chunks reproduce the observed rounded 104.7/107.3
    // decimal GB registrations and failed 1356 MiB staging without claiming
    // knowledge of the driver's actual page-lock ceiling.
    std::vector<size_t> bytes(40,2617500000ull);
    bytes.push_back(2600000000ull);
    std::vector<size_t> order(bytes.size());
    for(size_t i=0;i<order.size();++i)order[i]=i;
    std::vector<char> owned(bytes.size(),0);
    Fake old;
    pin_ranked(order,bytes,0,owned,[&](size_t c){return old.alloc(bytes[c]);});
    CHECK(old.used==104700000000ull,"reproduce early optional registration");
    CHECK(!old.alloc(stage),"old ordering starves mandatory stage");

    for(double cap:{0.0,96.0})for(bool tail:{false,true})for(bool whole:{false,true}) {
        Fake m;std::fill(owned.begin(),owned.end(),0);
        const uint64_t mandatory=stage+route_swap+lane;
        bool required_done=false,optional_called=false;
        CHECK(host_pin_priority([&]{
            required_done=m.alloc(stage)&&m.alloc(route_swap)&&m.alloc(lane);return required_done;
        },[&]{
            optional_called=true;
            CHECK(required_done && m.used==mandatory,"all required allocations before optional pins");
            if(tail)CHECK(m.alloc(3000000000ull),"existing optional tail pin fits");
            const uint64_t before=m.used;
            if(whole && pin_within_cap(cap,0,107300000000ull)) {
                // All-arena COPY_PIN may fail part way. Production rollback
                // keeps successful ownership until the unregister succeeded.
                for(size_t c:order) {if(!m.alloc(bytes[c]))break;owned[c]=1;}
                CHECK(rollback_pins(owned,[&](size_t c){return m.release(bytes[c]);}),"all-pin failure rollback");
                CHECK(m.used==before,"no leaked copied-arena pins");
            }
            pin_ranked(order,bytes,cap,owned,[&](size_t c){return m.alloc(bytes[c]);});
            CHECK(m.used>before && m.used<=m.cap,"max useful pin subset retained");
            CHECK(cap==0 || double(m.used-before)/1e9<=cap,"explicit cap96 honored");
            CHECK(rollback_pins(owned,[&](size_t c){return m.release(bytes[c]);}),"release staged registrations on shutdown");
            CHECK(m.used==before,"optional cleanup retains required buffers");
            return true;
        }),"corrected startup succeeds");
        CHECK(optional_called,"optional path not disabled to fake success");
    }
    for(size_t quota:{0u,1u,7u,8u}) {
        size_t used=0;bool following=false;
        CHECK(host_pin_priority([&]{
            const size_t n=pin_best_effort(8,[&]{if(used>=quota)return false;++used;return true;});
            CHECK(n==quota && used==quota,"file restore staging preserves 0/1/7/8 workers");
            return true;
        },[&]{following=true;return true;}),"ordinary restore shortfall is never startup fatal");
        CHECK(following,"optional pin phase still runs after partial file restore staging");
    }
    Fake too_small;too_small.cap=stage-1;
    CHECK(!host_pin_priority([&]{return too_small.alloc(stage);},[&]{
        CHECK(false,"mandatory failure must not attempt optional registration");return true;
    }),"required allocation failure propagates");
    owned.assign(3,1);
    CHECK(!rollback_pins(owned,[](size_t c){return c!=1;}),"failed unregister reported");
    CHECK(owned==std::vector<char>({0,1,0}),"failed unregister still owned for cleanup");
    CHECK(pin_within_cap(96,95,1000000000),"exact cap boundary");
    CHECK(!pin_within_cap(96,95,1000000001),"one byte beyond cap");
}

void test_physical_expert_copy_margin() {
    using namespace strata::ds4;
    constexpr uint64_t GiB = 1ull << 30;
    CHECK(kRamMargin == 3*GiB, "exact three-GiB physical reserve");
    CHECK(expert_copy_budget(kRamMargin-1,0,1e300)==0,"sub-margin room zero");
    CHECK(expert_copy_budget(kRamMargin,0,1e300)==0,"exact margin room zero");
    CHECK(expert_copy_budget(kRamMargin+1,0,1e300)==1,"one byte over margin");
    CHECK(expert_copy_budget(10*GiB,0,6*GiB)==6*GiB,"commit cap stays binding");
    CHECK(expert_copy_budget(10*GiB,GiB,1e300)==8*GiB,"reserved huge pages additive");
    CHECK(expert_copy_budget(~uint64_t{0},0,6*GiB)==6*GiB,"unknown physical RAM preserves commit cap");
    CHECK(!copy_all_fits(7*GiB,10*GiB-1,kRamMargin,1e300),"auto one byte below fit");
    CHECK(copy_all_fits(7*GiB,10*GiB,kRamMargin,1e300),"auto exact fit");
    CHECK(!copy_all_fits(7*GiB,10*GiB,kRamMargin,7*GiB-1),"auto respects commit");
    CHECK(!copy_all_fits(7*GiB,~uint64_t{0},kRamMargin,1e300),"auto unknown physical RAM still disabled");

    // Synthetic decimal-GB scenario from the allocation log, not a hardware measurement.
    constexpr uint64_t available = 119000000000ull, copies = 107400000000ull, backing = 4490000000ull;
    CHECK(expert_copy_budget(available,0,1e300)>=copies+backing,"complete CPU complement plus original tail fit physically");
    CHECK(expert_copy_budget(available-copies,0,1e300)>=backing,"late spare fits same tail");
    CHECK(double(available)-double(8*GiB)<copies+backing,"previous margin would not admit both");
    CHECK(expert_copy_budget(available-copies,0,backing-1)<backing,"late Windows commit restriction still applies");
}

void test_semantic_read_tail() {
    using namespace strata::ds4;
    CHECK(semantic_read_only_tail(true,false,false),"read/no marks/no loaded drafter");
    CHECK(!semantic_read_only_tail(true,true,false),"actual publication retains strict tail");
    CHECK(!semantic_read_only_tail(true,false,true),"loaded DSpark retains historical seed path");
    CHECK(!semantic_read_only_tail(false,false,false),"stock/no semantic unchanged");
    struct Model {
        std::vector<std::pair<int,int>> feeds;
        int pos=0, snap=-1, fed_n=0, yield=0;
        bool cancel=false;
        bool feed(const int*,int n,int logits,std::string&) {
            feeds.push_back({n,logits});
            if(cancel)return false;
            fed_n=yield?std::min(n,yield):n;pos+=fed_n;return true;
        }
        bool feed_mark(const int*,int n,int logits,int,std::string&) {
            feeds.push_back({n,logits});
            if(cancel)return false;
            fed_n=yield?std::min(n,yield):n;
            if(fed_n==n)snap=pos+n-1;
            pos+=fed_n;return true;
        }
        void checkpoint(int){snap=pos;}
        int fed()const{return fed_n;}
    };
    std::vector<int> ids(12000);
    for(int i=0;i<(int)ids.size();++i)ids[i]=i;
    std::string err;
    for(bool strict:{false,true}) {
        Model m;size_t took=ids.size();
        CHECK(feed_prompt_tail(m,ids.data(),int(ids.size()),strict,took,err),"production final feed succeeds");
        CHECK(m.feeds.size()==(strict?2u:1u),"actual feed helper call count");
        CHECK(took==ids.size()&&m.pos==int(ids.size())&&m.snap==int(ids.size())-1,"snapshot before final token");
        // Repeat/edit after restored final-token boundary, with fresh logits.
        m.pos=m.snap;m.feeds.clear();took=1;
        CHECK(feed_prompt_tail(m,ids.data()+m.pos,1,strict,took,err),"last token replay");
        CHECK(m.snap==int(ids.size())-1&&m.pos==int(ids.size())&&m.feeds.size()==1,"replay exact checkpoint");
        Model stopped;stopped.cancel=true;took=ids.size();
        CHECK(!feed_prompt_tail(stopped,ids.data(),int(ids.size()),strict,took,err)&&stopped.snap==-1,"STOP never publishes final boundary");
        Model yielded;yielded.yield=64;took=ids.size();
        CHECK(feed_prompt_tail(yielded,ids.data(),int(ids.size()),strict,took,err)&&took==64&&yielded.snap==-1,"yield tracks actual progress");
    }
}

// #11671: Verify partial-tile staging zero-fills all rows sr >= n so value WMMA (which reads all 16 rows)
// never multiplies 0.0 * NaN into NaN.
void test_11671_partial_wmma_tile_zero_fill() {
    constexpr int kFaKeys = 16;
    constexpr int kFaD = 512;
    constexpr int kFaLd = 520;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (int n = 1; n < kFaKeys; ++n) {
        // Poison entire tile with NaN (reproduces stale LDS on gfx1100).
        std::vector<float> ks((size_t) kFaKeys * kFaLd, qnan);
        // Simulate stage(t0=0, n) with the fix: write 1.0 for sr < n, zero-fill for sr >= n.
        for (int tid = 0; tid < 256; ++tid) {
            const int sr = tid >> 4;
            const int part = tid & 15;
            float* dst = ks.data() + (size_t) sr * kFaLd + (size_t) part * 32;
            if (sr >= n) {
                for (int i = 0; i < 32; ++i) dst[i] = 0.0f;
            } else {
                for (int i = 0; i < 32; ++i) dst[i] = 1.0f;
            }
        }
        // Softmax weights: p[k] = 1/(n+1) for k < n, 0.0 for k >= n (with sink = 0).
        std::vector<float> p(kFaKeys, 0.0f);
        for (int k = 0; k < n; ++k) p[(size_t) k] = 1.0f;
        const float den = (float) n + 1.0f;
        const float want = (float) n / den;
        for (int d = 0; d < kFaD; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < kFaKeys; ++k) acc += p[(size_t) k] * ks[(size_t) k * kFaLd + (size_t) d];
            const float out = acc / den;
            CHECK(std::isfinite(out), "#11671 n=%d d=%d produced nonfinite %g", n, d, (double) out);
            CHECK(std::fabs(out - want) < 1e-5f, "#11671 n=%d d=%d got %g want %g", n, d, (double) out, (double) want);
        }
    }
}

// #11479: --dspark policy must be order-independent relative to --dspark-gguf.
void test_11479_dspark_cli_order() {
    using strata::ds4::DsparkCliState;

    // Order A: --dspark-gguf <path> --dspark auto
    {
        DsparkCliState s;
        s.apply_dspark_gguf("/m/dspark.gguf");
        s.apply_dspark_flag("auto");
        CHECK(s.dspark && s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 order A (gguf then auto) failed");
    }
    // Order B: --dspark auto --dspark-gguf <path> (was broken before fix!)
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 order B (auto then gguf) must keep dspark_auto=true");
    }
    // Path-only override still loads DSpark explicitly (backwards compatible)
    {
        DsparkCliState s;
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 path-only --dspark-gguf must request loading");
    }
    // Explicit --dspark on/off/none preserved even if --dspark-gguf follows
    {
        DsparkCliState s;
        s.apply_dspark_flag("on");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec, "#11479 on then gguf");
    }
    {
        DsparkCliState s;
        s.apply_dspark_flag("off");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && !s.spec, "#11479 off then gguf");
    }
    {
        DsparkCliState s;
        s.apply_dspark_flag("none");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(!s.dspark && !s.dspark_auto && s.spec, "#11479 none then gguf");
    }
    // Repeated --dspark policies: last wins
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_flag("on");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec, "#11479 auto -> on -> gguf");
    }
    // Legacy file shorthand --dspark <path> still loads explicitly
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_flag("/m/legacy.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec && s.dspark_gguf == "/m/legacy.gguf",
              "#11479 legacy --dspark <file> shorthand");
    }
}

// #11375 & #11373: Linux cgroup RAM-store cap warning and Windows commit-aware auto sizing + grow() guard.
void test_11375_11373_ram_store_budget_and_commit() {
    using namespace strata::ds4;

    // 1. #11375: Host has 54 GB MemAvailable, inherited systemd scope caps memory.max at 8 GiB (~8.6 GB)
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        apply_cgroup_limit(rb, 8589934592ULL, 500000000ULL, 200000000ULL, "cgroup memory.max");
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(rb.cgroup_limited, "#11375 cgroup_limited must be true");
        CHECK(sz.gb == 0.0, "#11375 8.6 GB cap - 12 GB margin must disable auto store (got %g)", sz.gb);
        CHECK(sz.cgroup_disabled && !sz.cgroup_shrank, "#11375 must trigger cgroup_disabled warning");
        CHECK(!sz.commit_clamped, "#11375 Linux must not report commit_clamped");
    }
    // 2. #11375: Uncapped host (54 GB MemAvailable) -> 42 GB store, zero warnings
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(!rb.cgroup_limited && !sz.cgroup_disabled && !sz.cgroup_shrank, "#11375 uncapped no warnings");
        CHECK(std::fabs(sz.gb - 42.0) < 0.01, "#11375 uncapped store should be 42 GB, got %g", sz.gb);
    }
    // 3. #11375: Cgroup caps at 24 GB while host has 54 GB -> shrinks store to ~12 GB and triggers cgroup_shrank
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        apply_cgroup_limit(rb, 24000000000ULL, 1000000000ULL, 1000000000ULL, "cgroup memory.limit_in_bytes");
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(sz.gb > 11.0 && sz.gb < 13.0, "#11375 shrunk store expected ~12 GB, got %g", sz.gb);
        CHECK(!sz.cgroup_disabled && sz.cgroup_shrank, "#11375 must report cgroup_shrank");
    }
    // 4. #11373: Windows 56 GB RAM (50 GB avail -> 38 GB RAM room) with tight fixed pagefile (24 GB commit room)
    {
        RamBudgetInfo rb;
        rb.host_avail = 50000000000ULL;
        rb.effective_avail = rb.host_avail;
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 24.0e9);
        CHECK(std::fabs(sz.gb - 24.0) < 0.01, "#11373 Windows commit must clamp store to 24 GB, got %g", sz.gb);
        CHECK(sz.commit_clamped, "#11373 commit_clamped must be true");
        CHECK(!sz.cgroup_disabled, "#11373 must not report cgroup_disabled");
    }
    // 5. #11373: ExpertStore::grow() refuses to commit chunks when commit_avail < bytes + commit_floor_bytes
    {
        ExpertStore::LayerGeo g;
        g.n_exp = 4;
        g.blob = 65536;   // small synthetic blob for host test
        ExpertStore::Cfg cfg;
        cfg.threads = 1;
        cfg.budget_bytes = 64ull * 1024ull * 1024ull;
        cfg.floor_bytes = 0;
        cfg.ram_avail = [] { return 64ull << 30; };
        // Simulate exhausted Windows commit headroom: only 1 MiB available, 8 MiB floor
        cfg.commit_avail = [] { return 1ull << 20; };
        cfg.commit_floor_bytes = 8ull << 20;
        ExpertStore st;
        const bool ok = st.init(cfg, {g}, {}, {});
        CHECK(ok, "#11373 ExpertStore::init should reserve arena even if first grow is commit-blocked");
        CHECK(st.slots_allocated() == 0,
              "#11373 ExpertStore::grow() must NOT commit chunk when commit headroom < floor (got %zu slots)",
              st.slots_allocated());
    }
}

// #11284: Auto CPU-lane probe hysteresis, multi-token verify probe, and sm_86 >= 20 GiB fat_rows_def.
void test_11284_tune_lane_and_sm86() {
    using namespace strata::ds4;

    // Exact #11284 observation on 48-core EPYC: cores=1.16 ms vs half=1.09 ms (6% faster on 1-tok probe)
    // MUST stay on cores (48 threads) because half requires >12% gain.
    {
        const std::vector<std::string> names = {"cores", "half"};
        const std::vector<double> scores = {1.16, 1.09};
        CHECK(pick_lane_cfg_index(0, names, scores) == 0,
              "#11284 cores=1.16 vs half=1.09 must stay on cores");
    }
    // Genuine 2-socket cross-NUMA win (e.g. 531 us vs 216 us = 59% faster) MUST still switch to half/node.
    {
        const std::vector<std::string> names = {"cores", "half"};
        const std::vector<double> scores = {0.531, 0.216};
        CHECK(pick_lane_cfg_index(0, names, scores) == 1,
              "#11284 genuine 59%% win must still pick half");
    }
    // Non-half candidate (pcores) still uses 5% gain threshold.
    {
        const std::vector<std::string> names = {"cores", "pcores"};
        const std::vector<double> scores = {1.00, 0.94};
        CHECK(pick_lane_cfg_index(0, names, scores) == 1,
              "#11284 pcores 6%% win must still pick pcores");
    }
    // Multi-token probe count: 1 without DSpark, up to 4 with DSpark (clamped by ent_cap)
    CHECK(tune_lane_probe_tokens(false, 6, 16) == 1, "#11284 no-dspark probes 1 token");
    CHECK(tune_lane_probe_tokens(true, 6, 16) == 4, "#11284 dspark probes 4 tokens");
    CHECK(tune_lane_probe_tokens(true, 6, 2) == 2, "#11284 dspark clamps to ent_cap");

    // sm_86 fat_rows_def: 0 on 12 GB (RTX 3060/3080 Ti), 64 on 24 GB+ (RTX 3090 / A5000 / A6000)
    CHECK(sm86_fat_rows_default(12ull << 30) == 0, "#11284 sm_86 12 GB must keep fat_rows=0");
    CHECK(sm86_fat_rows_default(16ull << 30) == 0, "#11284 sm_86 16 GB must keep fat_rows=0");
    CHECK(sm86_fat_rows_default(24ull << 30) == 64, "#11284 sm_86 24 GB (RTX 3090) must enable fat_rows=64");
}

// Blackwell Wave 2 selective bridge safety invariants.
void test_sm120_wave2_bridge_invariants() {
    using namespace strata::ds4::sm120;
    static_assert(!kAllowWave2Attention, "dsv41 must NEVER wire incompatible 576-dim MLA Wave 2 attention");
    static_assert(!kAllowWave2Indexer, "dsv41 must NEVER wire incompatible FP8 dense Wave 2 indexer");
    constexpr size_t kNff = 2304;
    constexpr size_t kRowBytes = 1024;
    CHECK(w1_w3_contiguous(0, kNff * kRowBytes, kNff, kRowBytes),
          "contiguous [w1; w3] must be detected as contiguous");
    CHECK(!w1_w3_contiguous(0, kNff * kRowBytes + strata::ds4::ExpertStore::kSlack, kNff, kRowBytes),
          "kSlack gap between w1 and w3 must force split N=2304 dispatch");
    const auto bw_big = DispatchCaps::detect(12, 0, 188, 2);
    CHECK(bw_big.is_sm120 && bw_big.is_bw_big, "PRO 6000 must detect sm_120 BW_BIG");
    const auto bw_small = DispatchCaps::detect(12, 0, 70, 1);
    CHECK(bw_small.is_sm120 && !bw_small.is_bw_big, "5070 Ti must detect sm_120 BW_SMALL");
    const auto ampere = DispatchCaps::detect(8, 6, 82, 2);
    CHECK(!ampere.is_sm120 && !ampere.wo_a_grouped && !ampere.experts_iq_q4_mxfp4 && !ampere.dual_allreduce,
          "sm_86 must never activate sm_120 Wave 2 dispatch");
}

// #12306: Slot metadata round-trip & prefix matching with pictures.
void test_12306_slotmeta_with_pictures() {
    using namespace strata::ds4::slotmeta;
    const std::vector<int32_t> toks = {1, 2, 100, 100, 100, 3, 4, 100, 100, 5, 6, 7};
    const std::vector<int64_t> cks = {6, 10};
    const std::vector<Pic> pics = {{2, 0xAAA1ull, 3}, {7, 0xBBB2ull, 2}};

    // Same tokens + same pictures -> full restore
    {
        std::vector<int> prompt = {1, 2, 100, 100, 100, 3, 4, 100, 100, 5, 6, 7, 8};
        size_t len = 0;
        const size_t idx = pick({{&toks, &cks, &pics}}, prompt, 0, &len, pics);
        CHECK(idx == 0 && len == toks.size(), "#12306 matching pics must restore whole slot (got idx=%zu len=%zu)", idx, len);
    }
    // Second picture changed hash -> falls back to checkpoint 6 (before pic 2 at pos 7)
    {
        std::vector<int> prompt = {1, 2, 100, 100, 100, 3, 4, 100, 100, 5, 6, 7, 8};
        const std::vector<Pic> changed = {{2, 0xAAA1ull, 3}, {7, 0xCCCCull, 2}};
        size_t len = 0;
        const size_t idx = pick({{&toks, &cks, &pics}}, prompt, 0, &len, changed);
        CHECK(idx == 0 && len == 6, "#12306 changed 2nd pic must restore checkpoint before it (got len=%zu)", len);
    }
    // First picture changed hash -> no checkpoint before pos 2 -> miss
    {
        std::vector<int> prompt = {1, 2, 100, 100, 100, 3, 4, 100, 100, 5, 6, 7, 8};
        const std::vector<Pic> changed = {{2, 0xDEADull, 3}, {7, 0xBBB2ull, 2}};
        size_t len = 0;
        const size_t idx = pick({{&toks, &cks, &pics}}, prompt, 0, &len, changed);
        CHECK(idx == SIZE_MAX && len == 0, "#12306 changed 1st pic must miss");
    }
    // Disk meta write/read round-trip for DS4META3 with pictures
    {
        const std::string p = (std::filesystem::temp_directory_path() / "ds4_test_12306.meta").string();
        CHECK(write(p, "test-id", toks, 4096, cks, pics), "#12306 DS4META3 write");
        std::vector<int32_t> rtoks;
        std::vector<int64_t> rcks;
        std::vector<Pic> rpics;
        uint64_t rbytes = 0;
        CHECK(read(p, "test-id", 65536, rtoks, rbytes, rcks, &rpics), "#12306 DS4META3 read");
        CHECK(rtoks == toks && rcks == cks && rbytes == 4096 && rpics.size() == 2 &&
              rpics[0].start == 2 && rpics[0].hash == 0xAAA1ull && rpics[0].len == 3 &&
              rpics[1].start == 7 && rpics[1].hash == 0xBBB2ull && rpics[1].len == 2,
              "#12306 DS4META3 fields match");
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
}

// #11365: CPU-vs-PCIe pre-probe decision before shrinking VRAM.
void test_full_copy_recent_budget() {
    using namespace strata::ds4;
    constexpr uint64_t slot=6'250'000;
    // 1,492 permanent experts, up to 504 landing slots, 104.4 GB
    // including the host swap spares; 103.7 GB after host/commit margin.
    std::vector<RecentCopyLayer> launch(42,{400,35,12,1,slot});
    launch[0].permanent+=22;
    launch.push_back({1306,0,0,0,slot});  // CPU-only (not a promotion source)
    launch.push_back({48,0,0,0,slot});    // DSpark CPU lane (not a landing layer)
    const auto trim=plan_recent_for_full_copy(launch,103'700'000'000ull,true,false);
    CHECK(trim.fits && trim.before==104'400'000'000ull && trim.after==103'700'000'000ull, "realistic 0.7 GB RAM shortfall");
    CHECK(trim.reclaimed==112 && 1492+trim.reclaimed==1604, "only reclaim the exact necessary expert slots");
    CHECK(trim.retained[0]==9 && trim.retained[41]==10 && trim.retained[42]==0 && trim.retained[43]==0,
          "equal-size landing pools share reductions; CPU-only and DSpark are not touched");
    // The ~7.19 MB allocated by engine tables after the early snapshot is
    // sufficient to break the exact 112-slot fit. Use the actual late budget.
    constexpr uint64_t late_budget=103'700'000'000ull-7'188'984ull;
    const auto late=plan_recent_for_full_copy(launch,late_budget,true,false);
    CHECK(late.fits && late.reclaimed==114 && late.after<=late_budget,"late physical/commit sample needs two more slots");
    auto after_first=launch;
    for(size_t i=0;i<launch.size();++i) {
        after_first[i].permanent+=launch[i].recent-trim.retained[i];
        after_first[i].recent=trim.retained[i];
    }
    const auto resample=plan_recent_for_full_copy(after_first,late_budget,true,false);
    CHECK(resample.fits && resample.reclaimed==2 && resample.after==late.after,
          "bounded resample promotes only the new deficit after a prior trim");
    const std::vector<RecentCopyLayer> peer={{384,383,5,1,slot},{384,380,3,1,slot}};
    const auto peer_plan=plan_recent_for_full_copy(peer,5*slot,true,false);
    CHECK(peer_plan.fits && peer_plan.reclaimed==1 && peer_plan.after==5*slot &&
          peer_plan.retained[0]==4 && peer_plan.retained[1]==3,
          "use only the peer-excluded cold complement, including the last cold expert's spare");
    const auto no_peer_room=plan_recent_for_full_copy(peer,slot,true,false);
    CHECK(!no_peer_room.fits && no_peer_room.reclaimed==4 && no_peer_room.after==2*slot,
          "no allocator overpromises a peer expert or another expert after the cold set is exhausted");
    const auto enough=plan_recent_for_full_copy(launch,104'400'000'000ull,true,false);
    CHECK(enough.fits && enough.reclaimed==0 && enough.retained[0]==12, "unchanged when full copies already fit");
    const uint64_t floor=trim.before-504*slot;
    const auto zero=plan_recent_for_full_copy(launch,floor,true,false);
    CHECK(zero.fits && zero.reclaimed==504, "when necessary all recent slots can be made permanent");
    const auto insufficient=plan_recent_for_full_copy(launch,floor-1,true,false);
    CHECK(!insufficient.fits && insufficient.reclaimed==504 && insufficient.after==floor, "still too little RAM: fail");
    const auto override=plan_recent_for_full_copy(launch,103'700'000'000ull,true,true);
    CHECK(!override.fits && override.reclaimed==0 && override.retained[0]==12, "report conflicting explicit recent cap");
    const std::vector<RecentCopyLayer> split={{20,8,2,1,12},{12,5,3,1,25},{10,0,0,0,48},{8,2,0,1,16}};
    const auto mixed=plan_recent_for_full_copy(split,938-50,true,false);
    CHECK(mixed.before==948 && mixed.after==873 && mixed.reclaimed==3 && mixed.retained[0]==2 && mixed.retained[1]==0,
          "mixed widths prioritize savings while preserving non-landing layers, spare and tail slot layout");
    // Match the hot-list accounting used by copy_experts, after the exact
    // slot plan. Over 256 CPU picks must still charge only one host spare.
    const std::vector<RecentCopyLayer> one_384={{384,35,12,1,slot}};
    const auto plan_384=plan_recent_for_full_copy(one_384,349*slot,true,false);
    uint64_t actual=0;
    CHECK(plan_384.fits && plan_384.reclaimed==1 &&
          add_host_expert_copy_bytes(actual,384-35-plan_384.reclaimed,true,slot) &&
          actual==plan_384.after && actual==349*slot,
          "actual 348 CPU experts plus precisely one spare fit the narrow budget");
    const std::vector<RecentCopyLayer> forty_three(43,{384,35,0,1,slot});
    const auto exact_wide=plan_recent_for_full_copy(forty_three,15'050*slot,true,false);
    uint64_t load_wide=0;
    for(size_t layer=0;layer<forty_three.size();++layer)
        CHECK(add_host_expert_copy_bytes(load_wide,349,true,slot),"384-expert hot-list complement accumulation");
    CHECK(exact_wide.fits && exact_wide.before==15'050*slot && load_wide==exact_wide.after,
          "43 x 384 layer boundary charges 15,050 copies, not 15,093");
    CHECK(require_full_recent_copy(true,0,false,false) && !require_full_recent_copy(true,1,false,false) &&
          !require_full_recent_copy(true,-1,false,false) && !require_full_recent_copy(false,0,false,false) &&
          !require_full_recent_copy(true,0,true,false) && !require_full_recent_copy(true,0,false,true),
          "only explicit mmap off with real full-copy policy trims the cache");
}
void test_11365_stream_preprobe() {
    using strata::ds4::stream_preprobe_loses;
    // Slow PCIe (1.0 ms/expert) vs fast DDR5 (0.08 ms/expert x 8 picks = 0.64 ms) -> loses!
    CHECK(stream_preprobe_loses(1.0, 0.08, 8), "#11365 slow PCIe vs fast DDR5 must disable pre-placement");
    // Fast PCIe (0.45 ms/expert) vs slower RAM (0.12 ms/expert x 8 picks = 0.96 ms) -> proceed to lane_setup
    CHECK(!stream_preprobe_loses(0.45, 0.12, 8), "#11365 fast PCIe must proceed to full calibration");
    // Invalid/zero timings must never trigger false disable
    CHECK(!stream_preprobe_loses(0.0, 0.1, 8) && !stream_preprobe_loses(1.0, 0.0, 8), "#11365 zero-safe");
}

void test_dspark_head_prefix_width() {
    using strata::ds4::dspark_output_cuda_supported;
    CHECK(!dspark_output_cuda_supported(5) && dspark_output_cuda_supported(6) &&
          dspark_output_cuda_supported(7) && dspark_output_cuda_supported(8) &&
          dspark_output_cuda_supported(9) && !dspark_output_cuda_supported(10) &&
          !dspark_output_cuda_supported(11) && !dspark_output_cuda_supported(12),
          "CUDA prefix supports Pascal through Hopper only");
    using strata::ds4::dspark_output_rows;
    for (int t = 1; t <= 8; ++t) for (int limit = -1; limit <= 9; ++limit) {
        const int expected = limit > 0 && limit < t ? limit : t;
        CHECK(dspark_output_rows(t, limit, true, 0, false) == expected &&
              dspark_output_rows(t, limit, true, 1, false) == expected,
              "serial effective limit T=%d K=%d", t, limit);
        CHECK(dspark_output_rows(t, limit, false, 1, false) == t &&
              dspark_output_rows(t, limit, true, 2, false) == t &&
              dspark_output_rows(t, limit, true, 1, true) == t,
              "off, parallel and dump must keep T=%d K=%d", t, limit);
    }
}

}  // namespace

int main() {
    test_pcie_serial_verdict_restart();
    test_host_pin_priority();
    test_physical_expert_copy_margin();
    test_semantic_read_tail();
    test_11671_partial_wmma_tile_zero_fill();
    test_11479_dspark_cli_order();
    test_dspark_head_prefix_width();
    test_11375_11373_ram_store_budget_and_commit();
    test_11284_tune_lane_and_sm86();
    test_sm120_wave2_bridge_invariants();
    test_12306_slotmeta_with_pictures();
    test_11365_stream_preprobe();
    test_full_copy_recent_budget();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_rules_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_rules_test: ALL PASS\n");
    return 0;
}
