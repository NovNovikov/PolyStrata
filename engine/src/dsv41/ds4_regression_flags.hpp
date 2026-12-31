// Independent comparisons of three DeepSeek 0.2.47 behavior changes against d307e9a.
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::ds4 {
struct LegacyDecodeFlags {
    bool eviction, h_quant_serial, pool_spin;
    unsigned mask() const { return (eviction ? 1u : 0u) | (h_quant_serial ? 2u : 0u) | (pool_spin ? 4u : 0u); }
};
inline const LegacyDecodeFlags& legacy_decode_flags() {
    static const LegacyDecodeFlags flags = [] {
        auto on=[](const char* n){ const char* v=std::getenv(n); return v && std::strcmp(v,"1")==0; };
        return LegacyDecodeFlags{on("DS4_LEGACY_EVICTION"),on("DS4_LEGACY_H_QUANT_SERIAL"),on("DS4_LEGACY_POOL_SPIN")};
    }();
    return flags;
}
inline std::atomic<unsigned>& legacy_decode_activity() {
    static std::atomic<unsigned> used{0};
    return used;
}
inline void legacy_decode_note(unsigned feature) {
    // At most once per feature, on the actual evaluation path (not startup).
    static std::once_flag seen[3];
    static const char* names[] = {"DS4_LEGACY_EVICTION","DS4_LEGACY_H_QUANT_SERIAL","DS4_LEGACY_POOL_SPIN"};
    static const char* how[] = {"cache tick skipped hot-history maintenance","non-Q1_0 h-quant ran serially","worker used legacy spin/wake loop"};
    std::call_once(seen[feature],[=]{
        legacy_decode_activity().fetch_or(1u<<feature,std::memory_order_relaxed);
        std::fprintf(stderr,"ds4: %s active (evaluation: %s)\n",names[feature],how[feature]);
    });
}
inline std::string legacy_decode_key(std::string key, unsigned mask) {
    if (mask != 0u) key += " | legacy-decode=" + std::to_string(mask);
    return key;
}
// Host-only, opt-in measurement. No GPU events or extra model operations.
enum class LegacyMetric : unsigned {
    CacheTick, HeatTick, HeatRouteUpdates, HeatAdoptUpdates, PermanentVictim, RecentVictim, LandingVictim,
    HQuantPooled, HQuantSerial, HQuantEligible,
    PoolSubmit, PoolWait, PoolClaim, HPoolSubmit, HPoolWait, HPoolClaim, Count
};
constexpr unsigned legacy_metric_count=static_cast<unsigned>(LegacyMetric::Count);
inline bool legacy_diag_requested() {
    static const bool on=[] { const char* v=std::getenv("DS4_LEGACY_DIAG");return v&&std::strcmp(v,"1")==0; }();
    return on;
}
inline bool legacy_diag_profile_conflict() {
    return legacy_diag_requested() && (std::getenv("DS4_PROF") || std::getenv("DS4_PROF_SYNC"));
}
inline std::atomic<bool>& legacy_diag_window() { static std::atomic<bool> on{false};return on; }
inline bool legacy_diag_active() {
    return legacy_diag_requested() && legacy_diag_window().load(std::memory_order_relaxed);
}
inline uint64_t legacy_clock_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
struct LegacyMetricValue { uint64_t ns=0, calls=0, items=0; };
struct LegacyMetricAtomic { std::atomic<uint64_t> ns{0},calls{0},items{0}; };
using LegacyDiagSnapshot=std::array<LegacyMetricValue,legacy_metric_count>;
inline auto& legacy_diag_values() { static std::array<LegacyMetricAtomic,legacy_metric_count> v;return v; }
inline void legacy_diag_add(LegacyMetric metric,uint64_t ns,uint64_t items=0) {
    auto& v=legacy_diag_values()[static_cast<unsigned>(metric)];
    v.ns.fetch_add(ns,std::memory_order_relaxed);
    v.items.fetch_add(items,std::memory_order_relaxed);
    v.calls.fetch_add(1,std::memory_order_relaxed);
}
inline LegacyDiagSnapshot legacy_diag_snapshot() {
    LegacyDiagSnapshot out{};
    for(unsigned i=0;i<legacy_metric_count;++i) {
        auto& v=legacy_diag_values()[i];
        out[i]={v.ns.load(std::memory_order_relaxed),v.calls.load(std::memory_order_relaxed),v.items.load(std::memory_order_relaxed)};
    }
    return out;
}
inline LegacyDiagSnapshot legacy_diag_delta(const LegacyDiagSnapshot& a,const LegacyDiagSnapshot& b) {
    LegacyDiagSnapshot d{};
    for(unsigned i=0;i<legacy_metric_count;++i)
        d[i]={b[i].ns-a[i].ns,b[i].calls-a[i].calls,b[i].items-a[i].items};
    return d;
}
class LegacyDiagSpan {
    LegacyMetric metric_;
    uint64_t begin_=0,items_=0;
public:
    LegacyDiagSpan(LegacyMetric metric,bool evaluation,uint64_t items=0)
        : metric_(metric),items_(items) { if(evaluation&&legacy_diag_active())begin_=legacy_clock_ns(); }
    void finish() {
        if(begin_){legacy_diag_add(metric_,legacy_clock_ns()-begin_,items_);begin_=0;}
    }
    ~LegacyDiagSpan(){finish();}
    LegacyDiagSpan(const LegacyDiagSpan&)=delete;
};
// Count added per-route/adoption metadata writes without timing each pick.
// Accumulate locally per layer/batch, flush once even on an early return.
class LegacyHeatCount {
    LegacyMetric metric_;
    uint64_t count_=0;
    bool on_;
public:
    LegacyHeatCount(LegacyMetric metric,bool evaluation)
        :metric_(metric),on_(evaluation&&legacy_diag_active()){}
    void add(){if(on_)++count_;}
    ~LegacyHeatCount(){if(count_)legacy_diag_add(metric_,0,count_);}
    LegacyHeatCount(const LegacyHeatCount&)=delete;
};
inline void legacy_diag_report(const char* stage,long long tokens,const LegacyDiagSnapshot& d) {
    static const char* names[]={"cache_tick","heat_tick","heat_route_updates","heat_adopt_updates","victim_main","victim_fill","victim_land",
        "h_quant_pool","h_quant_serial","h_quant_non_q1_eligible",
        "pool_submit","pool_wait","pool_first_claim","h_pool_submit","h_pool_wait","h_pool_first_claim"};
    std::fprintf(stderr,"ds4 legacy diag %s: tokens=%lld mask=%u",stage,tokens,legacy_decode_flags().mask());
    static_assert(sizeof(names)/sizeof(names[0])==legacy_metric_count);
    for(unsigned i=0;i<legacy_metric_count;++i)
        std::fprintf(stderr," %s=%.3fms/%llu/%llu",names[i],d[i].ns/1e6,
            (unsigned long long)d[i].calls,(unsigned long long)d[i].items);
    std::fputc('\n',stderr);
}
// Scoped to one serial request. Snapshots are taken at prompt/decode boundaries;
// abort/cancel uses the destructor and the next request starts from a fresh baseline.
class LegacyDiagRequest {
    bool active_=false,decoding_=false;
    LegacyDiagSnapshot base_{};
public:
    LegacyDiagRequest() : active_(legacy_diag_requested()) {
        if(active_) {base_=legacy_diag_snapshot();legacy_diag_window().store(true,std::memory_order_relaxed);}
    }
    void begin_decode(long long read_tokens) {
        if(!active_)return;
        auto now=legacy_diag_snapshot();
        legacy_diag_report("prefill",read_tokens,legacy_diag_delta(base_,now));
        base_=now;decoding_=true;
    }
    void finish(long long output_tokens) {
        if(!active_)return;
        legacy_diag_window().store(false,std::memory_order_relaxed);
        legacy_diag_report(decoding_?"decode":"prefill-stopped",output_tokens,legacy_diag_delta(base_,legacy_diag_snapshot()));
        active_=false;
    }
    ~LegacyDiagRequest(){finish(-1);}
    LegacyDiagRequest(const LegacyDiagRequest&)=delete;
};
template<class Layer>
inline int legacy_permanent_victim(const Layer& l) {
    int cold=-1;
    for (int e=0;e<l.n_exp;++e) {
        const int sl=l.slot[(size_t)e];
        if (sl>=0 && !(l.rc_n>0 && sl>=l.rc_base && sl<l.rc_base+l.rc_n) &&
            (cold<0 || l.heat[(size_t)e]<l.heat[(size_t)cold])) cold=e;
    }
    return cold;
}
// Exact d307e9a policy: prefer an empty slot, otherwise oldest eligible slot.
// Keep the current ownership/fill/landing exclusions even when testing legacy.
template<class Layer,class Eligible>
inline int legacy_recent_victim(const Layer& l, Eligible eligible) {
    int v=-1;
    for (int i=0;i<l.rc_n;++i) {
        if (l.rc_fill[(size_t)i]>=0 || l.rc_land[(size_t)i]>=0) continue;
        const int old=l.rc_exp[(size_t)i];
        if (!eligible(old)) continue;
        if (old<0) return i;
        if (v<0 || l.rc_stamp[(size_t)i]<l.rc_stamp[(size_t)v]) v=i;
    }
    return v;
}
template<class Layers>
inline void hot_history_tick(bool enabled, std::atomic<unsigned>& clock, Layers& layers,
                             float decay, bool evaluation) {
    if (!enabled) {
        if (evaluation) legacy_decode_note(0);
        return;
    }
    LegacyDiagSpan span(LegacyMetric::HeatTick,evaluation,(uint64_t)layers.size());
    clock.fetch_add(1u,std::memory_order_relaxed);
    for(auto& l:layers) for(float& h:l.hp_heat) h*=decay;
}

} // namespace strata::ds4
