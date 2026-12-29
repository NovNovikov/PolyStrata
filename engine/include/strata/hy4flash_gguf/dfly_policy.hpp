#pragma once
// Choose how many proposed DFly tokens the target verifies in the current round.
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace strata::hy4_flash {

constexpr int kDflyPolicySlots = 8;   ///< the drafter's block size; the loop's own ceiling is lower today

/// `--draft-window`: how many of the drafted rows a round verifies.
///  - fixed: all of them, every round (the default, and the path before this switch existed);
///  - confidence: the prefix the drafter is sure of (DflyConfidenceGate).
enum class DflyWindow { fixed, confidence };
const char* dfly_window_name(DflyWindow w);
bool dfly_window_parse(const std::string& s, DflyWindow& out);

// A known-full tier has no misses to admit. Partial tiers must not
// silently abandon deferred admission (including the no-window experiment).
inline const char* dfly_deferred_path_error(bool requested,bool complete,bool no_window,bool window_available) {
    if(!requested || complete)return nullptr;
    if(no_window)return "deferred DFly expert promotion cannot run on a partial tier with STRATA_HY4_FLASH_DFLY_NO_WINDOW=1";
    if(!window_available)return "deferred DFly expert promotion requires the offload verification window on a partial tier";
    return nullptr;
}

/// How `DflyWindowCosts` prices a width.
struct DflyCostConfig {
    /// Cost of a round verifying kv drafts relative to kv = 0, used until kv has been measured: the H20 W1..W4
    /// verify sweep at depth 128 (15.7, 21.4, 25.0, 29.5 ms), extended linearly past kv = 3.
    std::array<double, kDflyPolicySlots + 1> cost_ratio{1.0, 1.36, 1.59, 1.88, 2.17, 2.46, 2.75, 3.04, 3.33};
    /// Weight faster and slower timing samples separately to limit the effect of transient stalls.
    double cost_alpha = 0.2, cost_alpha_up = 0.05;
    /// A sample is clamped to [lo, hi] x the current estimate, so one slow round moves the estimate by at most
    /// cost_alpha_up * (hi - 1).
    double cost_clamp_lo = 0.67, cost_clamp_hi = 1.5;
};

/// The measured cost of a round by width, kept across requests (it describes the card, not the text).
struct DflyWindowCosts {
    std::array<double, kDflyPolicySlots + 1> ema{};   ///< ms; 0 until the width has been measured
    std::array<long, kDflyPolicySlots + 1> n{};
    double scale = 0.0;                                 ///< ms per unit of cost_ratio, over every sample
    long n_scale = 0;

    void observe(const DflyCostConfig& c, int kv, double ms);
    /// In ms once anything has been measured; before that in units of cost_ratio (only the ratios matter).
    double estimate(const DflyCostConfig& c, int kv) const;
};

// Observed execution, not eligibility inferred from flags. Training on
// graph preparation or a concurrent supplier probe confounds width cost.
enum class DflyExec : uint8_t { none, eager, warmup, instantiate, replay, retry };
enum class DflySupply : uint8_t { regular, offloaded, l2_cold, l2_warm };
struct DflyTimingSample {
    DflyExec execution=DflyExec::none;
    DflySupply supply=DflySupply::regular;
    bool split_probe=false;
    bool steady() const { return execution==DflyExec::eager || execution==DflyExec::replay; }
    bool comparable() const { return steady() && !split_probe; }
};
struct DflyAdaptiveCosts {
    static constexpr int bands=7;
    // Keep timing, not acceptance, across requests with matching residency.
    // Buckets prevent long-prefix attention, eager, replay, and L2 cold-start
    // measurements from changing each other's width cost.
    struct ProbeState {
        uint64_t step=0;
        std::array<uint64_t,kDflyPolicySlots+1> last{};
    };
    DflyWindowCosts measured[kDflyPolicySlots][2][4][bands]{};
    ProbeState probe_state[kDflyPolicySlots][2][4][bands]{};
    ProbeState* probes_for(DflyTimingSample sample,int position,int proposed) {
        if(!sample.steady() || proposed<1 || proposed>kDflyPolicySlots)return nullptr;
        return &probe_state[proposed-1][sample.execution==DflyExec::replay][int(sample.supply)][band(position)];
    }
    static int band(int position) {
        int b=0;
        for(int p=std::max(0,position)/2048;p && b<bands-1;p/=2)++b;
        return b;
    }
    const DflyWindowCosts* find(DflyTimingSample sample,int position,int proposed) const {
        if(!sample.steady() || proposed<1 || proposed>kDflyPolicySlots)return nullptr;
        return &measured[proposed-1][sample.execution==DflyExec::replay][int(sample.supply)][band(position)];
    }
    void observe(const DflyCostConfig& c,DflyTimingSample sample,int position,int proposed,int kv,double ms);
};

struct DflyGateConfig {
    /// Per-slot Platt calibration on logit(confidence).
    std::array<double, kDflyPolicySlots> a{0.896, 0.857, 0.776, 0.776, 0.776, 0.776, 0.776, 0.776};
    std::array<double, kDflyPolicySlots> b{-0.655, -0.553, -0.224, -0.224, -0.224, -0.224, -0.224, -0.224};
    double eta = 0.05;          ///< learning rate of the per-request bias; 0: the offline fit only
    double bias_limit = 2.0;    ///< |bias| stays below this (in logits)
    double rate_decay = 0.9;    ///< lambda: decayed tokens over decayed ms, per round
    DflyCostConfig costs;
};

/// `STRATA_HY4_FLASH_DFLY_GATE="eta=0,a=1.2/1.1/1.0,b=-0.3/0/0.2"`: overrides for experiments (a and b take one value
/// per slot, '/' between; the last one repeats; alpha / alpha_up set the cost EMA's weights). False (and `err`
/// says why) on an unknown key or a value out of range; `c` is then unchanged.
bool dfly_gate_config_parse(const std::string& spec, DflyGateConfig& c, std::string& err);

/// Conservative request-local widening for *offloaded*, opt-in confidence mode.
/// Start at legacy K<=3; a higher ceiling is a trial until there are sustained,
/// fully comparable acceptance and throughput measurements at the ceiling.
class DflyExploreCap {
public:
    explicit DflyExploreCap(int maximum);
    int cap() const noexcept { return cap_; }
    unsigned increases() const noexcept { return increases_; }
    unsigned retreats() const noexcept { return retreats_; }
    void observe(int kv, int m, int r, double round_ms, bool comparable);
    void regime(unsigned value) {
        if(regime_==value)return;
        if(regime_ && cap_>3)cap_=3; // return an unproven widening trial to its steady ceiling
        regime_=value;good_=bad_=age_=0;
        rate_={};n_={};
    }
private:
    int maximum_=0, cap_=0;
    unsigned good_=0, bad_=0, age_=0, cooldown_=0, increases_=0, retreats_=0, regime_=0;
    std::array<double,kDflyPolicySlots+1> rate_{};
    std::array<unsigned,kDflyPolicySlots+1> n_{};
};

enum class DflyRoundOutcome { incomplete, complete, cancelled };
/// Counts every round, including failures before verify has a width. An emitted
/// callback's return is a continuation decision, not a transport-delivery ACK.
struct DflyRoundAccounting {
    std::uint64_t rounds=0, completed=0, incomplete=0, cancelled=0;
    std::uint64_t emitted_calls=0, emit_continue=0;
    double total_round_ms=0;
    void finish(DflyRoundOutcome outcome, double elapsed_ms) noexcept {
        ++rounds;
        if(outcome==DflyRoundOutcome::complete)++completed;
        else if(outcome==DflyRoundOutcome::cancelled)++cancelled;
        else ++incomplete;
        total_round_ms+=elapsed_ms;
    }
    void emit(bool continued) noexcept {
        ++emitted_calls;
        if(continued)++emit_continue;
    }
};

class DflyConfidenceGate {
public:
    /// `verify_costs` outlives the gate and is shared by the process's requests.
    DflyConfidenceGate(const DflyGateConfig& c, DflyWindowCosts* verify_costs, bool explore=false,
                       DflyAdaptiveCosts* joint_costs=nullptr);
    void position(int value) { position_=value; }

    /// How many of the k drafts to verify, 0..k, from their confidences. The request's first round verifies
    /// all k: it sets lambda.
    int choose(const float* conf, int k, bool comparable=true);
    /// After the rewind: kv drafts verified, m outputs, r matched; `rest_ms` the round minus the proposal,
    /// `round_ms` the whole round. `conf` the same values `choose` saw.
    void observe(const float* conf, int kv, int m, int r, double rest_ms, double round_ms, bool comparable=true,
                 const DflyTimingSample* execution=nullptr);
    bool probed() const noexcept { return probed_; }
    unsigned probes() const noexcept { return probes_; }
    unsigned samples(int width) const noexcept {
        return width >= 0 && width <= kDflyPolicySlots ? samples_[(std::size_t)width] : 0;
    }

    double p(int slot, float conf) const;   ///< calibrated, with this request's bias
    double rate() const;                    ///< lambda in tokens per ms; 0 before the first round
    double bias() const { return bias_; }

private:
    DflyGateConfig c_;
    DflyWindowCosts* costs_;
    // Independent request-local total-round estimates and measured sample ages.
    // The disabled path still uses the original process-wide verify-only fit.
    DflyWindowCosts total_{};
    DflyAdaptiveCosts* joint_=nullptr;
    DflyTimingSample last_execution_{};
    int position_=0,proposed_=0;
    bool explore_=false,probed_=false;
    unsigned comparable_steps_=0,probes_=0;
    std::array<unsigned,kDflyPolicySlots+1> samples_{},last_sample_{};
    double bias_ = 0.0, tok_ = 0.0, ms_ = 0.0;
};

}  // namespace strata::hy4_flash
