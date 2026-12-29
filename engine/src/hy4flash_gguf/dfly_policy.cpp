// src/hy4flash_gguf/dfly_policy.cpp - the confidence-gated Dfly window. See include/strata/hy4flash_gguf/dfly_policy.hpp.
#include "strata/hy4flash_gguf/dfly_policy.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace strata::hy4_flash {

namespace {

bool parse_number(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || errno != 0 || !(v == v)) return false;
    out = v;
    return true;
}

}  // namespace

const char* dfly_window_name(DflyWindow w) {
    switch (w) {
    case DflyWindow::fixed: return "fixed";
    case DflyWindow::confidence: return "confidence";
    }
    return "?";
}

bool dfly_window_parse(const std::string& s, DflyWindow& out) {
    for (DflyWindow w : {DflyWindow::fixed, DflyWindow::confidence})
        if (s == dfly_window_name(w)) { out = w; return true; }
    return false;
}

void DflyWindowCosts::observe(const DflyCostConfig& c, int kv, double ms) {
    if (kv < 0 || kv > kDflyPolicySlots || !(ms > 0.0)) return;
    const double ratio = c.cost_ratio[(std::size_t) kv];
    if (n_scale == 0) {
        scale = ms / ratio;   // the first sample sets the units; every estimate scales with it alike
    } else {
        const double s = std::clamp(ms / ratio, c.cost_clamp_lo * scale, c.cost_clamp_hi * scale);
        scale += (s > scale ? c.cost_alpha_up : c.cost_alpha) * (s - scale);
    }
    ++n_scale;
    double& e = ema[(std::size_t) kv];
    if (n[(std::size_t) kv] == 0) e = ratio * scale;   // start from the prior, then follow the samples
    const double v = std::clamp(ms, c.cost_clamp_lo * e, c.cost_clamp_hi * e);
    e += (v > e ? c.cost_alpha_up : c.cost_alpha) * (v - e);
    ++n[(std::size_t) kv];
}

double DflyWindowCosts::estimate(const DflyCostConfig& c, int kv) const {
    if (n[(std::size_t) kv] > 0) return ema[(std::size_t) kv];
    const double ratio = c.cost_ratio[(std::size_t) kv];
    return n_scale > 0 ? ratio * scale : ratio;
}

void DflyAdaptiveCosts::observe(const DflyCostConfig& c,DflyTimingSample sample,int position,int proposed,int kv,double ms) {
    if(!sample.comparable() || proposed<1 || proposed>kDflyPolicySlots ||
       kv<0 || kv>proposed || !(ms>0) || !std::isfinite(ms))return;
    auto& costs=measured[proposed-1][sample.execution==DflyExec::replay][int(sample.supply)][band(position)];
    costs.observe(c,kv,ms);
    // The H20 ratio estimates only an unmeasured width. Once this width
    // actually ran, seed its private EMA directly, not from another width.
    if(costs.n[(std::size_t)kv]==1)costs.ema[(std::size_t)kv]=ms;
    auto* p=probes_for(sample,position,proposed);
    p->last[(std::size_t)kv]=p->step;
}

void DflyPairStats::observe(double elapsed,int emitted,double estimated_tokens,uint64_t step,unsigned history) {
    if(count<history)++count;
    const double beta=1./double(count);
    const double d=elapsed-ms;
    ms_variance=(1.-beta)*(ms_variance+beta*d*d);
    ms += beta*d;
    const double u=elapsed/emitted-unit_ms;
    unit_variance=(1.-beta)*(unit_variance+beta*u*u);
    unit_ms+=beta*u;
    tokens += beta*(emitted-tokens);
    expected += beta*(estimated_tokens-expected);
    last=step;
}

bool DflyPairStats::clearly_slower_than(const DflyPairStats& baseline) const {
    if(count<4 || baseline.count<4 || ms<=1.15*baseline.ms ||
       per_token()<=1.15*baseline.per_token())return false;
    // A significant controlled loss in both service time and output cost
    // justifies cooldown, not one unusually slow realization of either.
    return ms-baseline.ms>2.*std::sqrt(ms_variance/count+baseline.ms_variance/baseline.count) &&
           unit_ms-baseline.unit_ms>2.*std::sqrt(unit_variance/count+baseline.unit_variance/baseline.count);
}

bool DflyPriceShift::observe(double elapsed,int emitted) {
    if(!(elapsed>0.) || !std::isfinite(elapsed) || emitted<=0)return false;
    const std::array<double,2> sample{std::log(elapsed),std::log(elapsed/emitted)};
    ++count;
    for(unsigned i=0;i<2;++i) {
        const double delta=sample[i]-mean[i];
        mean[i]+=delta/count;
        m2[i]+=delta*(sample[i]-mean[i]);
    }
    if(count<block_size)return false;
    std::array<double,2> variance{};
    for(unsigned i=0;i<2;++i)variance[i]=std::max(0.,m2[i]/(count-1));
    int sign=0;
    if(reference_count) {
        // Compare non-overlapping blocks in log time, where common
        // multiplicative noise and heavy-tailed observations do not make a
        // linear one-sample threshold. Require both a meaningful effect
        // and separation larger than the estimated sampling error.
        for(unsigned i=0;i<2;++i) {
            const double delta=mean[i]-reference[i];
            const double noise=std::sqrt(reference_variance[i]/reference_count+variance[i]/count);
            const double limit=std::max(std::log(4./3.),2.5*noise);
            const int direction=delta>limit?1:delta<-limit?-1:0;
            if(!direction || (i && direction!=sign)){sign=0;break;}
            sign=direction;
        }
    }
    const bool confirmed=sign!=0 && sign==pending;
    if(!reference_count || confirmed) {
        reference=mean;reference_variance=variance;reference_count=count;
        pending=0;if(confirmed)++changes;
    } else if(sign) {
        // Freeze the old reference while seeking independent confirmation.
        pending=sign;
    } else {
        pending=0;
        const double weight=double(count)/(reference_count+count);
        for(unsigned i=0;i<2;++i) {
            const double delta=mean[i]-reference[i];
            reference_variance[i]=(1.-weight)*reference_variance[i]+weight*variance[i]+
                                  weight*(1.-weight)*delta*delta;
            reference[i]+=weight*delta;
        }
        reference_count=std::min(history_limit,reference_count+count);
    }
    mean={};m2={};count=0;
    return confirmed;
}

unsigned DflyPairBucket::band(int kv,double expected) {
    if(!std::isfinite(expected) || expected<=0.)expected=kv+1;
    return unsigned(std::clamp(int(std::clamp(expected/double(kv+1),0.,1.)*kDflyPairConfidenceBands),
                               0,int(kDflyPairConfidenceBands)-1));
}

DflyPairArm& DflyPairBucket::note_context(int kv,double expected) {
    auto& a=cell(kv,expected);
    // Expire a dormant context that has not recurred for the whole global
    // freshness budget. Otherwise compare its age in matching opportunities,
    // not in unrelated easy/hard positions or unselected widths.
    if(a.tick && step-a.seen_step>max_age)a={};
    if(!a.tick || step!=a.seen_step){++a.tick;a.seen_step=step;}
    return a;
}

bool DflyPairBucket::source_wins(int kv,double expected) const {
    const auto& a=cell(kv,expected);
    return a.tick && step-a.seen_step<=max_age && a.tick>=a.quarantine &&
           !needs_sample(a.baseline,a.tick) && !needs_sample(a.source,a.tick) && a.distinct_controls()>0 &&
           std::abs(a.source.expected-a.baseline.expected)<=.15*double(kv+1) &&
           a.source.ms<(1-margin)*a.baseline.ms &&
           a.source.per_token()<(1-margin)*a.baseline.per_token();
}

DflyPairDecision DflyPairBucket::choose(const DflyCostConfig& c,int k,
                                        const std::array<double,kDflyPolicySlots+1>& expected,
                                        bool allow_probes,bool allow_source) {
    if(allow_probes)for(int w=0;w<=k;++w)note_context(w,expected[(std::size_t)w]);
    const auto decision=[&](int w,DflyPairSplit split,bool probe) {
        const auto ex=expected[(std::size_t)w];
        const auto& a=cell(w,ex);
        DflyPairDecision d{w,split,probe,0,a.baseline.per_token(),a.source.per_token(),ex};
        d.live_baseline_ms=a.live_baseline.ms;d.live_source_ms=a.live_source.ms;
        d.baseline_changes=a.baseline_shift.changes;d.source_changes=a.source_shift.changes;
        return d;
    };
    if(!baseline_cost.n_scale)return decision(k,DflyPairSplit::baseline,false);
    DflyPairDecision best;double score=-1;
    for(int w=0;w<=k;++w) {
        const double ex=expected[(std::size_t)w];
        const auto& control=cell(w,ex);
        const auto& live=width[(std::size_t)w].baseline;
        // Price exploitation using separately maintained live timings. The
        // source still needs controlled proof in this stratum before it may
        // participate, and measured live cost must not favor the baseline.
        const double base_ms=control.live_baseline.count && control.tick-control.live_baseline.last<=max_age?
            control.live_baseline.ms:
            live.count?live.ms:baseline_cost.estimate(c,w);
        const double source_ms=control.live_source.count && control.tick-control.live_source.last<=max_age?
            control.live_source.ms:control.source.ms;
        const bool fit=allow_source && source_wins(w,ex) && source_ms<base_ms;
        const double ms=fit?source_ms:base_ms;
        const double value=ex/ms;
        if(value>score) {
            score=value;best=decision(w,fit?DflyPairSplit::source_fit:DflyPairSplit::baseline,false);
        }
    }
    if(!allow_probes || step-last_probe<interval)return best;
    if(allow_source) {
        // Preserve the measured comparison of the strongest challenger
        // while its noisy live price is near the incumbent: otherwise a
        // marginally slower realization can strand it in the sparse
        // round-robin until the matched proof expires. Refresh at most
        // one pair in the same existing probe budget.
        int refresh_width=-1;uint64_t refresh_age=0;double refresh_score=0.;
        for(int w=0;w<=k;++w) {
            const double ex=expected[(std::size_t)w];
            const auto& a=cell(w,ex);
            if(!source_wins(w,ex) || a.tick<a.empty_probe_after)continue;
            const double measured=ex/a.source.ms;
            const double live=a.live_source.count?ex/a.live_source.ms:measured;
            if(std::max(measured,live)<score*(1.-margin))continue;
            const uint64_t age=std::max(a.tick-a.baseline.last,a.tick-a.source.last);
            if(age<max_age-4*interval)continue;
            if(refresh_width<0 || measured>refresh_score ||
               (measured==refresh_score && age>refresh_age)) {
                refresh_width=w;refresh_age=age;refresh_score=measured;
            }
        }
        if(refresh_width>=0) {
            const auto& a=cell(refresh_width,expected[(std::size_t)refresh_width]);
            auto refresh=decision(refresh_width,a.baseline.last<=a.source.last?
                                  DflyPairSplit::baseline:DflyPairSplit::source_fit,true);
            refresh.next_cursor=cursor;refresh.focus_arm=focus_arm;refresh.focus_turns=focus_turns;
            refresh.clean_probe=true;
            return refresh;
        }
    }
    if(!allow_source) {
        // Cold/explicit baseline-only path has no challenger evidence to
        // collect. Ordinary baseline samples suffice to price widths.
        bool calibrating=false;
        for(int w=0;w<=k;++w)if(needs_sample(width[(std::size_t)w].baseline,step))calibrating=true;
        if(!calibrating && step-last_probe<4*interval)return best;
        for(unsigned i=0;i<unsigned(k+1);++i) {
            const unsigned w=(cursor+i)%unsigned(k+1);
            const auto& st=width[w].baseline;
            if(int(w)==best.drafts || (!needs_sample(st,step) && step-st.last<4*interval))continue;
            auto trial=decision(int(w),DflyPairSplit::baseline,true);
            trial.next_cursor=(w+1)%unsigned(k+1);return trial;
        }
        return best;
    }
    bool calibrating=focus_turns>0 && focus_turns<focus_limit && cursor==focus_arm;
    for(int w=0;w<=k && !calibrating;++w)for(const auto& a:width[(std::size_t)w].evidence) {
        if(a.tick<2 || step-a.seen_step>max_age || a.tick<a.empty_probe_after)continue;
        if(a.baseline.count<min_samples || (a.tick>=a.quarantine && a.source.count<min_samples)) {
            calibrating=true;break;
        }
    }
    if(!calibrating && waiting_arm==~0u && step-last_probe<4*interval)return best;
    // Rotate only strata that have actually recurred recently. When a
    // matching context is absent, leave the budget untouched and wait for
    // it, rather than silently substituting a dissimilar control. The wait
    // deadline bounds rare/disappearing strata's effect on other arms.
    constexpr unsigned arms_per_width=2*kDflyPairConfidenceBands;
    const unsigned span=unsigned(k+1)*arms_per_width;
    const unsigned start=cursor;
    for(unsigned i=0;i<span;++i) {
        const unsigned candidate=(start+i)%span;
        const int w=int(candidate/arms_per_width);
        const unsigned bin=(candidate%arms_per_width)/2;
        const bool source=candidate%2!=0;
        const auto& a=width[(std::size_t)w].evidence[bin];
        if(a.tick<2 || step-a.seen_step>max_age || a.tick<a.empty_probe_after)continue;
        const auto& stat=source?a.source:a.baseline;
        if(source && (needs_sample(a.baseline,a.tick) || a.tick<a.quarantine))continue;
        const bool under=needs_sample(stat,a.tick);
        if(!under && a.tick-stat.last<4*interval)continue;
        if(bin!=band(w,expected[(std::size_t)w])) {
            if(waiting_arm!=candidate){waiting_arm=candidate;wait_since=step;}
            if(step-wait_since<4*interval){cursor=candidate;return best;}
            waiting_arm=~0u;focus_turns=0;cursor=(candidate+1)%span;
            continue;
        }
        waiting_arm=~0u;
        auto trial=decision(w,source?DflyPairSplit::source_fit:DflyPairSplit::baseline,true);
        trial.next_cursor=(candidate+1)%span;
        if(under) {
            const unsigned spent=focus_arm==candidate && focus_turns<focus_limit?focus_turns:0;
            trial.focus_arm=candidate;trial.focus_turns=spent+1;
            if(trial.focus_turns<focus_limit)trial.next_cursor=candidate;
        }
        return trial;
    }
    waiting_arm=~0u;
    return best;
}

void DflyPairBucket::observe(const DflyCostConfig& c,int kv,DflyPairSplit actual,bool distinct,
                             double elapsed,int emitted,double estimated_tokens,bool controlled,bool opportunity) {
    if(kv<0 || kv>kDflyPolicySlots || actual==DflyPairSplit::none ||
       !(elapsed>0.) || !std::isfinite(elapsed) || emitted<=0 || emitted>kv+1)return;
    if(!std::isfinite(estimated_tokens) || estimated_tokens<1. || estimated_tokens>kv+1)
        estimated_tokens=double(emitted);
    auto& a=note_context(kv,estimated_tokens);
    ++step;

    const bool source=actual==DflyPairSplit::source_fit;
    opportunity=opportunity || distinct;
    const auto observe_live=[&](DflyPairStats& live,uint64_t tick,unsigned history=16) {
        if(!live.count || tick-live.last>max_age)live={};
        live.observe(elapsed,emitted,estimated_tokens,tick,history);
    };
    const auto price_baseline=[&](const DflyPairStats* equivalent=nullptr) {
        auto& live=width[(std::size_t)kv].baseline;
        if(equivalent) {
            a.live_baseline=*equivalent;live=*equivalent;live.last=step;
            baseline_cost.observe(c,kv,equivalent->ms);
            baseline_cost.ema[(std::size_t)kv]=equivalent->ms;
        } else {
            const bool first=!live.count || step-live.last>max_age;
            observe_live(a.live_baseline,a.tick);observe_live(live,step);
            baseline_cost.observe(c,kv,elapsed);
            if(first)baseline_cost.ema[(std::size_t)kv]=elapsed;
        }
    };
    if(!opportunity) {
        // With no legal positive CPU allocation there was no control
        // alternative in this window. This must not teach either arm's
        // distinct-route comparison or erase an existing qualified policy.
        // Price the selected execution, and use the measured shared price
        // for the baseline too only after a persistent all-local phase.
        if(source)a.live_source.observe(elapsed,emitted,estimated_tokens,a.tick,max_age);
        observe_live(a.common,a.tick);
        if(a.common.count>=focus_limit)price_baseline(&a.common);
        else if(!source)price_baseline();
        if(controlled && a.empty_controls<focus_limit)++a.empty_controls;
        const bool newly_confirmed=!a.empty_confirmed &&
            (a.common.count>=focus_limit || a.empty_controls>=focus_limit);
        if(newly_confirmed)a.empty_confirmed=true;
        if(a.empty_confirmed) {
            // While ordinary executions keep confirming there is nothing
            // to compare, defer redundant control experiments. A rarely
            // executed width instead gets another chance after a bounded
            // number of matching opportunities.
            if((newly_confirmed || controlled) && a.empty_backoffs<4)++a.empty_backoffs;
            a.empty_probe_after=std::max(a.empty_probe_after,a.tick+(4*interval<<
                std::min(a.empty_backoffs? a.empty_backoffs-1:0u,3u)));
        }
        return;
    }
    // A real allocation opportunity makes the idle probe cooldown
    // obsolete immediately, even when the baseline ran this time.
    a.common={};a.empty_controls=a.empty_backoffs=0;a.empty_probe_after=0;a.empty_confirmed=false;
    if(!source) {
        const bool changed=a.baseline_shift.observe(elapsed,emitted);
        if(changed){a.baseline={};a.clear_source_proof();a.source_shift={};}
        price_baseline();
        if(controlled) {
            if(a.tick-a.baseline.last>max_age)a.baseline={};
            a.baseline.observe(elapsed,emitted,estimated_tokens,a.tick,32);
        }
        return;
    }
    a.live_source.observe(elapsed,emitted,estimated_tokens,a.tick,max_age);
    const auto observe_control=[&](bool different) {
        a.source_control(elapsed,emitted,estimated_tokens,different);
        // Recurring contexts retain price information across sparse visits,
        // but a fresh complete control cohort can override a statistically
        // incompatible old price after a genuine supplier-cost shift.
        if(a.source.count==min_samples && a.distinct_controls()>0 &&
           (a.live_source.clearly_slower_than(a.source) ||
            a.source.clearly_slower_than(a.live_source)))
            a.live_source=a.source;
    };
    a.note_route(distinct);
    if(!distinct) {
        // A feasible identical outcome is part of the actual policy price,
        // not evidence that the suppliers have ceased to differ elsewhere.
        // Retire only after the recent route history contains no difference
        // AND current matched comparison no longer demonstrates a gain.
        observe_live(a.equivalent,a.tick);
        if(controlled) {
            if(a.tick-a.source.last>max_age)a.clear_source_proof();
            observe_control(false);
        }
        if(a.route_samples==32 && !a.distinct_routes && a.equivalent.count>=min_samples &&
           !source_wins(kv,estimated_tokens)) {
            price_baseline(&a.equivalent);
            a.live_source=a.equivalent;
            a.equivalent={};a.route_samples=0;a.clear_source_proof();a.baseline={};
            a.source_shift={};a.baseline_shift={};
            a.quarantine=std::max(a.quarantine,a.tick+(4*interval<<std::min(a.no_ops,3u)));
            if(a.no_ops<4)++a.no_ops;
        }
        return;
    }
    a.equivalent={};a.no_ops=0;
    const bool known_baseline=!needs_sample(a.baseline,a.tick);
    const bool changed=a.source_shift.observe(elapsed,emitted);
    if(a.tick-a.source.last>max_age || changed)a.clear_source_proof();
    if(changed){a.live_source={};observe_live(a.live_source,a.tick,max_age);}
    if(controlled)observe_control(true);
    if(controlled && known_baseline && a.source.clearly_slower_than(a.baseline)) {
        a.quarantine=a.tick+(4*interval<<std::min(a.rejections,3u));
        if(a.rejections<4)++a.rejections;
        a.clear_source_proof();
    }
}

bool dfly_gate_config_parse(const std::string& spec, DflyGateConfig& c, std::string& err) {
    DflyGateConfig t = c;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) { err = "'" + item + "' is not key=value"; return false; }
        const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
        if (key == "a" || key == "b") {
            std::array<double, kDflyPolicySlots>& dst = key == "a" ? t.a : t.b;
            std::stringstream vs(val);
            std::string one;
            int i = 0;
            while (std::getline(vs, one, '/')) {
                double v = 0.0;
                if (i >= kDflyPolicySlots || !parse_number(one, v) || std::fabs(v) > 100.0) {
                    err = "'" + item + "': up to " + std::to_string(kDflyPolicySlots) + " numbers, '/' between";
                    return false;
                }
                dst[(std::size_t) i++] = v;
            }
            if (i == 0) { err = "'" + item + "': no value"; return false; }
            for (; i < kDflyPolicySlots; ++i) dst[(std::size_t) i] = dst[(std::size_t) i - 1];   // last one repeats
            continue;
        }
        double v = 0.0;
        if (!parse_number(val, v)) { err = "'" + item + "': not a number"; return false; }
        if (key == "eta") {
            if (v < 0.0 || v > 1.0) { err = "eta must be in [0, 1]"; return false; }
            t.eta = v;
        } else if (key == "bias_limit") {
            if (v < 0.0 || v > 20.0) { err = "bias_limit must be in [0, 20]"; return false; }
            t.bias_limit = v;
        } else if (key == "rate_decay") {
            if (v <= 0.0 || v > 1.0) { err = "rate_decay must be in (0, 1]"; return false; }
            t.rate_decay = v;
        } else if (key == "alpha" || key == "alpha_up") {
            if (v <= 0.0 || v > 1.0) { err = key + " must be in (0, 1]"; return false; }
            (key == "alpha" ? t.costs.cost_alpha : t.costs.cost_alpha_up) = v;
        } else {
            err = "unknown key '" + key + "' (a, b, eta, bias_limit, rate_decay, alpha, alpha_up)";
            return false;
        }
    }
    c = t;
    return true;
}

DflyExploreCap::DflyExploreCap(int maximum)
    : maximum_(std::clamp(maximum,0,kDflyPolicySlots)), cap_(std::min(maximum_,3)) {}

void DflyExploreCap::observe(int kv, int m, int r, double round_ms, bool comparable) {
    if(!comparable || maximum_<=3 || kv<0 || kv>cap_ || m<1 || r<0 || r>kv ||
       !(round_ms>0.0) || !std::isfinite(round_ms))return;
    if(cooldown_)--cooldown_;
    const double observed=m/round_ms;
    auto& count=n_[(std::size_t)kv];
    auto& rate=rate_[(std::size_t)kv];
    rate=count++?0.875*rate+0.125*observed:observed;
    double lower=0;
    for(int j=0;j<cap_;++j)
        if(n_[(std::size_t)j]>=4)lower=std::max(lower,rate_[(std::size_t)j]);
    ++age_;
    bool strong=false;
    if(kv==cap_) {
        // Compare measured useful outputs per total time, not the H20 prior.
        // At K=3 allow 2/3 hits; wider tiers require at least 75% acceptance.
        strong=4*r>=(cap_==3?8:3*cap_) && lower>0.0 && observed>=0.95*lower;
        const bool poor=2*r<cap_ || (lower>0.0 && observed<0.80*lower);
        if(strong){++good_;bad_=0;age_=0;}
        else {good_=0;if(poor)++bad_;else bad_=0;}
    }
    if(cap_==3 && age_>=64)good_=bad_=age_=0;
    if(cap_>3 && (bad_>=2 || age_>=64)) {
        --cap_;++retreats_;good_=bad_=age_=0;cooldown_=64;
    } else if(strong && !cooldown_ && cap_<maximum_ && good_>=8) {
        ++cap_;++increases_;good_=bad_=age_=0;
    }
}

void DflyExploreCap::observe_pair(int kv,int m,int r,double round_ms,bool comparable,
                                  const DflyPairDecision& requested,const DflyTimingSample& actual) {
    if(!comparable || !actual.comparable() || requested.drafts!=kv || kv<0 || kv>cap_ ||
       m<1 || m>kv+1 || r<0 || r>kv || !(round_ms>0.0) || !std::isfinite(round_ms) ||
       actual.pair_split!=requested.split || actual.pair_split==DflyPairSplit::none)return;
    // A real baseline measurement is still a valid narrower-width
    // comparator when the gate sampled it explicitly. An experimental
    // distinct source fit cannot justify widening or force retreat.
    if(requested.probe && actual.pair_split==DflyPairSplit::source_fit && actual.pair_distinct)return;
    regime(4u*unsigned(actual.execution)+unsigned(actual.supply));
    observe(kv,m,r,round_ms,true);
}

DflyConfidenceGate::DflyConfidenceGate(const DflyGateConfig& c,DflyWindowCosts* verify_costs,bool explore,
                                       DflyAdaptiveCosts* joint_costs,DflyPairTable* pairs,bool pair_trials)
    : c_(c),costs_(verify_costs),joint_(joint_costs),pairs_(pairs),pair_trials_(pair_trials),explore_(explore) {}

double DflyConfidenceGate::p(int slot, float conf) const {
    const double x = std::clamp((double) conf, 1e-6, 1.0 - 1e-6);
    const double z = c_.a[(std::size_t) slot] * std::log(x / (1.0 - x)) + c_.b[(std::size_t) slot] + bias_;
    return 1.0 / (1.0 + std::exp(-z));
}

double DflyConfidenceGate::rate() const { return ms_ > 0.0 ? tok_ / ms_ : 0.0; }

int DflyConfidenceGate::choose(const float* conf, int k, bool comparable) {
    probed_=false;
    k = std::clamp(k, 0, kDflyPolicySlots);
    proposed_=k;
    if(pairs_) {
        pair_decision_={k};
        std::array<double,kDflyPolicySlots+1> expected{};
        double survival=1.;
        expected[0]=1.;
        for(int j=1;j<=k;++j) {
            survival*=p(j-1,conf[j-1]);
            expected[(std::size_t)j]=expected[(std::size_t)j-1]+survival;
        }
        pair_decision_.expected=expected[(std::size_t)k];
        if(auto* bucket=pairs_->find(last_execution_,position_,k)) {
            pair_decision_=bucket->choose(c_.costs,k,expected,comparable,
                comparable && pair_trials_ && last_execution_.supply==DflySupply::l2_warm);
            // Charge the bounded experiment when selected, even if capture
            // warmup or cancellation keeps it from becoming a timing sample.
            if(pair_decision_.probe)bucket->spend_probe(pair_decision_);
        }
        probed_=pair_decision_.probe;
        if(probed_)++probes_;
        return pair_decision_.drafts;
    }
    const double lambda = rate();
    if (explore_ && comparable && k>0) ++comparable_steps_;
    if (k == 0 || !(lambda > 0.0)) return k;   // the request's first round verifies everything: it sets lambda
    const DflyWindowCosts* costs=joint_?joint_->find(last_execution_,position_,k):&total_;
    if (explore_ && (!costs || costs->n_scale==0))return k;
    const auto cost = [&](int kv) {
        if (explore_) return costs->estimate(c_.costs,kv);
        return costs_ != nullptr ? costs_->estimate(c_.costs, kv) : c_.costs.cost_ratio[(std::size_t) kv];
    };
    int best = 0;
    double tau = 1.0, s = 1.0;
    double best_value = explore_ ? tau / cost(0) : tau - lambda * cost(0);
    for (int j = 1; j <= k; ++j) {
        s *= p(j - 1, conf[j - 1]);
        tau += s;
        const double v = explore_ ? tau / cost(j) : tau - lambda * cost(j);
        if (v > best_value) { best = j; best_value = v; }
    }
    // A mostly unused width must eventually be measured, even when the initial
    // prior never selects it. At most one experiment per 16 comparable rounds
    // during calibration; once all widths have two observations, retry a stale
    // alternative at most once per 64 rounds. Do not spend the final short
    // window or an indexer transition on a sample of a different regime.
    constexpr unsigned warm_interval=16, refresh_interval=64;
    auto* bucket=joint_?joint_->probes_for(last_execution_,position_,k):nullptr;
    const uint64_t steps=bucket && explore_ && comparable?++bucket->step:comparable_steps_;
    if (explore_ && comparable && (!joint_ || bucket) && steps % warm_interval == 0) {
        const auto count=[&](int w){return bucket?uint64_t(costs->n[(std::size_t)w]):uint64_t(samples_[(std::size_t)w]);};
        const auto age=[&](int w){return bucket?bucket->last[(std::size_t)w]:uint64_t(last_sample_[(std::size_t)w]);};
        int probe=-1;
        for(int j=0;j<=k;++j) {
            if(j==best)continue;
            const bool under=count(j)<2;
            if(!under && (steps%refresh_interval!=0 ||
                         steps-age(j)<refresh_interval)) continue;
            if(probe<0 || count(j)<count(probe) ||
               (count(j)==count(probe) && age(j)<age(probe)))probe=j;
        }
        if(probe>=0) {probed_=true;++probes_;return probe;}
    }
    return best;
}

void DflyConfidenceGate::observe(const float* conf, int kv, int m, int r, double rest_ms, double round_ms,
                                 bool comparable,const DflyTimingSample* execution) {
    const int compared = std::min(kv, m);   // slot i was compared iff row i was picked
    for (int i = 0; i < compared; ++i) {
        const double y = i < r ? 1.0 : 0.0;
        bias_ = std::clamp(bias_ + c_.eta * (y - p(i, conf[i])), -c_.bias_limit, c_.bias_limit);
    }
    tok_ = c_.rate_decay * tok_ + (double) m;
    ms_ = c_.rate_decay * ms_ + round_ms;
    if (explore_) {
        // Confidence remains request-local even when timing is ineligible.
        // A graph fallback must not keep selecting from stale replay costs.
        if((joint_ || pairs_) && execution) {
            if(execution->steady() || execution->execution==DflyExec::retry) {
                last_execution_=*execution;
                if(execution->execution==DflyExec::retry)last_execution_.execution=DflyExec::eager;
            } else if(last_execution_.steady()) {
                last_execution_.supply=execution->supply;
            }
        }
        if(pairs_) {
            if(!comparable || !execution ||
               kv<0 || kv>proposed_ || kv!=pair_decision_.drafts ||
               !std::isfinite(round_ms) || !(round_ms>0.0) || m<=0 || m>kv+1)return;
            if(execution->comparable() && execution->pair_split==pair_decision_.split)
                if(auto* bucket=pairs_->find(*execution,position_,proposed_)) {
                    bucket->observe(c_.costs,kv,execution->pair_split,execution->pair_distinct,round_ms,m,
                                    pair_decision_.expected,pair_decision_.probe,execution->pair_opportunity);
                    if(execution->pair_split!=DflyPairSplit::none)++samples_[(std::size_t)kv];
                }
            return;
        }
        if (comparable && (!joint_ || (execution && execution->comparable() && proposed_>=1 && kv<=proposed_)) && kv>=0 && kv<=kDflyPolicySlots && round_ms>0.0 && std::isfinite(round_ms)) {
            const auto idx=(std::size_t)kv;
            // Directly seed a freshly measured width rather than inheriting the
            // H20 prior after the first real measurement. Further measurements
            // still use the same outlier-resistant asymmetric EMA.
            if(joint_)joint_->observe(c_.costs,*execution,position_,proposed_,kv,round_ms);
            else {
                total_.observe(c_.costs,kv,round_ms);
                if(samples_[idx]==0)total_.ema[idx]=round_ms;
            }
            ++samples_[idx];
            last_sample_[idx]=comparable_steps_;
        }
    } else if (costs_ != nullptr) {
        costs_->observe(c_.costs, kv, rest_ms);
    }
}

}  // namespace strata::hy4_flash
