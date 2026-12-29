// tests/hy4flash_gguf/dfly_policy_test.cpp - the confidence-gated Dfly window, host only (no device, no model).
#include "strata/hy4flash_gguf/dfly_policy.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/window_cpu_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace strata::hy4_flash;

    // Exact route policy used by eager resident startup and the warm
    // target check that precedes the first sample/emit.
    check(!dfly_deferred_path_error(false,false,true,false),"default-off no-window remains legal");
    check(dfly_deferred_path_error(true,false,true,true)!=nullptr,"partial no-window rejected");
    check(dfly_deferred_path_error(true,false,false,false)!=nullptr,"partial unavailable window rejected");
    check(!dfly_deferred_path_error(true,false,false,true),"partial window allowed");
    check(!dfly_deferred_path_error(true,true,true,false),"known-full tier has nothing to promote");

    {
        const OffloadCounters before{100,5,20,7,2,32,12};
        const OffloadCounters verify{180,9,23,11,3,48,16};
        const OffloadCounters replay{205,10,23,11,3,48,16}; // final accepted promotion DMA
        OffloadCounters request{};
        accumulate_offload(request,offload_since(before,verify));
        accumulate_offload(request,offload_since(verify,replay));
        check(request.expert_bytes==105 && request.transfers==5 && request.hits==3 && request.misses==4 &&
              request.window_layers==1 && request.window_entries==16 && request.window_unique==4,
              "final replay transfer counted once without adding fictitious route entries");
    }

    // --draft-window's names.
    {
        DflyWindow w = DflyWindow::fixed;
        check(dfly_window_parse("confidence", w) && w == DflyWindow::confidence, "confidence parses");
        check(dfly_window_parse("fixed", w) && w == DflyWindow::fixed, "fixed parses");
        check(!dfly_window_parse("history", w) && w == DflyWindow::fixed, "an unknown window is refused");
        check(std::string(dfly_window_name(DflyWindow::confidence)) == "confidence", "names round-trip");
    }

    // The cost estimate. A cost outlier (a round that captured a graph) moves it by at most alpha_up * (hi - 1).
    {
        DflyCostConfig c;
        DflyWindowCosts costs;
        for (int i = 0; i < 20; ++i) costs.observe(c, 3, 34.0);
        const double before = costs.estimate(c, 3);
        costs.observe(c, 3, 340.0);
        const double after = costs.estimate(c, 3);
        check(std::fabs(before - 34.0) < 1e-6, "a steady cost is its own estimate");
        check(after <= before * (1.0 + c.cost_alpha_up * (c.cost_clamp_hi - 1.0)) + 1e-9, "an outlier is clamped");
        // A width never run is priced from the ratio and the scale of the ones that were.
        const double k1 = costs.estimate(c, 1);
        check(k1 > 0.6 * 34.0 && k1 < 34.0, "an unmeasured width follows the measured scale");
        // Slow first samples do not price a width out: the H20 kv = 1 sequence that stuck near 27 ms with one
        // weight (its steady rounds are 22.5-23 ms) ends near the steady cost.
        DflyWindowCosts s;
        for (int i = 0; i < 10; ++i) s.observe(c, 3, 31.5);
        const double seq[] = {24.9, 24.2, 39.0, 24.9, 24.3, 23.8, 30.5, 24.9, 31.3, 22.8, 22.9, 23.1, 22.7};
        for (double v : seq) s.observe(c, 1, v);
        check(s.estimate(c, 1) < 24.0, "early slow samples do not keep a width priced high");
        // ... while a cost that really rises is followed, if slowly.
        DflyWindowCosts r;
        for (int i = 0; i < 10; ++i) r.observe(c, 2, 28.0);
        for (int i = 0; i < 100; ++i) r.observe(c, 2, 33.0);
        check(r.estimate(c, 2) > 32.5, "a lasting rise is followed");
    }

    // The gate. Verify costs of the H20 model by kv (the rest of the round after the proposal).
    {
        DflyGateConfig c;
        c.eta = 0.0;
        DflyWindowCosts vc;
        DflyConfidenceGate g(c, &vc);
        const float sure[3] = {0.999f, 0.999f, 0.999f}, unsure[3] = {0.05f, 0.05f, 0.05f};
        const float mixed[3] = {0.999f, 0.05f, 0.999f};
        check(g.choose(unsure, 3) == 3, "the first round verifies everything (no rate yet)");
        const double rest[4] = {16.4, 22.8, 26.8, 31.8};
        for (int i = 0; i < 10; ++i) g.observe(sure, 3, 4, 3, rest[3], rest[3] + 3.2);   // 4 tokens a 35 ms round
        check(g.rate() > 0.1 && g.rate() < 0.12, "lambda is the request's tokens per ms");
        for (int kv = 0; kv < 3; ++kv) vc.observe(c.costs, kv, rest[kv]);
        check(g.choose(sure, 3) == 3, "sure drafts: verify all");
        check(g.choose(unsure, 3) == 0, "unsure drafts: verify none");
        check(g.choose(mixed, 3) == 1, "a doubtful second draft cuts the verify there, whatever follows");
        check(g.choose(sure, 2) <= 2 && g.choose(sure, 0) == 0, "never past the drafts");
        check(g.p(0, 0.2f) < g.p(0, 0.5f) && g.p(0, 0.5f) < g.p(0, 0.9f), "p rises with the confidence");
        // A slower request (lambda lower) verifies more of the same doubtful drafts, never less.
        DflyConfidenceGate slow(c, &vc);
        for (int i = 0; i < 10; ++i) slow.observe(sure, 3, 1, 0, rest[3], rest[3] + 3.2);   // 1 token a round
        const float half[3] = {0.6f, 0.6f, 0.6f};
        check(slow.choose(half, 3) >= g.choose(half, 3), "a lower rate makes a draft worth its rows sooner");
    }

    // The per-request bias: learned from the compared slots only.
    {
        DflyGateConfig c;
        c.eta = 0.1;
        DflyConfidenceGate g(c, nullptr);
        const float conf[3] = {0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 20; ++i) g.observe(conf, 3, 1, 0, 30.0, 33.0);   // slot 1 always misses
        check(g.bias() < -0.5, "misses at high confidence lower the bias");
        check(g.bias() >= -c.bias_limit, "the bias stays inside its limit");
        DflyConfidenceGate h(c, nullptr);
        h.observe(conf, 3, 2, 1, 30.0, 33.0);   // slot 1 hit, slot 2 miss (the correction), slot 3 never compared
        DflyConfidenceGate h2(c, nullptr);
        h2.observe(conf, 2, 2, 1, 30.0, 33.0);   // the same round with the verify cut after slot 2
        check(h.bias() == h2.bias(), "a slot after the first mismatch labels nothing");
        DflyConfidenceGate one(c, nullptr);
        one.observe(conf, 3, 2, 1, 30.0, 33.0);
        one.observe(conf, 0, 1, 0, 16.0, 19.0);   // kv = 0: no slot compared, the bias does not move
        check(h.bias() == one.bias(), "a round that verified no draft labels nothing");
        DflyConfidenceGate stop(c, nullptr);
        stop.observe(conf, 3, 1, 1, 30.0, 33.0);   // slot 1 matched and was a stop token: the round ended there
        DflyConfidenceGate hit(c, nullptr);
        hit.observe(conf, 1, 2, 1, 22.0, 25.0);    // slot 1 matched, the bonus row followed
        check(stop.bias() == hit.bias() && stop.bias() > 0.0, "a stop after a match labels only that slot");
    }

    // Per-request exploration cannot leave a profitable width on the H20
    // prior forever. Measurements include proposal and promotion/rewind.
    {
        DflyGateConfig c;
        c.eta=0.0;
        const float strong[3]={0.999f,0.999f,0.999f};
        DflyWindowCosts legacy;
        DflyConfidenceGate explore(c,&legacy,true);
        const double total[4]={14.0,12.0,8.0,30.0};
        unsigned probes=0, measured[4]={};
        for(int i=1;i<=320;++i) {
            const int kv=explore.choose(strong,3);
            if(explore.probed()) {
                ++probes;
                check(i%16==0,"exploration is rate-limited to one per 16 eligible rounds");
            }
            ++measured[kv];
            explore.observe(strong,kv,kv+1,kv,total[kv]-2.0,total[kv]);
        }
        check(measured[2]>180,"the measured faster width wins after exploration");
        check(explore.samples(0)>0 && explore.samples(1)>0 && explore.samples(2)>0 && explore.samples(3)>0,
              "unselected legal widths are eventually measured");
        check(probes>0 && probes<=20 && explore.probes()==probes,"bounded probe count");
        check(legacy.n_scale==0,"experiments do not contaminate the legacy process-wide fit");
        const auto n=explore.samples(1);
        for(int i=0;i<32;++i) {
            const int kv=explore.choose(strong,1,false);
            check(!explore.probed() && kv<=1,"boundary window is not a probe");
            explore.observe(strong,kv,kv+1,kv,1.0,2.0,false);
        }
        check(explore.samples(1)==n,"boundary samples do not teach comparable timings");
    }

    // The offloaded confidence experiment starts at historical K=3;
    // sustained measured speed/acceptance can reach 5 and 7, but bad drafts
    // and stale ceilings retreat, followed by a cooldown.
    {
        DflyExploreCap cap(7);
        check(cap.cap()==3,"explicit max 7 does not imply a high initial width");
        for(int i=0;i<20;++i)cap.observe(3,4,3,20,true);
        check(cap.cap()==3,"need real lower-width comparison before widening");
        for(int i=0;i<4;++i)cap.observe(1,2,1,20,true);
        for(int i=0;i<7;++i)cap.observe(3,4,3,20,true);
        check(cap.cap()==3,"seven excellent rounds do not widen");
        cap.observe(3,4,3,20,false);
        check(cap.cap()==3,"boundary cannot widen");
        cap.observe(3,4,3,20,true);
        check(cap.cap()==4,"eight comparable successful rounds widen by one");
        for(int k=4;k<=6;++k) {
            for(int i=0;i<8;++i)cap.observe(k,k+1,k,20,true);
            check(cap.cap()==k+1,"sustained speed through next width");
        }
        check(cap.cap()==7 && cap.increases()==4,"requested cap reached via bounded steps");
        cap.observe(7,1,0,20,true);
        cap.observe(7,1,0,20,true);
        check(cap.cap()==6 && cap.retreats()==1,"poor high-width acceptance retreats");
        for(int i=0;i<32;++i)cap.observe(6,7,6,20,true);
        check(cap.cap()==6,"cooldown blocks immediate rebound");
        for(int i=0;i<64;++i)cap.observe(0,1,0,5,true);
        check(cap.cap()==5,"stale wide cap retreats even when the gate verifies only the anchor");

        DflyGateConfig cfg;
        cfg.eta=0.0;
        DflyConfidenceGate gate(cfg,nullptr,true);
        DflyExploreCap combined(5);
        const float strong[5]={.999f,.999f,.999f,.999f,.999f};
        int largest=0;
        for(int i=0;i<2048;++i) {
            const int kv=gate.choose(strong,combined.cap());
            largest=std::max(largest,kv);
            double ms=10.0+kv*2;
            gate.observe(strong,kv,kv+1,kv,ms-1,ms);
            combined.observe(kv,kv+1,kv,ms,true);
        }
        check(largest==5 && combined.cap()==5,"actual gate and cap explore through requested K=5");

        DflyExploreCap slow(5);
        for(int i=0;i<4;++i)slow.observe(1,2,1,5,true);
        for(int i=0;i<128;++i)slow.observe(3,4,3,100,true);
        check(slow.cap()==3,"acceptance alone cannot justify a slow wide cap");
        DflyExploreCap unchanged(3);
        for(int i=0;i<128;++i)unchanged.observe(3,4,3,20,true);
        check(unchanged.cap()==3 && unchanged.increases()==0 && unchanged.retreats()==0,"K=3 unchanged");
    }
    {
        DflyRoundAccounting a;
        a.finish(DflyRoundOutcome::incomplete,7);
        a.finish(DflyRoundOutcome::cancelled,3);
        a.finish(DflyRoundOutcome::complete,11);
        a.emit(true);a.emit(false);
        check(a.rounds==3 && a.incomplete==1 && a.cancelled==1 && a.completed==1 &&
              a.total_round_ms==21 && a.emitted_calls==2 && a.emit_continue==1,
              "round totals classify cancellation and failed rounds; callback return is continuation");
    }

    // One unique CPU job can consume several row caps; cold-first only
    // changes job choice, never the number of arithmetic contributions.
    {
        const std::array<WindowCpuCandidate,4> incoming{{
            {7,1u,20,1},{5,2u,20,1},{3,3u,1,2},{1,2u,1,1}}};
        const int cap[2]={1,1};
        std::array<int,5> rows{};
        auto p=incoming;
        int n=window_cpu_fitting_prefix(p,4,4,cap,false,rows);
        check(n==2 && p[0].owner==7 && p[1].owner==5 && rows[n]==2,
              "old reverse ordering with per-row cap");
        p=incoming;
        n=window_cpu_fitting_prefix(p,4,4,cap,true,rows);
        check(n==1 && p[0].owner==3 && rows[n]==2,
              "cold-first uses stable ties; a multirow expert consumes both caps");
        p=incoming;
        n=window_cpu_fitting_prefix(p,4,0,cap,true,rows);
        check(n==0 && rows[0]==0,"no possible admission when capacity must stay free");

        WindowWidthFit fit;
        // Pure synthetic timings: one CPU row is cheaper than two; the
        // alternative with only a second *unique* expert would be wrong.
        for(int i=0;i<128;++i) {
            const int nr=i%4, ng=(i/4)%4;
            fit.observe(nr,ng,nr?0.2+nr*0.8:0.0,ng*0.6);
        }
        fit.publish();
        const std::array<int,4> cheaper{0,1,3,5};
        const int selected=fit.choose(4,3,0,cheaper);
        check(fit.cost.ready() && selected==1,"fit prices CPU entries versus distinct DMA jobs");
        for(int i=0;i<255;++i) {
            const auto v=fit.choose(4,3,0,cheaper);
            check(v>=0 && v<=3,"split/probe stays within the feasible prefix");
        }
        check(fit.probes==4,"one bounded split exploration per 64 eligible layers");
    }

    // Two different transfer routes must not have the same price, even
    // when they submit the same number of experts to fixed GPU slots.
    {
        WindowWidthFit fit;
        fit.supplier.ready=true;
        fit.supplier.cpu.c=0.2;
        fit.supplier.coeff[1]=0.1;
        fit.supplier.coeff[2]=0.015;
        fit.supplier.coeff[3]=0.01;
        fit.supplier.fill_rate=0.5;
        auto& m=fit.supplier;
        const auto host=WindowSupplierWork::predict(4,0,0,5,5);
        const auto device=WindowSupplierWork::predict(0,4,0,5,5);
        const auto with_fill=WindowSupplierWork::predict(0,4,1,5,5);
        check(m.latency(0,host)>m.latency(0,with_fill) && m.latency(0,with_fill)>m.latency(0,device),
              "L2 reads and admission writes are distinct from PCIe");
        const std::array<int,4> rows{0,1,2,3};
        const int chosen=fit.choose_supplier(4,3,1,0,rows,5,5,true,0);
        check(chosen>=0 && chosen<=1 && fit.probes==0,"leave the three L2 hits on-device");
        check(fit.choose_supplier(4,3,1,0,rows,5,5,true,2)==1-chosen && fit.probes==1,
              "only the designated neighboring split is probed");
        WindowSupplierFit observed;
        for(int i=1;i<257;++i) {
            const int h=i%5,l=(i/5)%5,f=(i/25)%2,rows=i%6;
            const auto w=WindowSupplierWork::predict(h,l,f,5,6);
            const double wall=.08+.15*w.h2d_mib+.02*w.d2d_mib+.01*w.submits;
            observed.observe(rows,w,f,h+l,.1+.2*rows+.004*w.h2d_mib,wall,
                             .1*rows,std::max(0.,wall-.04));
        }
        check(!observed.ready,"measured fit not published mid-window");
        observed.publish();
        check(observed.ready && observed.latency(0,host)>observed.latency(0,device),
              "actual measurements learn separate transfer costs");
    }

    // Critical-path oracle: CPU starts before supplier waits, then the
    // merge waits only for the remaining CPU work. The old fit subtracted
    // seven milliseconds of supplier wait twice and chose the wrong split.
    {
        WindowWidthFit f;
        auto& m=f.supplier;
        m.ready=true;
        m.cpu.c=10.;
        m.coeff[1]=1.;
        WindowSupplierWork chosen=WindowSupplierWork::predict(7,0,0,1,1);
        m.observe(1,chosen,0,7,10.,7.,3.,7.);
        check(m.cpu_slack_samples==1 && m.cpu_slack==0. &&
              m.latency(1,chosen)==10.,"7ms supplier plus 3ms final CPU wait is 10ms");
        const std::array<int,2> rows{0,1};
        check(f.choose_supplier(8,0,1,1,rows,1,1,false,0)==0,
              "8ms GPU-only path beats actual 10ms mixed path");
        m.observe(1,chosen,0,7,4.,7.,0.,7.);
        check(m.cpu_slack_samples==1 && m.cpu_slack==0. &&
              m.early_cpu_samples==1,"early-arrival lower bound does not overwrite measured late overlap");
        // Natural compute overlap and host dispatch delay (signed headroom).
        WindowSupplierFit overlap;
        overlap.cpu.c=13.;overlap.coeff[1]=1.;
        overlap.observe(1,chosen,0,7,13.,7.,2.,7.);
        check(overlap.cpu_slack==4. && overlap.latency(1,chosen)==9.,
              "intrinsic GPU compute overlaps CPU, remaining waits add to nine");
        WindowSupplierFit host_delay;
        host_delay.cpu.c=2.;host_delay.coeff[1]=1.;
        host_delay.observe(1,chosen,0,7,2.,7.,6.,7.);
        check(host_delay.cpu_slack==-11. && host_delay.latency(1,chosen)==13.,
              "uncovered CPU dispatch delay is not clipped away");
        WindowSupplierFit no_clock;
        no_clock.cpu.c=10.;no_clock.coeff[1]=1.;
        no_clock.observe(1,chosen,0,7,10.,7.,64000.,100000.,false);
        check(no_clock.copy_slack_samples==0 && no_clock.cpu_slack_samples==0 &&
              no_clock.latency(1,chosen)==10.,"invalid clock excludes wait training and uses service model");
    }

    // One scheduled target, rotating over sparse materialized router
    // layers per width/replay, even if a layer happens to have no misses.
    {
        const std::vector<int> layers{1,4,8,11};
        std::array<std::array<WindowProbeRotation,9>,2> rotation{};
        for(int i=0;i<12;++i) {
            auto& replay=rotation[1][3];
            check(replay.target(layers)==layers[i%4],"new probe targets the next materialized layer");
            // failed attempt/replay retry cannot advance the target
            check(replay.target(layers)==layers[i%4],"selection alone cannot advance rotation");
            replay.commit(layers.size());
        }
        check(rotation[0][3].target(layers)==1 && rotation[1][2].target(layers)==1,
              "independent cursors for widths and execution classes");
        const std::vector<int> none;
        check(rotation[1][2].target(none)==-1,"empty router set has no probe");
        for(int i=0;i<4;++i) {
            // each target is unique even if no legal CPU neighbor exists
            auto& r=rotation[0][3];
            check(r.target(layers)==layers[i],"ineligible selected layer also consumes its committed turn");
            r.commit(layers.size());
        }
    }

    // Actual supplier cadence lives with the native residency, not a chat.
    // Outer probes use exclusive rounds; failed/zero-row rollbacks do not
    // advance either cadence or the selected layer's rotation.
    for(int turns:{6,23}) {
        WindowSupplierProbes<9> probes;
        auto& state=probes.get(true,int(DflySupply::l2_warm),false,3);
        std::vector<int> layers(41);
        for(int i=0;i<41;++i)layers[i]=i;
        int hits[41]{},attempts=0,eligible=0;
        for(int chat=0;chat<100;++chat)for(int t=0;t<turns;++t) {
            const bool outer=((chat*turns+t)%16)==0;
            const bool comparable=!(t==0 && chat%4==0);
            if(outer || !comparable)continue;
            const int target=state.target(layers);
            if((t+chat)%29==0) {
                const auto before=state.cadence.committed;
                check(state.target(layers)==target && state.cadence.committed==before,
                      "cancelled supplier selection changes no committed state");
                continue;
            }
            ++eligible;
            if(target>=0){++attempts;++hits[target];}
            state.commit(layers.size(),target>=0);
        }
        check(attempts==eligible/int(WindowSupplierCadence::interval),"bounded probes on persistent committed cadence");
        check(std::all_of(std::begin(hits),std::end(hits),[](int n){return n>0;}),"short requests still reach all 41 router layers");
        WindowSupplierProbes<9> fresh;
        check(fresh.get(true,int(DflySupply::l2_warm),false,3).target(layers)<0,"new native regime starts at cold cadence");
    }

    // Alternating actual widths and alternating source/deferred regimes
    // must not alias either the 1/8 cadence or the layer cursor.
    {
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);
        for(int i=0;i<41;++i)layers[i]=i;
        int visits[2][2][41]{},attempts=0;
        for(int i=0;i<3200;++i) {
            const int width=i%2,regime=(i/2)%2;
            auto& state=probes.get(true,int(DflySupply::l2_cold)+regime,regime!=0,width+2);
            const int target=state.target(layers);
            if(target>=0){++attempts;++visits[width][regime][target];}
            state.commit(layers.size(),target>=0);
        }
        check(attempts==400,"periodic width/source combination obeys total 1/8 bound");
        for(auto& width:visits)for(auto& regime:width)
            check(std::all_of(std::begin(regime),std::end(regime),[](int n){return n>0;}),"all widths/regimes cover all router layers");
        check(probes.get(false,int(DflySupply::l2_warm),true,3).target(layers)<0,"eager class independent of replay");
    }

    // Real outer confidence gate, not a hand-selected width sequence. The
    // gate's rare exploration rounds cannot spend supplier turns, even
    // while two steady verify widths alternate for thousands of rounds.
    {
        DflyAdaptiveCosts joint;DflyGateConfig cfg;cfg.eta=0;DflyWindowCosts prior;
        DflyTimingSample reg{DflyExec::replay,DflySupply::l2_warm};
        const double cost[4]={10,12,16,30};
        for(int kv=0;kv<=3;++kv)for(int t=0;t<3;++t)joint.observe(cfg.costs,reg,100,3,kv,cost[kv]);
        DflyConfidenceGate gate(cfg,&prior,true,&joint);
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        int eligible[4]{},sup[4]{},outer[4]{},visits[4][41]{},el=0;
        for(int r=0;r<3200;++r) {
            float conf[3]={.99999f,el%2?.99999f:.00001f,.00001f};
            gate.position(100+r);int kv=gate.choose(conf,3,true);const bool width_probe=gate.probed();
            auto sample=reg;
            if(!width_probe) {
                ++eligible[kv];++el;
                auto& state=probes.get(true,int(reg.supply),false,kv+1);
                const int target=state.target(layers);
                sample.split_probe=target>=0;
                if(sample.split_probe){++sup[kv];++visits[kv][target];}
                state.commit(layers.size(),sample.split_probe);
            } else ++outer[kv];
            gate.observe(conf,kv,kv+1,kv,cost[kv],cost[kv],true,&sample);
        }
        check(eligible[1]>1000 && eligible[2]>1000 && outer[0]>0 && outer[3]>0,"real gate offers both steady widths and probes alternatives");
        for(int kv=0;kv<4;++kv)check(sup[kv]==eligible[kv]/int(WindowSupplierCadence::interval),"outer probes never spend supplier cadence");
        for(int kv:{1,2})check(std::all_of(std::begin(visits[kv]),std::end(visits[kv]),[](int n){return n>0;}),"real gate both steady widths reach every layer");
    }

    // Exercise the production width gate AND window split chooser in a closed
    // loop. Unlike the independent cadence test, costs are computed *after*
    // both decisions. Coefficients approximate the shape of the 4090 profile:
    // on W4 the old CPU share was ~1177 rows, the source fit's ~431. They are
    // deliberately not claims about wall time on real hardware.
    for(const bool w4_source_can_win:{false,true}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;
        cfg.eta=0;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        WindowWidthFit f;
        f.cost.on=true; f.cost.ncpu=64; f.cost.ngpu_p=64;
        f.cost.c=.055; f.cost.g=.180;  // the measured-count baseline model
        f.supplier.ready=true;
        f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;
        f.supplier.coeff[3]=.01;      // overestimates CPU vs PCIe in the first scenario
        int probes=0,settled_w4=0,settled_source=0,w4_trials=0,samples=0;
        double w4_baseline=0,w4_source=0;
        const float high[3]={.99999f,.99999f,.99999f};
        for(int chat=0;chat<420;++chat) {
            // Short chats really construct fresh request-local confidence,
            // while measured pair evidence/rotating probes survive.
            DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
            for(int round=0;round<6;++round) {
                gate.position(4200+round*4);
                const int kv=gate.choose(high,3,true);
                const auto d=gate.pair_decision();
                const int width=kv+1,missing=4+6*width,l2=missing*15/100;
                const int feasible=missing-l2;
                std::array<int,33> cpu_rows{};
                for(int i=1;i<=feasible;++i)cpu_rows[i]=i+i*(width-1)/7;
                const bool source=d.split==DflyPairSplit::source_fit;
                bool changed=false,opportunity=false;
                const int assigned=f.choose_pair(source,missing,l2,feasible,feasible/2,cpu_rows,4.8,4.8,false,changed,0,nullptr,&opportunity);
                check(assigned>=0 && assigned<=feasible,"paired policy respects legal RAM-only prefix");
                const int uploads=missing-l2-assigned;
                const bool faster_pcie=w4_source_can_win && width==4;
                // Wall time includes fixed common work, and overlaps CPU
                // expert computation with PCIe and device work across 41
                // router layers. Distinct outcomes cannot be inferred merely
                // from which candidate the predictor preferred.
                const double ms=25.+41.*std::max(cpu_rows[assigned]*(faster_pcie?.20:.09),
                                                uploads*(faster_pcie?.064:.275)+.015*l2);
                const int emitted=width; // same accepted IDs under either supply policy
                auto measured=regime;
                measured.pair_split=d.split;
                measured.pair_distinct=changed;measured.pair_opportunity=opportunity;
                if(d.probe)++probes;
                if(d.probe && source && width==4)++w4_trials;
                if(width==4) {
                    if(source)w4_source=ms;
                    else w4_baseline=ms;
                }
                if(chat>=400 && round>0 && !d.probe) {
                    ++samples;
                    settled_w4+=width==4;
                    settled_source+=source;
                }
                gate.observe(high,kv,emitted,kv,ms,ms,true,&measured);
            }
        }
        check(probes>0 && probes<=420*6/int(DflyPairBucket::interval),"whole-round probes bounded across short chats");
        check(w4_trials>0,"rare width can try a genuinely different CPU/GPU distribution");
        check(settled_w4>samples*9/10,"joint decision restores profitable W4");
        check(w4_source_can_win?settled_source>samples*9/10:settled_source==0,
              "only the demonstrably faster W4 supply policy is exploited");
        check(w4_source_can_win?w4_source<w4_baseline:w4_source>w4_baseline,
              "actual W4 timing depends on the selected split");
        std::printf("closed-loop PCIe-fast-W4=%d W4 baseline=%.3f source=%.3f probes=%d W4-source-probes=%d "
                    "steady-W4=%d/%d steady-source=%d\n",
                    int(w4_source_can_win),w4_baseline,w4_source,probes,w4_trials,settled_w4,samples,settled_source);
    }

    // A real numeric fit can become stuck at CPU=0. Seed both production
    // regressions with measured slow CPU dispatch, then remove the delay while
    // keeping every ordinary fitted choice and post-window publish in the loop.
    // The actual selected +/-1 samples must restart positive CPU fitting.
    {
        WindowWidthFit f;
        const std::array<int,9> rows{0,1,2,3,4,5,6,7,8};
        const auto service=[&](int n,int missing,int l2,bool slow) {
            const double cpu=n?(slow?8.+.2*n:.2*n):0., copy=(missing-l2-n)*.55+l2*.08;
            return std::pair{cpu,copy};
        };
        for(int i=0;i<200;++i) {
            int missing=5+i%4,l2=i%2,n=(i/3)%(missing-l2+1);
            auto [cpu,copy]=service(n,missing,l2,true);
            f.observe(n,missing-n,cpu,copy);
            f.supplier.observe(n,WindowSupplierWork::predict(missing-l2-n,l2,0,4.8,4.8),
                               0,missing-n,cpu,copy,0,0,false);
            f.publish();
        }
        bool distinct=false;
        check(f.cost.ready() && f.supplier.ready &&
              f.choose_pair(false,8,0,8,4,rows,4.8,4.8,false,distinct)==0 &&
              f.choose_pair(true,8,0,8,4,rows,4.8,4.8,false,distinct)==0,
              "both trained numerical fits initially park all misses on GPU");
        WindowSupplierProbeState probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        int reset_round=-1,restored_round=-1,positive_probes=0;
        struct Row {int missing,l2,n;bool endpoint;};
        for(int round=0;round<128;++round) {
            const bool source=round%2;
            const int target=probes.target(layers);
            std::vector<Row> measured;bool changed=false;
            for(int layer:layers) {
                int missing=8-(layer+round)%4,l2=(layer+round)%2,feasible=missing-l2;
                bool endpoint=false;
                const int n=f.choose_pair(source,missing,l2,feasible,feasible/2,rows,4.8,4.8,false,changed,
                                          layer==target?2:0,&endpoint);
                check(n>=0 && n<=feasible,"numeric recovery never violates feasible RAM-only prefix");
                measured.push_back({missing,l2,n,endpoint});
            }
            // Exact post-window observation order, not offline coefficient injection.
            for(const auto& x:measured) {
                const auto work=WindowSupplierWork::predict(x.missing-x.l2-x.n,x.l2,0,4.8,4.8);
                const auto [cpu,copy]=service(x.n,x.missing,x.l2,false);
                if(x.endpoint) {
                    ++positive_probes;
                    if(f.recover_pair_cpu(x.n,x.missing-x.n,work,cpu))reset_round=round;
                }
                f.supplier.observe(x.n,work,0,x.missing-x.n,cpu,copy,0,0,false);
                if(!source || !changed || x.endpoint)f.observe(x.n,x.missing-x.n,cpu,copy);
            }
            probes.commit(layers.size(),target>=0);
            f.publish();
            distinct=false;
            if(f.cost.ready() && f.supplier.ready &&
               f.choose_pair(false,8,0,8,4,rows,4.8,4.8,false,distinct)>=5 &&
               f.choose_pair(true,8,0,8,4,rows,4.8,4.8,false,distinct)>=5) {
                restored_round=round;break;
            }
        }
        check(positive_probes==2 && reset_round>=0 && restored_round>=reset_round && restored_round<32,
              "positive numeric resampling clears stale CPU endpoint promptly and both real fits recover");
        std::printf("endpoint recovery positive_probes=%d refresh_round=%d restored_round=%d\n",
                    positive_probes,reset_round,restored_round);
    }

    // The selected source fit can converge to exactly the baseline after it
    // wins. That is a fresh baseline sample, no longer a profitable arm.
    {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;cfg.eta=0;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        WindowWidthFit f;
        f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.180;f.supplier.ready=true;
        f.supplier.cpu.c=.35;f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        const float high[3]={.99999f,.99999f,.99999f};
        const auto run=[&](bool same) {
            const int kv=gate.choose(high,3),width=kv+1,missing=4+6*width,l2=missing*15/100;
            const auto d=gate.pair_decision();
            std::array<int,33> rows{};
            for(int i=1;i<=missing-l2;++i)rows[i]=i+i*(width-1)/7;
            bool changed=false,opportunity=false;
            const int n=f.choose_pair(d.split==DflyPairSplit::source_fit,missing,l2,missing-l2,
                                      (missing-l2)/2,rows,4.8,4.8,false,changed,0,nullptr,&opportunity);
            const bool wide=width==4;
            const double ms=25.+41.*std::max(rows[n]*(wide?.20:.09),(missing-l2-n)*(wide?.064:.275)+.015*l2);
            auto actual=regime;actual.pair_split=d.split;actual.pair_distinct=changed;actual.pair_opportunity=opportunity;
            if(same)check(!changed,"supplier converged to actual baseline assignment");
            gate.observe(high,kv,width,kv,ms,ms,true,&actual);
            return d;
        };
        gate.position(4200);
        auto& b=*pairs->find(regime,4200,3);
        for(int r=0;r<4096;++r)run(false);
        check(b.source_wins(3),"W4 distinct supplier legitimately wins before drift");
        // Coefficients converge: both production selectors now minimize
        // exactly the same CPU and transfer count model.
        f.supplier.cpu.c=f.cost.c;
        f.supplier.coeff[1]=0.;f.supplier.coeff[3]=f.cost.g;
        int equivalent=0;
        for(int r=0;r<4096;++r) {
            auto d=run(true);
            if(d.split==DflyPairSplit::source_fit && d.drafts==3) {
                ++equivalent;
                if(equivalent==1)check(b.source_wins(3),"one feasible split coincidence keeps the measured winning policy");
            }
            if(!b.source_wins(3) && b.cell(3,4.).quarantine>b.cell(3,4.).tick)break;
        }
        check(equivalent>=int(DflyPairBucket::min_samples) && !b.source_wins(3) &&
              b.cell(3,4.).source.count==0 && b.cell(3,4.).quarantine>b.cell(3,4.).tick,
              "confirmed feasible equivalence invalidates the obsolete W4 winner");
        int w4=0,noops=0;
        for(int r=0;r<1024;++r) {
            auto d=run(true);
            if(r>=768 && !d.probe)w4+=d.drafts==3;
            noops+=d.split==DflyPairSplit::source_fit;
        }
        check(w4==0 && noops<64,"no-op backoff stops stale W4 exploitation and continuous calibration");
        f.supplier.cpu.c=.35;f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        for(int r=0;r<4096;++r)run(false);
        check(b.source_wins(3),"a genuinely faster distinct supplier can qualify again after cooldown");
        std::printf("no-op recovery post-collapse source trials=%d late-exploitation-W4=%d\n",noops,w4);
    }

    // Production gate + real split selectors + numeric probe cadence + the
    // actual cap eligibility filter. No preselected verify width or fixed K.
    for(const bool slow_wide:{false,true}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;cfg.eta=0;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        DflyExploreCap cap(7);
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        WindowWidthFit f;f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.18;f.supplier.ready=true;f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        const float high[7]={.99999f,.99999f,.99999f,.99999f,.99999f,.99999f,.99999f};
        int largest=0,steps=0,reached_at=-1;
        for(int round=0;round<2048;++round) {
            gate.position(65536+steps);
            const int proposed=cap.cap(),kv=gate.choose(high,proposed);
            const int width=kv+1,missing=4+6*width,l2=missing*15/100,feasible=missing-l2;
            std::array<int,65> rows{};
            for(int i=1;i<=feasible;++i)rows[i]=i+i*(width-1)/7;
            auto& probe=probes.get(true,unsigned(regime.supply),false,width);
            const int target=probe.target(layers);
            const auto d=gate.pair_decision();
            auto actual=regime;actual.pair_split=d.split;
            double ms=80.;
            for(int layer:layers) {
                const uint64_t before=f.probes;
                const int n=f.choose_pair(d.split==DflyPairSplit::source_fit,missing,l2,feasible,feasible/2,
                                          rows,4.8,4.8,false,actual.pair_distinct,layer==target?2:0,nullptr,&actual.pair_opportunity);
                actual.split_probe|=f.probes!=before;
                ms+=std::max(rows[n]*.035,(missing-l2-n)*.12+.015*l2);
            }
            if(slow_wide && width>=4)ms+=500.;
            probe.commit(layers.size(),target>=0);
            gate.observe(high,kv,width,kv,ms,ms,true,&actual);
            cap.observe_pair(kv,width,kv,ms,true,d,actual);
            steps+=width;largest=std::max(largest,kv);
            if(cap.cap()==7 && reached_at<0)reached_at=round;
        }
        check(slow_wide?largest==3 && cap.cap()==3:
              largest==7 && reached_at>=0 && reached_at<600,
              "paired cap learns narrower baseline trials, reaches requested K7 only if fast");
        std::printf("dynamic cap slow_wide=%d largest_K=%d reached_K7_at=%d final_K=%d\n",
                    slow_wide,largest,reached_at,cap.cap());
    }

    // K7 has sixteen arms. A complete unfocused rotation, especially when
    // some visits are numeric probes, used to invalidate rare arm samples
    // before the four needed observations could ever accumulate. Drive the
    // actual gate, pair selector, calibration permission, numeric cadence
    // and cap filter with a stable fast rare W4 pair and a loaded rotation.
    for(const bool dynamic:{false,true}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;cfg.eta=0;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        DflyExploreCap cap(7);
        WindowWidthFit f;f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.180;f.supplier.ready=true;f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        const float high[7]={.99999f,.99999f,.99999f,.99999f,.99999f,.99999f,.99999f};
        int first_win=-1,first_use=-1,late_use=0,late_total=0,outer=0,numeric_count=0,cap_max=0;
        int previous_focus=-1,consecutive=0,maximum_focus=0;
        const int shift=dynamic?5000:0,total=dynamic?15000:10000;
        gate.position(65536);
        for(int round=0;round<total;++round) {
            const int proposed=dynamic?cap.cap():7;
            cap_max=std::max(cap_max,proposed);
            int kv=gate.choose(high,proposed);
            const auto d=gate.pair_decision();
            if(d.probe && !d.clean_probe && d.focus_turns>0) {
                if(int(d.focus_arm)==previous_focus)++consecutive;else consecutive=1;
                maximum_focus=std::max(maximum_focus,consecutive);
                previous_focus=int(d.focus_arm);
                check(d.focus_turns<=DflyPairBucket::focus_limit,"focused calibration has a bounded attempt budget");
            }
            const int width=kv+1,missing=4+6*width,l2=missing*15/100,feasible=missing-l2;
            std::array<int,65> rows{};
            for(int i=1;i<=feasible;++i)rows[i]=i+i*(width-1)/7;
            auto& probe=probes.get(true,unsigned(regime.supply),false,width);
            const bool numerical=d.allows_numeric_probe();
            const int target=numerical?probe.target(layers):-1;
            auto actual=regime;actual.pair_split=d.split;
            const auto before=f.probes;
            const int n=f.choose_pair(d.split==DflyPairSplit::source_fit,missing,l2,feasible,feasible/2,
                rows,4.8,4.8,false,actual.pair_distinct,target<0?0:2,nullptr,&actual.pair_opportunity);
            actual.split_probe=f.probes!=before;
            if(numerical)probe.commit(layers.size(),target>=0);
            numeric_count+=actual.split_probe;outer+=d.probe;
            // Initially wider proposals are useful. Then W4's genuinely
            // different source assignment becomes fastest; W8 remains the
            // best baseline. Other distinct arms stay close to baseline
            // instead of being trivially rejected (worst-case rotation).
            const double ms=round<shift?
                80.+41.*std::max(rows[n]*.035,(missing-l2-n)*.12+.015*l2):
                width==4?5.+std::max(rows[n]*2.4,(missing-l2-n)*.45):
                31.+width*(width==8?5.:7.)+std::abs(n-(feasible*3/4))*.09;
            gate.observe(high,kv,width,kv,ms,ms,true,&actual);
            auto& bucket=*pairs->find(regime,65536,proposed);
            if(round>=shift && proposed==7 && first_win<0 && bucket.source_wins(3))
                first_win=round-shift;
            const bool useful=width==4 && d.split==DflyPairSplit::source_fit && !d.probe &&
                              !actual.split_probe && actual.pair_distinct;
            if(round>=shift && proposed==7 && first_use<0 && useful)first_use=round-shift;
            if(round>=total-2000 && !d.probe && !actual.split_probe) {
                ++late_total;late_use+=useful;
            }
            if(dynamic)cap.observe_pair(kv,width,kv,ms,true,d,actual);
        }
        check(cap_max==7 && first_win>=0 && first_use>=first_win && first_use<2500,
              "rare faster W4 pair qualifies and is used while K7 is active even with numeric calibration");
        check(outer<=total/int(DflyPairBucket::interval) && numeric_count>0,
              "focused grouping preserves outer bound and real numeric exploration");
        if(!dynamic)check(late_use>late_total*9/10,
              "refreshing the measured baseline keeps a genuinely profitable rare pair in exploitation");
        std::printf("rare K7 pair dynamic=%d first_win=%d first_use=%d outer=%d numeric=%d late=%d/%d max-focus=%d\n",
                    dynamic,first_win,first_use,outer,numeric_count,late_use,late_total,maximum_focus);
    }

    // Actual gate and window selectors see mixed-confidence positions.
    // Natural W4 choices are concentrated on easier text; naïvely averaging
    // those with forced source trials from all texts biases both acceptance
    // and throughput. Here both suppliers yield the same accepted tokens
    // on every position, and W4 source has a genuine lower cost. A
    // stratified controlled comparison must survive the natural choice mix.
    for(const unsigned easy_percent:{50u,25u,12u,100u,51u}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg; // use production confidence calibration
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        WindowWidthFit f;f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.180;f.supplier.ready=true;f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        uint32_t rng=0x5badb00b;
        int first_use=-1,late_easy=0,late_use=0,late_hard_wide=0,outer=0,numeric_count=0;
        int easy_baseline_control=0,easy_source_control=0;
        gate.position(65536);
        for(int round=0;round<24000;++round) {
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            const bool easy=easy_percent==51?round%2==0:rng%100<easy_percent;
            float conf[3]={easy?.99f:.01f,easy?.99f:.01f,easy?.99f:.01f};
            int kv=gate.choose(conf,3),width=kv+1,missing=4+6*width,l2=missing*15/100,feasible=missing-l2;
            auto d=gate.pair_decision();
            std::array<int,33> rows{};
            for(int i=1;i<=feasible;++i)rows[i]=i+i*(width-1)/7;
            auto& probe=probes.get(true,unsigned(regime.supply),false,width);
            const bool numerical=d.allows_numeric_probe();
            const int target=numerical?probe.target(layers):-1;
            auto actual=regime;actual.pair_split=d.split;
            double ms=25.;
            for(int layer:layers) {
                const auto before=f.probes;
                const int n=f.choose_pair(d.split==DflyPairSplit::source_fit,missing,l2,feasible,feasible/2,
                    rows,4.8,4.8,false,actual.pair_distinct,layer==target?2:0,nullptr,&actual.pair_opportunity);
                actual.split_probe|=f.probes!=before;
                // W4 CPU-heavy baseline is more costly than the alternate,
                // independent of confidence. Other widths remain PCIe-bound.
                ms+=std::max(rows[n]*(width==4?.087:.09),(missing-l2-n)*(width==4?.08:.275)+.015*l2);
            }
            if(numerical)probe.commit(layers.size(),target>=0);
            const int emitted=easy?width:1;
            gate.observe(conf,kv,emitted,emitted-1,ms,ms,true,&actual);
            outer+=d.probe;numeric_count+=actual.split_probe;
            if(d.probe && !actual.split_probe && easy && width==4) {
                easy_baseline_control+=d.split==DflyPairSplit::baseline;
                easy_source_control+=d.split==DflyPairSplit::source_fit && actual.pair_distinct;
            }
            const bool winning=easy && width==4 && d.split==DflyPairSplit::source_fit &&
                               !d.probe && !actual.split_probe && actual.pair_distinct;
            if(first_use<0 && winning)first_use=round;
            if(round>=20000 && !d.probe && !actual.split_probe) {
                late_easy+=easy;late_use+=winning;
                late_hard_wide+=!easy && width>1;
            }
        }
        check(first_use>=0 && first_use<12000 && easy_baseline_control>=4 && easy_source_control>=4,
              "mixed-confidence controlled baseline and challenger obtain finite matched easy-position evidence");
        check(late_use>late_easy*8/10,
              "matched source fit stays useful on easier positions despite the natural confidence mix");
        check(late_hard_wide<100 && outer<=24000/int(DflyPairBucket::interval) && numeric_count>0,
              "hard positions still prefer narrow width and exploration remains bounded");
        std::printf("matched mixed confidence easy=%u first_use=%d late=%d/%d controls=%d/%d outer=%d numeric=%d hard-wide=%d\n",
                    easy_percent,first_use,late_use,late_easy,easy_baseline_control,easy_source_control,
                    outer,numeric_count,late_hard_wide);
    }

    {
        DflyPairBucket b;DflyGateConfig cfg;
        for(int i=0;i<128;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,3.8,false);
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,100.,4,3.8,true);
        check(!b.source_wins(3,3.8) && b.cell(3,3.8).baseline.count==0 &&
              b.width[3].baseline.count>0,"natural baseline timing prices width but is not controlled comparison evidence");
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,3.8,true);
        check(b.source_wins(3,3.8) && !b.source_wins(3,1.1),"matched control qualifies only its observed confidence stratum");
        for(int i=0;i<8;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,110.,4,3.8,false);
        check(b.cell(3,3.8).source.count==4 && b.cell(3,3.8).source.ms==100. &&
              b.cell(3,3.8).live_source.ms>100. && b.source_wins(3,3.8),
              "natural source changes live price but not the controlled comparison");
        for(int i=0;i<128;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,1,1.1,false);
        check(b.source_wins(3,3.8) && b.cell(3,3.8).baseline.count==4 &&
              b.cell(3,1.1).baseline.count==0,"natural hard observations do not pollute or age out the matched easy arm");
        for(int i=0;i<300;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,1,1.1,false);
        check(!b.source_wins(3,3.8),"a genuinely dormant confidence regime does expire");
    }

    // A vanished stratum must not pin the global probe cursor. Waiting is
    // paid in comparable opportunities, not in made-up comparison samples.
    {
        DflyPairBucket b; DflyGateConfig cfg;
        for(int i=0;i<32;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,3.8,false);
        b.cursor=3*2*kDflyPairConfidenceBands+2*DflyPairBucket::band(3,3.8);
        std::array<double,kDflyPolicySlots+1> low{};
        low[0]=1.;low[1]=1.01;low[2]=1.02;low[3]=1.03;
        const auto start=b.step;
        bool passed=false;
        for(int i=0;i<100;++i) {
            auto d=b.choose(cfg.costs,3,low,true,true);
            if(d.probe) {
                b.spend_probe(d);
                check(d.expected==low[(std::size_t)d.drafts],"never execute a control in the absent bin");
                passed=true;break;
            }
            b.observe(cfg.costs,0,DflyPairSplit::baseline,false,60.,1,1.,false);
        }
        check(passed && b.step-start<80 && b.last_probe==b.step,
              "vanished stratum relinquishes cursor within bounded waiting and spends no imagined trials");
    }

    // One timing outlier is not a change point. The baseline and
    // challenger are measured independently, with real repeated samples.
    {
        DflyPairBucket b;
        DflyGateConfig cfg;
        for(int i=0;i<8;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,100.,4,0.,true);
        for(int i=0;i<8;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,40.,4,0.,true);
        check(b.source_wins(3),"initial measured pair wins");
        b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,160.,4,0.,false);
        for(int i=0;i<15;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,40.,4,0.,false);
        check(b.source_wins(3) && b.cell(3,4.).source.count==8 && b.cell(3,4.).source_shift.changes==0,
              "an isolated timing spike changes the live price but not the controlled evidence");
        for(int i=0;i<16;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,65.,4,0.,false);
        check(!b.source_wins(3) && b.cell(3,4.).source.count==0 && b.cell(3,4.).source_shift.changes==1,
              "two independent blocks of real slower timings invalidate obsolete source proof");
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,65.,4,0.,true);
        check(b.source_wins(3),"fresh controlled observations requalify a still useful candidate");
        for(int i=0;i<16;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,60.,4,0.,false);
        check(!b.source_wins(3) && b.cell(3,4.).source.count==0 &&
              b.cell(3,4.).baseline.count==0 && b.cell(3,4.).baseline_shift.changes==1,
              "confirmed baseline improvement invalidates stale relative advantage");
    }

    // Actual route coincidence is not model failure. L2/primary hits can
    // remove every legal CPU alternative for a window without changing the
    // legitimately better split on other positions. Use the actual legal
    // chooser to identify opportunities, not a preassigned no-op label.
    for(const int scenario:{0,1,5,10,101,102,201,205,210,250,275,290,300,350,475}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        WindowWidthFit f;f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.180;f.supplier.ready=true;f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        uint32_t rng=0x5badb00b;
        int useful=0,total=0,first=-1,first_recovery=-1,empty_trial=0,empty_tail=0,noops=0,outer=0;
        double tail_ms=0.;int tail_tokens=0,tail_source=0;
        gate.position(65536);
        for(int round=0;round<24000;++round) {
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            // Scenario 101: initial distinct routes, a long all-local phase,
            // then real allocation opportunities return. Scenario 102 also
            // mixes 50% hard text, 10% all-local and ordinary timing jitter.
            const bool all_local=scenario==101?(round>=5000 && round<15000):
                                 scenario<200 && rng%100<unsigned(scenario==102?10:scenario);
            const bool coincide=scenario==475?round%4!=0:
                                scenario>=200 && rng%100<unsigned(scenario>=350?scenario-300:scenario-200);
            // Simulate transient model coincidence with positive legal
            // alternatives by making the two real selectors' objective
            // coefficients equal only on the indicated positions.
            f.supplier.cpu.c=coincide?f.cost.c:.35;
            f.supplier.coeff[1]=coincide?0.:.04;
            f.supplier.coeff[3]=coincide?f.cost.g:.01;
            const bool easy=scenario!=102 || ((rng>>8)&1);
            const float conf[3]={easy?.99f:.01f,easy?.99f:.01f,easy?.99f:.01f};
            int kv=gate.choose(conf,3),width=kv+1,missing=4+6*width,l2=all_local?missing:missing*15/100;
            const int feasible=missing-l2;
            auto d=gate.pair_decision();bool source=d.split==DflyPairSplit::source_fit;
            std::array<int,33> rows{};
            for(int i=1;i<=feasible;++i)rows[i]=i+i*(width-1)/7;
            auto& probe=probes.get(true,unsigned(regime.supply),false,width);
            const bool numerical=d.allows_numeric_probe();
            const int target=numerical?probe.target(layers):-1;
            auto actual=regime;actual.pair_split=d.split;
            double ms=25.;
            for(int layer:layers) {
                const auto before=f.probes;
                const int n=f.choose_pair(source,missing,l2,feasible,feasible/2,rows,4.8,4.8,false,
                    actual.pair_distinct,layer==target?2:0,nullptr,&actual.pair_opportunity);
                actual.split_probe|=f.probes!=before;
                if(all_local)check(n==0,"all L2 hits leave no host CPU alternative");
                ms+=std::max(rows[n]*(width==4?(scenario==350?.055:.105):.09),
                             (missing-l2-n)*(width==4?(scenario==350?.180:.03):.275)+.015*l2);
            }
            if(scenario==102)ms*=((rng>>19)&1)?1.7:1.;
            check(actual.pair_opportunity==!all_local,"actual legal selector reports decision opportunity independently of coincidence");
            if(coincide)check(!actual.pair_distinct,"feasible policy coincidence is a measured separate route case");
            if(numerical)probe.commit(layers.size(),target>=0);
            gate.observe(conf,kv,easy?width:1,easy?kv:0,ms,ms,true,&actual);
            const bool winning=easy && !all_local && width==4 && source && actual.pair_distinct &&
                               !d.probe && !actual.split_probe;
            if(first<0 && winning)first=round;
            if(scenario==101 && round>=15000 && first_recovery<0 && winning)first_recovery=round-15000;
            if(all_local && d.probe && !actual.split_probe) {
                ++empty_trial;
                if(scenario==101 && round>=13000)++empty_tail;
            }
            if((all_local || coincide) && source && !actual.split_probe)++noops;
            outer+=d.probe;
            if(round>=20000){tail_ms+=ms;tail_tokens+=easy?width:1;tail_source+=source&&!d.probe;}
            if(round>=20000 && easy && !all_local && !coincide && !d.probe && !actual.split_probe) {
                ++total;useful+=winning;
            }
        }
        const double tail_rate=tail_ms/tail_tokens;
        if(scenario==290 || scenario==300 || scenario==350) {
            check(tail_source<400,"no sustained exploitation when mixed supplier cannot beat known width");
        } else {
            check(first>=0 && first<5000 && useful>total*8/10,
                  "incidental same-split outcomes do not destroy sustained useful policy exploitation");
        }
        // W3 baseline is 98.8 ms / 3 emitted tokens. Include *all* late
        // rounds, even numeric/outer probes, in the measured aggregate.
        if(scenario==250)check(tail_rate<.90*(98.8/3.),"50% equivalence beats best baseline including exploration");
        if(scenario==275 || scenario==475)check(tail_rate<98.8/3.,"75% equivalence still beats best baseline including exploration");
        if(scenario>=250)std::printf("mixed aggregate scenario=%d elapsed/output=%.3f vs W3 %.3f late source=%d\n",
                                    scenario,tail_rate,98.8/3.,tail_source);
        if(scenario==101)check(first_recovery>=0 && first_recovery<3000 && empty_tail<64,
              "permanent no-op probe phase backs off and real opportunities recover");
        check(outer<=24000/int(DflyPairBucket::interval),"all-local distinction does not loosen probe budget");
        std::printf("L2 coincidence scenario=%d first=%d final=%d/%d source_noops=%d empty_probes=%d empty_tail=%d recovered=%d\n",
                    scenario,first,useful,total,noops,empty_trial,empty_tail,first_recovery);
    }

    {
        DflyPairBucket b;DflyGateConfig cfg;
        for(int i=0;i<16;++i)b.observe(cfg.costs,2,DflyPairSplit::baseline,false,75.,3,3.,true,true);
        for(int i=0;i<16;++i)b.observe(cfg.costs,2,DflyPairSplit::source_fit,i%2==0,75.,3,3.,true,true);
        check(!b.source_wins(2) && b.cell(2,3.).distinct_controls()>0,
              "different assignments with equal aggregate time are not an improvement");
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,100.,4,4.,true,true);
        for(int i=0;i<3;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,false,100.,4,4.,true,true);
        for(int i=0;i<2;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,50.,4,4.,true,true);
        check(b.source_wins(3) && b.cell(3,4.).source.count==5 && b.cell(3,4.).distinct_controls()==2,
              "controlled feasible coincidence belongs in policy price but is not distinct improvement evidence");
        for(int i=0;i<2;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,50.,4,4.,true,true);
        check(b.source_wins(3) && b.cell(3,4.).source.count==7 && b.cell(3,4.).source.ms>50.,
              "matched policy estimate includes the equivalent part of the informative route distribution");
        for(int i=0;i<12;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,false,25.,4,4.,false,false);
        check(b.source_wins(3) && b.cell(3,4.).source.count==7 && b.cell(3,4.).empty_confirmed,
              "a persistent genuinely all-local phase does not destroy distinct policy proof");
    }

    // Stationary broad and heavy-tailed per-position costs are shared by
    // both hypothetical assignments, not evidence that supplier performance
    // changed. A common persistent slowdown changes absolute costs, while
    // a real CPU/PCIe crossover changes which supplier should win.
    for(const int scenario:{0,1,2,3,4}) {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;
        DflyTimingSample regime{DflyExec::replay,DflySupply::l2_warm};
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get());
        WindowWidthFit f;f.cost.on=true;f.cost.ncpu=64;f.cost.ngpu_p=64;
        f.cost.c=.055;f.cost.g=.180;f.supplier.ready=true;f.supplier.cpu.c=.35;
        f.supplier.coeff[1]=.04;f.supplier.coeff[3]=.01;
        WindowSupplierProbes<9> probes;
        std::vector<int> layers(41);for(int i=0;i<41;++i)layers[i]=i;
        const float high[3]={.99f,.99f,.99f};
        uint32_t rng=0x5badb00b;
        int first_use=-1,pre_use=0,pre_total=0,late_use=0,late_total=0,outer=0,numeric_count=0;
        int control_base=0,control_source=0;
        gate.position(65536);
        for(int round=0;round<24000;++round) {
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            const bool after=round>=12000;
            const bool crossover=scenario==4 && after;
            int kv=gate.choose(high,3),width=kv+1,missing=4+6*width,l2=missing*15/100,feasible=missing-l2;
            auto d=gate.pair_decision();
            std::array<int,33> rows{};
            for(int i=1;i<=feasible;++i)rows[i]=i+i*(width-1)/7;
            auto& probe=probes.get(true,unsigned(regime.supply),false,width);
            const bool numerical=d.allows_numeric_probe();
            const int target=numerical?probe.target(layers):-1;
            auto actual=regime;actual.pair_split=d.split;
            double ms=25.;
            for(int layer:layers) {
                const auto before=f.probes;
                const int n=f.choose_pair(d.split==DflyPairSplit::source_fit,missing,l2,feasible,feasible/2,
                    rows,4.8,4.8,false,actual.pair_distinct,target==layer?2:0,nullptr,&actual.pair_opportunity);
                actual.split_probe|=f.probes!=before;
                // W4 genuinely favors source before the crossover. Afterwards
                // measured PCIe demand makes the exact baseline faster.
                ms+=std::max(rows[n]*(width==4 && !crossover?.105:.09),
                             (missing-l2-n)*(width==4 && !crossover?.03:.275)+.015*l2);
            }
            double factor=1.;
            if(scenario==0)factor=(rng&1)?1.7:1.;
            if(scenario==1)factor=(rng&1)?3.:1.;
            if(scenario==2)factor=(rng%20==0)?5.:(rng&1)?1.5:1.;
            if(scenario==3)factor=((rng&1)?1.7:1.)*(after?2.:1.);
            if(scenario==4)factor=(rng&1)?1.3:1.;
            ms*=factor;
            if(numerical)probe.commit(layers.size(),target>=0);
            gate.observe(high,kv,width,kv,ms,ms,true,&actual);
            outer+=d.probe;numeric_count+=actual.split_probe;
            if(d.probe && !actual.split_probe && width==4) {
                control_base+=d.split==DflyPairSplit::baseline;
                control_source+=d.split==DflyPairSplit::source_fit && actual.pair_distinct;
            }
            const bool winning=width==4 && d.split==DflyPairSplit::source_fit && actual.pair_distinct &&
                               !d.probe && !actual.split_probe;
            if(first_use<0 && winning)first_use=round;
            if(round>=9000 && round<12000 && !d.probe && !actual.split_probe) {
                ++pre_total;pre_use+=winning;
            }
            if(round>=20000 && !d.probe && !actual.split_probe) {
                ++late_total;late_use+=winning;
            }
        }
        check(first_use>=0 && first_use<9000 && control_base>=4 && control_source>=4 &&
              pre_use>pre_total*8/10,
              "stationary multiplicative variability does not prevent matched useful source exploitation");
        check(scenario==4?late_use<late_total/100:late_use>late_total*8/10,
              "common latency shift recovers relative winner, genuine crossover rejects it");
        check(outer<=24000/int(DflyPairBucket::interval) && numeric_count>0,
              "noise/drift handling retains bounded exploration");
        std::printf("varying common time scenario=%d first=%d pre=%d/%d late=%d/%d controls=%d/%d outer=%d numeric=%d\n",
                    scenario,first_use,pre_use,pre_total,late_use,late_total,control_base,control_source,outer,numeric_count);
    }

    {
        auto pairs=std::make_unique<DflyPairTable>();
        DflyGateConfig cfg;
        DflyTimingSample replay{DflyExec::replay,DflySupply::l2_warm};
        replay.pair_split=DflyPairSplit::baseline;replay.pair_opportunity=true;
        auto& b=*pairs->find(replay,100,3);
        for(int i=0;i<5;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,0.,true);
        for(int i=0;i<32;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,false,140.,4,0.,true);
        check(!b.source_wins(3) && b.cell(3,4.).source.count==0 && b.cell(3,4.).quarantine>b.cell(3,4.).tick,
              "no-op source decisions back off instead of becoming wins");
        while(b.cell(3,4.).tick<b.cell(3,4.).quarantine)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,0.,true);
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,100.,4,0.,true);
        check(b.source_wins(3),"four actual faster samples can qualify");
        b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,200.,4,0.,true);
        check(b.cell(3,4.).source.count==5 && b.cell(3,4.).quarantine<=b.cell(3,4.).tick,
              "one slow control is not statistically meaningful defeat");
        for(int i=0;i<64 && b.cell(3,4.).quarantine<=b.cell(3,4.).tick;++i)
            b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,200.,4,0.,true);
        check(!b.source_wins(3) && b.cell(3,4.).source.count==0 && b.cell(3,4.).quarantine>b.cell(3,4.).tick,
              "sustained measured loss falls back and must earn new evidence");
        // A faster result from easier text alone is not proof of a winning split.
        for(int i=0;i<5;++i)b.observe(cfg.costs,2,DflyPairSplit::baseline,false,100.,2,1.3,true);
        for(int i=0;i<5;++i)b.observe(cfg.costs,2,DflyPairSplit::source_fit,true,90.,3,2.9,true);
        check(!b.source_wins(2),"geometrically different acceptance conditions must not promote a pair");
        const auto step=b.step;
        float conf[3]={.99f,.99f,.99f};
        DflyConfidenceGate gate(cfg,nullptr,true,nullptr,pairs.get(),false);
        gate.position(100);
        int kv=gate.choose(conf,3);
        for(auto kind:{DflyExec::warmup,DflyExec::instantiate,DflyExec::retry}) {
            auto transient=replay;transient.execution=kind;
            gate.observe(conf,kv,kv+1,kv,800.,800.,true,&transient);
        }
        gate.observe(conf,kv,kv+1,kv,800.,800.,false,&replay);
        check(b.step==step,"warmup, capture retry and ineligible round cannot train paired replay");
        auto eager=replay;eager.execution=DflyExec::eager;
        auto cold=replay;cold.supply=DflySupply::l2_cold;
        gate.observe(conf,kv,kv+1,kv,70.,70.,true,&eager);
        gate.observe(conf,kv,kv+1,kv,90.,90.,true,&cold);
        check(b.step==step && pairs->find(eager,100,3)->step==1 && pairs->find(cold,100,3)->step==1 &&
              pairs->find(replay,65536,3)->step==0 && pairs->find(replay,100,4)->step==0,
              "paired scores remain isolated by actual graph, supply, depth and proposal count");
        for(int i=0;i<4;++i)b.observe(cfg.costs,3,DflyPairSplit::source_fit,true,90.,4,0.,true);
        for(int i=0;i<64;++i)b.observe(cfg.costs,3,DflyPairSplit::baseline,false,140.,4,0.,true);
        gate.observe(conf,kv,kv+1,kv,140.,140.,true,&replay);
        check(gate.choose(conf,3)>=0 && gate.pair_decision().split==DflyPairSplit::baseline,
              "baseline override never chooses the challenger");
        // Once offered, a trial costs its scheduling turn, but even repeated
        // cancellations do not change any policy's measured scores.
        b.last_probe=0;
        const auto paid_at=b.step;
        DflyConfidenceGate trial(cfg,nullptr,true,nullptr,pairs.get());
        trial.position(100);
        kv=trial.choose(conf,3);
        trial.observe(conf,kv,kv+1,kv,140.,140.,true,&replay);
        (void)trial.choose(conf,3);
        check(trial.probed() && b.last_probe==paid_at+1,"selected trial consumes a bounded scheduling turn");
        const auto paid=b.last_probe;
        (void)trial.choose(conf,3);  // prior trial cancelled before observation
        check(!trial.probed() && b.step==paid && b.last_probe==paid,
              "cancelled trial neither teaches a cost nor triggers a replacement trial");
    }

    // Same round width, different execution and supply regimes. Canceled,
    // preparatory, retried and supplier-probe timing must not leak into
    // steady replay or a later request. Confidence itself remains local.
    {
        DflyGateConfig cfg;
        DflyAdaptiveCosts m;
        DflyTimingSample r{DflyExec::replay,DflySupply::l2_warm};
        DflyTimingSample c{DflyExec::replay,DflySupply::l2_cold};
        DflyTimingSample e{DflyExec::eager,DflySupply::l2_warm};
        DflyConfidenceGate gate(cfg,nullptr,true,&m);
        float conf[3]={.7f,.7f,.7f};
        gate.position(4192);
        (void)gate.choose(conf,3);
        for(auto kind:{DflyExec::warmup,DflyExec::instantiate,DflyExec::retry}) {
            DflyTimingSample transient{kind,DflySupply::l2_warm};
            gate.observe(conf,2,1,0,100,100,true,&transient);
        }
        auto probe=r;probe.split_probe=true;
        gate.observe(conf,2,1,0,70,70,true,&probe);
        gate.observe(conf,2,0,0,75,75,false,&r);
        check(m.find(r,4192,3)->n_scale==0,"transient and ineligible rounds cannot price replay");
        gate.observe(conf,2,2,1,20,20,true,&r);
        gate.observe(conf,2,2,1,35,35,true,&c);
        gate.observe(conf,2,2,1,40,40,true,&e);
        check(m.find(r,4192,3)->estimate(cfg.costs,2)==20.0 &&
              m.find(c,4192,3)->estimate(cfg.costs,2)==35.0 &&
              m.find(e,4192,3)->estimate(cfg.costs,2)==40.0 &&
              m.find(r,65536,3)->n_scale==0 && m.find(r,4192,4)->n_scale==0,
              "cache lifecycle, true execution method, and prefix depth separate cost samples");
        // A measured width cannot inherit another width's hardware prior.
        DflyAdaptiveCosts unequal;
        unequal.observe(cfg.costs,r,4096,3,0,10.);
        unequal.observe(cfg.costs,r,4096,3,3,100.);
        auto* rates=unequal.find(r,4096,3);
        check(rates && rates->estimate(cfg.costs,0)==10. &&
              rates->estimate(cfg.costs,3)==100. &&
              rates->n[3]==1,"first actual cost per width directly seeds its EMA");
        unequal.observe(cfg.costs,r,4096,3,3,1000.);
        check(rates->estimate(cfg.costs,3)>100. && rates->estimate(cfg.costs,3)<=103.,
              "subsequent outlier is robustly clipped against the measured width");
        check(unequal.find(c,4096,3)->n_scale==0 && unequal.find(r,4096,4)->n_scale==0,
              "first-sample fix cannot contaminate other supply/proposal regimes");
        unequal.observe(cfg.costs,r,4096,3,1,80.);
        unequal.observe(cfg.costs,r,4096,3,2,90.);
        DflyConfidenceGate select(cfg,nullptr,true,&unequal);
        select.position(4096);
        float near_certain[3]={.999f,.999f,.999f};
        (void)select.choose(near_certain,3);
        select.observe(near_certain,0,1,0,10.,10.,true,&r);
        check(select.choose(near_certain,3)==0,"gate rejects expensive first-measured wide window");
        check(gate.bias()!=0,"prior request learned its acceptance bias");
        DflyConfidenceGate next(cfg,nullptr,true,&m);
        next.position(4231);
        check(next.bias()==0 && m.find(r,4231,3)->n_scale==1,"request has fresh bias and mature GPU cost");
        DflyExploreCap cap(6);
        cap.regime(1);
        for(int i=0;i<4;++i)cap.observe(1,2,1,10,true);
        for(int i=0;i<8;++i)cap.observe(3,4,3,10,true);
        check(cap.cap()==4,"widening trial starts on stable samples");
        cap.regime(1);cap.regime(2);
        check(cap.cap()==3,"supplier regime transition retracts prior widening trial");
    }

    {
        // Many short chats must not re-probe the first unknown width
        // forever; a later width with true better cost becomes the winner.
        DflyGateConfig cfg;
        cfg.eta=0;
        DflyAdaptiveCosts shared;
        const DflyTimingSample r{DflyExec::replay,DflySupply::l2_warm};
        const double real[]={10.,20.,8.,100.};
        const float conf[]={.01f,.01f,.01f};
        std::array<int,4> count{};
        int probes=0;
        for(int chat=0;chat<100;++chat) {
            DflyConfidenceGate gate(cfg,nullptr,true,&shared);
            gate.position(4096);
            check(gate.bias()==0,"request confidence remains fresh");
            for(int step=0;step<23;++step) {
                const int w=gate.choose(conf,3);
                ++count[w];probes+=gate.probed();
                gate.observe(conf,w,1,0,real[w],real[w],true,&r);
            }
        }
        check(shared.find(r,4096,3)->n[2]>=2 && count[2]>1000 && probes<=150,
              "persistent bounded cadence learns neglected width across short requests");
        auto* p=shared.probes_for(r,4096,3);
        check(p->step>2000 && p->last[2]>0 &&
              shared.probes_for({DflyExec::eager,DflySupply::l2_warm},4096,3)->step==0,
              "probe age persists in its own bucket");
        DflyAdaptiveCosts replacement;
        check(replacement.probes_for(r,4096,3)->step==0 && replacement.find(r,4096,3)->n_scale==0,
              "new residency discards observation age and measured costs together");
    }
    // The override string.
    {
        DflyGateConfig c;
        std::string err;
        check(dfly_gate_config_parse("a=1.5/0.5,b=-1,eta=0,rate_decay=0.8,bias_limit=1,alpha=0.1,alpha_up=0.02", c,
                                     err),
              "a gate override parses");
        check(c.a[0] == 1.5 && c.a[1] == 0.5 && c.a[7] == 0.5 && c.b[0] == -1 && c.b[5] == -1 && c.eta == 0 &&
                  c.rate_decay == 0.8 && c.bias_limit == 1 && c.costs.cost_alpha == 0.1 &&
                  c.costs.cost_alpha_up == 0.02,
              "per-slot lists fill, the last value repeats, every key lands");
        const DflyGateConfig keep = c;
        check(!dfly_gate_config_parse("a=1/2/3/4/5/6/7/8/9", c, err), "too many slots are refused");
        check(!dfly_gate_config_parse("eta=-1", c, err) && c.eta == keep.eta, "a negative eta is refused");
        check(!dfly_gate_config_parse("gain=1", c, err), "an unknown gate key is refused");
        check(!dfly_gate_config_parse("eta", c, err), "a key without a value is refused");
        check(dfly_gate_config_parse("", c, err), "an empty override changes nothing");
    }

    if (failures == 0) std::printf("dfly_policy_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
