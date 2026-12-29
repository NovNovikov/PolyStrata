// tests/hy4flash_gguf/dfly_policy_test.cpp - the confidence-gated Dfly window, host only (no device, no model).
#include "strata/hy4flash_gguf/dfly_policy.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/window_cpu_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
