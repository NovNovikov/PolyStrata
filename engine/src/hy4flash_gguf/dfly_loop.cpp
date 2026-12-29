// src/hy4flash_gguf/dfly_loop.cpp - the one Dfly request loop. See include/strata/hy4flash_gguf/dfly_loop.hpp.
#include "strata/hy4flash_gguf/dfly_loop.hpp"

#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::hy4_flash {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool log_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_LOG");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool perf_on() {
    static const bool on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_PERF_STATS");
        return e && std::atoi(e)!=0;
    }();
    return on;
}

struct DflyPerfScope {
    struct Width {
        uint64_t attempts=0,verifies=0,rewinds=0,committed=0,outputs=0,accepted=0,probes=0;
        DflyRoundAccounting accounting{};
        double propose_ms=0,verify_ms=0,rewind_ms=0,promotion_ms=0;
        OffloadCounters verify{},rewind{};
        WindowPerfCounters supply{};
        std::array<uint64_t,6> execution{};
        std::array<uint64_t,4> sources{};
        uint64_t timing_samples=0,pair_baseline=0,pair_source=0,pair_distinct=0,pair_probes=0,pair_opportunity=0;
    };
    bool enabled=perf_on();
    // Index zero is a round aborted before a verification width was selected.
    std::array<Width,DflyDrafter::kMaxK+2> widths{};
    struct Round {
        DflyPerfScope& perf;
        std::chrono::steady_clock::time_point start;
        int actual_width=0;
        double elapsed=-1;
        DflyRoundOutcome outcome=DflyRoundOutcome::incomplete;
        Width& width() {return perf.widths[(std::size_t)actual_width];}
        void stop_clock() {if(perf.enabled && elapsed<0)elapsed=ms_since(start);}
        ~Round() {
            if(perf.enabled) {
                stop_clock();
                width().accounting.finish(outcome,elapsed);
            }
        }
    };
    ~DflyPerfScope() {
        if(!enabled)return;
        for(std::size_t i=0;i<widths.size();++i) {
            const auto& w=widths[i]; if(!w.accounting.rounds)continue;
            const auto& a=w.accounting;
            const auto u=[](uint64_t x){return static_cast<unsigned long long>(x);};
            std::fprintf(stderr,
                "HY4_PERF_DFLY_WIDTH width=%zu rounds=%llu completed=%llu incomplete=%llu cancelled=%llu "
                "verify_attempts=%llu verifies=%llu rows=%llu attempted_rows=%llu rewinds=%llu "
                "total_round_ms=%.3f emit_calls=%llu emit_continue=%llu "
                "committed_rows=%llu output_tokens=%llu accepted=%llu gate_probes=%llu "
                "propose_ms=%.3f verify_ms=%.3f rewind_ms=%.3f promotion_ms=%.3f "
                "verify_expert_h2d=%llu verify_resident_h2d=%llu verify_resident_d2h=%llu "
                "rewind_expert_h2d=%llu rewind_resident_h2d=%llu rewind_resident_d2h=%llu "
                "window_layers=%llu window_entries=%llu window_unique=%llu dma_jobs=%llu "
                "hits=%llu misses=%llu cpu_unique=%llu cpu_rows=%llu cpu_wall_ms=%.3f "
                "copy_wall_ms=%.3f cpu_wait_ms_est=%.3f pcie_wait_ms_est=%.3f plan_wait_ms_est=%.3f plan_wait_measured_layers=%llu "
                "width_split_probes=%llu w1_broadcast_layers=%llu "
                "exec_eager=%llu exec_warmup=%llu exec_instantiate=%llu exec_replay=%llu exec_retry=%llu "
                "supply_regular=%llu supply_offload=%llu supply_l2_cold=%llu supply_l2_warm=%llu "
                "joint_timing_samples=%llu pair_baseline=%llu pair_source=%llu pair_distinct=%llu pair_probes=%llu pair_opportunity=%llu l2_hits=%llu l2_read_d2d=%llu l2_fills=%llu l2_write_d2d=%llu l2_evicted=%llu\n",
                i,u(a.rounds),u(a.completed),u(a.incomplete),u(a.cancelled),
                u(w.attempts),u(w.verifies),u(w.verifies*i),u(w.attempts*i),u(w.rewinds),
                a.total_round_ms,u(a.emitted_calls),u(a.emit_continue),
                u(w.committed),u(w.outputs),u(w.accepted),u(w.probes),
                w.propose_ms,w.verify_ms,w.rewind_ms,w.promotion_ms,
                u(w.verify.expert_bytes),u(w.verify.resident_miss_h2d),u(w.verify.resident_eviction_d2h),
                u(w.rewind.expert_bytes),u(w.rewind.resident_miss_h2d),u(w.rewind.resident_eviction_d2h),
                u(w.verify.window_layers),u(w.verify.window_entries),u(w.verify.window_unique),u(w.verify.transfers),
                u(w.verify.hits),u(w.verify.misses),u(w.supply.cpu_unique),u(w.supply.cpu_rows),w.supply.cpu_wall_ms,
                w.supply.copy_wall_ms,w.supply.cpu_wait_ms_est,w.supply.pcie_wait_ms_est,w.supply.plan_wait_ms_est,u(w.supply.plan_wait_measured_layers),
                u(w.supply.width_probes),u(w.supply.w1_broadcast_layers),
                u(w.execution[int(DflyExec::eager)]),u(w.execution[int(DflyExec::warmup)]),
                u(w.execution[int(DflyExec::instantiate)]),u(w.execution[int(DflyExec::replay)]),
                u(w.execution[int(DflyExec::retry)]),
                u(w.sources[int(DflySupply::regular)]),u(w.sources[int(DflySupply::offloaded)]),
                u(w.sources[int(DflySupply::l2_cold)]),u(w.sources[int(DflySupply::l2_warm)]),
                u(w.timing_samples),u(w.pair_baseline),u(w.pair_source),u(w.pair_distinct),u(w.pair_probes),u(w.pair_opportunity),
                u(w.supply.l2_hits),u(w.supply.l2_read),
                u(w.supply.l2_fills),u(w.supply.l2_write),u(w.supply.l2_evicted));
        }
    }
};

// Override width-policy inputs only when running the diagnostic round sequence.
struct KSeq {
    std::vector<int> ks;
    bool ok = true;
    int at(long i) const { return ks[(std::size_t) (i % (long) ks.size())]; }
};
KSeq parse_k_seq(const char* name) {
    KSeq r;
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return r;
    const std::string s(v);
    std::size_t i = 0;
    while (i <= s.size()) {
        const std::size_t j = std::min(s.find(',', i), s.size());
        const std::string t = s.substr(i, j - i);
        char* end = nullptr;
        const long k = std::strtol(t.c_str(), &end, 10);
        if (t.empty() || end != t.c_str() + t.size() || k < 0 || k > DflyDrafter::kMaxK) { r.ok = false; return r; }
        r.ks.push_back((int) k);
        i = j + 1;
    }
    return r;
}
const KSeq& forced_k_seq() { static const KSeq s = parse_k_seq("STRATA_HY4_FLASH_DFLY_K_SEQ"); return s; }
const KSeq& forced_kv_seq() { static const KSeq s = parse_k_seq("STRATA_HY4_FLASH_DFLY_KV_SEQ"); return s; }

}  // namespace

const char* dfly_finish_name(DflyFinish f) {
    switch (f) {
    case DflyFinish::stop: return "stop";
    case DflyFinish::length: return "length";
    case DflyFinish::nonfinite: return "nonfinite";
    case DflyFinish::cancel: return "cancel";
    case DflyFinish::error: return "error";
    case DflyFinish::restart_worker: return "restart_worker";
    }
    return "?";
}

bool dfly_runtime_init(DflyRuntime& rt, const Geometry& g, std::string& err) {
    rt.joint_costs.reset();
    rt.pair_costs.reset();
    rt.cost_residency=nullptr;
    const int n_blk = (int) g.layers.size() - g.n_mtp_blocks;
    for (DflyCapture* c : {&rt.tail, &rt.win}) {
        c->sel_blocks.clear();
        for (int b = 0; b < n_blk; ++b)
            if (g.layers[(std::size_t) b].attention != Attention::Sliding) c->sel_blocks.push_back(b);
    }
    rt.tail.mode = DflyCapture::Mode::prefill_tail;
    rt.win.mode = DflyCapture::Mode::verify_window;
    return rt.tail.init(g, 1, err) && rt.win.init(g, DflyDrafter::kMaxK + 1, err);
}

DflyFinish dfly_generate(const std::string& gguf, const Geometry& g, const std::string& pack,
                         const ForwardOptions& fo, DenseResidency& dense, KvCache& cache, DflyRuntime& rt,
                         const DflyRequest& req, std::vector<int32_t>& produced, DflyStats& st, std::string& err) {
    produced.clear();
    st = DflyStats{};
    st.reach.assign((std::size_t) DflyDrafter::kMaxK, 0);
    st.hit.assign((std::size_t) DflyDrafter::kMaxK, 0);
    st.k_rounds.assign((std::size_t) DflyDrafter::kMaxK + 1, 0);
    // A failure after the target may have been written: drop any pending proposal, force the target back to a
    // clean state, and never publish what the failed step produced.
    const auto fail = [&](const std::string& why) {
        rt.drafter.drop_pending();
        rt.trusted = false;
        rt.joint_costs.reset();
        rt.pair_costs.reset();
        std::string e2;
        const DflyResetResult rr = dfly_abort_reset(dense, cache, e2);
        if (rr == DflyResetResult::clean) {
            err = why + " (the target was reset)";
            return DflyFinish::error;
        }
        err = why + "; the reset failed too (" + e2 + ") - restart the worker";
        return DflyFinish::restart_worker;
    };

    // ---- what this request may be
    if (req.prompt == nullptr || req.prompt->empty()) { err = "dfly: an empty prompt"; return DflyFinish::error; }
    if (req.max_new < 1) { err = "dfly: max_new must be >= 1"; return DflyFinish::error; }
    if (req.k_max < 1 || req.k_max > DflyDrafter::kMaxK) {
        err = "dfly: k_max must be 1.." + std::to_string(DflyDrafter::kMaxK);
        return DflyFinish::error;
    }
    const KSeq& kseq = forced_k_seq();
    const KSeq& kvseq = forced_kv_seq();
    if (!kseq.ok || !kvseq.ok) {
        err = "dfly: STRATA_HY4_FLASH_DFLY_K_SEQ / _KV_SEQ must be a comma list of 0.." + std::to_string(DflyDrafter::kMaxK);
        return DflyFinish::error;
    }
    // The confidence window's experiment overrides, read only when it is on.
    DflyGateConfig gcfg;
    if (req.window == DflyWindow::confidence) {
        std::string perr;
        const char* gv = std::getenv("STRATA_HY4_FLASH_DFLY_GATE");
        if (gv != nullptr && !dfly_gate_config_parse(gv, gcfg, perr)) {
            err = "dfly: STRATA_HY4_FLASH_DFLY_GATE: " + perr;
            return DflyFinish::error;
        }
    }
    static const bool explore_option=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_DFLY_EXPLORE");
        return e && std::atoi(e)!=0;
    }();
    const bool explore=explore_option && req.window==DflyWindow::confidence &&
                       kseq.ks.empty() && kvseq.ks.empty();
    DflyPerfScope perf;
    if (!rt.trusted && cache.len != 0) {
        err = "dfly: the cache is not trusted after an earlier failure; start from position 0";
        return DflyFinish::error;
    }
    if (kv_format(cache) == kKvF32) { err = "dfly: needs F16 or Q8_0 KV"; return DflyFinish::error; }
    const std::vector<int32_t>& prompt = *req.prompt;
    const int N = (int) prompt.size();
    const int reuse = cache.len;
    const int kp = g.idx_kpool > 0 ? g.idx_kpool : 1;
    if (reuse < 0 || reuse >= N || reuse % kp != 0) {
        err = "dfly: a reused prefix must be a multiple of " + std::to_string(kp) + " and shorter than the prompt (" +
              std::to_string(reuse) + " of " + std::to_string(N) + ")";
        return DflyFinish::error;
    }
    rt.trusted = true;
    if (N + req.max_new > cache.max_tokens) {
        err = "dfly: prompt + max_new exceeds the " + std::to_string(cache.max_tokens) + " reserved positions";
        return DflyFinish::error;
    }
    const int64_t vocab = g.vocab_size;
    const auto is_stop = [&](int32_t t) {
        return req.stop_tokens != nullptr &&
               std::find(req.stop_tokens->begin(), req.stop_tokens->end(), t) != req.stop_tokens->end();
    };
    Sampler host_sampler(req.sampler);
    const auto pick = [&](const float* row, const std::vector<int32_t>& h) -> int64_t {
        return req.pick ? req.pick(row, h) : host_sampler.pick(row, vocab, h);
    };
    std::vector<int32_t> history = prompt;
    std::vector<float> lg;
    const float* dlg = nullptr;   // the pass's logits on the device, with `device_logits`
    // Row j of the last pass's logits, where `pick` and `emit` want it.
    const auto row_of = [&](std::size_t j) -> const float* {
        return req.device_logits ? dlg + j * (std::size_t) vocab : lg.data() + j * (std::size_t) vocab;
    };

    // ---- the prompt, chunked EXACTLY as the caller's plain path does, so the cache and the first row are the
    // same: whole chunks while more than a chunk is left, then the rest with logits and the tail capture.
    const auto t_pf = std::chrono::steady_clock::now();
    const auto before_prompt=dense.offload;
    const int chunk = prefill_chunk_max();
    int done = reuse;
    while (done < N) {
        int end=std::min(done+chunk,N);
        if (req.prompt_chunk_end) end=req.prompt_chunk_end(done,end);
        if (end>=N) break;
        if (req.should_stop && req.should_stop()) return DflyFinish::cancel;   // the cache holds [0, done)
        const std::vector<int32_t> part(prompt.begin() + done, prompt.begin() + end);
        ForwardOptions co = fo;
        co.history = &history;
        co.want_logits = false;
        if (req.tail_last_row_only) co.logits_last_only = true;   // serve's plain chunks: the head runs one row
        co.dfly = nullptr;
        co.checkpoint_capture = req.prompt_capture;
        co.exact_columns = false;
        bool cancelled = false;
        co.cancel = req.should_stop;
        co.cancelled_out = &cancelled;
        if (!forward_prefill(gguf, g, pack, part, lg, err, co)) {
            if (cancelled) return DflyFinish::cancel;
            return fail("dfly: prompt chunk at " + std::to_string(done) + ": " + err);
        }
        done = end;
        ++st.prompt_passes;
        st.prompt_rows=uint64_t(done-reuse);
        if (req.on_prompt_chunk) req.on_prompt_chunk(done, N);
    }
    if (req.should_stop && req.should_stop()) return DflyFinish::cancel;   // before any output, as the plain loops
    const std::vector<int32_t> rest(prompt.begin() + done, prompt.end());
    const bool tail_one_row = req.tail_last_row_only || (int) rest.size() > kGemmT;
    {
        ForwardOptions co = fo;
        co.history = &history;
        co.want_logits = true;
        co.logits_last_only = tail_one_row;
        co.device_logits_out = req.device_logits ? &dlg : nullptr;
        co.dfly = &rt.tail;
        co.checkpoint_capture = req.prompt_capture;
        co.exact_columns = false;
        bool cancelled = false;
        co.cancel = req.should_stop;
        co.cancelled_out = &cancelled;
        rt.tail.mode = DflyCapture::Mode::prefill_tail;
        if (!forward_prefill(gguf, g, pack, rest, lg, err, co)) {
            if (cancelled) return DflyFinish::cancel;
            return fail("dfly: the prompt's last chunk: " + err);
        }
        if (!rt.tail.valid || (req.device_logits && dlg == nullptr))
            return fail("dfly: the prompt's last chunk: " + err);
        if (req.on_prompt_tail) req.on_prompt_tail(N);
    }
    ++st.prompt_passes;
    st.prompt_rows=uint64_t(N-reuse);
    st.prompt_offload=offload_since(before_prompt,dense.offload);
    if (req.should_stop && req.should_stop()) return DflyFinish::cancel;
    st.prefill_ms = ms_since(t_pf);
    const float* first_row = row_of(tail_one_row ? 0 : rest.size() - 1);

    // ---- the drafter, once the target is warm: the expert tier has been sized from the VRAM that was free.
    // Checked before anything is output, so a request that cannot draft fails without a partial answer.
    static const bool no_window = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_NO_WINDOW");
        return v && std::atoi(v) != 0;
    }();
    const bool complete_tier=dense_experts_complete(dense);
    const char* ae=std::getenv("STRATA_HY4_FLASH_ASYNC_MOE");
    const char* pe=std::getenv("STRATA_DF_PDL");
    const bool available=expert_window_enabled() && !(ae && !std::atoi(ae)) &&
        !(pe && std::atoi(pe)) && g.top_k==16 && g.idx_kpool==4;
    if(const char* why=dfly_deferred_path_error(fo.dfly_defer_expert_promotion,complete_tier,no_window,available))
        return fail(std::string("dfly: ")+why); // before any draw or emitted token
    const bool offload_verify = !no_window && !complete_tier;
    const bool paired=explore && offload_verify && available && dense_dfly_pair_supported(dense);
    static const bool pair_trials=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_DFLY_JOINT_SPLIT");
        return !e || std::atoi(e)!=0;
    }();
    if(explore) {
        const unsigned mode=unsigned(offload_verify)|(unsigned(fo.dfly_defer_expert_promotion)<<1)|
            (unsigned(fo.decode_graphs)<<2)|(unsigned(req.device_logits)<<3)|
            (unsigned(fo.resident_experts_full_ram)<<4)|(unsigned(fo.gpu_mode)<<5)|(unsigned(paired)<<8);
        if(!rt.joint_costs || rt.cost_residency!=&dense || rt.cost_target!=gguf || rt.cost_draft!=req.draft_path ||
           rt.cost_tier_bytes!=dense.tier_bytes || rt.cost_slots!=dense.tier_slots || rt.cost_mode!=mode) {
            rt.joint_costs=std::make_unique<DflyAdaptiveCosts>();
            rt.pair_costs=paired?std::make_unique<DflyPairTable>():nullptr;
            rt.cost_residency=&dense;
            rt.cost_target=gguf;rt.cost_draft=req.draft_path;
            rt.cost_tier_bytes=dense.tier_bytes;rt.cost_slots=dense.tier_slots;rt.cost_mode=mode;
        }
    }
    if (offload_verify && !expert_window_enabled()) {
        err = "dfly: a partial expert tier requires the offload verification window "
              "(STRATA_HY4_FLASH_WINDOW=1, STRATA_HY4_FLASH_ASYNC_MOE=1, STRATA_DF_PDL=0)";
        return DflyFinish::error;
    }
    if (!rt.drafter.loaded() && !rt.drafter.load(req.draft_path, g, err)) return DflyFinish::error;

    if (req.k_max > rt.drafter.max_drafts()) {
        err = "dfly: --draft-max exceeds the GGUF block size minus the anchor";
        return DflyFinish::error;
    }

    // ---- the first output, from the prompt's last row; it is output but not yet in the cache. Picked BEFORE
    // the drafter is bound: device logits are only valid until the next device work on the target.
    const int64_t first = pick(first_row, history);
    if (first < 0) { err = "dfly: the prompt's logits are not all finite"; return DflyFinish::nonfinite; }
    int32_t xa = (int32_t) first;
    history.push_back(xa);
    produced.push_back(xa);
    if (req.emit && !req.emit(xa, first_row)) return DflyFinish::cancel;
    if (is_stop(xa)) return DflyFinish::stop;
    if ((int) produced.size() >= req.max_new) return DflyFinish::length;
    if (!rt.drafter.bound() && !rt.drafter.bind(dense, cache, err)) return DflyFinish::error;
    const std::array<int, 5> layers = rt.drafter.target_layers();
    int a = N;
    DflyContext ctx;
    if (!dfly_context_from_capture(rt.tail, 0, layers, ctx, err)) return fail("dfly: " + err);

    DflyConfidenceGate gate(gcfg,&rt.verify_costs,explore,explore?rt.joint_costs.get():nullptr,
                            paired?rt.pair_costs.get():nullptr,pair_trials);
    const auto t_dec = std::chrono::steady_clock::now();
    int32_t draft[DflyDrafter::kMaxK];
    float conf[DflyDrafter::kMaxK];
    long round_index = 0;
    // Adaptive backoff on tight/offload GPUs: default K=3 (4-row pass) when experts live in RAM
    // vs full K=k_max (5..7) when experts fit in VRAM, and throttle down if acceptance drops.
    double ema_accept = 1.0;
    DflyExploreCap explore_cap(req.k_max);
    int backoff_cap = offload_verify ? std::min(req.k_max, 3) : req.k_max;
    for (;;) {
        if (req.should_stop && req.should_stop()) { st.decode_ms = ms_since(t_dec); return DflyFinish::cancel; }
        if (cache.len != a || (int) history.size() != a + 1 || ctx.source_pos != a - 1)
            return fail("dfly: internal state out of step at " + std::to_string(a));
        const auto t_round = std::chrono::steady_clock::now();
        const int remaining = req.max_new - (int) produced.size();
        DflyPerfScope::Round perf_round{perf,t_round};
        const int eff_max = offload_verify ? (explore ? explore_cap.cap() : std::min(req.k_max,backoff_cap)) : req.k_max;
        int cap = std::min(eff_max, remaining - 1);
        // One indexer plan for the whole window; otherwise shorten it (a = 2047 drafts nothing).
        while (cap > 0 && indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, 1).engaged !=
                              indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, cap + 1).engaged)
            --cap;
        // The legal maximum is cap; every window drafts all of it (the test hook may draft less).
        int k = cap;
        if (!kseq.ks.empty()) k = std::min(cap, kseq.at(round_index));
        bool fell_back = false;
        double propose_ms = 0.0;
        if (k > 0) {
            const auto tp = std::chrono::steady_clock::now();
            const DflyResult r = rt.drafter.propose(xa, a, ctx, k, draft, conf, err);
            propose_ms = ms_since(tp);
            st.propose_ms += propose_ms;
            if (r == DflyResult::safe_fallback) {
                ++st.fallbacks;
                if (log_on()) std::fprintf(stderr, "DFLY fallback a=%d: %s\n", a, err.c_str());
                k = 0;
                fell_back = true;
            } else if (r != DflyResult::ok) {
                if(perf.enabled)perf_round.width().propose_ms+=propose_ms;
                return fail("dfly: propose at " + std::to_string(a) + " (" + dfly_result_name(r) + "): " + err);
            }
        }
        // How many of the k drafts the verify takes: all of them, or the confidence gate's (or the hook's) prefix.
        int kv = k;
        if(explore)gate.position(a);
        const bool comparable=k==eff_max;
        if (k > 0 && !kvseq.ks.empty()) kv = std::min(k, kvseq.at(round_index));
        else if (k > 0 && req.window == DflyWindow::confidence) kv = gate.choose(conf, k, comparable);
        const bool probed=explore && k>0 && gate.probed();
        ++round_index;
        const int w = kv + 1;
        perf_round.actual_width=w;
        auto& width=perf_round.width();
        if(perf.enabled) {
            width.propose_ms+=propose_ms;
            width.probes+=probed?1u:0u;
        }
        std::vector<int32_t> inputs{xa};
        for (int j = 0; j < kv; ++j) inputs.push_back(draft[j]);
        // The verify consumes the proposal: the same anchor and context, a prefix of the rows it wrote.
        if (k > 0 && !rt.drafter.consume_pending(a, w, ctx.generation, err))
            return fail("dfly: the verify does not match the pending proposal: " + err);

        // ---- the verify: one exact pass, every row's logits, the window captured
        ForwardOptions co = fo;
        co.history = &history;   // the committed sequence; the window's own tokens come from `inputs`
        co.want_logits = true;
        co.logits_last_only = false;
        co.device_logits_out = req.device_logits ? &dlg : nullptr;
        co.dfly = &rt.win;
        DflyTimingSample verify_execution;
        co.dfly_timing=(explore || perf.enabled)?&verify_execution:nullptr;
        // The paired policy allows bounded numeric calibration even on a
        // rare width/whole-pair trial. Such measurements are not used to
        // compare the pair's steady throughput. The independent policy
        // retains the historical exclusive outer/inner probe schedule.
        co.dfly_coordinate_split=explore;
        co.dfly_split_probe=explore && comparable && !fell_back &&
                            (paired?gate.pair_decision().allows_numeric_probe():!probed) && k>0 &&
                            kseq.ks.empty() && kvseq.ks.empty();
        if(paired) {
            co.dfly_pair_split=k>0?gate.pair_decision().split:DflyPairSplit::baseline;
            co.dfly_pair_exec=gate.pair_execution();
        }
        // With offloaded experts use the target's ordinary speculative verification window.
        // The capture still records all candidate rows for Dfly's next proposal and rewind.
        co.speculative = offload_verify;
        co.decode_equivalent = offload_verify;
        co.exact_columns = true;
        rt.win.mode = DflyCapture::Mode::verify_window;
        dlg = nullptr;
        // Even a one-row (anchor-only) verify can commit zero rows after a
        // nonfinite pick, or cancellation with deferred expert promotion.
        // Journal every width before [a,a+w) overwrites physical SWA slots.
        if (cache.has_rings() && !kv_cache_swa_snapshot(cache, a, w, nullptr))
            return fail("dfly: SWA ring snapshot failed at " + std::to_string(a));
        const auto tv = std::chrono::steady_clock::now();
        const auto before_verify=dense.offload;
        // The preceding prompt/verify+rewind finished successfully and the
        // supply worker drained. Never read its ordinary counters if poisoned.
        const bool before_supply_valid=perf.enabled && !forward_requires_restart(dense);
        const auto before_supply=before_supply_valid?forward_window_perf(dense):WindowPerfCounters{};
        const double before_promotion=dense.deferred_expert_promotion_ms;
        if(perf.enabled)++width.attempts;
        const bool ok = [&] {
            try {return forward_prefill(gguf,g,pack,inputs,lg,err,co);}
            catch(...) {
                // A failed/throwing forward need not have drained the worker.
                // Keep attempted timing only; the round destructor records the
                // incomplete outcome without touching target/supply state.
                if(perf.enabled)width.verify_ms+=ms_since(tv);
                throw;
            }
        }();
        const double verify_ms = ms_since(tv);
        st.verify_ms += verify_ms;
        const bool rows = req.device_logits ? dlg != nullptr : lg.size() >= (std::size_t) w * (std::size_t) vocab;
        const bool verified=ok && rt.win.valid && rows;
        if(perf.enabled)width.verify_ms+=verify_ms;
        // A false/throwing pass may return while the supply worker still owns
        // its counters; fail/reset itself is not a successful drain either.
        if(!verified)return fail("dfly: verify at "+std::to_string(a)+" (w "+std::to_string(w)+"): "+err);

        const auto after_verify=dense.offload;
        if(perf.enabled) {
            ++width.verifies;
            ++width.execution[int(verify_execution.execution)];
            ++width.sources[int(verify_execution.supply)];
            width.pair_baseline+=verify_execution.pair_split==DflyPairSplit::baseline;
            width.pair_source+=verify_execution.pair_split==DflyPairSplit::source_fit;
            width.pair_distinct+=verify_execution.pair_distinct;
            width.pair_opportunity+=verify_execution.pair_opportunity;
            width.pair_probes+=paired && probed;
            accumulate_offload(width.verify,offload_since(before_verify,after_verify));
        }
        if(before_supply_valid) {
            const auto after_supply=forward_window_perf(dense);
            auto& d=width.supply;
            d.cpu_unique+=after_supply.cpu_unique-before_supply.cpu_unique;
            d.cpu_rows+=after_supply.cpu_rows-before_supply.cpu_rows;
            d.width_probes+=after_supply.width_probes-before_supply.width_probes;
            d.w1_broadcast_layers+=after_supply.w1_broadcast_layers-before_supply.w1_broadcast_layers;
            d.l2_hits+=after_supply.l2_hits-before_supply.l2_hits;
            d.l2_read+=after_supply.l2_read-before_supply.l2_read;
            d.l2_fills+=after_supply.l2_fills-before_supply.l2_fills;
            d.l2_write+=after_supply.l2_write-before_supply.l2_write;
            d.l2_evicted+=after_supply.l2_evicted-before_supply.l2_evicted;
            d.cpu_wall_ms+=after_supply.cpu_wall_ms-before_supply.cpu_wall_ms;
            d.copy_wall_ms+=after_supply.copy_wall_ms-before_supply.copy_wall_ms;
            d.cpu_wait_ms_est+=after_supply.cpu_wait_ms_est-before_supply.cpu_wait_ms_est;
            d.pcie_wait_ms_est+=after_supply.pcie_wait_ms_est-before_supply.pcie_wait_ms_est;
            d.plan_wait_ms_est+=after_supply.plan_wait_ms_est-before_supply.plan_wait_ms_est;
            d.plan_wait_measured_layers+=after_supply.plan_wait_measured_layers-before_supply.plan_wait_measured_layers;
        }

        const auto rewind=[&](int keep) {
            const auto t=std::chrono::steady_clock::now();
            if(!dfly_rewind(dense,cache,rt.win,keep,err))return false;
            const double rewind_ms=ms_since(t);
            const double promotion_ms=dense.deferred_expert_promotion_ms-before_promotion;
            st.rewind_ms+=rewind_ms;
            st.promotion_ms+=promotion_ms;
            if(perf.enabled) {
                ++width.rewinds;
                width.committed+=uint64_t(keep-a);
                width.rewind_ms+=rewind_ms;
                width.promotion_ms+=promotion_ms;
                accumulate_offload(width.rewind,offload_since(after_verify,dense.offload));
            }
            accumulate_offload(st.verify_offload,offload_since(before_verify,dense.offload));
            ++st.verify_passes;st.verify_rows+=uint64_t(w);
            return true;
        };
        if (fo.dfly_defer_expert_promotion && req.should_stop && req.should_stop()) {
            if (!rewind(a)) return fail("dfly: cancelled verify rollback: " + err);
            rt.drafter.drop_pending();
            perf_round.outcome=DflyRoundOutcome::cancelled;
            st.decode_ms = ms_since(t_dec);
            return DflyFinish::cancel;
        }

        // ---- row by row: sample-and-match. Each pick sees the picks before it in `history`, as the plain path's
        // would; a row past a pick that differs from its draft is never read.
        std::vector<int32_t> out;
        int m = 0, r = 0;
        DflyFinish fin = DflyFinish::error;
        bool finished = false;
        for (int j = 0; j < w; ++j) {
            const int64_t y = pick(row_of((std::size_t) j), history);
            if (y < 0) { fin = DflyFinish::nonfinite; finished = true; break; }
            const bool match = j < kv && y == draft[j];
            out.push_back((int32_t) y);
            history.push_back((int32_t) y);
            ++m;
            if (match) ++r;
            if (is_stop((int32_t) y)) { fin = DflyFinish::stop; finished = true; break; }
            if ((int) produced.size() + m >= req.max_new) { fin = DflyFinish::length; finished = true; break; }
            if (!match) break;   // the correction, or the bonus when j == kv
        }
        if (fo.dfly_defer_expert_promotion && req.should_stop && req.should_stop()) {
            if (!rewind(a)) return fail("dfly: cancelled verify rollback: " + err);
            rt.drafter.drop_pending();
            perf_round.outcome=DflyRoundOutcome::cancelled;
            st.decode_ms = ms_since(t_dec);
            return DflyFinish::cancel;
        }
        const int new_len = a + m;
        if (!rewind(new_len))
            return fail("dfly: rewind from " + std::to_string(a + w) + " to " + std::to_string(new_len) + ": " + err);
        const double round_ms = ms_since(t_round);
        // Only a round that ran what the window chose teaches it; a fallback paid for a proposal it did not use,
        // and a forced (test hook) round was not the window's choice.
        const bool train_gate=req.window==DflyWindow::confidence && k>0 && !fell_back &&
                              kseq.ks.empty() && kvseq.ks.empty();
        if(train_gate && !explore)
            gate.observe(conf,kv,m,r,round_ms-propose_ms,round_ms,comparable && !finished);
        if(perf.enabled)width.accepted+=uint64_t(r);

        // ---- committed: only now statistics and output (`history` took each pick as it was made)
        st.drafted += k;
        if (kv < k) ++st.gated;
        if (kv > 0) {
            ++st.rounds;
            st.offered += kv;
            st.accepted += r;
            st.round_outputs += m;
            ++st.kr[{kv, r}];
            ema_accept = 0.85 * ema_accept + 0.15 * ((double) r / (double) kv);
            if (offload_verify && req.window == DflyWindow::fixed) {
                if (ema_accept < 0.25 && backoff_cap > 1) --backoff_cap;
                else if (ema_accept > 0.55 && backoff_cap < req.k_max) ++backoff_cap;
            }
            for (int i = 0; i < std::min(kv, m); ++i) {
                ++st.reach[(std::size_t) i];
                if (i < r) ++st.hit[(std::size_t) i];
            }
        } else {
            ++st.ar_steps;
            if (k > 0) ++st.kv0_chosen;
        }
        ++st.k_rounds[(std::size_t) kv];
        if (log_on()) {
            // After verify=: the legal cap and what limited it, why kv is what it is, the drafter's confidence per
            // drafted slot (k of them; the verify took w - 1) and the round's wall time.
            char cs[64] = "-";
            int o = 0;
            for (int j = 0; j < k && o < (int) sizeof cs - 8; ++j)
                o += std::snprintf(cs + o, sizeof cs - (std::size_t) o, j ? ",%.4f" : "%.4f", (double) conf[j]);
            const char* lim = cap == req.k_max ? "max" : (remaining - 1 <= cap ? "budget" :
                               (cap==eff_max?"ceiling":"boundary"));
            const char* why = fell_back                                ? "fallback"
                              : !kseq.ks.empty() || !kvseq.ks.empty()  ? "seq"
                              : probed                                 ? "probe"
                              : kv < k                                 ? "gate"
                              : req.window != DflyWindow::fixed        ? "policy"
                                                                       : "fixed";
            std::fprintf(stderr, "DFLY a=%d k=%d w=%d m=%d r=%d fin=%s propose=%.2fms verify=%.2fms cap=%d lim=%s "
                         "why=%s conf=%s round=%.2fms\n", a, k, w, m, r, finished ? dfly_finish_name(fin) : "-",
                         propose_ms, verify_ms, cap, lim, why, cs, round_ms);
        }
        if (m > 0) {
            a = new_len;
            xa = out.back();
            if (!finished && !dfly_context_from_capture(rt.win, m - 1, layers, ctx, err)) return fail("dfly: " + err);
        }
        // Whole engine round, including SWA journal, sampler, rewind and
        // new capture context; output sinks may block independently.
        const double engine_round_ms=explore?ms_since(t_round):round_ms;
        if(train_gate && explore && !paired) {
            gate.observe(conf,kv,m,r,engine_round_ms-propose_ms,engine_round_ms,
                         comparable && !finished,&verify_execution);
            if(perf.enabled && comparable && !finished && verify_execution.comparable())++width.timing_samples;
        }
        if(explore && !paired && offload_verify && !fell_back && verify_execution.comparable()) {
            explore_cap.regime(4u*unsigned(verify_execution.execution)+unsigned(verify_execution.supply));
            explore_cap.observe(kv,m,r,engine_round_ms,comparable && !finished);
        }
        perf_round.stop_clock();
        for (int j = 0; j < m; ++j) {
            produced.push_back(out[(std::size_t) j]);
            if(perf.enabled)++width.outputs;
            if(req.emit) {
                const bool continued=req.emit(out[(std::size_t) j],row_of((std::size_t) j));
                if(perf.enabled)width.accounting.emit(continued);
                if(!continued) {
                    perf_round.outcome=DflyRoundOutcome::cancelled;
                    st.decode_ms=ms_since(t_dec);
                    return DflyFinish::cancel;
                }
            }
        }
        // A selected pair earns credit only after every output of this
        // continuing round passed the sink. Do not retry or learn from a
        // partially emitted/cancelled response.
        if(paired && train_gate) {
            gate.observe(conf,kv,m,r,engine_round_ms-propose_ms,engine_round_ms,
                         comparable && !finished,&verify_execution);
            if(perf.enabled && comparable && !finished && verify_execution.comparable() &&
               verify_execution.pair_split==co.dfly_pair_split &&
               verify_execution.pair_split!=DflyPairSplit::none)++width.timing_samples;
            explore_cap.observe_pair(kv,m,r,engine_round_ms,comparable && !finished,gate.pair_decision(),verify_execution);
            if(log_on()) {
                const auto& d=gate.pair_decision();
                std::fprintf(stderr,"HY4_DFLY_PAIR width=%d requested=%s actual=%s probe=%d focus_turn=%u numeric_allowed=%d split_changed=%d split_opportunity=%d "
                    "exec=%u supply=%u confidence_bin=%u baseline_ms_per_token=%.3f source_ms_per_token=%.3f "
                    "live_baseline_ms=%.3f live_source_ms=%.3f confirmed_baseline_changes=%u confirmed_source_changes=%u "
                    "expected_tokens=%.3f round_ms=%.3f output_tokens=%d\n",
                    w,dfly_pair_split_name(co.dfly_pair_split),dfly_pair_split_name(verify_execution.pair_split),
                    int(d.probe),d.focus_turns,int(d.allows_numeric_probe()),int(verify_execution.pair_distinct),int(verify_execution.pair_opportunity),
                    unsigned(verify_execution.execution),
                    unsigned(verify_execution.supply),DflyPairBucket::band(kv,d.expected),
                    d.baseline_ms_per_token,d.source_ms_per_token,d.live_baseline_ms,d.live_source_ms,
                    d.baseline_changes,d.source_changes,d.expected,
                    engine_round_ms,m);
            }
        }
        if(!finished || fin!=DflyFinish::nonfinite)perf_round.outcome=DflyRoundOutcome::complete;
        if (finished) {
            st.decode_ms = ms_since(t_dec);
            if (fin == DflyFinish::nonfinite) err = "dfly: the logits are not all finite at position " + std::to_string(a + 1);
            return fin;
        }
    }
}

}  // namespace strata::hy4_flash
