// Included inside ExpertSlices: one owner of the existing expert cache metadata.
// The T1 worker is drained before a window is submitted, and vice versa.
struct WindowLayer {
    WindowMailbox* host=nullptr;
    WindowExperts device;
    cpu::NativeFmt cpu_fmt{};
    uint64_t base[3]={}; std::size_t stride[3]={};
    int block=-1, pool=-1;
    std::atomic<uint32_t> served{0};
    int32_t last_ids[kWindowEntries]={};
    int last_tokens=0;
    DeferredWindowRoutes<kWindowTokens,kWindowTopK> deferred_routes;
    struct FitSample {
        bool ready=false,l2=false,wait_valid=false,endpoint_probe=false,numeric_probe=false;
        int cpu_rows=0,gpu_jobs=0,fills=0;
        WindowSupplierWork work{};
        double cpu_ms=0,copy_ms=0,cpu_wait=0,supplier_wait=0;
    } fit_sample;
    ~WindowLayer() {
        if(device.index)cudaFree(device.index);
        if(host)cudaFreeHost(host);
    }
};
bool window_perf_enabled() {
    static const bool on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_PERF_STATS");
        return e&&std::atoi(e)!=0;
    }();
    return on;
}
bool window_cold_first_enabled() {
    static const bool on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_HOT_CPU_COLD_FIRST");
        return e&&std::atoi(e)!=0;
    }();
    return on;
}
static bool window_width_balance_enabled() {
    static const bool on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_WIDTH_BALANCE");
        const char* balance=std::getenv("STRATA_HY4_FLASH_WINDOW_BALANCE");
        return e&&std::atoi(e)!=0 && (!balance||std::atoi(balance)!=0);
    }();
    return on;
}
struct WindowCpu {
    std::thread thread;
    std::mutex mutex;
    std::condition_variable cv;
    WindowLayer* pending=nullptr;
    uint32_t epoch=0;
    int count=0, tokens=0;
    struct Balance { int limit=0,samples=0,late=0; } balance[kWindowTokens+1];
    // Balance measured CPU and GPU branch times when assigning cache misses.
    strata::hy4_flash::PcieModel cost{};
    std::unique_ptr<WindowWidthFit[]> width_fits;
    WindowWidthFit& width_fit(int pool,int tokens,bool replay) noexcept {
        return width_fits[((std::size_t)pool*2+std::size_t(replay))*(kWindowTokens+1)+(std::size_t)tokens];
    }
    double cpu_ms=0;                 ///< the CPU branch of the layer in flight, written by the worker
    unsigned long long fits=0, solves=0;
    double cpu_total=0, pcie_total=0;        ///< the two branches' host-side durations, reported
    double cpu_stall=0, pcie_stall=0;        ///< and what the GPU actually waited out, which drives the fit
    CpuExperts::WindowJob jobs[kWindowEntries];
    float* host=nullptr;
    float* device=nullptr;
    size_t input_elements=0;
    unsigned long long experts=0, entries=0, mixed_windows=0;
    bool late=false;
    bool peer_mode=false;
    ~WindowCpu(){if(host)cudaFreeHost(host);}
};
struct Hy4FlashWindowExecutor {
    std::vector<std::unique_ptr<WindowLayer>> layers;
    Buf scratch;
    std::unique_ptr<WindowCpu> cpu;
    uint8_t* staging=nullptr;  // bounded host copy when file-page registration is unavailable
    std::thread worker;
    std::atomic<bool> stop{false}, active{false};
    std::atomic<bool> started{false};
    std::atomic<uint32_t> failed{0};
    int device=0, tokens=0;
    bool defer_heat=false;
    bool pending_heat=false;
    bool defer_admission=false;
    bool w1_broadcast=false;
    bool replay_fit=false,steady_fit=true,coordinated_split=false,split_probe_allowed=false,split_probed=false;
    bool split_cadence_eligible=false;
    DflyPairSplit pair_split=DflyPairSplit::none;
    bool pair_distinct=false,pair_opportunity=false;
    // Same native residency/configuration as width fits. Separate actual
    // eager/replay, L2 source state, and deferred admission regimes.
    WindowSupplierProbes<kWindowTokens+1> split_probes;
    unsigned split_supply=0;
    WindowSupplierProbeState& probe_state() {
        return split_probes.get(replay_fit,split_supply,defer_admission,tokens);
    }
    std::vector<int> split_layers;
    int split_target=-1;
    WindowPerfCounters perf{};
    DeferredStageOwnership<kMaxPools,kWindowStage> staged;
    uint64_t deferred_rounds=0, deferred_accepted_bytes=0, deferred_rejected_bytes=0;
    double deferred_promotion_ms=0;
    uint64_t deferred_promote_h2d=0, deferred_promote_d2d=0, deferred_promote_d2h=0;
    uint64_t deferred_admitted=0, deferred_evicted=0, deferred_denied=0;
    WindowRouteCounts deferred_counts{};
    double cycles_per_ms=0;   ///< the device clock, for the mailbox's stall counters
    unsigned long long windows=0, entries=0, unique=0, transfers=0, bytes=0;
    ~Hy4FlashWindowExecutor() { if(worker.joinable())std::terminate(); if(staging)cudaFreeHost(staging); }
} window_exec;

void window_fail(const char* why) {
    if(!window_exec.failed.exchange(1))std::fprintf(stderr,"HY4_FLASH_WINDOW_ERROR %s\n",why);
    for(auto& a:window_exec.layers)if(a)flag_store(&a->host->error,1);
}
bool drain_window() {
    if(!window_exec.worker.joinable())return true;
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    for(;;) {
        if(window_exec.failed.load())return false;
        bool pending=window_exec.active.load();
        for(auto& a:window_exec.layers)if(a && flag_load(&a->host->request)!=a->served.load())pending=true;
        if(!pending)return true;
        if(std::chrono::steady_clock::now()>until){window_fail("drain timeout");return false;}
        std::this_thread::yield();
    }
}
bool wait_window_layer(int il,uint32_t epoch) {
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    auto& a=*window_exec.layers[il];
    while(a.served.load()<epoch) {
        if(window_exec.failed.load())return false;
        if(std::chrono::steady_clock::now()>until){window_fail("request completion timeout");return false;}
        std::this_thread::yield();
    }
    return !window_exec.failed.load();
}
void stop_window() {
    if(!window_exec.worker.joinable() && !(window_exec.cpu && window_exec.cpu->thread.joinable()))return;
    if(!drain_window())window_fail("shutdown after failed window");
    window_exec.stop.store(true);
    for(auto& a:window_exec.layers)if(a)flag_store(&a->host->error,1);
    if (auto* c=window_exec.cpu.get()) {
        // Pair the stop predicate with the enqueue mutex to avoid a lost wakeup.
        { std::lock_guard<std::mutex> lock(c->mutex); c->cv.notify_all(); }
        if(c->thread.joinable())c->thread.join();
    }
    if(window_exec.worker.joinable())window_exec.worker.join();
    if(const auto* c=window_exec.cpu.get()) {
        std::fprintf(stderr,"HY4_FLASH_WINDOW_CPU_STATS layers=%llu unique_experts=%llu entries=%llu result_bytes=%llu\n",
                     c->mixed_windows,c->experts,c->entries,c->entries*c->input_elements/kWindowTokens*sizeof(float));
        std::fprintf(stderr,"HY4_FLASH_WINDOW_SPLIT fits=%llu solves=%llu ready=%d cpu_ms=%.1f pcie_ms=%.1f "
                     "cpu_stall_ms=%.1f pcie_stall_ms=%.1f fit a=%.4f c=%.4f d=%.4f g0=%.4f g=%.4f\n",
                     c->fits,c->solves,(int)c->cost.ready(),c->cpu_total,c->pcie_total,
                     c->cpu_stall,c->pcie_stall,c->cost.a,c->cost.c,c->cost.d,c->cost.g0,c->cost.g);
    }
    cudaStreamSynchronize(copy);strata::hy4_flash::own::device_sync();
    if(window_exec.deferred_rounds) {
        const auto& c=window_exec.deferred_counts;
        std::fprintf(stderr,"HY4_DFLY_EXPERT_TOTAL rounds=%llu accepted_hits=%llu speculative_hits=%llu "
            "accepted_misses=%llu speculative_misses=%llu accepted_stage_h2d=%llu rejected_stage_h2d=%llu "
            "promote_h2d=%llu promote_d2d=%llu evict_d2h=%llu admitted=%llu evicted=%llu denied=%llu promotion_ms=%.3f\n",
            (unsigned long long)window_exec.deferred_rounds,(unsigned long long)c.accepted_hits,(unsigned long long)c.speculative_hits,
            (unsigned long long)c.accepted_misses,(unsigned long long)c.speculative_misses,
            (unsigned long long)window_exec.deferred_accepted_bytes,(unsigned long long)window_exec.deferred_rejected_bytes,
            (unsigned long long)window_exec.deferred_promote_h2d,(unsigned long long)window_exec.deferred_promote_d2d,
            (unsigned long long)window_exec.deferred_promote_d2h,(unsigned long long)window_exec.deferred_admitted,
            (unsigned long long)window_exec.deferred_evicted,(unsigned long long)window_exec.deferred_denied,window_exec.deferred_promotion_ms);
    }
    std::fprintf(stderr,"HY4_FLASH_WINDOW_STATS layers=%llu entries=%llu unique=%llu transfers=%llu h2d_bytes=%llu\n",
        window_exec.windows,window_exec.entries,window_exec.unique,window_exec.transfers,window_exec.bytes);
}
void window_cpu_loop() {
    auto& c=*window_exec.cpu;
    try {
        for (;;) {
            WindowLayer* layer;
            uint32_t epoch;
            int tokens,count;
            {
                std::unique_lock<std::mutex> lock(c.mutex);
                c.cv.wait(lock,[&]{return c.pending || window_exec.stop.load();});
                if(window_exec.stop.load())return;
                layer=c.pending; epoch=c.epoch; tokens=c.tokens; count=c.count;
                c.pending=nullptr;
            }
            auto& m=*layer->host;
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(flag_load(&m.cpu_input_ready)!=epoch) {
                if(window_exec.stop.load() || window_exec.failed.load())return;
                if(std::chrono::steady_clock::now()>until){window_fail("CPU window input timeout");return;}
                std::this_thread::yield();
            }
            std::string error;
            // The wait above is the GPU's time, not this branch's: the clock starts at the compute.
            const auto started=std::chrono::steady_clock::now();
            if (c.peer_mode) {
                own::DeviceGuard guard(peer.id);
                const int dim = (int)(c.input_elements / kWindowTokens);
                const int n_ff = (int)layer->cpu_fmt.n_ff;
                const int gu_type = layer->cpu_fmt.gu_type;
                const int d_type = layer->cpu_fmt.d_type;
                const float clamp = layer->cpu_fmt.swiglu_clamp;
                const std::size_t q8_row = own::act_size(dim, 1);
                float* out_host = c.host + c.input_elements;
                if (cudaMemcpyAsync(peer.d_out, c.host, (std::size_t)tokens * dim * sizeof(float),
                                    cudaMemcpyHostToDevice, peer.st) != cudaSuccess) {
                    window_fail("peer window input H2D failed"); return;
                }
                own::quantize_act(peer.d_out, peer.d_x_q8, dim, tokens, peer.st);
                uint64_t n_eval = 0;
                for (int ji = 0; ji < count; ++ji) {
                    const auto& job = c.jobs[ji];
                    const uint8_t* w_gate = job.plane[0];
                    const uint8_t* w_up = job.plane[1];
                    const uint8_t* w_down = job.plane[2];
                    for (int r = 0; r < job.count; ++r) {
                        const int entry = job.entries[r];
                        const int t = entry / kWindowTopK;
                        const void* x_q8_t = static_cast<const char*>(peer.d_x_q8) + (std::size_t)t * q8_row;
                        own::mmvq(gu_type, w_gate, x_q8_t, peer.d_gate, dim, n_ff, 1, peer.st);
                        own::mmvq(gu_type, w_up, x_q8_t, peer.d_up, dim, n_ff, 1, peer.st);
                        if (clamp > 0.0f)
                            own::swiglu_clamp_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, clamp, peer.st);
                        else
                            own::swiglu_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, peer.st);
                        own::mmvq(d_type, w_down, peer.d_ff_q8, peer.d_out, n_ff, dim, 1, peer.st);
                        if (cudaMemcpyAsync(out_host + (std::size_t)entry * dim, peer.d_out,
                                            (std::size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, peer.st) != cudaSuccess) {
                            window_fail("peer window output D2H failed"); return;
                        }
                        ++n_eval;
                    }
                }
                if (cudaStreamSynchronize(peer.st) != cudaSuccess) {
                    window_fail("peer window stream sync failed"); return;
                }
                peer_compute_experts.fetch_add(n_eval, std::memory_order_relaxed);
            } else if(!cpu_experts->compute_window(layer->cpu_fmt,c.jobs,count,tokens,c.host,c.host+c.input_elements,error)) {
                window_fail(error.c_str()); return;
            }
            c.cpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            const int phases=(tokens*kWindowTopK+kWindowStage-1)/kWindowStage;
            c.late=flag_load(&m.consumed[phases-1])==epoch;
            flag_store(&m.cpu_ready,epoch);
        }
    } catch(const std::exception& e){window_fail(e.what());}
}

// Plan on distinct experts before assigning GPU victims. Each CPU expert stays in its
// existing RAM slot until the GPU has consumed every output belonging to this layer.
int plan_window_cpu(WindowLayer& a,int tokens,const int* distinct,int nd,const int* owner) {
    auto& c=*window_exec.cpu;
    auto& m=*a.host;
    if (c.peer_mode) {
        for (int t = 0; t < tokens; ++t) m.cpu_mask[t] = 0;
        if (!peer.ready() || peer_ptr.empty()) return 0;
        static const int promote_hits = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_PROMOTE_HITS");
            return v ? std::atoi(v) : 4;
        }();
        if (peer_hit_count.size() < slot_of.size()) peer_hit_count.resize(slot_of.size(), 0);
        // Count total distinct misses so CUDA1 never takes more than half the layer's misses
        // (keeping CUDA1's 288 GB/s compute overlapped with CUDA0's PCIe H2D instead of stalling it).
        int total_miss = 0;
        for (int j = 0; j < nd; ++j) if (m.index[0][distinct[j]] < 0) ++total_miss;
        const int peer_cap = std::max(1, total_miss / 2);
        int n = 0;
        for (int j = 0; j < nd && n < peer_cap; ++j) {
            const int i = distinct[j];
            if (m.index[0][i] >= 0) continue;
            const int id = m.ids[i];
            const std::size_t key = (std::size_t)a.block * n_expert + id;
            if (key >= peer_ptr.size() || peer_ptr[key] == nullptr) continue;
            if (promote_hits > 0) {
                if (peer_hit_count[key] < 65535u) ++peer_hit_count[key];
                if (peer_hit_count[key] >= (uint16_t)promote_hits) {
                    peer_hit_count[key] = 0;
                    ++peer_promotions;
                    continue; // promote hot expert to CUDA0 instead of pinning on CUDA1
                }
            }
            auto& job = c.jobs[n];
            job.count = 0;
            for (int r = i; r < tokens * kWindowTopK; ++r) {
                if (owner[r] == i) {
                    if (job.count == tokens) throw std::runtime_error("duplicate expert in window row");
                    job.entries[job.count++] = r;
                }
            }
            const uint8_t* base = peer_ptr[key];
            job.plane[0] = base;
            job.plane[1] = base + a.stride[0];
            job.plane[2] = base + a.stride[0] + a.stride[1];
            for (int r = 0; r < job.count; ++r) {
                const int entry = job.entries[r], t = entry / kWindowTopK;
                m.cpu_mask[t] |= 1u << (entry % kWindowTopK);
            }
            c.entries += job.count;
            ++n;
        }
        c.experts += n;
        if (n) ++c.mixed_windows;
        return n;
    }
    const auto& q=pools[a.pool];
    const int free=std::max(0,q.n-q.overflow-q.next_free);
    int missing=0,misses_per_row[kWindowTokens]={},room[kWindowTokens]={};
    for(int j=0;j<nd;++j)if(m.index[0][distinct[j]]<0)++missing;
    for(int i=0;i<tokens*kWindowTopK;++i)if(m.index[0][i]<0)++misses_per_row[i/kWindowTopK];
    auto& balance=c.balance[tokens];
    if(!balance.limit)balance.limit=std::min(cpu_max,std::max(1,kWindowTopK-int(kWindowTopK*cpu_gpu_frac)));
    // Fit both branches before solving for the split that balances layer time.
    static const bool balance_on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_BALANCE");
        return e==nullptr || std::atoi(e)!=0;
    }();
    // When the overlay is active, only the opt-in source-aware width fit
    // models both transfer types. Without it retain the per-width late/early
    // feedback controller instead of treating mixed D2D/H2D as pure PCIe.
    const bool tier_active=decode_extra_cache.active();
    const bool modeled=balance_on && !tier_active && !c.width_fits && cpu_split==CpuSplit::Auto && c.cost.ready();
    int layer_room=INT_MAX;
    if(modeled)layer_room=std::max(0,missing-c.cost.pick(missing,0));
    for(int t=0;t<tokens;++t) {
        room[t]=cpu_max;
        if(cpu_split==CpuSplit::Ratio)room[t]=std::min(cpu_max,misses_per_row[t]-int(misses_per_row[t]*cpu_gpu_frac));
        if(cpu_split==CpuSplit::Auto)room[t]=modeled?cpu_max:balance.limit;
        m.cpu_mask[t]=0;
    }
    const int allowed=cpu_cache_first?std::max(0,missing-free):missing;
    const bool cold_first=window_cold_first_enabled() && hot_cpu_cold_first;
    const bool width_fit=c.width_fits!=nullptr;
    if(cold_first || width_fit || tier_active) {
        std::array<WindowCpuCandidate,kWindowEntries> candidates{};
        int l2=0;
        // Every non-peer policy excludes exact L2 readers (even with width
        // fitting and cold-first disabled). The worker claims them before fills.
        const int count=window_ram_candidates(candidates,distinct,nd,owner,tokens*kWindowTopK,kWindowTopK,
            [&](int i){return m.index[0][i]>=0;},
            [&](int i){return tier_active && decode_extra_cache.find(a.block*n_expert+m.ids[i])>=0;},
            [&](int i){return cold_first?heat.score((std::size_t)a.block*n_expert+m.ids[i]):uint16_t(0);},l2);
        // The fit needs legal alternatives. Determine its cold-start fallback
        // using the old per-row balance, then permit the fitted/probe selection
        // to use the configured full CPU cap, never CPU-owned resident hits.
        std::array<int,kWindowEntries+1> prefix_rows{};
        int fallback=0;
        if(width_fit) {
            auto initial=candidates;
            int initial_room[kWindowTokens]={};
            std::fill_n(initial_room,tokens,balance.limit);
            fallback=window_cpu_fitting_prefix(initial,count,allowed,initial_room,cold_first,prefix_rows);
            std::fill_n(room,tokens,cpu_max);
            layer_room=INT_MAX;
        }
        int n=window_cpu_fitting_prefix(candidates,count,std::min(allowed,layer_room),room,cold_first,prefix_rows);
        if(width_fit) {
            auto& fit=c.width_fit(a.pool,tokens,window_exec.replay_fit);
            const uint64_t before=fit.probes;
            const int probe_policy=!window_exec.steady_fit?0:!window_exec.coordinated_split?1:
                window_exec.split_probe_allowed && !window_exec.split_probed &&
                a.block==window_exec.split_target?2:0;
            constexpr double mib=1024.0*1024.0;
            const double expert_mib=(a.stride[0]+a.stride[1]+a.stride[2])/mib;
            if(tier_active && window_exec.pair_split!=DflyPairSplit::none) {
                n=fit.choose_pair(window_exec.pair_split==DflyPairSplit::source_fit,
                                  missing,l2,n,fallback,prefix_rows,expert_mib,q.slot_bytes/mib,
                                  !window_exec.defer_admission && hot_cache,window_exec.pair_distinct,
                                  probe_policy,&a.fit_sample.endpoint_probe,&window_exec.pair_opportunity);
            } else {
                n=tier_active?fit.choose_supplier(missing,l2,n,fallback,prefix_rows,expert_mib,q.slot_bytes/mib,
                                          !window_exec.defer_admission && hot_cache,probe_policy):
                       fit.choose(missing,n,fallback,prefix_rows,probe_policy);
            }
            if(fit.probes!=before) {
                window_exec.split_probed=true;
                a.fit_sample.numeric_probe=window_exec.pair_split!=DflyPairSplit::none;
            }
            if(window_perf_enabled())window_exec.perf.width_probes+=fit.probes-before;
        }
        for(int j=0;j<n;++j) {
            const int i=candidates[(std::size_t)j].owner,id=m.ids[i],key=a.block*n_expert+id;
            auto& job=c.jobs[j];
            job.count=0;
            for(int p=0;p<3;++p) {
                job.plane[p]=exclusive?ram_plane(key,p):static_cast<const uint8_t*>(gg->at(a.base[p]+uint64_t(id)*a.stride[p],a.stride[p]));
                if(!job.plane[p])throw std::runtime_error("missing CPU window expert plane");
            }
            for(int r=i;r<tokens*kWindowTopK;++r)if(owner[r]==i) {
                job.entries[job.count++]=r;
                m.cpu_mask[r/kWindowTopK]|=1u<<(r%kWindowTopK);
            }
            c.entries+=job.count;
        }
        c.experts+=n;
        if(n)++c.mixed_windows;
        return n;
    }
    int n=0;
    for(int j=nd-1;j>=0 && n<allowed && layer_room>0;--j) {
        const int i=distinct[j];
        if(m.index[0][i]>=0)continue;
        auto& job=c.jobs[n];
        job.count=0;
        bool fits=true;
        for(int r=i;r<tokens*kWindowTopK;++r)if(owner[r]==i) {
            if(room[r/kWindowTopK]==0){fits=false;break;}
            if(job.count==tokens)throw std::runtime_error("duplicate expert in window row");
            job.entries[job.count++]=r;
        }
        if(!fits)continue;
        const int id=m.ids[i],key=a.block*n_expert+id;
        for(int p=0;p<3;++p) {
            job.plane[p]=exclusive?ram_plane(key,p):static_cast<const uint8_t*>(gg->at(a.base[p]+uint64_t(id)*a.stride[p],a.stride[p]));
            if(!job.plane[p])throw std::runtime_error("missing CPU window expert plane");
        }
        for(int r=0;r<job.count;++r) {
            const int entry=job.entries[r],t=entry/kWindowTopK;
            m.cpu_mask[t]|=1u<<(entry%kWindowTopK);
            --room[t];
        }
        c.entries+=job.count;
        ++n;
        --layer_room;
    }
    c.experts+=n;
    if(n)++c.mixed_windows;
    return n;
}
void window_loop() {
    if(cudaSetDevice(window_exec.device)!=cudaSuccess){window_fail("worker device");window_exec.started.store(true);return;}
    window_exec.started.store(true);
    // Keep the service thread responsive to per-layer expert requests.
    std::size_t cursor=0;
    unsigned spins=0;
    static const unsigned spin_cap=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_SPIN");
        const int v=e?std::atoi(e):4096;
        return v<0?0u:(unsigned)v;
    }();
    try {
    while(!window_exec.stop.load()) {
        bool found=false;
        const std::size_t n=window_exec.layers.size();
        for(std::size_t t=0;t<n;++t) {
            auto& ptr=window_exec.layers[(cursor+t)%n];
            if(!ptr)continue;
            auto& a=*ptr; auto& m=*a.host;
            const uint32_t epoch=flag_load(&m.request);
            if(epoch==a.served.load())continue;
            found=true;window_exec.active.store(true);
            // This branch's own clock: planning plus the staged copies, never the waits for the GPU.
            const auto branch_t0=std::chrono::steady_clock::now();
            double pcie_ms=0;
            cursor=(cursor+t+1)%n;
            static const bool trace=std::getenv("HY4_FLASH_WINDOW_TRACE")!=nullptr;
            if(trace)std::fprintf(stderr,"WINDOW request layer=%d epoch=%u\n",a.block,epoch);
            if(epoch!=a.served.load()+1 || !epoch){window_fail("invalid epoch");return;}
            static const int abort_layer=[] {const char* e=std::getenv("HY4_FLASH_WINDOW_ABORT_LAYER");return e?std::atoi(e):-1;}();
            if(a.block==abort_layer){window_fail("injected supply abort");return;}
            const int count=window_exec.tokens*kWindowTopK;
            const int phases=(count+kWindowStage-1)/kWindowStage;
            auto& q=pools[a.pool];const int permanent=q.n-q.overflow;
            int ids[kWindowEntries],owner[kWindowEntries],distinct[kWindowEntries],nd=0;
            for(int ph=0;ph<=kWindowBatches;++ph)std::fill_n(m.index[ph],kWindowEntries,-1);
            if(++group_mark==0){std::fill(claimed.begin(),claimed.end(),0);group_mark=1;}
            // Claim every hit before selecting any victim. Duplicates share ownership.
            // Do not update expert heat on unaccepted speculative rows before verification;
            // record each layer's routed IDs so post-verification commit observes accepted rows only.
            for(int i=0;i<count;++i) {
                const int id=m.ids[i];if(id<0||id>=n_expert){window_fail("invalid expert ID");return;}
                ids[i]=id;a.last_ids[i]=id;owner[i]=i;
                for(int j=0;j<i;++j)if(ids[j]==id){owner[i]=owner[j];break;}
                const int key=a.block*n_expert+id,slot=slot_of[key];
                if(hot_cache && !window_exec.defer_heat && (window_exec.tokens==1 || i<kWindowTopK))
                    heat.observe(key);
                if(owner[i]==i)distinct[nd++]=i;
                if(slot>=0) {
                    if(slot>=permanent||key_of[q.g0+slot]!=key){window_fail("hit owner mismatch");return;}
                    claimed[q.g0+slot]=group_mark;
                    if(!window_exec.defer_admission)used[q.g0+slot]=1;
                    m.index[0][i]=slot;++hits;
                } else ++misses;
            }
            a.last_tokens=window_exec.tokens;
            auto* cpu=window_exec.cpu.get();
            const auto before_h2d=h2d_bytes;
            const auto before_l2=decode_extra_cache.totals;
            const int tokens=window_exec.tokens;
            const int cpu_count=cpu?plan_window_cpu(a,tokens,distinct,nd,owner):0;
            if(cpu_count) {
                std::lock_guard<std::mutex> lock(cpu->mutex);
                cpu->pending=&a; cpu->epoch=epoch; cpu->tokens=tokens; cpu->count=cpu_count;
                cpu->cv.notify_one();
            }
            if(window_exec.defer_admission) {
                a.deferred_routes.tokens=tokens;
                for(int i=0;i<count;++i) {
                    a.deferred_routes.ids[i]=ids[i];
                    a.deferred_routes.source[i]=m.index[0][i]>=0?WindowRoute::hit:
                        (cpu_count && (m.cpu_mask[i/kWindowTopK]&(1u<<(i%kWindowTopK))))?WindowRoute::cpu:WindowRoute::staged;
                }
            }
            std::vector<Miss> jobs; jobs.reserve(nd);
            for(int j=0;j<nd;++j) {
                const int i=distinct[j];if(m.index[0][i]>=0)continue;
                if(cpu_count && (m.cpu_mask[i/kWindowTopK] & (1u<<(i%kWindowTopK))))continue;
                const int key=a.block*n_expert+ids[i];int slot=-1;
                if(!window_exec.defer_admission && q.next_free<permanent)slot=q.next_free++;
                else if(!window_exec.defer_admission && hot_cache) {
                    slot=heat.victim(key,q.g0,permanent,q.hot_hand,key_of,claimed,group_mark);
                    if(slot<0)++hot_rejected;else ++hot_admitted;
                }
                int old=-1;
                if(slot>=0) {
                    old=key_of[q.g0+slot];if(old>=0){slot_of[old]=-1;++evictions;}
                    slot_of[key]=slot;key_of[q.g0+slot]=key;claimed[q.g0+slot]=group_mark;used[q.g0+slot]=1;
                } else slot=permanent+(int)(jobs.size()%kWindowStage);
                const int ph=1+(int)jobs.size()/kWindowStage;
                for(int r=i;r<count;++r)if(owner[r]==i)m.index[ph][r]=slot;
                jobs.push_back({ids[i],slot,0,old});
            }
            if(!window_exec.defer_admission)async_map_dirty=true;
            DecodeExtraClaims protected_l2(decode_extra_cache,a.block*n_expert,jobs);
            unsigned l2_fill_budget=1; // all staging phases share a per-layer write budget
            flag_store(&m.plan_ready,epoch);
            pcie_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-branch_t0).count();
            if(trace)std::fprintf(stderr,"WINDOW plan layer=%d jobs=%zu\n",a.block,jobs.size());
            static const bool skip_idle_miss=[] {
                const char* e=std::getenv("STRATA_HY4_FLASH_SKIP_IDLE_MISS");
                return e&&std::atoi(e)!=0;
            }();
            for(int ph=0;ph<phases;++ph) {
                const int first=ph*kWindowStage, end=std::min((ph+1)*kWindowStage,(int)jobs.size());
                if(skip_idle_miss && first>=end) {
                    // Empty miss phase transfers zero bytes and writes no staging slots:
                    // publish ready immediately without waiting on m.consumed[ph-1].
                    flag_store(&m.ready[ph],epoch);
                    if(trace)std::fprintf(stderr,"WINDOW ready layer=%d phase=%d (idle-skip)\n",a.block,ph);
                    continue;
                }
                if(ph) {
                    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
                    while(flag_load(&m.consumed[ph-1])!=epoch) {
                        if(window_exec.stop.load()||window_exec.failed.load())return;
                        if(std::chrono::steady_clock::now()>until){window_fail("staging consumer timeout");return;}
                        std::this_thread::yield();
                    }
                }
                const auto copy_t0=std::chrono::steady_clock::now();
                { OffloadNvtx range("hy4-flash.window_h2d");
                if (first<end) {
                    if (exclusive) {
                        const auto before=resident_miss_h2d;
                        const std::vector<Miss> batch(jobs.begin()+first,jobs.begin()+end);
                        if (!transfer_exclusive(a.block,a.stride,batch,!window_exec.defer_admission,
                                                true,&l2_fill_budget)) {window_fail("expert exchange");return;}
                        window_exec.bytes+=resident_miss_h2d-before;
                    } else {
                        // Hybrid zero-copy DMA for pinned anon_shadow planes + parallel pinned staging for unpinned mmap planes.
                        auto source = [&](int j,int r) {
                            return gg->at(a.base[r]+uint64_t(jobs[j].expert)*a.stride[r],a.stride[r]);
                        };
                        auto stage = [&](int j,int r) {
                            size_t offset=(j-first)*q.slot_bytes;
                            for(int k=0;k<r;++k)offset+=q.stride_r[k];
                            return window_exec.staging+offset;
                        };
                        const int cnt = end - first;
                        bool any_unpinned = false;
                        const void* srcs[kWindowStage][3];
                        bool pinned[kWindowStage][3];
                        for(int i=0;i<cnt;++i)for(int r=0;r<3;++r) {
                            const void* s = source(first+i,r);
                            srcs[i][r] = s;
                            if(!s){window_fail("expert staging");return;}
                            const bool p = gg->is_pinned_ptr(s,a.stride[r]);
                            pinned[i][r] = p;
                            if(!p) any_unpinned = true;
                        }
                        if(any_unpinned && window_exec.staging) {
                            pool->run(cnt,[&](int i) {
                                for(int r=0;r<3;++r)
                                    if(!pinned[i][r]) std::memcpy(stage(first+i,r),srcs[i][r],a.stride[r]);
                            });
                        }
                        for(int i=0;i<cnt;++i) {
                            for(int r=0;r<3;++r) {
                                const void* src=(!pinned[i][r] && window_exec.staging)?stage(first+i,r):srcs[i][r];
                                char* dst=static_cast<char*>(tier.p)+q.plane[r]+jobs[first+i].slot*q.stride_r[r];
                                if(gg->copy_expert_async(dst,src,a.stride[r],copy)!=cudaSuccess){
                                    window_fail("expert DMA");return;
                                }
                            }
                        }
                        if(cudaStreamSynchronize(copy)!=cudaSuccess){window_fail("DMA completion");return;}
                        n_fetch+=cnt;
                        h2d_bytes+=cnt*(a.stride[0]+a.stride[1]+a.stride[2]);
                        window_exec.bytes+=(end-first)*(a.stride[0]+a.stride[1]+a.stride[2]);
                    }
                    // Only the most recent writer to an overflow slot remains
                    // usable when the verifier finishes, across all layers.
                    if(window_exec.defer_admission)for(int j=first;j<end;++j)
                        window_exec.staged.wrote(a.pool,jobs[j].slot-permanent,a.block*n_expert+jobs[j].expert);
                    window_exec.transfers+=end-first;
                }
                }
                pcie_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-copy_t0).count();
                flag_store(&m.ready[ph],epoch);
                if(trace)std::fprintf(stderr,"WINDOW ready layer=%d phase=%d\n",a.block,ph);
            }
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(flag_load(&m.done)!=epoch) {
                if(window_exec.stop.load()||window_exec.failed.load())return;
                if(std::chrono::steady_clock::now()>until){window_fail("layer completion timeout");return;}
                std::this_thread::yield();
            }
            if(cpu_count) {
                // Acquire the CPU worker's last publication before reusing its descriptors.
                if(flag_load(&m.cpu_ready)!=epoch){window_fail("CPU window epoch mismatch");return;}
                cpu->cpu_total+=cpu->cpu_ms;
                if(cpu_split==CpuSplit::Auto) {
                    auto& b=cpu->balance[tokens];
                    b.late+=cpu->late;
                    if(++b.samples==64) {
                        if(b.late>48)b.limit=std::max(1,b.limit-1);
                        if(b.late<16)b.limit=std::min(cpu_max,b.limit+1);
                        b.samples=b.late=0;
                    }
                }
            }
            if(cpu && cpu_split==CpuSplit::Auto) {
                // Charge only transfers that stall GPU progress when estimating offload cost.
                const double k=window_exec.cycles_per_ms;
                const bool valid_clock=k>0;
                const double pcie_stall=valid_clock?double(m.stall[0])/k:0.0;
                const double cpu_stall=valid_clock?double(m.stall[1])/k:0.0;
                const double plan_stall=valid_clock?double(m.stall[2])/k:0.0;
                const bool width_mode=cpu->width_fits!=nullptr;
                if(width_mode) {
                    if(window_exec.steady_fit) {
                        int cpu_rows=0;
                        for(int i=0;i<cpu_count;++i)cpu_rows+=cpu->jobs[i].count;
                        auto& sample=a.fit_sample;
                        sample.ready=true;sample.l2=decode_extra_cache.active();
                        sample.cpu_rows=cpu_rows;sample.gpu_jobs=int(jobs.size());
                        sample.cpu_ms=cpu_count?cpu->cpu_ms:0.0;sample.copy_ms=pcie_ms;
                        sample.cpu_wait=cpu_stall;sample.supplier_wait=pcie_stall+plan_stall;
                        sample.wait_valid=valid_clock;
                        if(sample.l2) {
                            constexpr double mib=1024.0*1024.0;
                            const auto& d=decode_extra_cache.totals;
                            sample.fills=int(d.fills-before_l2.fills);
                            sample.work={(h2d_bytes-before_h2d)/mib,
                                (d.read_d2d-before_l2.read_d2d+d.write_d2d-before_l2.write_d2d)/mib,
                                3.0*(jobs.size()+sample.fills)};
                        }
                    }
                } else if(valid_clock && !decode_extra_cache.active()) {
                    cpu->cost.on=true;
                    cpu->cost.sample(cpu_count,(int)jobs.size(),cpu_stall,pcie_stall);
                }
                cpu->pcie_total+=pcie_ms;
                cpu->cpu_stall+=cpu_stall; cpu->pcie_stall+=pcie_stall;
                if(++cpu->fits%64==0 && !width_mode && !decode_extra_cache.active()){cpu->cost.solve();++cpu->solves;}
            }
            if(window_perf_enabled()) {
                auto& perf=window_exec.perf;
                perf.copy_wall_ms+=pcie_ms;
                const auto& l2=decode_extra_cache.totals;
                perf.l2_hits+=l2.hits-before_l2.hits;
                perf.l2_read+=l2.read_d2d-before_l2.read_d2d;
                perf.l2_fills+=l2.fills-before_l2.fills;
                perf.l2_write+=l2.write_d2d-before_l2.write_d2d;
                perf.l2_evicted+=l2.evicted-before_l2.evicted;
                if(window_exec.cycles_per_ms>0.0) {
                    perf.pcie_wait_ms_est+=double(m.stall[0])/window_exec.cycles_per_ms;
                    if(m.measure_plan) {
                        perf.plan_wait_ms_est+=double(m.stall[2])/window_exec.cycles_per_ms;
                        ++perf.plan_wait_measured_layers;
                    }
                    perf.cpu_wait_ms_est+=double(m.stall[1])/window_exec.cycles_per_ms;
                }
                if(window_exec.w1_broadcast)++perf.w1_broadcast_layers;
                if(cpu_count && !cpu->peer_mode) {
                    perf.cpu_unique+=uint64_t(cpu_count);
                    perf.cpu_wall_ms+=cpu->cpu_ms;
                    for(int i=0;i<cpu_count;++i)perf.cpu_rows+=uint64_t(cpu->jobs[i].count);
                }
            }
            ++window_exec.windows;window_exec.entries+=count;window_exec.unique+=nd;
            protected_l2.release(); // ownership must be drained before host commit/loan
            a.served.store(epoch);window_exec.active.store(false);
        }
        if(window_exec.failed.load())return;
        if(found)spins=0;
        else if(spins<spin_cap){++spins;
#if defined(_MSC_VER)
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        } else {spins=0;std::this_thread::yield();}
    }
    }catch(const std::exception& e){window_fail(e.what());}
}
// Copy a still-live staged expert into a permanent slot. The complement
// exchange follows the exact same ownership invariant as transfer_exclusive:
// save the victim before overwrite; publish the RAM/GPU change after sync.
bool promote_staged_expert(WindowLayer& a,const Miss& m,int staging_slot,uint64_t& d2h,
                           unsigned& extra_budget) {
    auto& q=pools[a.pool];
    const int key=a.block*n_expert+m.expert;
    const auto absent=core::detail::kNoCacheComplement;
    // If the outgoing weight already has valid immutable host backing,
    // keeping that copy is sufficient (also supports the full-RAM policy).
    const bool swap=exclusive && m.outgoing_key>=0 && ram_offset[m.outgoing_key]==absent;
    uint8_t* const ram=direct_ram_base();
    if(exclusive && ram_offset[key]==absent)return false;
    if(swap && ram && q.ram_spare==absent)return false;
    // A surviving speculative staging slot is already ready on this
    // stream. Only now, after acceptance, may it evict an L2 entry.
    DecodeExtraCacheStats extra{};
    const int extra_slot=decode_extra_cache.active() && m.outgoing_key>=0 &&
        decode_extra_cache.find(m.outgoing_key)<0 ?
        decode_extra_cache.admit_useful(m.outgoing_key,-1,extra_budget,&extra.evicted) : -1;
    size_t pos=0;
    for(int r=0;r<3;++r) {
        auto* dst=static_cast<uint8_t*>(tier.p)+q.plane[r]+size_t(m.slot)*q.stride_r[r];
        auto* src=static_cast<uint8_t*>(tier.p)+q.plane[r]+size_t(staging_slot)*q.stride_r[r];
        if(swap) {
            void* victim=ram?ram+q.ram_spare+pos:exchange+slot_bytes+pos;
            if(copy_ram_async(victim,dst,q.stride_r[r],cudaMemcpyDeviceToHost,copy)!=cudaSuccess)return false;
            d2h+=q.stride_r[r];
        }
        if(extra_slot>=0) {
            if(cudaMemcpyAsync(decode_extra_cache.plane(extra_slot,pos,q.stride_r[r]),dst,
                               q.stride_r[r],cudaMemcpyDeviceToDevice,copy)!=cudaSuccess)return false;
            extra.write_d2d+=q.stride_r[r];
        }
        if(cudaMemcpyAsync(dst,src,a.stride[r],cudaMemcpyDeviceToDevice,copy)!=cudaSuccess)return false;
        pos+=q.stride_r[r];
    }
    if(!resident_copy_sync(copy))return false;
    if(decode_extra_cache.active()) {
        decode_extra_cache.forget(key);
        if(extra_slot>=0) {
            ++decode_extra_cache.totals.fills;
            decode_extra_cache.totals.write_d2d+=extra.write_d2d;
            decode_extra_cache.totals.evicted+=extra.evicted;
            d2d_bytes+=extra.write_d2d;
        }
    }
    if(swap) {
        if(ram) {
            const auto incoming=ram_offset[key];
            ram_offset[m.outgoing_key]=q.ram_spare;
            q.ram_spare=incoming;
            ram_offset[key]=absent;
        } else {
            std::memcpy(ram_pool.get()+ram_offset[key],exchange+slot_bytes,q.slot_bytes);
            if(!core::detail::exchange_cache_complement(ram_offset,key,m.outgoing_key))return false;
        }
        ++exchanges;resident_eviction_d2h+=q.slot_bytes;
    }
    d2d_bytes+=a.stride[0]+a.stride[1]+a.stride[2];
    return true;
}
bool replay_window_admissions(int rows) {
    auto& w=window_exec;
    const auto started=std::chrono::steady_clock::now();
    WindowRouteCounts counts{};
    uint64_t accepted_bytes=0,rejected_bytes=0,ph2d=0,pd2d=0,d2h=0,admitted=0,evicted=0,denied=0;
    if(++group_mark==0){std::fill(claimed.begin(),claimed.end(),0);group_mark=1;}
    // Protect every accepted resident hit for the entire replay, not just
    // this layer: a preceding layer must not evict a later accepted reader.
    for(const auto& ptr:w.layers)if(ptr) {
        const auto& a=*ptr;
        const auto& q=pools[a.pool];
        if(a.deferred_routes.tokens!=w.tokens){window_fail("missing deferred routing ledger");return false;}
        for(int i=0;i<rows*kWindowTopK;++i) {
            const int key=a.block*n_expert+a.deferred_routes.ids[i],slot=slot_of[key];
            if(slot>=0){claimed[q.g0+slot]=group_mark;used[q.g0+slot]=1;}
        }
    }
    const auto claim_l2=[&](bool on) {
        if(!decode_extra_cache.active())return;
        for(const auto& ptr:w.layers)if(ptr)for(int i=0;i<rows*kWindowTopK;++i) {
            const int key=ptr->block*n_expert+ptr->deferred_routes.ids[i];
            if(on)decode_extra_cache.protect(key);else decode_extra_cache.unprotect(key);
        }
    };
    claim_l2(true);
    struct ReleaseClaims {
        const decltype(claim_l2)& f;
        ~ReleaseClaims(){f(false);}
    } release_claims{claim_l2};
    for(auto& ptr:w.layers) {
        if(!ptr)continue;
        auto& a=*ptr;
        auto& q=pools[a.pool];
        const int permanent=q.n-q.overflow;
        bool ok=true;
        const uint64_t bytes=a.stride[0]+a.stride[1]+a.stride[2];
        unsigned extra_budget=1;
        const auto add=a.deferred_routes.commit(rows,[&](int id) {
            if(!ok)return;
            const int key=a.block*n_expert+id;
            const auto outcome=commit_deferred_expert(key,q.g0,permanent,q.next_free,q.hot_hand,hot_cache,
                heat,slot_of,key_of,used,claimed,group_mark,[&](int slot,int old) {
            return resident_promotion_transaction(resident_dma_failed,[&] {
            const Miss m{id,slot,0,old};
            const int live=w.staged.find(a.pool,key);
            // An exclusive hot victim needs D2H only when it has no host backing.
            const bool complement_swap=exclusive && old>=0 &&
                ram_offset[old]==core::detail::kNoCacheComplement;
            if(live>=0) {
                if(!promote_staged_expert(a,m,permanent+live,d2h,extra_budget)){return false;}
                pd2d+=bytes;
            } else if(exclusive) {
                const auto before_h=resident_miss_h2d,before_d=decode_extra_cache.totals.read_d2d;
                if(!transfer_exclusive(a.block,a.stride,{m},true,true,&extra_budget)){return false;}
                ph2d+=resident_miss_h2d-before_h;
                pd2d+=decode_extra_cache.totals.read_d2d-before_d;
                if(complement_swap)d2h+=q.slot_bytes;
            } else {
                size_t pos=0;
                for(int r=0;r<3;++r) {
                    const void* src=gg->at(a.base[r]+uint64_t(id)*a.stride[r],a.stride[r]);
                    if(!src){return false;}
                    if(w.staging && !gg->is_pinned_ptr(src,a.stride[r])) {
                        std::memcpy(w.staging+pos,src,a.stride[r]);src=w.staging+pos;
                    }
                    char* dst=static_cast<char*>(tier.p)+q.plane[r]+slot*q.stride_r[r];
                    if(gg->copy_expert_async(dst,src,a.stride[r],copy)!=cudaSuccess){return false;}
                    pos+=q.stride_r[r];
                }
                if(!resident_copy_sync(copy)){return false;}
                h2d_bytes+=bytes;++n_fetch;ph2d+=bytes;
            }
            return true;
            },[&]{return drain_promotion_streams();});
            });
            using Result=DeferredAdmission::Result;
            if(outcome.result==Result::failed){ok=false;return;}
            if(outcome.result==Result::denied){++denied;if(hot_cache)++hot_rejected;return;}
            if(outcome.result!=Result::admitted)return;
            if(!outcome.free_slot && hot_cache)++hot_admitted;
            if(outcome.victim>=0){++evictions;++evicted;}
            async_map_dirty=true;++admitted;
        });
        if(!ok){window_fail("accepted expert promotion");return false;}
        counts.accepted_hits+=add.accepted_hits;counts.speculative_hits+=add.speculative_hits;
        counts.accepted_misses+=add.accepted_misses;counts.speculative_misses+=add.speculative_misses;
        accepted_bytes+=add.accepted_staged*bytes;rejected_bytes+=add.speculative_staged*bytes;
    }
    const double promotion_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    w.deferred_promotion_ms+=promotion_ms;
    ++w.deferred_rounds;w.deferred_accepted_bytes+=accepted_bytes;w.deferred_rejected_bytes+=rejected_bytes;
    w.deferred_promote_h2d+=ph2d;w.deferred_promote_d2d+=pd2d;w.deferred_promote_d2h+=d2h;
    w.deferred_admitted+=admitted;w.deferred_evicted+=evicted;w.deferred_denied+=denied;
    w.deferred_counts.accepted_hits+=counts.accepted_hits;w.deferred_counts.speculative_hits+=counts.speculative_hits;
    w.deferred_counts.accepted_misses+=counts.accepted_misses;w.deferred_counts.speculative_misses+=counts.speculative_misses;
    if(std::getenv("STRATA_HY4_FLASH_DFLY_EXPERT_LOG"))std::fprintf(stderr,
        "HY4_DFLY_EXPERT_ROUND rows=%d committed=%d accepted_hits=%llu speculative_hits=%llu accepted_misses=%llu speculative_misses=%llu "
        "accepted_stage_h2d=%llu rejected_stage_h2d=%llu promote_h2d=%llu promote_d2d=%llu evict_d2h=%llu admitted=%llu evicted=%llu denied=%llu promotion_ms=%.3f\n",
        w.tokens,rows,(unsigned long long)counts.accepted_hits,(unsigned long long)counts.speculative_hits,
        (unsigned long long)counts.accepted_misses,(unsigned long long)counts.speculative_misses,
        (unsigned long long)accepted_bytes,(unsigned long long)rejected_bytes,(unsigned long long)ph2d,(unsigned long long)pd2d,
        (unsigned long long)d2h,(unsigned long long)admitted,(unsigned long long)evicted,(unsigned long long)denied,promotion_ms);
    return true;
}
void discard_window_admission() {
    if(!drain_window())return;
    window_exec.pending_heat=false;
    if(!window_exec.defer_admission)return;
    window_exec.staged.clear();
    for(auto& a:window_exec.layers)if(a)a->deferred_routes.reset();
}
void observe_window_heat(int accepted_rows) {
    if (!window_exec.pending_heat) return;
    if (!drain_window()) { window_exec.pending_heat = false; return; }
    window_exec.pending_heat = false;
    const int rows = std::clamp(accepted_rows, 0, window_exec.tokens);
    const bool record_extra=decode_extra_cache.active();
    if (rows > 0 && ((hot_cache && window_exec.defer_heat) || record_extra)) {
        if(hot_cache && window_exec.defer_heat)heat.advance_tokens((uint64_t) rows);
        if(record_extra)decode_extra_cache.advance((uint64_t)rows);
        const int entries = rows * kWindowTopK;
        for (auto& ptr : window_exec.layers) {
            if (!ptr || ptr->last_tokens < rows) continue;
            const int base_key = ptr->block * n_expert;
            for (int i = 0; i < entries; ++i) {
                const int id = ptr->last_ids[i];
                if (id >= 0 && id < n_expert) {
                    const int key=base_key+id;
                    if(hot_cache && window_exec.defer_heat)heat.observe(std::size_t(key));
                    if(record_extra)decode_extra_cache.note_use(key);
                }
            }
        }
    }
    if(window_exec.defer_admission) {
        if(!replay_window_admissions(rows))return;
        window_exec.staged.clear();
        for(auto& a:window_exec.layers)if(a)a->deferred_routes.reset();
    }
    // Timings remain provisional until this window really committed. A
    // failed forward, discarded graph, or zero-row rollback cannot train it.
    if(auto* c=window_exec.cpu.get();rows>0 && c && c->width_fits) {
        for(const auto& a:window_exec.layers)if(a && a->fit_sample.ready) {
            const auto& sample=a->fit_sample;
            auto& fit=c->width_fit(a->pool,window_exec.tokens,window_exec.replay_fit);
            if(!sample.endpoint_probe && (sample.numeric_probe || sample.cpu_rows>0))fit.endpoint_fast=0;
            if(sample.endpoint_probe && fit.recover_pair_cpu(sample.cpu_rows,sample.gpu_jobs,sample.work,sample.cpu_ms))
                std::fprintf(stderr,"HY4_DFLY_PAIR_CPU_REFRESH width=%d pool=%d cpu_rows=%d cpu_ms=%.3f\n",
                             window_exec.tokens,a->pool,sample.cpu_rows,sample.cpu_ms);
            if(sample.l2)fit.supplier.observe(sample.cpu_rows,sample.work,sample.fills,sample.gpu_jobs,
                                              sample.cpu_ms,sample.copy_ms,sample.cpu_wait,sample.supplier_wait,
                                              sample.wait_valid);
            if(!sample.l2 || window_exec.pair_split==DflyPairSplit::baseline ||
               (window_exec.pair_split==DflyPairSplit::source_fit && !window_exec.pair_distinct) ||
               sample.endpoint_probe)
                fit.observe(sample.cpu_rows,sample.gpu_jobs,sample.cpu_ms,sample.copy_ms);
        }
        if(window_exec.split_cadence_eligible)
            window_exec.probe_state().commit(window_exec.split_layers.size(),
                                             window_exec.split_probe_allowed && window_exec.split_target>=0);
        // Publish only between windows, not while measuring a candidate.
        for(int p=0;p<n_pools;++p) c->width_fit(p,window_exec.tokens,window_exec.replay_fit).publish();
    }
}
bool prepare_window(Gguf& file,int tokens,int expert_dim,int expert_ff,float clamp,bool defer_heat=false,bool defer_admission=false) {
    if(!drain_async()||!drain_window())return false;
    if(auto* c=window_exec.cpu.get();c && c->width_fits) {
        for(auto& a:window_exec.layers)if(a)a->fit_sample={};
    }
    window_exec.split_probed=false;
    window_exec.pair_split=DflyPairSplit::none;
    window_exec.pair_distinct=false;window_exec.pair_opportunity=false;
    window_exec.split_cadence_eligible=false;
    window_exec.split_probe_allowed=false;
    window_exec.split_target=-1;
    window_exec.pending_heat=false;
    window_exec.defer_heat=defer_heat;
    window_exec.defer_admission=defer_admission;
    if(defer_admission) {
        if(peer.ready())return false; // peer heat is a separate policy
        window_exec.staged.clear();
        for(auto& a:window_exec.layers)if(a){a->last_tokens=0;a->deferred_routes.reset();}
    }
    for(int pi=0;pi<n_pools;++pi)if(pools[pi].overflow<kWindowStage)return false;
    if(window_exec.layers.empty()) {
        window_exec.split_layers.clear();
        // A returned prefill loan can enter verify before any ordinary open_block call.
        gg=&file;
        if(!ensure_copy())return false;
        if(cudaStreamSynchronize(copy)!=cudaSuccess)return false;
        cudaStreamDestroy(copy);
        if(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess)return false;
        if(!exclusive && !window_exec.staging) {
            if(!pool || cudaHostAlloc((void**)&window_exec.staging,kWindowStage*slot_bytes,strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess)
                return false;
        }
        if (!configure_cpu_experts()) return false;
        const bool use_window_peer = peer.ready() && !cpu_max;
        std::unique_ptr<WindowCpu> cpu;
        if (cpu_max || use_window_peer) {
            cpu=std::make_unique<WindowCpu>();
            if(!use_window_peer && cpu_split==CpuSplit::Auto && window_width_balance_enabled())
                cpu->width_fits=std::make_unique<WindowWidthFit[]>((std::size_t)n_pools*2*(kWindowTokens+1));
            if(!use_window_peer && (window_cold_first_enabled() || window_width_balance_enabled() || decode_extra_cache.bank()))
                std::fprintf(stderr,"HY4_FLASH_WINDOW_CPU_POLICY cold_first=%d width_fit=%d l2_source_priority=%d\n",
                             int(window_cold_first_enabled() && hot_cpu_cold_first),
                             int(cpu->width_fits!=nullptr),int(decode_extra_cache.bank()!=nullptr));
            auto& c=*cpu;
            c.peer_mode = use_window_peer;
            c.input_elements=size_t(kWindowTokens)*expert_dim;
            if(cudaHostAlloc((void**)&c.host,c.input_elements*(1+kWindowTopK)*sizeof(float),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess ||
               cudaHostGetDevicePointer((void**)&c.device,c.host,0)!=cudaSuccess)return false;
            std::fprintf(stderr,"HY4_FLASH_WINDOW_%s enabled cap_per_token=%d\n",
                         use_window_peer ? "PEER" : "CPU", use_window_peer ? kWindowTopK : cpu_max);
        }
        std::vector<std::unique_ptr<WindowLayer>> layers(pool_of.size());
        // Repeated input/Q8 and per-entry GU/quantized intermediate, shared by all layers.
        const std::size_t bytes=(std::size_t)kWindowEntries*(expert_dim*4+2*expert_ff*4+
            own::act_size(expert_dim,1)+own::act_size(expert_ff,1))+1024;
        window_exec.scratch=Buf(bytes);if(!window_exec.scratch.p)return false;
        for(std::size_t il=0;il<pool_of.size();++il)if(pool_of[il]>=0) {
            auto a=std::make_unique<WindowLayer>();a->block=(int)il;a->pool=pool_of[il];
            const char* roles[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
            for(int r=0;r<3;++r){const auto* ti=file.info(blk(il)+roles[r]);if(!ti)return false;
                a->base[r]=file.data_start()+ti->offset;a->stride[r]=tensor_payload_bytes(*ti)/n_expert;}
            if(auto* c=cpu.get()) {
                const auto* gate=file.info(blk(il)+roles[0]);
                const auto* up=file.info(blk(il)+roles[1]);
                const auto* down=file.info(blk(il)+roles[2]);
                std::string why;
                if(!CpuExperts::make_format(gate->type,up->type,down->type,expert_dim,expert_ff,clamp,a->cpu_fmt,why,
                                            cpu_gpu_quant))return false;
                a->device.cpu_input=c->device;
                a->device.cpu_parts=c->device+c->input_elements;
            }
            if(cudaHostAlloc((void**)&a->host,sizeof(WindowMailbox),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess)return false;
            std::memset(a->host,0,sizeof(WindowMailbox));
            if(cpu && cpu->width_fits) {
                window_exec.split_layers.push_back((int)il);
            }
            a->host->measure_plan=window_perf_enabled() || (cpu && cpu->width_fits);
            if(cudaHostGetDevicePointer((void**)&a->device.mailbox,a->host,0)!=cudaSuccess ||
               cudaMalloc((void**)&a->device.index,sizeof(a->host->index))!=cudaSuccess)return false;
            auto& q=pools[a->pool];
            a->device.gate=static_cast<char*>(tier.p)+q.plane[0];a->device.gate_stride=q.stride_r[0];
            a->device.up=static_cast<char*>(tier.p)+q.plane[1];a->device.up_stride=q.stride_r[1];
            a->device.down=static_cast<char*>(tier.p)+q.plane[2];a->device.down_stride=q.stride_r[2];
            a->device.scratch=window_exec.scratch.p;
            layers[il]=std::move(a);
        }
        window_exec.device=strata::hy4_flash::own::engine_device();
        int khz=0;   // cudaDevAttrClockRate is kHz, which is cycles a millisecond
        if(cudaDeviceGetAttribute(&khz,cudaDevAttrClockRate,window_exec.device)==cudaSuccess&&khz>0)
            window_exec.cycles_per_ms=khz;
        window_exec.layers=std::move(layers);
        window_exec.cpu=std::move(cpu);
        if (use_window_peer && peer_ptr.size() < slot_of.size()) {
            peer_ptr.assign(slot_of.size(), nullptr);
            if (peer_resident.size() < slot_of.size()) peer_resident.resize(slot_of.size(), 0);
            int uploaded = 0, hot_uploaded = 0;
            auto try_upload_w = [&](const WindowLayer& wl, int id) -> bool {
                const std::size_t pkey = (std::size_t)wl.block * n_expert + id;
                if (pkey >= slot_of.size() || slot_of[pkey] >= 0 || peer_ptr[pkey] != nullptr) return true;
                const std::size_t total_bytes = wl.stride[0] + wl.stride[1] + wl.stride[2];
                if (total_bytes == 0 || !gg) return true;
                if (!peer.can_fit(total_bytes)) return false;
#ifdef _WIN32
                if (exclusive) {
                    if (!stage_resident_peer_expert(peer_stage, wl.base, wl.stride, static_cast<uint64_t>(id),
                            [&](int role) { return ram_plane(static_cast<int>(pkey), role); },
                            [&](uint64_t off, void* dst, std::size_t n) { return gg->pread_at(off, dst, n); })) {
                        return false;
                    }
                } else
#endif
                {
                    const uint8_t* g_src = static_cast<const uint8_t*>(gg->at(wl.base[0] + (uint64_t)id * wl.stride[0], wl.stride[0]));
                    const uint8_t* u_src = static_cast<const uint8_t*>(gg->at(wl.base[1] + (uint64_t)id * wl.stride[1], wl.stride[1]));
                    const uint8_t* d_src = static_cast<const uint8_t*>(gg->at(wl.base[2] + (uint64_t)id * wl.stride[2], wl.stride[2]));
                    if (!g_src || !u_src || !d_src) return true;
                    peer_stage.resize(total_bytes);
                    std::memcpy(peer_stage.data(), g_src, wl.stride[0]);
                    std::memcpy(peer_stage.data() + wl.stride[0], u_src, wl.stride[1]);
                    std::memcpy(peer_stage.data() + wl.stride[0] + wl.stride[1], d_src, wl.stride[2]);
                }
                uint8_t* dst = peer.upload_expert(peer_stage.data(), total_bytes);
                if (dst != nullptr) {
                    peer_ptr[pkey] = dst;
                    peer_resident[pkey] = 1;
                    peer_used_bytes += total_bytes;
                    ++uploaded;
                    return true;
                }
                return false;
            };
            bool full = false;
            std::vector<std::pair<const WindowLayer*, int>> cands;
            for (const auto& lp : window_exec.layers) {
                if (!lp) continue;
                for (int id = 0; id < n_expert; ++id) {
                    const std::size_t pkey = (std::size_t)lp->block * n_expert + id;
                    if (pkey < peer_resident.size() && peer_resident[pkey] && slot_of[pkey] < 0)
                        cands.push_back({lp.get(), id});
                }
            }
            if (hot_cache && !cands.empty()) {
                std::stable_sort(cands.begin(), cands.end(), [&](const auto& x, const auto& y) {
                    return heat.score((std::size_t)x.first->block * n_expert + x.second) >
                           heat.score((std::size_t)y.first->block * n_expert + y.second);
                });
            }
            for (const auto& cand : cands) {
                if (!try_upload_w(*cand.first, cand.second)) { full = true; break; }
                ++hot_uploaded;
            }
            if (!full) {
                for (int id = 0; id < n_expert && !full; ++id) {
                    for (const auto& lp : window_exec.layers) {
                        if (!lp) continue;
                        if (!try_upload_w(*lp, id)) { full = true; break; }
                    }
                }
            }
            std::fprintf(stderr, "hy4_flash: CUDA1 (peer window) prefilled %d experts (%d prefill-hot, %.2f / %.2f GiB)\n",
                         uploaded, hot_uploaded, double(peer_used_bytes) / double(1ull << 30),
                         double(peer.exp_bytes) / double(1ull << 30));
        }
        std::fprintf(stderr,"HY4_FLASH_WINDOW_SUPPLY initialized scratch_bytes=%zu staging=existing-overflow source=%s\n",bytes,
            exclusive?"gpu-ram":(file.expert_pin_ready()?"hybrid-pinned-mmap":(window_exec.staging?"staged-mmap":"pinned-mmap")));
    }
    window_exec.tokens=tokens;
    for(auto& a:window_exec.layers)if(a)a->device.tokens=tokens;
    if(!window_exec.worker.joinable()) {
        if(window_exec.cpu)window_exec.cpu->thread=std::thread([this]{window_cpu_loop();});
        window_exec.worker=std::thread([this]{window_loop();});
        while(!window_exec.started.load())std::this_thread::yield();
    }
    return !window_exec.failed.load();
}
