#pragma once

#include "strata/hy4flash_gguf/pcie_model.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::hy4_flash {

// Each missing expert is one PCIe job but can be several CPU matrix-vector
// products. Preserve the actual row mask and the original per-row rank so
// neither the model nor the admission heuristic changes any weighted sum.
struct WindowCpuCandidate {
    int owner = 0;
    uint32_t rows = 0;
    uint16_t heat = 0;
    int row_count = 0;
};

template <std::size_t MaxTokens, std::size_t MaxJobs>
int window_cpu_fitting_prefix(std::array<WindowCpuCandidate,MaxJobs>& candidates,int count,
                              int allowed,const int (&row_cap)[MaxTokens],bool cold_first,
                              std::array<int,MaxJobs+1>& prefix_rows) {
    static_assert(MaxTokens<=32);
    // Candidate input is the old reverse route order, descending owner index.
    // Preserve that tie order explicitly, without heap allocation per layer.
    if(cold_first)
        std::sort(candidates.begin(),candidates.begin()+count,
                  [](const auto& a,const auto& b){
                      return a.heat==b.heat?a.owner>b.owner:a.heat<b.heat;
                  });
    std::array<int,MaxTokens> room{};
    std::copy_n(row_cap,MaxTokens,room.begin());
    prefix_rows[0]=0;
    int n=0;
    for(int i=0;i<count && n<allowed;++i) {
        const auto candidate=candidates[(std::size_t)i];
        bool fits=true;
        for(std::size_t t=0;t<room.size();++t)
            if((candidate.rows&(1u<<t)) && room[t]<=0){fits=false;break;}
        if(!fits)continue;
        for(std::size_t t=0;t<room.size();++t)
            if(candidate.rows&(1u<<t))--room[t];
        candidates[(std::size_t)n]=candidate;
        prefix_rows[(std::size_t)n+1]=prefix_rows[(std::size_t)n]+candidate.row_count;
        ++n;
    }
    return n;
}

struct WindowWidthFit {
    PcieModel cost{};
    uint64_t observations=0,probes=0,decisions=0;

    // Assess feasible prefixes by actual CPU rows and remaining distinct DMA
    // weights. Learning the two service branches separately avoids the zero
    // wall-stall samples of well-overlapped jobs making either branch free.
    template<std::size_t N>
    int choose(int missing,int feasible,int fallback,const std::array<int,N>& prefix_rows) {
        if(feasible<=0)return 0;
        int pick=std::min(feasible,std::max(0,fallback));
        if(cost.ready()) {
            double best=std::numeric_limits<double>::infinity();
            for(int i=0;i<=feasible;++i) {
                const int gpu=missing-i;
                const double cpu=i ? cost.a+cost.c*prefix_rows[(std::size_t)i]+cost.d*gpu : cost.p0;
                const double t=std::max(cpu,cost.g0+cost.g*gpu);
                if(t<best-1e-6 || (t<=best+1e-6 && i==fallback)){best=t;pick=i;}
            }
        }
        // One neighboring split per 64 eligible layers in this width/pool.
        // Can revive a model stuck at either endpoint, never exceeds row caps.
        if((++decisions & 63u)==0) {
            const int direction=(probes&1u)?-1:1;
            const int other=pick+direction;
            if(other<0 || other>feasible)pick-=direction;
            else pick=other;
            ++probes;
        }
        return pick;
    }

    void observe(int cpu_rows,int gpu_jobs,double cpu_ms,double copy_ms) {
        cost.on=true;
        cost.sample(cpu_rows,gpu_jobs,cpu_ms,copy_ms);
        if((++observations&15u)==0)cost.solve();
    }
};

} // namespace strata::hy4_flash
