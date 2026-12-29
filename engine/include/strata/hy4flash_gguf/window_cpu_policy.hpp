#pragma once

#include "strata/hy4flash_gguf/pcie_model.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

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

// Build the legal CPU candidate set before any primary victim is selected.
// This is a source rule, not a feature of the optional balancing model.
template<std::size_t MaxJobs,class Primary,class Extra,class Heat>
int window_ram_candidates(std::array<WindowCpuCandidate,MaxJobs>& candidates,
                          const int* distinct,int nd,const int* owner,int entries,int top_k,
                          Primary primary,Extra extra,Heat heat,int& l2) {
    int count=0;l2=0;
    for(int j=nd-1;j>=0;--j) {
        const int i=distinct[j];
        if(primary(i))continue;
        if(extra(i)){++l2;continue;}
        auto& candidate=candidates[std::size_t(count++)];
        candidate={i,0,heat(i),0};
        for(int r=i;r<entries;++r)if(owner[r]==i) {
            const uint32_t bit=1u<<(r/top_k);
            if(candidate.rows&bit)throw std::runtime_error("duplicate expert in window row");
            candidate.rows|=bit;
            ++candidate.row_count;
        }
    }
    return count;
}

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

// A layer's separate supply sources; byte rates and submission overhead
// are fit in MiB / groups of submitted planes. D2D includes both reads and
// admission writes. It is not a PCIe transfer or host memory contention.
struct WindowSupplierWork {
    double h2d_mib=0,d2d_mib=0,submits=0;
    std::array<double,4> features() const { return {1.0,h2d_mib,d2d_mib,submits/3.0}; }
    static WindowSupplierWork predict(int h2d,int l2,double fills,double weight_mib,double victim_mib) {
        return {h2d*weight_mib,l2*weight_mib+fills*victim_mib,3*(h2d+l2+fills)};
    }
};

struct WindowSupplierFit {
    PcieModel cpu{};
    double lhs[4][4]{}, rhs[4]{}, coeff[4]{};
    double cpu_slack=0,early_cpu_slack=0,copy_slack=0,fill_rate=0;
    int cpu_slack_samples=0,early_cpu_samples=0,copy_slack_samples=0,fill_samples=0;
    unsigned samples=0;
    bool ready=false,dirty=false;

    void observe(int cpu_rows,const WindowSupplierWork& w,int fills,int jobs,
                 double cpu_ms,double copy_ms,double cpu_wait,double supplier_wait,bool wait_valid=true,bool train_cpu=true) {
        if(!(std::isfinite(cpu_ms) && std::isfinite(copy_ms)) ||
           cpu_ms<0 || copy_ms<0)return;
        if(train_cpu)cpu.sample_cpu(cpu_rows,w.h2d_mib,cpu_ms);
        if(wait_valid && std::isfinite(cpu_wait) && std::isfinite(supplier_wait) &&
           cpu_wait>=0 && supplier_wait>=0) {
            // The final CPU wait is measured AFTER plan and all staged GPU
            // waits. Remove that entire earlier exposed supplier wait from
            // the measured CPU headroom, once. Signed headroom also models
            // host start/dispatch delay outside the timed CPU compute.
            // Early arrival is censored: it gives only a lower bound;
            // it must not overwrite a measured late-arrival headroom.
            if(cpu_rows) {
                const double intrinsic=cpu_ms-cpu_wait-supplier_wait;
                if(cpu_wait>0.01)PcieModel::mean(cpu_slack,cpu_slack_samples,intrinsic);
                else PcieModel::mean(early_cpu_slack,early_cpu_samples,intrinsic);
            }
            PcieModel::mean(copy_slack,copy_slack_samples,copy_ms-supplier_wait);
        }
        if(jobs)PcieModel::mean(fill_rate,fill_samples,double(fills)/jobs);
        const auto x=w.features();
        for(int i=0;i<4;++i) {
            rhs[i]=0.995*rhs[i]+x[i]*copy_ms;
            for(int j=0;j<4;++j)lhs[i][j]=0.995*lhs[i][j]+x[i]*x[j];
        }
        if((++samples&15u)==0)dirty=true;
    }
    void publish(bool solve_cpu=true) {
        if(!dirty)return;
        dirty=false;
        if(samples<16 || cpu.ncpu<8)return;
        if(solve_cpu)cpu.solve_cpu();
        double m[4][5]{};
        for(int i=0;i<4;++i) {
            for(int j=0;j<4;++j)m[i][j]=lhs[i][j]+(i==j && i>0 ? 1e-3*lhs[0][0] : 0.0);
            m[i][4]=rhs[i];
        }
        for(int k=0;k<4;++k) {
            int pivot=k;
            for(int i=k+1;i<4;++i)if(std::abs(m[i][k])>std::abs(m[pivot][k]))pivot=i;
            if(std::abs(m[pivot][k])<1e-12)return;
            for(int j=k;j<5;++j)std::swap(m[k][j],m[pivot][j]);
            for(int i=0;i<4;++i)if(i!=k) {
                const double factor=m[i][k]/m[k][k];
                for(int j=k;j<5;++j)m[i][j]-=factor*m[k][j];
            }
        }
        // Keep slopes nonnegative. Recenter the intercept after clipping
        // correlated coefficients (bytes and copy calls can share a scale).
        double intercept=rhs[0];
        for(int i=1;i<4;++i) {
            coeff[i]=std::max(0.0,m[i][4]/m[i][i]);
            intercept-=coeff[i]*lhs[0][i];
        }
        coeff[0]=std::max(0.0,intercept/lhs[0][0]);
        ready=true;
    }
    double latency(int cpu_rows,const WindowSupplierWork& w) const {
        const auto x=w.features();
        double copy_ms=0;
        for(int i=0;i<4;++i)copy_ms+=x[i]*coeff[i];
        const double cpu_ms=cpu_rows ? cpu.a+cpu.c*cpu_rows+cpu.d*w.h2d_mib : 0.0;
        // The mailbox waits after overlapping work, first for its supplier
        // and separately for CPU results. Avoid paying both service times
        // in full or assuming that all of one overlapped the other.
        // If the device clock is unavailable, compare service branches
        // without pretending mailbox cycles are milliseconds.
        if(!copy_slack_samples)return std::max(copy_ms,cpu_ms);
        const double gpu_wait=std::max(0.0,copy_ms-copy_slack);
        const double intrinsic=cpu_slack_samples?cpu_slack:
                               early_cpu_samples?early_cpu_slack:0.0;
        const double cpu_total=cpu_rows?std::max(0.0,cpu_ms-intrinsic):0.0;
        return std::max(gpu_wait,cpu_total);
    }
};

// A coordinated probe visits every materialized router layer, not just
// the first feasible supplier on the sequential GPU path. A skipped target
// consumes its committed turn; a failed/rolled-back turn does not.
struct WindowProbeRotation {
    std::size_t next=0;
    template<class Layers>
    int target(const Layers& layers) const {
        return layers.empty()?-1:layers[next%layers.size()];
    }
    void commit(std::size_t count) {
        if(count)next=(next%count+1)%count;
    }
};

// Source-aware ordinary async split: L2 exact-key readers must stay on the
// GPU. The ratio is a share of all primary misses (including L2). Only RAM
// misses are legal CPU candidates, and L2 jobs also warm permanent slots.
struct OrdinarySupplierSources {
    uint32_t ram=0,l2=0;
    int missing=0,ram_count=0,l2_count=0;
    template<class Primary,class Extra>
    static OrdinarySupplierSources classify(const int32_t* ids,int count,int experts,
                                             Primary primary,Extra extra) {
        OrdinarySupplierSources out;
        for(int j=0;j<count;++j) {
            const int id=ids[j];
            if(id<0 || id>=experts || primary(id))continue;
            ++out.missing;
            if(extra(id)){out.l2|=1u<<j;++out.l2_count;}
            else {out.ram|=1u<<j;++out.ram_count;}
        }
        return out;
    }
    int capacity(int cap,int free) const {
        return std::min({cap,ram_count,std::max(0,missing-free)});
    }
    template<class Heat>
    uint32_t cpu_mask(int n,int count,bool cold,Heat heat) const {
        uint32_t chosen=0;
        for(int i=0;i<n;++i) {
            int best=-1;
            uint16_t least=0;
            for(int j=count-1;j>=0;--j) {
                if(!(ram&(1u<<j)) || (chosen&(1u<<j)))continue;
                const uint16_t value=cold?heat(j):0;
                if(best<0 || value<least){best=j;least=value;}
            }
            if(best<0)break;
            chosen|=1u<<best;
        }
        return chosen;
    }
};

// A supplier turn belongs to the actual execution/source regime, not the
// request. Saturate at due until a committed, eligible round can spend it.
// A short request, failed attempt or simultaneous outer probe cannot reset it.
struct WindowSupplierCadence {
    static constexpr unsigned interval=8;
    unsigned committed=0;
    bool due() const { return committed>=interval-1; }
    void commit(bool offered) {
        if(offered && due())committed=0;
        else if(committed<interval-1)++committed;
    }
};

// A width's own sample cadence and round-robin cursor must share the same
// measured regime. A single shared counter aliases periodic width choices;
// sharing just the cursor across source/defer classes can alias those too.
struct WindowSupplierProbeState {
    WindowSupplierCadence cadence;
    WindowProbeRotation rotation;
    template<class Layers>
    int target(const Layers& layers) const {
        return cadence.due()?rotation.target(layers):-1;
    }
    void commit(std::size_t count,bool offered) {
        const bool consumed=offered && count && cadence.due();
        if(consumed)rotation.commit(count);
        cadence.commit(consumed);
    }
};

template<std::size_t Widths>
struct WindowSupplierProbes {
    std::array<std::array<std::array<std::array<WindowSupplierProbeState,Widths>,2>,4>,2> state{};
    WindowSupplierProbeState& get(bool replay,unsigned source,bool defer,int width) {
        return state[replay][source][defer][std::size_t(width)];
    }
};

struct WindowWidthFit {
    PcieModel cost{};
    uint64_t observations=0,probes=0,decisions=0;
    WindowSupplierFit supplier;
    unsigned endpoint_fast=0;
    bool dirty=false;

    int probe(int pick,int feasible,int policy) {
        if(policy<=0 || (policy==1 && (++decisions & 63u)!=0))return pick;
        const int direction=(probes&1u)?-1:1;
        const int other=pick+direction;
        ++probes;
        return other<0 || other>feasible ? pick-direction : other;
    }

    template<std::size_t N>
    int choose_supplier(int missing,int l2,int feasible,int fallback,
                        const std::array<int,N>& prefix_rows,double weight_mib,double victim_mib,
                        bool permit_fills,int probe_policy) {
        if(feasible<=0)return 0;
        int pick=std::clamp(fallback,0,feasible);
        if(supplier.ready) {
            double best=std::numeric_limits<double>::infinity();
            for(int i=0;i<=feasible;++i) {
                const int h2d=missing-l2-i;
                const double fills=permit_fills?std::min(1.0,supplier.fill_rate*(h2d+l2)):0.0;
                const double t=supplier.latency(prefix_rows[(std::size_t)i],
                    WindowSupplierWork::predict(h2d,l2,fills,weight_mib,victim_mib));
                if(t<best-1e-6 || (t<=best+1e-6 && i==fallback)){best=t;pick=i;}
            }
        }
        return probe(pick,feasible,probe_policy);
    }

    template<std::size_t N>
    int choose_pair(bool source_fit,int missing,int l2,int feasible,int fallback,
                    const std::array<int,N>& prefix_rows,double weight_mib,double victim_mib,
                    bool permit_fills,bool& distinct,int probe_policy=0,bool* endpoint_probe=nullptr,
                    bool* opportunity=nullptr) {
        if(endpoint_probe)*endpoint_probe=false;
        if(feasible<=0)return 0;
        if(opportunity)*opportunity=true;
        // Both policies have the same legal candidates/caps and L2
        // readers. The historical count fit remains the baseline.
        const int baseline=choose(missing,feasible,fallback,prefix_rows,0);
        const int chosen=source_fit && supplier.ready?
            choose_supplier(missing,l2,feasible,fallback,prefix_rows,weight_mib,victim_mib,permit_fills,0):baseline;
        distinct|=chosen!=baseline;
        const int sampled=probe(chosen,feasible,probe_policy);
        if(endpoint_probe)*endpoint_probe=chosen==0 && sampled>0;
        return sampled;
    }

    // CPU=0 gives no positive CPU fit observations. At that endpoint a
    // CPU-only service change can remain hidden for many hundreds of
    // windows. Two separately budgeted positive probes must both report
    // clearly lower service than the current count and source predictors.
    // Re-enter the existing measured cold-start path for CPU only, not the
    // PCIe/copy model or expert cache. Normal assignments then re-fit it.
    bool recover_pair_cpu(int cpu_rows,int gpu_jobs,const WindowSupplierWork& work,double cpu_ms) {
        if(cpu_rows<=0 || !std::isfinite(cpu_ms) || cpu_ms<=0.)return false;
        const double count_prediction=cost.a+cost.c*cpu_rows+cost.d*gpu_jobs;
        const auto& c=supplier.cpu;
        const double source_prediction=c.a+c.c*cpu_rows+c.d*work.h2d_mib;
        if(!cost.ready() || !supplier.ready ||
           !(2.*cpu_ms<count_prediction && 2.*cpu_ms<source_prediction)) {
            endpoint_fast=0;return false;
        }
        if(++endpoint_fast<2)return false;
        endpoint_fast=0;
        const auto clear=[](PcieModel& p) {
            p.ncpu=0;p.a=p.c=p.d=0.;
            for(int i=0;i<3;++i) {
                p.B[i]=0.;
                for(int j=0;j<3;++j)p.A[i][j]=0.;
            }
        };
        clear(cost);clear(supplier.cpu);
        supplier.ready=false;
        supplier.cpu_slack=supplier.early_cpu_slack=0.;
        supplier.cpu_slack_samples=supplier.early_cpu_samples=0;
        return true;
    }

    // Assess feasible prefixes by actual CPU rows and remaining distinct DMA
    // weights. Learning the two service branches separately avoids the zero
    // wall-stall samples of well-overlapped jobs making either branch free.
    template<std::size_t N>
    int choose(int missing,int feasible,int fallback,const std::array<int,N>& prefix_rows,int probe_policy=1) {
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
        return probe(pick,feasible,probe_policy);
    }

    void observe(int cpu_rows,int gpu_jobs,double cpu_ms,double copy_ms) {
        cost.on=true;
        cost.sample(cpu_rows,gpu_jobs,cpu_ms,copy_ms);
        if((++observations&15u)==0)dirty=true;
    }
    void publish() {
        if(dirty){cost.solve();dirty=false;}
        supplier.publish();
    }
};

} // namespace strata::hy4_flash
