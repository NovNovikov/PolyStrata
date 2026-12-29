#pragma once
#include "strata/hy4flash_gguf/pcie_model.hpp"
#include "strata/hy4flash_gguf/window_cpu_policy.hpp"


#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::hy4_flash {

/// Opt-in self-calibration guard (`STRATA_HY4_FLASH_CPU_PCIE_GUARD=1`, default OFF) modeled on CpuMoeMissPool (#11104).
inline bool cpu_pcie_guard_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_CPU_PCIE_GUARD");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

/// Self-calibration predicate comparing fitted PCIe DMA ms/expert (`model.g`) against fitted CPU ms/expert (`model.c`).
/// Dimensionless ratio `c / g == link_gbs / cpu_gbs` mirrors CpuMoeMissPool (#10761, #11104):
///   * Fast PCIe regime (`g <= 0.20 ms/exp`, typical >= 20 GB/s PCIe 4/5):
///     fires when `c >= 1.35 * g`, or when CPU is below fast-CPU threshold (`c >= 0.14 ms/exp`) and `c >= 0.80 * g`.
///   * Mid PCIe regime (`0.20 < g <= 0.50 ms/exp`, typical 10-20 GB/s PCIe 3.0 x16 / 4.0 x8):
///     requires `c >= 1.50 * g` so competitive CPU pools remain hybrid (#11104).
///   * Slow PCIe regime (`g > 0.50 ms/exp`, < 10 GB/s): never suppresses CPU offload.
inline bool pcie_link_beats_cpu(const PcieModel& model) noexcept {
    if (!model.ready() || !(model.g > 1e-6) || !(model.c > 0.0)) return false;
    if (model.g > 0.50) return false;
    if (model.g <= 0.20) {
        return (model.c >= 1.35 * model.g) || (model.c >= 0.14 && model.c >= 0.80 * model.g);
    }
    return model.c >= 1.50 * model.g;
}

// A fit calibrated mostly at zero or one CPU expert cannot distinguish fixed
// overhead from marginal cost. Occasionally measure a wider batch on a layer
// where free GPU slots and the configured CPU cap actually permit it.
struct CpuSplitProbe {
    bool enabled = false;
    bool pcie_guard = cpu_pcie_guard_enabled();
    std::uint64_t trials = 0, overpredicted = 0;

    int choose(int planned, int capacity, const PcieModel& model) {
        pending = false;
        if (capacity < 2 || !model.ready()) return planned;
        if (pcie_guard && planned == 0 && pcie_link_beats_cpu(model)) return planned;
        if (planned >= 2) {
            remaining = interval = 32;
            return planned;
        }
        if (--remaining > 0) return planned;
        const int target = (trials % 2 == 0) ? 2 : 4;
        ++trials;
        pending = true;
        interval = std::min(256, 2 * interval);
        remaining = interval;
        return std::min(capacity, target);
    }

    void observe(const PcieModel& model, int cpu, int gpu, double actual_ms) {
        if (!pending) return;
        pending = false;
        const double expected_ms = model.a + model.c * cpu + model.d * gpu;
        if (expected_ms > 1.5 * actual_ms) {
            ++overpredicted;
            remaining = interval = 8;
        }
    }

private:
    int remaining = 32, interval = 32;
    bool pending = false;
};

// Used by the single-token async planner. GPU timing and the no-CPU baseline
// are observed immediately, even when the corresponding CPU sample is delayed.
struct CpuSplitFit {
    enum class Mode { Ordinary, SkipFirst, Huber, Bounded };
    static constexpr int kNarrowBatchMaxMiss = 8;
    Mode mode = Mode::Ordinary;
    bool pcie_guard = cpu_pcie_guard_enabled();
    mutable bool link_beats_cpu = false;
    mutable std::uint64_t pcie_guard_trips = 0;
    std::uint64_t observed = 0, downweighted = 0;
    double first_ms = 0, first_weight = 0;

    bool configure_auto(const char* value) {
        if (!value || std::strcmp(value, "bounded") == 0) mode = Mode::Bounded;
        else if (std::strcmp(value, "ordinary") == 0) mode = Mode::Ordinary;
        else if (std::strcmp(value, "skip-first") == 0) mode = Mode::SkipFirst;
        else if (std::strcmp(value, "huber") == 0) mode = Mode::Huber;
        else return false;
        return true;
    }

    const char* name() const {
        switch (mode) {
            case Mode::Ordinary:  return "ordinary";
            case Mode::SkipFirst: return "skip-first";
            case Mode::Huber:     return "huber";
            case Mode::Bounded:   return "bounded";
        }
        return "unknown";
    }

    void solve(PcieModel& model,bool solve_gpu=true) const {
        if (mode != Mode::Bounded) {
            model.solve_cpu();
            if(solve_gpu)model.solve_gpu();
            apply_pcie_guard(model);
            return;
        }
        if(solve_gpu)model.solve_gpu();
        if (model.ncpu < 8) {
            link_beats_cpu = false;
            return;
        }

        // Fit in coordinates (a, c-d, d) to enforce the cost bounds with the same ridge penalty.
        const double ridge = 1e-3 * model.A[0][0];
        const double cc = model.A[1][1] + ridge;
        const double cp = model.A[1][2];
        const double pp = model.A[2][2] + ridge;
        const double gram[3][3] = {
            {model.A[0][0], model.A[0][1], model.A[0][1] + model.A[0][2]},
            {model.A[0][1], cc, cc + cp},
            {model.A[0][1] + model.A[0][2], cc + cp, cc + 2*cp + pp}
        };
        const double rhs[] = {model.B[0], model.B[1], model.B[1] + model.B[2]};
        // With three coefficients there are only seven nonempty active sets.
        // Each reduced Gram matrix is positive definite thanks to the ridge.
        double best_gain = 0;
        double best[3] = {};
        for (unsigned mask = 1; mask < 8; ++mask) {
            int active[3], n = 0;
            for (int j = 0; j < 3; ++j)
                if (mask & (1u << j)) active[n++] = j;
            double matrix[3][4] = {};
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) matrix[j][k] = gram[active[j]][active[k]];
                matrix[j][n] = rhs[active[j]];
            }
            for (int j = 0; j < n; ++j) {
                for (int k = j + 1; k < n; ++k) {
                    const double factor = matrix[k][j] / matrix[j][j];
                    for (int col = j + 1; col <= n; ++col) matrix[k][col] -= factor * matrix[j][col];
                }
            }
            double x[3] = {}, gain = 0;
            bool feasible = true;
            for (int j = n - 1; j >= 0; --j) {
                double r = matrix[j][n];
                for (int k = j + 1; k < n; ++k) r -= matrix[j][k] * x[active[k]];
                x[active[j]] = r / matrix[j][j];
                feasible = feasible && x[active[j]] >= 0;
                gain += rhs[active[j]] * x[active[j]];
            }
            // At a face optimum x'Gram x == x'rhs, so gain is the loss reduction.
            if (feasible && gain > best_gain) {
                best_gain = gain;
                std::copy_n(x, 3, best);
            }
        }
        model.a = best[0];
        model.c = best[1] + best[2];
        model.d = best[2];
        apply_pcie_guard(model);
    }

    void sample(PcieModel& model, int cpu, int gpu, double cpu_ms, double gpu_ms) {
        model.sample_gpu(gpu, gpu_ms);
        sample_cpu(model,cpu,gpu,cpu_ms);
    }

    void sample_cpu(PcieModel& model,int cpu,int gpu,double cpu_ms) {
        if (!cpu) {
            model.sample_cpu(0, gpu, cpu_ms);
            return;
        }
        if (++observed == 1) first_ms = cpu_ms;
        if (mode != Mode::Huber) {
            if (observed == 1 && mode == Mode::SkipFirst) return;
            if (observed == 1) first_weight = 1;
            model.sample_cpu(cpu, gpu, cpu_ms);
            return;
        }
        batch[count++] = {cpu, gpu, cpu_ms};
        if (count == size) {
            fit_batch(model);
            count = 0;
        }
    }

private:
    static constexpr int size = 16;

    void apply_pcie_guard(PcieModel& model) const {
        link_beats_cpu = pcie_guard && pcie_link_beats_cpu(model);
        if (!link_beats_cpu) return;
        ++pcie_guard_trips;
        // Raise only the solved fixed intercept `a` (leaving sufficient statistics A/B and marginal `c` intact):
        // narrow single-token misses (<= kNarrowBatchMaxMiss) route 100% to PCIe DMA, periodic 1-in-64 exploration
        // still re-measures CPU for automatic recovery, and wide batches (> kNarrowBatchMaxMiss) still use CPU.
        const double floor_a = model.g0 + static_cast<double>(kNarrowBatchMaxMiss) * model.g;
        if (model.a < floor_a) model.a = floor_a;
    }
    struct Observation { int cpu, gpu; double ms; };
    std::array<Observation, size> batch{};
    int count = 0;

    static double median(std::array<double, size> values) {
        std::sort(values.begin(), values.end());
        return 0.5 * (values[size / 2 - 1] + values[size / 2]);
    }

    void fit_batch(PcieModel& model) {
        auto fit = model;
        if (!model.ncpu) {
            std::array<double, size> per_expert{};
            for (int i = 0; i < size; ++i) per_expert[i] = batch[i].ms / batch[i].cpu;
            fit.c = median(per_expert);
        }
        // Reweight this batch against its workload-dependent CPU prediction.
        // Restart from the pre-batch sufficient statistics on every iteration so
        // each observation ages the history once, regardless of iteration count.
        for (int pass = 0; pass < 4; ++pass) {
            std::array<double, size> residual{};
            for (int i = 0; i < size; ++i) {
                const auto& row = batch[i];
                residual[i] = std::abs(row.ms - (fit.a + fit.c * row.cpu + fit.d * row.gpu));
            }
            // Median absolute residual about zero estimates the noise scale.
            // The branch clock has microsecond resolution.
            const double cutoff = std::max(0.001, 1.345 * 1.4826 * median(residual));
            fit = model;
            for (int i = 0; i < size; ++i) {
                const auto& row = batch[i];
                const double weight = residual[i] <= cutoff ? 1.0 : cutoff / residual[i];
                fit.sample_cpu(row.cpu, row.gpu, row.ms, weight);
                if (pass == 3) {
                    downweighted += weight < 1.0;
                    if (observed == size && i == 0) first_weight = weight;
                }
            }
            fit.solve_cpu();
        }
        model = fit;
    }
};

// Ordinary overlay policy is separate from the PCIe-only estimator. Preserve
// the existing selectable CPU regression and adaptive experiments, but fit
// GPU branch cost against actual H2D and D2D bytes/calls, not total misses.
struct OrdinaryTierFit {
    WindowWidthFit width;
    PcieModel cpu_model;
    CpuSplitFit cpu_fit;
    CpuSplitProbe cpu_probe;
    bool configured=false;
    unsigned solves=0;

    void configure(const CpuSplitFit& fit,const CpuSplitProbe& probe) {
        if(configured)return;
        configured=true;
        cpu_fit.mode=fit.mode;cpu_fit.pcie_guard=fit.pcie_guard;
        cpu_probe.enabled=probe.enabled;cpu_probe.pcie_guard=probe.pcie_guard;
        cpu_model.on=true;
    }
    template<std::size_t N>
    int choose(int missing,int l2,int feasible,int fallback,const std::array<int,N>& rows,
               double expert_mib,double victim_mib) {
        // CPU fit uses actual H2D job count, whereas the supplier fit uses MiB.
        if(expert_mib>0)width.supplier.cpu.d=cpu_model.d/expert_mib;
        int count=width.choose_supplier(missing,l2,feasible,fallback,rows,expert_mib,victim_mib,true,1);
        if(cpu_probe.enabled)count=cpu_probe.choose(count,feasible,cpu_model);
        return count;
    }
    void observe(int cpu_rows,int h2d_jobs,int gpu_jobs,int fills,const WindowSupplierWork& work,
                 double cpu_ms,double gpu_ms,double expert_mib) {
        if(cpu_probe.enabled)cpu_probe.observe(cpu_model,cpu_rows,h2d_jobs,cpu_ms);
        cpu_fit.sample_cpu(cpu_model,cpu_rows,h2d_jobs,cpu_ms);
        ++cpu_model.ngpu;cpu_model.ngpu_p+=h2d_jobs>0;
        auto& m=width.supplier;
        m.cpu.ncpu=cpu_model.ncpu;
        m.observe(cpu_rows,work,fills,gpu_jobs,cpu_ms,gpu_ms,0,0,false,false);
        if(!m.dirty)return;
        m.publish(false);
        if(!m.ready)return;
        // Give the existing optional PCIe guard the fitted H2D marginal
        // only; D2D reads and admission writes are not PCIe bandwidth.
        cpu_model.g0=m.coeff[0];cpu_model.g=m.coeff[1]*expert_mib+m.coeff[3];
        cpu_fit.solve(cpu_model,false);
        m.cpu.a=cpu_model.a;m.cpu.c=cpu_model.c;
        m.cpu.d=expert_mib>0?cpu_model.d/expert_mib:0;
        ++solves;
    }
};

}  // namespace strata::hy4_flash
