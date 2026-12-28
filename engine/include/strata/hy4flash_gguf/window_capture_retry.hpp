#pragma once
#include <exception>
#include <string>

// Host-side transaction boundary for one attempted DFly verification graph.
// The actual record is discarded by the runtime, never replayed after failure.
// Tests inject failures in each operation below without requiring a GPU.
namespace strata::hy4_flash {

// Only the affected Windows partial-residency external DFly route is
// conservative by default. An explicit environment value always wins;
// the full-resident verify graph and ordinary decode do not use this flag.
constexpr bool window_graph_requested(bool windows, bool dfly_window, int override_value,
                                      bool decode_graphs) noexcept {
    return override_value >= 0 ? override_value != 0 :
           decode_graphs && !(windows && dfly_window);
}

// Keep failed handles owned, never pretend a rejected destruction succeeded.
template <class Handle, class Destroy>
bool retire_capture_handle(Handle& handle, Destroy destroy) {
    if (!handle) return true;
    if (!destroy(handle)) return false;
    handle = nullptr;
    return true;
}

struct WindowCaptureRecovery {
    bool enabled = false;
    bool unlaunched_failure = false;
    bool recoverable_error = false;
    bool launch_attempted = false;
    bool cleanup_ok = true;

    template <class ClearError, class Unchanged, class CaptureEnded,
              class DrainStream, class DrainDevice, class NoError, class RetireCached>
    bool can_retry(ClearError clear_error, Unchanged unchanged,
                   CaptureEnded capture_ended, DrainStream drain_stream,
                   DrainDevice drain_device, NoError no_error, RetireCached retire_cached) const {
        return enabled && unlaunched_failure && recoverable_error && !launch_attempted && cleanup_ok &&
               clear_error() && unchanged() && capture_ended() &&
               drain_stream() && drain_device() && no_error() && unchanged() &&
               retire_cached() && no_error();
    }
};

struct WindowCaptureRetry {
    bool safe = false;
    // The per-pass stream is destroyed after the recovery guard unwinds.
    // A final cleanup failure must revoke the earlier tentative ticket.
    bool finalize_cleanup(bool ok) {
        if (!ok) safe = false;
        return ok;
    }
};

// One attempt may report that its failed recording never executed. It is
// the only circumstance in which we retry the exact input. The second pass
// receives no recovery ticket, so neither repeated faults nor failed launches
// can recurse or duplicate a committed token.
template <class Attempt, class Notify>
bool run_window_capture_retry(std::string& err, Attempt attempt, Notify notify) {
    WindowCaptureRetry ticket;
    bool ok = false;
    try {
        ok = attempt(&ticket);
    } catch (const std::exception& e) {
        if (!ticket.safe) throw;
        err = e.what();
    }
    if (!ok && ticket.safe) {
        notify();
        err.clear();
        return attempt(nullptr);
    }
    return ok;
}

}  // namespace strata::hy4_flash
