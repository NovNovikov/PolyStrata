#include "strata/hy4flash_gguf/window_capture_retry.hpp"

#include <cstdlib>
#include <cstdio>
#include <vector>
#include <stdexcept>

using strata::hy4_flash::WindowCaptureRecovery;

static void check(bool result, const char* text) {
    if (!result) { std::fprintf(stderr, "FAIL: %s\n", text); std::exit(1); }
}

struct Runtime {
    int call = 0;
    int fail = -1;
    bool retry(WindowCaptureRecovery state) {
        // Exact production operation sequence; fail at any one CUDA state,
        // mailbox state, or barrier. The last check is the post-drain epoch.
        auto step = [&] { return call++ != fail; };
        return state.can_retry(step, step, step, step, step, step);
    }
};

int main() {
    const WindowCaptureRecovery recording_failure{true, true, true, false};
    Runtime ok;
    check(ok.retry(recording_failure) && ok.call == 7, "invalidated and discarded unlaunched capture");
    // All checks must succeed: sticky error clear, unchanged pre-drain, no
    // capture, stream drained, device drained, no sticky error, unchanged post.
    for (int i=0;i<7;++i) {
        Runtime fault{0,i};
        check(!fault.retry(recording_failure) && fault.call==i+1, "fault must fail closed");
    }
    for (int i=0;i<4;++i) {
        auto state=recording_failure;
        if (i==0) state.enabled=false;                 // full tier, peer, plain/MTP
        if (i==1) state.unlaunched_failure=false;       // completed recording
        if (i==2) state.recoverable_error=false;        // non-capture failure
        if (i==3) state.launch_attempted=true;          // may have mutated KV
        Runtime fault;
        check(!fault.retry(state) && fault.call==0, "non-eligible failure must never retry");
    }
    using strata::hy4_flash::window_graph_requested;
    for (bool windows : {false,true})
        for (bool dfly : {false,true})
            for (bool decode : {false,true}) {
                check(window_graph_requested(windows,dfly,-1,decode) ==
                      (decode && !(windows && dfly)), "platform default");
                check(window_graph_requested(windows,dfly,1,decode), "explicit enable");
                check(!window_graph_requested(windows,dfly,0,decode), "explicit disable");
            }
    using strata::hy4_flash::WindowCaptureRetry;
    using strata::hy4_flash::run_window_capture_retry;
    // The exact production one-retry wrapper, using an injected record failure
    // and a row-level stand-in for the unlaunched/committed KV transaction.
    int len=12124, emitted=0, notices=0;
    bool graphs=true;
    std::vector<int> committed;
    std::string err;
    for (int w : {4,4,4,4,4,2,7,1}) {
        const int base=len;
        int attempts=0;
        const bool ok=run_window_capture_retry(err, [&](WindowCaptureRetry* ticket) {
            ++attempts;
            if (graphs && committed.size()==16) {
                Runtime runtime;
                check(ticket && runtime.retry(recording_failure), "prelaunch fault before any KV write");
                ticket->safe=true;
                graphs=false;
                throw std::runtime_error("injected driver invalidation");
            }
            for (int i=0;i<w;++i) committed.push_back(base+i);
            len+=w;
            emitted+=w;
            return true;
        }, [&] {
            ++notices;
            check(len==base && !err.empty(), "fallback retained exact position and error");
        });
        check(ok && len==base+w && attempts==(base==12140?2:1), "one eager pass");
    }
    check(notices==1 && committed.size()==static_cast<std::size_t>(emitted), "one fallback per session");
    for (int i=0;i<emitted;++i) check(committed[i]==12124+i, "no duplicated/dropped KV row");
    // A real launch failure, cancellation, or ordinary failed pass must not
    // retry. A second failed eager attempt is terminal too.
    for (bool safe : {false,true}) {
        int calls=0;
        const bool ok=run_window_capture_retry(err,[&](WindowCaptureRetry* ticket) {
            ++calls;
            if (ticket) ticket->safe=safe;
            err="failure";
            return false;
        }, []{});
        check(!ok && calls==(safe?2:1), "never retry failed launch/cancel, never recurse");
    }
    std::puts("PASS 12 capture recovery cases, 24 graph policy cases, repeated/changing window lifecycle");
}
