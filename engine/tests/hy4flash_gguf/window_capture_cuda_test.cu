#include "strata/hy4flash_gguf/window_capture_retry.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

using namespace strata::hy4_flash;
__global__ void append(int* rows, int pos, int count) {
    if (threadIdx.x < count) ++rows[pos+threadIdx.x];
}
static void check(bool valid, const char* message) {
    if (!valid) { std::fprintf(stderr,"FAIL: %s\n",message); std::exit(1); }
}
static void checked(cudaError_t e) { check(e==cudaSuccess,cudaGetErrorString(e)); }

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) {
        std::puts("SKIP: CUDA device unavailable");
        return 77;
    }
    cudaStream_t stream=nullptr;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    int* rows=nullptr;
    checked(cudaMalloc(&rows,64*sizeof(int)));
    checked(cudaMemsetAsync(rows,0,64*sizeof(int),stream));
    checked(cudaStreamSynchronize(stream));
    int pos=0, notifications=0;
    bool graphs=true;
    std::string err;
    for (int w : {4,4,4,4,4,2,7,1}) {
        check(run_window_capture_retry(err,[&](WindowCaptureRetry* retry) {
            if (graphs && pos==16) {
                checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                append<<<1,32,0,stream>>>(rows,pos,w);
                // The runtime documents synchronization on a capturing stream
                // as prohibited. This is a genuine driver capture invalidation.
                const auto unsupported=cudaStreamSynchronize(stream);
                check(unsupported==cudaErrorStreamCaptureUnsupported,"injected invalidation");
                cudaStreamCaptureStatus status=cudaStreamCaptureStatusNone;
                const auto queried=cudaStreamIsCapturing(stream,&status);
                cudaGraph_t abandoned=nullptr;
                const auto ended=cudaStreamEndCapture(stream,&abandoned);
                check(!abandoned,"invalidated graph was not returned");
                WindowCaptureRecovery tx{true,true,
                    queried==cudaSuccess && status==cudaStreamCaptureStatusInvalidated &&
                    ended==cudaErrorStreamCaptureInvalidated,false};
                retry->safe=tx.can_retry(
                    [] { const auto e=cudaGetLastError(); return e==cudaSuccess ||
                        e==cudaErrorStreamCaptureInvalidated || e==cudaErrorStreamCaptureUnsupported; },
                    [] {return true;}, // no mailbox in this minimal graph
                    [&] {cudaStreamCaptureStatus st; return cudaStreamIsCapturing(stream,&st)==cudaSuccess &&
                        st==cudaStreamCaptureStatusNone;},
                    [&] {return cudaStreamSynchronize(stream)==cudaSuccess;},
                    [] {return cudaDeviceSynchronize()==cudaSuccess;},
                    [] {return cudaPeekAtLastError()==cudaSuccess;}, [] {return true;});
                check(retry->safe,"real CUDA stream recovered");
                graphs=false;
                err="injected capture invalidation";
                return false;
            }
            append<<<1,32,0,stream>>>(rows,pos,w);
            checked(cudaGetLastError());
            checked(cudaStreamSynchronize(stream));
            pos+=w;
            return true;
        },[&]{++notifications;}),"window");
    }
    int host[64]={};
    checked(cudaMemcpy(host,rows,sizeof(host),cudaMemcpyDeviceToHost));
    for (int i=0;i<64;i++) check(host[i]==(i<pos?1:0),"captured rows did not execute; eager writes once");
    check(notifications==1,"one fallback");
    checked(cudaFree(rows));
    checked(cudaStreamDestroy(stream));
    std::puts("PASS real CUDA invalidation, recovery and exact row writes");
}
