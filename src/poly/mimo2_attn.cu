// src/poly/mimo2_attn.cu - see the header.  The reference for every formula is llama.cpp's mimo2 graph
// (src/models/mimo2.cpp): NeoX rotary on the first n_rot values, scores q.k / sqrt(dim_k), a key hidden when
// p - key_pos >= window, and on a window layer one sink logit a query head in the softmax's sum.
//
// Two attend kernels behind one entry, split by how many rows the call carries:
// - a call of kMmaRows rows or more (a prompt batch) takes mimo2_attend_mma_kernel: the tensor cores, the shape
//   of kernels.cu's attn_flash128_kernel drawn for MiMo's head - 64 query rows a block (8 tokens x 8 heads),
//   keys 64 at a time through shared memory, S = Q K^T and O += P V on mma.m16n8k16 with the sums in floats,
//   each row's softmax kept online so no score ever leaves the registers.  A block's eight heads share their
//   kv head (which the model's ratios 16 to 1 and 8 to 1 give), so one fetch of a key row feeds eight heads'
//   scores where the reference walked the rows eight times at two bytes a value.  The walk starts at a
//   multiple of 64 keys, so a token's keys fall in the same blocks whatever tokens the call has beside it,
//   and the causal and window masks, the ring's rows and the sink's weight join per row as the reference has
//   them.  The queries and the weights round to halves and the products sum floats, as Flint's does.
// - fewer rows (a decoded token, a guess block) take mimo2_attend_split_kernel unchanged: with few queries the
//   card is kept busy splitting one head's keys across warps, not by walking per (token, head), and the
//   recorded decode launches keep the grid they were captured with.
// The launch picks the tensor cores only where they are (Ampere or later) and the head ratios divide the
// blocks; everywhere else the split kernel answers.  STRATA_MIMO_ATTN_TRACE=1 prints every call's chosen
// kernel and CUDA time to stderr - off by default, and the time it measures is the attention's own.
#include "mimo2_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kMaxRot = 256;      // a rope block keeps a head's turned part in shared
constexpr int kMaxDims = 256;     // dim_k values a rope block keeps in shared
constexpr int kMmaRows = 64;      // rows from which the tensor cores' tile has enough blocks to win

void checked(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        (void)cudaGetLastError(); // callers get the exception, not the same stale status on the next launch
        throw Mimo2AttentionError(std::string("mimo2 attention: ") + what + ": " + cudaGetErrorString(result));
    }
}

// The tensor cores' m16n8k16 step and ldmatrix need Turing; AMD builds have neither and never launch these
// kernels (the entry checks the card).  Turing runs the step as two of k = 8 on the same registers.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
#define STRATA_MIMO_MMA 0
#else
#define STRATA_MIMO_MMA 1
#endif

#if STRATA_MIMO_MMA
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 16 bytes from global to shared memory, or zeros where `whole` is false; asynchronous from Ampere on.
__device__ __forceinline__ void flash_copy(half* dst, const half* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// Wait until at most `ahead` of the thread's groups are still on their way.
template <int ahead> __device__ __forceinline__ void flash_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
#else
    (void) ahead;
#endif
}
#endif  // STRATA_MIMO_MMA

// The fused row of one token: q (n_head heads of dim_k), k (kv_heads heads of dim_k), v (kv_heads heads of dim_v).
// A block turns one head: its values i < n_rot pair with i - n_rot / 2 and i + n_rot / 2 (ggml's NeoX rule,
// the same formula head_norm_rope_kernel uses with the norm's scale at 1), the rest leave as they came.
// No norm: MiMo norms its streams before the projection, not a head at a time.
__global__ void mimo2_rope_split_kernel(const float* __restrict__ src, int row, float* __restrict__ q,
                                        float* __restrict__ k, float* __restrict__ v, int dim_k, int dim_v,
                                        int n_head, int kv_heads, int n_rot, float theta_scale,
                                        long long pos, const long long* __restrict__ at) {
    const int tok = blockIdx.y;
    const int h = blockIdx.x;
    const float* x = src + size_t(tok) * row;
    const long long own = (at ? *at : pos) + tok;
    const int half = n_rot / 2;
    if (h < n_head) {                                   // a query head: turn, into q
        x += size_t(h) * dim_k;
        float* y = q + (size_t(tok) * n_head + h) * dim_k;
        for (int i = threadIdx.x; i < dim_k; i += blockDim.x) {
            if (i >= n_rot) { y[i] = x[i]; continue; }
            const int j = i < half ? i : i - half;
            const float turn = float(own) * powf(theta_scale, float(j));
            const float x0 = x[j], x1 = x[j + half];
            y[i] = i < half ? x0 * cosf(turn) - x1 * sinf(turn) : x0 * sinf(turn) + x1 * cosf(turn);
        }
        return;
    }
    const int kvh = h - n_head;
    const int n_kv = kv_heads;
    if (kvh < n_kv) {                                   // a key head: turn, into k
        x += size_t(n_head) * dim_k + size_t(kvh) * dim_k;
        float* y = k + (size_t(tok) * n_kv + kvh) * dim_k;
        for (int i = threadIdx.x; i < dim_k; i += blockDim.x) {
            if (i >= n_rot) { y[i] = x[i]; continue; }
            const int j = i < half ? i : i - half;
            const float turn = float(own) * powf(theta_scale, float(j));
            const float x0 = x[j], x1 = x[j + half];
            y[i] = i < half ? x0 * cosf(turn) - x1 * sinf(turn) : x0 * sinf(turn) + x1 * cosf(turn);
        }
        return;
    }
    if (kvh - n_kv < n_kv) {                            // a value head: as it came, into v
        x += size_t(n_head + n_kv) * dim_k + size_t(kvh - n_kv) * dim_v;
        float* y = v + (size_t(tok) * n_kv + (kvh - n_kv)) * dim_v;
        for (int i = threadIdx.x; i < dim_v; i += blockDim.x) y[i] = x[i];
    }
}

// One block a (token, query head): the warp's keys from the token's window, an online softmax a warp, the four
// warps' sums merged through shared.  A key's dim_k values are a lane's dim_k / 32 of them, its dim_v values a
// lane's dim_v / 32; the head's sink, when the layer has them, joins the merged sum as one more logit.
// The reference's shape, kept for the calls with few rows: see the file's header for why.
// With splits > 1 the z-th block group of the grid takes its slice of the head's keys - at 50 000 keys a
// decoded token gave the card n_head blocks and no more, half its SMs given nothing - and writes a partial
// (max, sum, weighted value, the sink NOT in it) instead of the answer; mimo2_attend_reduce_kernel
// merges the slices, adds the sink once, and divides.  splits == 1 leaves the old path's lines untouched.
// The template BATCH is the keys one warp takes per round of its loop: 1 is the loop of every earlier
// build to the byte; 2, 4, 8 take the round's keys as a group, so the group's K loads are all in flight
// before a dot consumes one and the shuffle chains run side by side.  A runtime batch shared one kernel's
// registers between both shapes and the 1024-thread launch stopped fitting ("too many resources") for
// every setting at once; compiled per BATCH, the default kernel is the old kernel's registers again.
template <int BATCH>
__global__ void __launch_bounds__(BATCH == 1 ? 32 * WARP : 16 * WARP)
mimo2_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kcache,
                                          const uint16_t* __restrict__ vcache, long long pos, int rows,
                                          float* __restrict__ out, int dim_k, int dim_v, int n_head, int kv_heads,
                                          float scale, int window, int ring, const long long* __restrict__ at,
                                          const float* __restrict__ sinks, int splits,
                                          float* __restrict__ part) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= rows) return;
    const long long p = (at ? *at : pos) + t;           // this token's position
    const int per = n_head / kv_heads;
    const int kvh = h / per;
    const long long lo = window > 0 && p >= window ? p - window + 1 : 0;
    const int n_keys = int(p - lo) + 1;
    // this group's slice of the keys, its size rounded up to whole 64s so the loads stay line-aligned
    const int C = splits > 1 ? ((n_keys + splits - 1) / splits + 63) & ~63 : n_keys;
    const int k0 = splits > 1 ? blockIdx.z * C : 0;
    const int k1 = splits > 1 ? min(k0 + C, n_keys) : n_keys;
    if (splits > 1 && k0 >= k1) {
        // An empty slice is the identity of the merge. A fabricated max=0
        // would underflow real negative logits when the slices are rescaled.
        float* ps = part + ((size_t(t) * n_head + h) * splits + blockIdx.z) * (dim_v + 2);
        if (threadIdx.x == 0) { ps[0] = -INFINITY; ps[1] = 0.f; }
        for (int i = int(threadIdx.x); i < dim_v; i += int(blockDim.x)) ps[2 + i] = 0.f;
        return;
    }

    const float* qh = q + (size_t(t) * n_head + h) * dim_k;
    const uint16_t* kc = kcache + size_t(kvh) * dim_k;  // + row * kv_heads * dim_k
    const uint16_t* vc = vcache + size_t(kvh) * dim_v;

    const int lane = threadIdx.x & (WARP - 1);
    const int warp = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);

    // the head's sink: one more logit, weighing no value
    float m = -INFINITY, s = 0.f;
    float acc[8];
    const int vpr = dim_v / WARP;                       // a lane's values of a key, 8 at most
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;

    __shared__ float qs[kMaxDims];                      // the query's values, read into shared once
    for (int i = int(threadIdx.x); i < dim_k; i += int(blockDim.x)) qs[i] = qh[i];
    __syncthreads();

    // batch rounds first, whole groups only; whatever keys the rounds do not fill walk below, one at a
    // time, in the loop every earlier build ran - BATCH 1 compiles to that loop alone
    int kb = k0;
    if (BATCH > 1) {
        kb = k0 + ((k1 - k0) / (warps * BATCH)) * (warps * BATCH);
        for (int key0 = k0 + warp * BATCH; key0 < kb; key0 += warps * BATCH) {
            float dot[BATCH];
            const uint16_t* kr[BATCH];
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                dot[j] = 0.f;
                const long long row = lo + key0 + j;
                const long long cr = ring ? row % ring : row;
                kr[j] = kc + size_t(cr) * kv_heads * dim_k;
            }
            for (int i = lane; i < dim_k; i += WARP)
#pragma unroll
                for (int j = 0; j < BATCH; ++j)
                    dot[j] += qs[i] * __half2float(__ushort_as_half(kr[j][i]));
#pragma unroll
            for (int d = WARP / 2; d >= 1; d >>= 1)
#pragma unroll
                for (int j = 0; j < BATCH; ++j)
                    dot[j] += __shfl_down_sync(0xffffffffu, dot[j], d);
            float nm = m;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {           // dot becomes the score, staying one register a key
                dot[j] = __shfl_sync(0xffffffffu, dot[j], 0) * scale;
                nm = dot[j] > nm ? dot[j] : nm;
            }
            const float shrink = expf(m - nm);
            float add[BATCH], gs = 0.f;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) { add[j] = expf(dot[j] - nm); gs += add[j]; }
            // the values join one key at a time: holding BATCH * vpr of them in flight per thread pushed
            // the kernel over the 64-register budget of a 1024-thread block, and a launch that does not
            // fit simply does not happen - quietly, until something checks (the entry now does)
            for (int t = 0; t < vpr; ++t) acc[t] *= shrink;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                const long long row = lo + key0 + j;
                const long long cr = ring ? row % ring : row;
                const uint16_t* vrow = vc + size_t(cr) * kv_heads * dim_v;
                for (int t = 0; t < vpr; ++t)
                    acc[t] += add[j] * __half2float(__ushort_as_half(vrow[WARP * t + lane]));
            }
            s = s * shrink + gs;
            m = nm;
        }
    }
    for (int key = kb + warp; key < k1; key += warps) {
        const long long row = lo + key;
        const long long cr = ring ? row % ring : row;   // a ring layer's row p lies at cache row p % ring
        const uint16_t* krow = kc + size_t(cr) * kv_heads * dim_k;
        float dot = 0.f;
        for (int i = lane; i < dim_k; i += WARP) dot += qs[i] * __half2float(__ushort_as_half(krow[i]));
#pragma unroll
        for (int d = WARP / 2; d >= 1; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        const float nm = score > m ? score : m;
        const float shrink = expf(m - nm), add = expf(score - nm);
        s = s * shrink + add;
        const uint16_t* vrow = vc + size_t(cr) * kv_heads * dim_v;
        for (int j = 0; j < vpr; ++j) {
            acc[j] = acc[j] * shrink + add * __half2float(__ushort_as_half(vrow[WARP * j + lane]));
        }
        m = nm;
    }

    // merge the warps: the running max, the sums, and each lane's share of the value's sum
    extern __shared__ float merge[];                    // warps * (2 + dim_v)
    float* wm = merge;                                  // a warp's max
    float* ws = merge + WARP;                           // and its sum
    float* wacc = merge + 2 * WARP;                     // and its value, dim_v floats
    if (lane == 0) { wm[warp] = m; ws[warp] = s; }
    for (int j = 0; j < vpr; ++j) wacc[size_t(warp) * dim_v + WARP * j + lane] = acc[j];
    __syncthreads();

    float all_m = splits == 1 && sinks ? sinks[h] : -INFINITY;   // the sink joins the max: exp(sink - max) cannot
    for (int w = 0; w < warps; ++w) all_m = fmaxf(all_m, wm[w]);  // overflow; with slices it joins in the reduce
    if (all_m == -INFINITY) all_m = 0.f;   // a token with no keys and no sink: cannot happen, but do not NaN
    float all_s = splits == 1 && sinks ? expf(sinks[h] - all_m) : 0.f;
    for (int w = 0; w < warps; ++w) all_s += ws[w] * expf(wm[w] - all_m);

    if (splits > 1) {
        // the slice's partial: max, sum and the weighted value, undivided, the sink not yet in; the slot is
        // written by every launch of every slice, so the workspace needs no clearing between calls
        float* ps = part + (size_t(t) * n_head + h) * splits * (dim_v + 2) + size_t(blockIdx.z) * (dim_v + 2);
        if (threadIdx.x == 0) { ps[0] = all_m; ps[1] = all_s; }
        for (int i = int(threadIdx.x); i < dim_v; i += int(blockDim.x)) {
            float vsum = 0.f;
            for (int w = 0; w < warps; ++w) vsum += wacc[size_t(w) * dim_v + i] * expf(wm[w] - all_m);
            ps[2 + i] = vsum;
        }
        return;
    }

    float* o = out + (size_t(t) * n_head + h) * dim_v;
    for (int j = 0; j < vpr; ++j) {
        const int i = WARP * j + lane;
        float vsum = 0.f;
        for (int w = 0; w < warps; ++w) vsum += wacc[size_t(w) * dim_v + i] * expf(wm[w] - all_m);
        o[i] = vsum / all_s;
    }
}

// The second half of a split attend: one block per (token, head), the slices' partials merged the way the
// block merge above merges warps, the sink - weighted, of no value - joining once here.  Reads
// splits * (2 + dim_v) floats per head, writes dim_v: the whole kernel is a few microseconds even at 50 000
// keys and 8 slices, against the millisecond the reading cost.
__global__ void mimo2_attend_reduce_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head,
                                           int dim_v, int splits, const float* __restrict__ sinks) {
    const int h = blockIdx.x, t = blockIdx.y;
    const float* ps = part + (size_t(t) * n_head + h) * splits * (dim_v + 2);
    const int stride = dim_v + 2;
    float m = sinks ? sinks[h] : -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float* slice = ps + size_t(s) * stride;
        if (slice[1] != 0.f) m = fmaxf(m, slice[0]);
    }
    if (m == -INFINITY) m = 0.f;
    float sum = sinks ? expf(sinks[h] - m) : 0.f;
    for (int s = 0; s < splits; ++s) {
        const float* slice = ps + size_t(s) * stride;
        if (slice[1] != 0.f) sum += slice[1] * expf(slice[0] - m);
    }
    float* o = out + (size_t(t) * n_head + h) * dim_v;
    for (int i = int(threadIdx.x); i < dim_v; i += int(blockDim.x)) {
        float v = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float* slice = ps + size_t(s) * stride;
            if (slice[1] != 0.f) v += slice[2 + i] * expf(slice[0] - m);
        }
        // No key and no sink is a zero-weight row, not 0/0. Nonfinite
        // inputs do not get silently converted to zeros by this sentinel.
        o[i] = sum == 0.f ? 0.f : v / sum;
    }
}

// The grouped decode attend: one block per (kv head, token, key slice), the group's query heads one warp
// each.  The kernel above gives every query head its own block, so each KV row of a group crossed the
// card's wires n_head / kv_heads times - the three launch sweeps of 2026-11-08 (warps, splits, keys per
// round) all stalled at 50-110 GB/s of useful bytes through 900-1800 GB/s of moved ones, and that ratio
// is this redundancy.  Here a tile of the group's K and V rows stages through shared once and all 16
// warps read it, so each row is fetched once per (token, slice); splits keep the card as full as the
// split kernel keeps it, and the partials have the same layout, so the same reduce kernel merges them.
// The heads see keys in tile order and their queries round to halves on the way in, so the last bits
// move as they do between the two attend kernels - an opt-in launch, like the warps, splits and batch.
constexpr int kGroupHeads = 16;                    // query heads a grouped block carries (the model's ratio)
template <int TILE>
__global__ void __launch_bounds__(kGroupHeads * WARP)
mimo2_attend_grouped_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kcache,
                            const uint16_t* __restrict__ vcache, long long pos, int rows,
                            float* __restrict__ out, int dim_k, int dim_v, int n_head, int kv_heads,
                            float scale, int window, int ring, const long long* __restrict__ at,
                            const float* __restrict__ sinks, int splits, float* __restrict__ part) {
    const int g = blockIdx.x;                           // the kv head, == the group index
    const int t = blockIdx.y;
    const long long p = (at ? *at : pos) + t;
    const int per = n_head / kv_heads;                  // query heads sharing this kv head
    const long long lo = window > 0 && p >= window ? p - window + 1 : 0;
    const int n_keys = int(p - lo) + 1;
    const int C = splits > 1 ? ((n_keys + splits - 1) / splits + 63) & ~63 : n_keys;
    const int k0 = splits > 1 ? int(blockIdx.z) * C : 0;
    const int k1 = splits > 1 ? min(k0 + C, n_keys) : n_keys;

    const int lane = threadIdx.x & (WARP - 1);
    const int warp = int(threadIdx.x >> 5);
    const int kh0 = g * per;                            // the group's first query head

    __shared__ __half2 sq[kGroupHeads * kMaxDims / 2];  // the group's queries, staged once a block
    __shared__ __half2 sk[TILE * kMaxDims / 2];         // a tile of its K rows
    __shared__ __half2 sv[TILE * kMaxDims / 2];         // and of its V rows

    for (int i = int(threadIdx.x); i < per * (dim_k / 2); i += int(blockDim.x)) {
        const int hh = i / (dim_k / 2), d = i % (dim_k / 2);
        const float* src = q + (size_t(t) * n_head + kh0 + hh) * dim_k + 2 * d;
        sq[i] = __floats2half2_rn(src[0], src[1]);
    }

    const uint16_t* kc = kcache + size_t(g) * dim_k;    // + row * kv_heads * dim_k
    const uint16_t* vc = vcache + size_t(g) * dim_v;
    float m = -INFINITY, s = 0.f;
    float acc[8];
    const int vpr = dim_v / WARP;
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;

    for (int key0 = k0; key0 < k1; key0 += TILE) {
        const int nt = min(TILE, k1 - key0);
        for (int i = int(threadIdx.x); i < nt * (dim_k / 2); i += int(blockDim.x)) {
            const long long row = lo + key0 + i / (dim_k / 2);
            const long long cr = ring ? row % ring : row;
            sk[i] = *reinterpret_cast<const __half2*>(kc + size_t(cr) * kv_heads * dim_k + 2 * (i % (dim_k / 2)));
        }
        for (int i = int(threadIdx.x); i < nt * (dim_v / 2); i += int(blockDim.x)) {
            const long long row = lo + key0 + i / (dim_v / 2);
            const long long cr = ring ? row % ring : row;
            sv[i] = *reinterpret_cast<const __half2*>(vc + size_t(cr) * kv_heads * dim_v + 2 * (i % (dim_v / 2)));
        }
        __syncthreads();

        if (warp < per) {                               // one warp a head of the group; idle warps wait
            const __half2* qh = sq + warp * (dim_k / 2);
            for (int c = 0; c < nt; ++c) {
                const __half2* kr = sk + c * (dim_k / 2);
                float dot = 0.f;
                for (int i = lane; i < dim_k / 2; i += WARP) {
                    const float2 a = __half22float2(qh[i]), b = __half22float2(kr[i]);
                    dot += a.x * b.x + a.y * b.y;
                }
#pragma unroll
                for (int d = WARP / 2; d >= 1; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
                const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float nm = score > m ? score : m;
                const float shrink = expf(m - nm), add = expf(score - nm);
                s = s * shrink + add;
                const __half2* vr = sv + c * (dim_v / 2);
                for (int j = 0; j < vpr; ++j) {
                    const int i = WARP * j + lane;
                    const __half2 hv = vr[i >> 1];
                    acc[j] = acc[j] * shrink + add * (i & 1 ? __half2float(hv.y) : __half2float(hv.x));
                }
                m = nm;
            }
        }
        __syncthreads();                                // the next tile overwrites the staged rows
    }

    if (warp >= per) return;                            // the idle warps of a small group write nothing
    const int h = kh0 + warp;                           // each warp finishes its own head alone
    if (h >= n_head) return;
    if (splits > 1) {                                   // the slice's partial, sink not in - see the split kernel
        float* ps = part + (size_t(t) * n_head + h) * splits * (dim_v + 2) + size_t(blockIdx.z) * (dim_v + 2);
        if (lane == 0) { ps[0] = m; ps[1] = s; }
        for (int j = 0; j < vpr; ++j) ps[2 + WARP * j + lane] = acc[j];
        return;
    }
    float all_m = sinks ? sinks[h] : -INFINITY;         // the sink joins as one more logit, weighing no value
    all_m = fmaxf(all_m, m);
    if (all_m == -INFINITY) all_m = 0.f;
    const float all_s = s * expf(m - all_m) + (sinks ? expf(sinks[h] - all_m) : 0.f);
    float* o = out + (size_t(t) * n_head + h) * dim_v;
    for (int j = 0; j < vpr; ++j) o[WARP * j + lane] = acc[j] * expf(m - all_m) / all_s;
}

// The tile's shape (host dispatch reads these whether or not the kernel below is compiled): one block a group
// of eight heads (one kv head at the model's ratios) and eight of its tokens, keys 64 at a time.
constexpr int MMA_T = 8;                 // tokens a block carries: 8 x 8 heads = 64 rows = 4 warps x 2 tokens
constexpr int MMA_G = 8;                 // heads a block carries, sharing their kv head
constexpr int MMA_KEYS = 64;             // keys a block takes at a time
constexpr int MMA_ROWK = 192 + 8;        // a shared row of keys, padded so ldmatrix misses no bank
constexpr int MMA_ROWV = 128 + 8;        // and of values
constexpr size_t MMA_SMEM = size_t(2) * MMA_KEYS * (MMA_ROWK + MMA_ROWV) * sizeof(half);

#if STRATA_MIMO_MMA
// A batch read's attend on the tensor cores - MiMo's head of kernels.cu's attn_flash128_kernel: dim_k of 192
// (twelve k-steps a score) and dim_v of 128, both read from the model's own fp16 caches.  One block a group of
// eight heads (one kv head at the model's ratios) and eight of its tokens: the 16 query rows a warp owns are
// two tokens' eight heads, as the m16 fragment has them.  Keys come 64 at a time into shared (cp.async, two
// buffers, the next on its way while one is worked on) and leave it for no other reader: a key row fed eight
// heads' scores here the reference walked eight times over.  The scores stay in the fragments; the row max
// and sum of the softmax go on online in log2 units, the causal and window masks strike whole fragments
// outside the row's range, and the sink joins at the end as one more weight of no value.  The queries and
// the weights round to halves and the products sum floats, as Flint's and llama's do.
__global__ void __launch_bounds__(4 * WARP)
mimo2_attend_mma_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kcache,
                        const uint16_t* __restrict__ vcache, long long pos, int rows, float* __restrict__ out,
                        int n_head, int kv_heads, float scale_log2, int window, int ring,
                        const long long* __restrict__ at, const float* __restrict__ sinks) {
    constexpr int DK = 192, DV = 128, KS = DK / 16;   // twelve k-steps a score, eight n-tiles a key block
    extern __shared__ __align__(16) half flash_sm[];
    half(*ks)[MMA_KEYS][MMA_ROWK] = reinterpret_cast<half(*)[MMA_KEYS][MMA_ROWK]>(flash_sm);
    half(*vs)[MMA_KEYS][MMA_ROWV] = reinterpret_cast<half(*)[MMA_KEYS][MMA_ROWV]>(flash_sm + 2 * MMA_KEYS * MMA_ROWK);
    const int g = blockIdx.y, t0 = blockIdx.x * MMA_T, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int gid = lane / 4, tig = lane % 4, head = g * MMA_G + gid;
    const int kvh = (g * MMA_G) / (n_head / kv_heads);  // the block's heads share it: the entry checked the ratio
    const long long p0 = at ? *at : pos;                 // the launch's first token's position
    const int tok[2] = {t0 + 2 * w, t0 + 2 * w + 1};     // the thread's rows gid and gid + 8: a head of two tokens
    uint32_t qa[KS][4];   // the queries, twelve k-steps, in log2 units
    for (int k = 0; k < KS; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok[i]) * n_head + head) * DK + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = p0 + min(t0 + MMA_T, rows);
    const long long lo = window > 0 ? max(0LL, p0 + t0 - window + 1) : 0;
    const auto fetch = [&](int buf, long long k0) {
        for (int i = threadIdx.x; i < MMA_KEYS * DK / 8; i += 4 * WARP) {
            const int r = i / (DK / 8), c = 8 * (i % (DK / 8));
            const long long key = k0 + r;
            const bool whole = key >= lo && key < hi;   // the others are zeros, which no weight reads
            const size_t slot = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + kvh) * DK + c : 0;
            flash_copy(&ks[buf][r][c], reinterpret_cast<const half*>(kcache) + slot, whole);
        }
        for (int i = threadIdx.x; i < MMA_KEYS * DV / 8; i += 4 * WARP) {
            const int r = i / (DV / 8), c = 8 * (i % (DV / 8));
            const long long key = k0 + r;
            const bool whole = key >= lo && key < hi;
            const size_t slot = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + kvh) * DV + c : 0;
            flash_copy(&vs[buf][r][c], reinterpret_cast<const half*>(vcache) + slot, whole);
        }
        flash_commit();
    };
    const long long first = lo / MMA_KEYS * MMA_KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += MMA_KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last block was worked on in is free
        if (k0 + MMA_KEYS < hi) {
            fetch(buf ^ 1, k0 + MMA_KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        float s[8][4];
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < KS; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ldmatrix_x4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        for (int i = 0; i < 2; ++i) {
            const long long own = p0 + tok[i];   // the row's token attends positions (own - window, own]
            float mx = -INFINITY;
            for (int n = 0; n < 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    if (key > own || (window > 0 && key <= own - window)) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f;
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
            for (int n = 0; n < 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ldmatrix_x4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        float f = 1.0f;
        if (sinks) {   // the sink, in log2 units like the scores, as one more weight of no value
            const float sink = sinks[head] * 1.44269504f, now = fmaxf(m[i], sink);
            f = exp2f(m[i] - now);
            l[i] = l[i] * f + exp2f(sink - now);
        }
        if (tok[i] >= rows) continue;
        float* y = out + (size_t(tok[i]) * n_head + head) * DV + 2 * tig;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * f / l[i], o[n][2 * i + 1] * f / l[i]);
    }
}
#endif  // STRATA_MIMO_MMA

}  // namespace

void mimo2_rope_split(const float* src, int row, int rows, float* q, float* k, float* v, int dim_k, int dim_v,
                      int n_head, int kv_heads, int n_rot, float theta_scale, int64_t pos, void* stream,
                      const long long* at) {
    if (dim_k <= 0 || dim_v <= 0 || dim_k > kMaxDims || n_rot < 0 ||
        n_rot > dim_k || n_rot > kMaxRot || n_rot % 2 || dim_k % 4 || n_head <= 0 || kv_heads <= 0)
        throw std::invalid_argument("mimo2_rope_split: bad head dimensions");
    if (rows <= 0) return;
    const dim3 grid(n_head + 2 * kv_heads, rows);
    mimo2_rope_split_kernel<<<grid, 192, 0, (cudaStream_t) stream>>>(
        src, row, q, k, v, dim_k, dim_v, n_head, kv_heads, n_rot, theta_scale, (long long) pos, at);
    checked(cudaGetLastError(), "RoPE launch");
}

namespace {
// The shared-memory opt-in is CUDA-device state, not a process-global yes/no.
bool configure_mma(int dev) {
#if !defined(__HIPCC__) && STRATA_MIMO_MMA
    int cc = 0, bytes = 0;
    checked(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev), "compute capability");
    if (cc < 8) return false;
    checked(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "MMA shared memory limit");
    if (bytes < int(MMA_SMEM)) return false;
    checked(cudaFuncSetAttribute(mimo2_attend_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(MMA_SMEM)), "MMA shared memory configuration");
    return true;
#else
    (void)dev;
    return false;
#endif
}

// STRATA_MIMO_ATTN_NO_MMA=1: the entry never picks the tensor-core tile - the bench's own control, and the
// engine's kill switch if a card ever disagrees with the dispatch. Default off; the launch is then exactly
// the choice the checks make. Read every call, so a process can measure both ways; a getenv per attend,
// which is a pointer walk beside a kernel launch.
bool mma_off() {
    const char* e = getenv("STRATA_MIMO_ATTN_NO_MMA");
    return e && e[0] == '1';
}

// STRATA_MIMO_ATTN_WARPS=N: how many warps one block of the split kernel gets - 4 (the default, and today's
// launch to the byte) up to 32.  The kernel reads its warp count from blockDim and merges that many partial
// sums in shared memory, so what changes is only how a head's keys are shared out and how many warps are in
// flight, which is the whole question at an answer's call: a layer's 64 blocks of 4 warps put 256 warps on a
// card of 128 SMs, and each of them waits out a memory round trip with nothing beside it.  More warps add
// merge work at the end and drop none of the reads, so the answer is a measurement and not an argument; the
// keys a warp walks change with it, and with them the last bits of a sum, as they do between the two kernels.
// the command line's choice, see mimo2_attend_warps(); the environment answers in front of it when it is set
char g_warps[8] = "";

int split_warps(int n_head, int rows) {
    const char* e = getenv("STRATA_MIMO_ATTN_WARPS");
    if (!e && g_warps[0]) e = g_warps;
    if (!e) return 4;
    // "auto" keeps the launch at the warp count this kernel's own sweep saturates at - about 4096 warps for
    // the card, and a call of `rows` tokens has n_head * rows blocks: 32 warps for one token, 16 from three
    // tokens on, 8 from five, 4 from nine.  Past that the blocks only queue for the SMs: at 50 000 keys a
    // call of 3 rows took 4.79 ms at 16 warps and 4.94 at 32, and a call of 16 took its best 19.76 at 4.
    if (!strcmp(e, "auto")) {
        int w = 4096 / (n_head * std::max(1, rows));
        for (; w > 32; w >>= 1);
        for (; w > 4 && (w & (w - 1)); w &= w - 1);   // down to a power of two, warps split by two
        return w < 4 ? 4 : w;
    }
    const int n = atoi(e);
    return n < 4 || n > 32 || (n & (n - 1)) != 0 ? 4 : n;
}

// STRATA_MIMO_ATTN_SPLITK=N: how many block groups one call splits a head's keys over.  1 (unset) is every
// build before this one: grid (n_head, rows) and the answer written straight out.  A decoded token of
// 64 heads gave the card 64 blocks and no more - half its SMs idle at 50 000 keys - so "auto" keeps the
// launch near the ~4096 warps the warp sweep measured as the card's fill: splits = 4096 / (n_head * rows *
// warps), 2 for a single row at 32 warps, 1 where the blocks already fill the card.  The bench sweeps the
// number directly; whatever it measures is what auto becomes.
int split_k(int n_head, int rows, int warps) {
    const char* e = getenv("STRATA_MIMO_ATTN_SPLITK");
    if (!e || !e[0]) return 1;
    if (!strcmp(e, "auto")) {
        int s = 4096 / (n_head * std::max(1, rows) * warps);
        for (; s > 8; s >>= 1);
        return s < 1 ? 1 : s;
    }
    const int n = atoi(e);
    return n == 2 || n == 4 || n == 8 || n == 16 ? n : 1;
}

// STRATA_MIMO_ATTN_BATCH=N: keys one warp takes per round of its inner loop, 1 (unset) the loop of every
// earlier build.  The per-key chain is one dependent memory round trip - K, dot, shuffles, V - and 32
// warps a block do not cover it together; N keys a round put N chains in flight side by side.  Whether
// the round trips were the wall is a measurement, the bench's rows-times-batch sweep, not an argument.
int split_batch() {
    const char* e = getenv("STRATA_MIMO_ATTN_BATCH");
    if (!e || !e[0]) return 1;
    const int n = atoi(e);
    return n == 2 || n == 4 || n == 8 ? n : 1;
}

// STRATA_MIMO_ATTN_GROUP=N: the grouped kernel, whose tile is N keys (N=1 means the default 8; unset
// never groups).  One block per (kv head, token, slice) with the group's query heads as its warps, so a
// KV row crosses the wires once per token instead of once per head - see the kernel's header.  Where the
// model's head ratio is not the 16 the shared tile is sized for, the entry keeps the split kernel.
int split_group() {
    const char* e = getenv("STRATA_MIMO_ATTN_GROUP");
    if (!e || !e[0]) return 0;
    const int n = atoi(e);
    return n == 4 || n == 8 || n == 16 ? n : n == 1 ? 8 : 0;
}

}  // namespace

Mimo2Attention::Mimo2Attention(void* stream) : stream_(stream) {
    checked(cudaGetDevice(&device_), "query CUDA device");
    // A user disabling MMA must be able to start even if that optional
    // kernel's shared-memory configuration is unsupported on their card.
    mma_ready_ = !mma_off() && configure_mma(device_);
    const char* trace = std::getenv("STRATA_MIMO_ATTN_TRACE");
    if (trace && trace[0] == '1') {
        cudaEvent_t start = nullptr, end = nullptr;
        checked(cudaEventCreate(&start), "create trace start");
        try {
            checked(cudaEventCreate(&end), "create trace end");
        } catch (...) {
            cudaEventDestroy(start);
            throw;
        }
        trace_start_ = start;
        trace_end_ = end;
    }
}

Mimo2Attention::~Mimo2Attention() {
    // Engine::~Engine has already waited for this stream and destroyed the
    // graphs/templates holding all generations' addresses.
    int old = -1;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (old != device_ && cudaSetDevice(device_) != cudaSuccess) return;
    partials_.release([](float* p) { (void)cudaFree(p); });
    if (trace_start_) cudaEventDestroy((cudaEvent_t)trace_start_);
    if (trace_end_) cudaEventDestroy((cudaEvent_t)trace_end_);
    if (old != device_) cudaSetDevice(old);
}

void mimo2_attend_warps(const char* setting) {
    if (!setting || !*setting) {
        g_warps[0] = 0;
        return;
    }
    size_t n = 0;
    while (setting[n] && n + 1 < sizeof g_warps) {
        g_warps[n] = setting[n];
        ++n;
    }
    g_warps[n] = 0;
}

void Mimo2Attention::attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                            float* out, int dim_k, int dim_v, int n_head, int kv_heads, float scale,
                            int window, int ring, const long long* at, int room, const float* sinks) {
    if (dim_k <= 0 || dim_v <= 0 || dim_k % WARP || dim_v % WARP || dim_v > 8 * WARP || dim_k > kMaxDims)
        throw std::invalid_argument("mimo2_attend: a head's values must split over a warp");
    if (n_head <= 0 || kv_heads <= 0 || n_head % kv_heads) throw std::invalid_argument("mimo2_attend: the heads do not divide");
    // one block per query head and token: a position on the card changes where the rows read, not how many
    // there are - and a room over 65535 (gridDim.y's ceiling) would refuse the launch outright
    (void) room;
    if (rows < 1) return;
    // The explicit stream is immutable. The check also covers device changes
    // on a shared caller thread, including the default stream's null handle.
    int current = -1;
    checked(cudaGetDevice(&current), "query CUDA device");
    if (current != device_) throw Mimo2AttentionError("mimo2 attention: wrong CUDA device for the workspace");
    const auto st = (cudaStream_t)stream_;
    const auto is_capturing = [&] {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (st) checked(cudaStreamIsCapturing(st, &status), "query graph capture");
        if (status == cudaStreamCaptureStatusInvalidated)
            throw Mimo2AttentionError("mimo2 attention: stream capture has been invalidated");
        return status != cudaStreamCaptureStatusNone;
    };
    const bool mma = rows >= kMmaRows && dim_k == 192 && dim_v == 128 && n_head % MMA_G == 0 &&
                     (n_head / kv_heads) % MMA_G == 0 && !mma_off() && mma_ready_;
    // An event synchronization would invalidate a captured stream; the graph
    // is not a timing sample anyway. All event errors in eager runs are fatal.
    const bool traced = trace_start_ && !is_capturing();
    if (traced) checked(cudaEventRecord((cudaEvent_t)trace_start_, st), "record trace start");
#if !defined(__HIPCC__) && STRATA_MIMO_MMA
    if (mma) {
        const dim3 grid((rows + MMA_T - 1) / MMA_T, n_head / MMA_G);
        mimo2_attend_mma_kernel<<<grid, 4 * WARP, MMA_SMEM, st>>>(
            q, kcache, vcache, (long long) pos, rows, out, n_head, kv_heads, scale * 1.44269504f, window,
            ring, at, sinks);
        checked(cudaGetLastError(), "MMA launch");
    } else
#endif
    {
        int warps = split_warps(n_head, rows);
        const int batch = split_batch();
        // a batched warp holds the group's dots and scores, and past 512 threads a block of it does not
        // fit the card's registers - the launch simply refuses.  Batch trades warps for in-flight keys;
        // capping to 16 warps is the trade, and the bench's warps-times-batch cells say whether it pays.
        if (batch > 1 && warps > 16) warps = 16;
        // one line per warp count, so a run's log says the launch changed without a print per attend: the
        // default 4 never prints, and a run that set the variable but met no split launch prints nothing either
        if (warps != 4 && (told_warps_ & (1u << (warps / 4))) == 0) {
            told_warps_ |= 1u << (warps / 4);
            const char* from = getenv("STRATA_MIMO_ATTN_WARPS");
            std::fprintf(stderr, "strata-poly: mimo2-attend: split kernel at %d warps a block, %d blocks a"
                                 " token (%s=%s)\n", warps, n_head, from ? "STRATA_MIMO_ATTN_WARPS" :
                                 "--decode-attn-warps", from ? from : g_warps);
        }
        const size_t merge_bytes = size_t(2 * WARP + warps * dim_v) * sizeof(float);
        int splits = split_k(n_head, rows, warps);
        if (splits > 1 && size_t(n_head) * rows >= 4096) splits = 1;   // the card is full already
        float* part = nullptr;
        if (splits > 1) {
            const size_t need = size_t(rows) * n_head * splits * (dim_v + 2);
            const bool capturing = is_capturing();
            part = partials_.get(need, capturing, [](size_t count) -> float* {
                float* next = nullptr;
                const cudaError_t e = cudaMalloc(&next, count * sizeof(float));
                if (e == cudaErrorMemoryAllocation) {
                    // Safe, explicit fallback: this was a workspace
                    // allocation, not a kernel launch that might have run.
                    (void)cudaGetLastError();
                    return nullptr;
                }
                checked(e, "allocate Split-K workspace");
                return next;
            });
            if (!part) {
                splits = 1;
                bool& told = capturing ? told_cold_ : told_oom_;
                if (!told) {
                    told = true;
                    std::fprintf(stderr, "strata-poly: mimo2-attend: Split-K workspace %s; using one slice\n",
                                 capturing ? "was not ready before graph capture" : "could not grow (out of VRAM)");
                }
            }
            if (splits > 1 && !told_k_) {
                told_k_ = true;
                std::fprintf(stderr, "strata-poly: mimo2-attend: split kernel walks a head's keys in %d"
                                     " block groups, merged after (STRATA_MIMO_ATTN_SPLITK=%s)\n",
                             splits, getenv("STRATA_MIMO_ATTN_SPLITK"));
            }
        }
        const dim3 grid(n_head, rows, splits);
        if (batch > 1 && !told_b_) {
            told_b_ = true;
            std::fprintf(stderr, "strata-poly: mimo2-attend: split kernel takes %d keys a warp's round"
                                 " (STRATA_MIMO_ATTN_BATCH=%s)\n", batch, getenv("STRATA_MIMO_ATTN_BATCH"));
        }
        const int tile = split_group();
        if (tile && n_head / kv_heads <= kGroupHeads && dim_k <= kMaxDims && dim_v <= kMaxDims &&
            dim_v % WARP == 0 && dim_k % 2 == 0) {
            // the grouped launch: the group's heads share every staged KV row, so the same keys cross the
            // wires once per token instead of once per head.  Same partial layout, same reduce kernel.
            if (!told_g_) {
                told_g_ = true;
                std::fprintf(stderr, "strata-poly: mimo2-attend: grouped kernel, %d heads a block, %d keys"
                                     " a shared tile (STRATA_MIMO_ATTN_GROUP=%s)\n", n_head / kv_heads, tile,
                             getenv("STRATA_MIMO_ATTN_GROUP"));
            }
            const dim3 ggrid(kv_heads, rows, splits);
            const auto gr = [&](auto kern) {
                kern<<<ggrid, kGroupHeads * WARP, 0, st>>>(
                    q, kcache, vcache, (long long) pos, rows, out, dim_k, dim_v, n_head, kv_heads, scale,
                    window, ring, at, sinks, splits, part);
            };
            switch (tile) {
                case 4:  gr(mimo2_attend_grouped_kernel<4>);  break;
                case 16: gr(mimo2_attend_grouped_kernel<16>); break;
                default: gr(mimo2_attend_grouped_kernel<8>);
            }
        } else {
            const auto go = [&](auto kern) {
                kern<<<grid, warps * WARP, merge_bytes, st>>>(
                    q, kcache, vcache, (long long) pos, rows, out, dim_k, dim_v, n_head, kv_heads, scale,
                    window, ring, at, sinks, splits, part);
            };
            switch (batch) {                              // compiled per BATCH: see the kernel's header
                case 8:  go(mimo2_attend_split_kernel<8>);  break;
                case 4:  go(mimo2_attend_split_kernel<4>);  break;
                case 2:  go(mimo2_attend_split_kernel<2>);  break;
                default: go(mimo2_attend_split_kernel<1>);
            }
        }
        // A failed first launch must not submit the reduction, which would
        // otherwise consume stale partials and could override the status.
        checked(cudaGetLastError(), tile ? "split/group launch" : "split launch");
        if (splits > 1) {
            mimo2_attend_reduce_kernel<<<dim3(n_head, rows), 128, 0, st>>>(part, out, n_head, dim_v, splits,
                                                                           sinks);
            checked(cudaGetLastError(), "Split-K reduce launch");
        }
    }
    if (traced) {
        checked(cudaEventRecord((cudaEvent_t)trace_end_, st), "record trace end");
        checked(cudaEventSynchronize((cudaEvent_t)trace_end_), "wait for attention");
        float ms = 0.f;
        checked(cudaEventElapsedTime(&ms, (cudaEvent_t)trace_start_, (cudaEvent_t)trace_end_), "read trace time");
        std::fprintf(stderr, "mimo2-attend: kernel=%s rows=%d %s pos=%lld %.2f ms\n",
                     mma ? "tiled_mma" : "split", rows, window > 0 ? "swa" : "global",
                     at ? (long long) -1 : (long long) pos, double(ms));
    }
}

}  // namespace strata::poly
