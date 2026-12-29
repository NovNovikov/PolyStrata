// src/poly/mimo2_attn.hpp - the attention kernels MiMo needs and kernels::attend() cannot give it.
//
// MiMo-V2.6-Flash ("mimo2") reads heads of 192 key values and writes heads of 128 value values, and its queries,
// keys and values come out of one fused projection.  kernels::attend() indexes both caches with one dimension and
// head_norm_rope() norms what it turns, so neither fits: these kernels do the same jobs with separate key and
// value widths, no norm, and a learned sink per query head in the softmax's sum.
//
// The math follows llama.cpp's mimo2 graph (src/models/mimo2.cpp): a token at position p attends the rows
// 0..p of a global layer or the last `window` of a window layer (a key is hidden when p - key_pos >= window),
// the scores are q.k / sqrt(dim_k), and a window layer's softmax carries its head's sink logit - the sink weighs
// no value, it only takes weight from the rows.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "mimo2_attn_workspace.hpp"

namespace strata::poly {

/// Submission/capture failed. No later projection may consume this result,
/// and a serving worker must not resume a potentially partially written state.
class Mimo2AttentionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// One launch over a call's fused-qkv rows: every token's row of `row` floats splits into its q (n_head heads
/// of dim_k), its k (kv_heads heads of dim_k) and its v (kv_heads heads of dim_v); q and k leave with ggml's
/// rotary embedding on their first n_rot values in the NeoX pairing (value i with value i + n_rot / 2, pair i
/// turning by position * theta_scale^i), v leaves as it came - no norm anywhere.  src: rows * row floats;
/// q: rows * n_head * dim_k; k and v: rows * kv_heads * dim_k and rows * kv_heads * dim_v.  The first token's
/// position is `pos`, or what the card holds at `at` when a recorded launch replays.
void mimo2_rope_split(const float* src, int row, int rows, float* q, float* k, float* v, int dim_k, int dim_v,
                      int n_head, int kv_heads, int n_rot, float theta_scale, int64_t pos, void* stream,
                      const long long* at = nullptr);

/// One engine/stream/device's attention resources. Construct outside graph
/// capture; wait for its stream and retire its graphs before destruction.
class Mimo2Attention {
public:
    explicit Mimo2Attention(void* stream);
    ~Mimo2Attention();
    Mimo2Attention(const Mimo2Attention&) = delete;
    Mimo2Attention& operator=(const Mimo2Attention&) = delete;

    /// Causal attention over the two caches, with the position read from
    /// `at` when replayed. A key row p lives at p % ring for a ring cache.
    /// q: n_head * dim_k floats per token. kcache/vcache: kv_heads times
    /// dim_k/dim_v halves per row. out: n_head * dim_v floats per token.
    /// The optional sinks weigh no value, one float per query head.
    void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                float* out, int dim_k, int dim_v, int n_head, int kv_heads, float scale,
                int window = 0, int ring = 0, const long long* at = nullptr, int room = 0,
                const float* sinks = nullptr);

private:
    Mimo2Partials partials_;
    void* stream_ = nullptr;
    void* trace_start_ = nullptr;
    void* trace_end_ = nullptr;
    int device_ = -1;
    bool mma_ready_ = false, told_cold_ = false, told_oom_ = false;
    bool told_k_ = false, told_b_ = false, told_g_ = false;
    unsigned told_warps_ = 0;
};

/// How many warps a block of the decode attend gets: "" for the kernel's own four, "auto" for the count that
/// fills the card (about 4096 warps divided by the call's blocks), or 4, 8, 16, 32.  Set once from the command
/// line, before any thread launches; STRATA_MIMO_ATTN_WARPS, when the environment carries it, answers instead,
/// so a run can measure both ways without a rebuild.  Anything unrecognised leaves the four in place.
void mimo2_attend_warps(const char* setting);

}  // namespace strata::poly
