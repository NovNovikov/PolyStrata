// src/poly/mimo2.hpp - Xiaomi's MiMo-V2.6-Flash (llama.cpp architecture "mimo2"): MOPD and RL, 309B-A15B.
//
// One residual stream.  Every layer's attention reads one fused projection: 64 query heads of 192 key values
// over 4 (global layers) or 8 (window layers) key heads, whose keys are 192 values and values 128 - the two
// sides a shared attend() cannot index, hence mimo2_attn.hpp's kernels.  All layers turn q and k by the
// position on 64 of their 192 values, by a base of 1e7 on the global layers and 1e4 on the window ones; the
// window layers (39 of 48) attend the last 128 tokens from a ring and add a learned sink logit a head to their
// softmaxes.  The attention's output joins the residual times the model's value_scale.  The first layer's FFN
// is dense, the others' routed experts: 256 of 2048 wide, gates and ups Q2_K, downs MXFP4, picked by a sigmoid
// plus a bias and weighed by the bare sigmoids made to sum to one; no shared expert.
//
// The reference for the math is llama.cpp's mimo2 graph (src/models/mimo2.cpp).
#pragma once

#include "engine.hpp"
#include "mimo2_dflash_state.hpp"

namespace strata::poly {

class Mimo2 final : public Engine {
public:
    ~Mimo2() override;
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    bool supports_compact_scratch() const override { return true; }   // mimo_scratch(): the rows ride the experts'
    bool supports_compact_graphs() const override { return true; }    // CUDA only; the dense layer rides as its head
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    bool draft_uses_residual() const override { return true; }
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool sees() const override { return true; }   // strata-vision's rows stand where the template's image pads are
    void load_drafter() override;
    void load_mimo_dflash() override;
    void alloc_mimo_dflash() override;
    bool start_dflash_read(int64_t pos, int n, const Mark* marks, int count) override;
    void finish_dflash_read() noexcept override;
    void start_dflash_call(int64_t pos, int n) override;
    void tap_dflash(int il, int64_t pos, int n) override;
    void commit_dflash(int64_t pos, int n) override;
    void save_dflash(int64_t pos, uint8_t* dst) override;
    void reset_dflash() override;
    int32_t propose_dflash(int32_t token, int i, float* prob) override;
    int draft_layers() const override { return n_draft_; }
    bool draft_file_needs_router() const override { return false; }   // the MTP block's layer is dense
    void block_rows(int64_t pos, int n, const int32_t* tokens, const float* previous) override;
    void block_attend(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        bool swa = false;    ///< attends a sliding window; its caches are rings
        int n_kv = 0;        ///< the layer's key heads: 4 on a global layer, 8 on a window one
        int qkv_rows = 0;    ///< the fused projection's output rows: q, k and v of this layer's heads
        Dev wqkv, wo, sinks;
        uint16_t* keys = nullptr;   ///< rows of n_kv * dim_k, fp16: max_context of them, or ring_ in a window layer
        uint16_t* vals = nullptr;   ///< rows of n_kv * dim_v
        Dev ffn_gate, ffn_up, ffn_down;   ///< a dense layer's FFN
        std::vector<float> probs_b;       ///< the bias the routed experts' pick adds to the sigmoids
        Dev probs_b_dev;
        Dev nextn_proj, nextn_enorm, nextn_hnorm;   ///< a chain block's own joining parts; the first block shares
        Dev out_norm;                               ///<   the engine's d_proj_, d_enorm_, d_hnorm_ and d_head_
    };

    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void block_qkv(Block& B, int64_t pos, int n);
    void block_attend_to(Block& B, int64_t pos, int n);
    void block_input(int32_t token, int64_t row, const float* h, int il);
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    void dense_ffn(Block& B, int il, int n);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<uint8_t> swa_;    ///< per layer, from the GGUF's sliding_window_pattern
    std::vector<int> kv_;         ///< per layer, from its head_count_kv

    int n_head_ = 0, dim_k_ = 0, dim_v_ = 0, n_rot_ = 0, n_kv_max_ = 0, qkv_wide_ = 0;
    float theta_global_ = 0;   ///< a global layer's rotary pair turns by position * theta_global_^pair
    float theta_swa_ = 0;      ///< and a window layer's by its own base
    float value_scale_ = 1.f;  ///< the attention's output joins the residual times this
    bool w_norm_ = true;       ///< the picked experts' weights are made to sum to one
    float w_scale_ = 0;        ///< and then scaled by this, when it is not 0
    int window_ = 0;           ///< the tokens a window layer attends, the token itself among them
    int n_draft_ = 1;          ///< the nextn blocks the MTP file chains: guesses take them in their order
    int ring_ = 0;             ///< rows of a window layer's caches: the window and a call's tokens
    int keep_ = 0;             ///< rows of a window layer a sequence's state keeps

    struct FlashBlock {
        Dev norm, q, k, v, qnorm, knorm, sinks, out, fnorm, gate, up, down;
        uint16_t *keys = nullptr, *values = nullptr;
    };
    void validate_dflash();
    void inspect_dflash(bool preflight);
    void dflash_copy_state(int64_t end, uint8_t* dst, const uint8_t* src);
    void restore_kv(void* dst, const void* src, size_t bytes, const char* what);
    void dflash_store(const float* rows, uint16_t* cache, int64_t pos, int n);
    void dflash_inject(const float* features, int64_t pos, int n);
    bool dflash_borrow_target_ = false;
    std::array<float, mimo_dflash::kHidden> dflash_mask_embedding_{};
    int dflash_context_ = 0, dflash_mask_ = -1;
    float dflash_eps_ = 1.e-6f, dflash_rope_ = 0, dflash_value_scale_ = 0;
    Dev dflash_fc_, dflash_enc_norm_, dflash_out_norm_, dflash_head_;
    std::array<FlashBlock, mimo_dflash::kLayers> dflash_blocks_;
    const uint8_t* dflash_embeddings_ = nullptr;
    size_t dflash_embedding_row_ = 0;
    uint32_t dflash_embedding_type_ = 0;
    mimo_dflash::Capture dflash_capture_;
    mimo_dflash::Coverage dflash_coverage_;
    std::unique_ptr<float[]> dflash_host_;
    float *dflash_taps_ = nullptr, *dflash_work_ = nullptr, *dflash_feat_ = nullptr,
          *dflash_in_ = nullptr, *dflash_norm_ = nullptr, *dflash_q_ = nullptr, *dflash_q1_ = nullptr,
          *dflash_k_ = nullptr, *dflash_k1_ = nullptr, *dflash_v_ = nullptr,
          *dflash_gate_ = nullptr, *dflash_up_ = nullptr, *dflash_act_ = nullptr,
          *dflash_score_ = nullptr, *dflash_logits_ = nullptr, *dflash_tokens_ = nullptr;
    Likeliest* dflash_offers_ = nullptr;
    int dflash_offer_n_ = 0;
    int64_t dflash_offer_pos_ = -1;

    // device scratch
    float *qkv_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
};

}  // namespace strata::poly
