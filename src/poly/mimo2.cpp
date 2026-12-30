// src/poly/mimo2.cpp - the layers of MiMo-V2.6-Flash.  The reference for the math is llama.cpp's mimo2 graph
// (src/models/mimo2.cpp), and the geometry this file checks is the MOPD/RL Q2_K GGUF's own metadata.
#include "mimo2.hpp"
#include "mimo2_dflash_vocab.hpp"
#include "mimo2_attn.hpp"
#include "mimo2_scratch.hpp"

#include "runtime.hpp"
#include "resident_memory.hpp"
#include "strata/core/conversation_memory.hpp"
#include <ggml.h>
#include <new>
#include <set>
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#ifdef STRATA_GPU_PHASE_PROBE
#include "gpu_phase_probe.hpp"
#endif

namespace strata::poly {
namespace {

void df_check(cudaError_t code, const char* what);

constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum

int64_t of_layer(const MetaValue& v, int il) {
    if (v.type != MetaType::ARRAY) return (int64_t) v.u;
    if ((size_t) il >= v.items.size()) throw std::runtime_error("a per-layer value of the GGUF ends before its layers");
    return (int64_t) v.items[(size_t) il].u;
}

}  // namespace

void Mimo2::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
}

void Mimo2::load_geometry() {
    load_shape();
    if (!opt_.mimo_dflash.empty()) {
        validate_dflash();
        inspect_dflash(true);
    }
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };

    n_head_ = shape_i("attention.head_count");
    dim_k_ = shape_i("attention.key_length");
    dim_v_ = shape_i("attention.value_length");
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    if (!(dim_k_ > 0 && dim_v_ > 0 && dim_k_ % 32 == 0 && dim_v_ % 32 == 0 && dim_k_ <= 256 && dim_v_ <= 256))
        throw std::runtime_error("unsupported model: MiMo's key and value widths must be multiples of 32 of at most "
                                 "256: this model gives " + std::to_string(dim_k_) + " and " + std::to_string(dim_v_));
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : dim_k_;
    need(n_rot_ % 2 == 0 && n_rot_ <= dim_k_, "bad rope.dimension_count");

    const MetaValue& pattern = must("attention.sliding_window_pattern");
    const MetaValue& heads_kv = must("attention.head_count_kv");
    swa_.assign((size_t) n_layer_, 0);
    kv_.assign((size_t) n_layer_, 0);
    n_kv_max_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        swa_[(size_t) il] = of_layer(pattern, il) != 0 ? 1 : 0;
        const int h = (int) of_layer(heads_kv, il);
        need(h > 0 && n_head_ % h == 0, "a layer's key heads do not divide its query heads");
        kv_[(size_t) il] = h;
        n_kv_max_ = std::max(n_kv_max_, h);
    }
    // The enabled draft blocks use the geometry of the file that owns them. load_shape() can
    // select one embedded block, but a chain is supported only from a separate draft file.
    if (!block_ && opt_.draft && opt_.window != 1 && opt_.draft_model.empty() && opt_.mimo_dflash.empty()) {
        const MetaValue* embedded = find("nextn_predict_layers");
        if (embedded && embedded->u > 1)
            std::fprintf(stderr, "strata-poly: MiMo's %llu embedded MTP layers are not active; "
                                 "pass a matching separate --draft-model to enable MTP\n",
                         (unsigned long long) embedded->u);
    }
    n_draft_ = 1;
    if (block_) {
        const MetaValue* bp = meta_in(*block_, "attention.sliding_window_pattern");
        const MetaValue* bh = meta_in(*block_, "attention.head_count_kv");
        need(bp && bh && (block_ == gg_.get() || (bp->type == MetaType::ARRAY && bh->type == MetaType::ARRAY)),
             "the draft model gives no per-layer window pattern or key heads");
        const MetaValue* nn = meta_in(*block_, "nextn_predict_layers");
        const MetaValue* bc = meta_in(*block_, "block_count");
        if (nn && nn->u >= 1) n_draft_ = (int) nn->u;
        else if (bc && bc->u > n_layer_) n_draft_ = (int) (bc->u - n_layer_);
        n_draft_ = std::max(1, std::min(n_draft_, 4));   // of_layer() refuses a block its file's arrays end before
        for (int d = 0; d < n_draft_; ++d) {
            swa_.push_back(of_layer(*bp, n_layer_ + d) != 0 ? 1 : 0);
            const int h = (int) of_layer(*bh, n_layer_ + d);
            need(h > 0 && n_head_ % h == 0, "the draft layer's key heads do not divide its query heads");
            kv_.push_back(h);
            n_kv_max_ = std::max(n_kv_max_, h);
        }
    }
    qkv_wide_ = dim_k_ * (n_head_ + n_kv_max_) + dim_v_ * n_kv_max_;

    window_ = shape_i("attention.sliding_window");
    need(window_ > 0, "bad attention.sliding_window");
    const MetaValue* vs = find("attention.value_scale");
    value_scale_ = vs ? (float) vs->num() : 1.f;
    need(value_scale_ > 0.f && std::isfinite(value_scale_), "bad attention.value_scale");

    theta_global_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);
    const MetaValue* base_swa = find("rope.freq_base_swa");
    theta_swa_ = base_swa ? std::pow((float) base_swa->num(), -2.f / (float) n_rot_) : theta_global_;

    need(shape_i("expert_gating_func") == 2, "the expert gate is not a sigmoid");
    const MetaValue* scale = find("expert_weights_scale");
    w_scale_ = scale ? (float) scale->num() : 0.f;
    n_ff_ = shape_i("feed_forward_length");   // the dense first layer's FFN
    need(n_ff_ > 0, "bad feed_forward_length");

    // this architecture puts no limit on a SwiGLU's inputs (the draft chain's blocks have FFNs too)
    clamp_exp_.assign((size_t) n_layer_ + n_draft_, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void Mimo2::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    B.swa = swa_[(size_t) il] != 0;
    B.n_kv = kv_[(size_t) il];
    B.qkv_rows = dim_k_ * (n_head_ + B.n_kv) + dim_v_ * B.n_kv;
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    L.fixed = true;   // the attention's launches read the position on the card when they are recorded

    const TensorInfo* qkv = tensor(il, "attn_qkv.weight");
    if (!qkv || qkv->shape.size() != 2 || (int64_t) qkv->shape[0] != n_embd_ ||
        (int64_t) qkv->shape[1] != B.qkv_rows)
        throw std::runtime_error(blk(il, "attn_qkv.weight") + " is " + (qkv ? shape_of(*qkv) : std::string("missing")) +
                                 ", expected [" + std::to_string(n_embd_) + ", " + std::to_string(B.qkv_rows) + "]");
    B.wqkv = mat("attn_qkv.weight", n_embd_, B.qkv_rows);
    B.wo = mat("attn_output.weight", (int64_t) n_head_ * dim_v_, n_embd_);
    if (B.swa) {
        const TensorInfo* s = tensor(il, "attn_sinks.weight");
        if (!s || s->type != kTypeF32 || (int64_t) s->elements() != n_head_)
            throw std::runtime_error(blk(il, "attn_sinks.weight") + " is " +
                                     (s ? shape_of(*s) : std::string("missing")) + ", expected F32 [" +
                                     std::to_string(n_head_) + "] on a window layer");
        B.sinks = f32("attn_sinks.weight", n_head_);
    } else if (tensor(il, "attn_sinks.weight"))
        throw std::runtime_error(blk(il, "attn_sinks.weight") + ": a sink on a layer that attends the whole "
                                 "conversation, which the mimo2 reference does not read");

    if (!tensor(il, "ffn_gate_exps.weight") || il >= n_layer_) {   // the reference reads the dense FFN where
        // there are no experts - and every block that guesses ahead must be such a dense layer, which is what
        // draft_step() runs; a block with routed experts is not one this draft path runs.
        if (il >= n_layer_ && !tensor(il, "ffn_gate.weight"))
            throw std::runtime_error("the block that guesses ahead is not a dense mimo2 layer: no " +
                                     blk(il, "ffn_gate.weight") + "; --no-draft loads the model without it");
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il, false);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    const TensorInfo* b = tensor(il, "exp_probs_b.bias");
    if (!b || b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
        throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + (b ? shape_of(*b) : std::string("missing")) +
                                 ", expected F32 [" + std::to_string(n_expert_) + "]");
    home(*b).payload(*b);
    PA_MEMCPY(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
}

int Mimo2::widest() const {
    const int own = n_head_ * std::max(dim_k_, dim_v_);
    return opt_.mimo_dflash.empty() ? own : std::max(own, mimo_dflash::kFeatures);
}

// The caches: a global layer keeps a row a position, a window layer a ring of the rows a call can read.  The
// two sides differ in width - dim_k values a key head, dim_v a value head - so they are sized apart.
void Mimo2::alloc_caches() {
    if (!mimo_attention_) mimo_attention_ = std::make_unique<Mimo2Attention>(st_);
    ring_ = std::min(opt_.max_context, window_ + rows_);
    keep_ = std::min(window_, ring_);
    size_t rings = 0;   // a window layer's rows are a ring, whatever the sequence's length
    for (int il = 0; il < (int) blocks_.size(); ++il)
        if (runs(il) && blocks_[(size_t) il].swa)
            rings += (size_t) ring_ * blocks_[(size_t) il].n_kv * (dim_k_ + dim_v_);
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    // zeroed when the pool is newly allocated, never when take_bound() hands a sequence its buffers again
    // (again_ counts them out): a rebound sequence's rings hold its window rows, and wiping them would wipe
    // its conversation.  Fresh memory is what must not stand as the card left it: a guess chain reads the
    // ring places of its own forward positions - block 50 answers at pos_+2 and its window spans the place
    // of pos_+1, which only a neighbouring step's chain writes - and on a sequence's first draft turn such
    // a place was never written at all.  Zero makes it a number: an all-zeros key scores flat under any
    // query, the softmax spends its weight on a value of zeros, and two runs of one conversation answer
    // the same.  In a stream of accepted guesses the neighbouring chain fills every such place, as the
    // trained graph's per-position chain does; a resume's load_card_rows overwrites the saved ones.
    if (kv && again_ == SIZE_MAX) zero_vram(kv, rings * sizeof(uint16_t));
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa) {
            B.keys = kv;
            kv += (size_t) ring_ * B.n_kv * dim_k_;
            B.vals = kv;
            kv += (size_t) ring_ * B.n_kv * dim_v_;
        } else {
            B.keys = (uint16_t*) kv_alloc((size_t) B.n_kv * dim_k_ * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc((size_t) B.n_kv * dim_v_ * sizeof(uint16_t), 1);
        }
    }
}

// Per-token buffers hold rows_ tokens, row after row.
void Mimo2::assign_scratch() {
    const size_t n = (size_t) rows_;
    if (opt_.compact_scratch) {
        // All the phases run on st_ in attn()'s order; see mimo_scratch()'s header for who reads what
        // after whom. The batched MoE works in the gu/hx/dx rows at moe_scratch_at_, which these rows
        // ride, and nothing here outlives them. This also works without MMQ: moe_scratch_at_ is then
        // the end of the shared scratch.
        const auto s = mimo_scratch(moe_scratch_at_, scratch_at_, n, qkv_wide_, (size_t) n_head_ * dim_k_,
                                    (size_t) n_kv_max_ * dim_k_, (size_t) n_kv_max_ * dim_v_,
                                    (size_t) n_head_ * dim_v_);
        const auto use = [&](ScratchSpan p, const char* name) {
            scratch_at_ = p.at;
            return fbuf(p.count, name);
        };
        qkv_ = use(s.qkv, "qkv_ (fused projection, then the attention's scores)");
        q_ = use(s.q, "q_ (the queries)");
        k_ = use(s.k, "k_ (the keys before the cache)");
        v_ = use(s.v, "v_ (the values before the cache)");
        att_ = use(s.att, "att_ (the attention output, over the qkv_ rows)");
        scratch_at_ = s.end;
        return;
    }
    qkv_ = fbuf(n * qkv_wide_);
    q_ = fbuf(n * n_head_ * dim_k_);
    k_ = fbuf(n * n_kv_max_ * dim_k_);
    v_ = fbuf(n * n_kv_max_ * dim_v_);
    att_ = fbuf(n * n_head_ * dim_v_);
}

// A sequence's rows are the global layers'; a window layer's are part of its state (save_layer()).
size_t Mimo2::card_row_bytes() const {
    size_t bytes = 0;
    for (const Block& B : blocks_)
        if (B.keys && !B.swa) bytes += (size_t) B.n_kv * (dim_k_ + dim_v_) * sizeof(uint16_t);
    return bytes;
}

void Mimo2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    for (const Block& B : blocks_) {
        if (!B.keys || B.swa || n == 0) continue;
        const size_t kbytes = (size_t) n * B.n_kv * dim_k_ * sizeof(uint16_t);
        const size_t vbytes = (size_t) n * B.n_kv * dim_v_ * sizeof(uint16_t);
        ck(cudaMemcpy(dst, (const uint8_t*) B.keys + (size_t) first * B.n_kv * dim_k_ * sizeof(uint16_t), kbytes,
                      cudaMemcpyDeviceToHost),
           "save rows");
        dst += kbytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.vals + (size_t) first * B.n_kv * dim_v_ * sizeof(uint16_t), vbytes,
                      cudaMemcpyDeviceToHost),
           "save rows");
        dst += vbytes;
    }
}

void Mimo2::restore_kv(void* dst, const void* src, size_t bytes, const char* what) {
    if (opt_.mimo_dflash.empty()) {
        ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), what);
        return;
    }
    // Pageable checkpoint buffers may only have reached CUDA's staging buffer when plain
    // cudaMemcpy returns. The nonblocking inference stream does not wait for the legacy stream.
    df_check(PA_COPY(dst, src, bytes, cudaMemcpyHostToDevice, cs(st_)), what);
}

void Mimo2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) try {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    for (const Block& B : blocks_) {
        if (!B.keys || B.swa || n == 0) continue;
        const size_t krow = (size_t) B.n_kv * dim_k_ * sizeof(uint16_t);
        const size_t vrow = (size_t) B.n_kv * dim_v_ * sizeof(uint16_t);
        const size_t kbytes = (size_t) n * krow, vbytes = (size_t) n * vrow;
        restore_kv((uint8_t*) B.keys + (size_t) first * krow, src + (size_t) (first - from) * krow, kbytes,
                   "load rows");
        src += (size_t) count * krow;
        restore_kv((uint8_t*) B.vals + (size_t) first * vrow, src + (size_t) (first - from) * vrow, vbytes,
                   "load rows");
        src += (size_t) count * vrow;
    }
    if (!opt_.mimo_dflash.empty()) df_check(PA_WAIT_STREAM(cs(st_)), "restore MiMo DFlash target rows");
} catch (...) {
    // In case some upload was queued before a later one failed, do not release its source early.
    if (!opt_.mimo_dflash.empty()) (void) PA_WAIT_STREAM(cs(st_));
    throw;
}

// The last keep_ positions before `pos` as runs of a ring's rows: f(the run's place among the keep_, its first
// ring row, its rows).  A position before the sequence's start has no run.
template <class F>
void Mimo2::window_runs(int64_t pos, F&& f) const {
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

// What a window layer has of the sequence: the rows the next token attends.
size_t Mimo2::extra_bytes() const {
    size_t bytes = 0;
    for (const Block& B : blocks_)
        if (B.swa) bytes += (size_t) keep_ * B.n_kv * (dim_k_ + dim_v_) * sizeof(uint16_t);
    return bytes + (opt_.mimo_dflash.empty() ? 0 : mimo_dflash::kStateBytes);
}

// A window layer's rows, behind the window layers before it (there is no recurrent state).
void Mimo2::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!blocks_[(size_t) il].swa) return;
    const Block& B = blocks_[(size_t) il];
    const size_t krow = (size_t) B.n_kv * dim_k_ * sizeof(uint16_t);
    const size_t vrow = (size_t) B.n_kv * dim_v_ * sizeof(uint16_t);
    dst += state_n_ * sizeof(float);
    // every earlier window layer's own width: the layers of one file may answer with different key-head counts
    for (int j = 0; j < il; ++j)
        if (blocks_[(size_t) j].swa)
            dst += (size_t) keep_ * blocks_[(size_t) j].n_kv * (dim_k_ + dim_v_) * sizeof(uint16_t);
    const uint16_t* cache[2] = {B.keys, B.vals};
    const size_t row[2] = {krow, vrow};
    for (int side = 0; side < 2; ++side) {
        const size_t side_bytes = (size_t) keep_ * row[side];
        std::memset(dst, 0, side_bytes);   // the places of positions before the sequence's start
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpy(dst + slot * row[side], (const uint8_t*) cache[side] + at * row[side], m * row[side],
                          cudaMemcpyDeviceToHost),
               "save state");
        });
        dst += side_bytes;
    }
}

void Mimo2::load_extra(const uint8_t* src, int64_t pos) try {
    for (const Block& B : blocks_) {
        if (!B.swa) continue;
        const size_t krow = (size_t) B.n_kv * dim_k_ * sizeof(uint16_t);
        const size_t vrow = (size_t) B.n_kv * dim_v_ * sizeof(uint16_t);
        const size_t row[2] = {krow, vrow};
        uint16_t* cache[2] = {B.keys, B.vals};
        for (int side = 0; side < 2; ++side) {
            const size_t side_bytes = (size_t) keep_ * row[side];
            window_runs(pos, [&](size_t slot, size_t at, size_t m) {
                restore_kv((uint8_t*) cache[side] + at * row[side], src + slot * row[side], m * row[side],
                           "load state");
            });
            src += side_bytes;
        }
    }
    if (!opt_.mimo_dflash.empty()) {
        dflash_copy_state(pos, nullptr, src);
        // Both target SWA and drafter tails are ready before the checkpoint position is published.
        df_check(PA_WAIT_STREAM(cs(st_)), "restore MiMo DFlash target and drafter tails");
        dflash_coverage_.restore(pos);
        dflash_offer_pos_ = -1;
    }
} catch (...) {
    if (!opt_.mimo_dflash.empty()) (void) PA_WAIT_STREAM(cs(st_));
    throw;
}

// The recordings of a global layer's head are numbered by the rows they are sized for; a window layer's never
// reads more than its window.
int Mimo2::head_key(int il, int n) const { return swa_[(size_t) il] ? 0 : room_key(n); }

// A side of a layer's cache: a global layer's at the positions, a window layer's at their places in the ring.
// The keys' rows are n_kv * dim_k and the values' n_kv * dim_v halves.
void Mimo2::store(const float* x, const Block& B, int64_t pos, int n, bool value) {
    const int width = B.n_kv * (value ? dim_v_ : dim_k_);
    uint16_t* cache = value ? B.vals : B.keys;
    if (recording_) return store_f16_at(x, cache, width, at_, n, B.swa ? ring_ : 0, st_);
    if (!B.swa) return store_f16(x, cache, width, pos, n, st_);
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_);
}

// The attention: the fused projection split and turned by the position, the keys and values into the caches,
// the scores q.k / sqrt(dim_k) with the layer's sink in the sum where it has them, and the output times the
// model's value_scale on its way to the residual.
void Mimo2::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const float theta = B.swa ? theta_swa_ : theta_global_;
    const int sized = !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n);
    lin(B.wqkv, xn_, qkv_, n, xq_);
    mimo2_rope_split(qkv_, B.qkv_rows, n, q_, k_, v_, dim_k_, dim_v_, n_head_, B.n_kv, n_rot_, theta, pos, st_,
                     at ? at + 1 : nullptr);
    store(k_, B, pos, n, false);
    store(v_, B, pos, n, true);
    const float scale = 1.f / std::sqrt((float) dim_k_);
    mimo_attention_->attend(q_, B.keys, B.vals, pos, n, att_, dim_k_, dim_v_, n_head_, B.n_kv, scale,
                 B.swa ? window_ : 0, B.swa ? ring_ : 0, at, sized, B.swa ? fp(B.sinks) : nullptr);
    lin(B.wo, att_, ao_, n);
    if (value_scale_ != 1.f) axpy(ao_, value_scale_, ao_, n * n_embd_, false, st_);
}

// step()'s rows, each of its own sequence: the projection for all of them at once, and a row at a time the
// turn (it takes one position and counts on from it), the stored keys and values and the attention, in the
// row's sequence.
void Mimo2::attn_rows(Block& B, int n) {
    const float theta = B.swa ? theta_swa_ : theta_global_;
    lin(B.wqkv, xn_, qkv_, n, xq_);
    const float scale = 1.f / std::sqrt((float) dim_k_);
    const size_t hq = (size_t) n_head_ * dim_k_, hk = (size_t) B.n_kv * dim_k_, hv = (size_t) B.n_kv * dim_v_;
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        mimo2_rope_split(qkv_ + (size_t) i * B.qkv_rows, B.qkv_rows, 1, q_ + i * hq, k_ + i * hk, v_ + i * hv, dim_k_,
                         dim_v_, n_head_, B.n_kv, n_rot_, theta, 0, st_, ai + 1);
        uint16_t* kc = (uint16_t*) seq_buf(r.seq, B.keys);
        uint16_t* vc = (uint16_t*) seq_buf(r.seq, B.vals);
        store_f16_at(k_ + i * hk, kc, (int) hk, ai, 1, ring, st_);
        store_f16_at(v_ + i * hv, vc, (int) hv, ai, 1, ring, st_);
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = B.swa ? std::min(window_, opt_.max_context) : room(1);
        pos_ = keep;
        mimo_attention_->attend(q_ + i * hq, kc, vc, r.pos, 1, att_ + i * (size_t) n_head_ * dim_v_, dim_k_, dim_v_, n_head_,
                     B.n_kv, scale, window, ring, ai, sized, B.swa ? fp(B.sinks) : nullptr);
    }
    lin(B.wo, att_, ao_, n);
    if (value_scale_ != 1.f) axpy(ao_, value_scale_, ao_, n * n_embd_, false, st_);
}

// The block's parts: the shared ones - and, for this model, the norm its own layer carries.  The reference graph
// answers for the head what the block has, in its order: nextn.shared_head_norm, the block's layer_output_norm,
// the model's output_norm - and a MiMo MTP file gives every block a layer_output_norm while the main model has
// none at all, so the block's norm is the one its guesses were trained with.  Other architectures keep the
// shared choice: only this file knows its block.
void Mimo2::load_drafter() {
    Engine::load_drafter();
    const TensorInfo* n = tensor(n_layer_, "layer_output_norm.weight");
    if (n && !tensor(n_layer_, "nextn.shared_head_norm.weight"))
        d_head_ = upload(n, blk(n_layer_, "layer_output_norm.weight"), n_embd_, 1, kF32);
    // the first block joins and answers with the parts the engine loaded for it; every further block of the
    // chain carries its own nextn trio and its own answer norm, which the shared parts hold no place for
    Block& first = blocks_[(size_t) n_layer_];
    first.nextn_proj = d_proj_;
    first.nextn_enorm = d_enorm_;
    first.nextn_hnorm = d_hnorm_;
    first.out_norm = d_head_;
    for (int d = 1; d < n_draft_; ++d) {
        const int il = n_layer_ + d;
        Block& B = blocks_[(size_t) il];
        B.nextn_proj = upload(tensor(il, "nextn.eh_proj.weight"), blk(il, "nextn.eh_proj.weight"), 2 * n_embd_,
                              n_embd_, kAnyMat);
        B.nextn_enorm = upload(tensor(il, "nextn.enorm.weight"), blk(il, "nextn.enorm.weight"), n_embd_, 1, kF32);
        B.nextn_hnorm = upload(tensor(il, "nextn.hnorm.weight"), blk(il, "nextn.hnorm.weight"), n_embd_, 1, kF32);
        const char* norm = "nextn.shared_head_norm.weight";
        const TensorInfo* on = tensor(il, norm);
        if (!on) {
            norm = "layer_output_norm.weight";
            on = tensor(il, norm);
        }
        B.out_norm = on ? upload(on, blk(il, norm), n_embd_, 1, kF32) : out_norm_;
    }
}

// The block that guesses ahead: its projection, its turn and its caches, with the positions from the host - the
// guess runs outside the recorded launches, as every layer's store() already takes the position as a number.
void Mimo2::block_qkv(Block& B, int64_t pos, int n) {
    const float theta = B.swa ? theta_swa_ : theta_global_;
    const bool was_recording = recording_;   // read()'s draft turn runs between recorded rows: a guess's rows
    recording_ = false;                      // stand where the host says, never where a recorded row would go
    lin(B.wqkv, xn_, qkv_, n, xq_);
    mimo2_rope_split(qkv_, B.qkv_rows, n, q_, k_, v_, dim_k_, dim_v_, n_head_, B.n_kv, n_rot_, theta, pos, st_,
                     nullptr);
    store(k_, B, pos, n, false);
    store(v_, B, pos, n, true);
    recording_ = was_recording;
}

// The rows the real tokens leave in the chain's rings: the blocks read nothing of them but the caches.  The
// first block reads the joined rows draft_input() quantized for the whole call; every other block of the chain
// joins with its own norms and so runs one token at a time.  Without these rows the chained blocks would see
// a window of never-written ring places on a session's first guess - the card hands out cudaMalloc memory
// as it lies - and a rejected guess would stand in a later token's place: a window's place is read before
// its position is next reached, and the training of these blocks knows only streams of real tokens.
void Mimo2::block_rows(int64_t pos, int n, const int32_t* tokens, const float* previous) {
    block_qkv(blocks_[(size_t) n_layer_], pos, n);
    const size_t e = (size_t) n_embd_;
    // Every chained block joins the model's own output row with the token's embedding - the same
    // draft_input() builds, only with its own norms - so no row of the loop below waits on another and the
    // whole call goes through batched, one pass a depth.  The walk this replaces ran a dozen small
    // launches and two events per token and per depth: a read's draft turn cost 6.2 s at 32768 rows and
    // 3.3 s at 17232, the two holes at the ends of the big prompts' reads.  block_input() kept the rows
    // one a token only because its scratch holds one row.
    for (int d = 1; d < n_draft_; ++d) {
        const int il = n_layer_ + d;
        Block& B = blocks_[(size_t) il];
        // the same h_r_ handshake draft_input() runs: its last copy may still be reading the buffer
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else
            ck(PA_WAIT_EVENT((cudaEvent_t) ev_hr_), "embed");
        for (int t = 0; t < n; ++t) input(tokens[t], pos + t, h_r_ + (size_t) t * e);
        ck(PA_COPY(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
        rms_norm(cur_, fp(B.nextn_enorm), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
        rms_norm(previous, fp(B.nextn_hnorm), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
        float* x = r_ + 2 * (size_t) n * e;   // the joined rows first, the residual after them, as draft_input()
        lin(B.nextn_proj, r_, x, n);
        rms_norm(x, fp(layers_[(size_t) il].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
        block_qkv(blocks_[(size_t) il], pos, n);
    }
}

// A guess's attention: its own row in the ring, then the window it attends, the sink among it, the output.
void Mimo2::block_attend_to(Block& B, int64_t pos, int n) {
    block_qkv(B, pos, n);
    const float scale = 1.f / std::sqrt((float) dim_k_);
    mimo_attention_->attend(q_, B.keys, B.vals, pos, n, att_, dim_k_, dim_v_, n_head_, B.n_kv, scale,
                 B.swa ? window_ : 0, B.swa ? ring_ : 0, nullptr, 0, B.swa ? fp(B.sinks) : nullptr);
    lin(B.wo, att_, ao_, n);
    if (value_scale_ != 1.f) axpy(ao_, value_scale_, ao_, n * n_embd_, false, st_);
}

void Mimo2::block_attend(int64_t pos, int n) { block_attend_to(blocks_[(size_t) n_layer_], pos, n); }

// The row a chained block reads: the token's embedding and the row the block before it left, each turned by
// this block's own norm and joined by this block's own projection.  The host scratch and the event are the
// engine's own draft_input() uses too - a read's draft turn may still have the row before it leaving for the
// card, so the copy waits for it, as there.
void Mimo2::block_input(int32_t token, int64_t row, const float* h, int il) {
    if (ev_hr_) ck(PA_WAIT_EVENT((cudaEvent_t) ev_hr_), "embed");
    input(token, row, h_r_);
    PA_COPY2_KERNEL(h_r_, cur_, n_embd_, nullptr, nullptr, 0, st_);   // host's row into the card's, as draft_input()
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    }
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    Block& B = blocks_[(size_t) il];
    const size_t e = (size_t) n_embd_;
    rms_norm(cur_, fp(B.nextn_enorm), r_, n_embd_, 1, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(B.nextn_hnorm), r_ + e, n_embd_, 1, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * e;
    lin(B.nextn_proj, r_, x, 1);
    rms_norm(x, fp(layers_[(size_t) il].attn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
}

// One token through the chain of MTP blocks: guess i goes through the i-th block - its embedding and the row
// the block before it left, each turned by that block's own norm and joined by that block's own projection,
// then the block's dense window layer as the model's own layers run, then that block's answer norm and the
// model's head.  The blocks have no heads of their own, and their file's token table and output matrix go
// unread; a guess deeper than the chain re-uses its last block, and its probability falls off on its own.
void Mimo2::draft_step(int32_t token, int i) {
    const int il = n_layer_ + std::min(i, n_draft_ - 1);
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    float* own = hn_ + n_embd_;   // the chain's last output, which stands in for the model's from the first join on
    float* x;
#ifdef STRATA_GPU_PHASE_PROBE
    // the draft chain as its own probe layers (n_layer_+d): join | attend | norm | ffn | head | ring rows
    gpu_probe::mark(1, il, 0, st_);
#endif
    if (i == 0) x = draft_input(&token, pos_ + i, hn_, 1);   // the first block: the engine's own joining parts
    else {
        block_input(token, pos_ + i, own, il);
        x = r_ + 2 * (size_t) n_embd_;
    }
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(1, il, 1, st_);
#endif
    block_attend_to(B, pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(1, il, 2, st_);
#endif
    dense_ffn(B, il, 1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);   // x is now the block's residual - what the graph hands on uncropped
    PA_COPY2_KERNEL(x, own, n_embd_, nullptr, nullptr, 0, st_);
    rms_norm(own, fp(B.out_norm), xn_, n_embd_, 1, rms_eps_, st_);   // and the head reads it normed, as a copy
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(1, il, 3, st_);
#endif
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, xn_, logits_, 1);
    finish_logits(logits_, 1);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(1, il, 4, st_);
    gpu_probe::mark(1, il, 5, st_);   // the chain has no router: 4->5 is the shared head, 5->6 the ring rows
#endif
    // The token being answered for leaves its row in the rings of every block of the chain, not just the one
    // the guess ran through: block_rows() covers a read's tokens and the guesses cover their own places, and
    // this is the decode step's place.  A window that skipped a position reads that ring place for a whole
    // window after it - a rejected guess's row, or memory the card never wrote.
    if (i == 0)
        for (int d = 1; d < n_draft_; ++d) {
            const int dl = n_layer_ + d;
            block_input(token, pos_, hn_, dl);
            block_qkv(blocks_[(size_t) dl], pos_, 1);
        }
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(1, il, 6, st_);
#endif
}

// The dense first layer's FFN: a SwiGLU of 16384 hidden values.
void Mimo2::dense_ffn(Block& B, int il, int n) {
    lin(B.ffn_gate, xn_, g_, n, xq_);
    lin(B.ffn_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_, clamp_shexp_[(size_t) il], st_);
    lin(B.ffn_down, h_, fo_, n);
}

// A layer from its input to its router's copy (the dense layer: to its end).  A prompt batch's MoE (moe_rows)
// does its own routing.  A norm and its quantization are one launch, and so are the residual's sum and the
// next norm; the attention arrives already scaled by the model's value_scale.
void Mimo2::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int threads = sum_threads(n_embd_);
#ifdef STRATA_GPU_PHASE_PROBE
    // the probe exe only: per-layer GPU intervals - norm | attn | ffn norm | router or ffn | experts or tail | ~0
    gpu_probe::mark(n, il, 0, st_);
#endif
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("attn_in", il, xn_, n_embd_);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(n, il, 1, st_);
#endif
    attn(B, pos_, n);
    dbg("attn", il, ao_, n_embd_);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(n, il, 2, st_);
#endif

    kernels::native_add_rms_norm_q8_1(r_, ao_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("ffn_in", il, xn_, n_embd_);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(n, il, 3, st_);
#endif
    if (!L.moe) {
        dense_ffn(B, il, n);
        dbg("ffn", il, fo_, n_embd_);
#ifdef STRATA_GPU_PHASE_PROBE
        gpu_probe::mark(n, il, 4, st_);
#endif
        axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
#ifdef STRATA_GPU_PHASE_PROBE
        gpu_probe::mark(n, il, 5, st_);
        gpu_probe::mark(n, il, 6, st_);   // a dense layer ends here: the engine skips its tail
#endif
    } else if (!batched(L, n)) {
        moe_router(L, n);
#ifdef STRATA_GPU_PHASE_PROBE
        gpu_probe::mark(n, il, 4, st_);   // 3->4 is the router's GEMV and its copies, as the card sees them
                                          // events 5 and 6 come later, in layer_tail: 4->5 is the experts
#endif
    }
}

void Mimo2::layer_tail(Layer&, int il, int n) {
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(n, il, 5, st_);
#endif
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
#ifdef STRATA_GPU_PHASE_PROBE
    gpu_probe::mark(n, il, 6, st_);
#endif
}

void Mimo2::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// What ggml's MoE graph does for this model: sigmoid gates, the n_used largest of gate + bias, and weights
// from the bare gates, made to sum to one.
void Mimo2::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool Mimo2::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

// No expert is shared: the routed experts' sum starts from nothing.
void Mimo2::moe_shared(const Layer&, int, int n) {
    ck(PA_ZERO(fo_, 0, (size_t) n * n_embd_ * sizeof(float), cs(st_)), "experts");
}

// The shipped Xiaomi MiMo-V2.6 DFlash draft (Qwen3-like block diffusion) is not MiMo's NextN MTP.
// Architecture and feature offsets: XiaomiMiMo/MiMo-V2.6-Flash-MOPD dflash/config.json (MIT),
// ggml-org/llama.cpp PR #29650 (MIT). Math uses the engine's existing projections and attention.
Mimo2::~Mimo2() {
    // CUDA may still be copying into/out of the pageable staging lease on a fatal device error.
    if (dflash_host_ && st_) cudaStreamSynchronize(cs(st_));
}

namespace {
namespace df = mimo_dflash;
constexpr int kDFlashWorkRows = 64;
constexpr float kDFlashScore = 1.f / 11.31370849898f; // 1 / sqrt(128)
void df_check(cudaError_t code, const char* what) {
    if (code != cudaSuccess) {
        cudaGetLastError();
        throw Mimo2AttentionError(std::string(what) + ": " + cudaGetErrorString(code));
    }
}

bool same_vocab(const Shards& a, const Shards& b) {
    const char* key = "tokenizer.ggml.tokens";
    const auto* x = a.get(key);
    const auto* y = b.get(key);
    if (!x || !y || x->type != MetaType::ARRAY || y->type != MetaType::ARRAY ||
        x->elem != MetaType::STRING || y->elem != MetaType::STRING ||
        x->count != df::kVocab || y->count != df::kVocab ||
        !x->encoded_size || x->encoded_size != y->encoded_size) return false;
    // The usual GGUF metadata interface retains only 64 vocabulary samples. Compare every token in order
    // from the two pinned descriptors, independent of mapped vs resident allocation.
    std::array<uint8_t, 32768> ax{}, bx{};
    for (size_t off = 0; off < x->encoded_size;) {
        const size_t n = std::min(ax.size(), x->encoded_size - off);
        a.file(0).read_at(x->encoded_at + off, ax.data(), n);
        b.file(0).read_at(y->encoded_at + off, bx.data(), n);
        if (std::memcmp(ax.data(), bx.data(), n)) return false;
        off += n;
    }
    return true;
}
} // namespace

void Mimo2::validate_dflash() {
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("MiMo DFlash: " + what);
    };
    need(dg_ && dg_->get("general.architecture") && dg_->get("general.architecture")->s == "dflash",
         "expected a MiMo DFlash GGUF (general.architecture=dflash), not an MTP or target GGUF");
    need(n_layer_ == df::kTaps.back() && n_embd_ == df::kHidden && n_vocab_ == df::kVocab,
         "target layers, hidden width or vocabulary do not match MiMo-V2.6-Flash");
    const bool own_emb = dg_->find("token_embd.weight") != nullptr;
    const bool own_out = dg_->find("output.weight") != nullptr;
    const bool mask_tensor = dg_->find("mask_embd.weight") != nullptr;
    const auto layout = df::table_layout(own_emb, own_out, mask_tensor);
    need(layout != df::TableLayout::invalid,
         "expected either complete private token/output tables or only a separate mask embedding, not a mixed/incomplete layout");
    dflash_borrow_target_ = layout == df::TableLayout::borrowed_target;
    if (dflash_borrow_target_) {
        // Both tensors must really exist, not the generic tied-head fallback. They are uploaded/read
        // only through the normal target load; the compact drafter holds no second allocation.
        for (const char* name : {"token_embd.weight", "output.weight"}) {
            const auto* t = gg_->find(name);
            need(t && t->shape == std::vector<uint64_t>{df::kHidden, df::kVocab} &&
                 (t->type == GGML_TYPE_Q8_0 || t->type == kTypeBF16 || t->type == kTypeF32),
                 std::string("compact drafter requires target ") + name + " [4096,152576] in Q8_0/BF16/F32");
            gg_->payload(*t);
        }
    }
    const auto integer = [&](const char* key, uint64_t expect) {
        const auto* v = meta_in(*dg_, key);
        need(v && v->is_num() && v->type != MetaType::F32 && v->type != MetaType::F64 &&
             v->type != MetaType::BOOL && v->u == expect, std::string("unsupported ") + key);
    };
    integer("block_count", df::kLayers);
    integer("context_length", 1048576);
    integer("embedding_length", df::kHidden);
    integer("feed_forward_length", df::kFfn);
    integer("attention.head_count", df::kHeads);
    integer("attention.head_count_kv", df::kKvHeads);
    integer("attention.key_length", df::kDim);
    integer("attention.value_length", df::kDim);
    integer("rope.dimension_count", df::kRotate);
    integer("attention.sliding_window", df::kWindow);
    integer("block_size", df::kBlock);
    if (dflash_borrow_target_) integer("vocab_size", df::kVocab);
    const auto float_val = [&](const char* key, double expect) {
        const auto* v = meta_in(*dg_, key);
        need(v && (v->type == MetaType::F32 || v->type == MetaType::F64) &&
             std::fabs(v->f - expect) <= std::fabs(expect) * 1e-6, std::string("unsupported ") + key);
    };
    float_val("attention.layer_norm_rms_epsilon", 1e-6);
    float_val("attention.value_scale", 0.612);
    float_val("rope.freq_base", 10000.);
    const auto* causal = meta_in(*dg_, "attention.causal");
    need(causal && causal->type == MetaType::BOOL && !causal->u, "expected noncausal in-block attention");
    const auto* window = meta_in(*dg_, "attention.sliding_window_pattern");
    need(window && window->type == MetaType::ARRAY && (window->elem == MetaType::BOOL || (dflash_borrow_target_ && window->elem == MetaType::U32)) &&
         window->items.size() == df::kLayers && window->count == df::kLayers &&
         std::all_of(window->items.begin(), window->items.end(), [](const auto& m) { return m.u == 1; }),
         "expected five sliding-window layers");
    const auto* taps = meta_in(*dg_, "target_layers");
    need(taps && taps->type == MetaType::ARRAY && (taps->elem == MetaType::I32 || taps->elem == MetaType::U32) &&
         taps->count == df::kTaps.size() && taps->items.size() == df::kTaps.size(), "incompatible target taps");
    for (size_t i = 0; i < df::kTaps.size(); ++i)
        need(taps->items[i].u == uint64_t(df::kTaps[i]), "wrong tap offsets; use the ggml-org MiMo DFlash sidecar");
    const auto* mask = dg_->get("tokenizer.ggml.mask_token_id");
    need(mask && (mask->type == MetaType::U32 || mask->type == MetaType::I32) && mask->u == 151675,
         "missing/wrong learned mask row");
    need(opt_.max_context <= int(meta_in(*dg_, "context_length")->u), "context exceeds its trained range");
    if (!dflash_borrow_target_ || dg_->get("tokenizer.ggml.tokens")) {
        need(same_vocab(*gg_, *dg_), "target and drafter token IDs differ");
    }
    if (dflash_borrow_target_) {
        const auto* tokens = gg_->get("tokenizer.ggml.tokens");
        need(tokens && tokens->type == MetaType::ARRAY && tokens->elem == MetaType::STRING &&
             tokens->count == df::kVocab && tokens->encoded_size > 0 && tokens->encoded_size <= (8u << 20),
             "compact drafter requires the known MiMo MOPD token list");
        df::VocabSha256 sha;
        std::array<uint8_t, 32768> buf{};
        for (size_t off = 0; off < tokens->encoded_size;) {
            const size_t n = std::min(buf.size(), tokens->encoded_size - off);
            gg_->file(0).read_at(tokens->encoded_at + off, buf.data(), n);
            sha.update(buf.data(), n); off += n;
        }
        need(sha.finish() == df::kMopdVocabSha, "compact drafter target token IDs differ from MiMo MOPD");
    }

    // This backend implements the published MiMo schema, not arbitrary future DFlash variants.
    static constexpr std::string_view keys[] = {
        "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "attention.value_length", "rope.dimension_count",
        "attention.sliding_window", "block_size", "attention.layer_norm_rms_epsilon", "attention.value_scale",
        "rope.freq_base", "attention.causal", "attention.sliding_window_pattern", "target_layers", "hidden_act",
    };
    for (const auto& [key, value] : dg_->file(0).metadata()) {
        const std::string_view k(key);
        if (k.starts_with("dflash."))
            need(std::find(std::begin(keys), std::end(keys), k.substr(7)) != std::end(keys) ||
                 (dflash_borrow_target_ && k == "dflash.vocab_size"),
                 "unsupported drafter setting " + key);
    }
    const auto* act = meta_in(*dg_, "hidden_act");
    need(!act || (act->type == MetaType::STRING && act->s == "silu"), "expected SiLU");
}

void Mimo2::load_mimo_dflash() { inspect_dflash(false); }

void Mimo2::inspect_dflash(bool preflight) {
    dflash_context_ = int(meta_in(*dg_, "context_length")->u);
    dflash_mask_ = int(dg_->get("tokenizer.ggml.mask_token_id")->u);
    dflash_eps_ = float(meta_in(*dg_, "attention.layer_norm_rms_epsilon")->f);
    dflash_rope_ = std::pow(float(meta_in(*dg_, "rope.freq_base")->f), -2.f / df::kRotate);
    dflash_value_scale_ = float(meta_in(*dg_, "attention.value_scale")->f);
    std::set<std::string> seen;
    auto require = [&](const std::string& name, int in, int out, bool norm) -> const TensorInfo& {
        const TensorInfo* t = dg_->find(name);
        const size_t dims = norm ? 1 : 2;
        if (!t || t->shape.size() != dims || t->shape[0] != uint64_t(in) ||
            (!norm && t->shape[1] != uint64_t(out)) ||
            (norm ? t->type != kTypeF32 : (t->type != kTypeBF16 && t->type != GGML_TYPE_Q8_0)))
            throw std::runtime_error("MiMo DFlash: missing or unsupported tensor " + name +
                                     " (expected supported BF16/Q8_0 sidecar)");
        dg_->payload(*t);
        seen.insert(name);
        return *t;
    };
    auto mat = [&](const std::string& name, int in, int out) {
        const auto& t = require(name, in, out, false);
        return preflight ? Dev{} : upload(&t, name, in, out, kAnyMat);
    };
    auto norm = [&](const std::string& name, int n) {
        const auto& t = require(name, n, 1, true);
        if (preflight || dense_) {
            std::vector<float> f((size_t) n);
            dg_->read(t, 0, f.data(), f.size() * sizeof(float));
            if (!std::all_of(f.begin(), f.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("MiMo DFlash: non-finite " + name);
        }
        return preflight ? Dev{} : upload(&t, name, n, 1, kF32);
    };
    const TensorInfo* emb = dflash_borrow_target_ ? nullptr : &require("token_embd.weight", df::kHidden, df::kVocab, false);
    const TensorInfo* separate_mask = dflash_borrow_target_ ? &require("mask_embd.weight", df::kHidden, 1, true) : nullptr;
    dflash_fc_ = mat("fc.weight", df::kFeatures, df::kHidden);
    dflash_enc_norm_ = norm("enc.output_norm.weight", df::kHidden);
    dflash_out_norm_ = norm("output_norm.weight", df::kHidden);
    dflash_head_ = dflash_borrow_target_ ? output_ : mat("output.weight", df::kHidden, df::kVocab);
    for (int i = 0; i < df::kLayers; ++i) {
        FlashBlock& b = dflash_blocks_[size_t(i)];
        auto w = [&](const char* name, int ni, int no) { return mat(blk(i, name), ni, no); };
        auto f = [&](const char* name, int n) { return norm(blk(i, name), n); };
        b.norm = f("attn_norm.weight", df::kHidden);
        b.qnorm = f("attn_q_norm.weight", df::kDim);
        b.knorm = f("attn_k_norm.weight", df::kDim);
        b.sinks = f("attn_sinks.weight", df::kHeads);
        b.fnorm = f("ffn_norm.weight", df::kHidden);
        b.q = w("attn_q.weight", df::kHidden, df::kHeads * df::kDim);
        b.k = w("attn_k.weight", df::kHidden, df::kKv);
        b.v = w("attn_v.weight", df::kHidden, df::kKv);
        b.out = w("attn_output.weight", df::kHeads * df::kDim, df::kHidden);
        b.up = w("ffn_up.weight", df::kHidden, df::kFfn);
        b.gate = w("ffn_gate.weight", df::kHidden, df::kFfn);
        b.down = w("ffn_down.weight", df::kFfn, df::kHidden);
    }
    dg_->each([&](const TensorInfo& t) {
        if (!seen.count(t.name))
            throw std::runtime_error("MiMo DFlash: unsupported tensor " + t.name);
    });
    const auto valid_mask = [](const auto& probe) {
        if (!std::all_of(probe.begin(), probe.end(), [](float x) { return std::isfinite(x); }) ||
            std::none_of(probe.begin(), probe.end(), [](float x) { return x != 0.f; }))
            throw std::runtime_error("MiMo DFlash: missing or non-finite learned mask embedding");
    };
    if (separate_mask) {
        if (preflight || dense_) {
            dg_->read(*separate_mask, 0, dflash_mask_embedding_.data(), df::kHidden * sizeof(float));
            valid_mask(dflash_mask_embedding_);
        }
        if (!preflight && dense_) {
            if (!output_.p || !tok_embd_ || output_.n_in != df::kHidden || output_.n_out != df::kVocab)
                throw std::logic_error("MiMo DFlash: target tables were not loaded");
            std::fprintf(stderr, "strata-poly: MiMo DFlash: %s (%llu MiB; shared target embedding and head, separate F32 mask), "
                                 "5 taps, 5 layers, SWA=1024, trained block=8\n",
                         opt_.mimo_dflash.c_str(), (unsigned long long)(dg_->bytes() >> 20));
        }
        return;
    }
    const size_t bytes = dg_->payload(*emb);
    dflash_embedding_row_ = bytes / df::kVocab;
    dflash_embedding_type_ = emb->type;
    const size_t mask_off = size_t(dflash_mask_) * dflash_embedding_row_;
    const auto test_mask = [&](const uint8_t* data) {
        std::array<float, df::kHidden> probe{};
        ggml_get_type_traits((ggml_type) dflash_embedding_type_)->to_float(data, probe.data(), df::kHidden);
        valid_mask(probe);
    };
    if (preflight) {
        std::vector<uint8_t> mask(dflash_embedding_row_);
        dg_->read(*emb, mask_off, mask.data(), mask.size());
        test_mask(mask.data());
        return;
    }
    if (!dense_) return;
    if (opt_.no_disk) {
        const uint64_t limit = uint64_t(opt_.ram_limit_mib) << 20;
        if (limit && (resident_->bytes() >= limit || bytes > limit - resident_->bytes()))
            throw std::runtime_error("MiMo DFlash: drafter embeddings exceed --ram-limit-mib");
        auto* mem = static_cast<uint8_t*>(resident_->allocate(bytes, "MiMo DFlash embeddings"));
        dg_->read(*emb, 0, mem, bytes);
        dg_->bind(*emb, mem);
        resident_host_bytes_ += bytes;
        dflash_embeddings_ = mem;
    } else {
        dflash_embeddings_ = dg_->data(*emb);
    }
    // The upstream converter installs the actual trained mask embedding in its own token table.
    test_mask(dflash_embeddings_ + mask_off);
    std::fprintf(stderr, "strata-poly: MiMo DFlash: %s (%llu MiB; %zu MiB embeddings in %s), "
                         "5 taps, 5 layers, SWA=1024, trained block=8\n",
                 opt_.mimo_dflash.c_str(), (unsigned long long)(dg_->bytes() >> 20), bytes >> 20,
                 opt_.no_disk ? "resident RAM" : "mmap");
}

void Mimo2::alloc_mimo_dflash() {
    auto f = [&](size_t n, const char* what) { return static_cast<float*>(dmalloc(n * sizeof(float), what)); };
    dflash_taps_ = f(size_t(std::min(rows_, df::kWindow)) * df::kFeatures, "MiMo DFlash target tap tail");
    dflash_work_ = f(size_t(kDFlashWorkRows) * df::kFeatures, "MiMo DFlash prefill staging");
    dflash_feat_ = f(size_t(kDFlashWorkRows) * df::kHidden, "MiMo DFlash fused features");
    dflash_in_ = f(size_t(kDFlashWorkRows) * df::kHidden, "MiMo DFlash residual");
    dflash_norm_ = f(size_t(kDFlashWorkRows) * df::kHidden, "MiMo DFlash normalized features");
    dflash_q_ = f(df::kBlock * df::kHeads * df::kDim, "MiMo DFlash queries / attention output");
    dflash_q1_ = f(df::kBlock * df::kHeads * df::kDim, "MiMo DFlash rotated queries");
    dflash_k_ = f(kDFlashWorkRows * df::kKv, "MiMo DFlash keys");
    dflash_k1_ = f(kDFlashWorkRows * df::kKv, "MiMo DFlash rotated keys");
    dflash_v_ = f(kDFlashWorkRows * df::kKv, "MiMo DFlash values");
    dflash_gate_ = f(df::kBlock * df::kFfn, "MiMo DFlash FFN gates");
    dflash_up_ = f(df::kBlock * df::kFfn, "MiMo DFlash FFN up");
    dflash_act_ = f(df::kBlock * df::kFfn, "MiMo DFlash FFN activation");
    dflash_score_ = f(df::kBlock * df::kHeads * df::kRing, "MiMo DFlash attention scores");
    dflash_logits_ = f((df::kBlock - 1) * df::kVocab, "MiMo DFlash logits");
    dflash_tokens_ = static_cast<float*>(hmalloc(df::kBlock * df::kHidden * sizeof(float), "MiMo DFlash token rows"));
    dflash_offers_ = static_cast<Likeliest*>(hmalloc((df::kBlock - 1) * sizeof(Likeliest), "MiMo DFlash offers"));
    for (auto& b : dflash_blocks_) {
        const size_t size = size_t(df::kRing) * df::kKv * sizeof(uint16_t);
        b.keys = static_cast<uint16_t*>(dmalloc(2 * size, "MiMo DFlash fixed SWA cache"));
        b.values = b.keys + size / sizeof(uint16_t);
    }
}

bool Mimo2::start_dflash_read(int64_t pos, int n, const Mark* marks, int count) {
    df::Capture plan;
    for (int i = 0; i < count; ++i)
        if (marks[i].state && !plan.add(pos, pos + marks[i].at)) return false;
    if (!plan.add(pos, pos + n)) return false;
    const size_t bytes = plan.rows * df::kFeatures * sizeof(float);
    const uint64_t free = core::available_host_bytes().value_or(0);
    const uint64_t tail = opt_.rows_vram ? 0 : size_t(std::max(h_res_rows_, n)) * df::kHidden * sizeof(float);
    const uint64_t limit = uint64_t(opt_.ram_limit_mib) << 20;
    const uint64_t held = limit && resident_ ? resident_->bytes() + service_host_bytes_ : 0;
    if (bytes + tail + (64u << 20) > free || (limit && (held >= limit || bytes + tail > limit - held)))
        return false; // sequential target calls still produce every mark with one device tail
    if (dflash_host_) throw Mimo2AttentionError("MiMo DFlash: prior prefill staging lease did not drain");
    dflash_host_.reset(new (std::nothrow) float[plan.rows * df::kFeatures]);
    if (!dflash_host_) return false;
    dflash_capture_ = plan;
    dflash_offer_pos_ = -1;
    return true;
}

void Mimo2::finish_dflash_read() noexcept {
    // Finish old reads and new host-to-device feature copies before releasing the lease.
    // On a device error retain the allocation; the next request must not use it.
    if (dflash_host_ && cudaStreamSynchronize(cs(st_)) == cudaSuccess) dflash_host_.reset();
}

void Mimo2::start_dflash_call(int64_t pos, int n) {
    if (dflash_host_) throw Mimo2AttentionError("MiMo DFlash: prior prefill staging lease did not drain");
    dflash_capture_ = {};
    dflash_capture_.add(pos, pos + n);
    dflash_offer_pos_ = -1;
}

void Mimo2::tap_dflash(int il, int64_t pos, int n) {
    // Target layer output i equals the input to i+1. Both halves of a decode window write their
    // own rows; a whole graph records only constant row offsets (its width is at most 8).
    const auto it = std::find(df::kTaps.begin(), df::kTaps.end(), il + 1);
    if (it == df::kTaps.end()) return;
    const size_t tap = size_t(it - df::kTaps.begin()) * df::kHidden;
    dflash_capture_.each(pos, pos + n, [&](int64_t first, int m, size_t to) {
        float* dest = dflash_host_ ? dflash_host_.get() : dflash_taps_;
        df_check(cudaMemcpy2DAsync(dest + to * df::kFeatures + tap, df::kFeatures * sizeof(float),
                             r_ + size_t(first - pos) * df::kHidden, df::kHidden * sizeof(float),
                             df::kHidden * sizeof(float), size_t(m),
                             dflash_host_ ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, cs(st_)),
           "MiMo DFlash target tap");
    });
}

void Mimo2::dflash_store(const float* rows, uint16_t* cache, int64_t pos, int n) {
    const int at = int(pos % df::kRing);
    const int part = std::min(n, df::kRing - at);
    store_f16(rows, cache, df::kKv, at, part, st_);
    if (part != n) store_f16(rows + size_t(part) * df::kKv, cache, df::kKv, 0, n - part, st_);
}

void Mimo2::dflash_inject(const float* features, int64_t pos, int n) try {
    lin(dflash_fc_, features, dflash_feat_, n);
    rms_norm(dflash_feat_, fp(dflash_enc_norm_), dflash_norm_, df::kHidden, n, dflash_eps_, st_);
    for (const auto& b : dflash_blocks_) {
        lin(b.k, dflash_norm_, dflash_k_, n);
        lin(b.v, dflash_norm_, dflash_v_, n);
        head_norm_rope(dflash_k_, df::kDim, fp(b.knorm), dflash_k1_, df::kDim, df::kKvHeads,
                       df::kRotate, dflash_rope_, pos, n, dflash_eps_, st_);
        dflash_store(dflash_k1_, b.keys, pos, n);
        dflash_store(dflash_v_, b.values, pos, n);
    }
    df_check(cudaGetLastError(), "MiMo DFlash context injection");
} catch (const std::exception& e) {
    throw Mimo2AttentionError(std::string("MiMo DFlash context injection: ") + e.what());
}

void Mimo2::commit_dflash(int64_t pos, int n) {
    dflash_capture_.each(pos, pos + n, [&](int64_t first, int m, size_t from) {
        const int cap = std::min(kDFlashWorkRows, rows_);
        for (int at = 0; at < m; at += cap) {
            const int count = std::min(cap, m - at);
            const size_t offset = (from + size_t(at)) * df::kFeatures;
            const float* features;
            if (dflash_host_) {
                df_check(PA_COPY(dflash_work_, dflash_host_.get() + offset,
                           size_t(count) * df::kFeatures * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "MiMo DFlash prefill tap upload");
                features = dflash_work_;
            } else {
                features = dflash_taps_ + offset;
            }
            dflash_inject(features, first + at, count);
            dflash_coverage_.commit(first + at, count);
        }
    });
    dflash_offer_pos_ = -1;
}

void Mimo2::dflash_copy_state(int64_t end, uint8_t* dst, const uint8_t* src) {
    constexpr size_t row = df::kKv * sizeof(uint16_t), side = df::kWindow * row;
    for (const auto& b : dflash_blocks_) {
        for (uint16_t* cache : {b.keys, b.values}) {
            if (dst) std::memset(dst, 0, side);
            df::state_runs(end, [&](int slot, int ring, int n) {
                uint16_t* p = cache + size_t(ring) * df::kKv;
                const size_t off = size_t(slot) * row, bytes = size_t(n) * row;
                if (dst) df_check(PA_COPY_SYNC(dst + off, p, bytes, cudaMemcpyDeviceToHost), "save MiMo DFlash state");
                else restore_kv(p, src + off, bytes, "load MiMo DFlash state");
            });
            if (dst) dst += side;
            else src += side;
        }
    }
}

void Mimo2::save_dflash(int64_t pos, uint8_t* dst) {
    if (!dflash_coverage_.ready(pos))
        throw Mimo2AttentionError("MiMo DFlash: incomplete committed context at checkpoint");
    df_check(PA_WAIT_STREAM(cs(st_)), "save MiMo DFlash state");
    dflash_copy_state(pos, dst + card_state_bytes() - df::kStateBytes, nullptr);
}

void Mimo2::reset_dflash() {
    dflash_coverage_.restore(0);
    dflash_offer_pos_ = -1;
}

int32_t Mimo2::propose_dflash(int32_t token, int i, float* prob) try {
    *prob = 0.f;
    if (i == 0) {
        dflash_offer_pos_ = -1;
        if (!dflash_coverage_.ready(pos_))
            throw Mimo2AttentionError("MiMo DFlash: incomplete committed context at decode");
        // The trained block is noncausal: all eight noise positions see one another even if the
        // verifier will use fewer of its guesses. Only shorten at the draft model's absolute limit.
        const int n = int(std::min<int64_t>(df::kBlock, dflash_context_ - pos_));
        dflash_offer_n_ = std::min(opt_.window, n) - 1;
        if (dflash_offer_n_ < 1) return 0;
        const auto embed = [&](int id, float* out) {
            ggml_get_type_traits((ggml_type) dflash_embedding_type_)->to_float(
                dflash_embeddings_ + size_t(id) * dflash_embedding_row_, out, df::kHidden);
        };
        if (dflash_borrow_target_) {
            Engine::embed(token, dflash_tokens_);
            std::memcpy(dflash_tokens_ + df::kHidden, dflash_mask_embedding_.data(), df::kHidden * sizeof(float));
        } else {
            embed(token, dflash_tokens_);
            embed(dflash_mask_, dflash_tokens_ + df::kHidden);
        }
        for (int j = 2; j < n; ++j)
            std::memcpy(dflash_tokens_ + size_t(j) * df::kHidden, dflash_tokens_ + df::kHidden, df::kHidden * sizeof(float));
        ck(PA_COPY(dflash_in_, dflash_tokens_, size_t(n) * df::kHidden * sizeof(float),
                   cudaMemcpyHostToDevice, cs(st_)), "MiMo DFlash noise input");
        for (const auto& b : dflash_blocks_) {
            rms_norm(dflash_in_, fp(b.norm), dflash_norm_, df::kHidden, n, dflash_eps_, st_);
            lin(b.q, dflash_norm_, dflash_q_, n);
            lin(b.k, dflash_norm_, dflash_k_, n);
            lin(b.v, dflash_norm_, dflash_v_, n);
            head_norm_rope(dflash_q_, df::kDim, fp(b.qnorm), dflash_q1_, df::kDim, df::kHeads,
                           df::kRotate, dflash_rope_, pos_, n, dflash_eps_, st_);
            head_norm_rope(dflash_k_, df::kDim, fp(b.knorm), dflash_k1_, df::kDim, df::kKvHeads,
                           df::kRotate, dflash_rope_, pos_, n, dflash_eps_, st_);
            dflash_store(dflash_k1_, b.keys, pos_, n);
            dflash_store(dflash_v_, b.values, pos_, n);
            // Equal K/V widths in the draft; the target's asymmetric, causal attention is not reused here.
            attend(dflash_q1_, b.keys, b.values, pos_, n, dflash_score_, n, dflash_q_, df::kDim,
                   df::kHeads, df::kKvHeads, kDFlashScore, st_, df::kWindow, df::kRing, true,
                   nullptr, 0, size_t(df::kBlock) * df::kHeads * df::kRing, {}, {}, fp(b.sinks));
            lin(b.out, dflash_q_, dflash_feat_, n);
            axpy(dflash_feat_, dflash_value_scale_, dflash_in_, n * df::kHidden, true, st_);
            rms_norm(dflash_in_, fp(b.fnorm), dflash_norm_, df::kHidden, n, dflash_eps_, st_);
            lin(b.gate, dflash_norm_, dflash_gate_, n);
            lin(b.up, dflash_norm_, dflash_up_, n);
            swiglu_clamp(dflash_gate_, dflash_up_, dflash_act_, n * df::kFfn, INFINITY, st_);
            lin(b.down, dflash_act_, dflash_feat_, n);
            axpy(dflash_feat_, 1.f, dflash_in_, n * df::kHidden, true, st_);
        }
        rms_norm(dflash_in_ + df::kHidden, fp(dflash_out_norm_), dflash_norm_, df::kHidden,
                 dflash_offer_n_, dflash_eps_, st_);
        Dev head = dflash_head_;
        head.n_out = draft_rows();
        lin(head, dflash_norm_, dflash_logits_, dflash_offer_n_);
        for (int j = 0; j < dflash_offer_n_; ++j)
            likeliest(dflash_logits_ + size_t(j) * head.n_out, head.n_out, dflash_offers_ + j, st_);
        ck(cudaGetLastError(), "MiMo DFlash proposal");
        ck(PA_WAIT_STREAM(cs(st_)), "MiMo DFlash proposal");
        dflash_offer_pos_ = pos_;
    }
    if (dflash_offer_pos_ != pos_ || i >= dflash_offer_n_) return 0;
    const Likeliest offer = dflash_offers_[i];
    if (offer.token == dflash_mask_ || offer.token < 0 || offer.token >= n_vocab_ || !std::isfinite(offer.prob))
        return 0;
    *prob = offer.prob;
    return offer.token;
} catch (const std::exception& e) {
    throw Mimo2AttentionError(std::string("MiMo DFlash proposal: ") + e.what());
}

}  // namespace strata::poly
