#pragma once
// Muse native GGUF LoRA loader. Reuses the first-party Qwen LoRA host
// representation and GPU delta kernels; Muse GGUF factors are in the same
// row order as the base tensors (Q/K already in interleaved RoPE order).
#include "glimmer_gguf.hpp"
#include "glimmer_image_identity.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/lora.hpp"
#include <atomic>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

namespace strata::glimmer {
namespace muse_lora {
enum Site { Q, K, V, Gate, O, FfnGate, FfnUp, FfnDown, Sites };
inline size_t slot(int layer, Site site) { return size_t(layer) * Sites + site; }
inline size_t head(int layers) { return size_t(layers) * Sites; }
inline const char* names[] = {"attn_q","attn_k","attn_v","attn_gate","attn_output",
                               "ffn_gate","ffn_up","ffn_down"};
using Files = std::vector<std::pair<std::string,float>>;
// The donor tables are process-global. This is ownership, not a mutex
// whose unlocking thread must equal its acquiring thread. An engine can
// be destroyed by a different thread after it has stopped using its GPU.
class AtomicOwner {
public:
    AtomicOwner() = default;
    AtomicOwner(const AtomicOwner&) = delete;
    AtomicOwner& operator=(const AtomicOwner&) = delete;
    ~AtomicOwner() { release(); }
    bool acquire() noexcept {
        if (owns_) return false;
        bool expected = false;
        if (!claimed_.compare_exchange_strong(expected,true,std::memory_order_acq_rel))
            return false;
        owns_ = true;
        return true;
    }
    void release() noexcept {
        if (!owns_) return;
        owns_=false;
        claimed_.store(false,std::memory_order_release);
    }
private:
    inline static std::atomic<bool> claimed_{false};
    bool owns_=false;
};

struct Adapter {
    std::vector<strata::kernels::LoraLayerHost> layers;
    std::string identity;
    int count = 0, sites = 0, rank_max = 0;
    uint64_t bytes = 0;
    bool covers(size_t i) const { return i < layers.size() && layers[i].rank != 0; }
    bool ffn(int l) const {
        return covers(slot(l,FfnGate)) || covers(slot(l,FfnUp)) || covers(slot(l,FfnDown));
    }
};

inline std::vector<float> factors(const GgufReader& reader, const GgufTensorInfo& t,
                                   checkpoint::Sha256& digest) {
    if (t.qtype != 0 && t.qtype != 1 && t.qtype != 30)
        throw std::runtime_error(t.name + ": LoRA factors must be F32/F16/BF16");
    std::vector<uint8_t> bytes;
    reader.read_tensor_bytes(t.name, bytes);
    const auto stride = t.qtype == 0 ? 4u : 2u;
    std::vector<float> out(bytes.size()/stride);
    digest.update(bytes.data(), bytes.size());
    for (size_t i = 0; i < out.size(); ++i) {
        if (stride == 4) std::memcpy(&out[i], bytes.data()+i*4,4);
        else {
            uint16_t bits;
            std::memcpy(&bits,bytes.data()+i*2,2);
            if (t.qtype == 1) out[i] = strata::kernels::f32_from_f16(bits);
            else { uint32_t f = uint32_t(bits)<<16; std::memcpy(&out[i],&f,4); }
        }
        if (!std::isfinite(out[i])) throw std::runtime_error(t.name + ": nonfinite LoRA factor");
    }
    return out;
}

inline Adapter load(const GgufReader& base, const Files& files) {
    Adapter result;
    if (files.empty()) return result;
    if (base.get_str("general.architecture") != "muse-glimmer")
        throw std::runtime_error("LoRA base architecture must be muse-glimmer");
    const int L = base.get_i32("muse-glimmer.block_count",52);
    if (L < 1 || L > 52) throw std::runtime_error("invalid Muse LoRA block count");
    result.layers.resize(head(L)+1);
    std::map<std::string, size_t> targets;
    for (int l = 0; l < L; ++l)
        for (int s = 0; s < Sites; ++s)
            targets.emplace("blk."+std::to_string(l)+"."+names[s]+".weight",slot(l,Site(s)));
    targets.emplace("output.weight",head(L));
    checkpoint::Sha256 digest;
    auto number = [&](auto value) { digest.update(&value,sizeof value); };
    auto str = [&](const std::string& value) {
        number(uint64_t(value.size())); digest.update(value.data(),value.size());
    };
    str("muse-lora-v1");
    number(uint64_t(files.size()));
    for (const auto& [path, scale] : files) {
        if (!std::isfinite(scale)) throw std::runtime_error("LoRA scale must be finite");
        auto gf = GgufReader::open(path,false);
        if (gf.get_str("general.type") != "adapter" || gf.get_str("adapter.type") != "lora" ||
            gf.get_str("general.architecture") != "muse-glimmer")
            throw std::runtime_error(path+": expected muse-glimmer LoRA adapter GGUF");
        for (const auto* key : {"adapter.lora.alpha","adapter.lora_alpha"})
            if (gf.has_key(key) && !gf.get_meta(key)->is_num())
                throw std::runtime_error(path+": invalid LoRA alpha");
        const float alpha = gf.get_f32("adapter.lora.alpha",gf.get_f32("adapter.lora_alpha",0.0f));
        if (!std::isfinite(alpha) || alpha < 0 ||
            (gf.has_key("adapter.lora.alpha") && gf.has_key("adapter.lora_alpha") &&
             alpha != gf.get_f32("adapter.lora_alpha")))
            throw std::runtime_error(path+": invalid/conflicting LoRA alpha");
        // Reject named adapter variants rather than silently using ordinary LoRA.
        for (const auto& [key, val] : gf.meta())
            if (key.find("adapter.lora.") == 0 && key != "adapter.lora.alpha")
                throw std::runtime_error(path+": unsupported LoRA metadata "+key);
        std::map<std::string,std::pair<const GgufTensorInfo*,const GgufTensorInfo*>> pairs;
        for (size_t i=0;i<gf.shard_count();++i)
            for (const auto& t:gf.shard(i).tensors()) {
                const bool a=t.name.ends_with(".lora_a"), b=t.name.ends_with(".lora_b");
                if (!a && !b) throw std::runtime_error(path+": unsupported adapter tensor "+t.name);
                auto& p=pairs[t.name.substr(0,t.name.size()-7)];
                (a?p.first:p.second)=&t;
            }
        if (pairs.empty()) throw std::runtime_error(path+": empty LoRA adapter");
        number(scale); number(alpha); number(uint64_t(pairs.size()));
        for (const auto& [name,p] : pairs) {
            const auto idx=targets.find(name);
            const auto* weight=base.find_tensor(name);
            if (!weight && name=="output.weight") weight=base.find_tensor("token_embd.weight");
            if (idx==targets.end() || !weight || weight->dims.size()!=2)
                throw std::runtime_error(path+": unsupported target "+name);
            if (!p.first || !p.second) throw std::runtime_error(path+": incomplete LoRA pair "+name);
            const auto& a=*p.first; const auto& b=*p.second;
            // Reader trims trailing singleton dimensions from normal model
            // tensors. Reconstruct [K,1] only when the on-disk rank really
            // was two; an actual 1D tensor is not an adapter matrix.
            auto shape2=[](const GgufTensorInfo& t) {
                auto dims=t.dims;
                if(t.original_rank==2 && dims.size()==1) dims.push_back(1);
                if(t.original_rank!=2) dims.clear();
                return dims;
            };
            const auto ad=shape2(a), bd=shape2(b);
            if (ad.size()!=2 || bd.size()!=2 || ad[0]!=weight->dims[0] ||
                bd[1]!=weight->dims[1] || !ad[1] ||
                ad[1]!=bd[0] || ad[1]>strata::kernels::kLoraMaxRank)
                throw std::runtime_error(path+": incompatible LoRA shape "+name);
            const int64_t rank=ad[1];
            const float effective=alpha==0.0f?scale:scale*alpha/float(rank);
            if (!std::isfinite(effective)) throw std::runtime_error(path+": nonfinite LoRA effective scale");
            str(name); number(a.qtype); number(b.qtype); number(rank); number(effective);
            auto av=factors(gf,a,digest), bv=factors(gf,b,digest);
            for (float v : bv) if (!std::isfinite(v*effective))
                throw std::runtime_error(path+": overflowing scaled LoRA factor");
            if (effective!=0.0f &&
                !result.layers[idx->second].stack(ad[0],bd[1],rank,effective,av,bv))
                throw std::runtime_error(path+": summed LoRA rank exceeds 512 at "+name);
        }
        ++result.count;
    }
    for (const auto& t:result.layers) if (t.rank) {
        ++result.sites;
        result.rank_max=std::max(result.rank_max,int(t.rank));
        result.bytes+=uint64_t(t.a.size()+t.b.size()+8*t.rank)*sizeof(float);
    }
    auto hash=digest.final();
    result.identity.assign(reinterpret_cast<const char*>(hash.data()),hash.size());
    return result;
}
} // namespace muse_lora
} // namespace strata::glimmer
