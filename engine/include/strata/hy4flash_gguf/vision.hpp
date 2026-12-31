#pragma once

#include <cstdint>
#include <array>
#include <algorithm>
#include <functional>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer::checkpoint { class Store; }

namespace strata::hy4_flash {

enum class VisionMode : int {
    Auto = 0,   // GPU when live or borrowable VRAM covers the encoder; otherwise CPU
    Cpu  = 1,   // Always run SigLIP2 vision encoder on CPU (0 VRAM for weights & ViT)
    Gpu  = 2,   // Always run SigLIP2 vision encoder on GPU
};

struct VisionLendHooks {
    std::function<bool(size_t)> borrow;
    std::function<void()> restore;
};

const char* vision_mode_name(VisionMode m);
bool parse_vision_mode(const char* s, VisionMode& out);
VisionMode resolve_vision_mode(VisionMode requested);

// The KV and causal positions stay sequential. Only the RoPE angles use these
// three device planes, with a constant position offset after the prompt.
struct ImageRope {
    const int32_t* axes = nullptr;
    int length = 0;
    int delta = 0;
};

// Compatibility view for upstream three-tier session parking. Semantic mode
// uses the full SHA-256 ImageSpans, not this legacy 64-bit key.
struct ImageSpanHash {
    int start=0,rows=0;uint64_t hash=0;
    std::array<uint8_t,32> digest{};
    bool operator==(const ImageSpanHash&) const = default;
};
struct ImageSpan {
    int begin=0,end=0;
    std::array<uint8_t,32> digest{};
    bool operator==(const ImageSpan&) const = default;
};
using ImageSpans = std::vector<ImageSpan>;
using VisionPoll = std::function<bool()>;
// Conservative exact boundary for both live and parked state. Do not
// authorize a partial image or a same-sized different placeholder span.
inline int matching_image_prefix(int common,const ImageSpans& a,const ImageSpans& b) {
    std::size_t i=0;
    for(;i<a.size()&&i<b.size();++i) {
        const int boundary=std::min(a[i].begin,b[i].begin);
        if(common<=boundary)return common;
        if(a[i]!=b[i] || common<a[i].end)return boundary;
    }
    if(i<a.size()&&common>a[i].begin)return a[i].begin;
    if(i<b.size()&&common>b[i].begin)return b[i].begin;
    return common;
}
inline int image_boundary(int depth,const ImageSpans& images) {
    for(const auto& im:images) {
        if(depth<=im.begin)break;
        if(depth<im.end)return im.begin;
    }
    return depth;
}
struct VisionPrompt {
    virtual ~VisionPrompt() = default;
    ImageRope rope;
    std::vector<uint8_t> image_mask;
    ImageSpans spans;
    std::vector<ImageSpanHash> image_hashes;
    // Counts from the actual bounded preparation, never pixel/digest contents.
    int prepared_encoded=-1,prepared_ram_hits=-1,prepared_disk_hits=-1,
        prepared_retained_spill=-1,prepared_duplicates=-1;
    // Keep exact rows needed by the chosen restart mark under the same
    // Store quota and lock as the KV snapshot.
    virtual bool persist(strata::glimmer::checkpoint::Store&,const std::string&,int,uint64_t,
                         const std::string&,std::vector<std::string>&,uint64_t&,const VisionPoll&,
                         const std::vector<std::string>&) const {return spans.empty();}
    virtual bool working_set(int,uint64_t& bytes,size_t& count) const {bytes=0;count=0;return spans.empty();}
    virtual bool compatible(strata::glimmer::checkpoint::Store&,int) const {return spans.empty();}
    virtual void embed(float* state, int base, int count, void* stream) = 0;
};

bool probe_vision(const std::string& shard, std::string& error);
std::unique_ptr<VisionPrompt> encode_pictures(const std::string&,const std::string&,const std::vector<int32_t>&,std::string&,VisionMode=VisionMode::Auto, std::size_t headroom=0, const VisionPoll& poll={}, bool retain=true, const std::string& context={}, const std::string& disk_dir={},uint64_t disk_bytes=0,strata::glimmer::checkpoint::Store* borrowed=nullptr,const VisionLendHooks& lend={});

class VisionCache {
public:
    explicit VisionCache(uint64_t ram_bytes=uint64_t{512}<<20);
    ~VisionCache();
    VisionCache(const VisionCache&)=delete;
    std::unique_ptr<VisionPrompt> prepare(const std::string& shard,const std::string& file,
        const std::vector<int32_t>& ids,const std::string& context,std::string& error,VisionMode,
        std::size_t headroom,const std::string& disk_dir,uint64_t disk_bytes,size_t disk_count,
        strata::glimmer::checkpoint::Store* borrowed,const VisionPoll&,bool retain,const VisionLendHooks& lend={});
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};

// Internal CPU SigLIP2 vision encoder entry point (0 VRAM).
struct CpuPictureInput {
    int width = 0;
    int height = 0;
    const unsigned char* rgb = nullptr;
    int rows() const { return (height / 32) * (width / 32 + 1); }
};

class CpuVisionEncoder {
public:
    virtual ~CpuVisionEncoder()=default;
    virtual bool encode(const CpuPictureInput&,std::vector<float>&,std::string&,const VisionPoll&)=0;
};
std::unique_ptr<CpuVisionEncoder> make_cpu_vision_encoder(const std::string&,std::string&);
bool encode_pictures_cpu(const std::string& shard, const std::vector<CpuPictureInput>& images,
                         std::vector<float>& out_rows, std::string& error);

}  // namespace strata::hy4_flash
