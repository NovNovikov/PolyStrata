#pragma once

#include "strata/hy4flash_gguf/vision.hpp"
#include <cstdint>
#include <list>
#include <functional>
#include <string>
#include <memory>
#include <vector>
#include <utility>
#include "strata/hy4flash_gguf/cache_diagnostics.hpp"

namespace strata::hy4_flash {

struct ServeState;
struct ControlVectorFile;
class PrefillCheckpointCapture;

// Host images of committed pool-aligned prefixes. A single serving thread owns
// this store. The device allocations remain in place for captured CUDA graphs.
class SemanticConversationCache {
public:
    SemanticConversationCache(int mib, int slots);
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn,
               const ImageSpans& live_images={},const ImageSpans& prompt_images={},
               CacheDiagnostics* diagnostics=nullptr);
    enum class RingKind { system, prompt, turn_end };
    // Small ring-only donors are independent of the full RAM cache quota.
    // They never supply sparse KV/index rows, only those of identical live ancestry.
    bool checkpoint_rings(const ServeState&, int pos, const std::vector<int32_t>&,
                          const ImageSpans&, RingKind);
    bool has_system_checkpoint_for(const std::vector<int32_t>&, int pos) const;
    void clear();
    size_t parked_count() const { return entries_.size(); }
    size_t used_bytes() const { return used_; }
    size_t evictions() const { return evictions_; }

private:
    struct Image {
        std::vector<int32_t> ids;
        ImageSpans images;
        std::unique_ptr<unsigned char[]> rows;
        std::unique_ptr<unsigned char[]> rings;
        std::vector<std::pair<int,int>> coverage; // exact positive prefix-depth intervals in captured SWA tags
        size_t bytes = 0;
    };
    struct RingCheckpoint {
        std::vector<int32_t> ids;
        ImageSpans images;
        std::vector<uint8_t> rings;
        std::vector<std::pair<int,int>> coverage;
        std::string identity;
    };
    RingCheckpoint system_rings_, prompt_rings_, turn_rings_;
    void event(const char* name, int tokens) const;
    std::list<Image> entries_;
    size_t budget_, slots_, used_ = 0, evictions_ = 0;
};

// Single-worker disk checkpoint adapter, with bounded transfers and exact committed pool boundaries.
class DiskCheckpoints {
public:
    explicit DiskCheckpoints(const ServeState&);
    ~DiskCheckpoints();
    DiskCheckpoints(const DiskCheckpoints&) = delete;
    bool enabled() const;
    const char* status() const;
    void describe(CacheDiagnostics&) const;
    strata::glimmer::checkpoint::Store* projection_store();
    std::string projection_directory() const;
    void set_picture(const VisionPrompt*);
    void begin_prompt();
    bool needs_tail_publication(const PrefillCheckpointCapture&) const;
    void abort_prompt(CacheDiagnostics* diagnostics=nullptr);
    void prepare_vision(const ServeState&,const std::vector<int32_t>&,
                        const std::vector<int>&,const std::function<bool()>&,CacheDiagnostics* diagnostics=nullptr);
    int restore(const ServeState&, const std::vector<int32_t>&, int live,
                const std::function<bool()>& poll, CacheDiagnostics* diagnostics = nullptr);
    void save_available(const ServeState&, const std::vector<int32_t>&, int live,
                        const std::vector<int>& priority, const std::function<bool()>& poll, CacheDiagnostics* diagnostics = nullptr);
    void save(const ServeState&, const std::vector<int32_t>&, int depth,
              const std::vector<int>& priority, const std::function<bool()>& poll, CacheDiagnostics* diagnostics = nullptr);
    // Plan one native prefill invocation. Interior marks normally do not cut
    // its layer traversal. Return an earlier end only on explicit/bounded
    // legacy fallback. The capture must not outlive this forward invocation.
    int plan_prefill(const ServeState&, const std::vector<int32_t>&, int begin, int end,
                     const std::vector<int>& priority, PrefillCheckpointCapture&, CacheDiagnostics* diagnostics = nullptr);
    void save_prefill(const ServeState&, const std::vector<int32_t>&, int end,
                      const std::vector<int>& priority, PrefillCheckpointCapture&,
                      const std::function<bool()>& poll, CacheDiagnostics* diagnostics = nullptr);
private:
    void save_image(const ServeState&, const std::vector<int32_t>&, int depth,
                    const std::vector<int>& priority, const std::function<bool()>& poll,
                    const PrefillCheckpointCapture*, CacheDiagnostics*);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const char* status_="unconfigured";
    uint64_t quota_bytes_=0;
    size_t quota_files_=0;
};
std::string checkpoint_vector_identity(const ControlVectorFile&);
std::string checkpoint_models_fingerprint(const std::string& model, const std::string& draft, const std::string& vision, const std::string& engram = {}, const std::string& pack = {});
std::string checkpoint_identity(int argc, char** argv, const ServeState&, const std::string& vector_identity);
bool checkpoint_sources_current(const ServeState&);

} // namespace strata::hy4_flash
