#pragma once

#include <cstdint>
#include <list>
#include <functional>
#include <string>
#include <memory>
#include <vector>
#include <utility>

namespace strata::hy4_flash {

struct ServeState;
struct ControlVectorFile;
class PrefillCheckpointCapture;

// Host images of committed pool-aligned prefixes. A single serving thread owns
// this store. The device allocations remain in place for captured CUDA graphs.
class ConversationCache {
public:
    ConversationCache(int mib, int slots);
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn);
    void clear();
    size_t parked_count() const { return entries_.size(); }
    size_t used_bytes() const { return used_; }
    size_t evictions() const { return evictions_; }

private:
    struct Image {
        std::vector<int32_t> ids;
        std::unique_ptr<unsigned char[]> rows;
        std::unique_ptr<unsigned char[]> rings;
        std::vector<std::pair<int,int>> coverage; // exact positive prefix-depth intervals in captured SWA tags
        size_t bytes = 0;
    };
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
    int restore(const ServeState&, const std::vector<int32_t>&, int live,
                const std::function<bool()>& poll);
    void save_available(const ServeState&, const std::vector<int32_t>&, int live,
                        const std::vector<int>& priority, const std::function<bool()>& poll);
    void save(const ServeState&, const std::vector<int32_t>&, int depth,
              const std::vector<int>& priority, const std::function<bool()>& poll);
    // Plan one native prefill invocation. Interior marks normally do not cut
    // its layer traversal. Return an earlier end only on explicit/bounded
    // legacy fallback. The capture must not outlive this forward invocation.
    int plan_prefill(const ServeState&, const std::vector<int32_t>&, int begin, int end,
                     const std::vector<int>& priority, PrefillCheckpointCapture&);
    void save_prefill(const ServeState&, const std::vector<int32_t>&, int end,
                      const std::vector<int>& priority, const PrefillCheckpointCapture&,
                      const std::function<bool()>& poll);
private:
    void save_image(const ServeState&, const std::vector<int32_t>&, int depth,
                    const std::vector<int>& priority, const std::function<bool()>& poll,
                    const PrefillCheckpointCapture*);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
std::string checkpoint_vector_identity(const ControlVectorFile&);
std::string checkpoint_models_fingerprint(const std::string& model, const std::string& draft, const std::string& vision);
std::string checkpoint_identity(int argc, char** argv, const ServeState&, const std::string& vector_identity);

} // namespace strata::hy4_flash
