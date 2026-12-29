#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/swa_coverage.hpp"
#include "strata/hy4flash_gguf/prefill_checkpoint.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/control_vector.hpp"

#include "../glimmer/glimmer_checkpoint.hpp"
#include <strata/artifact/gguf_split.hpp>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <filesystem>
#include <thread>
#ifndef _WIN32
#include <sys/stat.h>
extern char** environ;
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int shared_prefix(const std::vector<int32_t>& ids, const std::vector<int32_t>& prompt, int limit) {
    const int end = std::min({int(ids.size()), int(prompt.size()), limit});
    return int(std::mismatch(ids.begin(), ids.begin() + end, prompt.begin()).first - ids.begin());
}

struct Region {
    void* device;
    size_t bytes_per_group;
};

struct RingRegion {
    void* device;
    size_t bytes;
    bool is_pos = false;
};

void append_regions(std::vector<Region>& out, std::vector<RingRegion>& rings, KvCache& kv,
                    IndexerCache* idx, int group) {
    // A token's rows are contiguous in every format, the Q8_0 latent's scales included, so a group of
    // tokens is `group` rows. Bounded SWA ring blocks store all physical ring slots plus ring_kv_pos.
    const int format = kv_format(kv);
    const size_t lat_rb = kv_cache_lat_row_bytes(kv.kv_lora, format);
    const size_t pe_rb = kv_cache_pe_row_bytes(kv.n_rot, format);
    for (int b = 0; b < kv.n_blocks; ++b) {
        if (kv.block_is_ring(b)) {
            const size_t cap = size_t(kv.capacity_of(b));
            rings.push_back({kv.kv_cmpr[size_t(b)], cap * lat_rb, false});
            rings.push_back({kv.k_pe[size_t(b)], cap * pe_rb, false});
            rings.push_back({kv.ring_kv_pos[size_t(b)], cap * sizeof(int32_t), true});
        } else {
            out.push_back({kv.kv_cmpr[size_t(b)], size_t(group) * lat_rb});
            out.push_back({kv.k_pe[size_t(b)], size_t(group) * pe_rb});
        }
    }
    if (idx) {
        if (group != idx->kpool) throw std::logic_error("incompatible hy4-flash indexer pool size");
        for (void* p : idx->pooled) out.push_back({p, size_t(idx->key_dim) * sizeof(float)});
    }
}

void set_position(KvCache& kv, IndexerCache* idx, int position) {
    checked(cudaStreamSynchronize(nullptr));
    kv.rb_base = -1;
    kv.rb_count = 0;
    if (!idx) {kv.len=position;return;}
    idx->valid_pos = position;
    idx->n_pool = position / idx->kpool;
    idx->carry = 0;
    idx->verify_base = -1;
    idx->verify_tokens = 0;
    const int counters[] = {0, idx->n_pool};
    checked(cudaMemcpy(idx->counters, counters, sizeof counters, cudaMemcpyHostToDevice));
    checked(cudaStreamSynchronize(nullptr));
    kv.len=position;
}
} // namespace

ConversationCache::ConversationCache(int mib, int slots)
    : budget_(size_t(mib) << 20), slots_(slots) {}

void ConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void ConversationCache::clear() {
    entries_.clear();
    used_ = 0;
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn) {
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    int available = std::min(int(live.size()), s.cache->len);
    if(target_idx)available=std::min(available,target_idx->valid_pos);
    if(s.mtp)available=std::min(available,s.mtp->position());
    const int common = shared_prefix(live, prompt, available);
    const int last = int(prompt.size()) - 1; // replay last prompt token for logits
    const bool has_rings = s.cache->has_rings();
    const bool draft_rings = s.mtp && s.mtp->kv_cache().has_rings();
    if(available>0 && (has_rings || draft_rings))checked(own::device_sync());
    SwaCoverage live_coverage,draft_coverage;
    if(!swa_read_coverage(*s.cache,available,live_coverage))throw std::runtime_error("SWA live tag read failed");
    if(draft_rings) {
        if(!swa_read_coverage(s.mtp->kv_cache(),available,draft_coverage))throw std::runtime_error("SWA draft tag read failed");
        live_coverage=swa_intersect(live_coverage,draft_coverage);
    }
    int best=swa_best_depth(live_coverage,std::min(common,last),group);

    auto finalize_live_rings = [&] {
        const auto truncate=[&](KvCache& kv) {
            if(!kv.has_rings())return;
            if(best==0 && kv.len>0) {
                if(!kv_cache_reset(kv,nullptr))throw std::runtime_error("kv_cache_reset failed");
            } else if(best>0 && best<kv.len && !kv_cache_swa_truncate(kv,best,nullptr))
                throw std::runtime_error("kv_cache_swa_truncate failed");
        };
        truncate(*s.cache);
        if(draft_rings)truncate(s.mtp->kv_cache());
        if(has_rings || draft_rings)checked(cudaStreamSynchronize(nullptr));
    };

    if (!slots_ || !budget_) {
        finalize_live_rings();
        return best;
    }

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int n = swa_best_depth(it->coverage, shared_prefix(it->ids, prompt, last),group);
        if (n > best) {
            best = n;
            donor = it;
        }
    }
    int capture = swa_best_depth(live_coverage,available,group);
    if (keep_turn && donor == entries_.end() && common >= capture) capture = 0;
    // Skip re-parking when an identical prefix image is already parked.
    if (capture > 0) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (int(it->ids.size()) == capture && it->coverage == swa_intersect(live_coverage,{{1,capture}}) &&
                std::equal(it->ids.begin(), it->ids.end(), live.begin())) {
                if (it != donor) entries_.splice(entries_.end(), entries_, it);
                capture = 0;
                break;
            }
        }
    }
    if (!capture && donor == entries_.end()) {
        finalize_live_rings();
        return best;
    }

    std::vector<Region> regions;
    std::vector<RingRegion> ring_regions;
    append_regions(regions, ring_regions, *s.cache, target_idx, group);
    if (s.mtp) {
        append_regions(regions, ring_regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        // Row zero is always zero. Hidden row n conditions the draft at n.
        regions.push_back({hidden + s.g->hidden_dim, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;
    const size_t groups = capture / group;
    const size_t need = groups * group_bytes + ring_bytes + size_t(capture) * sizeof(int32_t);

    // Copy-on-restore: keep the donor parked in entries_ (promoted to MRU) so a sub-agent or
    // title request sharing a prefix never evicts the main chat's parked image.
    size_t donor_bytes = 0;
    size_t donor_slots = 0;
    if (donor != entries_.end()) {
        entries_.splice(entries_.end(), entries_, donor);
        donor_bytes = donor->bytes;
        donor_slots = 1;
    }
    bool park = capture > 0 && donor_slots < slots_ && need <= budget_ - donor_bytes;
    if (park || donor != entries_.end()) checked(strata::hy4_flash::own::device_sync());
    if (park) {
        while (!entries_.empty() && entries_.begin() != donor &&
               (entries_.size() >= slots_ || used_ + need > budget_)) {
            used_ -= entries_.front().bytes;
            entries_.pop_front();
            ++evictions_;
        }
        park = entries_.size() < slots_ && used_ + need <= budget_ &&
               strata::core::conversation_memory_admit(strata::core::available_host_bytes(), need, 0);
    }
    if (park) {
        try {
            Image image;
            image.bytes = need;
            image.coverage = swa_intersect(live_coverage,{{1,capture}});
            image.ids.assign(live.begin(), live.begin() + capture);
            if (groups * group_bytes > 0) {
                image.rows.reset(new unsigned char[groups * group_bytes]);
                auto* dst = image.rows.get();
                for (const auto& region : regions) {
                    const size_t n = groups * region.bytes_per_group;
                    checked(cudaMemcpy(dst, region.device, n, cudaMemcpyDeviceToHost));
                    dst += n;
                }
            }
            if (ring_bytes > 0) {
                image.rings.reset(new unsigned char[ring_bytes]);
                auto* dst = image.rings.get();
                for (const auto& ring : ring_regions) {
                    checked(cudaMemcpy(dst, ring.device, ring.bytes, cudaMemcpyDeviceToHost));
                    if (ring.is_pos) {
                        auto* pos = reinterpret_cast<int32_t*>(dst);
                        const size_t count = ring.bytes / sizeof(int32_t);
                        for (size_t i = 0; i < count; ++i)
                            if (pos[i] >= capture) pos[i] = KvCache::kInvalidPos;
                    }
                    dst += ring.bytes;
                }
            }
            entries_.push_back(std::move(image));
            used_ += need;
            event("parked", capture);
        } catch (const std::bad_alloc&) {
            event("skipped", capture);
        }
    } else if (capture) {
        event("skipped", capture);
    }

    if (donor != entries_.end()) {
        const Image& image = *donor;
        const size_t stored_groups = image.ids.size() / group;
        if (image.rows) {
            const auto* src = image.rows.get();
            for (const auto& region : regions) {
                checked(cudaMemcpy(region.device, src, size_t(best / group) * region.bytes_per_group,
                                   cudaMemcpyHostToDevice));
                src += stored_groups * region.bytes_per_group;
            }
        }
        if (image.rings && ring_bytes > 0) {
            const auto* src = image.rings.get();
            for (const auto& ring : ring_regions) {
                checked(cudaMemcpy(ring.device, src, ring.bytes, cudaMemcpyHostToDevice));
                src += ring.bytes;
            }
            if(best<int(image.ids.size())) {
                if(!kv_cache_swa_truncate(*s.cache,best,nullptr) ||
                   (draft_rings && !kv_cache_swa_truncate(s.mtp->kv_cache(),best,nullptr)))
                    throw std::runtime_error("kv_cache_swa_truncate failed");
                checked(cudaStreamSynchronize(nullptr));
            }
        }
        set_position(*s.cache, target_idx, best);
        if (s.mtp) {
            set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
            s.mtp->forget_speculation();
        }
        event("restored", best);
    } else {
        finalize_live_rings();
    }
    return best;
}
namespace cp = strata::glimmer::checkpoint;
namespace {
std::string shard_identity(const std::string& path) {
#ifdef _WIN32
    const auto p = std::filesystem::u8path(path);
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    BY_HANDLE_FILE_INFORMATION stat{};
    FILE_BASIC_INFO basic{};
    const bool ok = GetFileInformationByHandle(h, &stat) &&
        GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof(basic));
    CloseHandle(h);
    if (!ok) return {};
    cp::NumericalIdentity id;
    id.numbers(stat.dwVolumeSerialNumber, stat.nFileIndexHigh, stat.nFileIndexLow,
               stat.nFileSizeHigh, stat.nFileSizeLow, basic.LastWriteTime.QuadPart, basic.ChangeTime.QuadPart);
#else
    struct stat stat{};
    if (::stat(path.c_str(), &stat) != 0 || !S_ISREG(stat.st_mode)) return {};
    cp::NumericalIdentity id;
    id.numbers(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtim.tv_sec, stat.st_mtim.tv_nsec,
               stat.st_ctim.tv_sec, stat.st_ctim.tv_nsec);
#endif
    return id.bytes;
}
struct Range { const void* p; uint64_t size; bool host = false; };
std::vector<Range> checkpoint_ranges(const ServeState& s, int depth,
                                     const PrefillCheckpointCapture* capture = nullptr) {
    auto* idx = forward_indexer(*s.fo->dense);
    const int group = std::max(1, s.g->idx_kpool);
    std::vector<Region> rows; std::vector<RingRegion> rings;
    append_regions(rows, rings, *s.cache, idx, group);
    std::vector<Range> out;
    for (auto r : rows) out.push_back({r.device, uint64_t(depth / group) * r.bytes_per_group});
    if (capture) {
        const auto image = capture->image(depth);
        size_t expected = 0;
        for (auto r : rings) expected += r.bytes;
        if (image.size() != expected) throw std::logic_error("checkpoint captured ring layout mismatch");
        if (!image.empty()) out.push_back({image.data(), image.size(), true});
    } else {
        for (auto r : rings) out.push_back({r.device, r.bytes});
    }
    return out;
}
uint64_t total(const std::vector<Range>& ranges) {
    uint64_t n = 0;
    for (const auto& r : ranges) {
        if (r.size > cp::kMaxFile - n) throw std::runtime_error("checkpoint payload too large");
        n += r.size;
    }
    return n;
}
bool transfer(const std::vector<Range>& ranges, uint64_t at, uint8_t* bytes, size_t n, bool upload) {
    for (auto r : ranges) {
        if (at >= r.size) { at -= r.size; continue; }
        size_t take = std::min<uint64_t>(n, r.size - at);
        const auto* src = static_cast<const uint8_t*>(r.p) + at;
        if (r.host) {
            if (upload) throw std::logic_error("checkpoint upload cannot target a capture");
            std::memcpy(bytes, src, take);
        } else {
            const auto status = upload ? cudaMemcpy(const_cast<uint8_t*>(src), bytes, take, cudaMemcpyHostToDevice)
                                       : cudaMemcpy(bytes, src, take, cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        n -= take; bytes += take; at = 0;
        if (!n) return true;
    }
    return n == 0;
}
} // namespace

std::string checkpoint_vector_identity(const ControlVectorFile& file) {
    cp::Sha256 hash;
    hash.update(&file.scale,sizeof(file.scale));
    for (const auto& layer : file.basis) {
        const auto n=uint64_t(layer.size()); hash.update(&n,sizeof(n));
        if (n) hash.update(layer.data(),layer.size()*sizeof(float));
    }
    const auto digest=hash.final();
    return std::string(reinterpret_cast<const char*>(digest.data()),digest.size());
}

std::string checkpoint_models_fingerprint(const std::string& model,const std::string& draft,const std::string& vision) {
    cp::NumericalIdentity id;
    for (const auto& file : {model,draft,vision}) {
        id.string(file);
        if (file.empty()) continue;
        for (const auto& shard : gguf_split_paths(file)) {
            auto f=shard_identity(shard);
            if (f.empty()) return {};
            id.string(f);
        }
    }
    return id.bytes;
}

std::string checkpoint_identity(int argc, char** argv, const ServeState& s, const std::string& vector_identity) {
    cp::NumericalIdentity id;
    id.string("hy4-semantic-v1");
    auto exe = cp::executable_identity();
    if (exe.empty()) return {};
    id.string(exe);
    // Exact opened-file identity, not a read of every expert page.
    if (s.checkpoint_model_identity.empty()) return {};
    id.string(s.checkpoint_model_identity);
    id.string(vector_identity);
    id.string(s.control_vector_layers);
    id.string(std::to_string(s.control_vector_scale));
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--hy4-checkpoint-dir" || flag == "--hy4-checkpoint-mib" || flag == "--hy4-checkpoint-count") { ++i; continue; }
        id.string(flag);
    }
    const char* const keys[] = {
        "CUBLAS_WORKSPACE_CONFIG",
        "CUDA_DISABLE_PTX_JIT",
        "CUDA_FORCE_PTX_JIT",
        "CUDA_MODULE_LOADING",
        "CUDA_VISIBLE_DEVICES",
        "HY4_FLASH_ASYNC_ABORT_EPOCH",
        "HY4_FLASH_ASYNC_ABORT_LAYER",
        "HY4_FLASH_ASYNC_ALLOW_PDL",
        "HY4_FLASH_ASYNC_PARALLEL_PIPELINE",
        "HY4_FLASH_ASYNC_PRODUCER_ABORT_PLANE",
        "HY4_FLASH_CAUSAL_DIRECT_MMAP",
        "HY4_FLASH_CAUSAL_SLOT_GUARD",
        "HY4_FLASH_CPU_DIAG_DIR",
        "HY4_FLASH_DEVICE_PLAN_STATS",
        "HY4_FLASH_DIRECT_CONTEXT",
        "HY4_FLASH_LOGITS_DIR",
        "HY4_FLASH_ROUTING_DUMP",
        "NVIDIA_TF32_OVERRIDE",
        "STRATA_DF_PDL",
        "STRATA_EXCHANGE_ROTATE",
        "STRATA_HY4_FLASH_3STREAM_DMA",
        "STRATA_HY4_FLASH_ASYNC_COMPACT_MISS",
        "STRATA_HY4_FLASH_ASYNC_DEVICE_PLAN",
        "STRATA_HY4_FLASH_ASYNC_MOE",
        "STRATA_HY4_FLASH_ASYNC_ROUTER_PUBLISH",
        "STRATA_HY4_FLASH_ASYNC_SHARED_EARLY",
        "STRATA_HY4_FLASH_ASYNC_SHARED_STREAM",
        "STRATA_HY4_FLASH_ASYNC_SINGLE_PHASE",
        "STRATA_HY4_FLASH_ATTN_FUSE_DECODE",
        "STRATA_HY4_FLASH_ATTN_GATHER",
        "STRATA_HY4_FLASH_ATTN_HEADS",
        "STRATA_HY4_FLASH_ATTN_MMA",
        "STRATA_HY4_FLASH_ATTN_MMA_PREC",
        "STRATA_HY4_FLASH_ATTN_MMA_PREC_PREFILL",
        "STRATA_HY4_FLASH_ATTN_SKIP",
        "STRATA_HY4_FLASH_ATTN_SPLIT",
        "STRATA_HY4_FLASH_CAPTURE_ATTN_ONLY",
        "STRATA_HY4_FLASH_CAPTURE_PROBE",
        "STRATA_HY4_FLASH_COMPACT_PAIR_GU",
        "STRATA_HY4_FLASH_CPU_CACHE_FIRST",
        "STRATA_HY4_FLASH_CPU_DIRECT_PARTS",
        "STRATA_HY4_FLASH_CPU_EXPLORE",
        "STRATA_HY4_FLASH_CPU_FIT",
        "STRATA_HY4_FLASH_CPU_IQ_SIMD",
        "STRATA_HY4_FLASH_CPU_MISS_MAX",
        "STRATA_HY4_FLASH_CPU_PCIE_GUARD",
        "STRATA_HY4_FLASH_CPU_SPLIT",
        "STRATA_HY4_FLASH_CPU_TIER",
        "STRATA_HY4_FLASH_CPU_WORKERS",
        "STRATA_HY4_FLASH_DENSE_ARENA",
        "STRATA_HY4_FLASH_DENSE_ARENA_FAIL_STAGE",
        "STRATA_HY4_FLASH_DENSE_ARENA_FAIL_TAKE",
        "STRATA_HY4_FLASH_DENSE_MMQ",
        "STRATA_HY4_FLASH_DENSE_Q8",
        "STRATA_HY4_FLASH_DEVICE_ACCEPT",
        "STRATA_HY4_FLASH_DEVICE_CONTINUE",
        "STRATA_HY4_FLASH_DEVICE_EPOCH",
        "STRATA_HY4_FLASH_DEVICE_LOOP",
        "STRATA_HY4_FLASH_DFLY_DRAFT_GRAPH",
        "STRATA_HY4_FLASH_DFLY_FUSE_LC",
        "STRATA_HY4_FLASH_DFLY_GATE",
        "STRATA_HY4_FLASH_DFLY_GATE_FORK",
        "STRATA_HY4_FLASH_DFLY_GRAPH",
        "STRATA_HY4_FLASH_DFLY_LOG",
        "STRATA_HY4_FLASH_DFLY_MOE_CHECK",
        "STRATA_HY4_FLASH_DFLY_MOE_LOOP",
        "STRATA_HY4_FLASH_DFLY_MOE_WIDE",
        "STRATA_HY4_FLASH_DFLY_MOE_WINDOW",
        "STRATA_HY4_FLASH_DFLY_NO_WINDOW",
        "STRATA_HY4_FLASH_DFLY_PQ_CHECK",
        "STRATA_HY4_FLASH_DFLY_PQ_LOOP",
        "STRATA_HY4_FLASH_DIRECT_SWAP",
        "STRATA_HY4_FLASH_ELASTIC",
        "STRATA_HY4_FLASH_ENGRAM_IO",
        "STRATA_HY4_FLASH_ENGRAM_STATS",
        "STRATA_HY4_FLASH_ENGRAM_THREADS",
        "STRATA_HY4_FLASH_EXPERT_HOST_GIB",
        "STRATA_HY4_FLASH_F32_DENSE",
        "STRATA_HY4_FLASH_FUSED_ATTN",
        "STRATA_HY4_FLASH_FUSED_CHECK",
        "STRATA_HY4_FLASH_FUSED_GU_SWIGLU",
        "STRATA_HY4_FLASH_FUSED_HC_PRE",
        "STRATA_HY4_FLASH_FUSED_LAUNCH",
        "STRATA_HY4_FLASH_FUSED_NORM_QUANT",
        "STRATA_HY4_FLASH_GEMM_SITES",
        "STRATA_HY4_FLASH_GEMM_T",
        "STRATA_HY4_FLASH_GPU_MISS_FRAC",
        "STRATA_HY4_FLASH_GPU_SAMPLE",
        "STRATA_HY4_FLASH_GRAPHS",
        "STRATA_HY4_FLASH_GROUPED_MMQ",
        "STRATA_HY4_FLASH_HOT_CACHE",
        "STRATA_HY4_FLASH_HOT_CPU_COLD_FIRST",
        "STRATA_HY4_FLASH_IDX_FAST",
        "STRATA_HY4_FLASH_IDX_TC",
        "STRATA_HY4_FLASH_INDEXER",
        "STRATA_HY4_FLASH_KV",
        "STRATA_HY4_FLASH_KV_F32",
        "STRATA_HY4_FLASH_MOE_MMQ",
        "STRATA_HY4_FLASH_MOE_TILE_OPT",
        "STRATA_HY4_FLASH_MTP_CACHE_ONLY",
        "STRATA_HY4_FLASH_MTP_CPU_EXPERTS",
        "STRATA_HY4_FLASH_MTP_DUMP",
        "STRATA_HY4_FLASH_MTP_GRAPH",
        "STRATA_HY4_FLASH_MTP_HOST_EXPERTS",
        "STRATA_HY4_FLASH_MTP_Q8",
        "STRATA_HY4_FLASH_NO_REUSE",
        "STRATA_HY4_FLASH_OFFLOAD_STATS",
        "STRATA_HY4_FLASH_PEER_ASYNC_SYNC",
        "STRATA_HY4_FLASH_PEER_ATTN_TP",
        "STRATA_HY4_FLASH_PEER_COMPUTE",
        "STRATA_HY4_FLASH_PEER_DENSE_TP",
        "STRATA_HY4_FLASH_PEER_DEVICE",
        "STRATA_HY4_FLASH_PEER_GRAPHS",
        "STRATA_HY4_FLASH_PEER_LM_TP",
        "STRATA_HY4_FLASH_PEER_MAX_LAYERS",
        "STRATA_HY4_FLASH_PEER_OVERLAP",
        "STRATA_HY4_FLASH_PEER_PROMOTE_HITS",
        "STRATA_HY4_FLASH_PEER_RESERVE_MIB",
        "STRATA_HY4_FLASH_PEER_SHEXP_TP",
        "STRATA_HY4_FLASH_PEER_STREAM_MOE",
        "STRATA_HY4_FLASH_PEER_TIER",
        "STRATA_HY4_FLASH_PEER_TOKEN_GRAPH",
        "STRATA_HY4_FLASH_PEER_VRAM_GIB",
        "STRATA_HY4_FLASH_PHASES",
        "STRATA_HY4_FLASH_PIN_ANON_SHADOW",
        "STRATA_HY4_FLASH_PIN_EXPERT_MMAP",
        "STRATA_HY4_FLASH_PREFILL_ADMIT",
        "STRATA_HY4_FLASH_PREFILL_AUTO_MAX",
        "STRATA_HY4_FLASH_PREFILL_BORROW",
        "STRATA_HY4_FLASH_PREFILL_BORROW_MIN_TOKENS",
        "STRATA_HY4_FLASH_PREFILL_CHUNK",
        "STRATA_HY4_FLASH_PREFILL_DIRECT_DMA",
        "STRATA_HY4_FLASH_PREFILL_GROUP_ROWS",
        "STRATA_HY4_FLASH_PREFILL_HOST_ASYNC",
        "STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR",
        "STRATA_HY4_FLASH_PREFILL_LEND_PCT",
        "STRATA_HY4_FLASH_PREFILL_LM_ASYNC",
        "STRATA_HY4_FLASH_PREFILL_LM_PINGPONG",
        "STRATA_HY4_FLASH_PREFILL_LM_R",
        "STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ",
        "STRATA_HY4_FLASH_PREFILL_PIPELINE",
        "STRATA_HY4_FLASH_PREFILL_PREWARM",
        "STRATA_HY4_FLASH_PREFILL_QUANT_REUSE",
        "STRATA_HY4_FLASH_PREFILL_RESIDENT_MMQ",
        "STRATA_HY4_FLASH_PREFILL_ROW_PLAN",
        "STRATA_HY4_FLASH_PREFILL_ROW_SCATTER",
        "STRATA_HY4_FLASH_PREFILL_SUPERCHUNK",
        "STRATA_HY4_FLASH_PREFILL_SUPER_MOE",
        "STRATA_HY4_FLASH_PREFILL_VERIFY_RESTORE",
        "STRATA_HY4_FLASH_REFERENCE_ENGRAM",
        "STRATA_HY4_FLASH_REFERENCE_MIX",
        "STRATA_HY4_FLASH_REFERENCE_ROUTER",
        "STRATA_HY4_FLASH_RESIDENT_DIRECT_DMA",
        "STRATA_HY4_FLASH_RESIDENT_PAIR_GU",
        "STRATA_HY4_FLASH_RESIDENT_PLANE_STREAMS",
        "STRATA_HY4_FLASH_RESIDENT_STRIPES",
        "STRATA_HY4_FLASH_SEL_DIAG",
        "STRATA_HY4_FLASH_SHEXP_STREAM",
        "STRATA_HY4_FLASH_SKIP_IDLE_MISS",
        "STRATA_HY4_FLASH_SKIP_LAST_FFN",
        "STRATA_HY4_FLASH_SORT_SAMPLE",
        "STRATA_HY4_FLASH_SPLIT_CHECK",
        "STRATA_HY4_FLASH_SWA_RING",
        "STRATA_HY4_FLASH_TOKEN_GRAPH",
        "STRATA_HY4_FLASH_UNIFIED_STARTUP",
        "STRATA_HY4_FLASH_VERIFY_DECODE_EQUIVALENT",
        "STRATA_HY4_FLASH_VERIFY_DIRECT_DMA",
        "STRATA_HY4_FLASH_VERIFY_GRAPH",
        "STRATA_HY4_FLASH_VERIFY_GRAPH_MAX_NT",
        "STRATA_HY4_FLASH_VERIFY_HEADS",
        "STRATA_HY4_FLASH_VERIFY_HEADS_MULTI",
        "STRATA_HY4_FLASH_VERIFY_PER_QUERY",
        "STRATA_HY4_FLASH_VERIFY_PQ_MERGED",
        "STRATA_HY4_FLASH_VERIFY_SHARD2",
        "STRATA_HY4_FLASH_WINDOW",
        "STRATA_HY4_FLASH_WINDOW_GRAPH",
        "STRATA_NUMA_POOL",
        "STRATA_NUMA_SPLIT",
        "STRATA_PGEMM_DENSE_INT8",
        "STRATA_POISON_SCRATCH",
        "STRATA_POOL_SPIN_US",
        "STRATA_POOL_UMWAIT",
        "STRATA_POOL_UMWAIT_C02",
        "STRATA_POOL_UMWAIT_ESC",
        "STRATA_TEST_SYSFS_ROOT",
    };
    for (auto key : keys) {
        id.string(key);
        const auto* v = std::getenv(key); id.number(v != nullptr);
        if (v) id.string(v);
    }
    // Also cover flags accessed through a runtime helper rather than a literal getenv call,
    // including new HY4 demux/capture/window kernels without needing to enumerate them by hand.
    std::vector<std::string> hy4_env;
#ifdef _WIN32
    char** variables=_environ;
#else
    char** variables=::environ;
#endif
    for (auto v=variables;v && *v;++v) {
        const std::string one=*v;
        if (one.starts_with("STRATA_HY4_") || one.starts_with("HY4_FLASH_") || one.starts_with("STRATA_DF_"))
            hy4_env.push_back(one);
    }
    std::sort(hy4_env.begin(),hy4_env.end());
    for (const auto& e : hy4_env) id.string(e);
    cudaDeviceProp prop{};
    int device=0, driver=0, runtime=0;
    if (cudaGetDevice(&device)!=cudaSuccess || cudaGetDeviceProperties(&prop,device)!=cudaSuccess ||
        cudaDriverGetVersion(&driver)!=cudaSuccess || cudaRuntimeGetVersion(&runtime)!=cudaSuccess) return {};
    id.string(std::string(prop.uuid.bytes, sizeof(prop.uuid.bytes)));
    id.numbers(driver, runtime, cublasLtGetVersion(), prop.major, prop.minor, prop.multiProcessorCount,
               s.cache->format, s.cache->kv_lora, s.cache->n_rot, s.cache->max_tokens, s.cache->swa_window,
               s.g->idx_key_dim, s.g->idx_kpool, s.fo->dense_q8, s.fo->expert_vram_bytes, prefill_chunk_max(),
               prop.totalGlobalMem, s.fo->dense->tier_slots, s.fo->dense->tier_bytes,
               s.fo->resident_experts, s.fo->resident_experts_full_ram, std::thread::hardware_concurrency());
    for (int b=0;b<s.cache->n_blocks;++b) id.numbers(s.cache->capacity_of(b), s.cache->block_is_ring(b));
    return id.bytes.size() <= cp::kMaxIdentity ? id.bytes : std::string{};
}

struct DiskCheckpoints::Impl {
    Impl(const ServeState& s): store(std::filesystem::u8path(s.checkpoint_dir) / "strata-hy4-v1",
        uint64_t(s.checkpoint_mib) << 20, s.checkpoint_count), identity(s.checkpoint_identity),
        model_identity(s.checkpoint_model_identity) {}
    cp::Store store;
    std::string identity,model_identity;
    bool valid=true;
    bool verify(const ServeState& s) {
        if (!valid) return false;
        try {
            valid=checkpoint_models_fingerprint(*s.gguf,s.dfly_model?*s.dfly_model:std::string{},s.vision_shard)==model_identity;
        } catch(...) { valid=false; }
        if(!valid) std::fprintf(stderr,"HY4_CHECKPOINT disabled: model/draft/projector changed while loaded\n");
        return valid;
    }
};
DiskCheckpoints::DiskCheckpoints(const ServeState& s) {
    if (s.checkpoint_dir.empty() || !s.checkpoint_mib || !s.checkpoint_count) return;
    if (const char* off=std::getenv("STRATA_HY4_FLASH_NO_REUSE"); off && *off=='1') {
        std::fprintf(stderr,"HY4_CHECKPOINT disabled: STRATA_HY4_FLASH_NO_REUSE\n"); return;
    }
    if (s.checkpoint_identity.empty() || s.checkpoint_model_identity.empty() || s.mtp || s.cache->elastic || s.fo->gpu_mode || own::peer_device()>=0 || !s.pack->empty()) {
        std::fprintf(stderr, "HY4_CHECKPOINT disabled: requires identifiable GGUF, single GPU, fixed KV reserve, no legacy pack or MTP\n");
        return;
    }
    try {
        auto impl=std::make_unique<Impl>(s);
        if (!impl->store.ok()) {
            std::fprintf(stderr,"HY4_CHECKPOINT disabled: cache directory unavailable or already owned\n");
            return;
        }
        impl_=std::move(impl);
    } catch (const std::exception& e) { std::fprintf(stderr,"HY4_CHECKPOINT disabled: %s\n",e.what()); }
}
DiskCheckpoints::~DiskCheckpoints() = default;
bool DiskCheckpoints::enabled() const { return impl_ && impl_->valid; }

int DiskCheckpoints::restore(const ServeState& s, const std::vector<int32_t>& ids, int live,
                             const std::function<bool()>& poll) {
    if (!impl_ || !impl_->verify(s)) return live;
    auto hits = impl_->store.candidates(impl_->identity, ids, 0);
    if (hits.empty() || hits.front().depth<=live) return live;
    std::string err;
    if (!forward_checkpoint_indexer(*s.fo->dense,*s.g,*s.cache,err)) {
        std::fprintf(stderr,"HY4_CHECKPOINT indexer unavailable: %s\n",err.c_str()); return live;
    }
    auto* idx=forward_indexer(*s.fo->dense);
    checked(own::device_sync());
    const int group=std::max(1,s.g->idx_kpool);
    for (const auto& e : hits) {
        if (e.depth <= live || e.depth % group || e.depth >= s.max_context || (poll && !poll())) continue;
        auto ranges=checkpoint_ranges(s,e.depth);
        bool uploaded=false;
        bool ok=impl_->store.restore(e,impl_->identity,ids.data(),total(ranges),[&](uint64_t at,uint8_t* b,size_t n) {
            uploaded=true; return transfer(ranges,at,b,n,true);
        },poll);
        if (ok && impl_->verify(s)) {
            // An earlier mark materialized from a later valid live ring may contain
            // dead slots beyond its depth. Invalidate those without moving allocations.
            if (!kv_cache_swa_truncate(*s.cache,e.depth,nullptr) ||
                cudaStreamSynchronize(nullptr)!=cudaSuccess)
                throw std::runtime_error("checkpoint ring truncate failed");
            SwaCoverage restored;
            if(!swa_read_coverage(*s.cache,e.depth,restored))throw std::runtime_error("checkpoint SWA tag read failed");
            if(swa_best_depth(restored,e.depth,group)==e.depth) {
                set_position(*s.cache,idx,e.depth);
                impl_->store.touched(e);
                std::fprintf(stderr,"HY4_CHECKPOINT restored %d tokens\n",e.depth);
                return e.depth;
            }
            std::fprintf(stderr,"HY4_CHECKPOINT rejected invalid SWA coverage at %d\n",e.depth);
        }
        if (uploaded) {
            if (dfly_abort_reset(*s.fo->dense,*s.cache,err)!=DflyResetResult::clean)
                throw std::runtime_error("checkpoint transfer left invalid state: "+err);
            live=0;
        }
        if (!impl_->valid || (poll && !poll())) break;
        // A corrupt header/payload must not forever suppress rewriting this mark.
        impl_->store.discard(e);
        std::fprintf(stderr,"HY4_CHECKPOINT rejected corrupt snapshot at %d\n",e.depth);
    }
    return live;
}
void DiskCheckpoints::save_available(const ServeState& s,const std::vector<int32_t>& ids,int live,
                                     const std::vector<int>& priority,const std::function<bool()>& poll) {
    if (!impl_ || live<=0 || priority.empty() || !impl_->verify(s)) return;
    auto* idx=forward_indexer(*s.fo->dense);
    if(idx && !indexer_cache_rewind(*idx,live))
        throw std::runtime_error("checkpoint indexer rewind to live aligned boundary failed");
    // Process higher priority first now that all these depths are already available.
    for(int n : priority) if(n<=live && (!poll || poll()))
        save(s,ids,n,priority,poll);
}

int DiskCheckpoints::plan_prefill(const ServeState& s, const std::vector<int32_t>& ids, int begin, int end,
                                  const std::vector<int>& priority, PrefillCheckpointCapture& capture) {
    capture.clear();
    if (!enabled() || priority.empty()) return end;
    std::vector<int> interior;
    for (int n : priority) {
        if (begin < n && n < end && n < int(ids.size()) && n % std::max(1,s.g->idx_kpool) == 0 &&
            !impl_->store.has(cp::name_for(impl_->identity, ids.data(), n))) interior.push_back(n);
    }
    if (interior.empty()) return end;
    const char* legacy = std::getenv("STRATA_HY4_FLASH_CHECKPOINT_SPLIT");
    const bool forced = legacy && std::atoi(legacy) != 0;
    try {
        if (!forced && capture.prepare(*s.cache, interior)) {
            capture.begin = begin;
            capture.end = end;
            return end;
        }
    } catch (const std::bad_alloc&) {
        // This optimization is optional. Exact checkpoint boundaries remain
        // available even if a bounded host snapshot cannot be allocated.
    }
    capture.clear();
    const int split = *std::min_element(interior.begin(), interior.end());
    std::fprintf(stderr, "HY4_CHECKPOINT_PREFILL route=split begin=%d end=%d mark=%d reason=%s\n",
                 begin, end, split, forced ? "explicit" : "host-arena-unavailable");
    return split;
}

void DiskCheckpoints::save_prefill(const ServeState& s, const std::vector<int32_t>& ids, int end,
                                   const std::vector<int>& priority, const PrefillCheckpointCapture& capture,
                                   const std::function<bool()>& poll) {
    if (!enabled() || priority.empty() || s.cache->len != end) return;
    if (capture.active() && capture.end != end)
        throw std::logic_error("checkpoint capture does not match completed prefill");
    const auto start = std::chrono::steady_clock::now();
    std::size_t ready = 0;
    for (int n : priority) {
        if (poll && !poll()) break;
        if (n == end) save(s, ids, n, priority, poll);
        else if (capture.contains(n)) {
            if (capture.complete(n)) {
                ++ready;
                save_image(s, ids, n, priority, poll, &capture);
            } else {
                // In particular, never persist a ring when an earlier key
                // position had already been evicted by a previous truncation.
                std::fprintf(stderr, "HY4_CHECKPOINT skipped %d tokens (incomplete SWA image)\n", n);
            }
        }
    }
    if (capture.active()) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "HY4_CHECKPOINT_PREFILL route=inline begin=%d end=%d ready=%zu marks=%zu host_bytes=%zu save_ms=%.3f\n",
                     capture.begin, end, ready, capture.marks(), capture.bytes(), ms);
    }
}

void DiskCheckpoints::save(const ServeState& s, const std::vector<int32_t>& ids, int depth,
                           const std::vector<int>& priority, const std::function<bool()>& poll) {
    save_image(s, ids, depth, priority, poll, nullptr);
}

void DiskCheckpoints::save_image(const ServeState& s, const std::vector<int32_t>& ids, int depth,
                                 const std::vector<int>& priority, const std::function<bool()>& poll,
                                 const PrefillCheckpointCapture* capture) {
    if (!impl_ || !impl_->verify(s) || depth<=0 || depth>=int(ids.size()) || depth>s.cache->len ||
        depth%std::max(1,s.g->idx_kpool)) return;
    auto* idx=forward_indexer(*s.fo->dense);
    if (idx && (idx->valid_pos<depth || idx->n_pool<depth/idx->kpool)) return;
    if (s.g->idx_key_dim>0 && !idx && (!std::getenv("STRATA_HY4_FLASH_INDEXER") ||
        std::atoi(std::getenv("STRATA_HY4_FLASH_INDEXER"))!=0)) return;
    if (std::find(priority.begin(),priority.end(),depth)==priority.end()) return;
    const auto name=cp::name_for(impl_->identity,ids.data(),depth);
    if (impl_->store.has(name)) return;
    checked(own::device_sync());
    // Validate *actual* ring tags, not an estimate from the host length: a prior
    // mark behind a truncated live donor may no longer have its predecessor rows.
    const auto& kv=*s.cache;
    if (!capture) for(int b=0;b<kv.n_blocks;++b) if(kv.block_is_ring(b)) {
        const int cap=kv.capacity_of(b);
        std::vector<int32_t> pos(static_cast<size_t>(cap));
        checked(cudaMemcpy(pos.data(),kv.ring_kv_pos[b],pos.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
        for(int p=std::max(0,depth-std::max(0,kv.swa_window-1));p<depth;++p)
            if(pos[p%cap]!=p) return;
    }
    // Sparse MLA and completed indexer groups behind depth were never
    // overwritten. Use the saved host rings for an interior semantic mark,
    // or stream live rings at an ordinary invocation boundary.
    auto ranges=checkpoint_ranges(s,depth,capture);
    std::vector<std::string> protect;
    for (int n : priority) {
        if (n==depth) break;
        protect.push_back(cp::name_for(impl_->identity,ids.data(),n));
    }
    bool ok=impl_->store.save(impl_->identity,ids.data(),depth,total(ranges),protect,
        [&](uint64_t at,uint8_t* b,size_t n){return transfer(ranges,at,b,n,false);},poll);
    if (ok && !impl_->verify(s)) {
        // Store ownership excludes other readers while the changed model is live.
        for(const auto& e:impl_->store.candidates(impl_->identity,ids,0))
            if(e.depth==depth) {impl_->store.discard(e);break;}
        ok=false;
    }
    std::fprintf(stderr,"HY4_CHECKPOINT %s %d tokens\n",ok?"saved":"skipped",depth);
}
} // namespace strata::hy4_flash
