#include "strata/hy4flash_gguf/semantic_cache.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "strata/hy4flash_gguf/checkpoint_env.hpp"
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

// Describe why the raw text/placeholder LCP was clipped without exposing
// an image's content identity or rereading its payload.
const char* image_prefix_reason(int common,const ImageSpans& a,const ImageSpans& b) {
    if(a.empty()&&b.empty())return "not_applicable";
    bool matched=false;
    size_t i=0;
    for(;i<a.size()&&i<b.size();++i) {
        const int boundary=std::min(a[i].begin,b[i].begin);
        if(common<=boundary)return matched?"matched":"not_reached";
        if(a[i]!=b[i])return "diverged";
        if(common<a[i].end)return "partial";
        matched=true;
    }
    if(i<a.size()&&common>a[i].begin)return "missing";
    if(i<b.size()&&common>b[i].begin)return "missing";
    return matched?"matched":"not_reached";
}
int image_safe_depth(const SwaCoverage& coverage,int limit,int group,const ImageSpans& images) {
    for(;;) {
        const int depth=swa_best_depth(coverage,limit,group);
        const int safe=image_boundary(depth,images);
        if(safe==depth)return depth;
        limit=safe;
    }
}
ImageSpans completed_images(const ImageSpans& images,int depth) {
    ImageSpans out;
    for(const auto& image:images){if(image.end>depth)break;out.push_back(image);}
    return out;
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

// Validate the physical tag intervals from a private ring snapshot. This
// is deliberately independent of the mutable device tags and handles holes
// in any layer, rather than extrapolating from the oldest position.
SwaCoverage ring_payload_coverage(const KvCache& kv,const std::vector<RingRegion>& regions,
                                  const std::vector<uint8_t>& bytes,int limit) {
    SwaCoverage coverage=limit>0?SwaCoverage{{1,limit}}:SwaCoverage{};
    size_t off=0;
    for(const auto& r:regions) {
        if(off>bytes.size()||r.bytes>bytes.size()-off)return {};
        if(r.is_pos) {
            if(r.bytes%sizeof(int32_t))return {};
            std::vector<int32_t> tags(r.bytes/sizeof(int32_t));
            std::memcpy(tags.data(),bytes.data()+off,r.bytes);
            coverage=swa_intersect(coverage,swa_tag_coverage(tags,kv.swa_window,limit));
        }
        off+=r.bytes;
    }
    if(off!=bytes.size())return {};
    return coverage;
}
bool ring_checkpoint_supported(const ServeState& s) {
    return s.cache && s.g && s.fo && s.fo->dense && !s.mtp &&
           !s.cache->resident_streaming && !s.cache->sm120_planar_q8 &&
           !s.fo->gpu_mode && s.cache->has_rings();
}
void set_position(KvCache& kv, IndexerCache* idx, int position) {
    checked(cudaStreamSynchronize(nullptr));
    kv.rb_base = -1;
    kv.rb_count = 0;
    if (!idx) {kv.len=position;return;}
    if (!indexer_rebuild_derived(*idx, position, nullptr))
        throw std::runtime_error("checkpoint derived indexer rebuild failed");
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

SemanticConversationCache::SemanticConversationCache(int mib, int slots)
    : budget_(size_t(mib) << 20), slots_(slots) {}

void SemanticConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void SemanticConversationCache::clear() {
    entries_.clear();
    system_rings_={};prompt_rings_={};turn_rings_={};
    used_ = 0;
}

bool SemanticConversationCache::checkpoint_rings(const ServeState& s,int pos,
        const std::vector<int32_t>& ids,const ImageSpans& images,RingKind kind) {
    if(!ring_checkpoint_supported(s)||pos<=0||pos>s.cache->len||pos>int(ids.size())||
       image_boundary(pos,images)!=pos)return false;
    auto* idx=forward_indexer(*s.fo->dense);
    if(idx&&idx->valid_pos<pos)return false;
    RingCheckpoint& out=kind==RingKind::system?system_rings_:kind==RingKind::prompt?prompt_rings_:turn_rings_;
    const int group=std::max(1,s.g->idx_key_dim>0?s.g->idx_kpool:1);
    try {
        std::vector<Region> rows;std::vector<RingRegion> regions;
        append_regions(rows,regions,*s.cache,nullptr,group);
        size_t bytes=0;
        for(const auto& r:regions)bytes+=r.bytes;
        const size_t need=bytes+size_t(pos)*sizeof(int32_t)+images.size()*sizeof(ImageSpan);
        if(!bytes||!strata::core::conversation_memory_admit(strata::core::available_host_bytes(),need,0))return false;
        RingCheckpoint next;
        next.ids.assign(ids.begin(),ids.begin()+pos);
        next.images=completed_images(images,pos);
        next.identity=s.checkpoint_identity;
        next.rings.resize(bytes);
        checked(own::device_sync());
        size_t off=0;
        for(const auto& r:regions) {
            checked(cudaMemcpy(next.rings.data()+off,r.device,r.bytes,cudaMemcpyDeviceToHost));
            if(r.is_pos)for(size_t at=0;at<r.bytes;at+=sizeof(int32_t)) {
                int32_t tag;
                std::memcpy(&tag,next.rings.data()+off+at,sizeof(tag));
                if(tag>=pos) {
                    tag=KvCache::kInvalidPos;
                    std::memcpy(next.rings.data()+off+at,&tag,sizeof(tag));
                }
            }
            off+=r.bytes;
        }
        next.coverage=ring_payload_coverage(*s.cache,regions,next.rings,pos);
        if(swa_best_depth(next.coverage,pos,1)!=pos)return false;
        out=std::move(next);
        return true;
    } catch(const std::exception& e) {
        // This is an optional read-only optimization. The live KV remains
        // untouched; do not install a partially captured snapshot.
        std::fprintf(stderr,"semantic SWA ring capture skipped: %s\n",e.what());
        (void)cudaGetLastError();
        return false;
    }
}
bool SemanticConversationCache::has_system_checkpoint_for(const std::vector<int32_t>& ids,int pos) const {
    return pos>0&&system_rings_.images.empty()&&int(system_rings_.ids.size())==pos&&
           int(ids.size())>=pos&&std::equal(system_rings_.ids.begin(),system_rings_.ids.end(),ids.begin());
}

int SemanticConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn,
                              const ImageSpans& live_images,const ImageSpans& prompt_images,CacheDiagnostics* d) {
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    int available = std::min(int(live.size()), s.cache->len);
    if(target_idx)available=std::min(available,target_idx->valid_pos);
    if(s.mtp)available=std::min(available,s.mtp->position());
    const int token_common=shared_prefix(live,prompt,int(live.size()));
    const int common=matching_image_prefix(std::min(token_common,available),live_images,prompt_images);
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
    int best=image_safe_depth(live_coverage,std::min(common,last),group,prompt_images);
    const int physical_live_best=best;
    const RingCheckpoint* ring_donor=nullptr;
    const char* ring_kind=nullptr;
    std::vector<RingRegion> donor_regions;
    if(ring_checkpoint_supported(s)&&available>0) {
        std::vector<Region> unused;
        append_regions(unused,donor_regions,*s.cache,nullptr,group);
        const RingCheckpoint* candidates[]={&turn_rings_,&prompt_rings_,&system_rings_};
        const char* kinds[]={"turn_end","prompt","system"};
        for(int i=0;i<3;++i) {
            const auto& ck=*candidates[i];
            const int pos=int(ck.ids.size());
            // The ring snapshot is not a full donor. Verify that every sparse
            // row up to pos is still living on this exact branch and image.
            if(pos<=best||pos>available||ck.identity!=s.checkpoint_identity||
               !std::equal(ck.ids.begin(),ck.ids.end(),live.begin())||
               matching_image_prefix(pos,ck.images,live_images)!=pos)continue;
            const auto coverage=ring_payload_coverage(*s.cache,donor_regions,ck.rings,pos);
            if(coverage!=ck.coverage)continue;
            const int lcp=matching_image_prefix(shared_prefix(ck.ids,prompt,pos),ck.images,prompt_images);
            const int target=image_safe_depth(coverage,std::min(lcp,last),group,prompt_images);
            if(target>best) {best=target;ring_donor=&ck;ring_kind=kinds[i];}
        }
    }
    auto restore_light_rings=[&] {
        if(!ring_donor)return false;
        checked(own::device_sync());
        size_t off=0;
        for(const auto& r:donor_regions) {
            checked(cudaMemcpy(r.device,ring_donor->rings.data()+off,r.bytes,cudaMemcpyHostToDevice));
            off+=r.bytes;
        }
        // Sparse/index data stayed resident; rewind, do not rebuild all the
        // certified INT8 pooled keys or transfer all prefix KV a second time.
        if(!kv_cache_swa_truncate(*s.cache,best,nullptr) ||
           (target_idx&&!indexer_cache_rewind(*target_idx,best)))
            throw std::runtime_error("semantic light SWA restore rewind failed");
        checked(cudaStreamSynchronize(nullptr));
        s.cache->len=best;
        std::fprintf(stderr,"HY4_FLASH_SWA_CKPT_RESTORE semantic=1 kind=%s pos=%zu->%d ring_mib=%.2f\n",
                     ring_kind,ring_donor->ids.size(),best,double(ring_donor->rings.size())/(1024.0*1024.0));
        return true;
    };

    const size_t evicted_before=evictions_;
    if(d) {
        d->group=group;d->live_tokens=int(live.size());d->live_available=available;d->live_lcp=token_common;
        d->image_common=matching_image_prefix(token_common,live_images,prompt_images);
        d->image_status=image_prefix_reason(token_common,live_images,prompt_images);
        d->live_image_limit=common;
        const int raw_aligned=std::max(0,std::min(common,last))/group*group;
        d->live_aligned=image_safe_depth({{1,std::max(0,std::min(common,last))}},std::min(common,last),group,prompt_images);
        d->live_swa_first=live_coverage.empty()?0:live_coverage.front().first;
        d->live_swa_last=live_coverage.empty()?0:live_coverage.back().second;
        d->live_swa_intervals=int(live_coverage.size());
        d->live_best=physical_live_best;
        d->live_status=ring_donor?"swa_ring":best>0?(best<d->live_aligned?"swa_limited":"usable"):
            live.empty()?"no_live":available<=0?"unavailable":token_common<=0?"prefix_mismatch":
            common<=0?"image_divergence":d->live_aligned==0?(raw_aligned>0?"image_boundary":"alignment_or_last_token"):"swa_gap";
        d->ram_files=int(entries_.size());d->ram_lcp=0;d->ram_image_common=0;d->ram_best=0;
        d->park_status="not_needed";
    }
    const auto finish=[&](int depth) {
        if(d){
            d->ram_bytes=used_;d->ram_evictions=evictions_;d->ram_evicted_now=evictions_-evicted_before;
            d->reused=depth;
            if(depth<=0)d->source="none";
        }
        return depth;
    };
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
        if(d){d->ram_status="disabled";d->ram_lcp=d->ram_best=d->ram_image_common=-1;d->park_status="disabled";d->source=best>0?"live":"none";}
        if(!restore_light_rings())finalize_live_rings();
        return finish(best);
    }

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int lcp=shared_prefix(it->ids,prompt,int(it->ids.size()));
        const int image_common=matching_image_prefix(lcp,it->images,prompt_images);
        const int limit=matching_image_prefix(std::min(lcp,last),it->images,prompt_images);
        const int n=image_safe_depth(it->coverage,limit,group,prompt_images);
        if(d) {
            d->ram_lcp=std::max(d->ram_lcp,lcp);
            d->ram_image_common=std::max(d->ram_image_common,image_common);
            if(n>d->ram_best || d->ram_donor_lcp<0) {
                d->ram_best=n;d->ram_donor_lcp=lcp;d->ram_donor_image_common=image_common;
                d->ram_image_status=image_prefix_reason(lcp,it->images,prompt_images);
                d->ram_swa_first=it->coverage.empty()?0:it->coverage.front().first;
                d->ram_swa_last=it->coverage.empty()?0:it->coverage.back().second;
                d->ram_swa_intervals=int(it->coverage.size());
            }
        }
        if (n > best) {
            best = n;
            donor = it;
            ring_donor=nullptr;ring_kind=nullptr;
        }
    }
    if(d) {
        d->ram_status=entries_.empty()?"no_parked":d->ram_best>0?"usable":
            d->ram_lcp==0?"prefix_mismatch":d->ram_image_common==0?"image_divergence":
            std::min(d->ram_image_common,last)<group?"alignment_or_last_token":"swa_gap";
        d->source=donor!=entries_.end()?"ram":best>0?"live":"none";
    }
    int capture=image_safe_depth(live_coverage,available,group,live_images);
    if (keep_turn && donor == entries_.end() && common >= capture) capture = 0;
    // Skip re-parking when an identical prefix image is already parked.
    if (capture > 0) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (int(it->ids.size()) == capture && it->coverage == swa_intersect(live_coverage,{{1,capture}}) &&
                std::equal(it->ids.begin(), it->ids.end(), live.begin()) &&
                it->images==completed_images(live_images,capture)) {
                if (it != donor) entries_.splice(entries_.end(), entries_, it);
                capture = 0;
                if(d)d->park_status="duplicate";
                break;
            }
        }
    }
    if (!capture && donor == entries_.end()) {
        if(!restore_light_rings())finalize_live_rings();
        return finish(best);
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
    const auto captured_images=completed_images(live_images,capture);
    const size_t need = groups * group_bytes + ring_bytes + size_t(capture) * sizeof(int32_t)+captured_images.size()*sizeof(ImageSpan);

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
    if(d && capture>0 && !park)d->park_status="quota";
    if (park || donor != entries_.end()) checked(strata::hy4_flash::own::device_sync());
    if (park) {
        while (!entries_.empty() && entries_.begin() != donor &&
               (entries_.size() >= slots_ || used_ + need > budget_)) {
            used_ -= entries_.front().bytes;
            entries_.pop_front();
            ++evictions_;
        }
        const bool fits=entries_.size()<slots_ && used_+need<=budget_;
        park=fits && strata::core::conversation_memory_admit(strata::core::available_host_bytes(),need,0);
        if(d && !park)d->park_status=fits?"host_memory":"quota";
    }
    if (park) {
        try {
            Image image;
            image.bytes = need;
            image.coverage = swa_intersect(live_coverage,{{1,capture}});
            image.ids.assign(live.begin(), live.begin() + capture);
            image.images=captured_images;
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
            if(d){d->park_status="parked";d->park_depth=capture;}
        } catch (const std::bad_alloc&) {
            if(d)d->park_status="allocation";
            event("skipped", capture);
        }
    } else if (capture) {
        event("skipped", capture);
    }

    if (donor != entries_.end()) {
        std::string map_error;
        if(!kv_cache_ensure_mapped(*s.cache,best,map_error))
            throw std::runtime_error("semantic RAM restore cannot map KV: "+map_error);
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
        if(!restore_light_rings())finalize_live_rings();
    }
    return finish(best);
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

std::string checkpoint_models_fingerprint(const std::string& model,const std::string& draft,const std::string& vision,const std::string& engram,const std::string& pack) {
    cp::NumericalIdentity id;
    for (const auto& file : {model,draft,vision,engram}) {
        id.string(file);
        if (file.empty()) continue;
        for (const auto& shard : gguf_split_paths(file)) {
            auto f=shard_identity(shard);
            if (f.empty()) return {};
            id.string(f);
        }
    }
    id.string(pack);
    if(!pack.empty()) {
        // WeightTable's four fixed payload names, layouts and Engram token map.
        // Missing optional files are identity-bearing too.
        for(const char* item:{"index.txt","dense.bin","embd.bin","experts.bin","extra.bin","native_experts.txt","engram_token_map.bin"}) {
            const auto path=std::filesystem::u8path(pack)/item;
            std::error_code ec;
            const bool exists=std::filesystem::exists(path,ec);
            if(ec)return {};
            id.string(item);
            if(exists) {
                auto p=path.u8string();auto f=shard_identity(std::string(p.begin(),p.end()));
                if(f.empty())return {};
                id.string(f);
            } else id.string("");
        }
    }
    return id.bytes;
}

bool checkpoint_sources_current(const ServeState& s) {
    if(s.checkpoint_model_identity.empty())return false;
    try {
        return (!s.engram_auto||resolve_engram_path(*s.gguf,"")==s.engram_source)&&
            checkpoint_models_fingerprint(*s.gguf,s.dfly_model?*s.dfly_model:std::string{},s.vision_shard,s.engram_source,*s.pack)==s.checkpoint_model_identity;
    } catch(...) {return false;}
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
    if(!hy4_checkpoint_env(_environ,true,hy4_env))return {};
    id.string(hy4_checkpoint_env_schema(true));
    // The fingerprint must agree with the effective getenv used by kernels,
    // including the case-insensitive lookup and even an empty value.
    for(const auto& e:hy4_env) {
        const auto eq=e.find('=');
        const auto name=e.substr(0,eq);
        const auto* effective=std::getenv(name.c_str());
        if(!effective || e.substr(eq+1)!=effective)return {};
    }
#else
    if(!hy4_checkpoint_env(::environ,false,hy4_env))return {};
#endif
    for (const auto& e : hy4_env) id.string(e);
    cudaDeviceProp prop{};
    int device=0, driver=0, runtime=0;
    if (cudaGetDevice(&device)!=cudaSuccess || cudaGetDeviceProperties(&prop,device)!=cudaSuccess ||
        cudaDriverGetVersion(&driver)!=cudaSuccess || cudaRuntimeGetVersion(&runtime)!=cudaSuccess) return {};
    id.string(std::string(prop.uuid.bytes, sizeof(prop.uuid.bytes)));
    id.numbers(driver, runtime, cublasLtGetVersion(), prop.major, prop.minor, prop.multiProcessorCount,
               s.cache->format, s.cache->elastic, s.cache->kv_lora, s.cache->n_rot, s.cache->max_tokens, s.cache->swa_window,
               s.g->idx_key_dim, s.g->idx_kpool, s.fo->dense_q8, s.fo->expert_vram_bytes, prefill_chunk_max(),
               prop.totalGlobalMem, s.fo->dense->tier_slots, s.fo->dense->tier_bytes,
               s.fo->resident_experts, std::thread::hardware_concurrency());
    for (int b=0;b<s.cache->n_blocks;++b) id.numbers(s.cache->capacity_of(b), s.cache->block_is_ring(b));
    return id.bytes.size() <= cp::kMaxIdentity ? id.bytes : std::string{};
}

struct DiskCheckpoints::Impl {
    Impl(const ServeState& s): store(std::filesystem::u8path(s.checkpoint_dir) / "strata-hy4-v2",
        uint64_t(s.checkpoint_mib) << 20, s.checkpoint_count,true), identity(s.checkpoint_identity),
        model_identity(s.checkpoint_model_identity) {}
    cp::Store store;
    std::string identity,model_identity;
    const VisionPrompt* picture=nullptr;
    std::vector<cp::ImageSpan> images;
    std::vector<std::string> protected_rows;
    std::vector<int> approved_marks;
    int planned_depth=0,persisted_depth=0;
    bool publishing=false;
    std::vector<PrefillCheckpointCapture> pending;
    size_t pending_bytes=0;
    bool transaction=false,request_write=false;
    std::vector<std::string> written;
    bool primary_committable(const ServeState& s,const std::vector<int32_t>& ids,int depth,uint64_t payload) {
        const auto key=identity_at(s,depth);
        if(key.empty())return false;
        const auto name=cp::name_for(key,ids.data(),depth);
        if(!store.has(name))return false;
        // A successful Store::save checks write, close, quota and atomic rename.
        // Confirm it still exists; if it predated this transaction, verify reads
        // and checksum before allowing other marks to evict the previous P.
        if(std::find(written.begin(),written.end(),name)!=written.end()){
            std::error_code ec;
            const auto actual=std::filesystem::file_size(store.directory()/name,ec);
            return !ec&&actual==40+key.size()+uint64_t(depth)*4+payload;
        }
        for(const auto& e:store.candidates_by_prefix(ids,0,[&](int n){return identity_at(s,n);}))
            if(e.depth==depth&&e.path.filename()==name)
                return store.restore(e,key,ids.data(),payload,[](uint64_t,uint8_t*,size_t){return true;},[]{return true;});
        return false;
    }
    bool begin_write() {if(transaction)return true;transaction=store.begin_image_transaction();return transaction;}
    void finish_write(bool commit) {
        if(transaction){if(!store.finish_image_transaction(commit))valid=false;transaction=false;written.clear();}
    }
    ~Impl(){finish_write(false);}
    bool valid=true;
    std::string identity_at(const ServeState& s,int depth) const {
        return cp::image_prefix_identity(identity,s.vision_identity,images,depth);
    }
    bool can_save(const ServeState& s,int depth) {
        if(picture && !images.empty()) {
            if(std::find(approved_marks.begin(),approved_marks.end(),depth)==approved_marks.end())return false;
            const int limit=publishing?persisted_depth:planned_depth;
            if(depth>images.front().begin && (depth>limit||!picture->compatible(store,depth)))return false;
        }
        return !identity_at(s,depth).empty();
    }
    bool verify(const ServeState& s) {
        if (!valid) return false;
        valid=s.checkpoint_model_identity==model_identity&&checkpoint_sources_current(s);
        if(!valid) std::fprintf(stderr,"HY4_CHECKPOINT disabled: model/draft/projector/Engram changed while loaded\n");
        return valid;
    }
};
DiskCheckpoints::DiskCheckpoints(const ServeState& s) {
    quota_bytes_=uint64_t(s.checkpoint_mib)<<20;quota_files_=s.checkpoint_count;
    if (s.checkpoint_dir.empty() || !s.checkpoint_mib || !s.checkpoint_count) return;
    if (const char* off=std::getenv("STRATA_HY4_FLASH_NO_REUSE"); off && *off=='1') {
        status_="global_off";std::fprintf(stderr,"HY4_CHECKPOINT disabled: STRATA_HY4_FLASH_NO_REUSE\n"); return;
    }
    if (s.checkpoint_identity.empty() || s.checkpoint_model_identity.empty() || s.mtp || (s.cache->resident_streaming || s.cache->sm120_planar_q8) || s.fo->gpu_mode || own::peer_device()>=0) {
        status_="unsupported_profile";
        std::fprintf(stderr, "HY4_CHECKPOINT disabled: requires identifiable GGUF/pack, single GPU, full authoritative KV, no MTP\n");
        return;
    }
    try {
        auto impl=std::make_unique<Impl>(s);
        status_=impl->store.status();
        if (!impl->store.ok()) {
            std::fprintf(stderr,"HY4_CHECKPOINT disabled: cache directory unavailable or already owned (%s)\n",status_);
            return;
        }
        impl_=std::move(impl);
    } catch (const std::exception&) {status_="init_failed";std::fprintf(stderr,"HY4_CHECKPOINT disabled: store initialization failed\n");}
}
DiskCheckpoints::~DiskCheckpoints() = default;
bool DiskCheckpoints::enabled() const { return impl_ && impl_->valid; }
cp::Store* DiskCheckpoints::projection_store(){return enabled()?&impl_->store:nullptr;}
std::string DiskCheckpoints::projection_directory() const {
    // Caller uses only this already locked store; never creates a second
    // Store with the same path.
    if(!enabled())return {};
    const auto path=impl_->store.directory().u8string();
    return {path.begin(),path.end()};
}
void DiskCheckpoints::set_picture(const VisionPrompt* picture) {
    if(!impl_)return;
    impl_->finish_write(false);
    impl_->request_write=false;
    impl_->picture=picture;impl_->images.clear();impl_->protected_rows.clear();
    impl_->approved_marks.clear();impl_->planned_depth=impl_->persisted_depth=0;
    impl_->publishing=false;impl_->pending.clear();impl_->pending_bytes=0;
    if(picture)for(const auto& im:picture->spans)impl_->images.push_back({im.begin,im.end,im.digest});
}
void DiskCheckpoints::begin_prompt(){if(impl_)impl_->request_write=true;}
void DiskCheckpoints::abort_prompt(CacheDiagnostics* d) {
    if(!impl_)return;
    if(impl_->transaction) {
        impl_->finish_write(false);
        if(d)for(size_t i=0;i<d->mark_count;++i)
            if(std::string_view(d->marks[i].status)=="saved")d->marks[i].status="commit_rolled_back";
    }
    impl_->request_write=false;
    impl_->pending.clear();impl_->pending_bytes=0;
    if(d)d->close_pending("cancelled_before_commit");
}
void DiskCheckpoints::prepare_vision(const ServeState& s,const std::vector<int32_t>& ids,
                                    const std::vector<int>& priority,const std::function<bool()>& poll,CacheDiagnostics* d) {
    if(!enabled()||!impl_->picture||impl_->images.empty()||priority.empty()||!impl_->verify(s))return;
    std::string err;
    if(!forward_checkpoint_indexer(*s.fo->dense,*s.g,*s.cache,err)){if(d)for(int n:priority)d->mark(n,"indexer_unavailable");return;}
    uint64_t image_reserved=0;
    const auto mark_bytes=[&](int depth,const std::string& identity) {
        return total(checkpoint_ranges(s,depth))+identity.size()+uint64_t(depth)*sizeof(int32_t)+5*sizeof(uint64_t);
    };
    // Read-only planning: no eviction or sidecar publication before the
    // entire prompt has successfully completed.
    for(int depth:priority) {
        if(depth<=impl_->images.front().begin||depth>=int(ids.size())||
           !impl_->picture->compatible(impl_->store,depth)||(poll&&!poll()))continue;
        const auto identity=impl_->identity_at(s,depth);
        if(identity.empty())continue;
        uint64_t image_bytes=0;size_t keys=0;
        if(impl_->picture->working_set(depth,image_bytes,keys)&&
           impl_->store.projection_working_set_fits(keys,image_bytes,mark_bytes(depth,identity))) {
            impl_->planned_depth=depth;image_reserved=image_bytes;break;
        }
    }
    const uint64_t budget=uint64_t(s.checkpoint_mib)<<20;
    uint64_t reserved=image_reserved;
    std::vector<Region> rows;std::vector<RingRegion> rings;
    append_regions(rows,rings,*s.cache,forward_indexer(*s.fo->dense),std::max(1,s.g->idx_kpool));
    size_t ring_bytes=0,host_reserved=0;for(auto r:rings)ring_bytes+=r.bytes;
    for(int depth:priority) {
        if(depth<=0||depth>=int(ids.size())||depth%std::max(1,s.g->idx_kpool)||reserved>budget||
           impl_->approved_marks.size()>=size_t(s.checkpoint_count)||(poll&&!poll()))continue;
        if(depth>impl_->images.front().begin &&
           (depth>impl_->planned_depth||!impl_->picture->compatible(impl_->store,depth)))continue;
        const auto identity=impl_->identity_at(s,depth);
        if(identity.empty())continue;
        const auto bytes=mark_bytes(depth,identity);
        if(bytes>budget-reserved)continue;
        const bool present=impl_->store.has(cp::name_for(identity,ids.data(),depth));
        if(!present && ring_bytes>PrefillCheckpointCapture::kMaxResidentBytes-host_reserved)continue;
        if(!present)host_reserved+=ring_bytes;
        reserved+=bytes;impl_->approved_marks.push_back(depth);
    }
    if(d){
        d->projection_planned_depth=impl_->planned_depth;
        d->projection_persisted_depth=impl_->persisted_depth;
        d->projection_approved_marks=int(impl_->approved_marks.size());
        for(int n:priority)if(std::find(impl_->approved_marks.begin(),impl_->approved_marks.end(),n)==impl_->approved_marks.end())
            d->mark(n,"vision_mark_unavailable");
    }
}

const char* DiskCheckpoints::status() const { return impl_&&!impl_->valid?"model_identity_changed":status_; }
void DiskCheckpoints::describe(CacheDiagnostics& d) const {
    d.disk_store=status();d.disk_quota_bytes=quota_bytes_;d.disk_quota_files=quota_files_;
    if(impl_){
        d.disk_files=int(impl_->store.checkpoint_count());d.disk_bytes=impl_->store.checkpoint_bytes();
        d.projection_files=int(impl_->store.projection_count());d.projection_bytes=impl_->store.projection_bytes();
        const auto proj_now=impl_->store.projection_quota_evictions();
        if(!d.disk_snapshot_seen)d.projection_eviction_start=proj_now;
        d.projection_evictions=proj_now;
        d.projection_evicted_now=proj_now>=d.projection_eviction_start?proj_now-d.projection_eviction_start:0;
        const auto now=impl_->store.quota_evictions();
        if(!d.disk_snapshot_seen){d.disk_snapshot_seen=true;d.disk_eviction_start=now;}
        d.disk_evicted_now=now>=d.disk_eviction_start?now-d.disk_eviction_start:0;
        d.disk_evictions=now;
    }
}

int DiskCheckpoints::restore(const ServeState& s, const std::vector<int32_t>& ids, int live,
                             const std::function<bool()>& poll, CacheDiagnostics* d) {
    if (!impl_ || !impl_->verify(s)) {
        if(d){d->disk_store=status();d->disk_status="unavailable";}
        return live;
    }
    cp::Store::CandidateSummary summary;
    auto hits=impl_->store.candidates_by_prefix(ids,0,[&](int depth){return impl_->identity_at(s,depth);},d?&summary:nullptr);
    if(d) {
        d->disk_files=int(summary.files);d->disk_eligible=int(summary.eligible);d->disk_key_matches=int(summary.matched);
        d->disk_identity_unavailable=int(summary.invalid_identity);
        d->disk_deepest=summary.deepest;d->disk_key_depth=summary.deepest_match;d->disk_exact_depth=0;
        d->disk_status=hits.empty()?(summary.files==0?"no_files":summary.eligible==0?"no_shorter_mark":summary.invalid_identity==summary.eligible?"identity_unavailable":"identity_or_prefix_mismatch"):
            hits.front().depth<=live?"live_or_ram_wins":"searching";
        if(!hits.empty() && hits.front().depth>live)d->disk_requested_depth=hits.front().depth;
    }
    if (hits.empty() || hits.front().depth<=live) return live;
    std::string err;
    if (!forward_checkpoint_indexer(*s.fo->dense,*s.g,*s.cache,err)) {
        if(d)d->disk_status="indexer_unavailable";
        std::fprintf(stderr,"HY4_CHECKPOINT indexer unavailable: %s\n",err.c_str()); return live;
    }
    auto* idx=forward_indexer(*s.fo->dense);
    checked(own::device_sync());
    const int group=std::max(1,s.g->idx_kpool);
    for (const auto& e : hits) {
        if(e.depth<=live)continue;
        if(e.depth%group || e.depth>=s.max_context){if(d)d->disk_status="invalid_depth";continue;}
        if(poll && !poll()){if(d)d->disk_status="cancelled";continue;}
        if(d)++d->disk_attempted;
        if(!kv_cache_ensure_mapped(*s.cache,e.depth,err)){
            if(d)d->disk_status="unavailable";
            std::fprintf(stderr,"HY4_CHECKPOINT restore skipped: cannot map KV (%s)\n",err.c_str());continue;
        }
        auto ranges=checkpoint_ranges(s,e.depth);
        bool uploaded=false;
        cp::Store::IoReport report;
        const auto identity=impl_->identity_at(s,e.depth);
        bool ok=impl_->store.restore(e,identity,ids.data(),total(ranges),[&](uint64_t at,uint8_t* b,size_t n) {
            uploaded=true; return transfer(ranges,at,b,n,true);
        },poll,&report);
        if(d && report.metadata_exact)d->disk_exact_depth=std::max(d->disk_exact_depth,e.depth);
        const char* rejection=report.status;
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
                if(d){d->disk_status="restored";d->disk_restored=e.depth;d->source="disk";}
                return e.depth;
            }
            rejection="swa_gap";
            std::fprintf(stderr,"HY4_CHECKPOINT rejected invalid SWA coverage at %d\n",e.depth);
        } else if(ok) rejection="model_identity_changed";
        if(d){++d->disk_rejected;d->disk_last_failed_depth=e.depth;d->disk_failure=rejection;d->disk_status="rejected";}
        if (uploaded) {
            if (dfly_abort_reset(*s.fo->dense,*s.cache,err)!=DflyResetResult::clean)
                throw std::runtime_error("checkpoint transfer left invalid state: "+err);
            live=0;
            if(d)d->source="none";
        }
        if (!impl_->valid) {if(d){d->disk_store=status();d->disk_status="model_identity_changed";}break;}
        if(poll && !poll()) {if(d)d->disk_status="cancelled";break;}
        // A corrupt header/payload must not forever suppress rewriting this mark.
        const std::string status=report.status;
        if(report.metadata_exact&&(status=="checksum_mismatch"||status=="trailing_bytes"))impl_->store.discard(e);
        else if(status=="file_size_mismatch"||status=="header_mismatch")
            (void)impl_->store.has_expected_size(e.path.filename().string(),40+identity.size()+uint64_t(e.depth)*4+total(ranges));
        std::fprintf(stderr,"HY4_CHECKPOINT rejected snapshot at %d: %s\n",e.depth,report.status);
    }
    return live;
}
void DiskCheckpoints::save_available(const ServeState& s,const std::vector<int32_t>& ids,int live,
                                     const std::vector<int>& priority,const std::function<bool()>& poll, CacheDiagnostics* d) {
    if (!impl_ || live<=0 || priority.empty() || !impl_->verify(s)) {
        if(d && live>0 && !enabled())for(int n:priority)if(n<=live)d->mark(n,"store_unavailable");
        return;
    }
    auto* idx=forward_indexer(*s.fo->dense);
    if(!idx&&s.g->idx_key_dim>0&&(!std::getenv("STRATA_HY4_FLASH_INDEXER")||std::atoi(std::getenv("STRATA_HY4_FLASH_INDEXER"))!=0)){
        if(d)for(int n:priority)if(n<=live)d->mark(n,"indexer_unavailable");return;
    }
    if(idx && !indexer_cache_rewind(*idx,live))
        throw std::runtime_error("checkpoint indexer rewind to live aligned boundary failed");
    if(impl_->picture&&!impl_->images.empty()) {
        std::vector<int> marks;
        for(int n:priority)if(n<=live&&impl_->can_save(s,n)) {
            if(std::any_of(impl_->pending.begin(),impl_->pending.end(),[&](const auto& c){return c.complete(n);}))continue;
            const auto identity=impl_->identity_at(s,n);
            if(!impl_->store.has_expected_size(cp::name_for(identity,ids.data(),n),40+identity.size()+uint64_t(n)*4+total(checkpoint_ranges(s,n))))marks.push_back(n);
            else if(d)d->mark(n,"existing");
        }
        if(marks.empty())return;
        try {
            PrefillCheckpointCapture pending;
            if(!pending.prepare(*s.cache,marks,PrefillCheckpointCapture::kMaxResidentBytes-impl_->pending_bytes)){
                if(d)for(int n:marks)d->mark(n,"host_capture_unavailable");
                return;
            }
            checked(own::device_sync());
            for(int b=0;b<s.cache->n_blocks;++b)if(s.cache->block_is_ring(b)) {
                if(!pending.capture(*s.cache,b,0,live,false,[&]{return !poll||poll();},[&](void* dst,const void* src,size_t len) {
                    checked(cudaMemcpy(dst,src,len,cudaMemcpyDeviceToHost));return !poll||poll();
                })) {
                    if(d)for(int n:marks)d->mark(n,"capture_incomplete_or_cancelled");
                    return;
                }
            }
            if(d)for(int n:marks)d->mark(n,pending.complete(n)?"captured_pending":"incomplete_swa");
            const auto size=pending.bytes();impl_->pending.push_back(std::move(pending));impl_->pending_bytes+=size;
            if(d)d->vision_capture_bytes_peak=std::max(d->vision_capture_bytes_peak,uint64_t(impl_->pending_bytes));
        } catch(const std::bad_alloc&) {if(d)for(int n:marks)d->mark(n,"host_capture_unavailable");}
        return;
    }
    // Process higher priority first now that all these depths are already available.
    for(int n : priority) if(n<=live) {
        if(!poll || poll())save(s,ids,n,priority,poll,d);
        else if(d)d->mark(n,"cancelled");
    }
}

int DiskCheckpoints::plan_prefill(const ServeState& s, const std::vector<int32_t>& ids, int begin, int end,
                                  const std::vector<int>& priority, PrefillCheckpointCapture& capture, CacheDiagnostics* d) {
    capture.clear();
    if (!enabled() || priority.empty()) return end;
    if(s.g->idx_key_dim>0&&!forward_indexer(*s.fo->dense)&&(!std::getenv("STRATA_HY4_FLASH_INDEXER")||std::atoi(std::getenv("STRATA_HY4_FLASH_INDEXER"))!=0)){
        // Allocate/validate the indexer before deriving disk payload sizes.
        // On resource failure no existing KV entry is structurally invalidated.
        std::string err;
        if(!forward_checkpoint_indexer(*s.fo->dense,*s.g,*s.cache,err)||!forward_indexer(*s.fo->dense)){
            if(d)for(int n:priority)if(begin<n&&n<=end)d->mark(n,"indexer_unavailable");return end;
        }
    }
    std::vector<int> interior;
    for (int n : priority) {
        if (begin < n && (n<end||(impl_->picture&&n==end)) && n < int(ids.size()) && n % std::max(1,s.g->idx_kpool) == 0) {
            if(!impl_->can_save(s,n)) {if(d)d->mark(n,"vision_mark_unavailable");continue;}
            const auto identity=impl_->identity_at(s,n);
            if(!impl_->store.has_expected_size(cp::name_for(identity,ids.data(),n),40+identity.size()+uint64_t(n)*4+total(checkpoint_ranges(s,n))))interior.push_back(n);
            else if(d)d->mark(n,"existing");
        }
    }
    if (interior.empty()) return end;
    // Upstream 0.2.46 has several whole-layer/FP8/streaming prefill
    // routes. Stop only at requested missing pool-aligned boundaries, so
    // all these optimized routes remain valid in a semantic request.
    return *std::min_element(interior.begin(),interior.end());
}

bool DiskCheckpoints::needs_tail_publication(const PrefillCheckpointCapture& capture) const {
    // All text marks are < prompt.size() and are published at their exact
    // earlier boundaries. Only a staged capture or delayed image transaction
    // may publish at the final prompt row.
    return enabled() && (capture.active() ||
        (impl_->picture && !impl_->images.empty() && !impl_->approved_marks.empty()));
}

void DiskCheckpoints::save_prefill(const ServeState& s, const std::vector<int32_t>& ids, int end,
                                   const std::vector<int>& priority, PrefillCheckpointCapture& capture,
                                   const std::function<bool()>& poll, CacheDiagnostics* d) {
    if (!enabled() || priority.empty() || s.cache->len != end) {
        if(d && !enabled())for(int n:priority)if(n==end || capture.contains(n))d->mark(n,"store_unavailable");
        return;
    }
    if (capture.active() && capture.end != end)
        throw std::logic_error("checkpoint capture does not match completed prefill");
    if(impl_->picture&&!impl_->images.empty()) {
        // Ring rows are the only overwritten region. Keep these bounded
        // host captures across chunks; global KV and completed indexer rows
        // are append-only until the full prompt is successfully consumed.
        if(capture.active()) {
            if(capture.bytes()<=PrefillCheckpointCapture::kMaxResidentBytes-impl_->pending_bytes) {
                try {
                    const auto size=capture.bytes();
                    if(d)for(int n:priority)if(capture.contains(n))d->mark(n,capture.complete(n)?"captured_pending":"incomplete_swa");
                    impl_->pending.push_back(std::move(capture));impl_->pending_bytes+=size;
                    if(d)d->vision_capture_bytes_peak=std::max(d->vision_capture_bytes_peak,uint64_t(impl_->pending_bytes));
                }
                catch(const std::bad_alloc&){if(d)for(int n:priority)if(capture.contains(n))d->mark(n,"host_capture_unavailable");}
            } else if(d)for(int n:priority)if(capture.contains(n))d->mark(n,"host_capture_unavailable");
            capture.clear();
        }
        if(end!=int(ids.size()))return;
        const bool cancelled=poll&&!poll();
        if(cancelled||!impl_->verify(s)){
            if(d){d->vision_commit_status=cancelled?"cancelled_before_commit":"store_unavailable";
                  d->close_pending(d->vision_commit_status);
                  if(cancelled)for(int n:priority)d->mark(n,"cancelled_before_commit");}
            impl_->pending.clear();impl_->pending_bytes=0;return;
        }
        const auto captured=[&](int n)->const PrefillCheckpointCapture* {
            for(const auto& c:impl_->pending)if(c.complete(n))return &c;
            return nullptr;
        };
        std::vector<int> complete;
        std::vector<std::string> preferred;
        for(int n:impl_->approved_marks) {
            const auto identity=impl_->identity_at(s,n);
            const auto name=cp::name_for(identity,ids.data(),n);
            const bool exists=!identity.empty()&&impl_->store.has(name);
            if(!identity.empty()&&(exists||captured(n))) {
                complete.push_back(n);preferred.push_back(name);
                if(d&&exists)d->mark(n,"existing");
            }
        }
        // Once the successful prompt has crossed this commit point, finish
        // the bounded disk publication rather than letting STOP strand an
        // evicted old P with no replacement. STOP is observed after commit,
        // before any answer token. Earlier cancellation never changes disk.
        if(complete.empty()||complete.front()!=impl_->approved_marks.front()) {
            if(d){d->vision_commit_status="primary_mark_unavailable";d->close_pending("commit_skipped_primary_unavailable");}
            impl_->pending.clear();impl_->pending_bytes=0;return;
        }
        const auto started=std::chrono::steady_clock::now();
        const auto commit_poll=[] {return true;};
        if(!impl_->begin_write()){
            if(d)d->vision_commit_status="transaction_unavailable";
            impl_->pending.clear();impl_->pending_bytes=0;return;
        }
        impl_->publishing=true;
        for(int n:complete) {
            if(n<=impl_->images.front().begin||!impl_->picture->compatible(impl_->store,n))continue;
            const auto identity=impl_->identity_at(s,n);
            const auto bytes=total(checkpoint_ranges(s,n))+identity.size()+uint64_t(n)*sizeof(int32_t)+5*sizeof(uint64_t);
            uint64_t image_bytes=0;
            if(impl_->picture->persist(impl_->store,projection_directory(),n,bytes,
               cp::name_for(identity,ids.data(),n),impl_->protected_rows,image_bytes,commit_poll,preferred)) {
                impl_->persisted_depth=n;break;
            }
            if(d)d->mark(n,"vision_sidecar_unavailable");
            std::fprintf(stderr,"HY4_CHECKPOINT image restart rows unavailable at %d: quota/I/O; keeping live exact rows\n",n);
        }
        for(int n:complete)if(auto* c=captured(n))save_image(s,ids,n,priority,commit_poll,c,d);
        const auto primary=complete.front();
        const auto identity=impl_->identity_at(s,primary);
        const auto primary_bytes=40+identity.size()+uint64_t(primary)*4+total(checkpoint_ranges(s,primary,captured(primary)));
        const bool committed=impl_->primary_committable(s,ids,primary,total(checkpoint_ranges(s,primary,captured(primary)))) &&
            (primary<=impl_->images.front().begin || impl_->persisted_depth>=primary);
        impl_->finish_write(committed);
        const bool published=committed&&impl_->valid;
        if(!published)impl_->persisted_depth=0;
        const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        std::fprintf(stderr,"HY4_CHECKPOINT_PREFILL route=inline begin=0 end=%d ready=%zu marks=%zu host_bytes=%zu save_ms=%.3f\n",
                     end,complete.size(),impl_->approved_marks.size(),impl_->pending_bytes,elapsed);
        if(d){
            d->projection_persisted_depth=impl_->persisted_depth;d->vision_commit_ms=elapsed;
            d->vision_commit_status=published?"commit_finished":"commit_rolled_back";
            if(!published)for(int n:complete)d->mark(n,"commit_rolled_back");
            d->close_pending("vision_mark_unavailable");
        }
        impl_->pending.clear();impl_->pending_bytes=0;
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    std::size_t ready = 0;
    for (int n : priority) {
        if (poll && !poll()) {
            if(d)for(int remaining:priority)
                if(remaining==end || capture.contains(remaining)) {
                    // Preserve results of marks already saved/verified earlier in this pass.
                    for(size_t i=0;i<d->mark_count;++i)if(d->marks[i].depth==remaining &&
                        std::string_view(d->marks[i].status)=="not_reached")d->mark(remaining,"cancelled");
                }
            break;
        }
        if (n == end) save(s, ids, n, priority, poll,d);
        else if (capture.contains(n)) {
            if (capture.complete(n)) {
                ++ready;
                save_image(s, ids, n, priority, poll, &capture,d);
            } else {
                // In particular, never persist a ring when an earlier key
                // position had already been evicted by a previous truncation.
                if(d)d->mark(n,"incomplete_swa");
                std::fprintf(stderr, "HY4_CHECKPOINT skipped %d tokens (incomplete SWA image)\n", n);
            }
        }
    }
    if(end==int(ids.size())) {
        const auto primary=priority.front();
        const auto identity=impl_->identity_at(s,primary);
        const auto bytes=40+identity.size()+uint64_t(primary)*4+total(checkpoint_ranges(s,primary));
        const bool committed=!impl_->transaction||((!poll||poll())&&impl_->verify(s)&&impl_->primary_committable(s,ids,primary,total(checkpoint_ranges(s,primary))));
        impl_->finish_write(committed);
        if(d&&(!committed||!impl_->valid))for(int n:priority)
            for(size_t i=0;i<d->mark_count;++i)if(d->marks[i].depth==n&&std::string_view(d->marks[i].status)=="saved")d->mark(n,"commit_rolled_back");
    }
    if (capture.active()) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "HY4_CHECKPOINT_PREFILL route=inline begin=%d end=%d ready=%zu marks=%zu host_bytes=%zu save_ms=%.3f\n",
                     capture.begin, end, ready, capture.marks(), capture.bytes(), ms);
    }
}

void DiskCheckpoints::save(const ServeState& s, const std::vector<int32_t>& ids, int depth,
                           const std::vector<int>& priority, const std::function<bool()>& poll, CacheDiagnostics* d) {
    save_image(s, ids, depth, priority, poll, nullptr,d);
}

void DiskCheckpoints::save_image(const ServeState& s, const std::vector<int32_t>& ids, int depth,
                                 const std::vector<int>& priority, const std::function<bool()>& poll,
                                 const PrefillCheckpointCapture* capture, CacheDiagnostics* d) {
    if(!impl_ || !impl_->verify(s)){if(d)d->mark(depth,"store_unavailable");return;}
    if(depth<=0 || depth>=int(ids.size()) || depth>s.cache->len || depth%std::max(1,s.g->idx_kpool)) {
        if(d)d->mark(depth,"invalid_or_unreached_depth");return;
    }
    auto* idx=forward_indexer(*s.fo->dense);
    if (idx && (idx->valid_pos<depth || idx->n_pool<depth/idx->kpool)) {if(d)d->mark(depth,"indexer_unavailable");return;}
    if (s.g->idx_key_dim>0 && !idx && (!std::getenv("STRATA_HY4_FLASH_INDEXER") ||
        std::atoi(std::getenv("STRATA_HY4_FLASH_INDEXER"))!=0)) {if(d)d->mark(depth,"indexer_unavailable");return;}
    if (std::find(priority.begin(),priority.end(),depth)==priority.end()) return;
    if(!impl_->can_save(s,depth)){if(d)d->mark(depth,"vision_mark_unavailable");return;}
    const auto identity=impl_->identity_at(s,depth);
    const auto name=cp::name_for(identity,ids.data(),depth);
    const auto expected=40+identity.size()+uint64_t(depth)*4+total(checkpoint_ranges(s,depth,capture));
    if (impl_->store.has_expected_size(name,expected)) {if(d)d->mark(depth,"existing");return;}
    checked(own::device_sync());
    // Validate *actual* ring tags, not an estimate from the host length: a prior
    // mark behind a truncated live donor may no longer have its predecessor rows.
    const auto& kv=*s.cache;
    if (!capture) for(int b=0;b<kv.n_blocks;++b) if(kv.block_is_ring(b)) {
        const int cap=kv.capacity_of(b);
        std::vector<int32_t> pos(static_cast<size_t>(cap));
        checked(cudaMemcpy(pos.data(),kv.ring_kv_pos[b],pos.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
        for(int p=std::max(0,depth-std::max(0,kv.swa_window-1));p<depth;++p)
            if(pos[p%cap]!=p) {if(d)d->mark(depth,"swa_gap");return;}
    }
    // Sparse MLA and completed indexer groups behind depth were never
    // overwritten. Use the saved host rings for an interior semantic mark,
    // or stream live rings at an ordinary invocation boundary.
    auto ranges=checkpoint_ranges(s,depth,capture);
    std::vector<std::string> protect;
    for (int n : priority) {
        if(n==depth) {
            if(!impl_->picture)break;
            continue;
        }
        if(impl_->can_save(s,n))protect.push_back(cp::name_for(impl_->identity_at(s,n),ids.data(),n));
    }
    cp::Store::IoReport report;
    const bool standalone=!impl_->request_write&&!impl_->publishing;
    if(!impl_->begin_write()){if(d)d->mark(depth,"transaction_unavailable");return;}
    bool ok=impl_->store.save(identity,ids.data(),depth,total(ranges),protect,
        [&](uint64_t at,uint8_t* b,size_t n){return transfer(ranges,at,b,n,false);},poll,impl_->protected_rows,&report);
    if (ok && !impl_->verify(s)) {
        // Store ownership excludes other readers while the changed model is live.
        for(const auto& e:impl_->store.candidates_by_prefix(ids,0,[&](int n){return impl_->identity_at(s,n);}))
            if(e.depth==depth) {impl_->store.discard(e);break;}
        ok=false;report.status="model_identity_changed";
    }
    if(ok&&std::string_view(report.status)=="saved")impl_->written.push_back(name);
    if(standalone)impl_->finish_write(ok);
    if(d)d->mark(depth,report.status);
    std::fprintf(stderr,"HY4_CHECKPOINT %s %d tokens\n",ok?"saved":"skipped",depth);
}
} // namespace strata::hy4_flash
