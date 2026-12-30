#pragma once
// Canonical exact F32 projection cache for CUDA solo semantic vision only.
// Legacy image paths still use their own BF16 cache and never enter here.
#include "glimmer_checkpoint.hpp"
#include <list>
#include <random>

namespace strata::glimmer::checkpoint {

inline std::string projection_context(const std::string& model_runtime,
                                      const std::string& projector,
                                      unsigned cpu_count, const char* vision_simd) {
    NumericalIdentity id;
    id.string("muse-semantic-projection-f32-v1");
    id.string(model_runtime);
    id.string(projector);
    id.numbers(cpu_count, vision_simd != nullptr);
    if (vision_simd) id.string(vision_simd);
    return std::move(id.bytes);
}

enum class ProjectionOrigin { Encoded, Ram, Disk, ActiveSpill };

inline PreparedImageProjection prepared_projection(const ProjectionKey& key,
                                                     const std::shared_ptr<const ImageProjection>& image) {
    return {{0, image->tokens, image->digest}, key, image->rows.size(),
            std::shared_ptr<const std::vector<float>>(image, &image->rows), {}, image->nx, image->ny};
}

class ProjectionCache {
public:
    using Value = std::shared_ptr<const ImageProjection>;

    explicit ProjectionCache(uint64_t bytes = kMaxProjectedRowsBytes)
        : max_ram_bytes_(std::min(bytes, kMaxProjectedRowsBytes)) {}

    // Called by the engine's serialized CUDA solo request loop. The RAM
    // cache owns immutable entries; callers can keep a shared view through
    // prefill even if the entry is subsequently removed from the LRU.
    template<class Encode>
    Value resolve(const ProjectionKey& key, const std::vector<uint8_t>& source, int dim,
                  const fs::path& dir, uint64_t disk_bytes, size_t kv_count,
                  ProjectionOrigin& origin, std::string& err, const Poll& poll, Encode&& encode, bool write_disk = true,
                  const ProjectionProtection& protect = {}, Store* borrowed = nullptr,bool finite_only=false,bool preserve_transient=false) {
        err.clear();
        bool cancelled = false;
        const auto alive = [&] {
            if (poll && !poll()) cancelled = true;
            return !cancelled;
        };
        const auto cancel = [&]() -> Value { err = "cancelled"; return {}; };
        if (!alive()) return cancel();
        // Never hold the checkpoint lock while the encoder is running.
        struct Disk { Value image; bool backed = false; };
        const auto disk = [&](const ImageProjection* write_if_missing) -> Disk {
            if (dir.empty() || !disk_bytes || !kv_count || !alive()) return {};
            try {
                std::unique_ptr<Store> owned;
                if(!borrowed) owned=std::make_unique<Store>(dir,disk_bytes,kv_count);
                Store& store=borrowed?*borrowed:*owned;
                if (auto value = store.read_projection(key,source,dim,alive,finite_only,preserve_transient)) return {std::move(value), true};
                const bool saved = write_disk && write_if_missing && alive() &&
                    store.save_projection(key, *write_if_missing, alive, protect);
                return {{}, saved};
            } catch (const std::filesystem::filesystem_error&) {
                return {}; // optional cache; fresh encoding remains available
            }
        };
        const auto hit = std::find_if(lru_.begin(), lru_.end(),
                                      [&](const RamEntry& e) { return e.key == key && e.image->dim == dim; });
        if (hit != lru_.end()) {
            // A read-only start or unavailable storage can leave only an
            // in-memory projection. Publish those *same* rows before a later
            // write-enabled request saves a KV snapshot that depends on them.
            if (write_disk && (!hit->backed || !Store::projection_matches(dir, key, *hit->image))) {
                auto backed = disk(hit->image.get());
                if (!alive()) return cancel();
                if (backed.image && backed.image->digest != hit->image->digest) {
                    // Another process already published a different canonical
                    // projection. Do not mix its persisted rows with our old
                    // live KV; the exact image digest will force a safe miss.
                    ram_bytes_ -= hit->image->byte_size();
                    lru_.erase(hit);
                    origin = ProjectionOrigin::Disk;
                    return remember(key, std::move(backed.image), true, true);
                }
                hit->backed = backed.backed;
            }
            if (!alive()) return cancel();
            lru_.splice(lru_.begin(), lru_, hit);
            origin = ProjectionOrigin::Ram;
            return lru_.front().image;
        }
        if (auto cached = disk(nullptr); cached.image) {
            origin = ProjectionOrigin::Disk;
            return remember(key, std::move(cached.image), false, true);
        }
        if (!alive()) return cancel();

        auto image = std::make_shared<ImageProjection>();
        if (!encode(source, *image, err)) return {};
        if (finite_only&&!image->finite()) {err="non-finite projected image rows";return {};}
        if (image->dim != dim || !image->valid()) {
            err = "invalid projected image geometry or size";
            return {};
        }
        if (!projection_digest(*image, source, image->digest, alive)) return cancel();

        // Another process may have published this key while we encoded.
        // Consume its verified rows rather than replacing them with a
        // numerically different transient CPU/GPU fallback result.
        auto backed = disk(image.get());
        if (!alive()) return cancel();
        if (backed.image) {
            origin = ProjectionOrigin::Disk;
            return remember(key, std::move(backed.image), false, true);
        }
        origin = ProjectionOrigin::Encoded;
        return remember(key, std::move(image), true, backed.backed);
    }

    // One active exact working set, separate from the RAM LRU and the
    // evictable persistent sidecars. Keep the immutable rows, not just a
    // source key that could later be re-encoded to slightly different F32.
    void retain(const std::vector<PreparedImageProjection>& images) noexcept try {
        std::vector<PreparedImageProjection> next;
        next.reserve(images.size());
        for (const auto& image : images) {
            if (std::none_of(next.begin(), next.end(), [&](const auto& item) {
                    return item.projection_key == image.projection_key;
                })) {
                auto copy = image;
                copy.span.end -= copy.span.begin;
                copy.span.begin = 0;
                next.push_back(std::move(copy));
            }
        }
        active_.swap(next);
    } catch (const std::bad_alloc&) {
        // This cache is optional; the completed result remains valid.
    }

    void drop_failed_spill() noexcept;

    std::shared_ptr<ProjectionScratch> active_scratch() const {
        for (const auto& image : active_) if (image.scratch) return image.scratch;
        return {};
    }

    bool active_projection(const ProjectionKey& key, const std::vector<uint8_t>& source, int dim,
                           const fs::path& dir, uint64_t disk_bytes, size_t kv_count,
                           const ProjectionProtection& protect, bool write_disk,
                           PreparedImageProjection& out, ProjectionOrigin& origin, const Poll& poll,
                           Store* borrowed = nullptr,bool finite_only=false,bool preserve_transient=false) {
        const auto it = std::find_if(active_.begin(), active_.end(), [&](const auto& item) {
            return item.projection_key == key && item.elements ==
                static_cast<uint64_t>(item.span.end) * dim;
        });
        if (it == active_.end()) return false;
        out = *it;
        origin = out.rows ? ProjectionOrigin::Ram : ProjectionOrigin::ActiveSpill;
        if (!write_disk || dir.empty() || !disk_bytes || !kv_count || (poll && !poll()) ||
            Store::projection_matches(dir, key, out.span.end, out.grid_x, out.grid_y, dim, out.span.digest)) return true;
        try {
            // Another process may have published different exact rows.
            // Keep the live working set immutable; the normal locked
            // conflict check prevents publishing KV under the other variant.
            std::unique_ptr<Store> owned;
            if(!borrowed)owned=std::make_unique<Store>(dir,disk_bytes,kv_count);
            Store& store=borrowed?*borrowed:*owned;
            if (store.read_projection(key,source,dim,poll,finite_only,preserve_transient)) return true;
            if (store.can_admit_projection(out.elements * sizeof(float), protect) &&
                !(poll && !poll())) {
                ImageProjection image;
                image.tokens = out.span.end;
                image.nx = out.grid_x;
                image.ny = out.grid_y;
                image.dim = dim;
                image.digest = out.span.digest;
                if (out.rows) image.rows = *out.rows;
                else {
                    image.rows.resize(out.elements);
                    if (!out.read(0, image.rows.data(), image.rows.size())) return true;
                }
                // Validate materialized scratch bytes before persistent
                // publication, independently of the already-matched key.
                ProjectionKey actual{};
                if (projection_digest(image, source, actual, poll) && actual == image.digest)
                    store.save_projection(key, image, poll, protect);
            }
        } catch (const std::filesystem::filesystem_error&) {
            // The exact active copy still works when persistence is unavailable.
        }
        return true;
    }

private:
    struct RamEntry { ProjectionKey key; Value image; bool backed; };
    Value remember(const ProjectionKey& key, Value image, bool replace_ram, bool backed) {
        const auto bytes = image->byte_size();
        // A disk hit can fill spare RAM, but must not evict an existing
        // working set. Otherwise a single absent image at the start of a
        // long append repeatedly evicts the next still-hot image (scan thrash).
        if (bytes <= max_ram_bytes_ && (replace_ram ||
            (ram_bytes_ <= max_ram_bytes_ - bytes && lru_.size() < kMaxProjectionFiles))) {
            while (ram_bytes_ > max_ram_bytes_ - bytes || lru_.size() == kMaxProjectionFiles) {
                ram_bytes_ -= lru_.back().image->byte_size();
                lru_.pop_back();
            }
            lru_.push_front({key, image, backed});
            ram_bytes_ += bytes;
        }
        return image;
    }
    uint64_t max_ram_bytes_ = 0, ram_bytes_ = 0;
    std::list<RamEntry> lru_;
    std::vector<PreparedImageProjection> active_;
};

// A request with more image rows than its RAM budget still participates in
// exact KV matching. Keep only the overflow in one ephemeral, private file;
// no temporary path, handles or data survive process exit. This is scratch,
// not a checkpoint or an additional persistent cache.
class ProjectionScratch {
public:
    explicit ProjectionScratch(uint64_t limit) : limit_(limit) {}
    ProjectionScratch(const ProjectionScratch&) = delete;
    ProjectionScratch& operator=(const ProjectionScratch&) = delete;
    ~ProjectionScratch() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    bool append(const std::vector<float>& values, uint64_t& offset, const Poll& poll) {
        const auto bytes = values.size() * sizeof(float);
        if (!bytes || bytes > limit_ - size_ || (poll && !poll()) || !open()) return false;
        offset = size_;
        const auto* src = reinterpret_cast<const uint8_t*>(values.data());
        for (size_t done = 0; done < bytes;) {
            const auto n = std::min(kBlock, bytes - done);
            if ((poll && !poll()) || !transfer(true, size_ + done, nullptr, src + done, n)) return false;
            done += n;
        }
        size_ += bytes;
        return true;
    }

    bool append_from(const PreparedImageProjection& image, uint64_t& offset, const Poll& poll) {
        if (image.rows) return append(*image.rows, offset, poll);
        const auto bytes = static_cast<uint64_t>(image.elements) * sizeof(float);
        if (!image.read || !bytes || bytes > limit_ - size_ || (poll && !poll()) || !open()) return false;
        offset = size_;
        std::vector<float> buffer(std::min<size_t>(image.elements, kBlock / sizeof(float)));
        for (size_t done = 0; done < image.elements;) {
            const size_t n = std::min(buffer.size(), image.elements - done);
            if ((poll && !poll()) || !image.read(done, buffer.data(), n) ||
                !transfer(true, size_ + done * sizeof(float), nullptr,
                          reinterpret_cast<const uint8_t*>(buffer.data()), n * sizeof(float))) return false;
            done += n;
        }
        size_ += bytes;
        return true;
    }

    uint64_t remaining() const noexcept { return limit_ - size_; }
    uint64_t limit() const noexcept { return limit_; }

    bool read_failed() const noexcept { return read_failed_; }

    bool read(uint64_t offset, float* dst, size_t count) const {
        if (read_failed_ || offset > size_ || count > (size_ - offset) / sizeof(float)) return false;
        if (!transfer(false, offset, reinterpret_cast<uint8_t*>(dst), nullptr, count * sizeof(float))) {
            read_failed_ = true;
            return false;
        }
        return true;
    }

private:
    bool open() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) return true;
        std::error_code ec;
        const auto dir = fs::temp_directory_path(ec);
        if (ec) return false;
        std::random_device rd;
        for (int attempt = 0; attempt < 8; ++attempt) {
            const auto path = dir / ("strata-muse-projections-" + std::to_string(rd()) + "-" +
                                     std::to_string(rd()) + ".tmp");
            handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                  CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (handle_ != INVALID_HANDLE_VALUE) return true;
            if (GetLastError() != ERROR_FILE_EXISTS) return false;
        }
        return false;
#else
        if (fd_ >= 0) return true;
        std::error_code ec;
        const auto dir = fs::temp_directory_path(ec);
        if (ec) return false;
        const auto tpl = (dir / "strata-muse-projections-XXXXXX").native();
        std::vector<char> path(tpl.begin(), tpl.end());
        path.push_back('\0');
        fd_ = ::mkstemp(path.data());
        if (fd_ < 0) return false;
        if (::unlink(path.data()) != 0 || ::fcntl(fd_, F_SETFD, FD_CLOEXEC) != 0) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        return true;
#endif
    }

    bool transfer(bool write, uint64_t offset, uint8_t* dst, const uint8_t* src, size_t n) const {
#ifdef _WIN32
        // Only the serialized request thread uses the scratch handle.
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(handle_, pos, nullptr, FILE_BEGIN)) return false;
        while (n > 0) {
            DWORD done = 0;
            const auto step = static_cast<DWORD>(std::min(n, kBlock));
            const BOOL ok = write ? WriteFile(handle_, src, step, &done, nullptr)
                                  : ReadFile(handle_, dst, step, &done, nullptr);
            if (!ok || done == 0) return false;
            if (write) src += done; else dst += done;
            n -= done;
        }
#else
        while (n > 0) {
            const auto step = std::min(n, kBlock);
            const auto done = write ? ::pwrite(fd_, src, step, static_cast<off_t>(offset))
                                    : ::pread(fd_, dst, step, static_cast<off_t>(offset));
            if (done < 0 && errno == EINTR) continue;
            if (done <= 0) return false;
            offset += static_cast<size_t>(done);
            if (write) src += done; else dst += done;
            n -= static_cast<size_t>(done);
        }
#endif
        return true;
    }

    uint64_t limit_ = 0, size_ = 0;
    mutable bool read_failed_ = false;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

inline void ProjectionCache::drop_failed_spill() noexcept {
    // A real OS read failure cannot leave a permanently poisoned set. The
    // next request still checks exact disk rows or safely re-encodes.
    std::erase_if(active_, [](const auto& image) { return image.scratch && image.scratch->read_failed(); });
}

struct ProjectionPreparation {
    size_t ram = 0, disk = 0, encoded = 0, duplicate = 0, retained_spill = 0;
    uint64_t ram_bytes = 0, scratch_bytes = 0;
};

template<class SourceReader,class Encode>
bool prepare_projection_sources(ProjectionCache& cache, const std::string& context, int dim,
                         const fs::path& dir, uint64_t disk_bytes, size_t kv_count,
                         size_t source_count, SourceReader&& read_source, std::vector<PreparedImageProjection>& out,
                         ProjectionPreparation& stats, std::string& err, const Poll& poll, Encode&& encode,
                         uint64_t ram_limit = kMaxProjectedRowsBytes,
                         uint64_t scratch_limit = uint64_t{1} << 30, bool write_disk = true,
                         bool retain = true, Store* borrowed = nullptr,bool finite_only=false,bool preserve_transient=false) {
    out.clear();
    err.clear();
    stats = {};
    cache.drop_failed_spill();
    struct Source { ProjectionKey key; size_t index; };
    std::vector<Source> sources;
    std::vector<std::pair<ProjectionKey, size_t>> unique;
    ProjectionProtection protect;
    std::vector<uint8_t> bytes;
    const auto source_key = [&](size_t index, ProjectionKey& key) {
        if (poll && !poll()) { err = "cancelled"; return false; }
        if (!read_source(index,bytes,err)) return false;
        if (!projection_key(context, bytes, key, poll)) { err = "cancelled"; return false; }
        return true;
    };
    // Mark every requested key *before* admitting any projection. A miss
    // near the front must not evict an exact hit later in the same scan.
    for (size_t i = 0; i < source_count; ++i) {
        ProjectionKey key{};
        if (!source_key(i, key)) return false;
        const auto hit = std::find_if(unique.begin(), unique.end(), [&](const auto& item) { return item.first == key; });
        if (hit != unique.end()) {
            sources.push_back({key, hit->second});
            ++stats.duplicate;
        } else {
            const size_t index = unique.size();
            sources.push_back({key, index});
            unique.emplace_back(key, index);
            protect.push_back(Store::projection_file_name(key));
        }
    }
    std::vector<PreparedImageProjection> prepared;
    auto scratch = cache.active_scratch();
    if (scratch && scratch->limit() != scratch_limit) scratch.reset();
    bool compacted = false;
    const auto put_spill = [&](PreparedImageProjection& image) {
        uint64_t at = 0;
        if (!scratch->append_from(image, at, poll)) {
            err = "exact projection scratch unavailable";
            return false;
        }
        const auto count = image.elements;
        image.rows.reset();
        image.scratch = scratch;
        image.read = [scratch, at, count](size_t offset, float* dst, size_t elems) {
            return offset <= count && elems <= count - offset &&
                scratch->read(at + offset * sizeof(float), dst, elems);
        };
        return true;
    };
    const auto spill = [&](PreparedImageProjection& image, uint64_t n) {
        if (image.scratch && image.scratch == scratch) return true;
        if (!scratch || n > scratch->remaining()) {
            if (compacted) { err = "exact projection scratch unavailable"; return false; }
            scratch = std::make_shared<ProjectionScratch>(scratch_limit);
            compacted = true;
            for (auto& previous : prepared)
                if (!previous.rows && !put_spill(previous)) return false;
        }
        return put_spill(image);
    };
    for (size_t i = 0; i < source_count; ++i) {
        const auto& src = sources[i];
        if (src.index < prepared.size()) {
            // Even repeated paths are revalidated across the preflight
            // boundary; a changed file must not inherit the previous rows.
            ProjectionKey current{};
            if (!source_key(i, current)) return false;
            if (current != src.key) { err = "image file changed after cache preflight"; return false; }
            continue;
        }
        ProjectionKey current{};
        if (!source_key(i, current)) return false;
        if (current != src.key) { err = "image file changed after cache preflight"; return false; }
        ProjectionOrigin where{};
        PreparedImageProjection result;
        if (!cache.active_projection(src.key, bytes, dim, dir, disk_bytes, kv_count, protect,
                                     write_disk,result,where,poll,borrowed,finite_only,preserve_transient)) {
            auto image = cache.resolve(src.key, bytes, dim, dir, disk_bytes, kv_count, where, err, poll,
                                       encode,write_disk,protect,borrowed,finite_only,preserve_transient);
            if (!image) return false;
            result = prepared_projection(src.key, image);
        }
        if (poll && !poll()) { err = "cancelled"; return false; }
        const auto n = static_cast<uint64_t>(result.elements) * sizeof(float);
        if (result.rows && n <= ram_limit - stats.ram_bytes) {
            stats.ram_bytes += n;
        } else {
            if (n > scratch_limit - stats.scratch_bytes) {
                err = "exact projection working set exceeds RAM and scratch budgets (RAM " +
                    std::to_string(ram_limit) + " bytes; scratch " + std::to_string(scratch_limit) +
                    " bytes; required scratch at least " + std::to_string(stats.scratch_bytes + n) + " bytes)";
                return false;
            }
            // A normal append extends the same private file; only an
            // edit with dead slots (or a new budget) needs bounded compaction.
            if (!spill(result, n)) return false;
            stats.scratch_bytes += n;
        }
        if (where == ProjectionOrigin::Ram) ++stats.ram;
        else if (where == ProjectionOrigin::Disk) ++stats.disk;
        else if (where == ProjectionOrigin::ActiveSpill) ++stats.retained_spill;
        else ++stats.encoded;
        prepared.push_back(std::move(result));
    }
    if (poll && !poll()) { err = "cancelled"; return false; }
    out.reserve(sources.size());
    for (const auto& src : sources) out.push_back(prepared[src.index]);
    if (retain) cache.retain(out);
    return true;
}

template<class Encode>
bool prepare_projections(ProjectionCache& cache, const std::string& context, int dim,
                         const fs::path& dir, uint64_t disk_bytes, size_t kv_count,
                         const std::vector<std::string>& paths, std::vector<PreparedImageProjection>& out,
                         ProjectionPreparation& stats, std::string& err, const Poll& poll, Encode&& encode,
                         uint64_t ram_limit = kMaxProjectedRowsBytes,
                         uint64_t scratch_limit = uint64_t{1} << 30, bool write_disk = true,
                         bool retain = true) {
    auto reader=[&](size_t index,std::vector<uint8_t>& bytes,std::string& why) {
        const auto& path=paths[index];
        return read_semantic_image_bytes(fs::path(std::u8string(path.begin(),path.end())),bytes,why);
    };
    return prepare_projection_sources(cache,context,dim,dir,disk_bytes,kv_count,paths.size(),reader,out,
        stats,err,poll,std::forward<Encode>(encode),ram_limit,scratch_limit,write_disk,retain);
}

inline bool projection_working_set_size(const std::vector<PreparedImageProjection>& images,int depth,
                                        uint64_t& bytes,size_t& count) {
    ProjectionProtection keys;bytes=0;
    for(const auto& image:images) {
        if(image.span.end>depth)break;
        auto name=Store::projection_file_name(image.projection_key);
        if(std::find(keys.begin(),keys.end(),name)!=keys.end())continue;
        keys.push_back(std::move(name));
        const auto n=Store::projection_disk_bytes(image.elements*sizeof(float));
        if(n>std::numeric_limits<uint64_t>::max()-bytes)return false;
        bytes+=n;
    }
    count=keys.size();return true;
}
enum class RestartProjectionStatus { Complete, Quota, Io };

inline RestartProjectionStatus persist_working_set(
    Store& store, const fs::path& dir, const std::vector<PreparedImageProjection>& images,
    int dim, int depth, uint64_t checkpoint_bytes, const std::string& checkpoint_name,
    ProjectionProtection& protected_rows, uint64_t& bytes, const Poll& poll,
    const std::vector<std::string>& preferred_kv = {}) {
    ProjectionProtection keys;
    std::vector<const PreparedImageProjection*> missing;
    uint64_t missing_bytes = 0;
    bytes = 0;
    for (const auto& image : images) {
        if (image.span.end > depth) break;
        auto name = Store::projection_file_name(image.projection_key);
        if (std::find(keys.begin(), keys.end(), name) != keys.end()) continue;
        keys.push_back(std::move(name));
        const auto n = Store::projection_disk_bytes(image.elements * sizeof(float));
        bytes += n;
        if (!Store::projection_matches(dir, image.projection_key, image.span.end - image.span.begin,
                                       image.grid_x, image.grid_y, dim, image.span.digest)) {
            missing.push_back(&image);
            missing_bytes += n;
        }
    }
    if (poll && !poll()) return RestartProjectionStatus::Io;
    // The usual no-miss request doesn't evict or rewrite anything here.
    // The mark planner still reserves these existing dependency bytes.
    if (!store.projection_working_set_fits(keys.size(), bytes, checkpoint_bytes))
        return RestartProjectionStatus::Quota;
    if (!missing.empty() && !store.reserve_projection_working_set(keys, bytes, missing_bytes,
                                            missing.size(), checkpoint_bytes, checkpoint_name, preferred_kv))
        return RestartProjectionStatus::Io;
    for (const auto* image : missing) {
        if (poll && !poll()) return RestartProjectionStatus::Io;
        ImageProjection row;
        row.tokens = image->span.end - image->span.begin;
        row.nx = image->grid_x;
        row.ny = image->grid_y;
        row.dim = dim;
        row.digest = image->span.digest;
        // These are the same already-verified immutable rows prepared for
        // this request. A fresh encoder is never called here.
        if (image->rows) row.rows = *image->rows;
        else {
            row.rows.resize(image->elements);
            if (!image->read(0, row.rows.data(), row.rows.size())) return RestartProjectionStatus::Io;
        }
        if (!store.save_projection(image->projection_key, row, poll, keys)) return RestartProjectionStatus::Io;
    }
    protected_rows = std::move(keys);
    return RestartProjectionStatus::Complete;
}

} // namespace strata::glimmer::checkpoint
