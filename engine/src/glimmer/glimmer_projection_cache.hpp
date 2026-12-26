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

enum class ProjectionOrigin { Encoded, Ram, Disk };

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
                  ProjectionOrigin& origin, std::string& err, const Poll& poll, Encode&& encode, bool write_disk = true) {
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
                Store store(dir, disk_bytes, kv_count);
                if (auto value = store.read_projection(key, source, dim, alive)) return {std::move(value), true};
                const bool saved = write_disk && write_if_missing && alive() &&
                    store.save_projection(key, *write_if_missing, alive);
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

    bool read(uint64_t offset, float* dst, size_t count) const {
        return offset <= size_ && count <= (size_ - offset) / sizeof(float) &&
            transfer(false, offset, reinterpret_cast<uint8_t*>(dst), nullptr, count * sizeof(float));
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
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

struct ProjectionPreparation {
    size_t ram = 0, disk = 0, encoded = 0, duplicate = 0;
    uint64_t ram_bytes = 0, scratch_bytes = 0;
};

template<class Encode>
bool prepare_projections(ProjectionCache& cache, const std::string& context, int dim,
                         const fs::path& dir, uint64_t disk_bytes, size_t kv_count,
                         const std::vector<std::string>& paths, std::vector<PreparedImageProjection>& out,
                         ProjectionPreparation& stats, std::string& err, const Poll& poll, Encode&& encode,
                         uint64_t ram_limit = kMaxProjectedRowsBytes,
                         uint64_t scratch_limit = uint64_t{1} << 30, bool write_disk = true) {
    out.clear();
    err.clear();
    stats = {};
    std::vector<PreparedImageProjection> prepared;
    std::vector<std::pair<ProjectionKey, size_t>> keys;
    std::shared_ptr<ProjectionScratch> scratch;
    for (const auto& path : paths) {
        if (poll && !poll()) { err = "cancelled"; return false; }
        std::vector<uint8_t> bytes;
        if (!read_semantic_image_bytes(fs::path(std::u8string(path.begin(), path.end())), bytes, err))
            return false;
        ProjectionKey key{};
        if (!projection_key(context, bytes, key, poll)) { err = "cancelled"; return false; }
        const auto duplicate = std::find_if(keys.begin(), keys.end(), [&](const auto& item) { return item.first == key; });
        if (duplicate != keys.end()) {
            auto same = prepared[duplicate->second];
            prepared.push_back(std::move(same));
            ++stats.duplicate;
            continue;
        }
        ProjectionOrigin where{};
        auto image = cache.resolve(key, bytes, dim, dir, disk_bytes, kv_count, where, err, poll, encode, write_disk);
        if (!image) return false;
        const auto n = image->byte_size();
        PreparedImageProjection result{{0, image->tokens, image->digest}, key, image->rows.size(), {}, {}};
        if (n <= ram_limit - stats.ram_bytes) {
            result.rows = std::shared_ptr<const std::vector<float>>(image, &image->rows);
            stats.ram_bytes += n;
        } else {
            if (n > scratch_limit - stats.scratch_bytes) {
                err = "unique projected rows exceed RAM and request scratch limits";
                return false;
            }
            if (!scratch) scratch = std::make_shared<ProjectionScratch>(scratch_limit);
            uint64_t at = 0;
            if (!scratch->append(image->rows, at, poll)) {
                err = "exact projection scratch unavailable";
                return false;
            }
            const auto count = result.elements;
            result.read = [scratch, at, count](size_t offset, float* dst, size_t elems) {
                return offset <= count && elems <= count - offset &&
                    scratch->read(at + offset * sizeof(float), dst, elems);
            };
            stats.scratch_bytes += n;
        }
        if (where == ProjectionOrigin::Ram) ++stats.ram;
        else if (where == ProjectionOrigin::Disk) ++stats.disk;
        else ++stats.encoded;
        keys.emplace_back(key, prepared.size());
        prepared.push_back(std::move(result));
    }
    if (poll && !poll()) { err = "cancelled"; return false; }
    out = std::move(prepared);
    return true;
}

} // namespace strata::glimmer::checkpoint
