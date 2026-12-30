#pragma once
// Immutable semantic KV files. The CUDA engine supplies exact ranges and
// transfers; the file store knows nothing about device pointers or prompts.
#include <algorithm>
#include <array>
#include <cmath>
#include "glimmer_runtime_flags.hpp"
#include "glimmer_image_identity.hpp"
#include <cstdlib>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace strata::glimmer::checkpoint {
namespace fs = std::filesystem;
constexpr uint64_t kMagic = 0x31564b4553554dull; // MUSEKV1, little endian
constexpr size_t kBlock = 4u << 20;
constexpr size_t kMaxIdentity = 64u << 10;
constexpr uint64_t kMaxFile = uint64_t{1} << 42;
constexpr int kMaxMarks = 5; // compatible with the Qwen semantic mark envelope

// This limit bounds checkpoint preparation, not accepted inference images.
// Read from one opened file and do not allocate for an oversized source.
constexpr std::streamoff kMaxSemanticImageBytes = std::streamoff{64} * 1024 * 1024;
inline bool read_semantic_image_bytes(const fs::path& file, std::vector<uint8_t>& bytes,
                                      std::string& err) {
    bytes.clear();
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size <= 0 || size > kMaxSemanticImageBytes) {
        err = "semantic image input must be a readable file of at most 64 MiB";
        return false;
    }
    in.seekg(0);
    bytes.resize(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)
        || in.peek() != std::char_traits<char>::eof()) {
        bytes.clear();
        err = "image file changed or could not be read";
        return false;
    }
    return true;
}

// An inexpensive, non-cryptographic integrity check. Model identity and
// prefix matching use exact bytes, not this hash or the filename alone.
struct Hash {
    uint64_t h = 14695981039346656037ull;
    void add(const void* ptr, size_t n) noexcept {
        auto p = static_cast<const uint8_t*>(ptr);
        for (; n >= 8; n -= 8, p += 8) {
            uint64_t x;
            std::memcpy(&x, p, 8);
            h = (h ^ x) * 1099511628211ull;
            h ^= h >> 29;
        }
        for (; n; --n, ++p) h = (h ^ *p) * 1099511628211ull;
    }
};

// A length-framed identity: no ambiguous concatenation of model or flag
// strings. Store compares the complete identity, not merely its filename hash.
struct NumericalIdentity {
    std::string bytes;

    void number(uint64_t value) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<char>(value >> (i * 8)));
    }
    template <class... T>
    void numbers(T... values) { (number(static_cast<uint64_t>(values)), ...); }
    void string(const std::string& value) {
        number(value.size());
        bytes.append(value);
    }
    void effective_prefill(int chunk, bool fast_exp2, bool sm86_int8) {
        numbers(chunk, fast_exp2, sm86_int8);
    }
    template <class Lookup>
    void environment(Lookup&& lookup) {
        auto record = [&](const char* key) -> const char* {
            const char* value = lookup(key);
            string(key);
            number(value != nullptr);
            if (value) string(value);
            return value;
        };
        // One source of truth: automatically include every knob consulted by
        // the runtime flag parser, even when a new numerical flag is added.
        (void)GlimmerRuntimeFlags::from_env(record);
        for (const char* key : {
            "CUDA_FORCE_PTX_JIT", "CUDA_DISABLE_PTX_JIT", "CUDA_MODULE_LOADING",
            "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "CUBLASLT_WORKSPACE_SIZE",
            "CUBLAS_EMULATE_SINGLE_PRECISION", "CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT",
            "CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_CONTROL", "CUDA_VISIBLE_DEVICES",
            "STRATA_WDDM_BUDGET"}) record(key);
    }
};

// Keep pre-image prefixes in the same namespace as text. Only fully
// consumed images are bound to a checkpoint. Rows inside an image are not
// valid resume points, even when their placeholder token IDs match.
inline std::string image_prefix_identity(const std::string& base, const std::string& projector,
                                         const std::vector<ImageSpan>& images, int depth) {
    if (base.empty() || images.empty() || depth <= images.front().begin) return base;
    if (projector.empty()) return {};
    NumericalIdentity extra;
    extra.string("muse-semantic-vision-v1");
    extra.string(base);
    extra.string(projector);
    for (const auto& im : images) {
        if (depth <= im.begin) break;
        if (depth < im.end) return {};
        extra.numbers(im.begin, im.end);
        extra.bytes.append(reinterpret_cast<const char*>(im.digest.data()), im.digest.size());
    }
    if (extra.bytes.size() > kMaxIdentity) return {};
    return std::move(extra.bytes);
}

// Observed file from the previous request, used for diagnostics only.
struct SnapshotTip {
    int depth = 0;
    std::string name;
    std::string identity;
};

// Read the complete loaded executable once at opt-in startup. A change to
// any separately built CUDA / CPU translation unit, even on an incremental
// relink where the engine object stays unchanged, changes this identity.
// Like the payload hash this detects accidental mismatches, not adversarial
// replacement. If unavailable, do not enable persistent snapshots.
inline std::string binary_identity(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::vector<char> buf(kBlock);
    Hash hash;
    uint64_t size = 0;
    for (;;) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto n = in.gcount();
        if (n > 0) {
            hash.add(buf.data(), static_cast<size_t>(n));
            size += static_cast<uint64_t>(n);
        }
        if (in.bad() || (!in && !in.eof())) return {};
        if (in.eof()) break;
    }
    if (!size) return {};
    NumericalIdentity id;
    id.numbers(size, hash.h);
    return id.bytes;
}

inline std::string executable_identity() {
#ifdef _WIN32
    std::vector<wchar_t> path(32768);
    const auto len = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (len == 0 || len >= path.size()) return {};
    return binary_identity(fs::path(std::wstring(path.data(), len)));
#elif defined(__linux__)
    // /proc/self/exe refers to the running inode even after atomic replacement.
    return binary_identity("/proc/self/exe");
#else
    return {};
#endif
}

inline std::string name_for(const std::string& identity, const int32_t* ids, int depth) {
    Hash h;
    h.add(identity.data(), identity.size());
    h.add(ids, sizeof(int32_t) * static_cast<size_t>(depth));
    char buf[64];
    std::snprintf(buf, sizeof buf, "mkv1-%d-%016llx.mkv", depth, static_cast<unsigned long long>(h.h));
    return buf;
}

struct RingRange { int physical = 0, rows = 0; };
inline std::array<RingRange, 2> ring_ranges(int begin, int end, int ring) noexcept {
    if (begin < 0 || end <= begin || (ring > 0 && end - begin > ring)) return {};
    if (ring <= 0) return {{{begin, end - begin}, {0, 0}}};
    const int first = begin % ring;
    const int count = std::min(end - begin, ring - first);
    return {{{first, count}, {0, end - begin - count}}};
}

// Disk holds both target and DFlash state. A RAM slot holds only target
// state and must not hide an equal-depth paired checkpoint.
inline int paired_disk_search_floor(int cached, bool dflash,
                                   int needed_draft_begin, int64_t valid_draft_begin) noexcept {
    return cached > 0 && dflash && needed_draft_begin < valid_draft_begin ? cached - 1 : cached;
}

inline bool equal_token_prefix(const std::vector<int32_t>& saved,
                               const std::vector<int32_t>& request, int depth) noexcept {
    if (depth <= 0 || static_cast<size_t>(depth) > saved.size() ||
        static_cast<size_t>(depth) > request.size()) return false;
    return std::equal(saved.begin(), saved.begin() + depth, request.begin());
}

struct ByteRange { size_t offset = 0, bytes = 0; };

template <typename Append>
bool head_major_prefix_ranges(int depth, int capacity, int heads, size_t row_bytes, Append&& append) {
    if (depth <= 0 || depth > capacity || heads <= 0 || row_bytes == 0) return false;
    const auto cap = static_cast<size_t>(capacity);
    const auto count = static_cast<size_t>(heads);
    if (cap > std::numeric_limits<size_t>::max() / row_bytes) return false;
    const auto head_stride = cap * row_bytes;
    if (count > std::numeric_limits<size_t>::max() / head_stride) return false;
    const auto used = static_cast<size_t>(depth) * row_bytes;
    for (size_t h = 0; h < count; ++h) append(ByteRange{h * head_stride, used});
    return true;
}

using Transfer = std::function<bool(uint64_t offset, uint8_t* bytes, size_t size)>;
using Poll = std::function<bool()>;  // false on cancellation

struct Entry {
    fs::path path;
    int depth = 0;
    uint64_t bytes = 0;
    fs::file_time_type used{};
};

// Exact projected rows are a separate file type in the same store. They do
// not consume checkpoint slots and cannot evict any KV file on admission.
using ProjectionKey = std::array<uint8_t, 32>;
using ProjectionProtection = std::vector<std::string>;
// Separate persistent/active-spill limits tied to the configured KV budget,
// not a fixed cliff at 1 GiB. Active spill is private, not a persistent entry.
inline constexpr uint64_t projection_budget(uint64_t total) noexcept { return total / 4; }
constexpr uint64_t kMaxProjectedRowsBytes = uint64_t{512} << 20;
constexpr size_t kMaxProjectionFiles = 512;

struct ImageProjection {
    int tokens = 0, nx = 0, ny = 0, dim = 0;
    ProjectionKey digest{};
    std::vector<float> rows;

    uint64_t byte_size() const noexcept { return rows.size() * sizeof(float); }
    bool finite() const noexcept { return std::all_of(rows.begin(),rows.end(),[](float v){return std::isfinite(v);}); }
    bool valid() const noexcept {
        return tokens > 0 && nx > 0 && ny > 0 && dim > 0 &&
            static_cast<uint64_t>(nx) * ny == static_cast<uint64_t>(tokens) &&
            static_cast<uint64_t>(tokens) * dim == rows.size() &&
            byte_size() <= kMaxProjectedRowsBytes;
    }
};

inline bool add_projection_bytes(Sha256& hash, const void* data, size_t size, const Poll& poll) {
    auto p = static_cast<const uint8_t*>(data);
    while (size) {
        if (poll && !poll()) return false;
        const auto n = std::min(size, kBlock);
        hash.update(p, n);
        p += n;
        size -= n;
    }
    return true;
}

inline bool projection_key(const std::string& context, const std::vector<uint8_t>& bytes,
                           ProjectionKey& out, const Poll& poll) {
    Sha256 hash;
    hash.update(context.data(), context.size()); // context is length-framed
    if (!add_projection_bytes(hash, bytes.data(), bytes.size(), poll)) return false;
    out = hash.final();
    return true;
}

inline bool projection_digest(const ImageProjection& image, const std::vector<uint8_t>& bytes,
                              ProjectionKey& out, const Poll& poll) {
    // Preserve the actual exact input identity used by both live and disk KV.
    NumericalIdentity layout;
    layout.numbers(bytes.size(), image.tokens, image.nx, image.ny, image.dim);
    Sha256 hash;
    hash.update(layout.bytes.data(), layout.bytes.size());
    if (!add_projection_bytes(hash, bytes.data(), bytes.size(), poll) ||
        !add_projection_bytes(hash, image.rows.data(), image.byte_size(), poll)) return false;
    out = hash.final();
    return true;
}

// Serialize quotas and publication across engine processes using the same
// dedicated directory. An OS lock is released on process exit even if killed.
class Store {
public:
    struct IoReport {
        const char* status = "not_attempted";
        bool metadata_exact = false;
    };
    Store(const fs::path& dir, uint64_t bytes, size_t count, bool recover_transactions=false)
        : dir_(dir), max_bytes_(bytes), max_count_(count) {
        if (dir_.empty() || !max_bytes_ || !max_count_) { status_="unconfigured"; return; }
        std::error_code ec;
        fs::create_directories(dir_, ec);
        if (ec) { status_="directory_io"; return; }
        const auto lock = dir_ / ".muse-kv.lock";
#ifdef _WIN32
        handle_ = CreateFileW(lock.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            const auto code=GetLastError();
            status_=(code==ERROR_SHARING_VIOLATION || code==ERROR_LOCK_VIOLATION)?"locked":"lock_io";
            return;
        }
#else
        fd_ = ::open(lock.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd_ < 0) { status_="lock_io"; return; }
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            status_=(errno==EWOULDBLOCK || errno==EAGAIN)?"locked":"lock_io";return;
        }
#endif
        try {
            if(recover_transactions && !recover_transaction()) {status_="transaction_recovery_io";return;}
            ok_ = true;
            for (fs::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
                const auto leaf = it->path().filename().string();
                std::error_code fe;
                if (!fs::is_regular_file(it->symlink_status(fe)) || fe) continue;
                if (leaf.ends_with(".partial") &&
                    (filename_depth(leaf.substr(0, leaf.size() - 8)) > 0 ||
                     is_projection_name(leaf.substr(0, leaf.size() - 8)))) {
                    fs::remove(it->path(), fe); // left before atomic publish by a terminated engine
                    continue;
                }
                if (is_projection_name(leaf)) {
                    const auto n = it->file_size(fe);
                    if (fe || n > std::numeric_limits<uint64_t>::max() - projection_bytes_) continue;
                    const auto t = it->last_write_time(fe);
                    projections_.push_back({it->path(), 0, n, fe ? fs::file_time_type{} : t});
                    projection_bytes_ += n;
                    continue;
                }
                const auto depth = filename_depth(leaf);
                if (depth <= 0) continue;
                const auto n = it->file_size(fe);
                if (fe || n > std::numeric_limits<uint64_t>::max() - total_) continue;
                const auto t = it->last_write_time(fe);
                entries_.push_back({it->path(), depth, n, fe ? fs::file_time_type{} : t});
                total_ += n;
            }
            if (ec) {ok_ = false;status_="scan_io";}
            if (ok_) {
                ok_ = trim_projections(projection_limit(), kMaxProjectionFiles) && trim(0, 0, {});
                status_=ok_?"ready":"quota_or_io";
            }
        } catch (...) {
            close_lock();
            throw;
        }
    }
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    ~Store() { close_lock(); }

    bool ok() const noexcept { return ok_; }
    const char* status() const noexcept { return status_; }
    size_t checkpoint_count() const noexcept { return entries_.size(); }
    uint64_t checkpoint_bytes() const noexcept { return total_; }
    size_t quota_evictions() const noexcept { return quota_evictions_; }
    uint64_t projection_bytes() const noexcept {return projection_bytes_;}
    size_t projection_count() const noexcept {return projections_.size();}
    size_t projection_quota_evictions() const noexcept {return projection_quota_evictions_;}
    const fs::path& directory() const noexcept{return dir_;}

    std::vector<Entry> candidates(const std::string& identity, const std::vector<int32_t>& ids, int live) const {
        return candidates_by_prefix(ids, live, [&](int) -> const std::string& { return identity; });
    }

    struct CandidateSummary {
        size_t files = 0, eligible = 0, matched = 0, invalid_identity = 0;
        int deepest = 0, deepest_match = 0;
    };

    template<class IdentityAt>
    std::vector<Entry> candidates_by_prefix(const std::vector<int32_t>& ids, int live,
                                            const IdentityAt& identity_at,
                                            CandidateSummary* summary = nullptr) const {
        std::vector<Entry> hits;
        if (summary) { *summary = {}; summary->files = entries_.size(); }
        for (const auto& entry : entries_) {
            if (entry.depth <= live || static_cast<size_t>(entry.depth) >= ids.size()) continue;
            if (summary) {
                ++summary->eligible;
                summary->deepest = std::max(summary->deepest, entry.depth);
            }
            const auto& identity = identity_at(entry.depth);
            if (identity.empty()) {
                if (summary) ++summary->invalid_identity;
            } else if (entry.path.filename() == name_for(identity, ids.data(), entry.depth)) {
                if (summary) {
                    ++summary->matched;
                    summary->deepest_match = std::max(summary->deepest_match, entry.depth);
                }
                hits.push_back(entry);
            }
        }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.depth > b.depth; });
        return hits;
    }

    void discard(const Entry& e) {
        auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& x) { return x.path == e.path; });
        if (it != entries_.end()) (void)erase(it);
    }

    bool has(const std::string& name) const {
        return std::any_of(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path.filename() == name; });
    }

    bool has_expected_size(const std::string& name, uint64_t expected) {
        auto it=std::find_if(entries_.begin(),entries_.end(),[&](const Entry& e){return e.path.filename()==name;});
        if(it==entries_.end())return false;
        std::error_code ec;
        const auto actual=fs::file_size(it->path,ec);
        if(ec)return true; // transient; never delete
        if(actual!=expected)return !erase(it);
        std::ifstream in(it->path,std::ios::binary);
        Header header{};
        if(!in.read(reinterpret_cast<char*>(header.data()),sizeof(header)))return true; // transient
        const bool structurally_valid=header[0]==kMagic&&header[1]>0&&header[1]<=kMaxIdentity&&
            header[2]>0&&header[2]<=uint64_t(std::numeric_limits<int>::max())&&header[3]>0&&header[3]<=kMaxFile&&
            file_bytes(header)==actual;
        if(!structurally_valid)return !erase(it); // proven malformed header
        return true; // expected size + valid structure; identity collision remains a safe miss
    }
    void touched(const Entry& e) {
        const auto t = fs::file_time_type::clock::now();
        std::error_code ec;
        fs::last_write_time(e.path, t, ec);
        for (auto& x : entries_) if (x.path == e.path) x.used = t;
    }

    bool save(const std::string& identity, const int32_t* ids, int depth, uint64_t payload,
              const std::vector<std::string>& protect, const Transfer& download, const Poll& poll,
              const ProjectionProtection& image_protect = {}, IoReport* report = nullptr) {
        const auto result=[&](bool ok,const char* why){if(report)report->status=why;return ok;};
        if (!ok_ || !valid_geometry(identity, depth, payload)) return result(false,"invalid_geometry_or_store");
        const auto header = make_header(identity, depth, payload);
        const uint64_t bytes = file_bytes(header);
        if (bytes > max_bytes_) return result(false,"quota_item_too_large");
        const auto name = name_for(identity, ids, depth);
        if (has(name)) return result(true,"existing");
        const auto target = dir_ / name;
        const auto temp = dir_ / (name + ".partial");
        // Exclusively reserve the temporary filename, never follow a link.
        // On POSIX, tokens and model state are readable only by the owner.
#ifdef _WIN32
        const auto created = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (created == INVALID_HANDLE_VALUE) return result(false,"temp_open_io");
        CloseHandle(created);
#else
        const int created = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (created < 0) return result(false,"temp_open_io");
        ::close(created);
#endif
        struct Remove {
            fs::path path;
            ~Remove() { std::error_code ec; fs::remove(path, ec); }
        } cleanup{temp};
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) return result(false,"temp_open_io");
        Hash hash;
        out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
        out.write(identity.data(), static_cast<std::streamsize>(identity.size()));
        out.write(reinterpret_cast<const char*>(ids), sizeof(int32_t) * static_cast<size_t>(depth));
        std::vector<uint8_t> buffer(static_cast<size_t>(std::min<uint64_t>(kBlock, payload)));
        for (uint64_t at = 0; out && at < payload;) {
            const auto n = static_cast<size_t>(std::min<uint64_t>(buffer.size(), payload - at));
            if (poll && !poll()) return result(false,"cancelled");
            if (!download(at, buffer.data(), n)) return result(false,"download_failed");
            hash.add(buffer.data(), n);
            out.write(reinterpret_cast<const char*>(buffer.data()), n);
            at += n;
        }
        out.write(reinterpret_cast<const char*>(&hash.h), sizeof(hash.h));
        out.flush();
        out.close();
        if (!out) return result(false,"write_io");
        if (poll && !poll()) return result(false,"cancelled");
        if (!trim(bytes, 1, protect, image_protect)) return result(false,"quota_or_trim_io");
        std::error_code ec;
        fs::rename(temp, target, ec);
        if (ec) return result(false,"rename_io");
        entries_.push_back({target, depth, bytes, fs::file_time_type::clock::now()});
        total_ += bytes;
        return result(true,"saved");
    }

    bool restore(const Entry& e, const std::string& identity, const int32_t* ids, uint64_t payload,
                 const Transfer& upload, const Poll& poll, IoReport* report = nullptr) const {
        if(report)*report={};
        const auto result=[&](bool ok,const char* why){if(report)report->status=why;return ok;};
        if (!ok_ || !valid_geometry(identity, e.depth, payload)) return result(false,"invalid_geometry_or_store");
        const auto expected = make_header(identity, e.depth, payload);
        if (e.bytes != file_bytes(expected)) return result(false,"file_size_mismatch");
        std::ifstream in(e.path, std::ios::binary);
        if(!in)return result(false,"open_io");
        Header header{};
        if (!in.read(reinterpret_cast<char*>(header.data()), sizeof(header)))return result(false,"header_io");
        if(header!=expected)return result(false,"header_mismatch");
        std::string got_identity(identity.size(), '\0');
        if (!in.read(got_identity.data(), got_identity.size()))return result(false,"identity_io");
        if(got_identity!=identity)return result(false,"identity_mismatch");
        std::vector<int32_t> got(static_cast<size_t>(e.depth));
        if (!in.read(reinterpret_cast<char*>(got.data()), got.size() * sizeof(int32_t)))return result(false,"prefix_io");
        if(!std::equal(got.begin(),got.end(),ids))return result(false,"prefix_mismatch");
        if(report)report->metadata_exact=true;
        Hash hash;
        std::vector<uint8_t> buffer(static_cast<size_t>(std::min<uint64_t>(kBlock, payload)));
        for (uint64_t at = 0; at < payload;) {
            const auto n = static_cast<size_t>(std::min<uint64_t>(buffer.size(), payload - at));
            if(poll && !poll())return result(false,"cancelled");
            if(!in.read(reinterpret_cast<char*>(buffer.data()),n))return result(false,"payload_io");
            hash.add(buffer.data(), n);
            if (!upload(at, buffer.data(), n)) return result(false,"upload_failed"); // caller invalidates live state on a partial upload
            at += n;
        }
        uint64_t want = 0;
        if(!in.read(reinterpret_cast<char*>(&want),sizeof(want)))return result(false,"checksum_io");
        if(hash.h!=want)return result(false,"checksum_mismatch");
        if(in.peek()!=std::char_traits<char>::eof())return result(false,"trailing_bytes");
        return result(true,"restored");
    }

    static bool projection_matches(const fs::path& dir, const ProjectionKey& key,
                                   const ImageProjection& image) {
        return projection_matches(dir, key, image.tokens, image.nx, image.ny, image.dim, image.digest);
    }

    static bool projection_matches(const fs::path& dir, const ProjectionKey& key,
                                   int tokens, int nx, int ny, int dim, const ProjectionKey& digest) {
        if (dir.empty() || tokens <= 0 || nx <= 0 || ny <= 0 || dim <= 0) return false;
        const auto path = dir / projection_name(key);
        std::error_code ec;
        if (!fs::is_regular_file(fs::symlink_status(path, ec)) || ec) return false;
        // A different engine may have evicted then republished the same
        // source key with different numerical rows. Check the exact identity
        // (not just name existence) before treating active rows as backed.
        const auto bytes = static_cast<uint64_t>(tokens) * dim * sizeof(float);
        const ProjectionHeader expected{kProjectionMagic, static_cast<uint64_t>(tokens),
            static_cast<uint64_t>(nx), static_cast<uint64_t>(ny), static_cast<uint64_t>(dim)};
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (in.tellg() != static_cast<std::streamoff>(projection_file_size(bytes))) return false;
        ProjectionHeader header{};
        ProjectionKey stored_key{}, stored_digest{};
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(header.data()), sizeof(header)) || header != expected ||
            !in.read(reinterpret_cast<char*>(stored_key.data()), stored_key.size()) || stored_key != key)
            return false;
        in.seekg(-static_cast<std::streamoff>(stored_digest.size()), std::ios::end);
        return in.read(reinterpret_cast<char*>(stored_digest.data()), stored_digest.size()) && stored_digest == digest;
    }

    static std::string projection_file_name(const ProjectionKey& key) { return projection_name(key); }

    static uint64_t projection_disk_bytes(uint64_t row_bytes) { return projection_file_size(row_bytes); }

    // Optional multi-file publication for a cache whose newest KV needs new
    // image sidecars. Hard links retain previously committed bytes until the
    // full replacement is published, including across STOP and process exit.
    // Temporary physical usage may exceed the logical cache quota. If the
    // filesystem cannot hard-link or stage the replacement, keep the old set.
    bool begin_image_transaction() {
        if(!ok_ || transaction_)return false;
        std::error_code ec;
        const auto backup=dir_/".poly-image-txn";
        if(!fs::create_directory(backup,ec)||ec)return false;
        const auto link=[&](const Entry& e){
            std::error_code fe;
            if(!fs::is_regular_file(fs::symlink_status(e.path,fe))||fe)return false;
            fs::create_hard_link(e.path,backup/e.path.filename(),fe);return !fe;
        };
        bool ready=true;
        for(const auto& e:entries_)if(!link(e)){ready=false;break;}
        if(ready)for(const auto& e:projections_)if(!link(e)){ready=false;break;}
        if(ready) {
            std::ofstream marker(backup/"ready",std::ios::binary);
            marker<<"1"; marker.close(); ready=bool(marker);
        }
        if(!ready){fs::remove_all(backup,ec);return false;}
        saved_entries_=entries_;saved_projections_=projections_;
        saved_total_=total_;saved_projection_bytes_=projection_bytes_;
        transaction_=true;return true;
    }
    bool finish_image_transaction(bool commit) {
        if(!transaction_)return false;
        const auto backup=dir_/".poly-image-txn";
        std::error_code ec;
        if(commit) {
            // Moving away the ready marker is the durable commit decision.
            fs::rename(backup,dir_/".poly-image-committed",ec);
            if(!ec) {
                transaction_=false;
                fs::remove_all(dir_/".poly-image-committed",ec);
                saved_entries_.clear();saved_projections_.clear();return true;
            }
        }
        if(!recover_transaction()){ok_=false;status_="transaction_recovery_io";return false;}
        entries_=std::move(saved_entries_);projections_=std::move(saved_projections_);
        total_=saved_total_;projection_bytes_=saved_projection_bytes_;transaction_=false;
        return !commit;
    }

    bool projection_working_set_fits(size_t keys, uint64_t bytes, uint64_t newest_kv_bytes) const noexcept {
        return ok_ && keys <= kMaxProjectionFiles && bytes <= projection_limit() &&
            newest_kv_bytes <= max_bytes_ && bytes <= max_bytes_ - newest_kv_bytes;
    }

    bool reserve_projection_working_set(const ProjectionProtection& keys, uint64_t all_bytes,
                                        uint64_t missing_bytes, size_t missing_count,
                                        uint64_t newest_kv_bytes, const std::string& newest_kv,
                                        const std::vector<std::string>& preferred_kv = {}) {
        if (missing_count > keys.size() || missing_bytes > all_bytes ||
            !projection_working_set_fits(keys.size(), all_bytes, newest_kv_bytes)) return false;
        const bool present = has(newest_kv);
        const uint64_t add_kv = present ? 0 : newest_kv_bytes;
        std::vector<std::string> keep_kv = present ? std::vector<std::string>{newest_kv} :
                                                      std::vector<std::string>{};
        uint64_t remaining=max_bytes_-all_bytes-newest_kv_bytes;
        for(const auto& name:preferred_kv) {
            if(name==newest_kv||std::find(keep_kv.begin(),keep_kv.end(),name)!=keep_kv.end())continue;
            const auto it=std::find_if(entries_.begin(),entries_.end(),[&](const Entry& e){return e.path.filename()==name;});
            if(it==entries_.end()||it->bytes>remaining||keep_kv.size()+size_t(!present)>=max_count_)continue;
            remaining-=it->bytes;keep_kv.push_back(name);
        }
        // Make missing rows and P simultaneously feasible. Stale KV is
        // reclaimable, but a currently absent dependency is not free space
        // for retaining another old mark.
        if (missing_count && !trim_projections(
                std::min(projection_limit(), max_bytes_ - newest_kv_bytes) - missing_bytes,
                kMaxProjectionFiles - missing_count, keys)) return false;
        return trim(add_kv + missing_bytes, present ? 0 : 1, keep_kv, keys);
    }

    bool can_admit_projection(uint64_t image_bytes, const ProjectionProtection& protect) const {
        if (!ok_ || !image_bytes || image_bytes > kMaxProjectedRowsBytes) return false;
        const auto bytes = projection_file_size(image_bytes);
        const auto cap = std::min(projection_limit(), max_bytes_ - total_);
        if (bytes > cap) return false;
        uint64_t pinned_bytes = 0;
        size_t pinned_count = 0;
        for (const auto& entry : projections_) if (projection_pinned(entry, protect)) {
            pinned_bytes += entry.bytes;
            ++pinned_count;
        }
        return bytes <= cap && pinned_bytes <= cap - bytes && pinned_count < kMaxProjectionFiles;
    }

    std::shared_ptr<const ImageProjection> read_projection(
        const ProjectionKey& key, const std::vector<uint8_t>& source, int dim, const Poll& poll,
        bool finite_only = false, bool preserve_transient = false) {
        if (!ok_ || dim <= 0) return {};
        const auto it = find_projection(projection_name(key));
        if (it == projections_.end()) return {};
        const auto expected = it->bytes;
        bool cancelled = false, corrupt = false;
        const auto alive = [&] { return !(cancelled = poll && !poll()); };
        auto result = [&]() -> std::shared_ptr<ImageProjection> {
            std::ifstream in(it->path, std::ios::binary);
            if(!in)return {};
            ProjectionHeader header{};
            ProjectionKey got_key{}, digest{};
            if (!in.read(reinterpret_cast<char*>(header.data()), sizeof(header)) ||
                !in.read(reinterpret_cast<char*>(got_key.data()), got_key.size())) {corrupt=in.eof()&&!in.bad();return {};}
            if (got_key != key ||
                header[0] != kProjectionMagic || header[1] == 0 || header[2] == 0 || header[3] == 0 ||
                header[1] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                header[2] > header[1] || header[3] > header[1] || header[2] * header[3] != header[1] ||
                header[4] != static_cast<uint64_t>(dim)) {corrupt=true;return {};}
            const uint64_t elems = header[1] * header[4];
            if (elems > kMaxProjectedRowsBytes / sizeof(float)) {corrupt=true;return {};}
            const uint64_t bytes = elems * sizeof(float);
            if (expected != projection_file_size(bytes)) {corrupt=true;return {};}
            if (!alive()) return {};
            auto image = std::make_shared<ImageProjection>();
            image->tokens = static_cast<int>(header[1]);
            image->nx = static_cast<int>(header[2]);
            image->ny = static_cast<int>(header[3]);
            image->dim = dim;
            image->rows.resize(static_cast<size_t>(elems));
            auto ptr = reinterpret_cast<char*>(image->rows.data());
            for (uint64_t at = 0; at < bytes;) {
                const auto n = static_cast<size_t>(std::min<uint64_t>(kBlock, bytes - at));
                if (!alive())return {};
                if(!in.read(ptr+at,n)){corrupt=in.eof()&&!in.bad();return {};}
                at += n;
            }
            if (!in.read(reinterpret_cast<char*>(digest.data()), digest.size())) {corrupt=in.eof()&&!in.bad();return {};}
            const int tail=in.peek();
            if(in.bad())return {};
            if(tail!=std::char_traits<char>::eof() || (finite_only&&!image->finite())) {corrupt=true;return {};}
            if(!projection_digest(*image,source,image->digest,alive)||!alive())return {};
            if(digest!=image->digest){corrupt=true;return {};}
            return image;
        }();
        if (result) {
            const auto time = fs::file_time_type::clock::now();
            std::error_code ec;
            fs::last_write_time(it->path, time, ec);
            it->used = time;
        } else if (!cancelled && (!preserve_transient || corrupt)) {
            erase_projection(it);
        }
        return result;
    }

    bool projection_conflicts(const ProjectionKey& key, const ProjectionKey& digest) {
        if (!ok_) return false;
        const auto it = find_projection(projection_name(key));
        if (it == projections_.end() || it->bytes < projection_file_size(sizeof(float))) return false;
        // The Store lock freezes publication by other engines for the
        // remainder of this request's lookup/captures. A missing sidecar
        // need not block normal KV use, but a known different exact record
        // must not make us publish an image-bearing snapshot that restarts
        // against the wrong canonical projection.
        std::ifstream in(it->path, std::ios::binary | std::ios::ate);
        if (in.tellg() != static_cast<std::streamoff>(it->bytes)) return false;
        ProjectionHeader header{};
        ProjectionKey stored_key{}, stored_digest{};
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(header.data()), sizeof(header)) || header[0] != kProjectionMagic ||
            !in.read(reinterpret_cast<char*>(stored_key.data()), stored_key.size()) || stored_key != key)
            return false;
        in.seekg(-static_cast<std::streamoff>(stored_digest.size()), std::ios::end);
        return in.read(reinterpret_cast<char*>(stored_digest.data()), stored_digest.size()) &&
            stored_digest != digest;
    }

    bool save_projection(const ProjectionKey& key, const ImageProjection& image, const Poll& poll,
                         const ProjectionProtection& protect = {}) {
        if (!image.valid() || (poll && !poll()) || !can_admit_projection(image.byte_size(), protect)) return false;
        const auto name = projection_name(key);
        if (find_projection(name) != projections_.end()) return false; // first valid writer wins
        const auto bytes = projection_file_size(image.byte_size());
        const auto cap = std::min(projection_limit(), max_bytes_ - total_);
        if (!trim_projections(cap - bytes, kMaxProjectionFiles - 1, protect)) return false;

        const auto target = dir_ / name, temp = dir_ / (name + ".partial");
#ifdef _WIN32
        const auto file = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                     FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        const auto write = [&](const void* data, size_t n) {
            const auto* ptr = static_cast<const uint8_t*>(data);
            while (n > 0) {
                DWORD done = 0;
                if (!WriteFile(file, ptr, static_cast<DWORD>(n), &done, nullptr) || done == 0) return false;
                n -= done;
                ptr += done;
            }
            return true;
        };
#else
        const int file = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (file < 0) return false;
        const auto write = [&](const void* data, size_t n) {
            const auto* ptr = static_cast<const uint8_t*>(data);
            while (n > 0) {
                const auto done = ::write(file, ptr, n);
                if (done < 0 && errno == EINTR) continue;
                if (done <= 0) return false;
                n -= static_cast<size_t>(done);
                ptr += done;
            }
            return true;
        };
#endif
        // Explicitly close the actual exclusively created handle before
        // atomic rename; never reopen the .partial file for writing.
        struct Writer {
            fs::path const& path;
            decltype(file) handle;
            bool open = true;
            bool close() noexcept {
                if (!open) return true;
                open = false;
#ifdef _WIN32
                return CloseHandle(handle) != 0;
#else
                return ::close(handle) == 0;
#endif
            }
            ~Writer() { close(); std::error_code ec; fs::remove(path, ec); }
        } writer{temp, file};

        const auto header = projection_header(image);
        if (!write(header.data(), sizeof(header)) || !write(key.data(), key.size())) return false;
        const auto* data = reinterpret_cast<const uint8_t*>(image.rows.data());
        for (uint64_t at = 0; at < image.byte_size();) {
            const auto n = static_cast<size_t>(std::min<uint64_t>(kBlock, image.byte_size() - at));
            if ((poll && !poll()) || !write(data + at, n)) return false;
            at += n;
        }
        if (!write(image.digest.data(), image.digest.size()) || !writer.close() || (poll && !poll())) return false;
        std::error_code ec;
        fs::rename(temp, target, ec);
        if (ec) return false;
        projections_.push_back({target, 0, bytes, fs::file_time_type::clock::now()});
        projection_bytes_ += bytes;
        return true;
    }

    void forget(const Entry& e) {
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& x) { return x.path == e.path; });
        if (it != entries_.end()) erase(it);
    }

private:
    // Called while the store's exclusive lock is held, before scanning.
    // Before ready: no eviction happened. After ready: restore the last
    // committed set. No source file or unrecognized directory is touched.
    bool recover_transaction() {
        std::error_code ec;
        const auto committed=dir_/".poly-image-committed", backup=dir_/".poly-image-txn";
        if(fs::exists(committed,ec))fs::remove_all(committed,ec);
        if(ec)return false;
        if(!fs::exists(backup,ec))return !ec;
        if(!fs::is_directory(fs::symlink_status(backup,ec))||ec)return false;
        if(fs::is_regular_file(fs::symlink_status(backup/"ready",ec))&&!ec) {
            for(fs::directory_iterator it(dir_,ec),end;!ec&&it!=end;it.increment(ec)){
                const auto leaf=it->path().filename().string();
                if(filename_depth(leaf)<=0&&!is_projection_name(leaf))continue;
                std::error_code fe;
                if(!fs::is_regular_file(it->symlink_status(fe))||fe)return false;
                fs::remove(it->path(),fe);if(fe)return false;
            }
            if(ec)return false;
            for(fs::directory_iterator it(backup,ec),end;!ec&&it!=end;it.increment(ec)){
                const auto leaf=it->path().filename().string();
                if(filename_depth(leaf)<=0&&!is_projection_name(leaf))continue;
                std::error_code fe;
                if(!fs::is_regular_file(it->symlink_status(fe))||fe)return false;
                // Keep backup links until rollback is complete, so recovery
                // can be repeated after an interrupted rollback.
                fs::create_hard_link(it->path(),dir_/leaf,fe);if(fe)return false;
            }
            if(ec)return false;
        } else if(ec && ec!=std::errc::no_such_file_or_directory)return false;
        // The restored set is authoritative now. Mark it cleanup-only
        // atomically before unlinking any backup link. On another crash
        // during cleanup a later startup must not treat a partial backup
        // as a complete prepared transaction.
        ec.clear();fs::rename(backup,committed,ec);
        if(ec)return false;
        fs::remove_all(committed,ec);return !ec;
    }

    void close_lock() noexcept {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    using ProjectionHeader = std::array<uint64_t, 5>;
    static constexpr uint64_t kProjectionMagic = 0x3150464553554dull; // MUSEFP1
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    static ProjectionHeader projection_header(const ImageProjection& image) {
        return {kProjectionMagic, static_cast<uint64_t>(image.tokens), static_cast<uint64_t>(image.nx),
                static_cast<uint64_t>(image.ny), static_cast<uint64_t>(image.dim)};
    }
    static uint64_t projection_file_size(uint64_t bytes) {
        return sizeof(ProjectionHeader) + sizeof(ProjectionKey) * 2 + bytes;
    }
    uint64_t projection_limit() const noexcept {
        return projection_budget(max_bytes_);
    }
    static bool is_projection_name(const std::string& name) {
        return name.size() == 6 + 64 + 4 && name.starts_with("mimg1-") && name.ends_with(".f32") &&
            std::all_of(name.begin() + 6, name.end() - 4, [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
    }
    static std::string projection_name(const ProjectionKey& key) {
        static constexpr char hex[] = "0123456789abcdef";
        std::string s = "mimg1-";
        for (const auto b : key) { s.push_back(hex[b >> 4]); s.push_back(hex[b & 15]); }
        return s + ".f32";
    }
    std::vector<Entry>::iterator find_projection(const std::string& name) {
        return std::find_if(projections_.begin(), projections_.end(), [&](const Entry& e) {
            return e.path.filename() == name;
        });
    }
    bool erase_projection(std::vector<Entry>::iterator it) {
        std::error_code ec;
        fs::remove(it->path, ec);
        if (ec) return false;
        projection_bytes_ -= it->bytes;
        projections_.erase(it);
        return true;
    }
    static bool projection_pinned(const Entry& entry, const ProjectionProtection& protect) {
        return !protect.empty() && std::find(protect.begin(), protect.end(), entry.path.filename().string()) != protect.end();
    }
    bool trim_projections(uint64_t bytes, size_t count, const ProjectionProtection& protect = {}) {
        while (projection_bytes_ > bytes || projections_.size() > count) {
            auto oldest = projections_.end();
            for (auto it = projections_.begin(); it != projections_.end(); ++it) {
                if (!projection_pinned(*it, protect) && (oldest == projections_.end() || it->used < oldest->used))
                    oldest = it;
            }
            if (oldest == projections_.end() || !erase_projection(oldest)) return false;
            ++projection_quota_evictions_;
        }
        return true;
    }

    using Header = std::array<uint64_t, 4>;
    static Header make_header(const std::string& identity, int depth, uint64_t payload) {
        return {kMagic, identity.size(), static_cast<uint64_t>(depth), payload};
    }
    static uint64_t file_bytes(const Header& h) {
        return sizeof(Header) + h[1] + h[2] * sizeof(int32_t) + h[3] + sizeof(uint64_t);
    }
    static bool valid_geometry(const std::string& identity, int depth, uint64_t payload) {
        return !identity.empty() && identity.size() <= kMaxIdentity && depth > 0 && payload > 0 && payload <= kMaxFile;
    }
    static int filename_depth(const std::string& s) {
        if (!s.starts_with("mkv1-") || !s.ends_with(".mkv")) return 0;
        const auto dash = s.find('-', 5);
        if (dash == std::string::npos || dash < 6 || s.size() != dash + 21) return 0;
        int n = 0;
        const auto [end, err] = std::from_chars(s.data() + 5, s.data() + dash, n);
        if (err != std::errc{} || end != s.data() + dash) return 0;
        for (size_t i = dash + 1; i < dash + 17; ++i) {
            const char c = s[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
        }
        return n;
    }
    bool erase(std::vector<Entry>::iterator it) {
        std::error_code ec;
        fs::remove(it->path, ec);
        if (ec) return false;
        total_ -= it->bytes;
        entries_.erase(it);
        return true;
    }
    bool trim(uint64_t add, size_t count, const std::vector<std::string>& protect,
              const ProjectionProtection& image_protect = {}) {
        // First establish whether the new file fits without removing protected
        // S/F points. No destructive churn for an impossible reservation.
        uint64_t pinned_bytes = 0;
        size_t pinned_count = 0;
        const auto pinned = [&](const Entry& e) {
            return std::find(protect.begin(), protect.end(), e.path.filename().string()) != protect.end();
        };
        for (const auto& e : entries_) if (pinned(e)) { pinned_bytes += e.bytes; ++pinned_count; }
        if (add > max_bytes_ || pinned_bytes > max_bytes_ - add || count > max_count_ ||
            pinned_count > max_count_ - count) return false;
        // Keep any dependency of this snapshot ahead of stale sidecars
        // whenever it fits with the selected KV marks. If it genuinely
        // does not fit, prefer the existing KV priority and live spill.
        uint64_t image_pinned = 0;
        for (const auto& e : projections_) if (projection_pinned(e, image_protect)) image_pinned += e.bytes;
        const auto room = max_bytes_ - add - pinned_bytes;
        const ProjectionProtection none;
        if (!trim_projections(room, kMaxProjectionFiles,
                              image_pinned <= room ? image_protect : none)) return false;
        while (total_ > max_bytes_ - add - projection_bytes_ || entries_.size() > max_count_ - count) {
            auto victim = entries_.end();
            for (auto i = entries_.begin(); i != entries_.end(); ++i) {
                if (!pinned(*i) && (victim == entries_.end() || i->used < victim->used)) victim = i;
            }
            if (victim == entries_.end() || !erase(victim)) return false;
            ++quota_evictions_;
        }
        return true;
    }

    fs::path dir_;
    bool ok_ = false;
    const char* status_="not_open";
    size_t quota_evictions_=0,projection_quota_evictions_=0;
    uint64_t max_bytes_ = 0, total_ = 0;
    size_t max_count_ = 0;
    std::vector<Entry> entries_, projections_;
    bool transaction_=false;
    std::vector<Entry> saved_entries_,saved_projections_;
    uint64_t saved_total_=0,saved_projection_bytes_=0;
    uint64_t projection_bytes_ = 0;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

} // namespace strata::glimmer::checkpoint
