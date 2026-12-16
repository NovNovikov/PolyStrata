// Disk parking quota. Physical files are independent of the slots an engine has loaded in RAM.
#pragma once

#include "session_file.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <filesystem>
#include <limits>
#include <map>
#include <queue>
#include <string>
#include <tuple>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// Do not leak Win32's historical address-space macros into clients such as conversations_test.cpp.
#pragma push_macro("far")
#pragma push_macro("near")
#include <windows.h>
#pragma pop_macro("near")
#pragma pop_macro("far")
#else
#include <sys/file.h>
#endif

namespace strata::poly {

class SessionStore {
public:
    SessionStore() = default;
    SessionStore(const SessionStore&) = delete;
    SessionStore& operator=(const SessionStore&) = delete;
    ~SessionStore() {
#if defined(_WIN32)
        if (lock_ != INVALID_HANDLE_VALUE) CloseHandle(lock_);
#else
        if (lock_ >= 0) ::close(lock_);
#endif
    }

    // One writer per directory, for the lifetime of the engine holding live parent references.
    bool lock(const std::filesystem::path& dir) {
#if defined(_WIN32)
        if (lock_ != INVALID_HANDLE_VALUE) return true;
#else
        if (lock_ >= 0) return true;
#endif
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;
        const auto path = dir / ".park.lock";   // never unlink a lock another process may hold
#if defined(_WIN32)
        lock_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_DELETE, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        return lock_ != INVALID_HANDLE_VALUE;
#else
        const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd >= 0) {
            if (::flock(fd, LOCK_EX | LOCK_NB) == 0) lock_ = fd;
            else ::close(fd);
        }
        return lock_ >= 0;
#endif
    }

    // Use a separate namespace for new parks. Recognize historical park files by their exact token-derived
    // names, not merely by their extension. An unrelated SAVE or import stays out of automatic eviction.
    std::string next_name() {
        const auto nonce = (uint64_t) std::chrono::system_clock::now().time_since_epoch().count();
        char name[64];
        std::snprintf(name, sizeof name, "park-v1-%016llx-%016llx.bin",
                      (unsigned long long) nonce, (unsigned long long) ++serial_);
        return name;
    }

    static bool owned(const std::string& n) {
        if (n.size() != 45 || n.compare(0, 8, "park-v1-") || n[24] != '-' || n.compare(41, 4, ".bin"))
            return false;
        const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
        return std::all_of(n.begin() + 8, n.begin() + 24, hex) &&
               std::all_of(n.begin() + 25, n.begin() + 41, hex);
    }

    static bool legacy_serial(const std::string& n, uint64_t count, uint64_t& serial) {
        serial = 0;
        if (n.size() < 22 || n[16] != '-' || n.compare(n.size() - 4, 4, ".bin")) return false;
        const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
        if (!std::all_of(n.begin(), n.begin() + 16, hex)) return false;
        const char* const tail = n.data() + n.size() - 4;
        const char* const dash = std::find(n.data() + 17, tail, '-');
        uint64_t tokens = 0;
        const auto tok = std::from_chars(n.data() + 17, dash, tokens);
        if (tok.ec != std::errc{} || tok.ptr != dash || tokens != count) return false;
        if (dash != tail) {
            const auto part = std::from_chars(dash + 1, tail, serial);
            if (part.ec != std::errc{} || part.ptr != tail || !serial) return false;
        }
        return true;
    }

    static bool old_name(const std::string& n, const SessionFile::Head0& fixed,
                         const std::filesystem::path& path) {
        uint64_t serial = 0;
        if (!legacy_serial(n, fixed.n_seq, serial)) return false;
        const auto h = SessionFile::read_identity(path);
        return h && SessionFile::name_for(h->seq, serial) == n;
    }

    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
        size_t children = 0;
        uint64_t bytes = 0;
        std::string parent;
        bool removable = false;
        bool verified = false;
        bool protected_live = false;
    };

    struct Catalog {
        std::map<std::string, Entry> files;
        uint64_t bytes = 0, legacy = 0;
        bool unknown_lineage = false;

        static std::string key(std::string name) {
#if defined(_WIN32)
            for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
#endif
            return name;
        }

        bool scan(const std::filesystem::path& dir, uint64_t sb, uint64_t rb) {
            std::error_code ec;
            std::filesystem::directory_iterator it(dir, ec), end;
            if (ec == std::errc::no_such_file_or_directory) return true;
            for (; it != end && !ec; it.increment(ec)) {
                const auto status = it->symlink_status(ec);
                if (ec) return false;
                if (!std::filesystem::is_regular_file(status)) continue;
                Entry f;
                f.path = it->path();
                f.bytes = it->file_size(ec);
                if (ec || f.bytes > std::numeric_limits<uint64_t>::max() - bytes) return false;
                f.mtime = it->last_write_time(ec);
                if (ec) return false;
                const auto name = f.path.filename().string(), k = key(name);
                if (std::filesystem::path(k).extension() == ".bin") {
                    if (const auto h = SessionFile::read_fixed_head(f.path)) {
                        f.parent = key(h->parent);
                        f.removable = h->n_seq && h->sb == sb && h->rb == rb &&
                                      (owned(name) || old_name(name, *h, f.path));
                    } else if (auto hint = SessionFile::read_parent_hint(f.path)) {
                        f.parent = key(std::move(*hint));
                    } else {
                        // We could not open the file at all; its dependencies, if any, are unknown.
                        unknown_lineage = true;
                    }
                }
                const std::filesystem::path parent(f.parent);
                if (!f.parent.empty() && (parent != parent.filename() || f.parent == "." || f.parent == ".."))
                    unknown_lineage = true;
                bytes += f.bytes;
                if (!f.removable) legacy += f.bytes;
                if (!files.emplace(k, std::move(f)).second) return false;
            }
            if (ec) return false;
            for (auto& pair : files) {
                auto& f = pair.second;
                if (f.parent.empty()) continue;
                const auto parent = files.find(f.parent);
                if (parent != files.end()) {
                    ++parent->second.children;
                } else if (f.removable) {
                    // A missing dependency makes this file an incomplete chain, not an eviction candidate.
                    f.removable = false;
                    legacy += f.bytes;
                }
            }
            return true;
        }

        void protect(const std::string& name) {
            auto f = files.find(key(name));
            if (f != files.end()) f->second.protected_live = true;
        }

        // Simulate removing only unreferenced leaves. After a successful unlink, old parents may become
        // leaves too. A retained branch (even one not loaded in a slot) keeps all its ancestors.
        std::vector<std::string> plan() const {
            if (unknown_lineage) return {};
            using File = std::map<std::string, Entry>::const_iterator;
            const auto newer = [](const File& a, const File& b) {
                return std::tie(a->second.mtime, a->first) >
                       std::tie(b->second.mtime, b->first);
            };
            std::priority_queue<File, std::vector<File>, decltype(newer)> leaves(newer);
            std::map<std::string, size_t> children;
            const auto can_remove = [](const Entry& f) { return f.removable && !f.protected_live; };
            for (auto f = files.begin(); f != files.end(); ++f) {
                children.emplace(f->first, f->second.children);
                if (!f->second.children && can_remove(f->second)) leaves.push(f);
            }
            std::vector<std::string> out;
            while (!leaves.empty()) {
                const File leaf = leaves.top();
                leaves.pop();
                out.push_back(leaf->first);
                const auto parent = files.find(leaf->second.parent);
                if (parent != files.end() && --children.at(parent->first) == 0 && can_remove(parent->second))
                    leaves.push(parent);
            }
            return out;
        }
    };

private:
#if defined(_WIN32)
    HANDLE lock_ = INVALID_HANDLE_VALUE;
#else
    int lock_ = -1;
#endif
    uint64_t serial_ = 0;
};

}  // namespace strata::poly
