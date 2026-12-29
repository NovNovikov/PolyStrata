// src/poly/session_file.hpp - a parked conversation's bytes in a file, not in RAM.
//
// Stage 1 of the disk-session port for the poly engine (the Qwen engine's is the strata-core format).  A
// Conversations<> slot parks by writing one file here and freeing its RAM blobs; a restore reads a file back.
// The layout is engine-agnostic: the payloads are the engine's own save_state()/save_rows() bytes, opaque here.
// A file holds the WHOLE checkpoint chain (the Qwen round's lesson: the deepest checkpoint alone cannot mount a
// prompt that forks before it).
//
// Version 3 packs the payloads: the engine's rows hold a block's compressed row once per block, so most of a
// payload is empty positions (85 % of the bytes of a real DeepSeek4 file).  A run of zeros is written as a
// count, so a version 3 file is about a third of the size.  A version 2 file is still read.
//
// A version 3 record's header is its version 2 header (the same fields, the same sizes) plus the payload's
// packed size, so the reader knows the record's exact span in the file and can refuse a truncated one.
#pragma once
#include "transfer_audit.hpp"
#include "strata/artifact/file_revision.hpp"
#include <string_view>

#include <cerrno>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

struct SessionView {
    std::vector<int32_t> seq;
    int64_t prompt = 0;
    std::string identity;     // empty for legacy files
    uint64_t sb = 0, rb = 0;   // the engine's state_bytes() and row_bytes() that wrote the payloads
    struct Mark {
        int64_t pos;
        std::vector<uint8_t> state;
    };
    std::vector<Mark> marks;   // by position, as Conversations keeps them
    struct Rows {
        int64_t first, count, keep;
        std::vector<uint8_t> data;
    };
    std::vector<Rows> rows;    // back to back from row 0
};

class SessionFile {
public:
    static constexpr uint32_t kMagic = 0x53505353u;   // "SSPS" little-endian
    // Version 1 could concatenate independently captured layer-major chunks into a single rows record.
    // Its metadata cannot distinguish those corrupt parks from valid snapshots; reread rather than reuse them.
    static constexpr uint32_t kVersion = 2;           // the payloads as the engine wrote them
    static constexpr uint32_t kVersionPacked = 3;     // the payloads packed: a run of zeros is a count
    static constexpr uint32_t kVersionDelta = 4;      // the payloads packed, and the header names the parent
    static constexpr uint32_t kVersionBranch = 5;     // the parent's part ends where this file's rows begin
    // Packed v5 layout with a bounded load identity after the parent/branch fields (even for a base file).
    static constexpr uint32_t kVersionBound = 6;
    static constexpr size_t kIdentityMax = 32 * 1024;
    static bool branch_version(uint32_t v) { return v == kVersionBranch || v == kVersionBound; }
    static bool parent_version(uint32_t v) { return v == kVersionDelta || branch_version(v); }
    static bool packed_version(uint32_t v) { return v == kVersionPacked || parent_version(v); }
    static constexpr size_t kParentBytes = 64;        // the parent's name in the header, zero-padded

    // The server's stdin/stdout is UTF-8. Do not lose characters to the Windows
    // ANSI code page when splitting a command into its directory and file name.
    static std::filesystem::path from_utf8(const std::string& value) {
#if defined(__cpp_char8_t)
        return std::filesystem::path(std::u8string(value.begin(), value.end()));
#else
        return std::filesystem::u8path(value);
#endif
    }

    static std::string to_utf8(const std::filesystem::path& path) {
        const auto value = path.u8string();
        return std::string(value.begin(), value.end());
    }

    // Header links are single UTF-8 filenames in the same store. Do not feed
    // them back through Windows' ANSI code page or follow a malformed link.
    static std::optional<std::filesystem::path> parent_name(const std::string& value) {
        if (value.empty() || value == "." || value == "..") return std::nullopt;
        try {
            const auto leaf = from_utf8(value);
            if (leaf == leaf.filename() && to_utf8(leaf) == value) return leaf;
        } catch (const std::system_error&) {
            // An unconvertible name cannot be safely resolved or evicted.
        }
        return std::nullopt;
    }

    // SAVE/RESTORE have exactly one argument: all the remaining text, including
    // internal spaces. Lines::read already removed the final CR/LF.
    static std::string path_argument(const std::string& line, size_t start) {
        const auto at = line.find_first_not_of(' ', start);
        if (at == std::string::npos || line.find_first_of("\r\n\0", at, 3) != std::string::npos) return {};
        return line.substr(at);
    }

    // A parked conversation's name: stable for the same token stream, so a repark overwrites its own file.
    // `serial` makes it another file: a delta adds to another one, and its parent has to keep its name.
    static std::string name_for(const std::vector<int32_t>& seq, uint64_t serial = 0) {
        uint64_t h = 1469598103934665603ull;   // FNV-1a
        for (int32_t t : seq) {
            const uint32_t u = (uint32_t) t;
            h ^= u;
            h *= 1099511628211ull;
            h ^= u << 16;   // fold the sign bits in too
        }
        char out[80];
        if (serial)
            std::snprintf(out, sizeof out, "%016llx-%lld-%llu.bin", (unsigned long long) h,
                          (long long) seq.size(), (unsigned long long) serial);
        else
            std::snprintf(out, sizeof out, "%016llx-%lld.bin", (unsigned long long) h, (long long) seq.size());
        return out;
    }

    struct WStat {
        bool published = false;   // the new file's bytes are the name's now (the rename happened)
        bool dir_flush_unsupported = false;   // POSIX fsync EINVAL: the save succeeded without that flush
        size_t bytes = 0;   // the file's size as the read side will see it
        bool no_room = false;   // the write saw a full disk (ENOSPC / EDQUOT / EFBIG): the server's storage kind
        const char* fail = nullptr;   // who refused, when the write failed
    };

    // One payload read straight from where it lives (a parked blob, or the engine's own rows) into the file's
    // staging buffer, without a full host copy first.  `fill(dst, offset, n)` copies bytes [offset, offset+n)
    // of the part; every span of a part with `align > 1` is a whole number of the alignment (an engine's rows
    // are read whole).  Everything referenced must outlive the write: the engine is idle between requests, the
    // same contract as the Qwen engine's SessionKvSource.  A false fill fails the write (no file left behind).
    struct SessionPart {
        uint64_t bytes = 0;
        uint64_t align = 1;
        std::function<bool(void* dst, size_t offset, size_t n)> fill;
    };

    static SessionPart part_of(const uint8_t* p, size_t bytes) {
        SessionPart part;
        part.bytes = bytes;
        part.fill = [p](void* dst, size_t off, size_t n) {
            PA_MEMCPY(dst, p + off, n);
            return true;
        };
        return part;
    }

    struct StreamRows {
        int64_t first = 0, count = 0, keep = 0;
        SessionPart part;
    };

    // The header without the payloads: enough for resume()'s scan (the tokens and where the checkpoints sit).
    struct Head {
        std::vector<int32_t> seq;
        int64_t prompt = 0;
        uint64_t sb = 0, rb = 0;
        std::vector<int64_t> mark_pos;
        int64_t rows_last = 0;   // the last row the conversation keeps, 0 when none
        uint64_t payload = 0;    // all uncompressed payload lengths; not the RESTORE peak
        uint64_t marks_bytes = 0;   // the checkpoints' states alone: a restore keeps these
        uint64_t max_record = 0;    // the largest record, marks included; not a rows-buffer bound
        uint64_t rows_at = 0;       // where the rows' records start in the file
        uint64_t n_rows = 0;        // how many rows' records there are
        uint32_t version = 0;       // the file's version
        std::string parent;         // the file this one adds to; empty: it holds the whole conversation
        std::string identity;
        uint64_t branch_at = 0;     // where this file's rows begin: the parent's part ends there
        size_t bytes = 0;        // the payloads plus the header, as the file is sized
    };

    // The header's counts, once they are held against the file's size: junk counts are refused before any
    // memory is asked for.
    struct Head0 {
        int64_t prompt = 0;
        uint64_t sb = 0, rb = 0;
        uint64_t n_seq = 0, n_marks = 0, n_rows = 0;
        int64_t file_bytes = 0;  // descriptor size; negative on a storage error
        uint32_t version = 0;
        std::string parent;
        std::string identity;
        uint64_t branch_at = 0;
    };

    // One record of a file: a checkpoint's state, or a block of rows.
    struct Record {
        enum Kind { kMark, kRows } kind = kMark;
        size_t index = 0;                                // the mark's or rows record's place in the file
        int64_t pos = 0;                                 // a mark's position
        int64_t first = 0, count = 0, keep = 0;          // a rows span's places
        uint64_t raw = 0;                                // the payload's size, unpacked
    };

    // A record's header as it is in the file: what it says, and what it takes of the file.
    struct Raw {
        uint64_t pos = 0, first = 0, count = 0, keep = 0;
        uint64_t bytes = 0;    // the payload's size, unpacked
        uint64_t packed = 0;   // the payload's size in the file
        uint64_t header = 0;   // the header's own size
        uint64_t span = 0;     // the header and the payload together: what the record takes of the file
    };

    // A record's header, read: what the record says and what it takes of the file.  A version 3 record's
    // payload is packed, so it takes less of the file than it says.
    static bool read_raw(FILE* f, uint32_t version, bool rows, Raw& r) {
        if (rows) {
            if (!get(f, r.first) || !get(f, r.count) || !get(f, r.keep) || !get(f, r.bytes)) return false;
            r.header = 32;
        } else {
            if (!get(f, r.pos) || !get(f, r.bytes)) return false;
            r.header = 16;
        }
        if (packed_version(version)) {
            if (!get(f, r.packed)) return false;
            r.header += 8;
        } else {
            r.packed = r.bytes;
        }
        r.span = r.header + r.packed;
        return true;
    }

    // Streams the file with the payloads arriving as parts (no full host copy): `seq` is referenced, not
    // copied (it must outlive the write); each mark's part is one record's state and each rows record's part
    // is its block, in the file's order.  `parent` names the file this one adds to: the file then holds only
    // what came after the parent's rows, and the chain of them is the conversation.  Empty: the file holds the
    // whole conversation.  Same refusal contract as write():
    struct FileClose {
        void operator()(FILE* f) const { std::fclose(f); }
    };

    struct ParkWrite {
        uint64_t max_bytes;   // bounds the packed temporary file, including its headers
        std::function<bool(uint64_t)> admit;   // plan only: never evict until publication succeeds
        bool fail_publish = false;            // CPU test: the final publication operation fails
    };

    static bool write_stream(const std::filesystem::path& dir, const std::string& name, int64_t prompt,
                             uint64_t sb, uint64_t rb, const std::vector<int32_t>& seq,
                             const std::vector<std::pair<int64_t, SessionPart>>& marks,
                             const std::vector<StreamRows>& rows, WStat* st = nullptr,
                             const std::function<void(uint64_t, uint64_t)>& say = {},
                             const std::string& parent = {}, uint64_t branch_at = 0,
                             const ParkWrite* park = nullptr, uint64_t max_file_bytes = UINT64_MAX,
                             std::string_view identity = {}) {
        if (st) *st = WStat{};
        if (identity.size() > kIdentityMax) {
            if (st) st->fail = "the model identity does not fit the session header";
            return false;
        }
        const bool bound = !identity.empty();
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;
        const std::filesystem::path dst = dir / from_utf8(name);
        // Never truncate an unrelated .tmp or another SAVE's in-progress file. Keep
        // PARK's reserved scratch name and fail closed on a collision there.
        const auto tick = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        std::filesystem::path tmp;
        FILE* f = nullptr;
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            if (park) { tmp = dst; tmp += ".tmp"; }
            else tmp = dst.parent_path() / (".poly-save-" + std::to_string(tick + attempt) + ".tmp");
            if (tmp == dst) continue;
#if defined(_WIN32)
            const int error = _wfopen_s(&f, tmp.c_str(), L"wbx");
#else
            f = std::fopen(tmp.c_str(), "wbx");
            const int error = errno;
#endif
            if (f || park || error != EEXIST) break;
        }
        if (!f) return false;
        // An exception from an allocation or payload capture must not strand the temporary.
        struct Temp {
            const std::filesystem::path& path;
            bool exists = true;
            ~Temp() { if (exists) { std::error_code ec; std::filesystem::remove(path, ec); } }
        } scratch{tmp};
        std::unique_ptr<FILE, FileClose> file(f);
        const uint64_t limit = park ? park->max_bytes : max_file_bytes;
        const auto flush_dir = [&]() -> int {   // 1 (no flush available), 0 (flushed), -1 (flush refused)
#ifdef _WIN32
            return 1;
#else
            const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
            if (d < 0) return errno == EINVAL || errno == ENOTSUP || errno == EACCES || errno == EROFS ? 1 : -1;
            const int rc = ::fsync(d);
            ::close(d);
            return rc == 0 ? 0 : (errno == EINVAL || errno == ENOTSUP || errno == EACCES || errno == EROFS ? 1 : -1);
#endif
        };
        uint64_t total = (uint64_t) seq.size() * 4;
        uint64_t payload = total;
        size_t align = 1;
        for (const auto& [pos, part] : marks) {
            (void) pos;
            total += 16 + part.bytes;
            payload += part.bytes;
            if (part.align > 1) align = (size_t) part.align;
        }
        for (const auto& r : rows) {
            total += 32 + r.part.bytes;
            payload += r.part.bytes;
            if (r.part.align > 1) align = (size_t) r.part.align;
        }
        const size_t kChunk = (size_t) 4 << 20;
        std::vector<uint8_t> buf(payload ? (size_t) std::min<uint64_t>(payload, std::max<size_t>(kChunk, align)) : 0);
        uint64_t done = 0, next = 0;
        const auto mark = [&]() {
            if (say && done >= next) {
                say(done, total);
                next = done + ((uint64_t) 1 << 20);   // each MiB, as the server reads between answers
            }
        };
        // a full disk (ENOSPC, or quota/over-limit where the platform counts them) is the server's storage kind
        const auto lacked = [](int e) {
            return false
#ifdef ENOSPC
            || e == ENOSPC
#endif
#ifdef EFBIG
            || e == EFBIG
#endif
#ifdef EDQUOT
            || e == EDQUOT
#endif
            ;
        };
        const char* fail = nullptr;
        bool no_room = false;
        // The payload goes out packed: a run of zeros as a count, the rest as literal bytes.  The packer writes
        // what it has as it goes, so a payload never sits in memory whole.
        Packer packer(f);
        const auto stream = [&](const SessionPart& p) {
            uint64_t off = 0;
            while (off < p.bytes) {
                uint64_t n = p.bytes - off;
                if (n > buf.size()) n = buf.size();
                if (p.align > 1) n -= n % p.align;
                if (n == 0) {   // the part's bytes do not hold on their own alignment
                    fail = "the part's size and alignment disagree";
                    return false;
                }
                if (!p.fill(buf.data(), (size_t) off, (size_t) n)) {
                    fail = "the engine would not hand over its payload";
                    return false;
                }
                audit::count("session-capture-logical-bytes", n);
                packer.put(buf.data(), (size_t) n);
                if (packer.failed()) break;
                done += n;
                mark();
                off += n;
            }
            packer.finish();
            if (packer.failed()) {
                fail = packer.limited() ? (park ? "the packed park exceeds its available byte budget" :
                                                "the packed session exceeds its available byte budget") : "the write fell short";
                no_room = packer.limited() || lacked(errno);
                return false;
            }
            return true;
        };
        const bool delta = !parent.empty();
        const uint64_t header_bytes = delta ? 128 : 56;
        if (header_bytes > limit || seq.size() > (limit - header_bytes) / sizeof(int32_t)) {
            if (st) { st->fail = park ? "the park header exceeds its available byte budget" : "the session header exceeds its available byte budget"; st->no_room = true; }
            return false;
        }
        const auto room = [&](uint64_t header) {
            if (!park && limit == UINT64_MAX) return true;
            const int64_t pos = tell(f);
            if (pos < 0) { fail = "the file position could not be read"; return false; }
            if ((uint64_t) pos > limit || header > limit - (uint64_t) pos) {
                fail = park ? "a park record header exceeds its available byte budget" : "a session record header exceeds its available byte budget";
                no_room = true;
                return false;
            }
            packer.limit(limit - (uint64_t) pos - header);
            return true;
        };
        bool ok = put(f, kMagic) && put(f, bound ? kVersionBound : delta ? kVersionBranch : kVersionPacked) &&
                  put(f, (uint64_t) seq.size()) && put(f, (uint64_t) prompt) && put(f, sb) && put(f, rb) &&
                  put(f, (uint64_t) marks.size()) && put(f, (uint64_t) rows.size());
        if (ok && (delta || bound)) {   // the parent's name, zero-padded: the file adds to that one
            char field[kParentBytes] = {0};
            if (parent.size() >= kParentBytes) {
                fail = "the parent's name does not fit the header";
                ok = false;
            } else {
                PA_MEMCPY(field, parent.data(), parent.size());
                ok = PA_FWRITE(field, 1, kParentBytes, f) == kParentBytes;
            }
        }
        if (ok && (delta || bound)) ok = put(f, branch_at);
        if (ok && bound)
            ok = put(f, (uint32_t) identity.size()) &&
                 PA_FWRITE(identity.data(), 1, identity.size(), f) == identity.size();
        if (ok && !seq.empty())
            ok = PA_FWRITE(seq.data(), 4, seq.size(), f) == seq.size();
        // A record's header names its payload's packed size, which is only known once the payload is written:
        // the size is left out and filled in after, and the file is a temporary one until it is renamed.
        for (const auto& [pos, part] : marks) {
            if (!ok) break;
            ok = room(24) && put(f, (uint64_t) pos) && put(f, (uint64_t) part.bytes);
            if (!ok) break;
            const int64_t at = tell(f);
            if (at < 0) { fail = "the file position could not be read"; ok = false; break; }
            ok = put(f, (uint64_t) 0);
            if (!ok) break;
            packer.reset();
            if (!stream(part)) { ok = false; break; }
            ok = patch(f, at, packer.written());
            if (!ok) fail = "the packed size could not be written at its file position";
        }
        for (const auto& r : rows) {
            if (!ok) break;
            ok = room(40) && put(f, (uint64_t) r.first) && put(f, (uint64_t) r.count) && put(f, (uint64_t) r.keep) &&
                 put(f, (uint64_t) r.part.bytes);
            if (!ok) break;
            const int64_t at = tell(f);
            if (at < 0) { fail = "the file position could not be read"; ok = false; break; }
            ok = put(f, (uint64_t) 0);
            if (!ok) break;
            packer.reset();
            if (!stream(r.part)) { ok = false; break; }
            ok = patch(f, at, packer.written());
            if (!ok) fail = "the packed size could not be written at its file position";
        }
        if (ok && say && done < total) say(done, total);
        if (ok) {
            ok = std::fflush(f) == 0;
            if (!ok) {
                fail = "the flush refused";
                no_room = lacked(errno);
            }
        }
        // The old leaves may be reclaimed immediately after publication. Do not trade them for a file
        // still buffered in the OS, or one whose disk-full error has not surfaced yet.
        if (ok && park) {
#if defined(_WIN32)
            ok = ::_commit(::_fileno(f)) == 0;
#else
            ok = ::fsync(::fileno(f)) == 0;
#endif
            if (!ok) {
                fail = "the staged park could not be flushed to disk";
                no_room = lacked(errno);
            }
        }
#ifdef POLY_DEBUG_SESSION
        std::fprintf(stderr, "write_stream: seq=%zu marks=%zu rows=%zu ok=%d\n", seq.size(), marks.size(),
                     rows.size(), (int) ok);
#endif
        // patch() leaves the stream at EOF. After rename another writer may
        // immediately own the path; report the bytes we actually published.
        const int64_t written = ok ? tell(f) : -1;
        if (ok && written < 0) { ok = false; fail = "the file position could not be read"; }
        if (std::fclose(file.release()) != 0 && ok) {
            ok = false;
            fail = "the file could not be closed";
            no_room = lacked(errno);
        }
        if (!ok) {
            if (st) { st->fail = fail; st->no_room = no_room; }
            return false;
        }
        if (park) {
            const auto existing = std::filesystem::symlink_status(dst, ec);
            if ((ec && ec != std::errc::no_such_file_or_directory) ||
                (!ec && existing.type() != std::filesystem::file_type::not_found)) {
                if (st) st->fail = "the parking name is already in use or could not be checked";
                return false;
            }
            const auto size = std::filesystem::file_size(tmp, ec);
            if (ec || size > limit || !park->admit(size)) {
                if (st) { st->fail = "the staged park could not be admitted"; st->no_room = !ec; }
                return false;
            }
            if (park->fail_publish) {
                if (st) st->fail = "the session file could not be published";
                return false;
            }
#if defined(_WIN32)
            // The Windows CRT refuses a pre-existing destination.
            if (_wrename(tmp.c_str(), dst.c_str()) != 0) ec = std::error_code(errno, std::generic_category());
            else scratch.exists = false;
#else
            // POSIX rename replaces; a link publishes a fully written file without clobbering an older park.
            std::filesystem::create_hard_link(tmp, dst, ec);
            if (!ec) {
                std::error_code drop;
                if (std::filesystem::remove(tmp, drop)) scratch.exists = false;
            }
#endif
        } else {
            // Same-directory replacement in one operation (MoveFileExW with
            // REPLACE_EXISTING on MSVC). On failure the previous SAVE is still live.
            std::filesystem::rename(tmp, dst, ec);
            if (!ec) scratch.exists = false;
        }
        if (ec) {
            if (st) { st->fail = "the session file could not be published"; st->no_room = lacked(ec.value()); }
            return false;
        }
        // the name holds the new bytes; a folder flush on POSIX is what carries them through a power loss, and
        // its refusal is a failed save of a file the name already published РІР‚вЂќ the server knows `published`
        const int flushed = flush_dir();
        if (st) {
            st->published = true;
            st->dir_flush_unsupported = flushed == 1;
            st->bytes = (size_t) written;
        }
        return flushed >= 0;
    }

    static bool head_ok(const std::filesystem::path&, FILE* f, Head0& v, uint64_t& room) {
        uint32_t magic = 0, version = 0;
        if (!get(f, magic) || !get(f, version) || magic != kMagic ||
            (version != kVersion && !packed_version(version)) ||
            !get(f, v.n_seq) || !get(f, (uint64_t&) v.prompt) || !get(f, v.sb) || !get(f, v.rb) ||
            !get(f, v.n_marks) || !get(f, v.n_rows))
            return false;
        v.version = version;
        uint64_t head_bytes = 56;
        if (parent_version(version)) {   // the parent's name follows the counts
            char name[kParentBytes];
            if (PA_FREAD(name, 1, kParentBytes, f) != kParentBytes) return false;
            const void* nul = std::memchr(name, 0, kParentBytes);
            const size_t at = nul ? (size_t) ((const char*) nul - name) : kParentBytes;
            v.parent.assign(name, at);
            head_bytes += kParentBytes;
        }
        if (branch_version(version)) {   // where this file's rows begin
            if (!get(f, v.branch_at)) return false;
            head_bytes += 8;
        }
        if (version == kVersionBound) {
            uint32_t n = 0;
            if (!get(f, n) || !n || n > kIdentityMax) return false;
            v.identity.resize(n);
            if (PA_FREAD(v.identity.data(), 1, n, f) != n) return false;
            head_bytes += sizeof n + n;
        }
        // A concurrent atomic SAVE may already have replaced this path. Mixing
        // its new size with our old header can falsely reject a valid file as
        // corrupt, causing the server to discard a good auto-save.
#ifdef _WIN32
        v.file_bytes = ::_filelengthi64(::_fileno(f));
#else
        struct stat st{};
        v.file_bytes = ::fstat(::fileno(f), &st) == 0 ? (int64_t) st.st_size : -1;
#endif
        if (v.file_bytes < 0) return false;
        const auto file_bytes = (uint64_t) v.file_bytes;
        if (file_bytes < head_bytes) return false;
        room = file_bytes - head_bytes;   // the header's own bytes come off first
        if (v.n_seq > room / 4) return false;            // the seq's bytes alone will not fit this file
        room -= v.n_seq * 4;
        // each record carries its own fields (a state 16 bytes, a rows block 32): the counts of records the
        // file cannot hold whole are junk
        if (v.n_marks > room / 16 || v.n_rows > room / 32) return false;
        return true;
    }

    static std::optional<Head0> read_fixed_head(const std::filesystem::path& path) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return std::nullopt;
        std::unique_ptr<FILE, FileClose> file(f);
        Head0 head;
        uint64_t room = 0;
        if (!head_ok(path, f, head, room)) return std::nullopt;
        return head;
    }

    // A damaged record body need not hide a readable parent link from quota eviction.
    // nullopt means the file could not be opened/read reliably, not simply that it lacks a parent.
    static std::optional<std::string> read_parent_hint(const std::filesystem::path& path) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return std::nullopt;
        std::unique_ptr<FILE, FileClose> file(f);
        uint32_t magic = 0, version = 0;
        if (!get(f, magic) || !get(f, version) || magic != kMagic ||
            !parent_version(version))
            return std::ferror(f) ? std::nullopt : std::optional<std::string>("");   // no valid parent field
        char name[kParentBytes + 1] = {0};
        if (!seek(f, 56, SEEK_SET) || PA_FREAD(name, 1, kParentBytes, f) != kParentBytes)
            return std::ferror(f) ? std::nullopt : std::optional<std::string>("");
        return std::string(name);
    }

    // Identity-only peek. It must not allocate an unbounded token list outside RESTORE admission.
    static std::optional<Head> read_identity(const std::filesystem::path& path, size_t max_tokens = SIZE_MAX) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return std::nullopt;
        std::unique_ptr<FILE, FileClose> file(f);
        Head0 open;
        uint64_t room = 0;
        if (!head_ok(path, f, open, room) || open.n_seq > max_tokens) return std::nullopt;
        Head h;
        h.seq.resize((size_t) open.n_seq);
        if (open.n_seq && PA_FREAD(h.seq.data(), sizeof(int32_t), h.seq.size(), f) != h.seq.size())
            return std::nullopt;
        h.bytes = (size_t) open.file_bytes;
        h.prompt = open.prompt;
        h.sb = open.sb;
        h.rb = open.rb;
        h.parent = open.parent;
        h.identity = open.identity;
        h.branch_at = open.branch_at;
        h.version = open.version;
        return h;
    }

    // One open file from inspection to commit. Index *headers* first; no token, checkpoint,
    // packed payload or row allocation until the caller has budgeted it. A stand-alone RESTORE
    // must not install a delta: disk parking resolves those separately through its parent chain.
    struct Restore {
        struct Entry {
            uint64_t at, bytes, packed;
            int64_t pos, count, keep;  // checkpoint position or first row; count/keep zero for marks
        };
        std::unique_ptr<FILE, FileClose> file;
        Head0 head;
        uint64_t room = 0, ids_at = 0;
        std::vector<Entry> records;
        size_t marks = 0, rows = 0;
        uint64_t through = 0;   // last covered row plus one, including an optional parent prefix
        int64_t end = 0;
        size_t scratch = 0;
        std::optional<strata::FileRevision> revision;

        bool same_revision() const {
            return head.version != kVersionBound ||
                   (revision && revision == strata::stream_revision(file.get()));
        }

        bool reopen(const std::filesystem::path& path) {
            FILE* f = nullptr;
#ifdef _WIN32
            _wfopen_s(&f, path.c_str(), L"rb");
#else
            f = std::fopen(path.c_str(), "rb");
#endif
            file.reset(f);
            return f != nullptr;
        }

        bool reopen_same(const std::filesystem::path& path) {
            return reopen(path) && same_revision();
        }

        bool open(const std::filesystem::path& path, uint64_t max_tokens, bool piece = false) {
            if (!reopen(path)) return false;
            FILE* f = file.get();
            revision = strata::stream_revision(f);
            if (!head_ok(path, f, head, room) || !same_revision() || (!piece && (!head.parent.empty() || head.branch_at)) ||
                !head.n_seq || head.n_seq > max_tokens || head.n_seq > SIZE_MAX / 4 ||
                (!piece && (!head.n_marks || !head.n_rows)) ||
                head.n_marks > head.n_seq || head.n_rows > head.n_seq ||
                head.n_marks + head.n_rows > records.max_size() || head.prompt < 0 ||
                (uint64_t) head.prompt > head.n_seq)
                return false;
            const int64_t pos = tell(f);
            if (pos < 0) return false;
            ids_at = (uint64_t) pos;
            return seek(f, head.n_seq * 4, SEEK_CUR);
        }

        size_t index_bytes() const { return (size_t) (head.n_marks + head.n_rows) * sizeof(Entry); }
        const Entry& row(size_t i) const { return records[(size_t) head.n_marks + i]; }

        bool index(uint64_t start = 0, bool piece = false) {
            if (start > head.n_seq) return false;
            FILE* f = file.get();
            records.reserve((size_t) (head.n_marks + head.n_rows));
            uint64_t last_mark = 0;
            through = start;
            for (uint64_t i = 0; i < head.n_marks + head.n_rows; ++i) {
                Raw r;
                const bool rows_record = i >= head.n_marks;
                if (!read_raw(f, head.version, rows_record, r) || r.header > room ||
                    r.packed > room - r.header || r.bytes > std::vector<uint8_t>().max_size() ||
                    (head.version != kVersion && ((r.bytes && r.packed < 8) || (!r.bytes && r.packed))))
                    return false;
                room -= r.span;
                if (rows_record) {
                    // A cut may use only the first 'keep' of the original 'count' layer-major rows.
                    if (r.first != through || !r.keep || r.keep > r.count || r.keep > head.n_seq - through ||
                        r.count > INT64_MAX - r.first || (head.rb && r.count > SIZE_MAX / head.rb) ||
                        r.bytes != r.count * head.rb) return false;
                    through += r.keep;
                } else {
                    if (r.pos <= last_mark || r.pos > head.n_seq || r.bytes != head.sb) return false;
                    last_mark = r.pos;
                }
                const int64_t at = tell(f);
                if (at < 0 || !seek(f, r.packed, SEEK_CUR)) return false;
                records.push_back({(uint64_t) at, r.bytes, r.packed, (int64_t) (rows_record ? r.first : r.pos),
                                   (int64_t) r.count, (int64_t) r.keep});
            }
            // A parked delta may add rows or marks independently. Its caller validates the
            // combined coverage. A stand-alone file stops at the last row-covered mark.
            if (piece) {
                marks = (size_t) head.n_marks;
                rows = (size_t) head.n_rows;
            } else {
                while (marks < head.n_marks && records[marks].pos <= (int64_t) through)
                    end = records[marks++].pos;
                while (rows < head.n_rows && row(rows).pos < end) ++rows;
                if (!end || !rows) return false;
            }
            if (head.version != kVersion) {
                uint64_t largest = 0;
                for (size_t i = 0; i < marks; ++i) largest = std::max(largest, records[i].packed);
                for (size_t i = 0; i < rows; ++i) largest = std::max(largest, row(i).packed);
                scratch = (size_t) std::min<uint64_t>(1u << 20, largest);
            }
            return true;
        }

        bool matches(const std::vector<int32_t>& seq, size_t count) const {
            if (count > seq.size() || count > head.n_seq || !seek(file.get(), ids_at, SEEK_SET)) return false;
            int32_t part[1024];
            for (size_t i = 0; i < count; ) {
                const size_t n = std::min<size_t>(count - i, 1024);
                if (PA_FREAD(part, sizeof(int32_t), n, file.get()) != n ||
                    std::memcmp(seq.data() + i, part, n * sizeof(int32_t))) return false;
                i += n;
            }
            return true;
        }

        bool ids(std::vector<int32_t>& seq) const {
            seq.resize((size_t) end);
            return seek(file.get(), ids_at, SEEK_SET) &&
                   PA_FREAD(seq.data(), sizeof(int32_t), seq.size(), file.get()) == seq.size();
        }

        bool decode(const Entry& r, uint8_t* dst, std::vector<uint8_t>& buf) const {
            return seek(file.get(), r.at, SEEK_SET) &&
                   read_payload(file.get(), head.version, dst, r.bytes, r.packed, &buf);
        }
    };

    static std::optional<Head> read_head(const std::filesystem::path& path) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return std::nullopt;
        Head0 open;
        uint64_t room = 0;
        if (!head_ok(path, f, open, room)) {
            std::fclose(f);
            return std::nullopt;
        }
        Head h;
        h.seq.resize((size_t) open.n_seq);
        if (open.n_seq && PA_FREAD(h.seq.data(), 4, (size_t) open.n_seq, f) != (size_t) open.n_seq) {
            std::fclose(f);
            return std::nullopt;
        }
        h.bytes = (size_t) open.file_bytes;
        h.prompt = open.prompt;
        h.sb = open.sb;
        h.rb = open.rb;
        h.parent = open.parent;
        h.identity = open.identity;
        h.branch_at = open.branch_at;
        h.version = open.version;
        h.n_rows = open.n_rows;
        bool ok = true;
        for (uint64_t i = 0; ok && i < open.n_marks; ++i) {
            Raw r;
            ok = read_raw(f, open.version, false, r) && r.span <= room;
            if (!ok) break;
            room -= r.span;
            h.payload += r.bytes;
            h.marks_bytes += r.bytes;
            h.max_record = std::max(h.max_record, r.bytes);
            h.mark_pos.push_back((int64_t) r.pos);
            ok = skip_payload(f, open.version, r.bytes, r.packed);
        }
        for (uint64_t i = 0; ok && i < open.n_rows; ++i) {
            Raw r;
            ok = read_raw(f, open.version, true, r) && r.span <= room;
            if (!ok) break;
            if (!i) {
                const int64_t pos = tell(f);
                if (pos < 0 || (uint64_t) pos < r.header) { ok = false; break; }
                h.rows_at = (uint64_t) pos - r.header;
            }
            room -= r.span;
            h.payload += r.bytes;
            h.max_record = std::max(h.max_record, r.bytes);
            h.rows_last = (int64_t) (r.first + r.keep);
            ok = skip_payload(f, open.version, r.bytes, r.packed);
        }
        std::fclose(f);
        if (!ok) return std::nullopt;
        return h;
    }

    // The whole file, unpacked into memory: what a caller that wants the payloads reads.  A caller that wants
    // them in its own buffers reads them there instead (read_into), so the file's bytes are never held twice.
    static std::optional<SessionView> read(const std::filesystem::path& path) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return std::nullopt;
        Head0 open;
        uint64_t room = 0;
        if (!head_ok(path, f, open, room)) {
            std::fclose(f);
            return std::nullopt;
        }
        SessionView v;
        v.prompt = open.prompt;
        v.sb = open.sb;
        v.rb = open.rb;
        v.identity = open.identity;
        v.seq.resize((size_t) open.n_seq);
        bool ok = !open.n_seq || PA_FREAD(v.seq.data(), 4, (size_t) open.n_seq, f) == (size_t) open.n_seq;
        v.marks.resize((size_t) open.n_marks);
        for (auto& m : v.marks) {
            Raw r;
            ok = ok && read_raw(f, open.version, false, r);
            if (!ok) break;
            room -= r.span;
            m.pos = (int64_t) r.pos;
            m.state.resize((size_t) r.bytes);
            ok = ok && read_payload(f, open.version, m.state.data(), r.bytes, r.packed);
        }
        v.rows.resize((size_t) open.n_rows);
        for (auto& r : v.rows) {
            Raw raw;
            ok = ok && read_raw(f, open.version, true, raw);
            if (!ok) break;
            room -= raw.span;
            r.first = (int64_t) raw.first;
            r.count = (int64_t) raw.count;
            r.keep = (int64_t) raw.keep;
            r.data.resize((size_t) raw.bytes);
            ok = ok && read_payload(f, open.version, r.data.data(), raw.bytes, raw.packed);
        }
        std::fclose(f);
        return ok ? std::optional<SessionView>(std::move(v)) : std::nullopt;
    }

    // The file's records, one at a time: the payload of each is unpacked into the buffer the caller names.
    // `visit` is called with the record and returns where the payload goes; null means the memory for it
    // is not there and the read fails.  The file's token list and sizes are in `head`.
    template<class Visit>
    static bool read_into(const std::filesystem::path& path, Head& head, Visit&& visit) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return false;
        Head0 open;
        uint64_t room = 0;
        if (!head_ok(path, f, open, room)) {
            std::fclose(f);
            return false;
        }
        head.seq.resize((size_t) open.n_seq);
        bool ok = !open.n_seq || PA_FREAD(head.seq.data(), 4, (size_t) open.n_seq, f) == (size_t) open.n_seq;
        head.prompt = open.prompt;
        head.sb = open.sb;
        head.rb = open.rb;
        head.parent = open.parent;
        head.identity = open.identity;
        head.branch_at = open.branch_at;
        for (uint64_t i = 0; ok && i < open.n_marks; ++i) {
            Raw raw;
            ok = read_raw(f, open.version, false, raw);
            if (!ok) break;
            room -= raw.span;
            Record r;
            r.kind = Record::kMark;
            r.index = (size_t) i;
            r.pos = (int64_t) raw.pos;
            r.raw = raw.bytes;
            head.mark_pos.push_back(r.pos);
            uint8_t* dst = visit(r);
            if (!dst) { ok = false; break; }
            ok = read_payload(f, open.version, dst, raw.bytes, raw.packed);
        }
        for (uint64_t i = 0; ok && i < open.n_rows; ++i) {
            Raw raw;
            ok = read_raw(f, open.version, true, raw);
            if (!ok) break;
            room -= raw.span;
            Record r;
            r.kind = Record::kRows;
            r.index = (size_t) i;
            r.first = (int64_t) raw.first;
            r.count = (int64_t) raw.count;
            r.keep = (int64_t) raw.keep;
            r.raw = raw.bytes;
            head.rows_last = (int64_t) (raw.first + raw.keep);
            uint8_t* dst = visit(r);
            if (!dst) { ok = false; break; }
            ok = read_payload(f, open.version, dst, raw.bytes, raw.packed);
        }
        std::fclose(f);
        return ok;
    }

    // A payload's bytes, out of the file's packed bytes: a version 2 payload is the bytes as they are, a
    // version 3 payload is packed.  False: the bytes are not the payload they say.
    static bool unpack(uint32_t version, const uint8_t* in, size_t in_bytes, uint8_t* dst, uint64_t bytes) {
        audit::HostSpan audit_unpack(__FILE__, __LINE__, "session-unpack", bytes);
        if (!packed_version(version)) {
            if (in_bytes != bytes) return false;
            if (bytes) PA_MEMCPY(dst, in, (size_t) bytes);
            return true;
        }
        size_t at = 0;
        uint64_t left = bytes;
        while (left) {
            if (at + 8 > in_bytes) return false;
            uint64_t h = 0;
            PA_MEMCPY(&h, in + at, 8);
            at += 8;
            if (h & (1ull << 63)) {   // a run of zeros
                const uint64_t run = h & ~(1ull << 63);
                if (run > left) return false;
                if (dst) PA_MEMSET(dst + (bytes - left), 0, (size_t) run);
                left -= run;
                continue;
            }
            if (h > left || at + h > in_bytes) return false;
            if (dst) PA_MEMCPY(dst + (bytes - left), in + at, (size_t) h);
            at += (size_t) h;
            left -= h;
        }
        return true;
    }

    // The file's records, one at a time, with their payloads packed: the caller unpacks a record when it wants
    // it, so the payloads never have to be in the host memory all at once.  `visit` gets the record and the
    // payload's packed bytes in a buffer it takes over; it returns false to stop the read.  A version 2 file's
    // payloads come as they are.
    template<class Visit>
    static bool read_packed(const std::filesystem::path& path, Head& head, Visit&& visit,
                            bool marks_only = false) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return false;
        Head0 open;
        uint64_t room = 0;
        if (!head_ok(path, f, open, room)) {
            std::fclose(f);
            return false;
        }
        head.seq.resize((size_t) open.n_seq);
        bool ok = !open.n_seq || PA_FREAD(head.seq.data(), 4, (size_t) open.n_seq, f) == (size_t) open.n_seq;
        head.prompt = open.prompt;
        head.sb = open.sb;
        head.rb = open.rb;
        head.parent = open.parent;
        head.identity = open.identity;
        head.branch_at = open.branch_at;
        head.version = open.version;
        head.n_rows = open.n_rows;
        std::vector<uint8_t> packed;
        for (uint64_t i = 0; ok && i < open.n_marks; ++i) {
            Raw raw;
            ok = read_raw(f, open.version, false, raw);
            if (!ok) break;
            room -= raw.span;
            Record r;
            r.kind = Record::kMark;
            r.index = (size_t) i;
            r.pos = (int64_t) raw.pos;
            r.raw = raw.bytes;
            head.mark_pos.push_back(r.pos);
            head.payload += raw.bytes;
            head.marks_bytes += raw.bytes;
            head.max_record = std::max(head.max_record, raw.bytes);
            packed.assign((size_t) raw.packed, 0);
            if (raw.packed && PA_FREAD(packed.data(), 1, (size_t) raw.packed, f) != (size_t) raw.packed) {
                ok = false;
                break;
            }
            if (!visit(r, std::move(packed), open.version)) {
                ok = false;
                break;
            }
        }
        if (marks_only) {
            // The rows are not wanted now: the file is not walked into them, and where they begin is where the
            // file stands.  The rows' bytes are then read once, when the conversation takes the engine.
            const int64_t pos = tell(f);
            if (pos < 0) ok = false;
            else head.rows_at = (uint64_t) pos;
            std::fclose(f);
            return ok;
        }
        for (uint64_t i = 0; ok && i < open.n_rows; ++i) {
            Raw raw;
            ok = read_raw(f, open.version, true, raw);
            if (!ok) break;
            room -= raw.span;
            Record r;
            r.kind = Record::kRows;
            r.index = (size_t) i;
            r.first = (int64_t) raw.first;
            r.count = (int64_t) raw.count;
            r.keep = (int64_t) raw.keep;
            r.raw = raw.bytes;
            head.payload += raw.bytes;
            head.max_record = std::max(head.max_record, raw.bytes);
            head.rows_last = (int64_t) (raw.first + raw.keep);
            if (!i) {
                const int64_t pos = tell(f);
                if (pos < 0 || (uint64_t) pos < raw.header) { ok = false; break; }
                head.rows_at = (uint64_t) pos - raw.header;
            }
            packed.assign((size_t) raw.packed, 0);
            if (raw.packed && PA_FREAD(packed.data(), 1, (size_t) raw.packed, f) != (size_t) raw.packed) {
                ok = false;
                break;
            }
            if (!visit(r, std::move(packed), open.version)) {
                ok = false;
                break;
            }
        }
        std::fclose(f);
        return ok;
    }

    // The rows' records from a file's offset, one at a time, with their payloads packed: a reader that has
    // the checkpoints already does not walk the file again for them.
    template<class Visit>
    static bool read_packed_rows(const std::filesystem::path& path, uint64_t at, uint64_t n_rows, uint32_t version,
                                 Visit&& visit) {
        FILE* f = nullptr;
#if defined(_WIN32)
        _wfopen_s(&f, path.c_str(), L"rb");
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return false;
        if (!seek(f, at, SEEK_SET)) {
            std::fclose(f);
            return false;
        }
        bool ok = true;
        std::vector<uint8_t> packed;
        for (uint64_t i = 0; i < n_rows; ++i) {
            Raw raw;
            ok = read_raw(f, version, true, raw);
            if (!ok) break;
            Record r;
            r.kind = Record::kRows;
            r.index = (size_t) i;
            r.first = (int64_t) raw.first;
            r.count = (int64_t) raw.count;
            r.keep = (int64_t) raw.keep;
            r.raw = raw.bytes;
            packed.assign((size_t) raw.packed, 0);
            if (raw.packed && PA_FREAD(packed.data(), 1, (size_t) raw.packed, f) != (size_t) raw.packed) {
                ok = false;
                break;
            }
            if (!visit(r, std::move(packed), version)) {
                ok = false;
                break;
            }
        }
        std::fclose(f);
        return ok;
    }

    // The files a file adds to, the root first: the file itself and the files it names as parents, read
    // through their headers.  False: a file is missing, unreadable, or the chain loops.
    static bool chain_of(const std::filesystem::path& path, std::vector<std::filesystem::path>& chain) {
        chain.clear();
        std::filesystem::path at = path;
        for (size_t guard = 0; guard < 4096; ++guard) {
            for (const auto& p : chain)
                if (p == at) return false;   // a file that is its own ancestor
            chain.push_back(at);
            FILE* f = nullptr;
#if defined(_WIN32)
            _wfopen_s(&f, at.c_str(), L"rb");
#else
            f = std::fopen(at.c_str(), "rb");
#endif
            if (!f) return false;
            Head0 open;
            uint64_t room = 0;
            const bool ok = head_ok(at, f, open, room);
            std::fclose(f);
            if (!ok) return false;
            if (open.parent.empty()) return true;
            const auto parent = parent_name(open.parent);
            if (!parent) return false;
            at = at.parent_path() / *parent;
        }
        return false;   // a chain that does not end
    }

    // The records of a file's chain, from the root down: the file and the files it adds to, in the order the
    // conversation's rows and checkpoints run.  `visit` gets the record and the payload's packed bytes, as
    // read_packed gives them.  False: a file of the chain is missing or unreadable.
    template<class Visit>
    static bool read_chain(const std::filesystem::path& path, Head& head, Visit&& visit) {
        std::vector<std::filesystem::path> chain;
        if (!chain_of(path, chain)) return false;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it)
            if (!read_packed(*it, head, visit)) return false;
        return true;
    }

private:
    // A payload's bytes, packed: a run of zeros is a count, the rest is a literal run.  The engine's rows hold a
    // block's compressed row once per block, so most of a payload is empty positions.
    class Packer {
    public:
        explicit Packer(FILE* f) : f_(f) {}

        void reset() { lit_.clear(); written_ = 0; }
        uint64_t written() const { return written_; }
        bool failed() const { return failed_; }
        bool limited() const { return limited_; }
        void limit(uint64_t n) { limit_ = n; }

        void put(const uint8_t* p, size_t n) {
            audit::HostSpan audit_pack(__FILE__, __LINE__, "session-pack-scan", n);
            size_t i = 0;
            while (i < n && !failed_) {
                const uint8_t* z = (const uint8_t*) std::memchr(p + i, 0, n - i);
                if (!z) { add_literal(p + i, n - i); break; }
                const size_t lit = (size_t) (z - (p + i));
                if (lit) add_literal(p + i, lit);
                const size_t run = zero_run(p + i + lit, n - i - lit);
                add_zeros(run);
                i += lit + run;
            }
        }

        // The last of a payload's bytes.
        void finish() { flush_lit(); }

private:

        // The length of the run of zeros at `p`, at most `n` bytes: eight bytes at a time, so a payload that is
        // mostly zeros is counted a word at a time.  A byte at a time would cost a cycle per byte, and a
        // payload of a real conversation is mostly zeros.
        static size_t zero_run(const uint8_t* p, size_t n) {
            size_t at = 0;
            while (at + 8 <= n) {
                uint64_t w;
                // An alias-safe scalar word load, not a bulk copy. Packer::put accounts the scan
                // once per chunk; probing every word would dominate serialization itself.
                std::memcpy(&w, p + at, 8);
                if (w) {
                    for (size_t k = 0; k < 8; ++k)
                        if (p[at + k]) return at + k;
                }
                at += 8;
            }
            while (at < n && p[at] == 0) ++at;
            return at;
        }

        static constexpr size_t kMinRun = 16;   // a shorter run of zeros stays literal: a count costs 8 bytes
        static constexpr size_t kMaxLit = (size_t) 1 << 16;

        void add_literal(const uint8_t* p, size_t n) {
            lit_.insert(lit_.end(), p, p + n);
            if (lit_.size() >= kMaxLit) flush_lit();
        }
        void add_zeros(size_t n) {
            if (n < kMinRun) {   // too short to pay for its count
                lit_.insert(lit_.end(), n, (uint8_t) 0);
                if (lit_.size() >= kMaxLit) flush_lit();
                return;
            }
            flush_lit();
            put_u64((uint64_t) n | (1ull << 63));
        }
        bool allow(uint64_t n) {
            if (failed_) return false;
            if (n <= limit_ - written_) return true;
            failed_ = limited_ = true;
            return false;
        }
        void flush_lit() {
            if (lit_.empty() || !allow(sizeof(uint64_t) + lit_.size())) return;
            put_u64((uint64_t) lit_.size());
            if (failed_) return;
            if (PA_FWRITE(lit_.data(), 1, lit_.size(), f_) != lit_.size()) failed_ = true;
            written_ += lit_.size();
            lit_.clear();
        }
        void put_u64(uint64_t v) {
            if (!allow(sizeof v)) return;
            if (PA_FWRITE(&v, sizeof v, 1, f_) != 1) failed_ = true;
            written_ += sizeof v;
        }

        FILE* f_ = nullptr;
        std::vector<uint8_t> lit_;
        uint64_t written_ = 0, limit_ = std::numeric_limits<uint64_t>::max();
        bool failed_ = false, limited_ = false;
    };

    // The payload of a record, unpacked: a version 2 payload is the bytes as they are, a version 3 payload is
    // packed.  `dst` may be null: the payload is then skipped.  `packed` is the payload's size in the file, which
    // the reader checks against the bytes it reads.
    static bool read_payload(FILE* f, uint32_t version, uint8_t* dst, uint64_t bytes, uint64_t packed,
                             std::vector<uint8_t>* reuse = nullptr) {
        if (version == kVersion) {
            if (!bytes) return true;
            if (!dst) return seek(f, bytes, SEEK_CUR);
            return PA_FREAD(dst, 1, (size_t) bytes, f) == (size_t) bytes;
        }
        // The packed bytes come in blocks and the decode runs out of the block, not out of the file: a read for
        // every run would be hundreds of thousands of small reads, and a cold file then costs more than the
        // unpacked file did.  `dst` may be null: the payload is then stepped over.
        constexpr size_t kBlock = (size_t) 1 << 20;
        std::vector<uint8_t> local;
        if (!reuse) local.resize(kBlock);
        auto& buf = reuse ? *reuse : local;
        size_t pos = 0, end = 0;
        uint64_t left = bytes, read = 0;
        const auto more = [&](size_t need) -> bool {
            while (end - pos < need) {
                if (pos) {   // what is left of the block to the front
                    std::memmove(buf.data(), buf.data() + pos, end - pos);
                    end -= pos;
                    pos = 0;
                }
                if (need > buf.size()) return false;   // a literal longer than the block
                if ((uint64_t) (need - end) > packed - read) return false;
                // RESTORE's validation pass often sees a single literal. Read only the
                // run header first so its payload can be skipped, not read twice.
                const size_t window = !dst && reuse && !read ? 8 : buf.size() - end;
                const size_t want = (size_t) std::min<uint64_t>(window, packed - read);
                if (!want) return false;
                if (PA_FREAD(buf.data() + end, 1, want, f) != want) return false;
                end += want;
                read += want;
            }
            return true;
        };
        while (left) {
            if (!more(8)) return false;
            uint64_t h = 0;
            PA_MEMCPY(&h, buf.data() + pos, 8);
            pos += 8;
            if (h & (1ull << 63)) {   // a run of zeros
                const uint64_t run = h & ~(1ull << 63);
                if (run > left) return false;
                if (dst) PA_MEMSET(dst + (bytes - left), 0, (size_t) run);
                left -= run;
                continue;
            }
            if (h > left) return false;
            if (!dst && reuse && h == left && pos == end && h == packed - read)
                return seek(f, h, SEEK_CUR);
            if (h <= buf.size() && more((size_t) h)) {
                if (dst) PA_MEMCPY(dst + (bytes - left), buf.data() + pos, (size_t) h);
                pos += (size_t) h;
            } else {   // a literal longer than the block: consume the prefetched bytes first
                if (h <= buf.size()) return false;  // a truncated literal, not a long one
                const size_t buffered = (size_t) std::min<uint64_t>(end - pos, h);
                if (dst && buffered) PA_MEMCPY(dst + (bytes - left), buf.data() + pos, buffered);
                pos += buffered;
                const uint64_t remaining = h - buffered;
                if (remaining > packed - read) return false;
                if (dst) {
                    if (PA_FREAD(dst + (bytes - left) + buffered, 1, (size_t) remaining, f) != (size_t) remaining)
                        return false;
                } else if (!seek(f, remaining, SEEK_CUR)) {
                    return false;
                }
                read += remaining;
            }
            left -= h;
        }
        return read == packed && (!reuse || pos == end);
    }

    // The payload of a record, passed over: what read_head does to reach the next record.
    static bool skip_payload(FILE* f, uint32_t version, uint64_t bytes, uint64_t packed) {
        return read_payload(f, version, nullptr, bytes, packed);
    }

    // Fills in a record's packed size, which is only known once the payload is written.  The file is a
    // temporary one until it is renamed, so a seek back is safe.
    static int64_t tell(FILE* f) {
#if defined(_WIN32)
        return _ftelli64(f);
#else
        return (int64_t) ::ftello(f);
#endif
    }

    static bool seek(FILE* f, uint64_t at, int origin) {
        if (at > (uint64_t) (std::numeric_limits<int64_t>::max)()) return false;
#if defined(_WIN32)
        return _fseeki64(f, (int64_t) at, origin) == 0;
#else
        if (at > (uint64_t) (std::numeric_limits<off_t>::max)()) return false;
        return ::fseeko(f, (off_t) at, origin) == 0;
#endif
    }

    static bool patch(FILE* f, int64_t at, uint64_t packed) {
        if (at < 0 || !seek(f, (uint64_t) at, SEEK_SET)) return false;
        if (PA_FWRITE(&packed, sizeof packed, 1, f) != 1) return false;
        return seek(f, 0, SEEK_END);
    }

    template<class T>
    static bool put(FILE* f, T v) {
        return PA_FWRITE(&v, sizeof v, 1, f) == 1;
    }
    template<class T>
    static bool get(FILE* f, T& v) {
        return PA_FREAD(&v, sizeof v, 1, f) == 1;
    }
};

}  // namespace strata::poly
