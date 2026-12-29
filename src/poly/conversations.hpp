// src/poly/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
#pragma once
#include "transfer_audit.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "auto_restore.hpp"
#include "session_store.hpp"
#include "spill.hpp"

namespace strata::poly {

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    // Retained only so older launch configs remain accepted. Checkpoints are scheduled at semantic chat boundaries
    // supplied by the server, plus the prompt end for its logits; a token interval is not a scheduling rule.
    int64_t every = 0;
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked unless a session dir is
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    bool keep_branches = true; ///< a conversation the client changed keeps its old version as a branch of its
    ///< own; off: the old version is replaced, and the client's own branching does the work
    std::function<bool(size_t)> admit;   ///< whether the host can spare this many bytes; unset: it can
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
    std::filesystem::path session_dir;   ///< parked conversations go to files here and free their host memory; the
                                         ///< files of earlier runs come back as parked conversations.  Empty: the
                                         ///< host memory of park_mib, as before
    int64_t session_max_mib = 16384;     ///< published parking budget; 0 means no byte limit
    uint64_t session_min_free_bytes = 0; ///< preserve this much free disk when staging a park
    size_t fail_session_remove = 0;      ///< CPU test: refuse the N-th removal in a parking transaction
    bool fail_session_publish = false;   ///< CPU test: refuse publishing a fully staged park
    // The active prompt needs physical room; optional cache growth must leave the parking floor.
    std::function<std::optional<uint64_t>()> restore_available;
    uint64_t restore_max_tokens = INT64_MAX;
    uint64_t restore_floor_bytes = 0;    ///< GEN: optional warm history, not required anchors
    int fail_blob_at = 0;                ///< a test's lever: the N-th blob allocation comes out null; 0: none
    // A standalone auto mount can block on two different files; report each phase separately.
    std::function<void(const char*, uint64_t)> restore_wait;
    bool session_identity_required = false;
    std::string session_identity;
    std::function<bool()> session_sources_current;
};

template<class E>
class Conversations {
public:
    Conversations(E& engine, CacheOptions o)
        : e_(engine), o_(std::move(o)), slots_((size_t) std::max(o_.park_slots, 0) + 1) {
        if (!o_.session_dir.empty() && !disk_identity_ready()) {
            disk_note("session parking unavailable; the loaded MiMo inputs cannot be identified");
            o_.session_dir.clear();   // RAM parks still work
        }
        if (!o_.session_dir.empty() && store_.lock(o_.session_dir)) {
            scan_disk();
            SessionStore::Catalog catalog;
            if (!catalog.scan(o_.session_dir, e_.state_bytes(), e_.row_bytes(), o_.session_identity)) {
                disk_note("session directory could not be fully measured; no files removed");
            } else if (catalog.bytes > disk_budget() && o_.log) {
                std::fprintf(o_.log, "strata-poly: session directory is already over budget: %llu of %llu bytes "
                             "(%llu legacy or unmanaged bytes); existing files left in place\n",
                             (unsigned long long) catalog.bytes, (unsigned long long) disk_budget(),
                             (unsigned long long) catalog.legacy);
            }
        } else if (!o_.session_dir.empty()) {
            disk_note("session parking unavailable; the session directory is locked or not writable");
        }
    }

    /// The tokens the engine has read.
    const std::vector<int32_t>& seq() const { return slots_[cur_].seq; }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    int64_t resume(const std::vector<int32_t>& ids, const std::vector<int64_t>* desired = nullptr,
                   const std::vector<int64_t>* frozen = nullptr) {
        const int64_t n = (int64_t) ids.size();
        anchors_.clear();
        frozen_ = frozen ? *frozen : std::vector<int64_t>{};
        semantic_ = desired && !desired->empty() && desired->size() <= 4;
        if (desired) checkpoints_at(*desired);
        size_t best = cur_;
        int64_t at = 0, same = 0;
        ++clock_;
        const auto pick = [&]() {
            best = cur_;
            at = 0, same = 0;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != cur_ && slots_[i].missed == clock_) continue;
                const Slot& s = slots_[i];
                const int64_t c = common(s.seq, ids);
                const int64_t r = slot_reach(s, c, n, i == cur_ && s.held, semantic_ ? &anchors_ : nullptr,
                                             !s.disk.empty() && s.missed != clock_);
                if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
            }
        };
        DiskRead staged;
        pick();
        while (at > 0 && !slots_[best].disk.empty() && slots_[best].missed != clock_) {
            try {
                if (materialize(best, at, n - 1, staged, frozen != nullptr)) break;
            } catch (const std::bad_alloc&) {
                // Allocation pressure need not last until even the next request.
            }
            staged = {};
            slots_[best].missed = clock_;   // skip the file, not the live KV or the next GEN
            pick();
        }
        if (at == 0) {
            // nothing kept starts like this
            if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
            slots_[cur_] = Slot{};
            e_.reset();
        } else if (best != cur_ || at < len(cur())) {
            const bool entering = best != cur_;
            const bool parked = entering && !slots_[best].disk.empty();
            if (best != cur_ && !enter(best, at, staged)) {
                // The old conversation has already been parked if possible. No second park
                // may read back partially replaced rows. Restart this prompt from a clean KV.
                at = 0;
            } else {
                // Keep one owner through branch(), not a second copy of a potentially huge state.
                const auto& source = staged.replace_live ? staged.marks : cur().marks;
                const BlobPtr state = staged.loan ? staged.loan : checkpoint(source, at);
                // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
                // client may send that again, so the conversation is parked and this one goes on in a copy.
                if (!o_.keep_branches || same >= cur().prompt || !branch(at, parked, staged.replace_live, entering))
                    cut(cur(), at);
                e_.load_state(state->data(), at);
            }
        }
        // The uncut live marks were needed by park() if the prompt branched.
        if (staged.replace_live) cur().marks = std::move(staged.marks);
        if (!staged.chain.empty() && o_.checkpoints > 0) trim_marks(cur());
        cur().stamp = clock_;
        // every way resume() leaves the engine at the conversation's last token (read(), branch()/cut(), adopt());
        // the server's reads then keep the two in step until the next resume()
        cur().held = true;
        return at;
    }

    /// Semantic assistant boundaries in the prompt that resume() took up. Positions are token-prefix lengths and
    /// come from the server's rendered template, never from a guessed control token.
    void checkpoints_at(std::vector<int64_t> at) {
        anchors_ = std::move(at);
        anchors_.erase(std::remove_if(anchors_.begin(), anchors_.end(), [](int64_t p) { return p < 1; }), anchors_.end());
        std::sort(anchors_.begin(), anchors_.end());
        anchors_.erase(std::unique(anchors_.begin(), anchors_.end()), anchors_.end());
    }

    // Compatibility for callers compiled against the old single-boundary API.
    void turn_at(int64_t at) { checkpoints_at(at > 0 ? std::vector<int64_t>{at} : std::vector<int64_t>{}); }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        if (o_.checkpoints < 1) return want;
        const auto next = std::upper_bound(anchors_.begin(), anchors_.end(), at);
        return next != anchors_.end() ? std::min(want, *next - at) : want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last, const std::vector<int64_t>* retain = nullptr) {
        if (o_.checkpoints < 1 || at < 1 || (!last && !std::binary_search(anchors_.begin(), anchors_.end(), at))) return;
        if (const BlobPtr b = mark(at, last ? retain : nullptr)) e_.save_state(b->data());
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        for (const int64_t p : anchors_)
            if (p > at && p < at + n) due.push_back(p);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints) after_.erase(after_.begin() + (std::ptrdiff_t) drop_of(after_));
        }
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(e_.state_bytes()) : nullptr});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        std::vector<Checkpoint> marks;
        for (const Checkpoint& m : s.marks)
            if (stays(m)) marks.push_back(m);
        for (const Checkpoint& m : due_)
            if (stays(m)) marks.push_back(m);
        s.marks = std::move(marks);
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at. A borrowed disk checkpoint has no retained state: return its registration
    /// for the next GEN instead of forgetting it or shortening it to an older anchor.
    int64_t rewind() {
        due_.clear();
        Slot& s = cur();
        if (s.marks.empty() || borrowed(s)) {
            drop();
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        e_.load_state(s.marks.back().state->data(), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n, bool milestone = false, const std::vector<int64_t>* retain = nullptr) {
        cur().prompt = std::min(n, len(cur()));
        Slot& s = cur();
        s.auto_end = milestone && n <= len(s) && n > 1 && checkpoint(s.marks, n - 1) &&
            std::all_of(anchors_.begin(), anchors_.end(), [&](int64_t p) { return bool(checkpoint(s.marks, p)); }) ? n - 1 : 0;
        s.full_end_mode = false;
        if (s.auto_end) {
            s.marks.erase(std::remove_if(s.marks.begin(), s.marks.end(), [&](const Checkpoint& m) {
                // A one-shot requests no new history snapshots. Do not erase a
                // valid one it borrowed and that a normal swipe can use again.
                return m.pos != n - 1 && !std::binary_search(anchors_.begin(), anchors_.end(), m.pos) &&
                       !(retain && std::find(retain->begin(), retain->end(), m.pos) != retain->end());
            }), s.marks.end());
        }
    }
    /// The completed prompt is now eligible for promotion by a later GEN.
    /// Keep only actual snapshots (never turn an optional F into a read boundary).
    int64_t full_prompt_was(int64_t n) {
        Slot& s = cur();
        prompt_was(n);
        s.full_end_mode = true;
        const auto old = [&](const Checkpoint& k) {
            return k.pos != n - 1 && !protected_mark(k.pos);
        };
        s.marks.erase(std::remove_if(s.marks.begin(), s.marks.end(), old), s.marks.end());
        s.disk_marks.erase(std::remove_if(s.disk_marks.begin(), s.disk_marks.end(),
            [&](int64_t pos) { return !checkpoint(s.marks, pos); }), s.disk_marks.end());
        return checkpoint(s.marks, n - 1) ? n - 1 : 0;
    }

    /// The automatic full-session end has its own existing SAVE slot,
    /// separate from the prompt-cache checkpoints, but is shared by RAM/disk parks.
    int64_t full_end() {
        Slot& s = cur();
        const int64_t end = len(s);
        if (!s.full_end_mode || o_.checkpoints == 0 || !end || !s.held) return 0;
        if (checkpoint(s.marks, end)) return end;
        try {
            // Automatic E is one extra retained state, not the P needed for
            // this GEN. A manual SAVE can still ask for E under its own policy.
            if (o_.admit && !o_.admit(e_.state_bytes())) return 0;
            if (const BlobPtr b = blob(e_.state_bytes())) {
                e_.save_state(b->data());
                s.marks.push_back({end, b});
                return end;
            }
        } catch (const std::bad_alloc&) {
            // A later explicit SAVE can try again. Keep the valid live KV.
        }
        return 0;
    }

    // Protocol dedup derives identity from real retained checkpoints, not the
    // requested optional hints. A not-yet-captured SAVE end is reported by SAVE.
    template<class Emit>
    void full_marks(Emit emit) const {
        const Slot& s = slots_[cur_];
        if (s.full_end_mode)
            for (const Checkpoint& k : s.marks) emit(k.pos);
    }

    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        if (borrowed(cur()) && return_loan()) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
    }

    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
    }
    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
            void adopt(std::vector<int32_t> seq) {
        Slot& s = cur();
        s = Slot{};
        s.seq = std::move(seq);
        s.prompt = len(s);
        s.stamp = ++clock_;
        s.held = true;
    }

    /// Whether the current conversation is complete: tokens, and one checkpoint to come back to.  This is what
    /// the line protocol's SAVE needs (the Qwen engine refuses the save without it).
    bool complete() const {
        const Slot& s = slots_[cur_];
        return !s.seq.empty() && !s.marks.empty() && s.marks.back().pos > 0;
    }

    enum class SOut { saved, empty, io, storage, memory, checkpoint };
    enum class SLoad { ok, missing, unreadable, foreign, no_ram, io, keep_live };

    /// SAVE <path>: the current conversation whole.  Its rows go to the engine's end and the state there is in
    /// the file, so a return from a restart reads the conversation on from its last token. Stage the new
    /// end and any optional RAM row copy locally; neither can change rewind or parking on a failed write.
    /// `emit(done, total)`, when given, is the write's progress in payload bytes.  `empty`: there is
    /// nothing complete to save; `storage`: the disk did not hold the file (the server's 507); `io`: the file
    /// could not be written (the caller reports `file_bytes` and `published` either way, as the server's line
    /// protocol needs, and `flaw`, when given, as the write's own words about it).
    SOut snapshot(const std::filesystem::path& dir, const std::string& name,
                  const std::function<void(uint64_t, uint64_t)>& emit, size_t& file_bytes, bool& published,
                  const char** flaw = nullptr, std::vector<int64_t>* written_marks = nullptr, bool prompt_only = false,
                  uint64_t max_file_bytes = UINT64_MAX) {
        file_bytes = 0;
        published = false;
        if (written_marks) written_marks->clear();
        if (flaw) *flaw = nullptr;
        if (!disk_identity_ready()) {
            if (flaw) *flaw = "the loaded MiMo input revision is unavailable or has changed; reload the model";
            return SOut::io;
        }
        const std::string file_name = SessionStore::Catalog::key(name);
        const auto is_park_temp = [&] {
            return file_name.size() > 4 && file_name.compare(file_name.size() - 4, 4, ".tmp") == 0 &&
                   SessionStore::owned(file_name.substr(0, file_name.size() - 4));
        };
        if (!o_.session_dir.empty()) {
            std::error_code ec;
            if (std::filesystem::equivalent(dir, o_.session_dir, ec)) {
                // Even a manually requested SAVE would look engine-owned after a restart if its name
                // matched the old token hash, or overwrite a base still used by a parked branch.
                uint64_t serial = 0;
                const bool legacy = SessionStore::legacy_serial(file_name, cur().seq.size(), serial) &&
                                    SessionFile::name_for(cur().seq, serial) == file_name;
                const auto target = dir / SessionFile::from_utf8(name);
                const auto existing = file_name.size() >= 22 && file_name[16] == '-' &&
                                      std::filesystem::is_regular_file(std::filesystem::symlink_status(target, ec))
                                  ? SessionFile::read_fixed_head(target) : std::nullopt;
                if (legacy || SessionStore::owned(file_name) || is_park_temp() || file_name == ".park.lock" ||
                    (existing && SessionStore::old_name(file_name, *existing, target))) {
                    if (flaw) *flaw = "this file name is reserved for the parking cache";
                    return SOut::io;
                }
            }
        }
        // A live slot already owns its marks. Its parking file is only the base of
        // a future delta; reopening it here would discard marks added since the GEN.
        Slot& s = cur();
        if (!complete()) return SOut::empty;
        if (prompt_only && !s.auto_end) {
            if (flaw) *flaw = "the live slot has no complete milestone prompt";
            return SOut::checkpoint;
        }
        const int64_t end = prompt_only ? s.auto_end : len(s);
        const int64_t from = prompt_only ? untrimmed_rows(s, end) : saved(s);
        // A missing anchor cannot be repaired by capturing the live end (except
        // at that exact position). Check before any state or row allocation so
        // an impossible SAVE neither copies KV nor reports a misleading OOM.
        if (semantic_) {
            for (const int64_t p : anchors_) {
                if (p != end && !checkpoint(s.marks, p)) {
                    const size_t required = anchors_.size() + (size_t) (s.prompt > 1 &&
                        !std::binary_search(anchors_.begin(), anchors_.end(), s.prompt - 1));
                    if (flaw) *flaw = required > (size_t) o_.checkpoints
                        ? "requested checkpoints and prompt end exceed --prompt-cache"
                        : "a requested checkpoint state is missing";
                    return SOut::checkpoint;
                }
            }
        }
        std::vector<Checkpoint> staged;
        if (!prompt_only && s.marks.back().pos != end) {
            // Reserve the mandatory end before considering any optional copy.
            const BlobPtr hold = blob(e_.state_bytes());
            if (!hold) return SOut::memory;
            e_.save_state(hold->data());
            staged = s.marks;
            // A one-token extension can reuse the previous SAVE end in before()
            // without ever calling trim_marks(). Keep at most one extra SAVE end.
            // Do not truncate a restored history on a plain load/save round trip.
            if (staged.size() > (size_t) o_.checkpoints) {
                const auto stale = std::find_if(staged.rbegin(), staged.rend(), [&](const Checkpoint& k) {
                    return ((!semantic_ && o_.checkpoints == 0) || k.pos != s.prompt - 1) &&
                           (!semantic_ || !std::binary_search(anchors_.begin(), anchors_.end(), k.pos));
                });
                if (stale != staged.rend()) staged.erase(stale.base() - 1);
            }
            staged.push_back({end, hold});
        }
        const auto& marks = staged.empty() ? s.marks : staged;
        BlobPtr fresh;
        std::vector<SessionFile::StreamRows> tail_rows;
        if (from < end) {   // the rows the engine still holds alone
            const size_t bytes = (size_t) (end - from) * e_.row_bytes();
            if (!prompt_only && o_.session_dir.empty() && (!o_.admit || o_.admit(bytes))) {
                try {
                    fresh = blob(bytes);
                    if (fresh) s.rows.reserve(s.rows.size() + 1);
                } catch (const std::bad_alloc&) {
                    fresh.reset();  // Optional: a smaller streaming transfer can still fit.
                }
            }
            if (fresh) {
                e_.save_rows(from, end - from, fresh->data());
                tail_rows.push_back({from, end - from, end - from, SessionFile::part_of(fresh->data(), bytes)});
            } else {
                // Disk parking or low headroom: stream directly from the engine. A SAVE
                // after a low-memory RESTORE must not silently cache the full row payload.
                const size_t rb = e_.row_bytes();
                const int64_t chunk = rb ? (int64_t) std::max<size_t>(1, ((size_t) 4 << 20) / rb) : end - from;
                for (int64_t first = from; first < end; ) {
                    const int64_t count = std::min(chunk, end - first);
                    SessionFile::SessionPart tail;
                    tail.bytes = (uint64_t) count * rb;
                    // A capture is indivisible; splitting it would change the engine's layer strides.
                    tail.align = tail.bytes;
                    tail.fill = [this, first, count, rb](void* dst, size_t off, size_t n) {
                        if (off != 0 || n != (size_t) count * rb) return false;
                        e_.save_rows(first, count, (uint8_t*) dst);
                        return true;
                    };
                    tail_rows.push_back({first, count, count, tail});
                    first += count;
                }
            }
        }
        std::vector<std::pair<int64_t, SessionFile::SessionPart>> parts;
        parts.reserve(marks.size());
        for (const Checkpoint& m : marks) {
            // In semantic mode persist the requested anchors, prompt-end state and live end only.
            if (m.pos > end || (prompt_only && m.pos != end &&
                !std::binary_search(anchors_.begin(), anchors_.end(), m.pos))) continue;
            if (semantic_ && !(s.full_end_mode && protected_mark(m.pos)) &&
                !std::binary_search(anchors_.begin(), anchors_.end(), m.pos) &&
                m.pos != s.prompt - 1 && m.pos != end) continue;
            parts.push_back({m.pos, SessionFile::part_of(m.state->data(), m.state->bytes())});
        }
        if (semantic_ && !s.full_end_mode && parts.size() > anchors_.size() + 2) {
            if (flaw) *flaw = "the checkpoint set exceeds its anchors and two ends";
            return SOut::checkpoint;
        }
        std::vector<SessionFile::StreamRows> rows;
        rows.reserve(s.rows.size() + tail_rows.size());
        for (const Rows& r : s.rows)
            if (r.first < (prompt_only ? from : end))
                rows.push_back({r.first, r.count, std::min(r.keep, end - r.first),
                                SessionFile::part_of(r.blob->data(), r.blob->bytes())});
        for (const SessionFile::StreamRows& r : tail_rows) rows.push_back(r);
        if (written_marks) written_marks->reserve(parts.size());
        SessionFile::WStat st;
        std::vector<int32_t> prefix;
        if (prompt_only) prefix.assign(s.seq.begin(), s.seq.begin() + end);
        const bool ok = SessionFile::write_stream(dir, name, std::min(s.prompt, end), e_.state_bytes(), e_.row_bytes(),
                                                  prompt_only ? prefix : s.seq,
                                                  parts, rows, &st, emit, {}, 0, nullptr, max_file_bytes,
                                                  o_.session_identity);
        file_bytes = st.bytes;
        published = st.published;
        if (ok) {
            if (!staged.empty()) s.marks = std::move(staged);
            if (fresh) s.rows.push_back({std::move(fresh), from, end - from, end - from});
        }
        if (o_.log) {
            std::fprintf(o_.log, "strata-poly: session saved %s: %lld tokens, %zu marks, %zu bytes to %s\n",
                         ok ? "done" : st.dir_flush_unsupported ? "done without the folder's flush" : "refused",
                         (long long) end, parts.size(), st.bytes, name.c_str());
            if (!ok) std::fprintf(o_.log, "strata-poly: session save failure: %s\n",
                                  st.fail ? st.fail : "file creation or header write failed");
            try {
                const Held h = held(cur_);
                std::fprintf(o_.log, "strata-poly: conversation cache: parked=%zu bytes=%zu evictions=%zu\n",
                             h.count, h.bytes, evictions_);
            } catch (const std::bad_alloc&) {
                // Optional statistics must never turn a published SAVE into an unpublished failure.
            }
        }
        if (ok && written_marks) for (const auto& part : parts) written_marks->push_back(part.first);
        if (flaw) *flaw = st.fail;
        return ok ? SOut::saved : st.no_room ? SOut::storage : SOut::io;
    }

    /// RESTORE's short-circuit, the Qwen engine's already-held peek (conversation_file.cpp's
    /// session_file_held) in this host's words: when the live conversation IS the file's conversation at
    /// the file's depth - the file's ids are the head of the live ids and the engine sits at the live
    /// conversation's last token - the mount below would read gigabytes to rebuild what this process
    /// already holds, and drop the staging whose rewarming the next prefill pays for.  The peek reads the
    /// file's head only (ids, shapes, parent: a few hundred KB against the whole file).  Any doubt - a
    /// deeper file, a file of a row chain (a parent), shapes that moved since, no live conversation, an
    /// unreadable head - answers false, and the caller mounts exactly as it always did; a refusal is never
    /// this method's verdict.  A file corrupt below its ids still says held: skipping a mount the live
    /// conversation makes pointless cannot damage it, and the next real read refuses the corruption.
    /// `tokens` and `bytes` name what the mount's own RESTORED line names: the file's tokens, its size.
    bool holds_file(const std::filesystem::path& path, int64_t& tokens, size_t& bytes) const {
        const Slot& live = slots_[cur_];
        if (!disk_identity_ready() || !live.held || live.seq.empty()) return false;   // no engine state to answer with
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        std::optional<SessionFile::Head> head;
        try {
            head = SessionFile::read_identity(path, live.seq.size());
        } catch (const std::bad_alloc&) {
            return false;   // the real RESTORE reports the memory refusal
        }
        if (!head || !head->parent.empty()) return false;   // a chain file holds only part of a conversation
        if (head->sb != e_.state_bytes() || head->rb != e_.row_bytes() ||
            head->identity != o_.session_identity) return false;
        const int64_t n = (int64_t) head->seq.size();
        if (n == 0 || n > (int64_t) live.seq.size()) return false;   // the file runs deeper: read it
        if (std::memcmp(head->seq.data(), live.seq.data(), (size_t) n * sizeof(int32_t)) != 0) return false;
        tokens = n;
        bytes = head->bytes;
        return true;
    }

    /// RESTORE <path>: stage a replacement for the live slot, never for the parked ones.
    /// No refusal before device writes consumes any existing state. A fault after the first
    /// device write is fatal: claiming the old KV was intact would silently corrupt the next GEN.
    SLoad sideload(const std::filesystem::path& path, int64_t floor_mib, std::string& err, int64_t& tokens,
                   size_t& file_bytes, bool& touched, AutoRestore* query = nullptr) {
        err.clear();
        tokens = 0;
        file_bytes = 0;
        touched = false;
        try {
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            if (ec) {
                if (ec != std::errc::no_such_file_or_directory) {
                    err = "cannot read session file size";
                    return SLoad::io;
                }
                err = "not found";
                return SLoad::missing;
            }
            file_bytes = (size_t) size;
            return mount(path, floor_mib, err, tokens, file_bytes, touched, query);
        } catch (const std::bad_alloc&) {
            if (touched) throw;
            // Keep the memory discriminator used by the server to retain a valid auto-save.
            err = "not enough RAM to read it: allocation failed before changing device state";
            return SLoad::no_ram;
        }
    }

    /// The bytes the engine holds that the SAVE of the whole session takes: the seq, the rows it did not save
    /// yet, and one state more than the checkpoints' count (a save takes the state of the conversation's end).
    int64_t save_depth(bool prompt_only = false) const {
        return prompt_only ? slots_[cur_].auto_end : len(slots_[cur_]);
    }

    bool full_end_mode() const { return slots_[cur_].full_end_mode; }

    size_t save_bytes(bool prompt_only = false) const {
        const Slot& s = slots_[cur_];
        const int64_t depth = save_depth(prompt_only);
        const auto marks = std::count_if(s.marks.begin(), s.marks.end(), [&](const auto& m) {
            return m.pos == depth || (m.pos < depth && std::binary_search(anchors_.begin(), anchors_.end(), m.pos));
        });
        return (size_t) depth * 4 + (size_t) (prompt_only ? depth : std::max<int64_t>(0, depth - saved(s))) * e_.row_bytes() +
               (prompt_only ? marks : s.marks.size() + 1) * e_.state_bytes() + 128;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations of Qwen3.6 held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB of Qwen3.6's), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.
    void release() const {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks) m.state->release();
            for (const Rows& r : slots_[i].rows) r.blob->release();
        }
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const { return held(slots_.size()).count; }
    size_t parked_bytes() const { return held(slots_.size()).bytes; }
    size_t evictions() const { return evictions_; }

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };

    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0; a parked conversation has all of its rows
        uint64_t stamp = 0;
        int64_t auto_end = 0;           // actual checkpoint; remains the same when parking cuts seq/prompt to it
        bool full_end_mode = false;     // publishes the live generated end rather than a prompt cut
        bool held = false;              ///< the engine sits at this conversation's last token
        std::string disk;               // the session file that holds the blobs; empty: they are here
        std::vector<int64_t> disk_marks;  // where that file's checkpoints are, while its blobs are in it
        uint64_t missed = 0;             // GEN that could not read this parking file
        uint64_t disk_rows_end = 0;     // where the rows in the files reach
    };
    struct DiskRead {
        struct Piece {
            std::filesystem::path path;
            SessionFile::Restore in;
            uint64_t from = 0, to = 0;
        };
        std::vector<Piece> chain;
        std::vector<uint8_t> decoder, rows;
        std::vector<Checkpoint> marks;
        bool replace_live = false;  // compact active prefix to install only after branch/cut
        BlobPtr loan;   // target needed only for load_state(), not retained past resume()
        uint64_t backed = 0;
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    // Requested buffers, not file size or an estimate of process RSS. The index and decoder
    // stay allocated throughout the load. The old live state stays allocated too: credit retiring
    // bytes only against long-lived growth and only for storage this slot owns alone.
    struct RestoreBudget {
        uint64_t resident = 0, retiring = 0, temporary = 0, peak = 0, growth = 0;
        uint64_t marks = 0, rows = 0, row_buffer = 0;

        static bool add(uint64_t& total, uint64_t bytes) {
            if (bytes > SIZE_MAX - total) return false;
            total += bytes;
            return true;
        }

        bool measure(const SessionFile::Restore& in, bool keep_rows, const Slot& old) {
            resident = (uint64_t) in.end * sizeof(int32_t);
            for (size_t i = 0; i < in.marks; ++i) {
                if (!add(marks, in.records[i].bytes) || !add(resident, sizeof(Checkpoint) + sizeof(Blob)))
                    return false;
            }
            for (size_t i = 0; i < in.rows; ++i) {
                if (keep_rows) {
                    if (!add(rows, in.row(i).bytes) || !add(resident, sizeof(Rows) + sizeof(Blob))) return false;
                } else {
                    row_buffer = std::max(row_buffer, in.row(i).bytes);
                }
            }
            if (!add(resident, marks) || !add(resident, rows) || !add(temporary, in.index_bytes()) ||
                !add(temporary, in.scratch) || !add(temporary, row_buffer) ||
                !add(peak, resident) || !add(peak, temporary)) return false;

            retiring = old.seq.size() * sizeof(int32_t) + old.marks.size() * sizeof(Checkpoint) +
                       old.rows.size() * sizeof(Rows);
            const auto credit = [&](const BlobPtr& b) {
                if (b && b.use_count() == 1) retiring += sizeof(Blob) + b->heap_bytes();
            };
            for (const auto& m : old.marks) credit(m.state);
            for (const auto& r : old.rows) credit(r.blob);
            growth = resident > retiring ? resident - retiring : 0;
            return true;
        }
    };

    bool disk_identity_ready() const {
        return (!o_.session_identity_required || (!o_.session_identity.empty() &&
                  o_.session_identity.size() <= SessionFile::kIdentityMax)) &&
               (!o_.session_sources_current || o_.session_sources_current());
    }

    SLoad mount(const std::filesystem::path& path, int64_t floor_mib, std::string& err, int64_t& tokens,
                size_t& file_bytes, bool& touched, AutoRestore* query) {
        SessionFile::Restore in;
        const auto invalid = [&]() {
            if (!in.file || in.head.file_bytes < 0 || std::ferror(in.file.get())) {
                err = "I/O failure reading the session file";
                return SLoad::io;
            }
            err = "unreadable: invalid or incomplete stand-alone session";
            return SLoad::unreadable;
        };
        if (!disk_identity_ready()) {
            err = "the loaded MiMo input revision is unavailable or has changed; reload the model";
            return SLoad::foreign;
        }
        if (!in.open(path, o_.restore_max_tokens)) return invalid();
        file_bytes = (size_t) in.head.file_bytes;
        if (in.head.identity != o_.session_identity) {
            err = "session belongs to a different or unidentified model/draft state ABI";
            return SLoad::foreign;
        }
        if (in.head.sb != e_.state_bytes() || in.head.rb != e_.row_bytes()) {
            err = "the model or its shapes have changed since the file was written";
            return SLoad::unreadable;
        }
        // Sample before allocating even the record index; count it once in the physical peak.
        std::optional<uint64_t> available;
        if (o_.restore_available) available = o_.restore_available();
        if (o_.restore_available && (!available || *available < in.index_bytes())) {
            err = "not enough RAM to read it: index=" + std::to_string(in.index_bytes()) +
                  " bytes, available=" + (available ? std::to_string(*available) : "unknown");
            return SLoad::no_ram;
        }
        bool keep_rows = o_.session_dir.empty();
        RestoreBudget b;
        if (!in.index() || !b.measure(in, keep_rows, cur())) return invalid();
        Slot candidate;
        if (query) {
            // A better live state needs only the candidate index and IDs,
            // not enough free RAM for a mount that will never happen.
            const uint64_t identity = in.index_bytes() + uint64_t(in.end) * sizeof(int32_t);
            if (identity < in.index_bytes() || identity > SIZE_MAX ||
                (available ? identity > *available : o_.admit && !o_.admit((size_t) identity))) {
                err = "not enough RAM to compare the session: index and IDs=" + std::to_string(identity) +
                      " bytes, available=" + (available ? std::to_string(*available) : "unmetered");
                return SLoad::no_ram;
            }
            if (!in.ids(candidate.seq)) return invalid();
            // Compare actual indexed checkpoints, never the length or hash in
            // the Python hint. A parked file can still fail materialization:
            // leave it in the GEN picker, not as a veto on the only usable copy.
            const auto* desired = query->anchors.size() <= 4 ? &query->anchors : nullptr;
            const auto n = (int64_t) query->ids.size();
            const int64_t same = common(cur().seq, query->ids);
            query->live = slot_reach(cur(), same, n, cur().held, desired, false);
            query->candidate = reach(common(candidate.seq, query->ids), n, in.end, desired, in.marks,
                                     [&](size_t j) { return in.records[j].pos; });
            if (query->live >= query->candidate) return SLoad::keep_live;
            // A RAM park from prompt-end mode has its actual E and all rows.
            // If GEN can enter it directly, loading a duplicate auto file now
            // would evict the unrelated live chat before GEN has a chance to park it.
            // A disk registration is only a hint, not a proven resident state.
            for (size_t i = 0; i < slots_.size(); ++i) {
                const auto& s = slots_[i];
                if (i == cur_ || !s.full_end_mode || !s.disk.empty() || s.marks.empty()) continue;
                const int64_t depth = slot_reach(s, common(s.seq, query->ids), n, false, desired, false);
                if (depth >= query->candidate) {
                    query->live = depth;
                    return SLoad::keep_live;
                }
            }
            // A disk registration alone proves nothing. Before a duplicate auto
            // file displaces another full-mode chat, probe the native candidate
            // just as GEN would (IDs, selected states, bounded rows and budget).
            // Leave all slots/device KV untouched if no GEN follows or the probe fails.
            const uint64_t ceiling = available ? *available - identity : UINT64_MAX;
            const auto backed_wins = [&](size_t i, int64_t common_ids) {
                const auto& s = slots_[i];
                if (s.disk.empty()) return false;
                const int64_t backed = slot_reach(s, common_ids, n, i == cur_ && s.held, desired, true);
                if (backed < query->candidate) return false;
                DiskRead probe;
                try {
                    if (materialize(i, backed, n - 1, probe, false, query, ceiling)) {
                        query->live = backed;
                        return true;
                    }
                } catch (const std::bad_alloc&) {
                    // This optional check is not a refusal of the standalone file.
                }
                return false;
            };
            if (backed_wins(cur_, same)) return SLoad::keep_live;
            if (cur().full_end_mode) for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && !slots_[i].disk.empty() &&
                    backed_wins(i, common(slots_[i].seq, query->ids))) return SLoad::keep_live;
        }
        const uint64_t floor = floor_mib <= 0 ? 0 : (uint64_t) floor_mib > (UINT64_MAX >> 20)
                                                       ? UINT64_MAX : (uint64_t) floor_mib << 20;
        // A stand-alone SAVE describes one active state, not a collection of
        // parked conversations. Restore it whole even after --prompt-cache
        // changed: the file does not label any checkpoint as expendable. The
        // token/record counts are context-bounded; repeated mounts replace
        // this slot and do not leave their predecessors in the cache.
        const char* refusal = nullptr;
        if (available) {
            const uint64_t surplus = *available > floor ? *available - floor : 0;
            if (keep_rows && (b.peak > *available || b.growth > surplus)) {
                // A second host copy of the active device rows is optional even
                // with RAM parking. Rebudget the same chunks used by disk mode.
                keep_rows = false;
                b = {};
                if (!b.measure(in, false, cur())) return invalid();
            }
            if (b.peak > *available) refusal = "physical peak";
        } else if (o_.admit && !o_.admit((size_t) b.peak)) {
            refusal = "host policy";  // compatibility for embedders without a telemetry callback
        }
        const std::string detail = "bytes: resident=" + std::to_string(b.resident) +
            " marks=" + std::to_string(b.marks) + " rows=" + std::to_string(b.rows) +
            " retiring=" + std::to_string(b.retiring) + " growth=" + std::to_string(b.growth) +
            " temporary=" + std::to_string(b.temporary) + " row_buffer=" + std::to_string(b.row_buffer) +
            " decoder=" + std::to_string(in.scratch) + " index=" + std::to_string(in.index_bytes()) +
            " peak=" + std::to_string(b.peak) +
            " available=" + (available ? std::to_string(*available) : "unmetered") +
            " growth_floor=" + std::to_string(floor) + " file=" + std::to_string(file_bytes) +
            " states=" + std::to_string(in.marks) +
            " row_mode=" + (keep_rows ? "retained" : "streamed");
        if (o_.log) std::fprintf(o_.log, "strata-poly: RESTORE %s: %s\n", refusal ? refusal : "admitted", detail.c_str());
        if (refusal) {
            err = std::string("not enough RAM to read it: ") + refusal + " (" + detail + ")";
            return SLoad::no_ram;
        }

        // All host allocations and validation of packed runs precede device writes. Do not copy
        // a packed record into memory alongside its unpacked state. Partial rows still need the
        // original count for layer strides, not merely the number of rows used by this branch.
        if (!query && !in.ids(candidate.seq)) return invalid();
        candidate.prompt = std::min(in.head.prompt, in.end);
        candidate.marks.reserve(in.marks);
        std::vector<uint8_t> decoder(in.scratch), buffer((size_t) b.row_buffer);
        const auto capture = [&](const SessionFile::Restore::Entry& r) -> BlobPtr {
            auto out = blob((size_t) r.bytes);
            if (!out) throw std::bad_alloc();
            return in.decode(r, out->data(), decoder) ? out : nullptr;
        };
        for (size_t i = 0; i < in.marks; ++i) {
            const auto& m = in.records[i];
            auto state = capture(m);
            if (!state) return invalid();
            candidate.marks.push_back({m.pos, std::move(state)});
        }
        if (keep_rows) {
            try {
                candidate.rows.reserve(in.rows);
                for (size_t i = 0; i < in.rows; ++i) {
                    const auto& r = in.row(i);
                    auto data = capture(r);
                    if (!data) return invalid();
                    candidate.rows.push_back({std::move(data), r.pos, r.count, std::min(r.keep, in.end - r.pos)});
                }
            } catch (const std::bad_alloc&) {
                // Allocation can fail even after admission. Drop every partial
                // copy before allocating the smaller, already covered row peak.
                candidate.rows = std::vector<Rows>{};
                keep_rows = false;
                b = {};
                if (!b.measure(in, false, cur())) return invalid();
                buffer.resize((size_t) b.row_buffer);
                if (o_.log)
                    std::fprintf(o_.log, "strata-poly: RESTORE row allocation fell back to streaming: "
                                         "resident=%llu temporary=%llu row_buffer=%llu peak=%llu\n",
                                 (unsigned long long) b.resident, (unsigned long long) b.temporary,
                                 (unsigned long long) b.row_buffer, (unsigned long long) b.peak);
            }
        }
        if (!keep_rows && in.head.version != SessionFile::kVersion)
            for (size_t i = 0; i < in.rows; ++i)
                if (!in.decode(in.row(i), nullptr, decoder)) return invalid();
        if (!in.same_revision() || !disk_identity_ready()) return invalid();
        for (size_t i = 0; i < in.rows; ++i) {
            const auto& r = in.row(i);
            if (!keep_rows && !in.decode(r, buffer.data(), decoder)) return invalid();
            const uint8_t* src = keep_rows ? candidate.rows[i].blob->data() : buffer.data();
            if (!touched) {
                // A real auto mount is a chat switch too. GEN cannot park the outgoing
                // prompt-end chat once reset() replaces its rows. Wait until the candidate
                // is fully staged and its first write is ready; never park on a rejected
                // candidate or on an explicit RESTORE. Use normal park admission/quotas.
                if (query && cur().full_end_mode && !cur().seq.empty()) {
                    const bool announce = o_.restore_wait && o_.park_slots > 0 &&
                        (o_.park_mib > 0 || !o_.session_dir.empty()) && !cur().marks.empty() &&
                        cur().marks.back().pos >= o_.park_min;
                    if (announce) {
                        // The live rows and marks bound this capture even for a delta park.
                        // A tiny incoming file is not a bound on a multi-GiB outgoing write.
                        const auto depth = uint64_t(cur().marks.back().pos);
                        const uint64_t bytes = depth * (e_.row_bytes() + sizeof(int32_t)) +
                                               uint64_t(cur().marks.size()) * e_.state_bytes();
                        o_.restore_wait("park", bytes);
                    }
                    if (park(slots_.size())) cur_ = take(cur_);
                    if (announce) o_.restore_wait("read", file_bytes);
                }
                touched = true;
                e_.reset();
            }
            e_.load_rows(src, r.pos, r.count, r.pos, std::min(r.keep, in.end - r.pos));
        }
        if (!in.same_revision() || !disk_identity_ready()) return invalid();
        e_.load_state(candidate.marks.back().state->data(), in.end);
        candidate.held = true;
        candidate.stamp = ++clock_;
        cur() = std::move(candidate);
        semantic_ = false;
        frozen_.clear();
        anchors_.clear();
        due_.clear();
        after_.clear();
        tokens = in.end;
        if (o_.log)
            std::fprintf(o_.log, "strata-poly: session restored %lld tokens of %zu bytes, %zu marks, the engine at "
                         "%lld%s\n", (long long) tokens, file_bytes, in.marks, (long long) in.end,
                         (uint64_t) tokens == in.head.n_seq ? "" : " (cut at last row-covered state)");
        return SLoad::ok;
    }

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t saved(const Slot& s) { return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep; }

    // A kept prefix of a layer-major record still has the original physical
    // stride. Serialize only whole records before the cut, then recapture in
    // compact device chunks, never by slicing bytes out of a host record.
    static int64_t untrimmed_rows(const Slot& s, int64_t end) {
        int64_t from = 0;
        for (const Rows& r : s.rows) {
            if (r.keep != r.count || r.count > end - r.first) break;
            from = r.first + r.count;
        }
        return from;
    }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    // One reach policy for both GEN and pre-GEN auto comparison. A missing
    // requested point behind the resume position must be recreated. The very
    // last token still runs to produce logits, even for an exact match.
    template<class Position>
    static int64_t reach(int64_t same, int64_t n, int64_t held_end,
                         const std::vector<int64_t>* anchors, size_t count, Position pos) {
        const auto through = [&](int64_t limit) {
            int64_t at = 0;
            for (size_t j = 0; j < count; ++j) {
                const int64_t p = pos(j);
                if (p <= limit) at = std::max(at, p);
            }
            return at;
        };
        const int64_t at = same > 0 && same == held_end && n > same
                               ? same : through(std::min(same, n - 1));
        if (anchors) {
            for (const int64_t p : *anchors) {
                if (p >= at) break;
                const auto before = through(p);
                if (before != p) return before;
            }
        }
        return at;
    }

    static int64_t slot_reach(const Slot& s, int64_t same, int64_t n, bool held,
                              const std::vector<int64_t>* anchors, bool disk) {
        return reach(same, n, held ? len(s) : 0, anchors, s.marks.size() + (disk ? s.disk_marks.size() : 0),
                     [&](size_t j) {
                         return j < s.marks.size() ? s.marks[j].pos : s.disk_marks[j - s.marks.size()];
                     });
    }

    static BlobPtr checkpoint(const std::vector<Checkpoint>& marks, int64_t at) {
        for (const Checkpoint& m : marks)
            if (m.pos == at) return m.state;
        return nullptr;   // resume() only goes to positions reach() found
    }

    // A blob of `bytes`, or null: the host did not have them (or a test's lever asked this one to fail).
    BlobPtr blob(size_t bytes) {
        if (o_.fail_blob_at > 0 && ++blobs_ == o_.fail_blob_at) return nullptr;
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at, const std::vector<int64_t>* retain) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b});
        trim_marks(s, retain);
        return b;
    }

    void trim_marks(Slot& s, const std::vector<int64_t>* retain = nullptr) {
        while (s.marks.size() > (size_t) o_.checkpoints) {
            if (retain && !retain->empty() && !semantic_ && o_.checkpoints > 0) {
                // A one-shot extended the old prompt. Its old prompt-end can give way
                // to the new end before any exact, already resident R/F/L snapshot.
                // Never ask reach() or inside() to manufacture an optional hint.
                const auto end = s.marks.end() - 1;
                const auto stale = std::find_if(s.marks.begin(), end, [&](const Checkpoint& k) {
                    return std::find(retain->begin(), retain->end(), k.pos) == retain->end();
                });
                if (stale != end) { s.marks.erase(stale); continue; }
            }
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
    }

    bool protected_mark(int64_t p) const {
        return std::binary_search(anchors_.begin(), anchors_.end(), p) ||
               std::find(frozen_.begin(), frozen_.end(), p) != frozen_.end();
    }

    // Legacy eviction prefers to drop the interior mark with the closest
    // neighbours. In full-end mode an existing eligible F takes precedence.
    size_t drop_of(const std::vector<int64_t>& pos) const {
        if (!frozen_.empty() && pos.size() >= 2) {
            // Reserve the just-computed checkpoint, then evict the obsolete
            // prefill/save ends before dropping an actually resident F.
            for (size_t j = 0; j + 1 < pos.size(); ++j)
                if (!protected_mark(pos[j])) return j;
        }
        return drop_of(pos, semantic_, anchors_);
    }

    static size_t drop_of(const std::vector<int64_t>& pos, bool semantic, const std::vector<int64_t>& anchors) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if (semantic && std::binary_search(anchors.begin(), anchors.end(), pos[k])) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        // At an exact fit (e.g. three anchors plus the new prompt end in
        // four slots), the previous end is less important than an anchor.
        if (gap == INT64_MAX && semantic && pos.size() >= 2 &&
            !std::binary_search(anchors.begin(), anchors.end(), pos[pos.size() - 2]))
            return pos.size() - 2;
        return drop;
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        if (at < s.auto_end) s.auto_end = 0;
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
        // The conversation stops here: the rows past it are not its own, and the file it adds to is used up
        // to here as well.
        if (s.disk_rows_end > (uint64_t) at) s.disk_rows_end = (uint64_t) at;
        while (!s.disk_marks.empty() && s.disk_marks.back() > at) s.disk_marks.pop_back();
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot.
    Held held(size_t with, const std::vector<bool>& skip = {}, size_t incoming = SIZE_MAX,
              int64_t row_before = INT64_MAX, int64_t mark_through = INT64_MAX) const {
        Held h;
        std::vector<const Blob*> seen;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty() || (i == cur_ && i != with) || i == incoming || (!skip.empty() && skip[i])) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks)
                if (i != cur_ || m.pos <= mark_through) seen.push_back(m.state.get());
            for (const Rows& r : s.rows)
                if (i != cur_ || r.first < row_before) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        for (const Blob* b : seen) h.bytes += b->bytes();
        return h;
    }

    // Plan the LRU rotation without discarding any slot. A refusal of the
    // optional park must not consume the very entries it could not replace.
    bool park_ram(size_t keep, int64_t from, int64_t end) {
        const size_t extra = from < end ? (size_t) (end - from) * e_.row_bytes() : 0;
        const size_t budget = (size_t) o_.park_mib << 20;
        if (extra > budget) return false;
        std::vector<bool> victims(slots_.size());
        // The slot entering the engine is not parked after this swap. Omit
        // it from both limits, not from the simultaneous physical cost. Any
        // shared blobs still held by another parked slot count once there.
        for (;;) {
            // The outgoing milestone slot retains only these existing blobs. In particular a
            // layer-major record containing generated rows may be replaced by a compact prefix.
            // Any other slot still owning the old record is charged its full physical bytes.
            const Held h = held(cur_, victims, keep, cur().auto_end ? from : INT64_MAX,
                                cur().auto_end ? end : INT64_MAX);
            if (h.bytes <= budget - extra && h.count <= (size_t) o_.park_slots) break;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && i != keep && !victims[i] && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) return false;
            victims[out] = true;
        }

        // Even with all rows already captured, this would turn an active
        // working set into a separate cache entry. For a required rotation
        // only private outgoing heap storage offsets lasting growth. The
        // incoming copy must physically fit before those slots go away.
        if (o_.admit && !o_.admit(extra)) {
            if (!extra || !o_.restore_available) return false;
            const auto room = o_.restore_available();
            if (!room || *room < extra || *room < o_.restore_floor_bytes) return false;
            size_t growth = extra;
            const auto credit = [&](const BlobPtr& b) {
                if (b && b.use_count() == 1) growth -= std::min(growth, b->heap_bytes());
            };
            for (size_t i = 0; i < slots_.size(); ++i) if (victims[i]) {
                for (const auto& m : slots_[i].marks) credit(m.state);
                for (const auto& r : slots_[i].rows) credit(r.blob);
            }
            if (cur().auto_end) {
                for (const auto& m : cur().marks) if (m.pos > end) credit(m.state);
                for (const auto& r : cur().rows) if (r.first >= from) credit(r.blob);
            }
            if (growth == extra || !o_.admit(growth)) return false;
        }
        if (from < end) {
            const BlobPtr b = blob(extra);
            if (!b) return false;
            e_.save_rows(from, end - from, b->data());
            // Only commit after admission and successful allocation/capture. When records are
            // removed their vector already has room for the replacement (no failing append).
            while (cur().auto_end && !cur().rows.empty() && cur().rows.back().first >= from)
                cur().rows.pop_back();
            cur().rows.push_back({b, from, end - from, end - from});
        }
        cut(cur(), end);
        for (size_t i = 0; i < slots_.size(); ++i) if (victims[i]) {
            slots_[i] = Slot{};
            ++evictions_;
        }
        return true;
    }

    // After a transient restore the deepest state is indexed only on disk. A
    // cancelled read or a switch before the first new checkpoint must not consume
    // that registration. Never discard newer or RAM-only checkpoints this way.
    static bool borrowed(const Slot& s) {
        return !s.disk.empty() && !s.disk_marks.empty() && (uint64_t) s.disk_marks.back() <= s.disk_rows_end &&
               (s.marks.empty() || s.marks.back().pos < s.disk_marks.back()) &&
               std::all_of(s.marks.begin(), s.marks.end(), [&](const Checkpoint& m) {
                   return std::binary_search(s.disk_marks.begin(), s.disk_marks.end(), m.pos);
               });
    }

    // branch() may already have kept the full conversation. A second,
    // shorter registration could evict the original in a one-slot cache,
    // whether the prefix was borrowed or retained in memory.
    bool registered_elsewhere(const Slot& s, int64_t end) const {
        for (const Slot& other : slots_)
            if (&other != &s && other.disk == s.disk && !other.disk_marks.empty() &&
                other.disk_marks.back() >= end) return true;
        return false;
    }

    bool return_loan() {
        Slot& s = cur();
        const int64_t end = s.disk_marks.back();
        if (registered_elsewhere(s, end)) return false;
        cut(s, end);
        s.marks = std::vector<Checkpoint>{};
        s.rows.clear();
        s.held = false;
        return true;
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  With a session dir the whole conversation goes to a
    // file there instead of the host memory.  False: it cannot be kept.
    bool park(size_t keep, int64_t need = 0, int64_t device_rows = INT64_MAX) {
        // A prompt-end park preserves the outgoing chat, not the incoming KV. The
        // latter may already be staged either by AUTORESTORE or by GEN after an
        // AUTOSKIP for an equal, verified native copy. A refused outgoing capture
        // must not abort either route. Incoming reset/load is outside this guard.
        if (!cur().full_end_mode) return park_impl(keep, need, device_rows);
        try {
            return park_impl(keep, need, device_rows);
        } catch (const std::exception& ex) {
            if (o_.log) std::fprintf(o_.log, "strata-poly: outgoing prompt-end park skipped: %s\n", ex.what());
            return false;
        }
    }

    bool park_impl(size_t keep, int64_t need, int64_t device_rows) {
        audit::Scope audit_phase("park");
        audit::HostSpan audit_span(__FILE__, __LINE__, "session-park-total");
        Slot& s = cur();
        const bool disk = !o_.session_dir.empty();
        if (borrowed(s)) return return_loan();
        const int64_t end = s.marks.empty() ? 0 : s.auto_end ? s.auto_end : s.marks.back().pos;
        if ((o_.park_mib < 1 && !disk) || o_.park_slots < 1 || !end || end < o_.park_min ||
            end < need || !checkpoint(s.marks, end)) return false;
        const Clock::time_point t0 = Clock::now();
        const int64_t backed = std::min(end, saved(s));
        // On an interior branch immediately after entering a RAM slot, only 'need' rows were
        // restored to the device. Its untouched suffix must use the original host backing.
        if (end > device_rows && backed < end) return false;
        int64_t from = s.auto_end && end <= device_rows ? untrimmed_rows(s, end) : backed;
        if (!disk && from < backed) {
            // A sibling may already own the complete strided record. In that case copying
            // would spend more RAM (and could evict that very sibling) rather than save it.
            const size_t compact = held(cur_, {}, keep, from, end).bytes;
            const size_t kept = held(cur_, {}, keep, backed, end).bytes;
            if (kept - compact <= (size_t) (backed - from) * e_.row_bytes()) from = backed;
        }
        if (!disk && !park_ram(keep, from, end)) {
            // A compact copy can fail under physical RAM pressure. Reuse an existing strided
            // prefix if its *full backing* fits the same quota; do not discard a usable slot.
            if (from >= backed || !park_ram(keep, backed, end)) {
                say("skipped", end, t0, slots_.size());
                return false;
            }
        }
        if (disk) {
            // The file takes the whole chain and all the rows, streamed from where they live: the blobs exist
            // and the engine reads its own tail straight to the file, so nothing is copied whole into RAM.
            // When the slot has a file already, the new file holds only what came after that one's rows: it is
            // a delta, and it names the file it adds to.
            const uint64_t held = std::min<uint64_t>(s.disk_rows_end, (uint64_t) end);
            const bool whole = !held;
            const std::string name = store_.next_name();
            const int64_t first_new = whole ? from : std::max<int64_t>(from, (int64_t) held);
            const std::string parent = whole ? std::string() : s.disk;
            std::vector<std::pair<int64_t, SessionFile::SessionPart>> parts;
            parts.reserve(s.marks.size());
            for (const Checkpoint& m : s.marks) {
                if (m.pos > end) break;
                // the checkpoints the slot's file already has are in that file
                if (!whole && m.pos <= first_new &&
                    std::find(s.disk_marks.begin(), s.disk_marks.end(), m.pos) != s.disk_marks.end())
                    continue;
                parts.push_back({m.pos, SessionFile::part_of(m.state->data(), m.state->bytes())});
            }
            std::vector<SessionFile::StreamRows> rows;
            rows.reserve(s.rows.size() + 1);
            if (whole) {   // the rows the host holds are the file's
                for (const Rows& r : s.rows) {
                    if (r.first < (s.auto_end ? from : end))
                        rows.push_back({r.first, r.count, std::min(r.keep, end - r.first),
                                        SessionFile::part_of(r.blob->data(), r.blob->bytes())});
                }
            }
            // save_rows() is opaque and normally layer-major: two independently saved spans cannot be
            // concatenated into one rows record. Give each bounded capture its own count and record, so
            // load_rows() uses exactly the layout save_rows() wrote, also for a partial restore of that record.
            const size_t rb = e_.row_bytes();
            const int64_t chunk = rb ? (int64_t) std::max<size_t>(1, ((size_t) 4 << 20) / rb) : end - from;
            for (int64_t first = first_new; first < end; ) {
                const int64_t count = std::min(chunk, end - first);
                SessionFile::SessionPart tail;
                tail.bytes = (uint64_t) count * rb;
                // A capture is indivisible; splitting it would change the engine's layer strides.
                tail.align = tail.bytes;
                tail.fill = [this, first, count, rb](void* dst, size_t off, size_t n) {
                    if (off != 0 || n != (size_t) count * rb) return false;
                    e_.save_rows(first, count, (uint8_t*) dst);
                    return true;
                };
                rows.push_back({first, count, count, tail});
                first += count;
            }
            SessionFile::WStat st;
            if (!whole && rows.empty() && parts.empty()) {
                if (s.full_end_mode) {
                    // Existing files are immutable; the live registration has
                    // only this GEN's selected marks even if no delta is needed.
                    s.disk_marks.erase(std::remove_if(s.disk_marks.begin(), s.disk_marks.end(),
                        [&](int64_t p) { return !checkpoint(s.marks, p); }), s.disk_marks.end());
                }
                // nothing new: keep only one registration of this backed prefix
                if (registered_elsewhere(s, end)) return false;
                cut(s, end);
                s.marks = std::vector<Checkpoint>{};
                s.rows.clear();
                s.held = false;
                say("parked", end, t0, cur_);
                return true;
            }
            const std::vector<int32_t> prefix(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
            if (write_park(name, keep, std::min(s.prompt, end), prefix, parts, rows, st, parent,
                           (uint64_t) first_new)) {
                cut(s, end);
                s.disk = name;
                // Delta ancestors keep immutable records and rows. The live
                // alternate-mode registration exposes only current marks.
                if (whole || s.full_end_mode) s.disk_marks.clear();
                for (const Checkpoint& m : s.marks) {
                    if (std::find(s.disk_marks.begin(), s.disk_marks.end(), m.pos) == s.disk_marks.end())
                        s.disk_marks.push_back(m.pos);
                }
                s.disk_rows_end = (uint64_t) end;
                std::sort(s.disk_marks.begin(), s.disk_marks.end());
                s.marks = std::vector<Checkpoint>{};
                s.rows.clear();
                if (o_.log)
                    std::fprintf(o_.log, "strata-poly: session file %s: %zu bytes\n", name.c_str(), st.bytes);
                say("parked", end, t0, cur_);
                s.held = false;
                return true;
            }
            if (o_.log) std::fprintf(o_.log, "strata-poly: session file %s could not be written: %s\n",
                                     name.c_str(), st.fail ? st.fail : "file creation or header write failed");
            return false;   // as when the host memory does not fit: the caller forgets the conversation
        }
        say("parked", end, t0, cur_);
        s.held = false;
        return true;
    }

    // An empty slot other than `keep`. Dropping an in-memory slot is not disk eviction.
    size_t take(size_t keep) {
        size_t out = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty()) return i;
            if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
        }
        slots_[out] = Slot{};   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }
    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be. A late I/O error invalidates partially replaced KV; reset
    // before recomputing the prompt and leave its disk registration available for retry.
    bool enter(size_t i, int64_t need, DiskRead& staged) {
        const Clock::time_point t0 = Clock::now();
        int64_t have = 0;
        for (size_t k = 0; k < slots_[i].rows.size() && k < cur().rows.size() &&
                           slots_[i].rows[k].blob == cur().rows[k].blob; ++k) {
            have = slots_[i].rows[k].first + std::min(slots_[i].rows[k].keep, cur().rows[k].keep);
            if (slots_[i].rows[k].keep != cur().rows[k].keep) break;
        }
        const bool parked = !cur().seq.empty() && park(i);
        if (!parked) slots_[cur_] = Slot{};
        e_.reset();
        if (!slots_[i].disk.empty()) {
            if (!load_rows_from_file(staged, need)) {
                if (parked) cur_ = take(cur_);
                slots_[cur_] = Slot{};
                e_.reset();
                return false;
            }
            slots_[i].marks = std::move(staged.marks);
            slots_[i].disk_rows_end = staged.backed;
        } else {
            for (const Rows& r : slots_[i].rows) {
                const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
                if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
            }
        }
        cur_ = i;
        slots_[i].held = true;
        say("restored", need, t0, slots_.size());
        return true;
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.
    bool branch(int64_t at, bool parked, bool staged_prefix, bool entering) {
        const size_t from = cur_;
        // the copy keeps its start's checkpoints and rows: taken before park() clears them, which park()
        // does when the session dir takes them into a file, else the copy would be a sequence nothing
        // comes back to
        std::vector<Checkpoint> marks;
        std::vector<Rows> rows;
        {
            const Slot& a = slots_[from];
            if (!staged_prefix)
                for (const Checkpoint& m : a.marks)
                    if (m.pos <= at) marks.push_back(m);
            for (const Rows& r : a.rows)
                if (r.first < at) rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        }
        if (parked) {
            // The incoming slot is already wholly on disk. Its in-RAM marks are
            // just the selected prefix, not an instruction to truncate the original.
            if (len(cur()) < o_.park_min) return false;
            cur().marks = std::vector<Checkpoint>{};
            cur().held = false;
        } else if (!park(slots_.size(), at, entering ? at : INT64_MAX)) return false;
        const size_t to = take(from);
        const Slot& a = slots_[from];
        Slot b;
        b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(a.prompt, at);
        b.marks = std::move(marks);
        b.rows = std::move(rows);
        // The copy continues the same conversation up to the point of the divergence: its rows are the
        // original's up to there, and the file it adds to holds them.  The rows past the divergence are the
        // original's own, and the copy does not have them.
        b.disk = a.disk;
        b.disk_rows_end = (uint64_t) at;
        for (const int64_t p : a.disk_marks)
            if (p <= at) b.disk_marks.push_back(p);
        slots_[to] = std::move(b);
        cur_ = to;
        return true;
    }

    // The session files earlier runs left in the session dir become parked conversations: their headers are read
    // (the tokens and where the checkpoints sit), the payloads when one of them takes the engine.  A file that
    // another file adds to is a part of that one's chain, not a conversation of its own.  More files than
    // there are empty slots stay unlooked at; they still come back after a restart.
    void scan_disk() {
        std::error_code ec;
        std::filesystem::directory_iterator it(o_.session_dir, ec), end;
        if (ec) return;
        std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> files;
        for (; it != end && !ec; it.increment(ec))
            if (std::filesystem::is_regular_file(it->symlink_status(ec)) && it->path().extension() == ".bin") files.emplace_back(it->last_write_time(ec), it->path());
        if (ec) return;
        // The headers: what each file holds and what it adds to.  A file that another file continues strictly
        // (the child's rows begin where the parent's end) is a part of that one's chain; a file another file
        // only branches from (the child's rows begin earlier) is a conversation of its own as well.
        struct Info {
            std::filesystem::path path;
            std::filesystem::file_time_type when;
            uint64_t rows_last = 0;
            uint64_t branch_at = 0;
            uint32_t version = 0;
            std::string parent;
            std::vector<int64_t> marks;
        };
        std::vector<Info> infos;
        for (const auto& [when, path] : files) {
            const std::optional<SessionFile::Head> h = SessionFile::read_head(path);
            if (!h || h->seq.empty() || h->identity != o_.session_identity) continue;
            infos.push_back({path, when, (uint64_t) h->rows_last, h->branch_at, h->version, h->parent, h->mark_pos});
        }
        std::vector<std::string> continued;   // the files that are a part of another's chain
        for (const Info& child : infos) {
            if (child.parent.empty()) continue;
            for (const Info& parent : infos) {
                if (SessionFile::to_utf8(parent.path.filename()) != child.parent) continue;
                const bool strict = SessionFile::branch_version(child.version)
                                        ? (child.branch_at && child.branch_at == parent.rows_last)
                                        : child.version == SessionFile::kVersionDelta;
                if (strict) continued.push_back(child.parent);
            }
        }
        std::sort(files.begin(), files.end(), std::greater<>());   // the newest first
        for (const auto& [when, path] : files) {
            size_t at = slots_.size();
            for (size_t i = 1; i < slots_.size(); ++i)   // the current slot stays empty: the engine holds nothing
                if (slots_[i].seq.empty()) {
                    at = i;
                    break;
                }
            if (at == slots_.size()) break;
            const std::string name = SessionFile::to_utf8(path.filename());
            if (std::find(continued.begin(), continued.end(), name) != continued.end()) continue;   // a chain's part
            const std::optional<SessionFile::Head> h = SessionFile::read_head(path);
            if (!h || h->seq.empty() || h->identity != o_.session_identity) continue;
            if (h->sb != e_.state_bytes() || h->rb != e_.row_bytes()) continue;
            Slot& s = slots_[at];
            s.seq = h->seq;
            s.prompt = h->prompt;
            s.disk = name;
            s.disk_marks = h->mark_pos;
            // A legacy stand-alone file may have a checkpoint beyond its
            // last stored row. Do not let it hide a usable earlier checkpoint.
            if (h->parent.empty()) {
                s.disk_marks.erase(std::remove_if(s.disk_marks.begin(), s.disk_marks.end(),
                        [&](int64_t p) { return p > h->rows_last; }), s.disk_marks.end());
            }
            // A strict continuation hides its parent as a separate slot, not the
            // semantic checkpoints of that parent. Include the inherited prefix.
            auto parent = h->parent;
            uint64_t ceiling = SessionFile::branch_version(h->version) ? h->branch_at : s.seq.size();
            for (size_t n = 0; !parent.empty() && n < infos.size(); ++n) {
                const auto it = std::find_if(infos.begin(), infos.end(), [&](const Info& info) {
                    return SessionFile::to_utf8(info.path.filename()) == parent;
                });
                if (it == infos.end()) break;
                for (const int64_t p : it->marks)
                    if (p > 0 && (uint64_t) p <= ceiling) s.disk_marks.push_back(p);
                if (SessionFile::branch_version(it->version)) ceiling = std::min(ceiling, it->branch_at);
                parent = it->parent;
            }
            std::sort(s.disk_marks.begin(), s.disk_marks.end());
            s.disk_marks.erase(std::unique(s.disk_marks.begin(), s.disk_marks.end()), s.disk_marks.end());
            s.stamp = (uint64_t) when.time_since_epoch().count();
        }
    }

    // Stage a GEN fallback without modifying a slot on failure. A live conversation
    // may still name an older file; its newer checkpoints always take precedence.
    bool materialize(size_t i, int64_t need, int64_t prompt_end, DiskRead& staged, bool prompt_end_policy,
                     const AutoRestore* probe = nullptr, uint64_t ceiling = UINT64_MAX) {
        // AUTORESTORE precedes the next GEN: do not inherit the previous
        // request's semantic policy, and leave the live slot unchanged.
        const auto& anchors = probe ? probe->anchors : anchors_;
        const bool semantic = probe ? !anchors.empty() && anchors.size() <= 4 : semantic_;
        Slot& s = slots_[i];
        const bool live = i == cur_;
        const auto needs_state = [&](int64_t p) {
            return p == need ? !(live && s.held && need == len(s))
                             : semantic && p < need && std::binary_search(anchors.begin(), anchors.end(), p);
        };
        if (live && std::none_of(s.disk_marks.begin(), s.disk_marks.end(), [&](int64_t p) {
                return needs_state(p) && !checkpoint(s.marks, p);
            })) return true;

        audit::Scope audit_phase("restore");
        audit::HostSpan audit_span(__FILE__, __LINE__, "session-restore-total");
        std::vector<std::filesystem::path> chain;
        if (!disk_identity_ready() || !SessionFile::chain_of(o_.session_dir / SessionFile::from_utf8(s.disk), chain)) return false;
        if ((uint64_t) need > o_.restore_max_tokens) return false;
        auto room = o_.restore_available ? o_.restore_available() : std::optional<uint64_t>(UINT64_MAX);
        if (!room) return false;
        // The fresh telemetry may already reflect the index and IDs still
        // owned by mount(). Bound it as well; do not subtract them twice.
        *room = std::min(*room, ceiling);
        uint64_t temporary = chain.size() * sizeof(typename DiskRead::Piece);
        if (temporary > *room) return false;
        staged.chain.reserve(chain.size());
        uint64_t through = 0;
        size_t scratch = 0, row_buffer = 0;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            auto& part = staged.chain.emplace_back();
            part.path = *it;
            auto& in = part.in;
            // Ancestors may have been written with a larger context. The device
            // sees only the selected prefix; indexing never allocates a token list.
            if (!in.open(*it, INT64_MAX, true) ||
                !RestoreBudget::add(temporary, in.index_bytes()) || temporary > *room ||
                in.head.sb != e_.state_bytes() || in.head.rb != e_.row_bytes() ||
                in.head.identity != o_.session_identity) return false;
            part.from = SessionFile::branch_version(in.head.version) ? in.head.branch_at : through;
            if (part.from > through || !in.index(part.from, true)) return false;
            through = in.through;
            // Do not exhaust the Windows CRT file table on a long delta chain.
            if (chain.size() > 64) in.file.reset();
        }

        // A later branch may cut even an earlier ancestor: intersect *all* child
        // bounds before reading any state, not just the immediate child's bound.
        uint64_t bound = std::min<uint64_t>(through, s.seq.size());
        if (live) bound = std::min(bound, s.disk_rows_end);
        if (!live && bound < (uint64_t) need) return false;
        const uint64_t backed = bound;
        for (auto it = staged.chain.rbegin(); it != staged.chain.rend(); ++it) {
            it->to = bound;
            bound = std::min(bound, it->from);
        }
        if (bound) return false;
        // Select before allocating a state: a long chain can hold hundreds of
        // historical marks. Keep the requested anchors and the resume point first,
        // then at most the configured number of recent states. All other marks
        // stay indexed on disk for an earlier branch or a different semantic set.
        std::vector<int64_t> wanted;
        const size_t limit = std::min(s.disk_marks.size(), std::max<size_t>(o_.checkpoints, semantic ? anchors.size() + 1 : 1));
        wanted.reserve(limit);
        for (const int64_t p : s.disk_marks)
            if (needs_state(p) && !checkpoint(s.marks, p)) wanted.push_back(p);
        const size_t required = wanted.size();
        size_t optional_scratch = 0;
        if (!live && !probe) {
            for (const int64_t p : frozen_) {
                if (wanted.size() >= (size_t) o_.checkpoints) break;
                if (p <= need && !needs_state(p) && std::binary_search(s.disk_marks.begin(), s.disk_marks.end(), p))
                    wanted.push_back(p);
            }
            // Full mode only retains nominated, previously observed points. Warming arbitrary
            // older states would make GEN spend I/O on records full_prompt_was immediately drops.
            if (!prompt_end_policy) {
                for (auto k = s.disk_marks.rbegin(); k != s.disk_marks.rend() && wanted.size() < (size_t) o_.checkpoints; ++k)
                    if (*k <= need && !needs_state(*k) && std::find(wanted.begin(), wanted.end(), *k) == wanted.end())
                        wanted.push_back(*k);
            }
        }
        for (const auto& part : staged.chain) {
            const auto& in = part.in;
            if (part.to < part.from) continue;
            const auto window = [&](const auto& r, size_t& bytes) {
                if (in.head.version != SessionFile::kVersion)
                    bytes = std::max(bytes, (size_t) std::min<uint64_t>(1u << 20, r.packed));
            };
            for (size_t j = 0; j < in.marks; ++j) {
                const auto& m = in.records[j];
                if ((uint64_t) m.pos <= part.to && std::find(wanted.begin(), wanted.end(), m.pos) != wanted.end())
                    window(m, needs_state(m.pos) ? scratch : optional_scratch);
            }
            for (size_t j = 0; !live && j < in.rows; ++j) {
                const auto& r = in.row(j);
                if (r.pos >= need || (uint64_t) r.pos >= part.to) break;
                window(r, scratch);
                row_buffer = std::max(row_buffer, (size_t) r.bytes);
            }
        }
        std::vector<int64_t> prefix;
        if (live) prefix.reserve(s.marks.size() + required);
        if (!RestoreBudget::add(temporary, scratch) || !RestoreBudget::add(temporary, row_buffer) ||
            !RestoreBudget::add(temporary, wanted.capacity() * sizeof(int64_t)) ||
            !RestoreBudget::add(temporary, prefix.capacity() * sizeof(int64_t))) return false;
        const uint64_t state = e_.state_bytes() + sizeof(Blob);
        const uint64_t unit = state + sizeof(Checkpoint);
        const uint64_t floor = o_.restore_floor_bytes;
        const uint64_t above = *room > floor ? *room - floor : 0;
        const auto survives = [&](const Checkpoint& m) {
            return std::binary_search(prefix.begin(), prefix.end(), m.pos);
        };
        // A position in the old index alone is not proof: a later branch
        // may have replaced that suffix. Check the newly opened chain inside
        // its cut bounds. matches() below checks token identity before commit.
        const auto backed_mark = [&](int64_t p) {
            if (!std::binary_search(s.disk_marks.begin(), s.disk_marks.end(), p)) return false;
            for (const auto& part : staged.chain) {
                if (part.to < part.from || (uint64_t) p > part.to) continue;
                for (size_t j = 0; j < part.in.marks; ++j)
                    if (part.in.records[j].pos == p) return true;
            }
            return false;
        };
        // Plan the actual retained set before allocating. A loan changes both
        // the trim and the peak, so try it with a fresh plan, not with credit
        // for checkpoints that only the non-loan plan would have displaced.
        const bool fetch_target = std::find(wanted.begin(), wanted.end(), need) != wanted.end();
        const bool can_borrow = need != prompt_end && !(live && !s.marks.empty() && s.marks.back().pos < need) &&
                                !std::binary_search(anchors.begin(), anchors.end(), need) &&
                                (fetch_target || (checkpoint(s.marks, need) && backed_mark(need)));
        size_t kept = 0;
        uint64_t retiring = 0, fixed = 0, cap = 0;
        const auto plan = [&](bool borrow) {
            const size_t incoming = required - (size_t) (borrow && fetch_target);
            kept = s.marks.size();
            retiring = 0;
            fixed = temporary;
            prefix.clear();
            if (live) {
                for (const auto& m : s.marks)
                    if (m.pos < need || (!borrow && m.pos == need)) prefix.push_back(m.pos);
                for (const auto p : wanted)
                    if (!borrow || p != need) prefix.push_back(p);
                std::sort(prefix.begin(), prefix.end());
                while (o_.checkpoints > 0 && prefix.size() > (size_t) o_.checkpoints) {
                    const auto drop = prefix.begin() + (std::ptrdiff_t) drop_of(prefix, semantic, anchors);
                    if (needs_state(*drop)) break;
                    prefix.erase(drop);
                }
            }

            // Only private heap bytes offset lasting growth. Even retiring
            // states stay live at the physical peak, through park/cut.
            const auto retire = [&](const Checkpoint& m) {
                if (live) --kept;
                retiring += sizeof(Checkpoint);
                if (m.state && m.state.use_count() == 1) retiring += sizeof(Blob) + m.state->heap_bytes();
            };
            for (const auto& m : cur().marks)
                if (!live || !survives(m)) retire(m);

            const auto fits = [&] {
                fixed = temporary;
                if (!RestoreBudget::add(fixed, kept * sizeof(Checkpoint)) ||
                    (borrow && fetch_target && !RestoreBudget::add(fixed, state)) || fixed > *room) return false;
                const uint64_t lasting = retiring > UINT64_MAX - above ? UINT64_MAX : retiring + above;
                // GEN would create the requested anchors and prompt end even
                // on a cold prefill. Do not lose that reuse below the floor.
                // Additional warm states still require headroom; borrow a
                // one-use target rather than making it a new warm copy.
                // --prompt-cache 0 has no normal trim pass. Even there the
                // exemption is limited to this request's anchors plus target.
                const bool warm = (can_borrow && !borrow) ||
                                  (o_.checkpoints == 0 && kept + incoming > 1 + (semantic ? anchors.size() : 0));
                const uint64_t active = warm ? 0 : incoming;
                cap = std::min({(*room - fixed) / unit, std::max(active, lasting / unit),
                                o_.checkpoints > 0 ? (uint64_t) o_.checkpoints : UINT64_MAX});
                return incoming <= cap && (o_.checkpoints <= 0 || kept + incoming <= (size_t) o_.checkpoints);
            };
            if (fits()) return true;
            // The floor can be tighter than --prompt-cache. Give priority to
            // required states over redundant warm copies, never over a unique
            // checkpoint. The disk index is unchanged.
            if (!live) return false;
            for (const auto& m : s.marks) {
                if (m.pos >= need || needs_state(m.pos) || !survives(m) || !backed_mark(m.pos)) continue;
                prefix.erase(std::lower_bound(prefix.begin(), prefix.end(), m.pos));
                retire(m);
                if (fits()) return true;
            }
            return false;
        };
        const bool loan = !plan(false);
        if (loan && (!can_borrow || !plan(true))) {
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: skipped parked prefix=%lld (context=%llu): "
                             "required=%zu states, bytes each=%llu temporary=%llu available=%llu "
                             "retiring=%llu growth_floor=%llu prompt_cache=%d\n",
                             (long long) need, (unsigned long long) o_.restore_max_tokens, required,
                             (unsigned long long) unit, (unsigned long long) fixed,
                             (unsigned long long) *room, (unsigned long long) retiring,
                             (unsigned long long) floor, o_.checkpoints);
            return false;
        }
        wanted.resize(loan ? required : std::min<uint64_t>(wanted.size(), cap));
        // A poorly compressed optional state can require a bigger decoder
        // than all required records. It must not veto an otherwise fitting GEN.
        if (wanted.size() > required && optional_scratch > scratch) {
            const size_t extra = optional_scratch - scratch;
            const uint64_t fit = extra > *room - fixed ? 0 : (*room - fixed - extra) / unit;
            if (fit > required) {
                wanted.resize(std::min<uint64_t>(wanted.size(), fit));
                scratch = optional_scratch;
            } else wanted.resize(required);
        }
        std::vector<Checkpoint> marks;
        const size_t entries = kept + wanted.size() - (size_t) (loan && fetch_target);
        marks.reserve(entries);
        if (loan && !fetch_target) staged.loan = checkpoint(s.marks, need);
        for (const auto& m : s.marks)
            if (!live || survives(m)) marks.push_back(m);
        // The chain is oldest first, so an optional warm copy could otherwise
        // consume the last allocation before the required prompt end. Reserve
        // the required prefix (including any loan) and row buffer first.
        staged.decoder.resize(scratch);
        staged.rows.resize(row_buffer);
        for (size_t j = 0; j < required; ++j) {
            const auto b = blob(e_.state_bytes());
            if (!b) return false;
            if (loan && wanted[j] == need) staged.loan = b;
            else marks.push_back({wanted[j], b});
        }
        std::sort(wanted.begin(), wanted.end());
        for (auto& part : staged.chain) {
            auto& in = part.in;
            if (part.to < part.from) continue;
            if (in.file ? !in.same_revision() : !in.reopen_same(part.path)) return false;
            if (!in.matches(s.seq, std::min((size_t) need, (size_t) part.to))) return false;
            for (size_t j = 0; j < in.marks; ++j) {
                const auto& m = in.records[j];
                if ((uint64_t) m.pos > part.to) continue;
                const auto pending = std::lower_bound(wanted.begin(), wanted.end(), m.pos);
                if (pending == wanted.end() || *pending != m.pos) continue;
                BlobPtr b;
                if (needs_state(m.pos)) {
                    b = loan && m.pos == need ? staged.loan : checkpoint(marks, m.pos);
                    if (!b) return false;
                } else {
                    try { b = blob((size_t) m.bytes); }
                    catch (const std::bad_alloc&) {}  // the warm copy alone is optional
                }
                // A full-mode F is a hint, never a reason to reject an independently
                // verified E and its rows. Never expose a partially decoded state.
                // Keep searching if another chain member has the same optional point.
                if (!in.decode(m, b ? b->data() : nullptr, staged.decoder)) {
                    if (prompt_end_policy && !needs_state(m.pos)) continue;
                    return false;
                }
                if (!needs_state(m.pos) && b) marks.push_back({m.pos, b});
                wanted.erase(pending);
            }
            if (!live) {
                for (size_t j = 0; j < in.rows; ++j) {
                    const auto& r = in.row(j);
                    if (r.pos >= need || (uint64_t) r.pos >= part.to) break;
                    if (in.head.version != SessionFile::kVersion && !in.decode(r, nullptr, staged.decoder))
                        return false;
                }
            }
            if (!in.same_revision()) return false;
            if (chain.size() > 64) in.file.reset();
        }
        const auto by_pos = [](const Checkpoint& a, const Checkpoint& b) { return a.pos < b.pos; };
        std::sort(marks.begin(), marks.end(), by_pos);
        if ((prompt_end_policy ? std::any_of(wanted.begin(), wanted.end(), needs_state) : !wanted.empty())
                || (loan && !staged.loan)) return false;
        staged.replace_live = live && kept < s.marks.size();
        if (!probe && live && !staged.replace_live) s.marks = std::move(marks);
        else staged.marks = std::move(marks);
        staged.backed = backed;
        return true;
    }

    bool load_rows_from_file(DiskRead& staged, int64_t need) {
        audit::Scope audit_phase("restore");
        audit::HostSpan audit_span(__FILE__, __LINE__, "session-restore-total");
        for (auto& part : staged.chain) {
            auto& in = part.in;
            const int64_t end = std::min<int64_t>(need, (int64_t) part.to);
            if ((int64_t) part.from >= end) continue;
            if (in.file ? !in.same_revision() : !in.reopen_same(part.path)) return false;
            for (size_t j = 0; j < in.rows; ++j) {
                const auto& r = in.row(j);
                if (r.pos >= end) break;
                if (!in.decode(r, staged.rows.data(), staged.decoder)) return false;
                e_.load_rows(staged.rows.data(), r.pos, r.count, r.pos, std::min(r.keep, end - r.pos));
            }
            if (!in.same_revision()) return false;
            in.file.reset();
        }
        return disk_identity_ready();
    }

    uint64_t disk_budget() const {
        constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
        return o_.session_max_mib <= 0 || (uint64_t) o_.session_max_mib > (max >> 20)
                   ? max : (uint64_t) o_.session_max_mib << 20;
    }

    void disk_note(const char* note) const {
        if (o_.log) std::fprintf(o_.log, "strata-poly: %s\n", note);
    }

    bool write_park(const std::string& name, size_t keep, int64_t prompt, const std::vector<int32_t>& seq,
                    const std::vector<std::pair<int64_t, SessionFile::SessionPart>>& parts,
                    const std::vector<SessionFile::StreamRows>& rows, SessionFile::WStat& st,
                    const std::string& parent, uint64_t first_new) {
        auto skip = [&](const char* reason) { st.fail = reason; return false; };
        if (!disk_identity_ready()) return skip("the loaded MiMo input revision is unavailable or has changed");
        if (!store_.lock(o_.session_dir)) return skip("the session directory is locked or not writable");
        SessionStore::Catalog catalog;
        if (!catalog.scan(o_.session_dir, e_.state_bytes(), e_.row_bytes(), o_.session_identity))
            return skip("the session directory could not be fully measured");
        catalog.protect(cur().disk);
        if (keep < slots_.size()) catalog.protect(slots_[keep].disk);
        const uint64_t budget = disk_budget();
        auto plan = budget != std::numeric_limits<uint64_t>::max() ? catalog.plan() : std::vector<std::string>{};
        uint64_t locked = catalog.bytes;
        for (const auto& n : plan) locked -= catalog.files.at(n).bytes;
        if (locked >= budget) {
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: parking budget %llu bytes; %llu bytes cannot be evicted safely "
                             "(%llu legacy or unmanaged bytes)\n", (unsigned long long) budget,
                             (unsigned long long) locked, (unsigned long long) catalog.legacy);
            return skip("protected or unmanaged session files leave no parking room");
        }
        std::error_code ec;
        const auto free = std::filesystem::space(o_.session_dir, ec).available;
        // Space queries are filesystem allocation units; leave an additional allocation margin while building
        // the temporary, and check the actual remaining space after flush, before evicting any existing file.
        const uint64_t reserve = o_.session_min_free_bytes;
        constexpr uint64_t margin = 1u << 20;
        if (ec || free <= reserve || free - reserve <= margin)
            return skip("insufficient free disk to stage the park above the disk reserve");
        if (!parent.empty() && catalog.files.find(SessionStore::Catalog::key(parent)) == catalog.files.end())
            return skip("the parent session file disappeared");

        std::vector<std::string> victims;
        const char* refused = nullptr;
        const auto admit = [&](uint64_t staged) {
            const auto remaining = std::filesystem::space(o_.session_dir, ec).available;
            if (ec || remaining < reserve) {
                refused = "staging the park would cross the disk reserve";
                return false;
            }
            // Select and validate exactly the files needed before the first unlink. If a candidate has a
            // damaged body, pin it and re-plan, allowing a different cache branch to make room.
            for (;;) {
                uint64_t projected = catalog.bytes;
                bool retry = false;
                victims.clear();
                for (const auto& n : plan) {
                    if (projected <= budget - staged) break;
                    auto& f = catalog.files.at(n);
                    if (!f.verified) {
                        if (!SessionFile::read_head(f.path)) {
                            f.removable = false;
                            retry = true;
                            break;
                        }
                        f.verified = true;
                    }
                    projected -= f.bytes;
                    victims.push_back(n);
                }
                if (!retry) {
                    if (projected > budget - staged) {
                        refused = "not enough verified cache files can be safely evicted";
                        return false;
                    }
                    break;
                }
                plan = catalog.plan();
            }
            return true;
        };
        const SessionFile::ParkWrite policy{std::min(budget - locked, free - reserve - margin), admit,
                                             o_.fail_session_publish};
        const bool ok = SessionFile::write_stream(o_.session_dir, name, prompt, e_.state_bytes(), e_.row_bytes(),
                                                  seq, parts, rows, &st, {}, parent, first_new, &policy,
                                                  UINT64_MAX, o_.session_identity);
        if (refused) st.fail = refused;
        // Only a completely staged and published park can replace the cache. If publication succeeded but
        // the directory flush failed, preserve both old and new; the next park will remeasure and retry.
        if (!ok) {
            if (st.published)
                disk_note("park published but its directory could not be flushed; cleanup deferred to next park");
            return st.published;
        }
        size_t retired = 0;
        for (const auto& n : victims) {
            const auto& file = catalog.files.at(n);
            if (retired + 1 == o_.fail_session_remove || !std::filesystem::remove(file.path, ec) || ec) {
                // No old data was lost: it is still possible to undo this transaction. Once any old leaf
                // has been removed the new park is the surviving copy; never roll it back at that point.
                if (!retired && std::filesystem::remove(o_.session_dir / name, ec) && !ec) {
                    st.published = false;
                    st.bytes = 0;
                    return skip("an old cache file could not be removed; the new park was rolled back");
                }
                if (o_.log)
                    std::fprintf(o_.log, "strata-poly: parking cleanup stopped after %zu removals; "
                                 "new park kept, %llu old + %zu new bytes (budget %llu); retry on next park\n",
                                 retired, (unsigned long long) catalog.bytes, st.bytes, (unsigned long long) budget);
                break;
            }
            ++retired;
            catalog.bytes -= file.bytes;
            for (size_t i = 0; i < slots_.size(); ++i)
                if (SessionStore::Catalog::key(slots_[i].disk) == n) {
                    slots_[i] = Slot{};
                    ++evictions_;
                }
        }
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with) const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     h.count, h.bytes, evictions_);
    }

    E& e_;
    CacheOptions o_;
    std::vector<Slot> slots_;   // the current conversation and the parked ones
    size_t cur_ = 0;
    uint64_t clock_ = 0;
    size_t evictions_ = 0;
    SessionStore store_;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    std::vector<int64_t> frozen_;  // optional, existing snapshots; never a reach constraint
    std::vector<int64_t> anchors_;  // semantic assistant boundaries in the prompt being read
    bool semantic_ = false;         // this request supplied the supported semantic points
    int blobs_ = 0;                 // the blobs ever asked for, for a test's fail_blob_at lever
};

}  // namespace strata::poly
