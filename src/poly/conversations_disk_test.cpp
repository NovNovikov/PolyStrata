// src/poly/conversations_disk_test.cpp - the session files: a parked conversation leaves the host memory, comes
// back across an engine restart (a new Conversations over a fresh engine), and its state is bit for bit what a
// prompt reread from the first token would give.
//
//   g++ -std=c++20 src/poly/conversations_disk_test.cpp -o conversations_disk_test && ./conversations_disk_test
#include "conversations.hpp"
#include "session_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

using strata::poly::CacheOptions;
using strata::poly::Conversations;

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

int files_in(const std::filesystem::path& dir) {
    int files = 0;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec))
        if (de.path().extension() == ".bin") ++files;
    return files;
}

uint64_t mix(uint64_t h, int32_t t) { return (h ^ (uint64_t) (uint32_t) t) * 0x9E3779B97F4A7C15ull + 0x7F4A7C15ull; }

// The same engine conversations_test.cpp checks with: the recurrent state is a hash of the tokens read, and every
// token leaves two rows.
struct Fake {
    static constexpr int64_t ctx = 1 << 19;
    uint64_t h = 1;
    int64_t at = 0;
    size_t state = 8;
    bool sparse_state = false;
    std::vector<uint64_t> a = std::vector<uint64_t>(ctx), b = std::vector<uint64_t>(ctx);

    void reset() { h = 1, at = 0; }
    void eval(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n; ++i, ++at) {
            a[(size_t) at] = h = mix(h, t[i]);
            b[(size_t) at] = (uint64_t) t[i];
        }
    }
    size_t state_bytes() const { return state; }
    // The state is filled, as a real engine's is: bytes that are not the hash are the state's own, and they
    // are what the file carries.  Left as they were, the file would hold zeros and the disk cap would not
    // see the states at all.
    void save_state(uint8_t* dst) const {
        std::memcpy(dst, &h, 8);
        if (sparse_state) { std::memset(dst + 8, 0, state - 8); return; }
        for (size_t i = 8; i < state; ++i) dst[i] = (uint8_t) (h >> ((i % 7) * 8) ^ (i * 31));
    }
    void load_state(const uint8_t* src, int64_t pos) { std::memcpy(&h, src, 8), at = pos; }
    size_t row_bytes() const { return 16; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
        std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        std::memcpy(&a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        std::memcpy(&b[(size_t) first], src + count * 8 + (first - from) * 8, (size_t) n * 8);
    }

    bool holds(const std::vector<int32_t>& ids) const {
        uint64_t x = 1;
        for (size_t i = 0; i < ids.size(); ++i)
            if (a[i] != (x = mix(x, ids[i])) || b[i] != (uint64_t) ids[i]) return false;
        return at == (int64_t) ids.size() && h == x;
    }
};

std::vector<int32_t> text(int seed, int n) {
    std::vector<int32_t> v((size_t) n);
    std::mt19937 r((unsigned) seed);
    for (int32_t& t : v) t = (int32_t) (r() % 50000);
    return v;
}

// Reads `ids` into the engine from where resume() took it up, the way the server drives the reads.
void go_on(Fake& e, Conversations<Fake>& kept, const std::vector<int32_t>& ids, int64_t from) {
    // The engine now takes semantic boundaries from the caller; o.every is a legacy no-op.
    std::vector<int64_t> boundaries;
    for (int64_t p = 100; p < (int64_t) ids.size(); p += 100) boundaries.push_back(p);
    kept.checkpoints_at(std::move(boundaries));
    for (int64_t i = from; i < (int64_t) ids.size();) {
        const bool last = i == (int64_t) ids.size() - 1;
        const int64_t m = last ? 1 : std::min(kept.until_checkpoint(i, 100), (int64_t) ids.size() - i);
        kept.before(i, last);
        e.eval(ids.data() + i, m);
        kept.read(ids.data() + i, m);
        i += m;
    }
}

// One read can cross several checkpoints, as the server's text-only prefill does.
void go_on_batch(Fake& e, Conversations<Fake>& kept, const std::vector<int32_t>& ids, int64_t from) {
    std::vector<int64_t> boundaries;
    const int64_t interval = ids.size() > 65536 ? 16384 : 100;
    for (int64_t p = interval; p < (int64_t) ids.size(); p += interval) boundaries.push_back(p);
    kept.checkpoints_at(std::move(boundaries));
    std::vector<std::pair<int64_t, uint8_t*>> due;
    const int64_t n = (int64_t) ids.size();
    for (int64_t i = from; i < n;) {
        const bool last = i == n - 1;
        const int64_t m = last ? 1 : std::min<int64_t>(65536, n - 1 - i);
        kept.before(i, last);
        kept.inside(i, m, due);
        int64_t done = 0;
        for (const auto& d : due) {
            e.eval(ids.data() + i + done, d.first - done);
            done = d.first;
            if (d.second) e.save_state(d.second);
        }
        e.eval(ids.data() + i + done, m - done);
        kept.read(ids.data() + i, m);
        i += m;
    }
    kept.prompt_was(n);
}

CacheOptions options(const std::filesystem::path& dir, int64_t park_min = 64) {
    CacheOptions o;
    o.checkpoints = 2;
    o.every = 100;
    o.park_slots = 4;
    o.park_min = park_min;
    o.session_dir = dir;
    o.session_max_mib = 64;
    return o;
}

uint64_t disk_bytes(const std::filesystem::path& dir) {
    uint64_t bytes = 0;
    for (const auto& f : std::filesystem::directory_iterator(dir))
        if (f.is_regular_file()) bytes += f.file_size();
    return bytes;
}

uint64_t make_session(const std::filesystem::path& dir, const std::string& name, const std::vector<int32_t>& ids,
                      size_t state, const std::string& parent = {}, size_t from = 0) {
    using File = strata::poly::SessionFile;
    Fake e;
    e.state = state;
    e.eval(ids.data(), (int64_t) ids.size());
    std::vector<uint8_t> mark(state), rows((ids.size() - from) * e.row_bytes());
    e.save_state(mark.data());
    e.save_rows(from, ids.size() - from, rows.data());
    const int64_t n = (int64_t) ids.size(), begin = (int64_t) from;
    File::WStat st;
    check(File::write_stream(dir, name, n, state, e.row_bytes(), ids, {{n, File::part_of(mark.data(), mark.size())}},
                             {{begin, n - begin, n - begin, File::part_of(rows.data(), rows.size())}},
                             &st, {}, parent, from), "fixture session writes and publishes");
    return st.bytes;
}

}  // namespace

int main() {
    // Each run owns one unique directory; do not remove another run's files from the shared temp directory.
    const std::chrono::steady_clock::rep tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("poly-sessions-" + std::to_string(tick));
    std::filesystem::create_directories(dir);

    const std::vector<int32_t> base = text(11, 300);

    // A conversation is parked to a file: the file is there, and no host memory stays with it.
    {
        Fake e;
        CacheOptions o1 = options(dir);
        o1.log = stderr;
        Conversations<Fake> kept(e, o1);
        std::vector<int32_t> ids = base;
        const int64_t from = kept.resume(ids);
        go_on(e, kept, ids, from);
        kept.prompt_was((int64_t) ids.size());
        const std::vector<int32_t> other = text(12, 100);
        kept.resume(other);   // disjoint: the first conversation parks
        go_on(e, kept, other, 0);
        check(files_in(dir) == 1, "the parked conversation left one session file");
        check(kept.parked_bytes() == 0, "a conversation parked to a file holds no host memory");
    }

    // An engine restart: the file comes back as a parked conversation, and the engine holds exactly what its last
    // checkpoint covers.
    {
        Fake e;
        Conversations<Fake> kept(e, options(dir));
        const std::vector<int32_t> ids = base;
        const int64_t from = kept.resume(ids);
        check(from > 0 && from < (int64_t) ids.size(), "the file's conversation is come back to before its last token");
        const std::vector<int32_t> seen(ids.begin(), ids.begin() + (std::ptrdiff_t) from);
        check(e.holds(seen), "the engine holds exactly the tokens the file's checkpoint covers");
    }

    // Going on from there, the result is bit for bit what a full reread would give.
    {
        Fake e;
        Conversations<Fake> kept(e, options(dir));
        std::vector<int32_t> ids = base;
        const int64_t from = kept.resume(ids);
        check(from > 0, "the restarted conversation goes on from the file's state");
        go_on(e, kept, ids, from);
        check(e.holds(ids), "the prompt read on from the file holds bit for bit the reread's result");
    }

    // A fork before the file's deepest checkpoint: the file holds the whole chain, so an earlier checkpoint is
    // come back to too.
    {
        Fake e;
        Conversations<Fake> kept(e, options(dir));
        std::vector<int32_t> ids(base.begin(), base.begin() + 250);
        const auto tail = text(31, 150);
        ids.insert(ids.end(), tail.begin(), tail.end());
        const int64_t from = kept.resume(ids);
        check(from == 200 || from == 100, "the fork lands on one of the file's earlier checkpoints");
        go_on(e, kept, ids, from);
        check(e.holds(ids), "the branch read on from the file's checkpoint is bit for bit the reread's result");
    }

    // A follow-up that starts like the current conversation but diverges before its end: the conversation parks to
    // a file and goes on in a copy, which keeps its own checkpoints (the file-parked slot holds none of them), so
    // the engine has a state to come back to.  What the copy read on gives is bit for bit a reread's result.
    {
        const std::filesystem::path own = dir / ("poly-sessions-frk-" + std::to_string(tick));
        std::filesystem::create_directories(own);
        Fake e;
        CacheOptions o1 = options(own);
        o1.checkpoints = 8;   // an early checkpoint survives, as --prompt-cache 6 keeps one in a real run
        Conversations<Fake> kept(e, o1);
        std::vector<int32_t> ids = base;
        int64_t from = kept.resume(ids);
        check(from == 0, "the first read starts from the first token");
        go_on(e, kept, ids, from);
        kept.prompt_was((int64_t) ids.size());
        const std::vector<int32_t> said = text(55, 20);   // the answer, as the server reads it
        kept.turn_at(-1);
        for (size_t k = 0; k < said.size(); ++k) {
            const bool last = k + 1 == said.size();
            kept.before(300 + (int64_t) k, last);
            e.eval(&said[k], 1);
            kept.read(&said[k], 1);
        }
        std::vector<int32_t> mine = ids;
        mine.insert(mine.end(), said.begin(), said.end());   // the client's next request holds the whole chat
        mine[250] = (int32_t) 49999;   // the re-render differs inside the prompt, so the copy is a branch
        const auto tail = text(56, 15);
        mine.insert(mine.end(), tail.begin(), tail.end());
        from = kept.resume(mine);
        check(files_in(own) == 1, "the branched-away conversation left one session file");
        check(from == 200, "the copy goes on from its last checkpoint, not the diverged tail");
        go_on(e, kept, mine, from);
        check(e.holds(mine), "the copy read on from its own checkpoint is bit for bit the reread's result");
        std::filesystem::remove_all(own);
    }

    // A conversation that is parked, comes back, grows and is parked again: the second file is a delta that
    // names the first, and the chain of them restores the whole conversation.
    {
        const std::filesystem::path own = dir / "delta";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 4;
        const std::vector<int32_t> first = text(81, 5000);
        Fake e;
        Conversations<Fake> kept(e, o);
        go_on(e, kept, first, kept.resume(first));
        const std::vector<int32_t> other = text(82, 300);
        go_on(e, kept, other, kept.resume(other));   // the first one is parked to a file
        check(files_in(own) == 1, "the conversation left one session file");
        std::vector<int32_t> grown = first;
        const std::vector<int32_t> more = text(83, 100);
        grown.insert(grown.end(), more.begin(), more.end());
        go_on(e, kept, grown, kept.resume(grown));   // it comes back and grows
        check(e.holds(grown), "the restored conversation is bit for bit the reread's result");
        go_on(e, kept, other, kept.resume(other));   // and is parked again
        size_t files = 0, deltas = 0;
        for (const auto& p : std::filesystem::directory_iterator(own)) {
            if (p.path().extension() != ".bin") continue;
            ++files;
            const auto h = strata::poly::SessionFile::read_head(p.path());
            if (h && !h->parent.empty()) ++deltas;
        }
        check(files >= 2, "the chain holds the file and the delta");
        check(deltas == 1, "the second park wrote a delta that names the file it adds to");
        go_on(e, kept, grown, kept.resume(grown));   // the whole conversation comes back through the chain
        check(e.holds(grown), "the chain restores the whole conversation");
        std::filesystem::remove_all(own);
    }

    // A branch: the conversation goes another way from a checkpoint.  The branch's file names the file it
    // continues and says where it diverges, and the chain brings the branch back.
    {
        const std::filesystem::path own = dir / "branch";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 4;
        const std::vector<int32_t> original = text(91, 5000);
        Fake e;
        Conversations<Fake> kept(e, o);
        go_on(e, kept, original, kept.resume(original));
        kept.prompt_was(300);   // the client sent the first 300 tokens
        const std::vector<int32_t> other = text(92, 300);
        go_on(e, kept, other, kept.resume(other));   // the original is parked to a file
        check(files_in(own) == 1, "the original left one session file");
        // The branch: the same beginning, but the re-render differs inside the prompt, at a checkpoint the
        // cache kept (the engine keeps a few, and a point it dropped cannot be come back to).
        std::vector<int32_t> fork(original.begin(), original.begin() + 4900);
        fork[4800] = 49999;
        const std::vector<int32_t> tail = text(93, 120);
        fork.insert(fork.end(), tail.begin(), tail.end());
        const int64_t split = kept.resume(fork);
        check(split > 0 && split < 4900, "the branch goes on from a checkpoint of the original");
        go_on(e, kept, fork, split);
        check(e.holds(fork), "the branch read on from the checkpoint is bit for bit the reread's result");
        go_on(e, kept, other, kept.resume(other));   // the branch is parked
        size_t files = 0, deltas = 0;
        uint64_t branch_at = 0;
        for (const auto& p : std::filesystem::directory_iterator(own)) {
            if (p.path().extension() != ".bin") continue;
            ++files;
            const auto h = strata::poly::SessionFile::read_head(p.path());
            if (h && !h->parent.empty()) {
                ++deltas;
                branch_at = h->branch_at;
            }
        }
        check(files == 3, "the branch left a file of its own beside the other two");
        check(deltas == 1, "the branch's file names the file it continues");
        check(branch_at > 0 && branch_at <= 4900, "the branch's file says where it diverged");
        go_on(e, kept, fork, kept.resume(fork));   // the branch comes back through the chain
        check(e.holds(fork), "the chain restores the branch, not the conversation it came from");
        std::filesystem::remove_all(own);
    }

    // More than the writer's 4 MiB staging buffer. save_rows() is layer-major (all hashes, then all tokens),
    // so concatenating separately saved chunks is NOT the bytes of one save_rows() over the whole span.
    {
        const std::filesystem::path own = dir / "large";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 6;
        o.every = 16384;
        const std::vector<int32_t> original = text(71, 300013);
        const std::vector<int32_t> ping = text(72, 101);
        std::vector<int32_t> fork(original.begin(), original.begin() + 180000);
        const auto tail = text(73, 500);
        fork.insert(fork.end(), tail.begin(), tail.end());
        {
            Fake e;
            Conversations<Fake> kept(e, o);
            go_on_batch(e, kept, original, kept.resume(original));
            check(e.holds(original), "the large original is a clean full read");
            go_on_batch(e, kept, ping, kept.resume(ping));
            const int64_t from = kept.resume(original);
            check(from == (int64_t) original.size() - 1, "a large parked prompt resumes at its last checkpoint");
            check(e.holds(std::vector<int32_t>(original.begin(), original.begin() + from)),
                  "all rows of a multi-chunk park restore in their original layer order");
            go_on_batch(e, kept, original, from);
            check(e.holds(original), "a hot engine reuses the large disk session exactly");

            // Branch while the original is active, then return to it through a different parked conversation.
            const int64_t split = kept.resume(fork);
            check(split > 0 && split < 180000, "the large fork restores an interior checkpoint");
            go_on_batch(e, kept, fork, split);
            check(e.holds(fork), "the large branch has the rows and state of a full reread");
            go_on_batch(e, kept, ping, kept.resume(ping));
            go_on_batch(e, kept, original, kept.resume(original));
            check(e.holds(original), "returning from the branch preserves the original's rows");

            // A restart also loads each opaque rows record using its own count, including a partial last record.
            go_on_batch(e, kept, ping, kept.resume(ping));
        }
        const std::filesystem::path store = own / "save";
        size_t bytes = 0;
        {
            Fake cold;
            Conversations<Fake> restarted(cold, o);
            go_on_batch(cold, restarted, fork, restarted.resume(fork));
            check(cold.holds(fork), "a restarted engine forks from the large file exactly");
            go_on_batch(cold, restarted, original, restarted.resume(original));
            check(cold.holds(original), "a restarted engine restores the original after the fork");

            bool published = false;
            check(restarted.snapshot(store, "large.bin", {}, bytes, published) == Conversations<Fake>::SOut::saved,
                  "SAVE writes the materialized multi-record session");
        }
        Fake loaded;
        Conversations<Fake> restored(loaded, o);
        std::string err;
        int64_t tokens = 0;
        bool touched = false;
        check(restored.sideload(store / "large.bin", 0, err, tokens, bytes, touched) ==
                  Conversations<Fake>::SLoad::ok && loaded.holds(original),
              "RESTORE mounts every record of the large saved session exactly");
        // Old files do not say whether their opaque rows were captured as one block or wrongly concatenated.
        std::filesystem::copy_file(store / "large.bin", own / "legacy.bin");
        {
            std::fstream legacy(own / "legacy.bin", std::ios::in | std::ios::out | std::ios::binary);
            const uint32_t version = 1;
            legacy.seekp(4);
            legacy.write((const char*) &version, sizeof version);
        }
        check(restored.sideload(own / "legacy.bin", 0, err, tokens, bytes, touched) ==
                  Conversations<Fake>::SLoad::unreadable && !touched && loaded.holds(original),
              "a legacy file is refused before touching the live engine");
        check(!strata::poly::SessionFile::read_head(own / "legacy.bin"),
              "the startup scan does not admit legacy session files");
        go_on_batch(loaded, restored, fork, restored.resume(fork));
        check(loaded.holds(fork), "an interior fork after RESTORE also matches a full reread");
        std::filesystem::remove_all(own);
    }

    // Another engine (a different state size): the file is not this engine's any more, and the conversation is
    // reread instead.
    {
        Fake e;
        e.state = 16;
        Conversations<Fake> kept(e, options(dir));
        const std::vector<int32_t> other = text(41, 100);
        const int64_t from = kept.resume(other);
        check(from == 0, "a file of another engine is not come back to");
        check(files_in(dir) == 1, "an incompatible engine must not delete another model's valid session");
    }

    // Three requested semantic anchors plus at most two service states survive a moving anchor and SAVE.
    {
        const auto own = dir / "semantic";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 6;
        Fake e;
        Conversations<Fake> kept(e, o);
        auto prompt = text(77, 1000);
        // take_pictures() represents visual rows by negative IDs derived from the image embeddings.
        prompt[600] = -101;
        prompt[601] = -102;
        const auto read = [&](const std::vector<int32_t>& ids, const std::vector<int64_t>& anchors) {
            const int64_t from = kept.resume(ids, &anchors);
            std::vector<std::pair<int64_t, uint8_t*>> due;
            for (int64_t i = from; i < (int64_t) ids.size();) {
                const bool last = i + 1 == (int64_t) ids.size();
                const int64_t n = last ? 1 : std::min<int64_t>(137, (int64_t) ids.size() - i - 1);
                kept.before(i, last);
                kept.inside(i, n, due);
                int64_t done = 0;
                for (const auto& d : due) {
                    e.eval(ids.data() + i + done, d.first - done);
                    done = d.first;
                    if (d.second) e.save_state(d.second);
                }
                e.eval(ids.data() + i + done, n - done);
                kept.read(ids.data() + i, n);
                i += n;
            }
            kept.prompt_was((int64_t) ids.size());
            check(e.holds(ids), "semantic reread leaves the correct state");
            return from;
        };
        const std::vector<int64_t> first = {100, 400, 700};
        check(read(prompt, first) == 0, "semantic first request starts empty");
        size_t bytes = 0;
        bool published = false;
        std::vector<int64_t> positions;
        check(kept.snapshot(own, "first.bin", {}, bytes, published, nullptr, &positions) ==
                  Conversations<Fake>::SOut::saved,
              "semantic first session saves");
        check(positions == std::vector<int64_t>({100, 400, 700, 999, 1000}),
              "file records three semantic points and two service points");
        const auto first_head = strata::poly::SessionFile::read_head(own / "first.bin");
        check(first_head && first_head->mark_pos == positions, "reported positions match saved file");

        const auto more = text(78, 200);
        prompt.insert(prompt.end(), more.begin(), more.end());
        const std::vector<int64_t> moved = {100, 500, 900};
        check(read(prompt, moved) == 400, "a missing historical anchor replays from an existing checkpoint");
        check(kept.snapshot(own, "moved.bin", {}, bytes, published, nullptr, &positions) ==
                  Conversations<Fake>::SOut::saved,
              "semantic continued session saves");
        check(positions == std::vector<int64_t>({100, 500, 900, 1199, 1200}),
              "continued file replaces old points and has at most five");
        const auto moved_head = strata::poly::SessionFile::read_head(own / "moved.bin");
        check(moved_head && moved_head->mark_pos == positions, "continued file contains exactly reported points");
        Fake cold;
        Conversations<Fake> restored(cold, options(dir));
        std::string err;
        int64_t tokens = 0;
        size_t rbytes = 0;
        bool touched = false;
        check(restored.sideload(own / "moved.bin", 0, err, tokens, rbytes, touched) ==
                  Conversations<Fake>::SLoad::ok && cold.holds(prompt),
              "a fresh engine restores the saved state bit for bit");
        auto fork = prompt;
        fork[600] = -201;
        fork[601] = -202;
        const int64_t image_from = restored.resume(fork, &moved);
        check(image_from == 500, "changed image reuses the checkpoint before it, not one after it");
        for (int64_t i = image_from; i < (int64_t) fork.size(); ++i) {
            restored.before(i, i + 1 == (int64_t) fork.size());
            cold.eval(fork.data() + i, 1);
            restored.read(fork.data() + i, 1);
        }
        check(cold.holds(fork), "changed image is reread into the restored state");
        std::filesystem::remove_all(own);
    }

    // Extra service states may exceed the in-memory limit; none may evict a requested anchor.
    {
        const auto own = dir / "semantic-retention";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 6;
        Fake e;
        Conversations<Fake> kept(e, o);
        const auto ids = text(79, 1200);
        const std::vector<int64_t> anchors = {100, 400, 700};
        check(kept.resume(ids, &anchors) == 0, "retention test starts empty");
        for (int64_t i = 0; i < (int64_t) ids.size(); ++i) {
            const bool extra = i == 750 || i == 800 || i == 850 || i == 900 || i == 950;
            kept.before(i, extra || i + 1 == (int64_t) ids.size());
            e.eval(ids.data() + i, 1);
            kept.read(ids.data() + i, 1);
        }
        kept.prompt_was((int64_t) ids.size());
        size_t bytes = 0;
        bool published = false;
        std::vector<int64_t> positions;
        check(kept.snapshot(own, "retained.bin", {}, bytes, published, nullptr, &positions) ==
                  Conversations<Fake>::SOut::saved,
              "session with excess service states saves");
        check(positions == std::vector<int64_t>({100, 400, 700, 1199, 1200}),
              "retention keeps all anchors and excludes stale states");
        std::filesystem::remove_all(own);
    }

    // A user limit too small for the requested anchors must not publish a misleading file.
    {
        const auto own = dir / "semantic-too-few";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.checkpoints = 2;
        Fake e;
        Conversations<Fake> kept(e, o);
        const auto ids = text(80, 1000);
        const std::vector<int64_t> anchors = {100, 400, 700};
        kept.resume(ids, &anchors);
        for (int64_t i = 0; i < (int64_t) ids.size(); ++i) {
            kept.before(i, i + 1 == (int64_t) ids.size());
            e.eval(ids.data() + i, 1);
            kept.read(ids.data() + i, 1);
        }
        kept.prompt_was((int64_t) ids.size());
        size_t bytes = 0;
        bool published = false;
        const char* flaw = nullptr;
        check(kept.snapshot(own, "missing.bin", {}, bytes, published, &flaw) ==
                  Conversations<Fake>::SOut::checkpoint,
              "missing semantic checkpoint is refused");
        check(flaw && !published && !std::filesystem::exists(own / "missing.bin"),
              "missing semantic checkpoint cannot publish a false session");
        std::filesystem::remove_all(own);
    }

    // SAVE <path>: the whole conversation to a file the server names, rows to the engine's end and the state
    // there; a RESTORE of it in a fresh engine holds the conversation bit for bit and goes on from it.
    {
        Fake e;
        Conversations<Fake> kept(e, options(dir));
        std::vector<int32_t> ids = base;
        const int64_t from = kept.resume(ids);
        go_on(e, kept, ids, from);
        kept.prompt_was((int64_t) ids.size());
        const std::filesystem::path store = dir / "store";
        std::filesystem::create_directories(store);
        const std::string name = "a1b2c3d4e5f60718-300.bin";
        size_t bytes = 0;
        bool published = false;
        bool read_progress = false;
        const auto out = kept.snapshot(store, name,
                                       [&read_progress](uint64_t, uint64_t) { read_progress = true; },
                                       bytes, published);
        check(out == Conversations<Fake>::SOut::saved, "the save of a whole conversation writes its file");
        check(published && bytes > 0 && bytes < (size_t) (1 << 20), "the save published a file of its payloads");
        check(read_progress, "the write called its progress");
        const std::optional<strata::poly::SessionFile::Head> h = strata::poly::SessionFile::read_head(store / name);
        check(h && h->seq == ids, "the file's head carries the whole conversation");
        check(h && h->bytes == bytes, "the scanned size includes tokens, checkpoint payloads and record headers");
        check((size_t) bytes == (size_t) std::filesystem::file_size(store / name), "the save's count is the file's");
        check(e.holds(ids), "the save leaves the engine's conversation alone");
        // a save of an empty cache has nothing to save
        Fake e2;
        Conversations<Fake> fresh(e2, options(dir));
        size_t nothing = 0;
        const auto out2 = fresh.snapshot(store, "empty.bin", {}, nothing, published);
        check(out2 == Conversations<Fake>::SOut::empty, "nothing complete to save is refused");
        // RESTORE: a new engine takes the file whole and continues it
        Fake e3;
        Conversations<Fake> brought(e3, options(dir));   // a fresh engine has none of the conversation
        std::string err;
        int64_t tokens = 0;
        size_t rbytes = 0;
        bool touched = false;
        const auto got = brought.sideload(store / name, 2560, err, tokens, rbytes, touched);
        check(got == Conversations<Fake>::SLoad::ok, "the restore reads the file's conversation in");
        check(tokens == (int64_t) ids.size() && rbytes == bytes, "the restore holds the file's counts");
        check(touched && e3.holds(ids), "after the restore the engine holds the conversation bit for bit");
        // the refusal kinds the server forwards: unknown file, this engine's geometry gone
        const auto gone = brought.sideload(store / "no-such-file.bin", 2560, err, tokens, rbytes, touched);
        check(gone == Conversations<Fake>::SLoad::missing, "an unknown file is refused as missing: the server's invalid");
        Fake e4;
        e4.state = 16;   // another engine: the same file is not its format any more
        Conversations<Fake> stranger(e4, options(dir));
        const auto alien = stranger.sideload(store / name, 2560, err, tokens, rbytes, touched);
        check(alien == Conversations<Fake>::SLoad::unreadable && !err.empty(), "a file of another engine's shapes is refused");
        // A restore replaces the conversation that was in the engine
        Fake e5;
        Conversations<Fake> second(e5, options(dir));
        std::vector<int32_t> other = text(91, 120);
        const int64_t other_from = second.resume(other);
        go_on(e5, second, other, other_from);
        second.prompt_was((int64_t) other.size());
        int64_t second_tokens = 0;
        const auto took = second.sideload(store / name, 2560, err, second_tokens, rbytes, touched);
        check(took == Conversations<Fake>::SLoad::ok && second_tokens == (int64_t) ids.size(),
              "the restore replaces the conversation that was in the engine");
        check(second.seq() == ids && e5.holds(ids), "the engine and the cache both hold the file's conversation");
        // and the conversation continues from the file without rereading a token
        std::vector<int32_t> more = ids;
        const auto extra = text(99, 40);
        more.insert(more.end(), extra.begin(), extra.end());
        const int64_t more_from = second.resume(more);
        check(more_from == (int64_t) ids.size(), "the restored conversation is where it left off");
        go_on(e5, second, more, more_from);
        check(e5.holds(more), "the conversation read on from the restore is bit for bit the reread's result");
        // The already-held short-circuit: the server sends RESTORE with every request, and the engine must
        // not read back the file whose conversation it holds (the Qwen engine's session_file_held rule).
        int64_t h_tokens = 0;
        size_t h_bytes = 0;
        const auto read_bytes = [] {
            uint64_t bytes = 0;
            auto& audit = strata::poly::audit::state();
            std::lock_guard<std::mutex> guard(audit.mutex);
            for (const auto& entry : audit.values)
                if (std::get<7>(entry.first) == "file-read-buffered") bytes += entry.second.bytes;
            return bytes;
        };
        const uint64_t before_peek = read_bytes();
        check(kept.holds_file(store / name, h_tokens, h_bytes) && h_tokens == (int64_t) ids.size() &&
                  h_bytes == bytes,
              "the conversation the file was saved from holds it at its exact depth: nothing to read");
        if (strata::poly::audit::enabled()) {
            const uint64_t peek_bytes = read_bytes() - before_peek;
            std::fprintf(stderr, "held peek: %llu bytes requested, %zu-byte file\n",
                         (unsigned long long) peek_bytes, bytes);
            check(peek_bytes <= 56 + ids.size() * sizeof(int32_t),
                  "already-held peek reads only the header and tokens, not payloads");
        }
        check(second.holds_file(store / name, h_tokens, h_bytes) && h_tokens == (int64_t) ids.size(),
              "a file the live conversation starts with is held too: the live one is the deeper part");
        Fake e_none;
        const std::filesystem::path none_dir = store / "no-engine";   // another dir: the scan takes nothing away
        std::filesystem::create_directories(none_dir);
        Conversations<Fake> nobody(e_none, options(none_dir));
        check(!nobody.holds_file(store / name, h_tokens, h_bytes), "an engine with no conversation holds no file");
        // A live session does not need the payload; a real restore must still validate it.
        const auto corrupt_path = store / "corrupt-payload.bin";
        std::filesystem::copy_file(store / name, corrupt_path);
        {
            std::fstream f(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            const uint64_t bad = UINT64_MAX;   // an impossible zero run in the first packed state
            f.seekp((std::streamoff) (56 + ids.size() * sizeof(int32_t) + 24));
            f.write(reinterpret_cast<const char*>(&bad), sizeof bad);
            check((bool) f, "the synthetic payload corruption was written");
        }
        check(kept.holds_file(corrupt_path, h_tokens, h_bytes),
              "already-live identity does not inspect unused payloads");
        std::string bad_err;
        int64_t bad_tokens = 0;
        size_t bad_bytes = 0;
        bool bad_touched = false;
        check(nobody.sideload(corrupt_path, 0, bad_err, bad_tokens, bad_bytes, bad_touched) ==
                  Conversations<Fake>::SLoad::unreadable && !bad_touched,
              "a real restore rejects a corrupted payload before touching the engine");
        // the foreign conversation lives in a host of its own dir: the shared dir's files and counts stay as
        // the later checks left them
        Fake e_for;
        Conversations<Fake> outsider(e_for, options(none_dir));
        std::vector<int32_t> foreign = text(123, 130);
        const int64_t f_from = outsider.resume(foreign);
        go_on(e_for, outsider, foreign, f_from);
        outsider.prompt_was((int64_t) foreign.size());
        check(!outsider.holds_file(store / name, h_tokens, h_bytes),
              "a live conversation the file's ids do not start with is not held");
        check(!second.holds_file(store / "no-such-file.bin", h_tokens, h_bytes),
              "a file that is not there decides nothing: the sideload reports it as it always did");
        // The host holds the payloads unpacked, and the file's own bytes are never in memory twice: a host
        // that cannot take the payloads gets the refusal before the engine is touched
        {
            Fake e6;
            CacheOptions o2 = options(dir);
            o2.admit = [](size_t) { return false; };   // no memory for the payloads at all
            Conversations<Fake> scarce(e6, o2);
            std::string err2;
            bool freeze = false;
            const auto short_of = scarce.sideload(store / name, 2560, err2, tokens, rbytes, freeze);
            check(short_of == Conversations<Fake>::SLoad::no_ram, "a host short of the payloads is refused before the engine");
            check(!freeze, "a refusal of the mount touches no engine state");
        }
        // A memory that breaks at the third blob of a restore, two states building fine then stopping: the
        // refusal comes before the engine is touched, the file stays whole, and the same file comes in after.
        {
            Fake e6;
            CacheOptions o2 = options(dir);
            o2.fail_blob_at = 3;
            Conversations<Fake> scarce(e6, o2);
            std::string err2;
            bool freeze = false;
            const auto mid = scarce.sideload(store / name, 2560, err2, tokens, rbytes, freeze);
            check(mid == Conversations<Fake>::SLoad::no_ram, "a memory breaking inside the blobs is refused");
            check(!freeze, "a refusal inside the blobs touches no engine state");
            Conversations<Fake> again(e6, options(dir));
            std::string err3;
            bool freeze2 = false;
            const auto retried = again.sideload(store / name, 2560, err3, tokens, rbytes, freeze2);
            check(retried == Conversations<Fake>::SLoad::ok && tokens == (int64_t) ids.size() && freeze2,
                  "with whole memory the same file comes in whole");
        }
        // A memory that breaks inside the materialize of a scanned file: the slot goes whole, the engine holds
        // nothing of a half come-in, and the prompt is reread.
        {
            // a file of its own, at the top of the session dir for the scan to take
            const auto scarce_dir = dir / "scarce-materialize";
            std::vector<int32_t> mine = base;
            {
                Fake w;
                Conversations<Fake> warden(w, options(scarce_dir));
                const int64_t w_from = warden.resume(mine);
                go_on(w, warden, mine, w_from);
                warden.prompt_was((int64_t) mine.size());
                size_t wbytes = 0;
                bool wpublic = false;
                check(warden.snapshot(scarce_dir, "materialize-me.bin", {}, wbytes, wpublic) ==
                          Conversations<Fake>::SOut::saved,
                      "the materialize's own file is written");
            }
            Fake e7;
            CacheOptions o3 = options(scarce_dir);
            o3.fail_blob_at = 2;
            Conversations<Fake> scarce(e7, o3);   // the scan put the newest file into a slot
            check(scarce.parked() == 1, "the file rests in a slot as before");
            const std::vector<int32_t> ids = text(7, 100);
            const int64_t from = scarce.resume(ids);
            check(from == 0, "the memory breaking inside the materialize sends the engine to the reread");
            check(!e7.holds(ids) && !e7.holds(base), "the engine holds nothing of a half materialize");
            std::error_code wipe3;   // gone for the later tests' file counts
            std::filesystem::remove(scarce_dir / "materialize-me.bin", wipe3);
        }
        std::error_code wipe;
        std::filesystem::remove_all(store, wipe);
    }

    // The files take session_max_mib at most: the least recently used goes.  The conversations are long enough
    // that two of them together are past the cap.
    {
        const auto quota = dir / "quota";
        CacheOptions o = options(quota, 8);
        o.session_max_mib = 1;
        Fake e;
        Conversations<Fake> kept(e, o);
        for (int round = 0; round < 3; ++round) {
            std::vector<int32_t> ids = text(50 + round, 40000);
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            go_on(e, kept, ids, from);
            kept.prompt_was(n);
            const std::vector<int32_t> switch_to = text(60 + round, 50);
            kept.resume(switch_to);   // the prompt parks: its file goes to the dir
        }
        check(files_in(quota) <= 2 && disk_bytes(quota) <= (1u << 20), "the cap leaves only the newest files");
    }

    // The disk limit includes the states, not only KV rows, both for newly parked and scanned sessions.
    {
        const std::filesystem::path own = dir / "state-budget";
        std::filesystem::create_directories(own);
        CacheOptions o = options(own);
        o.session_max_mib = 1;
        Fake e;
        e.state = 300 << 10;
        const auto ping = text(85, 31);
        {
            Conversations<Fake> kept(e, o);
            for (int round = 0; round < 3; ++round) {
                const auto ids = text(81 + round, 301);
                go_on_batch(e, kept, ids, kept.resume(ids));
                go_on_batch(e, kept, ping, kept.resume(ping));
                check(files_in(own) == 1, "the disk cap counts checkpoint bytes when parking");
            }
        }
        Fake cold;
        cold.state = e.state;
        Conversations<Fake> restarted(cold, o);
        const auto ids = text(90, 301);
        go_on_batch(cold, restarted, ids, restarted.resume(ids));
        go_on_batch(cold, restarted, ping, restarted.resume(ping));
        check(files_in(own) == 1 && disk_bytes(own) <= (1u << 20),
              "the disk cap counts all bytes of scanned files too");
        std::filesystem::remove_all(own);
    }

    // Existing legacy files already exceed quota, including parents that cannot fit in the slot table.
    // The next park must reclaim an entire unshared chain without touching a manual sibling or its base.
    {
        using File = strata::poly::SessionFile;
        const auto own = dir / "legacy-migration";
        constexpr size_t mib = 1u << 20, state = 250u << 10;
        auto a = text(101, 101);
        auto b = a, c = a, d = text(102, 101), f = text(103, 101);
        b.push_back(1);
        c = b;
        c.push_back(2);
        d = a;
        d.push_back(3);
        const auto A = File::name_for(a, 1), B = File::name_for(b, 2), C = File::name_for(c, 3);
        const auto F = File::name_for(f);   // historical pre-serial naming
        make_session(own, A, a, state);
        make_session(own, B, b, state, A, a.size());
        make_session(own, C, c, state, B, b.size());
        make_session(own, "manual.bin", d, state, A, a.size());
        make_session(own, F, f, state);
        const auto before = disk_bytes(own);
        check(before > mib, "legacy sessions already exceed the entire cap before startup");
        const auto now = std::filesystem::file_time_type::clock::now();
        for (const auto& n : {A, B, C}) std::filesystem::last_write_time(own / n, now - std::chrono::hours(2));
        std::filesystem::last_write_time(own / F, now - std::chrono::hours(1));
        std::filesystem::last_write_time(own / "manual.bin", now);
        CacheOptions o = options(own, 8);
        o.session_max_mib = 1;
        o.park_slots = 1;
        Fake e;
        e.state = state;
        {
            Conversations<Fake> kept(e, o);
            check(files_in(own) == 5 && disk_bytes(own) == before,
                  "opening an over-budget legacy directory removes nothing");
            auto new_ids = text(104, 151), ping = text(105, 5);
            go_on_batch(e, kept, new_ids, kept.resume(new_ids));
            go_on_batch(e, kept, ping, kept.resume(ping));
            check(disk_bytes(own) <= mib && files_in(own) == 3,
                  "parking evicts enough actual legacy chain bytes, including an untracked old root");
            check(std::filesystem::exists(own / A) && std::filesystem::exists(own / "manual.bin") &&
                  !std::filesystem::exists(own / B) && !std::filesystem::exists(own / C) &&
                  !std::filesystem::exists(own / F), "shared base and manually named branch remain; old chain retires");
        }
        // The surviving dependency still restores after restart, bit for bit.
        Fake fresh;
        fresh.state = state;
        o.park_slots = 4;
        Conversations<Fake> reopened(fresh, o);
        auto continuation = d;
        continuation.push_back(4);
        const int64_t at = reopened.resume(continuation);
        check(at == (int64_t) d.size() && fresh.holds(d),
              "shared parent and surviving branch restore identical rows and state");
    }

    // Incoming A is protected from eviction while B tries to park. A refusal must not break A's restore.
    {
        const auto own = dir / "two-live";
        const auto a = text(111, 201), b = text(112, 201);
        Fake e;
        e.state = 300 << 10;
        CacheOptions o = options(own);
        o.session_max_mib = 1;
        Conversations<Fake> kept(e, o);
        go_on_batch(e, kept, a, kept.resume(a));
        go_on_batch(e, kept, b, kept.resume(b));
        const auto old_bytes = disk_bytes(own);
        const auto again = kept.resume(a);
        check(again > 0 && disk_bytes(own) == old_bytes && old_bytes <= (1u << 20) && files_in(own) == 1,
              "candidate that does not fit beside incoming A is not published");
        go_on_batch(e, kept, a, again);
        check(e.holds(a), "successful resume after quota refusal holds all original rows and state");
    }

    // A failed eviction is not counted as free space and must not publish the staged replacement.
    {
        const auto own = dir / "quota-unlink-fails";
        const auto a = text(121, 201), b = text(122, 201), ping = text(123, 8);
        Fake e;
        e.state = 300 << 10;
        CacheOptions o = options(own);
        o.session_max_mib = 1;
        o.fail_session_remove = 1;
        Conversations<Fake> kept(e, o);
        go_on_batch(e, kept, a, kept.resume(a));
        go_on_batch(e, kept, b, kept.resume(b));
        const auto before = disk_bytes(own);
        go_on_batch(e, kept, ping, kept.resume(ping));
        check(files_in(own) == 1 && disk_bytes(own) == before, "failed unlink leaves previous park and no scratch");
        const int64_t at = kept.resume(a);
        check(at > 0, "the previous session is still readable after unlink refusal");
        go_on_batch(e, kept, a, at);
        check(e.holds(a), "previous state survives the failed unlink");
    }

    // Two old leaves are required to make room. A publication failure must not cost either. A failure at
    // the second unlink may temporarily exceed quota but must not cost the newly published conversation.
    for (bool refuse_publication : {true, false}) {
        using File = strata::poly::SessionFile;
        const auto own = dir / (refuse_publication ? "publish-fails" : "partial-retirement");
        const auto a = text(160, 101), b = text(161, 101), c = text(162, 201), ping = text(163, 8);
        const auto A = File::name_for(a, 1), B = File::name_for(b, 2);
        constexpr size_t state = 380u << 10;
        make_session(own, A, a, state);
        make_session(own, B, b, state);
        const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::hours(2);
        std::filesystem::last_write_time(own / A, old);
        std::filesystem::last_write_time(own / B, old + std::chrono::hours(1));
        const auto before = disk_bytes(own);
        CacheOptions o = options(own);
        o.session_max_mib = 1;
        o.fail_session_publish = refuse_publication;
        o.fail_session_remove = refuse_publication ? 0 : 2;
        {
            Fake e;
            e.state = state;
            Conversations<Fake> kept(e, o);
            go_on_batch(e, kept, c, kept.resume(c));
            go_on_batch(e, kept, ping, kept.resume(ping));
            check(e.holds(ping), "a failed replacement does not break the next prompt");
            check(std::filesystem::exists(own / B) && files_in(own) == 2,
                  "the old file not successfully deleted is still in place");
            if (refuse_publication) {
                check(std::filesystem::exists(own / A) && disk_bytes(own) == before,
                      "failure after staging and admission preserves all old files and leaves no scratch");
            } else {
                check(!std::filesystem::exists(own / A) && disk_bytes(own) > (1u << 20),
                      "a partial cleanup loses only the retired old leaf, not the newest park");
            }
        }
        Fake fresh;
        fresh.state = state;
        o.fail_session_remove = 0;
        o.fail_session_publish = false;
        Conversations<Fake> reopened(fresh, o);
        if (refuse_publication) {
            auto follow = a;
            follow.push_back(4);
            check(reopened.resume(follow) == (int64_t) a.size() && fresh.holds(a),
                  "publication refusal preserves the oldest candidate even on restart");
        } else {
            const int64_t at = reopened.resume(c);
            check(at > 0, "partial cleanup leaves the latest file discoverable on restart");
            go_on_batch(fresh, reopened, c, at);
            check(fresh.holds(c), "recovered newest file has identical state and rows");
            const auto follow = text(164, 201);
            go_on_batch(fresh, reopened, follow, reopened.resume(follow));
            go_on_batch(fresh, reopened, ping, reopened.resume(ping));
            check(disk_bytes(own) <= (1u << 20), "the next successful rotation repairs the previous overage");
        }
    }

    // Reading A more recently than B does not change write order. On the next park, C replaces A, not B.
    {
        using File = strata::poly::SessionFile;
        const auto own = dir / "written-order";
        const auto a = text(140, 101), b = text(141, 101), c = text(142, 151), ping = text(143, 8);
        constexpr size_t state = 330u << 10;
        const auto A = File::name_for(a, 1), B = File::name_for(b, 2);
        make_session(own, A, a, state);
        make_session(own, B, b, state);
        const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::hours(2);
        std::filesystem::last_write_time(own / A, old);
        std::filesystem::last_write_time(own / B, old + std::chrono::hours(1));
        CacheOptions o = options(own, 20);
        o.session_max_mib = 1;
        Fake e;
        e.state = state;
        {
            Conversations<Fake> kept(e, o);
            auto continuation = a;
            continuation.push_back(4);
            const int64_t at = kept.resume(continuation);
            check(at == (int64_t) a.size() && e.holds(a), "oldest A was read most recently and restored exactly");
            go_on_batch(e, kept, c, kept.resume(c));
            go_on_batch(e, kept, ping, kept.resume(ping));
            check(!std::filesystem::exists(own / A) && std::filesystem::exists(own / B) &&
                  disk_bytes(own) <= (1u << 20), "C evicts the oldest-written A, not B");
        }
        Fake fresh;
        fresh.state = state;
        Conversations<Fake> restarted(fresh, o);
        const auto at = restarted.resume(c);
        check(at > 0, "the last-written C is available after restart");
        go_on_batch(fresh, restarted, c, at);
        check(fresh.holds(c), "C resumes into the identical rows and state");
    }

    // Disk space is reserved independently of the packed parking cap. Large sparse states can still fit.
    {
        const auto own = dir / "quota-packed", no_space = dir / "quota-reserve";
        const auto ids = text(131, 301), ping = text(132, 8);
        Fake e;
        e.state = 2u << 20;
        e.sparse_state = true;
        CacheOptions o = options(own);
        o.session_max_mib = 1;
        Conversations<Fake> kept(e, o);
        go_on_batch(e, kept, ids, kept.resume(ids));
        go_on_batch(e, kept, ping, kept.resume(ping));
        check(files_in(own) == 1 && disk_bytes(own) < (1u << 20),
              "packed admission accepts a sparse session whose uncompressed states exceed quota");
        Fake e2;
        o.session_dir = no_space;
        o.session_min_free_bytes = std::numeric_limits<uint64_t>::max();
        Conversations<Fake> guarded(e2, o);
        go_on_batch(e2, guarded, ids, guarded.resume(ids));
        go_on_batch(e2, guarded, ping, guarded.resume(ping));
        check(files_in(no_space) == 0 && disk_bytes(no_space) == 0, "disk reserve prevents staging or publishing");
    }

    // Explicit SAVE must not overwrite an existing legacy park or create a file that a later scan
    // will mistake for one. The restriction belongs to the engine directory alone.
    {
        using File = strata::poly::SessionFile;
        const auto own = dir / "legacy-manual", manual = dir / "separate-manual";
        const auto a = text(172, 101), b = text(173, 101);
        const auto A = File::name_for(a, 2), B = File::name_for(b);
        make_session(own, A, a, 8);
        const auto before = disk_bytes(own);
        Fake e;
        Conversations<Fake> kept(e, options(own));
        go_on_batch(e, kept, b, kept.resume(b));
        size_t bytes = 0;
        bool published = false;
        for (const auto& n : {A, B}) {
            check(kept.snapshot(own, n, {}, bytes, published) == Conversations<Fake>::SOut::io &&
                  !published && disk_bytes(own) == before, "manual SAVE cannot impersonate a legacy park");
        }
        check(kept.snapshot(manual, B, {}, bytes, published) == Conversations<Fake>::SOut::saved &&
              published, "the same name is allowed in the separate manual directory");
        Fake second;
        Conversations<Fake> contender(second, options(own));
        go_on_batch(second, contender, b, contender.resume(b));
        contender.resume(a);
        check(disk_bytes(own) == before, "a second writer cannot alter the locked parking directory");
    }

    // A part that refuses to fill its bytes (the engine is not there) fails the whole write and leaves no file.
    {
        std::error_code wipe;
        std::filesystem::remove_all(dir, wipe);
        std::filesystem::create_directories(dir);
        strata::poly::SessionFile::SessionPart bad;
        bad.bytes = 64;
        bad.fill = [](void*, size_t, size_t) { return false; };
        std::vector<std::pair<int64_t, strata::poly::SessionFile::SessionPart>> marks(1, {8, bad});
        strata::poly::SessionFile::WStat st;
        const bool ok = strata::poly::SessionFile::write_stream(dir, "refused.bin", 8, 8, 8, base, marks, {}, &st);
        check(!ok, "a refusing part fails the write");
        check(!st.published, "a failed write publishes nothing");
        check(!std::filesystem::exists(dir / "refused.bin") &&
                  !std::filesystem::exists(dir / "refused.bin.tmp"),
              "a failed write leaves no file behind");
    }

    // Unfriendly directories: a junk .bin (what else can happen: whatever file a client leaves over, or a
    // truncated one) in the session dir only has to be ignored, and a truncated session file is refused with
    // nothing half-read.  The constructor scans, so this must also be given a pass without crashing at startup.
    {
        std::error_code wipe;
        std::filesystem::remove_all(dir, wipe);
        std::filesystem::create_directories(dir);
        // a junk file of huge lies, its magic and version fine
        const std::filesystem::path junk = dir / "junk.bin";
        {
            FILE* f = std::fopen(junk.string().c_str(), "wb");
            const uint32_t magic = strata::poly::SessionFile::kMagic, version = strata::poly::SessionFile::kVersion;
            std::fwrite(&magic, 4, 1, f);
            std::fwrite(&version, 4, 1, f);
            const uint64_t n_seq = ~0ull / 2, nonsense = 9;
            std::fwrite(&n_seq, 8, 1, f);          // its place in the layout: right after the version
            for (int field = 0; field < 5; ++field) std::fwrite(&nonsense, 8, 1, f);   // prompt, sb, rb, marks, rows
            std::fclose(f);
        }
        const std::filesystem::path junk2 = dir / "junk2.bin";
        std::ofstream(junk2, std::ios::binary) << std::string(3, 'x');   // not a session file at all
        // another kind of lies: honest up to the counts, then a checkpoint count the file cannot hold whole
        const std::filesystem::path junk3 = dir / "junk3.bin";
        {
            FILE* f = std::fopen(junk3.string().c_str(), "wb");
            const uint32_t magic = strata::poly::SessionFile::kMagic, version = strata::poly::SessionFile::kVersion;
            std::fwrite(&magic, 4, 1, f);
            std::fwrite(&version, 4, 1, f);
            const uint64_t zero = 0, many = ~0ull / 2, none = 0;
            std::fwrite(&zero, 8, 1, f);   // the seq
            std::fwrite(&zero, 8, 1, f);   // the prompt
            std::fwrite(&zero, 8, 1, f);   // the state's bytes
            std::fwrite(&zero, 8, 1, f);   // the row's bytes
            std::fwrite(&many, 8, 1, f);   // the checkpoints' count: a resize this file cannot carry
            std::fwrite(&none, 8, 1, f);
            std::fclose(f);
        }
        {
            Fake e;
            Conversations<Fake> kept(e, options(dir));   // the scan of the junk must not crash
            check(kept.parked() == 0, "junk files in the session dir are not conversations");
            const std::vector<int32_t> ids = base;
            const int64_t from = kept.resume(ids);
            check(from == 0, "junk in the dir does not stand in for a conversation");
            // a RESTORE of the lying file asks for no memory: the server's invalid, not its memory kind
            std::string err;
            bool freeze = false;
            int64_t tokens = 0;
            size_t rbytes = 0;
            const auto lies = kept.sideload(junk3, 2560, err, tokens, rbytes, freeze);
            check(lies == Conversations<Fake>::SLoad::unreadable && !freeze,
                  "the file's lying checkpoint count is refused, not asked for");
        }
        // a truncated but real file: cut a session file in half and try to bring it in
        const std::filesystem::path store = dir / "store";
        std::filesystem::create_directories(store);
        Fake w;
        Conversations<Fake> warden(w, options(dir));
        std::vector<int32_t> ids = base;
        const int64_t w_from = warden.resume(ids);
        go_on(w, warden, ids, w_from);
        warden.prompt_was((int64_t) ids.size());
        size_t bytes = 0;
        bool published = false;
        const std::string name = "deadbeefdeadbeef-300.bin";
        const auto out = warden.snapshot(store, name, {}, bytes, published);
        check(out == Conversations<Fake>::SOut::saved, "the reference file for the truncation is written");
        {
            std::ifstream in(store / name, std::ios::binary);
            std::string all{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
            all.resize(all.size() / 2);           // the seq readable, the payloads not there
            std::ofstream half(store / "short.bin", std::ios::binary);
            half.write(all.data(), (std::streamsize) all.size());
        }
        Fake b;
        Conversations<Fake> brought(b, options(dir));
        std::string err;
        int64_t tokens = 0;
        size_t rbytes = 0;
        bool touched = false;
        const auto half = brought.sideload(store / "short.bin", 2560, err, tokens, rbytes, touched);
        check(half == Conversations<Fake>::SLoad::unreadable, "a cut-off file is refused, not half-read");
        check(!touched, "a refusal of a file touches no engine state");

        std::error_code wipe_final;
        std::filesystem::remove_all(store, wipe_final);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("conversations_disk_test: %d checks passed\n", checks);
    return 0;
}
