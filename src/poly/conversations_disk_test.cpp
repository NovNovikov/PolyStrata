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
#include <stdexcept>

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
    bool fail_device_write = false;
    bool fail_device_read = false;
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
        if (fail_device_read) throw std::runtime_error("device read refused");
        std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
        std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        if (fail_device_write) throw std::runtime_error("device write refused");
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
                      size_t state, const std::string& parent = {}, size_t from = 0, bool sparse = false) {
    using File = strata::poly::SessionFile;
    Fake e;
    e.state = state;
    e.sparse_state = sparse;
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

// Reproduce the MiMo admission numbers through the real SAVE -> RESTORE path.
// Four equal-sized states, 7,476 more token IDs; packed padding keeps the test
// file small instead of writing 1,744,260,288 bytes. File size is not a RAM input.
void mimo_restore_test(const std::filesystem::path& dir) {
    struct Wide : Fake {
        Wide() { state = 110166016 / 4; sparse_state = true; }
        size_t row_bytes() const { return 23040; }   // 182 rows per 4 MiB transfer
        void save_state(uint8_t* dst) const {
            Fake::save_state(dst);
            std::memset(dst + 8, 1, 1u << 20);  // force a full decoder window
        }
    };
    using C = Conversations<Wide>;
    struct Mark { int64_t pos; std::shared_ptr<const strata::poly::Spill> state; };
    // Offset ABI differences in the entry/Spill sizes with the token count.
    const int n = (110450296 - 110166016) / 4 - (int) (sizeof(Mark) + sizeof(strata::poly::Spill));
    const auto a = text(5000, n - 7476), b = text(5001, n);
    uint64_t room = 115711063;
    auto o = options(dir / "cache");
    o.checkpoints = 4;
    o.restore_max_tokens = n;
    o.restore_floor_bytes = 2684354560ULL;
    o.restore_available = [&] { return room; };
    o.admit = [](size_t) { return false; };  // no optional parking headroom
    const auto capture = [](Wide& e, C& c, const auto& ids) {
        for (const int at : {100, 200, 300, (int) ids.size()}) {
            const int64_t first = e.at;
            e.eval(ids.data() + first, at - first);
            c.read(ids.data() + first, at - first);
            c.before(at, true);
        }
        c.prompt_was((int64_t) ids.size());
    };
    size_t bytes = 0;
    bool published = false;
    {
        Wide source;
        C writer(source, o);
        capture(source, writer, b);
        check(writer.snapshot(dir, "auto.bin", {}, bytes, published) == C::SOut::saved && published,
              "MiMo-sized compressed fixture was saved");
    }
    Wide e;
    C c(e, o);
    capture(e, c, a);
    std::string err;
    int64_t tokens;
    bool touched;
    const auto load = [&] { return c.sideload(dir / "auto.bin", 2560, err, tokens, bytes, touched); };
    check(load() == C::SLoad::no_ram && !touched && e.holds(a) &&
          err.find("resident=110450296 marks=110166016 rows=0 retiring=110420392 growth=29904") != std::string::npos &&
          err.find("temporary=5260768 row_buffer=4193280 decoder=1048576 index=18912 peak=115711064") != std::string::npos,
          "MiMo buffers match the report exactly; one byte short of the peak, keep live KV");
    room = 1761210368;
    const auto result = load();
    if (result != C::SLoad::ok) std::fprintf(stderr, "%s\n", err.c_str());
    check(result == C::SLoad::ok && touched && tokens == n && c.seq() == b && e.holds(b),
          "MiMo: 29,904 more bytes of live token IDs do not require a 2,560 MiB reserve");
    check(c.rewind() == n && e.holds(b), "MiMo active end remains usable after RESTORE");
}

// Both RAM parking cases matter: a SAVE may already own the complete row
// copy when pressure starts, or streaming may still leave all rows to capture.
void ram_park_pressure_test(const std::filesystem::path& dir) {
    using C = Conversations<Fake>;
    using Blob = strata::poly::Spill;
    struct Mark { int64_t pos; std::shared_ptr<const Blob> b; };
    struct Rows { std::shared_ptr<const Blob> b; int64_t first, count, keep; };
    std::filesystem::create_directories(dir);
    const auto a = text(511, 128), b = text(512, 128);
    constexpr size_t state = 4096;
    make_session(dir, "a.bin", a, state);
    make_session(dir, "b.bin", b, state);
    constexpr uint64_t floor = 1u << 20;
    const auto retained = state + sizeof(Mark) + sizeof(Blob) + 4 * a.size() +
                          a.size() * 16 + sizeof(Rows) + sizeof(Blob);
    uint64_t room = floor + retained;
    auto o = options({});
    o.park_mib = 8;
    o.park_slots = 1;
    o.restore_floor_bytes = floor;
    o.restore_available = [&] { return room; };
    size_t zero = 0;
    o.admit = [&](size_t n) {
        if (!n) ++zero;
        return room >= floor && n <= room - floor;
    };
    Fake e;
    e.state = state;
    C c(e, o);
    std::string err;
    int64_t tokens;
    size_t bytes;
    bool touched, published;
    const auto load = [&](const char* name) {
        return c.sideload(dir / name, 1, err, tokens, bytes, touched);
    };
    check(load("a.bin") == C::SLoad::ok && e.holds(a), "retained copy fits exactly above reserve");
    c.leave();
    check(c.parked() == 1 && zero == 1, "an already captured slot can park with headroom");
    const auto held = c.parked_bytes();
    check(load("b.bin") == C::SLoad::ok && e.holds(b), "second conversation has a full RAM copy");
    room = 65536;
    c.leave();
    check(zero == 2 && !c.evictions() && c.parked() == 1 && c.parked_bytes() == held,
          "zero-extra parking checks the floor before it can evict an older conversation");

    for (int i = 0; i < 8; ++i) {
        room = i ? 65536 : floor + retained - 1;
        check(load("b.bin") == C::SLoad::ok && e.holds(b) && c.rewind() == 128,
              "below the retention threshold the current device state is still restored");
        room = 65536;
        check(c.snapshot(dir, "streamed.bin", {}, bytes, published) == C::SOut::saved && published,
              "a low-headroom SAVE streams from the active KV");
        c.leave();
        check(zero == 2 && !c.evictions() && c.parked() == 1 && c.parked_bytes() == held,
              "repeated low-memory RESTORE/SAVE switches accumulate no RAM copies");
    }
    check(load("streamed.bin") == C::SLoad::ok && e.holds(b), "streamed SAVE round-trips exactly");
    auto next = a;
    next.push_back(81);
    check(c.resume(next) == 128 && e.holds(a), "retained original is still usable after the failed parks");

    // At the floor a planned LRU victim may pay for the incoming RAM
    // copy, but only once the copy is safe and ready to replace it.
    for (bool fail : {false, true}) {
        room = floor + retained;
        auto policy = o;
        policy.fail_blob_at = fail ? 5 : 0;  // two restored blobs, two GEN marks, then the park
        Fake host;
        host.state = state;
        C rotate(host, policy);
        check(rotate.sideload(dir / "a.bin", 1, err, tokens, bytes, touched) == C::SLoad::ok,
              "rotation begins with a fully captured slot");
        go_on_batch(host, rotate, b, rotate.resume(b));
        room = floor;
        rotate.leave();
        check(rotate.parked() == 1 && rotate.evictions() == (fail ? 0u : 1u),
              "private retiring bytes can offset a new park; a failed allocation evicts nothing");
        const auto& expected = fail ? next : b;
        const auto at = rotate.resume(expected);
        check(at == (fail ? 128 : 127) && host.holds({expected.begin(), expected.begin() + at}),
              "a RAM rotation leaves exactly the right session available");
    }
}

// An extant SAVE end is also the next one-token prompt's last-token mark.
// before() then has nothing to allocate or trim. SAVE must not grow the
// checkpoint set by one at every such request, even with a restored history.
void advancing_save_test(const std::filesystem::path& dir) {
    using C = Conversations<Fake>;
    std::filesystem::create_directories(dir);
    make_session(dir, "seed.bin", text(519, 120), 4096);
    for (int count : {0, 1, 3, 6}) {
        auto o = options({});
        o.checkpoints = count;
        o.restore_available = [] { return uint64_t(65536); };
        o.admit = [](size_t) { return false; };
        Fake e;
        e.state = 4096;
        C c(e, o);
        std::string err;
        int64_t n;
        size_t bytes;
        bool touched, published;
        check(c.sideload(dir / "seed.bin", 2560, err, n, bytes, touched) == C::SLoad::ok,
              "an inherited checkpoint seeds the active conversation");
        for (int i = 121; i <= 140; ++i) {
            const auto next = text(519, i);
            const auto from = c.resume(next);
            check(from == i - 1, "the current end remains usable through one-token extensions");
            c.before(from, true);
            e.eval(next.data() + from, 1);
            c.read(next.data() + from, 1);
            c.prompt_was(i);
            std::vector<int64_t> marks;
            check(c.snapshot(dir, "next.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
                  published && !marks.empty() && marks.size() <= (size_t) count + 1 && marks.back() == i &&
                  (!count || (marks.size() >= 2 && marks[marks.size() - 2] == i - 1)),
                  "a new SAVE end does not build an unbounded history");
        }
        check(c.sideload(dir / "next.bin", 2560, err, n, bytes, touched) == C::SLoad::ok &&
              e.holds(text(519, 140)), "the last save still reloads with the same physical capacity");
    }
    for (bool disk : {false, true}) {
        auto o = options(disk ? dir / "cache" : std::filesystem::path{});
        o.park_mib = 1;
        o.checkpoints = 4;
        Fake e;
        C c(e, o);
        const std::vector<int64_t> anchors{100, 200, 300};
        for (int i : {360, 361, 362, 390, 391}) {
            const auto ids = text(518, i);
            const auto at = c.resume(ids, &anchors);
            for (int64_t j = at; j < i; ++j) {
                c.before(j, j == i - 1);
                e.eval(ids.data() + j, 1);
                c.read(ids.data() + j, 1);
            }
            c.prompt_was(i);
            size_t bytes;
            bool published;
            const auto prior = c.save_bytes();
            std::ofstream(dir / "not-dir").put('x');
            check(c.snapshot(dir / "not-dir", "bad.bin", {}, bytes, published) == C::SOut::io &&
                  !published && c.save_bytes() == prior && c.rewind() == i - 1 &&
                  e.holds(text(518, i - 1)), "publication failure does not cache rows or move rewind");
            e.eval(ids.data() + i - 1, 1);
            c.read(ids.data() + i - 1, 1);
            c.prompt_was(i);
            std::vector<int64_t> marks;
            check(c.snapshot(dir, "good.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
                  published && marks == std::vector<int64_t>({100, 200, 300, i - 1, i}) && c.rewind() == i,
                  "both short and long continuations preserve all anchors and the saved end");
        }
        c.leave();
        e.reset();
        check(c.resume(text(518, 392), &anchors) == 391 && e.holds(text(518, 391)),
              "a successful SAVE makes the actual end reusable after parking");
    }
}

void optional_row_failure_test(const std::filesystem::path& dir) {
    using C = Conversations<Fake>;
    const auto ids = text(521, 132);
    bool published, touched;
    size_t bytes;
    {
        Fake e;
        auto o = options({});
        o.fail_blob_at = 4;  // prompt marks 100, 131 and mandatory end 132 succeed first
        C c(e, o);
        go_on_batch(e, c, ids, c.resume(ids));
        check(c.snapshot(dir, "rows.bin", {}, bytes, published) == C::SOut::saved && published &&
              e.holds(ids), "a failed optional SAVE row copy falls back to streaming");
    }
    {
        Fake e;
        auto o = options({});
        o.fail_blob_at = 4;  // all three marks decoded, then the optional row copy fails
        o.restore_available = [] { return uint64_t(1u << 20); };
        C c(e, o);
        std::string err;
        int64_t n;
        check(c.sideload(dir / "rows.bin", 0, err, n, bytes, touched) == C::SLoad::ok &&
              touched && e.holds(ids), "a failed optional RESTORE copy falls back before touching device KV");
    }
}

void replacement_save_test(const std::filesystem::path& dir) {
    using C = Conversations<Fake>;
    const auto a = text(531, 94), b = text(532, 120);
    const auto dst = dir / "active.bin", neighbor = dir / "active.bin.tmp";
    const auto bytes_of = [](const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    make_session(dir, "active.bin", a, 8);
    const auto original = bytes_of(dst);
    Fake e;
    C c(e, options({}));
    go_on_batch(e, c, b, c.resume(b));
    size_t bytes;
    bool published;
    const char* flaw = nullptr;
    const auto prior = c.save_bytes();
    bool interrupted = false;
#ifdef _WIN32
    // A CRT reader without FILE_SHARE_DELETE forces the final replacement to fail.
    FILE* reader = nullptr;
    check(_wfopen_s(&reader, dst.c_str(), L"rb") == 0, "open previous SAVE without delete sharing");
    interrupted = true;
#endif
    const auto interrupt = [&](uint64_t, uint64_t) {
#ifndef _WIN32
        // POSIX keeps the writer's descriptor usable, but its final rename will see ENOENT.
        if (!interrupted) for (const auto& f : std::filesystem::directory_iterator(dir)) {
            if (f.path().extension() == ".tmp") {
                interrupted = std::filesystem::remove(f.path());
                break;
            }
        }
#endif
    };
    const auto result = c.snapshot(dir, "active.bin", interrupt, bytes, published, &flaw);
#ifdef _WIN32
    std::fclose(reader);
#endif
    check(interrupted && result == C::SOut::io && !published && !bytes && flaw &&
          !std::strcmp(flaw, "the session file could not be published"),
          "the final replacement fails after a successful write and close");
    check(!original.empty() && bytes_of(dst) == original && c.save_bytes() == prior && e.holds(b),
          "failed replacement leaves the old SAVE and live session intact");
    const auto restored = [&](const std::vector<int32_t>& ids) {
        Fake r;
        C loaded(r, options({}));
        int64_t n;
        std::string why;
        bool touched;
        return loaded.sideload(dst, 0, why, n, bytes, touched) == C::SLoad::ok && r.holds(ids);
    };
    check(restored(a), "the previous file is still restorable after a failed replacement");
    std::ofstream(neighbor) << "unrelated";
    check(c.snapshot(dir, "active.bin", {}, bytes, published) == C::SOut::saved && published &&
          bytes && restored(b) && bytes_of(neighbor) == "unrelated",
          "retry replaces the old file without clobbering a neighboring temporary");
#ifndef _WIN32
    // A POSIX reader may still hold the old inode after the next SAVE has
    // published a shorter file. Force that interleaving between open and head_ok.
    {
        using File = strata::poly::SessionFile;
        File::Restore in;
        const size_t old_bytes = bytes_of(dst).size();
        check(in.reopen(dst), "open the earlier generation of the SAVE");
        const auto tiny = text(533, 1);
        const auto new_bytes = make_session(dir, "active.bin", tiny, 8);
        check(new_bytes < b.size() * sizeof(int32_t) && restored(tiny) && bytes == new_bytes,
              "a fresh reader sees only the smaller replacement");
        FILE* f = in.file.get();
        check(File::head_ok(dst, f, in.head, in.room) && in.head.n_seq == b.size() &&
              (size_t) in.head.file_bytes == old_bytes, "the old header uses the old file size");
        in.ids_at = (uint64_t) std::ftell(f);
        std::vector<int32_t> seq;
        check(std::fseek(f, (long) (b.size() * sizeof(int32_t)), SEEK_CUR) == 0 && in.index() && in.ids(seq) && seq == b,
              "the old reader can index every record after replacement");
    }
#endif
    std::filesystem::create_directory(dir / "folder.bin");
    check(c.snapshot(dir, "folder.bin", {}, bytes, published) == C::SOut::io &&
          !published && std::filesystem::is_directory(dir / "folder.bin"),
          "a SAVE never deletes an existing directory to replace it with a file");
    for (const auto& f : std::filesystem::directory_iterator(dir))
        check(f.path() == dst || f.path() == neighbor || f.path() == dir / "folder.bin",
              "failed SAVE cleans up only its own stage");
}

void ram_swap_test() {
    using C = Conversations<Fake>;
    Fake e;
    auto o = options({});
    o.park_mib = 1;
    o.park_slots = 1;
    C c(e, o);
    const auto a = text(522, 40000), b = text(523, 40000);
    for (int i = 0; i < 10; ++i) {
        const auto& ids = i % 2 ? a : b;
        const auto at = c.resume(ids);
        check(at == (i < 2 ? 0 : 39999), "the incoming active slot does not consume the parked byte budget");
        go_on_batch(e, c, ids, at);
        check(e.holds(ids) && c.parked() == (i ? 1u : 0u) && c.parked_bytes() <= (1u << 20) &&
              !c.evictions(), "alternating two 640 KiB sessions needs one 1 MiB parking slot, not two");
    }
}

void restored_history_test(const std::filesystem::path& dir) {
    using C = Conversations<Fake>;
    std::filesystem::create_directories(dir);
    const auto ids = text(513, 379);
    const std::vector<int64_t> all{100, 200, 300, 378, 379};
    size_t bytes;
    bool published;
    std::vector<int64_t> marks;
    {
        Fake e;
        auto o = options({});
        o.checkpoints = 4;
        C c(e, o);
        go_on_batch(e, c, ids, c.resume(ids));
        check(c.snapshot(dir, "full.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved && marks == all,
              "old SAVE holds five states");
    }
    for (int count : {0, 1, 4}) {
        auto o = options(dir / "cache");
        o.checkpoints = count;
        o.restore_max_tokens = ids.size();
        o.restore_available = [] { return uint64_t(65536); };
        o.restore_floor_bytes = 2560ULL << 20;
        Fake e;
        C c(e, o);
        std::string err;
        int64_t tokens;
        bool touched;
        check(c.sideload(dir / "full.bin", 2560, err, tokens, bytes, touched) == C::SLoad::ok &&
              c.complete() && e.holds(ids), "a smaller prompt cache does not reject the old active file");
        check(c.snapshot(dir, "copy.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved && marks == all,
              "RESTORE preserves every checkpoint in the stand-alone SAVE");
        auto fork = ids;
        fork[200] ^= 1;
        check(c.resume(fork) == 200 && e.holds({ids.begin(), ids.begin() + 200}),
              "GEN can still use an earlier anchor after the cache setting changed");
    }
}

void auto_compare_test(const std::filesystem::path& dir) {
    using File = strata::poly::SessionFile;
    using K = Conversations<Fake>;
    using Load = K::SLoad;
    using Query = strata::poly::AutoRestore;
    Query q;
    size_t off = 0;
    const auto path = dir / File::from_utf8("auto \xd0\xb0.bin");
    const auto line = std::string("AUTORESTORE 4 22,11,0,9 1,2 ") + File::to_utf8(path);
    check(q.parse(line, 5, off, 23) && q.ids == std::vector<int32_t>{22, 11, 0, 9} &&
          q.anchors == std::vector<int64_t>{1, 2} && File::from_utf8(File::path_argument(line, off)) == path,
          "auto command keeps the entire path and the same points as GEN");
    const std::string picture = "synthetic image.sve";
    const auto cmp = "AUTORESTOREI 11 " + std::to_string(picture.size()) + " " + picture + " 4 22,11,0,9 1,2 " + File::to_utf8(path);
    check(q.parse(cmp, 5, off, 23) && q.pad == 11 && q.picture == picture && q.ids[1] == 11 &&
          File::from_utf8(File::path_argument(cmp, off)) == path, "image comparison preserves both paths and positions");
    check(!q.parse("AUTORESTOREI 3 999 p 2 1,3 - b", 5, off, 23) &&
          !q.parse("AUTORESTOREI 23 1 p 2 1,3 - b", 5, off, 23), "invalid image query must not replace a slot");
    check(q.parse("AUTORESTORE 1 0 - a", 2, off, 1) && q.anchors.empty(), "no anchors");
    check(!q.parse(line, 4, off, 23) && !q.parse(line, 5, off, 22),
          "no replacement when the next GEN cannot start: context exhausted or first token outside vocabulary");
    for (const auto* bad : {"AUTORESTORE 1 1 -", "AUTORESTORE 2 1 - x", "AUTORESTORE 1 1, - x",
                            "AUTORESTORE 5 1,2,3,4,5 - x", "AUTORESTORE 1 -1 - x",
                            "AUTORESTORE 2 1,2 1 x", "AUTORESTORE 4 1,2,3,4 2,1 x",
                            "AUTORESTORE 4 1,2,3,4 2,2 x", "AUTORESTORE 1 2147483648 - x"})
        check(!q.parse(bad, 5, off, 100), "partial or invalid auto command rejected");
    auto o = options(dir / "parked", 1024);
    o.park_mib = 0;
    o.keep_branches = false;
    o.checkpoints = 6;
    auto room = uint64_t(4096) << 20;
    o.restore_available = [&] { return room; };
    const std::vector<int64_t> anchors{1200};
    const auto read = [&](K& k, Fake& e, const auto& ids) {
        const auto n = (int64_t) ids.size();
        const auto from = k.resume(ids, &anchors);
        for (auto i = from; i < n; ++i) {
            k.before(i, i == n - 1);
            e.eval(ids.data() + i, 1);
            k.read(ids.data() + i, 1);
        }
        k.prompt_was(n);
        check(e.holds(ids), "auto comparison never changes generated state");
        return from;
    };
    const auto a = text(3, 2200);
    auto b = text(5, 5001), fork = text(7, 5100);
    std::copy_n(a.begin(), 1200, b.begin());
    std::copy_n(a.begin(), 1200, fork.begin());
    size_t bytes = 0;
    bool published = false;
    {
        Fake e;
        K k(e, o);
        read(k, e, a);
        check(k.snapshot(dir, File::to_utf8(path.filename()), {}, bytes, published) == K::SOut::saved,
              "candidate contains one common 1200-token anchor and a divergent tail");
    }
    Fake e;
    K k(e, o);
    read(k, e, b);
    std::string err;
    int64_t tokens;
    bool touched;
    const auto load = [&](const auto& file) {
        return k.sideload(file, 2560, err, tokens, bytes, touched, &q);
    };
    q = {b, anchors};
    q.ids.push_back(1);
    room = 10000;  // 2200 IDs and the index fit; a full mount does not
    check(load(path) == Load::keep_live && !touched && e.holds(b),
          "the live winner does not need RAM for the entire losing candidate");
    room = uint64_t(4096) << 20;
    check(load(path) == Load::keep_live && !touched && q.live == 5001 && q.candidate == 1200 &&
          e.holds(b) && read(k, e, q.ids) == 5001,
          "a shallow matching auto prefix cannot destroy a deeper live continuation");
    b = q.ids;
    q.ids = fork;
    check(load(path) == Load::keep_live && !touched && q.live == 1200 && q.candidate == 1200 && e.holds(b),
          "tie goes to live");
    q.ids = text(8, 5100);
    check(load(path) == Load::keep_live && !touched && q.live == 0 && q.candidate == 0 && e.holds(b),
          "a stale index pointing at unrelated ids cannot replace live");
    q.ids = a;
    q.ids.push_back(10);
    q.anchors = {1200, 1500};
    check(load(path) == Load::keep_live && !touched && q.live == 1200 && q.candidate == 1200 && e.holds(b),
          "a missing earlier anchor lowers the candidate before comparison");
    q.anchors = anchors;
    const auto broken = dir / "broken.bin";
    std::filesystem::copy_file(path, broken);
    std::filesystem::resize_file(broken, 60);
    check(load(broken) == Load::unreadable && !touched && e.holds(b), "bad candidate keeps live");
    room = 1;
    check(load(path) == Load::no_ram && !touched && e.holds(b), "auto comparison respects physical admission");
    room = uint64_t(4096) << 20;
    check(load(path) == Load::ok && touched && q.live == 1200 && q.candidate == 2200 && e.holds(a),
          "a genuinely deeper file is mounted");
    q.ids = a;
    check(load(path) == Load::keep_live && !touched && q.live == 2199 && q.candidate == 2199,
          "matching the exact prompt still leaves its last token for logits");
    q.ids.push_back(10);
    check(read(k, e, q.ids) == 2200, "GEN uses the deeper file");
}

// A resumed disk leaf is now the active slot, not a second, independently
// parked copy. A switch of the active slot would forget its cold checkpoints.
void auto_backed_test(const std::filesystem::path& dir) {
    using File = strata::poly::SessionFile;
    using K = Conversations<Fake>;
    using Load = K::SLoad;
    enum Trial { control, good, missing, wrong_ids, corrupt, anchor, cancelled, pressure };
    for (const auto trial : {control, good, missing, wrong_ids, corrupt, anchor, cancelled, pressure}) {
        const auto cache = dir / ("parked-" + std::to_string((int) trial));
        const auto parent = cache / "middle.bin";
        const auto path = dir / ("auto-" + std::to_string((int) trial) + ".bin");
        std::filesystem::create_directories(cache);
        make_session(cache, "root.bin", text(35, 1200), 8);
        make_session(cache, "middle.bin", text(35, 2000), 8, "root.bin", 1200);
        make_session(cache, "leaf.bin", text(35, 3000), 8, "middle.bin", 2000);
        make_session(dir, File::to_utf8(path.filename()), text(35, 1200), 8);
        auto o = options(cache);
        o.keep_branches = false;
        uint64_t room = 1u << 20;
        o.restore_available = [&] { return room; };
        Fake e;
        K k(e, o);
        const auto live = text(35, 3500);
        check(k.resume(live) == 3000, "GEN picked the deepest leaf after restart");
        e.eval(live.data() + 3000, 499);
        k.read(live.data() + 3000, 499);
        k.before(3499, true);
        e.eval(live.data() + 3499, 1);
        k.read(live.data() + 3499, 1);
        k.prompt_was(3500);
        check(e.holds(live), "the oldest checkpoints now live only on disk");
        if (trial == missing) std::filesystem::rename(parent, dir / "gone.bin");
        if (trial == wrong_ids || trial == corrupt) {
            uint64_t offset = 0;
            {
                File::Restore in;
                check(in.open(parent, INT64_MAX, true) && in.index(1200, true), "identify the middle record");
                offset = trial == wrong_ids ? in.ids_at : in.records[0].at;
            }
            std::fstream f(parent, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp((std::streamoff) offset);
            const uint64_t bad = UINT64_MAX;   // wrong token IDs or a packed run longer than the state
            f.write(reinterpret_cast<const char*>(&bad), sizeof bad);
            check(f.good(), "the old disk index is no longer sufficient to decide the winner");
        }
        const bool extend = trial == anchor || trial == cancelled;
        strata::poly::AutoRestore query{text(35, extend ? 3501 : 2100), {}};
        if (extend) query.anchors = {2000};
        std::string err;
        int64_t tokens;
        size_t bytes;
        bool touched = false;
        const int64_t expected = extend ? 3500 : 2000;
        if (trial == pressure) room = 1200 * 4 + 2 * sizeof(File::Restore::Entry);
        if (trial != control) {
            const auto code = k.sideload(path, 0, err, tokens, bytes, touched, &query);
            if (trial == pressure) {
                check(code == Load::no_ram && !touched && e.holds(live) && query.live == 0,
                      "index and IDs fit, not the simultaneous disk probe or the fallback payload");
                room = 1u << 20;
            } else if (trial == missing || trial == wrong_ids || trial == corrupt) {
                check(code == Load::ok && touched && query.live == 0 && query.candidate == 1200 &&
                          e.holds(text(35, 1200)) && k.resume(query.ids, &query.anchors) == 1200,
                      "unavailable, stale or corrupt active backing cannot veto a usable autosave");
                continue;
            } else {
                check(code == Load::keep_live && !touched && query.live == expected && query.candidate == 1200 &&
                          e.holds(live), "the active slot can recover a deeper checkpoint from its own chain");
            }
        }
        if (trial == cancelled) {
            check(k.rewind() == 3499 && e.holds(text(35, 3499)), "cancelling after comparison preserves rewind");
            continue;
        }
        check(k.resume(query.ids, &query.anchors) == expected && e.holds(text(35, (int) expected)),
              "auto comparison never reduces the usable active prefix, including a required cold anchor");
    }
}

// Manual SAVE files and server auto-saves both enter here. Use the actual file readers,
// storage modes, and next GEN's resume policy. Only telemetry and the device are simulated.
void restore_tests(const std::filesystem::path& dir, bool disk) {
    using File = strata::poly::SessionFile;
    using Load = Conversations<Fake>::SLoad;
    using Blob = strata::poly::Spill;
    const auto cache = dir / "sessions";
    std::filesystem::create_directories(cache);
    const auto path = dir / "external.bin";
    const auto ids = text(127, 64);
    constexpr size_t state = 4096, row_bytes = 16 * 64;
    const auto file_size = make_session(dir, "external.bin", ids, state);
    std::optional<uint64_t> room;
    auto o = options(disk ? cache : std::filesystem::path{});
    o.park_mib = 8;
    o.restore_available = [&] { return room; };
    std::string err;
    int64_t tokens = 0;
    size_t bytes = 0;
    bool touched = false;
    const auto value = [&](const char* key) {
        const auto i = err.find(key);
        check(i != std::string::npos, key);
        return (uint64_t) std::stoull(err.substr(i + std::strlen(key)));
    };
    {
        Fake e;
        e.state = state;
        Conversations<Fake> c(e, o);
        const auto load = [&](int64_t floor) { return c.sideload(path, floor, err, tokens, bytes, touched); };
        check(load(0) == Load::no_ram && !touched && err.find("available=unknown") != std::string::npos,
              "unknown telemetry refuses before allocating a record index");
        room = 512;
        check(load(1) == Load::no_ram && !touched && err.find("not enough RAM") != std::string::npos,
              "a real physical shortfall keeps the server auto-save");
        const auto resident = value("resident="), peak = value("peak="), temp = value("temporary=");
        const uint64_t index = 2 * sizeof(File::Restore::Entry);
        // The incompressible 4 KiB mark is larger than a rows record. It is not a second row
        // buffer. Both packed records are single literals with an eight-byte length header.
        const uint64_t decoder = state + 8;
        check(file_size == 56 + 4 * ids.size() + 24 + decoder + 40 + row_bytes + 8 &&
              value("file=") == file_size && value("marks=") == state && value("decoder=") == decoder &&
              value("rows=") == 0 && value("row_buffer=") == row_bytes &&
              value("index=") == index && value("available=") == 512 && value("growth_floor=") == (1u << 20),
              "packed and unpacked budgets name actual allocations, not file size");
        struct Mark { int64_t pos; std::shared_ptr<const Blob> b; };
        check(resident == state + sizeof(Mark) + sizeof(Blob) + 4 * ids.size() &&
              temp == index + decoder + row_bytes && peak == temp + resident &&
              value("growth=") == resident && value("retiring=") == 0,
              "exact declared buffers for a cold restore, with and without a session directory");
        room = peak;
        check(load(1) == Load::ok && touched && err.empty() && e.holds(ids) && tokens == (int64_t) ids.size(),
              "a cold active session can use the reserve at exact physical capacity");
        room = peak - 1;
        check(load(2560) == Load::no_ram && !touched && e.holds(ids) && value("growth=") == 0 &&
              value("retiring=") == resident && err.find("physical peak") != std::string::npos,
              "cannot credit outgoing buffers to peak while they are still live");
        ++*room;
        check(load(2560) == Load::ok && e.holds(ids),
              "a no-growth replacement below the floor can use every available buffer byte");
    }
    {
        Fake e;
        e.state = state;
        Conversations<Fake> c(e, o);
        const auto a = text(208, 310), b = text(209, 330), live = text(210, 350);
        for (const auto* v : {&a, &b, &live}) go_on_batch(e, c, *v, c.resume(*v));
        const auto held = c.parked_bytes(), count = c.parked(), evictions = c.evictions();
        check(count == 2 && (disk ? files_in(cache) == 2 : held > 0),
              "a current chat and two independent parked conversations");
        room = 512;
        check(c.sideload(path, 2560, err, tokens, bytes, touched) == Load::no_ram &&
              !touched && !tokens && c.seq() == live && e.holds(live) && c.parked() == count &&
              c.parked_bytes() == held && c.evictions() == evictions && (!disk || files_in(cache) == 2),
              "a refused external restore preserves live and all parked RAM/disk state");
        auto next = live;
        next.push_back(81);
        check(c.resume(next) == (int64_t) live.size(), "live KV is still directly reusable");
        room = 1u << 18;   // the smaller parked candidate physically fits below the external RESTORE floor
        const auto at = c.resume(a);
        check(at == (int64_t) a.size() - 1, "next GEN finds the parked prefix without a directory rescan");
        go_on_batch(e, c, a, at);
        check(e.holds(a), "resumed parked prefix remains bit-exact");
        room = uint64_t(1) << 28;
        const std::vector<int64_t> anchors{201};
        c.resume(a, &anchors);
        check(c.sideload(path, 0, err, tokens, bytes, touched) == Load::ok && e.holds(ids),
              "a later admitted restore replaces the live conversation");
        bool published = false;
        check(c.snapshot(dir, "after.bin", {}, bytes, published) == Conversations<Fake>::SOut::saved,
              "SAVE after RESTORE does not inherit the outgoing semantic requirement");
        const auto other = c.resume(b);
        check(other == (int64_t) b.size() - 1, "the other parked conversation survived even a successful RESTORE");
        go_on_batch(e, c, b, other);
        check(e.holds(b), "the second parked chat restores exactly");
    }
}

// V2 raw rows: the first block has a wider original stride than the retained prefix. A later
// block and a checkpoint beyond row coverage must not be copied or counted as working space.
void raw_restore_test(const std::filesystem::path& dir) {
    using File = strata::poly::SessionFile;
    using Load = Conversations<Fake>::SLoad;
    const auto path = dir / "old-raw.bin";
    auto ids = text(912, 256);
    Fake e;
    e.eval(ids.data(), 80);
    const uint64_t first = e.h;
    e.eval(ids.data() + 80, 176);
    std::vector<uint8_t> head(112 * 16), tail(156 * 16);
    e.save_rows(0, 112, head.data());
    e.save_rows(100, 156, tail.data());
    {
        std::ofstream f(path, std::ios::binary);
        const auto put = [&](uint64_t u) { f.write((const char*) &u, sizeof u); };
        f.write((const char*) &File::kMagic, 4);
        f.write((const char*) &File::kVersion, 4);
        put(ids.size()); put(ids.size()); put(8); put(16); put(2); put(2);
        f.write((const char*) ids.data(), 4 * ids.size());
        put(80); put(8); put(first);
        put(256); put(8); put(e.h);
        put(0); put(112); put(100); put(head.size());
        f.write((const char*) head.data(), head.size());
        put(100); put(156); put(100); put(tail.size());
        f.write((const char*) tail.data(), tail.size());
        check((bool) f, "old raw session fixture");
    }
    auto continued = ids;
    continued.push_back(13);
    ids.resize(80);
    {
        Fake cold;
        Conversations<Fake> c(cold, options(dir));
        check(c.resume(continued) == 80 && cold.holds(ids),
              "a legacy parked tail beyond its row coverage cannot mask an earlier valid state");
    }
    for (bool disk : {false, true}) {
        auto o = options(disk ? dir / "old-cache" : std::filesystem::path{});
        uint64_t room = 512;
        o.restore_available = [&] { return room; };
        Conversations<Fake> c(e, o);
        std::string err;
        int64_t n = 0;
        size_t bytes = 0;
        bool touched = false;
        check(c.sideload(path, 0, err, n, bytes, touched) == Load::no_ram && !touched &&
              err.find("marks=8 ") != std::string::npos && err.find("decoder=0 ") != std::string::npos &&
              err.find("row_buffer=1792 ") != std::string::npos,
              "raw stride uses count, not keep, skips later rows and no packed buffer");
        room = 8192;
        check(c.sideload(path, 0, err, n, bytes, touched) == Load::ok && n == 80 && c.seq() == ids && e.holds(ids),
              "restored prefix, KV, and mark all stop at the deepest row-covered state");
    }
}
// An invalid run at the end of a packed multi-record file is still a normal refusal,
// not a partially applied KV. A genuine failure of a device write is different.
void late_restore_test(const std::filesystem::path& dir) {
    using File = strata::poly::SessionFile;
    using Load = Conversations<Fake>::SLoad;
    std::filesystem::create_directories(dir);
    const auto ids = text(622, 200);
    Fake source;
    source.eval(ids.data(), 200);
    uint8_t mark[8], a[1600], b[1600];
    source.save_state(mark);
    source.save_rows(0, 100, a);
    source.save_rows(100, 100, b);
    check(File::write_stream(dir, "ok.bin", 200, 8, 16, ids, {{200, File::part_of(mark, 8)}},
                             {{0, 100, 100, File::part_of(a, sizeof a)},
                              {100, 100, 100, File::part_of(b, sizeof b)}}), "two rows blocks fixture");
    const auto good = dir / "ok.bin", bad = dir / "bad.bin";
    std::filesystem::copy_file(good, bad);
    {
        File::Restore fixture;
        check(fixture.open(good, 200) && fixture.index() && fixture.rows == 2, "locate last packed block");
        std::fstream f(bad, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp((std::streamoff) fixture.row(1).at);
        const uint64_t bad_run = UINT64_MAX;
        f.write((const char*) &bad_run, sizeof bad_run);
        check((bool) f, "damaged last packed run fixture");
    }
    for (bool disk : {false, true}) for (bool full : {false, true}) for (bool automatic : {false, true}) {
        auto o = options(disk ? dir / ("cache-" + std::to_string(full) + std::to_string(automatic)) :
                                    std::filesystem::path{}, 1);
        o.park_mib = 8;
        int phases = 0;
        o.restore_wait = [&](const char*, uint64_t) { ++phases; };
        Fake e;
        Conversations<Fake> c(e, o);
        auto live = text(97, 130);
        go_on_batch(e, c, live, c.resume(live));
        strata::poly::AutoRestore query;
        query.ids = ids;
        query.ids.push_back(1);
        auto* q = automatic ? &query : nullptr;
        if (full) {
            c.full_prompt_was(live.size());
            check(c.full_end() == (int64_t)live.size(), "outgoing live full state ready for optional park");
        }
        std::string err;
        int64_t n;
        size_t bytes;
        bool touched = false;
        check(c.sideload(bad, 0, err, n, bytes, touched, q) == Load::unreadable && !touched &&
              c.seq() == live && e.holds(live) && phases == 0 && !c.parked(), "last malformed block is refused before the first GPU write");
        bool threw = false;
        e.fail_device_write = true;
        try { c.sideload(good, 0, err, n, bytes, touched, q); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw && touched && phases == (full && automatic ? 2 : 0), "a device error is fatal, not an ordinary, reversible refusal");
    }
}

// A RAM branch shares both its parents' checkpoints and their row payloads. None
// of those payloads is released just because a RESTORE replaces the active branch.
void shared_restore_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    Fake e;
    e.state = 4096;
    auto o = options({});
    o.park_mib = 8;
    o.checkpoints = 6;
    o.restore_available = [] { return uint64_t(512); };
    Conversations<Fake> c(e, o);
    const auto original = text(115, 300);
    go_on_batch(e, c, original, c.resume(original));
    size_t bytes = 0;
    bool published = false;
    check(c.snapshot(dir, "full.bin", {}, bytes, published) == Conversations<Fake>::SOut::saved,
          "RAM branch has an original row blob");
    auto fork = original;
    fork[200] ^= 1;
    check(c.resume(fork) == 200 && c.parked() == 1, "interior RAM branch still shares its base");
    make_session(dir, "incoming.bin", text(117, 128), e.state);
    std::string err;
    int64_t tokens;
    bool touched;
    const auto verdict = c.sideload(dir / "incoming.bin", 1, err, tokens, bytes, touched);
    struct Mark { int64_t pos; std::shared_ptr<const strata::poly::Spill> state; };
    struct Rows { std::shared_ptr<const strata::poly::Spill> data; int64_t first, count, keep; };
    const size_t credit = 200 * sizeof(int32_t) + 2 * sizeof(Mark) + sizeof(Rows);
    check(verdict == Conversations<Fake>::SLoad::no_ram && !touched &&
          err.find("physical peak") != std::string::npos &&
          err.find("retiring=" + std::to_string(credit) + " ") != std::string::npos,
          "retiring excludes shared row and state payloads, even when they outweigh the new session");
    check(c.resume(original) == 299 && e.holds({original.begin(), original.end() - 1}),
          "a refused RESTORE leaves shared branch and original row data intact");
}

// A parked conversation can have many more historical marks than a live prompt
// cache has slots. Early reuse must neither pull every state into RAM nor shrink
// the registered original when protecting a branch.
void bounded_fallback_test(const std::filesystem::path& dir) {
    const auto cache = dir / "sessions";
    std::filesystem::create_directories(cache);
    std::string parent;
    for (int i = 1; i <= 8; ++i) {
        const auto name = "hop" + std::to_string(i) + ".bin";
        make_session(cache, name, text(222, 64 * i), 4096, parent, 64 * (i - 1));
        parent = name;
    }
    Fake e;
    e.state = 4096;
    auto o = options(cache);
    o.checkpoints = 3;
    o.fail_blob_at = 4;
    Conversations<Fake> c(e, o);
    const auto early = text(222, 194), full = text(222, 513);
    const std::vector<int64_t> anchors{64, 128};
    check(c.resume(early, &anchors) == 192 && e.holds(text(222, 192)),
          "a short branch does not allocate historical states past the selected checkpoint");
    check(c.parked() == 1, "original chain remains available when a short branch takes the engine");
    check(c.resume(full) == 192 && e.holds(text(222, 192)),
          "a failed fourth state allocation can fall back to the live branch");
    check(c.resume(full) == 512 && e.holds(text(222, 512)),
          "the next GEN still knows the original deep mark and can retry it");
}

void pressure_fallback_test(const std::filesystem::path& dir) {
    const auto cache = dir / "sessions";
    std::filesystem::create_directories(cache);
    make_session(cache, "deep.bin", text(231, 1024), 4096);
    make_session(cache, "short.bin", text(231, 64), 4096);
    Fake e;
    e.state = 4096;
    auto o = options(cache);
    uint64_t room = 12500;   // one small row buffer + state + decoder; not a 16 KiB row record
    o.restore_available = [&] { return room; };
    Conversations<Fake> c(e, o);
    const auto ids = text(231, 1100);
    check(c.resume(ids) == 64 && e.holds(text(231, 64)) && c.parked() == 1,
          "GEN retries a second candidate when the first row buffer would not fit");
    room = 1u << 20;
    check(c.resume(ids) == 1024 && e.holds(text(231, 1024)),
          "GEN retries the deeper registered candidate when physical memory recovers");
}

// The unneeded, dense parent mark would require a 4 KiB decoder. The
// active sparse child and all rows need only about 1 KiB of decoder.
void optional_decoder_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    make_session(dir, "root.bin", text(234, 64), 4096);
    make_session(dir, "child.bin", text(234, 128), 4096, "root.bin", 64, true);
    auto o = options(dir);
    o.restore_floor_bytes = 1u << 20;
    o.restore_available = [] { return uint64_t(8192); };
    Fake e;
    e.state = 4096;
    Conversations<Fake> c(e, o);
    check(c.resume(text(234, 129)) == 128 && c.complete() && e.holds(text(234, 128)),
          "an optional decoder cannot block the disk prompt-end checkpoint");
}

// Failure while warming older checkpoints is not failure to load the
// requested prefix. A malformed record, by contrast, must still be rejected.
void optional_blob_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    make_session(dir, "root.bin", text(535, 64), 4096);
    make_session(dir, "child.bin", text(535, 128), 4096, "root.bin", 64);
    auto o = options(dir);
    o.fail_blob_at = 2;  // the required prompt end must get the first allocation
    const auto request = text(535, 129);
    for (bool corrupt : {false, true}) {
        Fake e;
        e.state = 4096;
        Conversations<Fake> c(e, o);
        if (corrupt) {   // damage after registration, before materialization
            std::fstream f(dir / "root.bin", std::ios::in | std::ios::out | std::ios::binary);
            const uint64_t bad = UINT64_MAX;
            f.seekp((std::streamoff) (56 + 64 * sizeof(int32_t) + 24));
            f.write(reinterpret_cast<const char*>(&bad), sizeof bad);
            check((bool) f, "the failed optional copy must still validate its packed ancestor");
        }
        const auto at = c.resume(request);
        if (!corrupt) {
            check(at == 128 && c.rewind() == 128 && e.holds(text(535, 128)),
                  "an optional allocation cannot veto a mandatory GEN checkpoint");
        } else {
            check(!at && c.parked() == 1 && !c.parked_bytes() && e.holds({}),
                  "an optional allocation failure never hides corrupt ancestor data");
        }
    }
}

// Switching between warm disk slots of equal size must not charge the floor
// for the incoming checkpoint's entry without retiring the outgoing entry too.
void equal_swap_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    auto o = options(dir);
    o.park_slots = 2;
    o.restore_floor_bytes = 1u << 20;
    uint64_t room = 2u << 20;
    o.restore_available = [&] { return room; };
    Fake e;
    e.state = 4096;
    Conversations<Fake> c(e, o);
    for (int i = 0; i < 5; ++i) {
        const auto ids = text(500 + i % 2, 65);
        if (i == 4) room = 65536;  // physically fits the swap, but no lasting growth
        const auto at = c.resume(ids);
        check(at == (i < 2 ? 0 : 64), "a no-growth disk swap keeps its prompt-end reuse below the floor");
        go_on_batch(e, c, ids, at);
        check(e.holds(ids), "the swapped disk slot has exact KV and recurrent state");
    }
    check(files_in(dir) == 2 && !c.evictions(), "alternating warm slots does not duplicate or evict files");
}

// Only the latest markers were made resident. Rewinding the active slot
// must budget the prefix it will keep, not the old suffix as well.
void active_rewind_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    make_session(dir, "root.bin", text(65, 64), 4096);
    make_session(dir, "part.bin", text(65, 128), 4096, "root.bin", 64);
    make_session(dir, "leaf.bin", text(65, 192), 4096, "part.bin", 128);
    auto o = options(dir);
    o.restore_floor_bytes = 1u << 20;
    uint64_t room = 0;
    o.restore_available = [&] { return room; };
    const auto full = text(65, 193);
    const std::vector<int64_t> anchor{64};
    for (bool branch : {false, true}) {
        for (int target : {64, 128, 192}) {
            Fake e;
            e.state = 4096;
            o.keep_branches = branch;
            Conversations<Fake> c(e, o);
            room = 2u << 20;
            const auto first = c.resume(full);
            check(first == 192, "active rewind starts with the latest two disk marks");
            go_on_batch(e, c, full, first);
            room = 65536;
            const auto ids = text(65, target + 1);
            // 64: two states replaced by one. 128: one surviving state,
            // one retired suffix. 192: the old 128 gives way to the anchor.
            check(c.resume(ids, &anchor) == target && e.holds(text(65, target)),
                  "active rewind reuses the requested prefix below the floor");
            c.before(target, true);
            e.eval(ids.data() + target, 1);
            c.read(ids.data() + target, 1);
            c.prompt_was(target + 1);
            check(e.holds(ids) && c.resume(ids, &anchor) == target && e.holds(text(65, target)),
                  "the new anchor and prompt end remain immediately reusable");
            if (branch && target < 192)
                check(c.resume(full) == 192 && e.holds(text(65, 192)),
                      "the original active suffix stays recoverable from disk");
            check(files_in(dir) == 3 && !c.evictions(), "rewind adds no duplicate or unwanted eviction");
        }
    }
    Fake e;
    e.state = 4096;
    Conversations<Fake> c(e, o);
    room = o.restore_floor_bytes + 5000;  // room to retain only one state
    check(c.resume(full) == 192, "one active disk mark before a rewind");
    room = 65536;
    check(c.resume(text(65, 129), &anchor) == 128 && e.holds(text(65, 128)),
          "two required states can replace one below the parking floor");
    room = 2u << 20;
    check(c.resume(full) == 192 && e.holds(text(65, 192)), "a rewind preserved the original");
}

// The previous anchor can be neither in the suffix nor requested any more.
// Replace the whole warm set at constant size, both at the slot limit and
// when physical memory permits staging but the floor permits no growth.
void rotating_anchors_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::string parent;
    for (int i = 1; i <= 8; ++i) {
        const auto name = std::to_string(i) + ".bin";
        make_session(dir, name, text(66, 64 * i), 4096, parent, 64 * (i - 1));
        parent = name;
    }
    auto o = options(dir);
    o.restore_floor_bytes = 1u << 20;
    uint64_t room = 0;
    o.restore_available = [&] { return room; };
    const auto full = text(66, 513);
    const std::vector<int64_t> old{64}, moved{128, 192}, three{64, 128, 192};
    Fake e;
    e.state = 4096;
    for (int count : {3, 6}) for (bool branch : {false, true}) for (int target : {256, 448}) {
        for (bool loan : {false, true}) {
            o.checkpoints = count;
            o.keep_branches = branch;
            Conversations<Fake> c(e, o);
            room = o.restore_floor_bytes + 13000;  // warm exactly 64, 448 and 512
            check(c.resume(full, &old) == 512 && e.holds(text(66, 512)), "warm three disk states");
            c.before(512, true);
            e.eval(full.data() + 512, 1);
            c.read(full.data() + 512, 1);
            c.prompt_was(513);
            const auto ids = text(66, target + (loan ? 2 : 1));
            const auto& anchors = loan ? three : moved;
            room = 65536;
            check(c.resume(ids, &anchors) == target && e.holds(text(66, target)),
                  "moving both anchors and the target needs no lasting growth");
            if (loan) {
                // Three anchors leave no lasting room for an additional target.
                check(!c.rewind() && c.parked() == 1, "cancel returns the loan and keeps one registration");
            } else {
                c.before(target, true);
                e.eval(ids.data() + target, 1);
                c.read(ids.data() + target, 1);
                c.prompt_was(target + 1);
                room = 0;
                check(c.resume(ids, &anchors) == target && e.holds(text(66, target)),
                      "both new anchors and prompt end are warm without reading disk");
            }
            room = 2u << 20;
            const auto& retry = branch ? full : ids;
            const int expected = branch ? 512 : target;
            check(c.resume(retry) == expected && e.holds(text(66, expected)) &&
                  files_in(dir) == 8 && !c.evictions(), "the original or the active branch retries exactly");
        }
    }

    // The old file has a state at 320, but after a fork at 256 that
    // position on the new branch is private. Keep it when fetching anchor 128.
    o.checkpoints = 6;
    o.keep_branches = false;
    Conversations<Fake> c(e, o);
    room = o.restore_floor_bytes + 9000;
    auto fork = text(66, 385);
    fork[256] ^= 1;
    check(c.resume(fork, &old) == 256 && e.holds(text(66, 256)), "fork with only 64 and 256 warm");
    for (int first : {256, 320, 384}) {
        const int n = first == 384 ? 1 : 64;
        c.before(first, true);
        e.eval(fork.data() + first, n);
        c.read(fork.data() + first, n);
    }
    c.prompt_was(385);
    room = 65536;
    const std::vector<int64_t> required{64, 128, 256};
    check(c.resume(fork, &required) == 384 && e.holds({fork.begin(), fork.begin() + 384}),
          "a required anchor can join the active state without replaying the branch");
    room = 0;
    fork.resize(321);
    check(c.resume(fork) == 320 && e.holds({fork.begin(), fork.begin() + 320}),
          "a private same-position checkpoint beyond the fork is still warm and exact");
}

void loan_and_anchor_test(const std::filesystem::path& dir) {
    const auto cache = dir / "sessions";
    std::filesystem::create_directories(cache);
    make_session(cache, "root.bin", text(251, 64), 4096);
    auto o = options(cache);
    o.restore_floor_bytes = 1u << 20;
    o.restore_available = [] { return uint64_t(12500); };
    {
        Fake e;
        e.state = 4096;
        Conversations<Fake> c(e, o);
        const auto ids = text(251, 120);
        const std::vector<int64_t> anchors{64};
        check(c.resume(ids, &anchors) == 64 && c.complete() && c.rewind() == 64 && e.holds(text(251, 64)),
              "a required anchor remains usable for rewind even below the floor");
        c.leave();
        e.reset();
        check(c.parked() == 1 && !c.parked_bytes(), "a parked anchor is disk-backed again");
        check(c.resume(ids) == 64 && e.holds(text(251, 64)) && !c.complete(),
              "below the floor a transient non-anchor only needs physical room and is not retained");
        e.eval(ids.data() + 64, 12);   // a partially executed read, not committed to the sequence
        check(!c.rewind() && !e.at && c.seq().empty() && c.parked() == 1 && !c.parked_bytes(),
              "cancelled transient restore returns only its disk registration");
        check(c.resume(ids) == 64 && e.holds(text(251, 64)), "cancelled transient disk restore must retry");
        e.eval(ids.data() + 64, 12);
        c.read(ids.data() + 64, 12);   // a completed piece before the first new checkpoint
        c.leave();
        e.reset();
        check(c.resume(ids) == 64 && e.holds(text(251, 64)) && !c.complete(),
              "yielding a borrowed prefix preserves just the backed rows");
        check(!c.resume(text(252, 10)) && c.parked() == 1 && !c.evictions() && files_in(cache) == 1,
              "switching away from a loan needs neither a new file nor an extra slot");
        check(c.resume(ids) == 64 && e.holds(text(251, 64)), "switched transient disk restore must retry");
        go_on_batch(e, c, ids, 64);
        check(e.holds(ids), "a transient state suffices for exact continuation");
    }
    for (int i = 2; i <= 4; ++i) {
        const auto name = "part" + std::to_string(i) + ".bin";
        const auto parent = i == 2 ? "root.bin" : "part" + std::to_string(i - 1) + ".bin";
        make_session(cache, name, text(251, 64 * i), 4096, parent, 64 * (i - 1));
    }
    o.restore_available = [] { return uint64_t(65536); };
    const auto ids = text(251, 300);
    const std::vector<int64_t> anchors{64, 128, 192};
    {
        Fake e;
        e.state = 4096;
        auto one = o;
        one.park_slots = 1;
        one.restore_available = [] { return uint64_t(1u << 16); };
        Conversations<Fake> c(e, one);
        check(c.resume(text(251, 170)) == 128 && e.holds(text(251, 128)) && !c.complete(),
              "a short disk branch borrows its target from the only registered conversation");
        c.rewind();
        check(c.parked() == 1 && !c.evictions() && !c.parked_bytes() &&
              c.resume(ids) == 256 && e.holds(text(251, 256)) && !c.complete(),
              "cancelling a short loan does not replace the only registered longer branch");
    }
    {
        Fake e;
        e.state = 4096;
        auto one = o;
        one.park_slots = 1;
        Conversations<Fake> c(e, one);
        // Here the target is retained: it is exactly the prompt-end checkpoint.
        // Reading the final token adds no new mark, so a switch should not put
        // a duplicate of the same file in the slot holding the longer original.
        const auto short_ids = text(251, 129);
        check(c.resume(short_ids) == 128 && c.complete() && e.holds(text(251, 128)),
              "a retained disk branch fits the one-slot cache");
        c.before(128, true);
        e.eval(short_ids.data() + 128, 1);
        c.read(short_ids.data() + 128, 1);
        c.prompt_was(129);
        check(!c.resume(text(252, 10)) && c.parked() == 1 && !c.evictions() && files_in(cache) == 4,
              "an unchanged retained prefix must not evict its registered original");
        check(c.resume(ids) == 256 && e.holds(text(251, 256)),
              "switching from an unchanged retained prefix preserves deeper reuse");
    }
    for (int count : {4, 3}) {
        o.checkpoints = count;
        Fake e;
        e.state = 4096;
        Conversations<Fake> c(e, o);
        check(c.resume(ids, &anchors) == 256 && e.holds(text(251, 256)),
              "three mandatory states plus a possibly transient target permit exact reuse");
        if (count == 3) {
            c.rewind();
            check(c.resume(ids, &anchors) == 256 && e.holds(text(251, 256)),
                  "a cancelled target stays indexed even when earlier anchors were retained");
        }
        e.eval(ids.data() + 256, 43);
        c.read(ids.data() + 256, 43);
        c.before(299, true);
        e.eval(ids.data() + 299, 1);
        c.read(ids.data() + 299, 1);
        c.prompt_was(300);
        bool published = false;
        size_t bytes = 0;
        const char* flaw = nullptr;
        std::vector<int64_t> written;
        const auto out = c.snapshot(dir, "after.bin", {}, bytes, published, &flaw, &written);
        if (count == 4) {
            check(out == Conversations<Fake>::SOut::saved && published &&
                  written == std::vector<int64_t>({64, 128, 192, 299, 300}),
                  "with exactly enough cache the three anchors survive through SAVE");
        } else {
            check(out == Conversations<Fake>::SOut::checkpoint && !published && flaw &&
                  std::strstr(flaw, "--prompt-cache") && files_in(cache) == 4,
                  "undersized prompt cache reports the limit and preserves disk states");
        }
    }
}

void shorter_context_test(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    make_session(dir, "root.bin", text(241, 400), 8);
    auto branch = text(241, 128);
    branch[65] ^= 1;
    make_session(dir, "branch.bin", branch, 8, "root.bin", 64);
    auto o = options(dir);
    o.restore_max_tokens = 200;
    Fake e;
    Conversations<Fake> c(e, o);
    auto request = branch;
    request.push_back(42);
    check(c.resume(request) == 128 && e.holds(branch),
          "a shorter model window still permits a valid branch of a longer ancestor");
}

void fallback_test(const std::filesystem::path& dir) {
    const auto cache = dir / "sessions";
    std::filesystem::create_directories(cache);
    auto a = text(216, 64), b = text(216, 128), continued = text(216, 220);
    make_session(cache, "root.bin", a, 8);
    make_session(cache, "delta.bin", b, 8, "root.bin", 64);
    auto o = options(cache);
    o.checkpoints = 6;
    Fake e;
    Conversations<Fake> c(e, o);
    const std::vector<int64_t> desired{64, 170};
    check(c.parked() == 1, "the continuation is the sole indexed leaf");
    const auto path = cache / "delta.bin";
    std::filesystem::rename(path, dir / "offline.bin");
    check(c.resume(continued, &desired) == 0 && c.parked() == 1,
          "a temporarily unavailable delta stays registered");
    std::filesystem::rename(dir / "offline.bin", path);
    check(c.resume(continued, &desired) == 128 && e.holds(b),
          "the inherited checkpoint permits deepest semantic reuse after restart");
    const auto read = [&](int64_t start, int64_t end) {
        c.before(start, start == 219);
        e.eval(continued.data() + start, end - start);
        c.read(continued.data() + start, end - start);
    };
    read(128, 170);
    read(170, 219);
    read(219, 220);
    c.prompt_was(220);
    std::filesystem::rename(path, dir / "offline.bin");
    size_t bytes = 0;
    bool published = false;
    std::vector<int64_t> written;
    check(c.snapshot(dir, "continued.bin", {}, bytes, published, nullptr, &written) ==
              Conversations<Fake>::SOut::saved && published && written == std::vector<int64_t>({64, 170, 219, 220}),
          "SAVE uses new live marks and inherited anchors, not the stale parking file");
    check(c.resume(continued, &desired) == 219 && e.holds({continued.begin(), continued.end() - 1}),
          "a repeated GEN uses live marks even while the old file is offline");
    std::filesystem::rename(dir / "offline.bin", path);
    Fake cold;
    Conversations<Fake> external(cold, options({}));
    std::string err;
    int64_t tokens = 0;
    bool touched = false;
    check(external.sideload(dir / "continued.bin", 0, err, tokens, bytes, touched) ==
          Conversations<Fake>::SLoad::ok && tokens == 220 && cold.holds(continued),
          "the SAVE produced after a GEN fallback is a complete, bit-exact stand-alone RESTORE");
}

// Two independent rendered token streams take turns. Drive the real checkpoint scheduler,
// disk parking and manual SAVE -> RESTORE, not a prediction of the planner's hit count.
void fixed_milestones(const std::filesystem::path& root, int cap, bool disk) {
    auto o = options(disk ? root / "park" : std::filesystem::path{});
    o.checkpoints = cap;
    o.park_mib = 32;
    std::filesystem::create_directories(root);
    Fake e;
    Conversations<Fake> c(e, o);
    auto src = text(3127, 3000), other = text(431, 3000);
    std::copy_n(src.begin(), 3, other.begin());
    auto end = [](int m) { return 70 + 90*m; };
    auto points = [&](int m) {
        std::vector<int64_t> p{end(m), 27};
        int f = m-m%5;
        if (f && f != m) p.push_back(end(f));
        if (f > 5 && m%5 < 3) p.push_back(end(f-5));
        p.resize(std::min<size_t>(p.size(), cap-1));
        std::sort(p.begin(),p.end());
        return p;
    };
    auto read = [&](const std::vector<int32_t>& ids, const std::vector<int64_t>& p) {
        auto at = c.resume(ids, &p);
        const int64_t n = ids.size();
        for (int64_t i = at; i < n;) {
            bool last = i == n-1;
            auto m = last ? 1 : n-1-i;
            c.before(i,last);
            std::vector<std::pair<int64_t, uint8_t*>> due;
            c.inside(i,m,due);
            int64_t done = 0;
            for (const auto& d : due) {
                e.eval(ids.data()+i+done, d.first-done);
                done = d.first;
                if (d.second) e.save_state(d.second);
            }
            e.eval(ids.data()+i+done,m-done);
            c.read(ids.data()+i,m);
            i += m;
        }
        c.prompt_was(n, true);
        check(e.holds(ids), "each alternating request matches the independently computed cold state and KV");
        return at;
    };
    for (int m=1; m<=16; ++m) {
        auto p=points(m);
        const int n=end(m)+35;
        for (auto family : {&src, &other}) {
            std::vector<int32_t> ids(family->begin(), family->begin()+n);
            const auto at=read(ids,p);
            check(m == 1 ? at == 0 : at >= end(m-1)+34,
                  "promotion/overlap never forces an unchanged context back to an early old mark");
            std::vector<int64_t> marks;
            std::size_t bytes; bool published;
            const char* name=family==&src ? "a.bin" : "b.bin";
            auto expected=p; expected.push_back(n-1); expected.push_back(n);
            check(c.snapshot(root,name,{},bytes,published,nullptr,&marks)==Conversations<Fake>::SOut::saved &&
                  published && expected==marks, "manual SAVE has all physical semantic marks and both real ends");
            std::vector<int64_t> automatic;
            check(c.snapshot(root,"auto.bin",{},bytes,published,nullptr,&automatic,true)==Conversations<Fake>::SOut::saved &&
                  published && std::equal(automatic.begin(),automatic.end(),expected.begin(),expected.end()-1) &&
                  e.holds(ids), "automatic SAVE has exactly the active requested points and prompt end, live state unchanged");
            if (family==&src && (m==12 || m==13)) {
                Fake r; Conversations<Fake> restarted(r,o);
                int64_t tokens; std::string err; bool touched;
                check(restarted.sideload(root/name,0,err,tokens,bytes,touched)==Conversations<Fake>::SLoad::ok,
                      "fresh process opened standalone milestone file");
                int rewind=cap>=5 && m==12 ? end(5) : end(10);
                ids.resize(rewind); ids.push_back(-99);
                check(restarted.resume(ids)==rewind && r.holds(restarted.seq()),
                      "fork uses exact persisted checkpoint with its correct original rows");
            }
        }
    }
}

// A one-shot borrows the same already-evaluated history without requesting
// any new semantic marks. Its idle file is prompt-only, but the live anchors
// must survive for the very next regular swipe (with no other slot or file).
void milestone_one_shot(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    auto o = options({}); o.park_mib = 0; o.checkpoints = 5;
    Fake e; Conversations<Fake> c(e, o);
    const auto ids = text(809, 300);
    const std::vector<int64_t> anchors{20,80,170}, empty, hints{20,80,135,170};
    const auto run = [&](const auto& wanted, const auto& retain) {
        const auto at = c.resume(ids, &wanted);
        for (auto i = at; i < (int64_t)ids.size(); ++i) {
            c.before(i, i == 299);
            e.eval(ids.data()+i,1);
            c.read(ids.data()+i,1);
        }
        c.prompt_was(300,true,&retain);
        check(e.holds(ids), "one-shot sequence kept exact KV");
        return at;
    };
    check(run(anchors, empty)==0 && run(empty,hints)==299, "absent optional 135 never forces a rewind");
    size_t bytes; bool published; std::vector<int64_t> marks;
    check(c.snapshot(dir,"oneshot.bin",{},bytes,published,nullptr,&marks,true)==Conversations<Fake>::SOut::saved
          && marks==std::vector<int64_t>{299}, "one-shot wrote only the prompt end, no optional or phantom anchor");
    check(run(anchors,empty)==299, "regular swipe after one-shot reuses real R/F/L rather than replaying from zero");
    check(c.resume(ids,&hints)==80, "an absent optional hint was not manufactured");
}

// A one-shot extends an exact full-cap prompt instead of swiping the same end.
void milestone_one_shot_extended() {
    const auto full = text(809, 350);
    const std::vector<int64_t> all{20, 80, 170, 230}, empty;
    for (int cap = 1; cap <= 6; ++cap) {
        auto o = options({});
        o.park_mib = 0;
        o.checkpoints = cap;
        Fake e;
        Conversations<Fake> c(e, o);
        const std::vector<int64_t> anchors(all.begin(), all.begin() + std::min(cap - 1, 4));
        const auto run = [&](int n, const auto& wanted, const auto& keep) {
            const std::vector<int32_t> ids(full.begin(), full.begin() + n);
            const auto at = c.resume(ids, &wanted);
            for (auto i = at; i < n; ++i) {
                c.before(i, i == n - 1, &keep);
                e.eval(ids.data() + i, 1);
                c.read(ids.data() + i, 1);
            }
            c.prompt_was(n, true, &keep);
            check(e.holds(ids), "one-shot extension leaves the exact model state");
            return at;
        };
        check(run(300, anchors, empty) == 0, "regular turn at configured mark cap");
        check(run(350, empty, anchors) == 300, "one-shot extension must not rewind");
        check(run(350, anchors, empty) == 349, "one-shot must not evict R/F/L to retain the obsolete end");
    }
}

// A RAM park already ends at the original prompt-end mark. Branching from
// that parked slot must not subtract the last-token offset a second time.
void milestone_ram_branch() {
    auto o = options({});
    o.park_mib = 32;
    o.checkpoints = 6;
    Fake e;
    Conversations<Fake> c(e, o);
    const auto a = text(49, 450), b = text(67, 250);
    auto fork = a;
    fork[250] ^= 1;
    const auto run = [&](const std::vector<int32_t>& ids, int expected) {
        const auto at = c.resume(ids);
        check(at == expected, "interior fork preserves the original RAM parked milestone");
        go_on_batch(e,c,ids,at);
        c.prompt_was(ids.size(),true);
        check(e.holds(ids), "RAM parked fork keeps the correct rows");
    };
    run(a, 0);
    run(b, 0);
    run(fork, 200);
    run(a, 449);
}

// A full manual SAVE can leave one layer-major RAM record spanning the entire generated
// tail. The next unrelated turn must park the much smaller prompt when that fits. Under
// pressure a strided backing that already fits is safe even on an interior parked branch.
void milestone_ram_physical_budget(const std::filesystem::path& dir, bool pressure) {
    std::filesystem::create_directories(dir);
    auto o = options({});
    o.checkpoints = 5;
    o.park_mib = pressure ? 2 : 1;
    bool allow_copy = true;
    o.admit = [&](size_t n) { return allow_copy || !n; };
    Fake e;
    Conversations<Fake> c(e, o);
    const auto full = text(127, 74000), b = text(129, 10000);
    std::vector<int32_t> a(full.begin(), full.begin() + 10000);
    const std::vector<int64_t> points{100, 1000, 8000};
    const auto read = [&](const std::vector<int32_t>& ids, int64_t expect) {
        const auto at = c.resume(ids, &points);
        check(at == expect && e.holds(c.seq()), "parked branch restores the expected bit-exact prefix");
        for (auto i = at; i < (int64_t)ids.size(); ++i) {
            c.before(i, i + 1 == (int64_t)ids.size());
            e.eval(ids.data()+i, 1);
            c.read(ids.data()+i, 1);
        }
        c.prompt_was(ids.size(), true);
        check(e.holds(ids), "all rows and recurrent state survive RAM repark");
    };
    read(a, 0);
    e.eval(full.data() + a.size(), full.size() - a.size());
    c.read(full.data() + a.size(), full.size() - a.size());
    size_t bytes; bool published;
    check(c.snapshot(dir, "full.bin", {}, bytes, published) == Conversations<Fake>::SOut::saved &&
          published && e.holds(full), "full SAVE kept the true generated end");
    allow_copy = !pressure;
    read(b, 0);
    const auto physical_rows = pressure ? full.size() : a.size() - 1;
    check(c.parked() == 1 && c.parked_bytes() == physical_rows*e.row_bytes() + 4*e.state_bytes(),
          "one RAM slot, exact compact size or charged full fallback allocation");
    allow_copy = true;
    auto fork = a;
    fork[2000] ^= 1;
    read(fork, 1000);
    read(a, 9999);
}

void milestone_autosave(const std::filesystem::path& root, bool disk) {
    std::filesystem::create_directories(root);
    auto o = options(disk ? root / "park" : std::filesystem::path{});
    o.park_mib = 32;
    o.checkpoints = 6;
    Fake e;
    Conversations<Fake> c(e, o);
    auto a = text(443, 230);
    auto b = text(440, 122);
    const std::vector<int64_t> anchors{30,90,120};
    check(c.resume(a, &anchors) == 0, "fresh milestone request");
    for (auto i : {30,90,120,199,200,230}) {
        auto pos = e.at;
        if (pos == 200) c.prompt_was(200, true);
        e.eval(a.data() + pos, i - pos);
        c.read(a.data() + pos, i - pos);
        c.before(i, i == 199);
    }
    std::vector<int64_t> marks;
    size_t bytes = 0;
    bool published = false;
    using C = Conversations<Fake>;
    check(c.snapshot(root, "full.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
          marks == std::vector<int64_t>({30,90,120,199,230}), "manual SAVE keeps generated end");
    check(c.snapshot(root, "auto.bin", {}, bytes, published, nullptr, &marks, true) == C::SOut::saved &&
          marks == std::vector<int64_t>({30,90,120,199}), "AUTOSAVE writes only requested marks and prompt end");
    check(e.holds(a) && c.seq() == a && c.save_depth(true) == 199, "AUTOSAVE leaves live state intact");
    auto read = [&](const char* name, int depth) {
        Fake r;
        C other(r, options({}));
        bool touched = false;
        int64_t n = 0;
        std::string err;
        check(other.sideload(root / name, 0, err, n, bytes, touched) == C::SLoad::ok && n == depth &&
              r.holds({a.begin(),a.begin()+depth}), "ordinary standalone RESTORE reads exactly the saved depth");
        check(other.snapshot(root, "refused.bin", {}, bytes, published, nullptr, nullptr, true) == C::SOut::checkpoint,
              "non-milestone RESTORE does not enable AUTOSAVE");
    };
    read("auto.bin", 199);
    read("full.bin", 230);
    auto physical = [&](const auto& path, int expected) {
        using File = strata::poly::SessionFile;
        File::Restore in;
        check(in.open(path, 1000) && in.index(), "open physical KV records");
        int64_t rows = 0;
        for (size_t i = 0; i < in.rows; ++i) {
            const auto& r = in.row(i);
            check(r.pos == rows && r.keep == r.count &&
                  r.bytes == (uint64_t) r.count * e.row_bytes(), "record has no hidden generated tail");
            rows += r.count;
        }
        check(rows == expected, "only expected number of physical rows were written");
    };
    physical(root / "auto.bin", 199);
    physical(root / "full.bin", 230);
    check(c.resume(b) == 0, "unrelated prompt parks the milestone session");
    if (disk)
        for (const auto& entry : std::filesystem::directory_iterator(root / "park"))
            if (entry.path().extension() == ".bin") physical(entry.path(), 199);
    go_on_batch(e,c,b,0);
    a.push_back(1);
    check(c.resume(a, &anchors) == 199 && e.holds(c.seq()), "automatic park reopens only through the prompt end");
}

void prompt_end_admission(const std::filesystem::path& dir, bool fail_blob) {
    std::filesystem::create_directories(dir);
    auto o = options({});
    bool admitting = false;
    o.admit = [&](size_t) { return admitting; };
    if (fail_blob) o.fail_blob_at = 2;
    Fake e;
    Conversations<Fake> c(e, o);
    const auto ids = text(773, 60);
    go_on_batch(e, c, ids, c.resume(ids));
    check(c.full_prompt_was(60) == 59, "F remains available before an optional E copy");
    admitting = fail_blob;
    check(c.full_end() == 0, "automatic E must not bypass admission or report an unavailable state");
    std::vector<int64_t> marks;
    c.full_marks([&](int64_t p) { marks.push_back(p); });
    check(marks == std::vector<int64_t>{59} && e.holds(ids), "a refused E doesn't invalidate P or live KV");
    size_t bytes;
    bool published;
    admitting = true;
    check(c.snapshot(dir, "manual.bin", {}, bytes, published, nullptr, &marks) == Conversations<Fake>::SOut::saved
          && marks == std::vector<int64_t>{59, 60}, "manual SAVE can still retry after a refused automatic E");
}

// A clean RAM or verified disk park is already a usable candidate. Mounting a duplicate auto file
// first would replace the *other* live chat before GEN could park it.
enum class ParkFault { none, truncated, optional_payload, required_payload, outgoing_read, incoming_write };
void parked_full_vs_autofile(const std::filesystem::path& dir, bool disk, ParkFault fault = ParkFault::none) {
    std::filesystem::create_directories(dir);
    auto o = options(disk ? dir / "park" : std::filesystem::path{}, 1);
    o.park_mib = 8;
    Fake e;
    using C = Conversations<Fake>;
    C c(e, o);
    const auto a = text(773, 70), b = text(774, 90);
    std::vector<int64_t> frozen;
    const auto run = [&](const std::vector<int32_t>& ids, int64_t expect) {
        const auto depth = c.resume(ids, nullptr, &frozen);
        check(depth == expect, "GEN picks original parked endpoint, including non-saved other chat");
        go_on_batch(e, c, ids, depth);
        check(c.full_prompt_was(ids.size()) == (int64_t)ids.size()-1 &&
              c.full_end() == (int64_t)ids.size(), "real prompt and committed endpoints exist");
    };
    run(a, 0);
    size_t bytes;
    bool published, touched;
    check(c.snapshot(dir, "a.bin", {}, bytes, published) == C::SOut::saved, "auto file for A exists");
    run(b, 0);
    strata::poly::AutoRestore q;
    q.ids = a;
    q.ids.push_back(1);
    std::string err;
    int64_t tokens;
    if (fault == ParkFault::optional_payload || fault == ParkFault::required_payload) {
        // Keep the entire index and all rows intact; change only P or E.
        for (const auto& entry : std::filesystem::directory_iterator(o.session_dir)) {
            if (entry.path().extension() != ".bin") continue;
            uint64_t at;
            {
                strata::poly::SessionFile::Restore in;
                check(in.open(entry.path(), INT64_MAX, true) && in.index(0, true) &&
                      in.marks == 2 && in.records[0].pos == (int64_t)a.size()-1,
                      "locate the parked P without changing its record header");
                at = in.records[fault == ParkFault::optional_payload ? 0 : 1].at;
            }
            std::fstream f(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekp((std::streamoff)at);
            const uint64_t bad = UINT64_MAX;
            f.write(reinterpret_cast<const char*>(&bad), sizeof bad);
            check(f.good(), "only the selected payload is damaged");
        }
        frozen = {(int64_t)a.size()-1};
    }
    if (fault == ParkFault::truncated)
        for (const auto& entry : std::filesystem::directory_iterator(o.session_dir))
            if (entry.path().extension() == ".bin") std::filesystem::resize_file(entry.path(), 1);
    if (fault == ParkFault::truncated || fault == ParkFault::required_payload) {
        check(c.sideload(dir / "a.bin", 0, err, tokens, bytes, touched, &q) == C::SLoad::ok &&
              touched && e.holds(a), "stale engine park never blocks a valid standalone full save");
        run(q.ids, a.size());
        auto next = b;
        next.push_back(2);
        run(next, b.size()); // fallback loaded A, but B still qualified for normal parking
        return;
    }
    check(c.sideload(dir / "a.bin", 0, err, tokens, bytes, touched, &q) == C::SLoad::keep_live &&
          !touched && e.holds(b) && q.live == (int64_t)a.size(), "do not replace B with a duplicate of parked A");
    // The AUTO command took the keep path. Fault only GEN's outgoing B readback;
    // verified native A must still enter with its actual KV (RAM or disk). In
    // contrast, a true incoming write fault must remain visible to the caller.
    if (fault == ParkFault::incoming_write) {
        e.fail_device_write = true;
        bool failed = false;
        try { c.resume(q.ids, nullptr, &frozen); }
        catch (const std::runtime_error& ex) { failed = std::string(ex.what()) == "device write refused"; }
        check(failed, "an incoming native device write is not optional");
        return;
    }
    e.fail_device_read = fault == ParkFault::outgoing_read;
    run(q.ids, a.size());
    e.fail_device_read = false;
    if (fault == ParkFault::optional_payload) {
        std::vector<int64_t> marks;
        c.full_marks([&](int64_t p) { marks.push_back(p); });
        check(std::find(marks.begin(), marks.end(), frozen.front()) == marks.end(),
              "a failed optional decode must never install partially decoded state");
    }
    auto next = b;
    next.push_back(2);
    run(next, fault == ParkFault::outgoing_read ? 0 : (int64_t)b.size());
}

// A exists only in the standalone auto store, not in the new native process.
void cold_full_vs_unsaved(const std::filesystem::path& dir, bool disk, bool can_park, bool read_fails = false) {
    std::filesystem::create_directories(dir);
    auto o = options(disk ? dir / "park" : std::filesystem::path{}, 1);
    o.park_mib = 8;
    if (!can_park) o.park_slots = 0;
    std::vector<std::pair<std::string, uint64_t>> phases;
    o.restore_wait = [&](const char* name, uint64_t bytes) { phases.emplace_back(name, bytes); };
    Fake e;
    using C = Conversations<Fake>;
    const auto a = text(773, 70), b = text(774, 90);
    const std::vector<int64_t> frozen;
    const auto run = [&](C& c, const auto& ids, int64_t expect) {
        const auto depth = c.resume(ids, nullptr, &frozen);
        check(depth == expect, "cold standalone restore and unsaved live chat: actual native depth");
        go_on_batch(e, c, ids, depth);
        check(c.full_prompt_was(ids.size()) && c.full_end() == (int64_t)ids.size(), "both native ends exist");
    };
    size_t bytes;
    bool published, touched;
    {
        C previous(e, o);
        run(previous, a, 0);
        check(previous.snapshot(dir, "a.bin", {}, bytes, published) == C::SOut::saved, "prior standalone A saved");
    }
    C c(e, o);
    run(c, b, 0); // no native A to probe; no standalone B to fall back to
    strata::poly::AutoRestore q;
    q.ids = a;
    q.ids.push_back(1);
    std::string err;
    int64_t tokens;
    e.fail_device_read = read_fails; // fail copying outgoing B only, not loading candidate A
    check(c.sideload(dir / "a.bin", 0, err, tokens, bytes, touched, &q) == C::SLoad::ok && touched &&
          e.holds(a), "real standalone A wins even if outgoing B cannot be parked");
    if (can_park) {
        check(phases.size() == 2 && phases[0].first == "park" &&
              phases[0].second >= b.size() * e.row_bytes() &&
              phases[1] == std::make_pair(std::string("read"), uint64_t(bytes)),
              "optional rotation gets its own outgoing-size allowance, then resets the incoming one");
    } else check(phases.empty(), "disabled parking does not announce a park");
    e.fail_device_read = false;
    run(c, q.ids, a.size());
    auto next = b;
    next.push_back(2);
    run(c, next, can_park && !read_fails ? (int64_t)b.size() : 0);
}

void prompt_end_mode(const std::filesystem::path& dir, bool disk, int cap) {
    std::filesystem::create_directories(dir);
    auto o = options(disk ? dir / "park" : std::filesystem::path{});
    o.park_min = 1;
    o.park_mib = 32;
    o.checkpoints = cap;
    Fake e;
    using C = Conversations<Fake>;
    auto owner = std::make_unique<C>(e, o);
    C& c = *owner;
    const auto full = text(773, 250);
    const auto turn = [&](int prompt, int end, int want_reuse, const std::vector<int64_t>& frozen) {
        const std::vector<int32_t> ids(full.begin(), full.begin() + prompt);
        const std::vector<int64_t> root = cap > 1 ? std::vector<int64_t>{20} : std::vector<int64_t>{};
        int64_t p = c.resume(ids, &root, &frozen);
        check(p == want_reuse, "F is optional; the committed end can resume without rewinding");
        const auto eval_to = [&](int target) {
            if (target <= p) return;
            e.eval(full.data() + p, target - p);
            c.read(full.data() + p, target - p);
            p = target;
        };
        if (p < 20 && !root.empty()) {
            eval_to(20);
            c.before(20, false);
        }
        eval_to(prompt - 1);
        c.before(prompt - 1, true, &frozen);
        eval_to(prompt);
        check(c.full_prompt_was(prompt) == prompt - 1, "computed P is reported, not guessed");
        eval_to(end);
        check(c.full_end() == end && e.holds(c.seq()), "SAVE-end equals committed decoder state");
    };
    turn(60, 68, 0, {});
    turn(80, 90, 68, cap == 4 ? std::vector<int64_t>{59, 71} : std::vector<int64_t>{});
    std::vector<int64_t> marks;
    size_t bytes;
    bool published;
    const auto expected = cap == 4 ? std::vector<int64_t>{20, 59, 79, 90} : std::vector<int64_t>{79, 90};
    check(c.snapshot(dir, "full.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
          marks == expected, "SAVE writes S, verified F, P and actual SAVE-end; not missing F or L");
    const size_t actual_file = bytes;
    check(c.snapshot(dir, "full.bin", {}, bytes, published, nullptr, &marks, false, actual_file - 1) == C::SOut::storage
          && !published && std::filesystem::file_size(dir / "full.bin") == actual_file && e.holds(c.seq()),
          "packed room covers every row, including cached rows: refusal preserves prior file and live state");
    // A cached row block may change chunking, but not how many state bytes
    // are serialized; here all rows are in one block in either case.
    check(c.snapshot(dir, "full.bin", {}, bytes, published, nullptr, &marks, false, actual_file) == C::SOut::saved
          && published && bytes == actual_file && marks == expected, "an exact packed fit charges no duplicate E");
    {
        Fake edited_engine;
        C edited(edited_engine, options({}));
        bool touched = false;
        int64_t depth = 0;
        std::string err;
        check(edited.sideload(dir / "full.bin", 0, err, depth, bytes, touched) == C::SLoad::ok && depth == 90,
              "reopen full file before an answer edit");
        std::vector<int32_t> changed(full.begin(), full.begin() + 95);
        ++changed[82]; // within the previously decoded answer, after P79, before E90
        const std::vector<int64_t> root = cap > 1 ? std::vector<int64_t>{20} : std::vector<int64_t>{};
        check(edited.resume(changed, &root) == 79 && edited_engine.holds(edited.seq()),
              "edited answer rejects saved E90 and actually resumes matching P79 with correct KV and rows");
    }
    const auto b = text(774, 45);
    check(c.resume(b) == 0, "another conversation parks the generated endpoint");
    go_on_batch(e, c, b, 0);
    turn(101, 105, 90, cap == 4 ? std::vector<int64_t>{79} : std::vector<int64_t>{});
    check(c.snapshot(dir, "rotated.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
          marks == (cap == 4 ? std::vector<int64_t>{20,79,100,105} : std::vector<int64_t>{100,105}),
          "the retired F is no longer written");

    Fake r;
    C restored(r, options({}));
    bool touched = false;
    int64_t depth = 0;
    std::string err;
    check(restored.sideload(dir / "rotated.bin", 0, err, depth, bytes, touched) == C::SLoad::ok &&
          depth == 105 && r.holds({full.begin(), full.begin() + depth}),
          "RESTORE reads real generated KV rows, not just generated token IDs");

    if (disk) {
        check(c.resume(b) > 0, "park the extended A while returning to B");
        bool found_delta = false;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "park")) {
            const auto h = strata::poly::SessionFile::read_head(entry.path());
            if (!h || h->seq.size() != 105) continue;
            found_delta = !h->parent.empty() && h->branch_at == 90 && h->rows_last == 105 &&
                std::find(h->mark_pos.begin(), h->mark_pos.end(), 59) == h->mark_pos.end();
        }
        check(found_delta, "new park writes only added KV rows and no retired F");
        owner.reset();  // reopen under a new engine and a fresh directory lock
        Fake cold_engine;
        C cold(cold_engine, o);
        const std::vector<int64_t> root = cap > 1 ? std::vector<int64_t>{20} : std::vector<int64_t>{};
        const std::vector<int64_t> frozen = cap == 4 ? std::vector<int64_t>{79} : std::vector<int64_t>{};
        const std::vector<int32_t> ids(full.begin(), full.begin() + 120);
        const int64_t depth = cold.resume(ids, &root, &frozen);
        check(depth == 105 && cold_engine.holds(cold.seq()), "cold disk planner resumes actual generated end");
        cold_engine.eval(full.data() + depth, 119 - depth);
        cold.read(full.data() + depth, 119 - depth);
        cold.before(119, true, &frozen);
        cold_engine.eval(full.data() + 119, 1);
        cold.read(full.data() + 119, 1);
        check(cold.full_prompt_was(120) == 119 && cold.full_end() == 120,
              "reopened parked disk prefix generates a new actual P and E");
        check(cold.snapshot(dir, "cold.bin", {}, bytes, published, nullptr, &marks) == C::SOut::saved &&
              marks == (cap == 4 ? std::vector<int64_t>{20,79,119,120} : std::vector<int64_t>{119,120}),
              "ancestor's retired F is not carried into the next full snapshot");
    }
}

void bound_mimo_state(const std::filesystem::path& dir) {
    using File = strata::poly::SessionFile;
    using C = Conversations<Fake>;
    const auto ids = text(1729, 301);
    const auto tag = std::string("mimo2\0target-a\0draft-a", 22);
    auto bound = options(dir / "park");
    bound.session_identity_required = true;
    bound.session_identity = tag;
    bool inputs_match = true;
    bound.session_sources_current = [&] { return inputs_match; };

    {
        Fake e;
        C c(e, bound);
        go_on(e, c, ids, c.resume(ids));
        c.prompt_was(ids.size());
        size_t bytes = 0;
        bool published = false;
        check(c.snapshot(dir, "a.bin", {}, bytes, published) == C::SOut::saved,
              "MiMo native SAVE writes bound format");
        auto h = File::read_head(dir / "a.bin");
        check(h && h->identity == tag && h->version == File::kVersionBound,
              "native disk header preserves entire binary load identity");
        auto legacy = bound;
        legacy.session_identity_required = false;
        legacy.session_identity.clear();
        legacy.session_dir.clear();
        Fake old;
        C create_legacy(old, legacy);
        go_on(old, create_legacy, ids, create_legacy.resume(ids));
        create_legacy.prompt_was(ids.size());
        check(create_legacy.snapshot(dir, "legacy.bin", {}, bytes, published) == C::SOut::saved,
              "old unbound engine still writes the prior format");
        check(File::read_head(dir / "legacy.bin")->version == File::kVersionPacked,
              "other backends' SESSION layout unchanged");
        const auto other = text(73, 301);
        go_on(e, c, other, c.resume(other));
        check(files_in(bound.session_dir) == 1, "MiMo park uses bound file too");
    }
    {
        Fake e;
        C c(e, bound);
        const auto at = c.resume(ids);
        check(at > 0, "same MiMo identity discovers its native park after restart");
        go_on(e, c, ids, at);
        c.prompt_was(ids.size());
        check(e.holds(ids), "bound park yields the exact cold token state");
        auto longer = ids;
        const auto suffix = text(501, 120);
        longer.insert(longer.end(), suffix.begin(), suffix.end());
        go_on(e, c, longer, c.resume(longer));
        c.prompt_was(longer.size());
        const auto other = text(812, 301);
        go_on(e, c, other, c.resume(other));
        bool seen_delta = false;
        for (const auto& entry : std::filesystem::directory_iterator(bound.session_dir)) {
            const auto h = File::read_head(entry.path());
            if (h && !h->parent.empty()) {
                seen_delta = h->identity == tag && h->version == File::kVersionBound;
                check(seen_delta, "bound delta carries its own compatibility label");
            }
        }
        check(seen_delta, "same-identity repark created a delta");
    }
    const auto try_restore = [&](CacheOptions o, const char* name, C::SLoad want) {
        Fake e;
        C c(e, o);
        int64_t n = 0;
        size_t bytes = 0;
        bool touched = false;
        std::string err;
        check(c.sideload(dir / name, 0, err, n, bytes, touched) == want,
              "RESTORE with same shape compares the actual load identity");
        if (want == C::SLoad::ok) {
            check(n == 301 && e.holds(ids), "equal identity restores all 301 tokens exactly");
        } else {
            check(!touched && e.at == 0, "incompatible file leaves current native state unchanged");
        }
    };
    try_restore(bound, "a.bin", C::SLoad::ok);
    for (const auto* target_or_draft : {"mimo2/target-b/draft-a", "mimo2/target-a/draft-b",
                                       "mimo2/target-a/draft-a/old-norm-abi", ""}) {
        auto wrong = bound;
        wrong.session_identity = target_or_draft;
        try_restore(wrong, "a.bin", C::SLoad::foreign);
        Fake e;
        C c(e, wrong);
        check(c.resume(ids) == 0 && e.at == 0, "foreign native parks cannot restart with matching tokens");
    }
    try_restore(bound, "legacy.bin", C::SLoad::foreign);
    inputs_match = false;
    try_restore(bound, "a.bin", C::SLoad::foreign);
    inputs_match = true;

    auto bare = options({});
    try_restore(bare, "a.bin", C::SLoad::foreign);
    try_restore(bare, "legacy.bin", C::SLoad::ok);

    File::Restore in;
    check(in.open(dir / "a.bin", 512) && in.index(), "native receipt snapshots bound source");
    in.file.reset();
    std::filesystem::copy_file(dir / "a.bin", dir / "replacement.bin");
    std::filesystem::rename(dir / "a.bin", dir / "original.bin");
    std::filesystem::rename(dir / "replacement.bin", dir / "a.bin");
    check(!in.reopen_same(dir / "a.bin"), "phase reopen refuses even a byte-identical replaced file");
}

}  // namespace

int main() {
    // Each run owns one unique directory; do not remove another run's files from the shared temp directory.
    const std::chrono::steady_clock::rep tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("poly-sessions-" + std::to_string(tick));
    std::filesystem::create_directories(dir);
    bound_mimo_state(dir / "bound-mimo-state");
    for (int cap : {4,5,6})
        for (bool disk : {false,true}) fixed_milestones(dir/("milestone-"+std::to_string(cap)+"-"+std::to_string(disk)),cap,disk);

    for (bool disk : {false, true})
        cold_full_vs_unsaved(dir / ("full-cold-read-fault-" + std::to_string(disk)), disk, true, true);
    for (bool disk : {false,true}) for (bool admitted : {false,true})
        cold_full_vs_unsaved(dir / ("full-cold-rotate-" + std::to_string(disk) + std::to_string(admitted)), disk, admitted);
    for (bool disk : {false,true}) {
        parked_full_vs_autofile(dir / ("full-swap-read-" + std::to_string(disk)), disk, ParkFault::outgoing_read);
        parked_full_vs_autofile(dir / ("full-swap-write-" + std::to_string(disk)), disk, ParkFault::incoming_write);
    }
    parked_full_vs_autofile(dir / "full-bad-optional", true, ParkFault::optional_payload);
    parked_full_vs_autofile(dir / "full-bad-required", true, ParkFault::required_payload);
    parked_full_vs_autofile(dir / "full-stale-auto", true, ParkFault::truncated);
    for (bool disk : {false,true}) parked_full_vs_autofile(dir / (disk ? "full-disk-auto" : "full-ram-auto"), disk);
    for (bool disk : {false,true})
        for (int cap : {1,4})
            prompt_end_mode(dir / ("prompt-end-" + std::to_string(disk) + "-" + std::to_string(cap)), disk, cap);
    for (bool fail : {false,true}) prompt_end_admission(dir / ("full-refused-" + std::to_string(fail)), fail);
    milestone_ram_branch();
    for (const bool pressure : {false,true}) milestone_ram_physical_budget(dir / "milestone-ram-budget", pressure);
    milestone_one_shot(dir / "milestone-oneshot");
    milestone_one_shot_extended();
    milestone_autosave(dir / "milestone-disk", true);
    milestone_autosave(dir / "milestone-host", false);

    {
        using File = strata::poly::SessionFile;
        const auto folder = dir / File::from_utf8("save space \xd0\xb0");
        const std::string path = File::to_utf8(folder / File::from_utf8("my \xd0\xb1.bin"));
        const auto dst = File::from_utf8(File::path_argument("SAVE   " + path, 5));
        const auto src = File::from_utf8(File::path_argument("RESTORE " + path, 8));
        check(dst == src && dst.parent_path() == folder && File::to_utf8(dst.filename()) == "my \xd0\xb1.bin",
              "Poly session paths are one UTF-8 argument, not the first word");
        check(File::path_argument("RESTORE   ", 8).empty() &&
              File::path_argument(std::string("SAVE a\0b", 8), 5).empty(), "reject empty and truncated names");
        Fake e;
        Conversations<Fake> c(e, options(dir / "path-cache"));
        const auto ids = text(9, 300);
        go_on_batch(e, c, ids, c.resume(ids));
        size_t bytes = 0;
        bool published = false;
        check(c.snapshot(dst.parent_path(), File::to_utf8(dst.filename()), {}, bytes, published) ==
                  Conversations<Fake>::SOut::saved && published && std::filesystem::exists(src) &&
                  !std::filesystem::exists(folder / "my") && !std::filesystem::exists(dir / "save"),
              "SAVE writes the requested file, not a shortened neighbour");
        c.drop();
        e.reset();
        int64_t tokens = 0;
        std::string err;
        bool touched = false;
        check(c.sideload(src, 0, err, tokens, bytes, touched) == Conversations<Fake>::SLoad::ok && e.holds(ids),
              "RESTORE reads the UTF-8 file with spaces");
        const std::string parent = "old \xd0\xb0.bin", child = "branch \xe6\xb5\x8b.bin";
        const auto cache = folder / "chain";
        make_session(cache, parent, text(71, 100), e.state_bytes());
        make_session(cache, child, text(71, 200), e.state_bytes(), parent, 100);
        std::vector<std::filesystem::path> chain;
        check(File::chain_of(cache / File::from_utf8(child), chain) && chain.size() == 2 &&
              chain.back() == cache / File::from_utf8(parent), "resolve a UTF-8 parent by its original name");
        strata::poly::SessionStore::Catalog catalog;
        check(catalog.scan(cache, e.state_bytes(), e.row_bytes()) && !catalog.unknown_lineage &&
              catalog.files.at(parent).children == 1, "quota scan recognizes the same UTF-8 parent");
        Fake cold;
        Conversations<Fake> restarted(cold, options(cache));
        check(restarted.resume(text(71, 201)) == 200 && cold.holds(text(71, 200)),
              "a restarted GEN restores a UTF-8 child and its parent");
        check(!File::parent_name("dir/file.bin") && !File::parent_name(".."),
              "a session parent must be one filename");
    }

    mimo_restore_test(dir / "mimo-replay");
    ram_park_pressure_test(dir / "restore-ram-park");
    restored_history_test(dir / "restore-history");
    auto_compare_test(dir / "compare");
    advancing_save_test(dir / "advancing");
    optional_row_failure_test(dir / "optional-rows");
    replacement_save_test(dir / "replace");
    ram_swap_test();
    auto_backed_test(dir / "backed-compare");
    restore_tests(dir / "restore-disk", true);
    restore_tests(dir / "restore-ram", false);
    std::filesystem::create_directories(dir / "restore-raw");
    raw_restore_test(dir / "restore-raw");
    late_restore_test(dir / "restore-late");
    shared_restore_test(dir / "restore-shared");
    fallback_test(dir / "restore-retry");
    bounded_fallback_test(dir / "restore-bounded");
    pressure_fallback_test(dir / "restore-pressure");
    optional_decoder_test(dir / "restore-optional-decoder");
    optional_blob_test(dir / "restore-optional-blob");
    shorter_context_test(dir / "restore-short");
    equal_swap_test(dir / "restore-equal-swap");
    active_rewind_test(dir / "restore-active-rewind");
    rotating_anchors_test(dir / "restore-rotating-anchors");
    loan_and_anchor_test(dir / "restore-loan");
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
    for (bool disk : {false, true}) for (int fail : {0, 5}) {
        const auto own = dir / "semantic-too-few";
        std::filesystem::create_directories(own);
        CacheOptions o = options(disk ? own : std::filesystem::path{});
        o.fail_blob_at = fail;  // 3 anchors + prompt end succeed; SAVE end would fail
        bool asked_for_rows = false;
        o.admit = [&](size_t) { asked_for_rows = true; return true; };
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
        const auto before = kept.save_bytes();
        check(kept.snapshot(own, "missing.bin", {}, bytes, published, &flaw) ==
                  Conversations<Fake>::SOut::checkpoint,
              "missing semantic checkpoint is refused");
        check(flaw && !published && !std::filesystem::exists(own / "missing.bin"),
              "missing semantic checkpoint cannot publish a false session");
        check(!asked_for_rows && !bytes && kept.save_bytes() == before && e.holds(ids) &&
              kept.rewind() == 999 && e.holds(text(80, 999)),
              "missing anchor precedes all SAVE captures and preserves the live rewind point");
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
        // An allocation fails after one good mark. Do not lose the registration on refusal.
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
            auto ids = mine;
            ids.push_back(223);
            const std::vector<int64_t> required{100};
            const int64_t from = scarce.resume(ids, &required);
            check(from == 0, "the second mandatory state failing sends the engine to the reread");
            check(!e7.holds(ids) && !e7.holds(base), "the engine holds nothing of a half materialize");
            check(scarce.parked() == 1 && scarce.parked_bytes() == 0 && !scarce.evictions(),
                  "transient failure retains the file card but no partial states");
            check(scarce.resume(ids, &required) == (int64_t) mine.size() && e7.holds(mine),
                  "the next identical GEN retries the same file without a restart");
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
