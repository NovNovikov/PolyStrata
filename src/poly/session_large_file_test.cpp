// Manual integration test: writes >2 GiB to a new temporary directory, then reads it back.
#include "session_file.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <vector>

using strata::poly::SessionFile;

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    constexpr size_t block = 4u << 20;
    constexpr int nmarks = 513;  // 513 incompressible 4 MiB marks put the rows past 2 GiB.
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const bool created = argc == 1;
    const fs::path dir = created ? fs::temp_directory_path() / ("poly-session-large-" + std::to_string(unique))
                                 : fs::path(argv[1]).parent_path();
    if (created && !fs::create_directory(dir)) return 1;
    const fs::path path = created ? dir / "session.bin" : fs::path(argv[1]);
    std::vector<uint8_t> data(block, 0x5a), decoded(block);
    std::vector<int32_t> seq(nmarks + 1, 42);
    std::vector<std::pair<int64_t, SessionFile::SessionPart>> marks;
    for (int i = 0; i < nmarks; ++i) marks.push_back({i + 1, SessionFile::part_of(data.data(), data.size())});
    std::vector<SessionFile::StreamRows> rows = {{0, 1, 1, SessionFile::part_of(data.data(), data.size())}};
    SessionFile::WStat st;
    bool ok = created ? SessionFile::write_stream(dir, "session.bin", 1, block, block, seq, marks, rows, &st)
                      : fs::is_regular_file(path);
    if (!created && ok) st.bytes = (size_t) fs::file_size(path);
    if (!ok) std::fprintf(stderr, "write failed: %s\n", st.fail ? st.fail : "unknown");
    if (ok) ok = st.bytes > (uint64_t{1} << 31);
    std::fprintf(stderr, "large session: wrote %zu bytes\n", st.bytes);
    if (ok) {
        const auto h = SessionFile::read_head(path);
        std::fprintf(stderr, "read_head: %s, rows_at=%llu, marks=%zu, rows=%llu\n", h ? "ok" : "failed",
                     h ? (unsigned long long) h->rows_at : 0, h ? h->mark_pos.size() : 0,
                     h ? (unsigned long long) h->n_rows : 0);
        ok = h && h->rows_at > (uint64_t{1} << 31) && h->mark_pos.size() == nmarks && h->n_rows == 1;
    }
    SessionFile::Head full_head;
    size_t full_seen = 0;
    if (ok) ok = SessionFile::read_into(path, full_head, [&](const SessionFile::Record& r) -> uint8_t* {
        if (r.raw != block || (full_seen && decoded != data)) return nullptr;
        ++full_seen;
        return decoded.data();
    });
    ok = ok && full_seen == nmarks + 1 && decoded == data;
    std::fprintf(stderr, "read_into full: ok=%d, records=%zu\n", int(ok), full_seen);
    SessionFile::Head head;
    size_t seen = 0;
    if (ok) ok = SessionFile::read_packed(path, head,
        [&](const SessionFile::Record& r, std::vector<uint8_t>&& bytes, uint32_t version) {
            if (r.raw != block || !SessionFile::unpack(version, bytes.data(), bytes.size(), decoded.data(), block)
                || decoded != data) return false;
            ++seen;
            return true;
        }, true);
    std::fprintf(stderr, "read_packed marks: ok=%d, seen=%zu, rows_at=%llu, rows=%llu\n", int(ok), seen,
                 (unsigned long long) head.rows_at, (unsigned long long) head.n_rows);
    ok = ok && seen == nmarks && head.rows_at > (uint64_t{1} << 31);
    if (ok) ok = SessionFile::read_packed_rows(path, head.rows_at, head.n_rows, head.version,
        [&](const SessionFile::Record& r, std::vector<uint8_t>&& bytes, uint32_t version) {
            return r.first == 0 && r.count == 1 && r.raw == block &&
                   SessionFile::unpack(version, bytes.data(), bytes.size(), decoded.data(), block) && decoded == data;
        });
    std::fprintf(stderr, "read_packed_rows: ok=%d\n", int(ok));
    if (ok) {
        std::error_code ec;
        if (created) { fs::remove(path, ec); fs::remove(dir, ec); }
        std::puts("poly_session_large_file_test: write, checkpoints and rows past 2 GiB OK");
        return 0;
    }
    std::fprintf(stderr, "large session test failed; test data retained at %s\n", dir.string().c_str());
    return 1;
}
