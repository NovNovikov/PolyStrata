#undef NDEBUG
#include "glimmer_checkpoint.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_projection_cache.hpp"

#include <cassert>
#include <bit>
#include <chrono>
#include <numeric>
#include <map>

using namespace strata::glimmer;
using namespace strata::glimmer::checkpoint;

namespace {

struct TempDir {
    fs::path dir = fs::temp_directory_path() /
        ("glimmer-snapshot-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

void bounded_image_input() {
    TempDir tmp;
    fs::create_directories(tmp.dir);
    const auto small = tmp.dir / "small.png";
    const auto large = tmp.dir / "large.png";
    { std::ofstream out(small, std::ios::binary); out.write("abcd", 4); }
    // Sparse file: check the real preflight reader without allocating 64 MiB.
    { std::ofstream out(large, std::ios::binary); out.seekp(kMaxSemanticImageBytes); out.put('x'); }
    std::vector<uint8_t> bytes;
    std::string err;
    assert(!read_semantic_image_bytes(large, bytes, err));
    assert(bytes.empty() && bytes.capacity() == 0);
    assert(err.find("64 MiB") != std::string::npos);
    assert(read_semantic_image_bytes(small, bytes, err));
    assert(bytes == (std::vector<uint8_t>{'a', 'b', 'c', 'd'}));
    assert(!read_semantic_image_bytes(tmp.dir / "missing", bytes, err));
    assert(bytes.empty());
}

void ring_math() {
    // Includes non-powers of two and modulo wrap. No inaccessible row is read.
    for (const int ring : {0, 7, 2080, 3072}) {
        for (const int pos : {1, 3, 7, 17, 2000, 2081, 2114, 49152}) {
            const int begin = ring ? std::max(0, pos - (ring - 1)) : 0;
            int k = begin;
            for (const auto piece : ring_ranges(begin, pos, ring))
                for (int j = 0; j < piece.rows; ++j, ++k)
                    assert(piece.physical + j == (ring ? k % ring : k));
            assert(k == pos);
        }
    }
    assert(ring_ranges(0, 2100, 2080)[0].rows == 0);
}

void head_major_checkpoint_regions() {
    // At depth two in an eight-row allocation, head 1 starts at row 8,
    // not row 2. A token-major snapshot silently produces incorrect KV.
    for (const int depth : {1, 2, 8}) {
        for (const int heads : {1, 2, 8}) {
            constexpr int cap = 8, row_bytes = 12;
            std::vector<uint8_t> source(cap * heads * row_bytes), target(source.size(), 0xff);
            std::iota(source.begin(), source.end(), uint8_t{0});
            int ranges = 0;
            assert(head_major_prefix_ranges(depth, cap, heads, row_bytes, [&](ByteRange r) {
                assert(r.offset == static_cast<size_t>(ranges * cap * row_bytes));
                assert(r.bytes == static_cast<size_t>(depth * row_bytes));
                ++ranges;
                std::copy_n(source.begin() + r.offset, r.bytes, target.begin() + r.offset);
            }));
            assert(ranges == heads);
            for (int h = 0; h < heads; ++h)
                for (int i = 0; i < cap * row_bytes; ++i) {
                    const auto off = static_cast<size_t>(h * cap * row_bytes + i);
                    assert(target[off] == (i < depth * row_bytes ? source[off] : 0xff));
                }
        }
    }
    const auto never = [](ByteRange) { assert(false); };
    assert(!head_major_prefix_ranges(9, 8, 2, 12, never));
    assert(!head_major_prefix_ranges(1, 8, 2, std::numeric_limits<size_t>::max(), never));
}

void swa_edit_second_edit_branch_identity() {
    // A long anchor remains while B rewinds/edits, then generates long
    // enough to evict the live SWA ring. A later edit must not use A's rows.
    std::vector<int32_t> a(6000), b(9000);
    std::iota(a.begin(), a.end(), 10);
    std::iota(b.begin(), b.end(), 10);
    b[5500] = 900001;
    const auto b_anchor = std::vector<int32_t>(b.begin(), b.begin() + 5501);
    auto c = b;
    c[5800] = 900002;
    const SwaCheckpointRange a_range{6000, 3952};
    const SwaCheckpointRange b_range{5501, 3453};
    assert(a_range.covers(5800,1024));
    assert(!b_range.covers(5800,1024));
    assert(equal_token_prefix(a, c, 5500));
    assert(!equal_token_prefix(a, c, 5800));
    assert(equal_token_prefix(b_anchor, c, 5501));
    assert(!equal_token_prefix(b_anchor, c, 5800));
}

void wire() {
    GenCommand g;
    std::string err;
    assert(parse_gen_command("GEN 8 mck=4,1,3 1,2,3,4,5", g, err));
    assert(g.semantic_cache && (g.checkpoint_marks == std::vector<int>{4, 1, 3}));
    assert(parse_gen_command("GEN 8 mck=read 1,2,3,4,5", g, err));
    assert(g.semantic_cache && g.checkpoint_marks.empty());
    assert(parse_gen_command("GEN 8 cache_prompt=0 1,2,3,4,5", g, err));
    assert(!g.semantic_cache && !g.cache_prompt);
    for (const auto* bad : {"mck=0", "mck=-1", "mck=5", "mck=5,1", "mck=1,1", "mck=1,",
                           "mck=read mck=2", "mck=1,2,3,4,5,6", "mck=2x"}) {
        assert(!parse_gen_command(std::string("GEN 8 ") + bad + " 1,2,3,4,5", g, err));
    }
}

void visual_wire_and_store() {
    // Includes explicit markers, two differently sized images requiring a
    // synthetic boundary, and a final placeholder with synthesized end.
    const std::vector<int32_t> wire_ids{11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId,
                                         12, kImageTokenId, 13, kPatchTokenId};
    PatchPlan plan;
    std::string err;
    assert(plan_patch_segments(wire_ids, {"one", "two", "three"}, plan, err));
    ExpandedPatchPlan expanded;
    assert(expand_patch_plan(plan, {3, 5, 2}, wire_ids.size(), {7, 2, 3, 6}, 19, expanded));
    assert(expanded.ids == (std::vector<int32_t>{11, kImageStartTokenId, -1, -1, -1,
        kImageEndTokenId, 12, kImageStartTokenId, -1, -1, -1, -1, -1, kImageEndTokenId,
        13, kImageStartTokenId, -1, -1, kImageEndTokenId}));
    assert(expanded.image_starts == (std::vector<int>{2, 8, 16}));
    assert(expanded.marks == (std::vector<int>{18, 2, 5, 14}));
    const auto ids = expanded.ids;
    assert(!expand_patch_plan(plan, {3, 5, 2}, wire_ids.size(), {7}, 18, expanded));
    assert(!expand_patch_plan(plan, {3, 0, 2}, wire_ids.size(), {7}, 64, expanded));
    assert(plan_patch_segments({1, 2, 3, 4}, {"single"}, plan, err));
    assert(expand_patch_plan(plan, {6}, 4, {3, 1}, 32, expanded));
    assert(expanded.image_starts == (std::vector<int>{1}));
    assert(expanded.marks == (std::vector<int>{11, 9}));

    Sha256 sha;
    sha.update("a", 1);
    sha.update("bc", 2);
    const auto a = sha.final();
    assert(a == (std::array<uint8_t, 32>{0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,
        0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,
        0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad}));
    auto b = a;
    b[0] ^= 1;
    std::vector<ImageSpan> full{{2,5,a},{8,13,b},{16,18,a}}, changed = full;
    changed[1].digest = a;
    const auto digest_mismatch = compare_image_prefix(18, full, changed);
    assert(digest_mismatch.depth == 8 && digest_mismatch.index == 1 &&
           digest_mismatch.issue == ImagePrefixIssue::Digest);
    assert(compare_image_prefix(9, full, full).issue == ImagePrefixIssue::Partial);
    assert(compare_image_prefix(11, full, {}).issue == ImagePrefixIssue::Missing);
    auto relocated = full;
    relocated[1].begin += 1;
    const auto positional = compare_image_prefix(18, full, relocated);
    assert(positional.depth == 8 && positional.index == 1 && positional.issue == ImagePrefixIssue::Position);
    assert(compare_image_prefix(18, full, full).issue == ImagePrefixIssue::None);
    assert(matching_image_prefix(18, full, changed) == 8);
    assert(matching_image_prefix(18, changed, full) == 8);
    assert(matching_image_prefix(9, full, full) == 8);
    assert(matching_image_prefix(13, full, full) == 13);
    assert(matching_image_prefix(11, full, {}) == 2);
    const auto identity = [&](int d) { return image_prefix_identity("model", "projector", full, d); };
    const auto replaced = [&](int d) { return image_prefix_identity("model", "projector", changed, d); };
    assert(identity(2) == "model" && identity(3).empty() && identity(5) != "model");
    assert(identity(7) == replaced(7) && identity(14) != replaced(14));
    assert(identity(14) != image_prefix_identity("model", "other", full, 14));
    assert(image_prefix_identity("model", "", full, 14).empty());
    TempDir tmp;
    const auto fill = [](uint64_t, uint8_t* out, size_t n) { std::memset(out, 42, n); return true; };
    const auto check = [](uint64_t, uint8_t* data, size_t n) {
        return std::all_of(data, data + n, [](uint8_t v) { return v == 42; });
    };
    {
        Store store(tmp.dir, 1u << 20, 3);
        assert(store.save(identity(2), ids.data(), 2, 32, {}, fill, {}));
        assert(store.save(identity(7), ids.data(), 7, 32, {}, fill, {}));
        assert(store.save(identity(18), ids.data(), 18, 32, {}, fill, {}));
        assert(!store.save(identity(4), ids.data(), 4, 32, {}, fill, {}));
    }
    {
        Store store(tmp.dir, 1u << 20, 3);
        const auto all = store.candidates_by_prefix(ids, 0, identity);
        assert(all.size() == 3 && all[0].depth == 18);
        assert(store.restore(all[0], identity(18), ids.data(), 32, check, {}));
        assert(!store.restore(all[0], replaced(18), ids.data(), 32, check, {}));
        const auto hits = store.candidates_by_prefix(ids, 0, replaced);
        assert(hits.size() == 2 && hits[0].depth == 7 && hits[1].depth == 2);
        // A text request may reuse the text-only prefix, never image rows.
        auto text = ids;
        for (auto& id : text) if (id < 0) id = 1;
        const auto plain = store.candidates("model", text, 0);
        assert(plain.size() == 1 && plain[0].depth == 2);
    }
}

void numerical_identity_test() {
    TempDir tmp;
    fs::create_directories(tmp.dir);
    const auto binary = tmp.dir / "test-engine";
    auto write = [&](const char* body) {
        std::ofstream out(binary, std::ios::binary | std::ios::trunc);
        out << body;
    };
    write("kernel A");
    const auto build = binary_identity(binary);
    assert(!build.empty() && binary_identity(binary) == build);
    write("kernel B"); // same size, changed separate translation unit/link
    const auto changed_build = binary_identity(binary);
    assert(!changed_build.empty() && changed_build != build);
    assert(binary_identity(tmp.dir / "does not exist").empty());
#if defined(_WIN32) || defined(__linux__)
    assert(!executable_identity().empty());
#endif
    std::map<std::string, std::string> env;
    auto key = [&](int chunk, bool fast_exp2, bool sm86_int8, const std::string& image, int gpu) {
        NumericalIdentity id;
        id.string(image);
        id.effective_prefill(chunk, fast_exp2, sm86_int8);
        id.numbers(gpu);
        id.environment([&](const char* name) -> const char* {
            auto it = env.find(name);
            return it == env.end() ? nullptr : it->second.c_str();
        });
        return id.bytes;
    };
    const auto first = key(128, false, false, build, 89);
    std::vector<std::string> changed{
        key(256, false, false, build, 89), // effective planner chunk differs
        key(128, true, false, build, 89), // resolved fast exp2 differs
        key(128, false, true, build, 89), // resolved INT8 path differs
        key(128, false, false, changed_build, 89),
        key(128, false, false, build, 86),
    };
    for (const auto* name : {"GLIMMER_FAST_EXP2", "GLIMMER_SM86_INT8_PREFILL",
                             "GLIMMER_PREFILL_CHUNK", "GLIMMER_KVQ_TC_SPLIT",
                             "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG"}) {
        env[name] = "0";
        auto zero = key(128, false, false, build, 89);
        changed.push_back(zero);
        env[name] = "1";
        auto one = key(128, false, false, build, 89);
        assert(one != zero);
        changed.push_back(one);
        env.erase(name);
    }
    assert(first == key(128, false, false, build, 89));
    const std::vector<int32_t> ids{1, 2, 3};
    const auto download = [](uint64_t, uint8_t* out, size_t n) {
        std::memset(out, 42, n); return true;
    };
    const auto no_read = [](uint64_t, uint8_t*, size_t) -> bool { assert(false); return false; };
    Store store(tmp.dir, 1u << 20, 1);
    assert(store.ok() && store.save(first, ids.data(), 2, 64, {}, download, {}));
    const auto entries = store.candidates(first, ids, 0);
    assert(entries.size() == 1);
    for (const auto& other : changed) {
        assert(other != first);
        assert(store.candidates(other, ids, 0).empty());
        assert(!store.restore(entries[0], other, ids.data(), 64, no_read, {}));
    }
}

void paired_disk_wins_tie_after_ram_switch() {
    TempDir tmp;
    constexpr int depth = 4096, window = 512;
    const std::string identity = "paired target + draft";
    std::vector<int32_t> ids(depth + 10);
    std::iota(ids.begin(), ids.end(), 42);
    const auto write_pair = [](uint64_t at, uint8_t* out, size_t n) {
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>((at + i) ^ 0x55);
        return true;
    };
    {
        Store first(tmp.dir, 1u << 20, 2);
        assert(first.save(identity, ids.data(), depth, 32, {}, write_pair, {}));
    }
    Store store(tmp.dir, 1u << 20, 2);
    assert(store.candidates(identity, ids, paired_disk_search_floor(depth, false, 0, depth)).empty());
    assert(store.candidates(identity, ids, paired_disk_search_floor(depth, true, depth + 1 - window,
                                                                    depth + 1 - window)).empty());
    // After RAM parking the target is valid at depth but the draft floor
    // starts at depth. Restoring the equal depth disk entry repairs it.
    const auto hit = store.candidates(identity, ids,
        paired_disk_search_floor(depth, true, depth + 1 - window, depth));
    assert(hit.size() == 1 && hit[0].depth == depth);
    const auto check_pair = [](uint64_t at, uint8_t* data, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (data[i] != static_cast<uint8_t>((at + i) ^ 0x55)) return false;
        return true;
    };
    assert(store.restore(hit[0], identity, ids.data(), 32, check_pair, {}));
}

void store_test() {
    TempDir tmp;
    const std::string identity = "target A / draft A / q8_0 / fp16";
    std::vector<int32_t> ids(73);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<uint8_t> data(kBlock + 83);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 13 + (i >> 7)) & 255);
    const auto download = [&](uint64_t at, uint8_t* out, size_t n) {
        assert(at + n <= data.size() && n <= kBlock);
        std::memcpy(out, data.data() + at, n);
        return true;
    };
    const auto no_read = [](uint64_t, uint8_t*, size_t) -> bool { assert(false); return false; };
    const auto verify = [&](uint64_t at, uint8_t* src, size_t n) {
        assert(at + n <= data.size() && n <= kBlock);
        return std::memcmp(data.data() + at, src, n) == 0;
    };
    const auto key = [&](int n) { return name_for(identity, ids.data(), n); };
    {
        Store store(tmp.dir, 19u << 20, 3);
        assert(store.ok());
        Store busy(tmp.dir, 19u << 20, 3);
        assert(!busy.ok());
        for (int n : {8, 41, 72}) assert(store.save(identity, ids.data(), n, data.size(), {}, download, {}));
        assert(store.save(identity, ids.data(), 41, data.size(), {}, no_read, {}));  // exact reuse, no payload I/O
        assert(!store.save(identity, ids.data(), 60, data.size(), {key(8), key(41), key(72)}, download, {}));
        assert(!store.has(key(60)));
        assert(store.has(key(8)) && store.has(key(41)) && store.has(key(72)));
    }
    {
        Store store(tmp.dir, 19u << 20, 3);  // no process memory needed
        const auto ordered = store.candidates(identity, ids, 0);
        assert(ordered.size() == 3 && ordered[0].depth == 72 && ordered[1].depth == 41 && ordered[2].depth == 8);
        assert(store.candidates(identity, ids, 72).empty());
        auto edit = ids;
        edit[41] = 9000;
        const auto hits = store.candidates(identity, edit, 0);
        assert(hits.size() == 2 && hits[0].depth == 41 && hits[1].depth == 8);
        for (const auto& entry : hits) assert(store.restore(entry, identity, edit.data(), data.size(), verify, {}));
        assert(store.candidates("a different draft/model/format", ids, 0).empty());
        assert(!store.restore(ordered[0], identity, edit.data(), data.size(), no_read, {})); // exact tokens, not only name
        assert(!store.restore(ordered[0], identity, ids.data(), data.size() - 1, no_read, {}));
        bool seen = false;
        const auto stopped = [&]() { const bool accept = !seen; seen = true; return accept; };
        assert(!store.save(identity, ids.data(), 66, data.size(), {}, download, stopped));
        assert(!store.has(key(66)) && !fs::exists(tmp.dir / (key(66) + ".partial")));
        // Corruption of the final byte cannot be reported as a successful restore.
        auto& bad = ordered[0];
        {
            std::fstream f(bad.path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekg(-1, std::ios::end);
            const auto v = f.get();
            f.seekp(-1, std::ios::end);
            f.put(static_cast<char>(v ^ 0x7f));
        }
        assert(!store.restore(bad, identity, ids.data(), data.size(), verify, {}));
        store.forget(bad);
        assert(!fs::exists(bad.path));
        assert(store.save(identity, ids.data(), 69, data.size(), {key(8), key(41)}, download, {}));
        assert(store.save(identity, ids.data(), 71, data.size(), {key(8), key(41)}, download, {}));
        assert(!store.has(key(69)) && store.has(key(8)) && store.has(key(41)) && store.has(key(71)));
    }
    {
        Store store(tmp.dir, 5u << 20, 10); // byte limit independently evicts
        assert(store.ok());
        const auto one = store.candidates(identity, ids, 0);
        assert(one.size() == 1 && one[0].depth == 71);
        assert(store.restore(one[0], identity, ids.data(), data.size(), verify, {}));
    }
    std::printf("Muse checkpoint: modulo ranges, protocol, restart, exact F, both quotas, cancellation and corrupt-tail rejection passed\n");
}

void exact_projection_requests() {
    TempDir tmp;
    fs::create_directories(tmp.dir);
    const auto cache_dir = tmp.dir / "cache";
    constexpr int width = 8, tokens = 1008;
    constexpr uint64_t image_bytes = width * tokens * sizeof(float);
    constexpr uint64_t budget = uint64_t{10} << 30;
    std::vector<std::string> paths;
    for (int i = 0; i < 21; ++i) {
        const auto path = tmp.dir / (std::to_string(i) + ".img");
        { std::ofstream out(path, std::ios::binary); out.put(static_cast<char>(i)); }
        paths.push_back(path.string());
    }
    const auto renamed = tmp.dir / "renamed.img";
    fs::copy_file(paths[0], renamed);
    ProjectionCache cache(20 * image_bytes);
    const auto ctx = projection_context("same model build and LoRA", "same projector", 12, "AVX2");
    const auto changed_ctx = projection_context("different LoRA", "same projector", 12, "AVX2");
    int calls = 0;
    uint32_t path_salt = 0;
    const auto encode = [&](const std::vector<uint8_t>& src, ImageProjection& image, std::string&) {
        ++calls;
        // Exact sub-BF16 bits vary with simulated GPU vs CPU fallback.
        image.tokens = tokens; image.nx = 42; image.ny = 24; image.dim = width;
        image.rows.resize(width * tokens);
        for (size_t j = 0; j < image.rows.size(); ++j)
            image.rows[j] = std::bit_cast<float>(0x3f800001u + (uint32_t(src[0]) << 12) +
                                               static_cast<uint32_t>(j % 511) + path_salt);
        return true;
    };
    ProjectionPreparation stats;
    using Prepared = std::vector<PreparedImageProjection>;
    const auto prep = [&](ProjectionCache& c, const std::string& context, const std::vector<std::string>& p,
                          Prepared& out, bool write = true, uint64_t scratch_budget = 2 * 8 * 1008 * sizeof(float)) {
        std::string err;
        return prepare_projections(c, context, width, cache_dir, budget, 5, p, out, stats, err,
                                   {}, encode, 20 * image_bytes, scratch_budget, write);
    };
    Prepared twenty, twenty_one, repeat, reopened;
    auto first = paths;
    first.pop_back();
    assert(prep(cache, ctx, first, twenty));
    assert(calls == 20 && stats.encoded == 20 && stats.ram_bytes == 20 * image_bytes && stats.scratch_bytes == 0);

    path_salt = 1024; // old images must not depend on today's encoder path
    paths[0] = renamed.string();
    assert(prep(cache, ctx, paths, twenty_one));
    assert(calls == 21 && stats.encoded == 1 && stats.ram == 20);
    assert(stats.ram_bytes == 20 * image_bytes && stats.scratch_bytes == image_bytes);
    for (size_t i = 0; i < twenty.size(); ++i)
        assert(twenty[i].span.digest == twenty_one[i].span.digest);
    assert(twenty_one[0].rows == twenty[0].rows);
    assert(!twenty_one[20].rows && twenty_one[20].read);

    float piece[3]{};
    assert(twenty_one[20].read(3, piece, 3));
    for (uint32_t j = 0; j < 3; ++j)
        assert(std::bit_cast<uint32_t>(piece[j]) == 0x3f800001u + (20u << 12) + 3 + j + path_salt);
    assert(!twenty_one[20].read(twenty_one[20].elements - 2, piece, 3));

    // Plain-text continuation still carries all old images. One disk hit
    // may not evict each remaining RAM hit in turn.
    assert(prep(cache, ctx, paths, repeat));
    assert(calls == 21 && stats.encoded == 0 && stats.ram == 20 && stats.disk == 0 && stats.retained_spill == 1);

    // Empty RAM cache after restart, then append without any encoding. Add
    // a duplicate before another distinct image to check index accounting.
    ProjectionCache cold(0);
    auto duplicates = paths;
    duplicates.insert(duplicates.begin() + 1, paths[0]);
    duplicates.push_back(paths[20]);
    assert(prep(cold, ctx, duplicates, reopened));
    assert(calls == 21 && stats.disk == 21 && stats.duplicate == 2 && stats.scratch_bytes == image_bytes);
    assert(reopened[0].rows == reopened[1].rows);
    assert(reopened.back().span.digest == twenty_one[20].span.digest);
    float same_piece[3]{};
    assert(reopened.back().read(3, same_piece, 3) && std::memcmp(piece, same_piece, sizeof(piece)) == 0);

    // The production expansion maps a large existing text prefix, and only
    // changing/adding/removing an image's content at its boundary can shorten it.
    const auto expand = [&](const Prepared& images, bool text_append) {
        std::vector<int32_t> ids{31, 32, 33};
        std::vector<std::string> images_in;
        std::vector<int> counts;
        for (const auto& im : images) {
            ids.insert(ids.end(), {kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 42});
            counts.push_back(im.span.end);
            images_in.push_back("img");
        }
        ids.insert(ids.end(), 140000, 51);
        if (text_append) ids.insert(ids.end(), {71, 72, 73});
        PatchPlan plan;
        ExpandedPatchPlan ep;
        std::string error;
        assert(plan_patch_segments(ids, images_in, plan, error));
        assert(expand_patch_plan(plan, counts, ids.size(), {int(ids.size()) - 1, 2}, 393216, ep));
        std::vector<ImageSpan> spans;
        for (size_t i = 0; i < images.size(); ++i) {
            const auto begin = ep.image_starts[i];
            spans.push_back({begin, begin + images[i].span.end, images[i].span.digest});
        }
        return std::pair{std::move(ep), std::move(spans)};
    };
    auto [base_plan, base_spans] = expand(twenty_one, false);
    auto [text_plan, text_spans] = expand(repeat, true);
    assert(base_plan.ids.size() > 161000);
    assert(matching_image_prefix(base_plan.ids.size(), text_spans, base_spans) == int(base_plan.ids.size()));
    const auto identity_at = [&](const std::vector<ImageSpan>& spans, int depth) {
        return image_prefix_identity("model", "projector", spans, depth);
    };
    const auto fill = [](uint64_t, uint8_t* out, size_t n) { std::memset(out, 42, n); return true; };
    {
        Store store(cache_dir, budget, 5);
        for (const int depth : base_plan.marks)
            assert(store.save(identity_at(base_spans, depth), base_plan.ids.data(), depth, 32, {}, fill, {}));
        const auto hits = store.candidates_by_prefix(text_plan.ids, 0,
            [&](int d) { return identity_at(text_spans, d); });
        assert(hits.size() == 2 && hits[0].depth == int(base_plan.ids.size()) - 1);
    }
    auto changed = text_spans;
    changed[1].digest = text_spans[2].digest;
    assert(matching_image_prefix(base_plan.ids.size(), changed, base_spans) == base_spans[1].begin);
    std::swap(changed[0].digest, changed[1].digest);
    assert(matching_image_prefix(base_plan.ids.size(), changed, base_spans) == base_spans[0].begin);
    changed = text_spans;
    changed.pop_back();
    assert(matching_image_prefix(base_plan.ids.size(), changed, base_spans) == base_spans.back().begin);

    // Changed namespace is a miss. Restore-only may warm RAM, not disk.
    auto count_records = [&] {
        return std::count_if(fs::directory_iterator(cache_dir), fs::directory_iterator(),
                             [](const auto& file) { return file.path().extension() == ".f32"; });
    };
    const auto records = count_records();
    ProjectionCache ephemeral(image_bytes);
    assert(prep(ephemeral, changed_ctx, {paths[0]}, reopened, false));
    assert(calls == 22 && stats.encoded == 1 && count_records() == records);
    const auto warm_digest = reopened[0].span.digest;
    assert(warm_digest != twenty[0].span.digest);
    assert(prep(ephemeral, changed_ctx, {paths[0]}, reopened));
    assert(calls == 22 && stats.ram == 1 && count_records() == records + 1);
    assert(prep(cold, changed_ctx, {paths[0]}, reopened));
    assert(calls == 22 && stats.disk == 1 && reopened[0].span.digest == warm_digest);
    assert(!prep(cold, ctx, paths, reopened, true, image_bytes - 1) && reopened.empty());
}

void projection_active_working_set_under_pressure() {
    TempDir tmp;
    fs::create_directories(tmp.dir);
    constexpr int width = 8, tokens = 64;
    constexpr uint64_t image_bytes = width * tokens * sizeof(float);
    // Capacity for fewer than 42 unique images on disk (and only 20 in RAM).
    // Deliberately perturb the low FP32 bits for every new project call.
    static constexpr uint64_t budget = 4 * (39 * (image_bytes + 100));
    static constexpr uint64_t ram = 20 * image_bytes, scratch = 47 * image_bytes;
    const auto context = projection_context("model", "projector", width, nullptr);
    std::vector<std::string> paths;
    for (int i = 0; i < 68; ++i) {
        const auto path = tmp.dir / (std::to_string(i) + ".img");
        std::ofstream(path, std::ios::binary).put(static_cast<char>(i));
        paths.push_back(path.string());
    }
    const auto tight = tmp.dir / "disk";
    std::vector<int> encodes(68);
    int calls = 0;
    const auto encode = [&](const std::vector<uint8_t>& src, ImageProjection& image, std::string&) {
        assert(src.size() == 1 && src[0] < encodes.size());
        ++calls;
        const auto bits = 0x3f800000u + (uint32_t(src[0]) << 12) + ++encodes[src[0]];
        image.tokens = tokens; image.nx = 8; image.ny = 8; image.dim = width;
        image.rows.assign(width * tokens, std::bit_cast<float>(bits));
        return true;
    };
    using Prepared = std::vector<PreparedImageProjection>;
    ProjectionPreparation stats;
    std::string err;
    const auto prepare = [&](ProjectionCache& cache, const std::vector<std::string>& ins, Prepared& out,
                             const fs::path& dir = {}, uint64_t quota = 0,
                             uint64_t scratch_bytes = 0, bool write = true) {
        return prepare_projections(cache, context, width, dir, quota ? quota : budget, 32, ins, out, stats, err,
                                   {}, encode, ram, scratch_bytes ? scratch_bytes : scratch, write);
    };
    const auto first = [&](size_t n) {
        std::vector<std::string> request(paths.begin(), paths.begin() + n);
        request.insert(request.begin() + 13, paths[0]); // same image, distinct position
        return request;
    };
    const auto same_prefix = [&](const Prepared& old, const Prepared& next) {
        assert(old.size() <= next.size());
        for (size_t i = 0; i < old.size(); ++i)
            assert(old[i].span.digest == next[i].span.digest && old[i].projection_key == next[i].projection_key);
    };
    ProjectionCache live(ram);
    Prepared last, next;
    assert(prepare(live, first(38), last, tight) && calls == 38 && stats.duplicate == 1);
    auto scratch_file = last.back().scratch;
    assert(scratch_file);
    for (size_t n = 39; n <= 63; ++n) {
        assert(prepare(live, first(n), next, tight));
        same_prefix(last, next);
        assert(stats.encoded == 1 && calls == int(n) && stats.duplicate == 1);
        assert(next.back().scratch == scratch_file); // clean append does not recopy old rows
        last.swap(next);
        assert(prepare(live, first(n), next, tight));
        same_prefix(last, next);
        assert(stats.encoded == 0 && calls == int(n) && stats.disk == 0);
        assert(stats.retained_spill == n - 20);
        last.swap(next);
    }
    // With real Muse dimensions (1008 x 6656 F32) those 63 images would
    // use >1.5 GiB. Our scaled fixture forces the same quota transitions.
    assert(uint64_t{63} * 1008 * 6656 * sizeof(float) > (uint64_t{3} << 29));
    float byte{};
    assert(last.back().read(0, &byte, 1));
    assert(std::bit_cast<uint32_t>(byte) == (0x3f800001u + (62u << 12)));

    // A real capacity failure must remain bounded and leave exact old
    // projections reusable; the lower budget call cannot discard this working set.
    assert(!prepare(live, first(68), next, tight) && next.empty());
    assert(err.find("exceeds RAM and scratch budgets") != std::string::npos);
    const int after_failed = calls;
    assert(prepare(live, first(63), next, tight));
    same_prefix(last, next);
    assert(calls == after_failed && next.back().scratch == scratch_file);
    last.swap(next);

    // Replacing an old spill entry creates dead slots. Repeated edits
    // eventually compact, but neither a cancelled/oversized attempt nor
    // compaction may change another exact row.
    for (size_t i = 63; i < paths.size(); ++i) {
        auto edited = first(63);
        edited[25] = paths[i];
        assert(prepare(live, edited, next, tight));
        for (size_t k = 0; k < last.size(); ++k)
            if (k != 25) assert(last[k].span.digest == next[k].span.digest);
        last.swap(next);
    }
    assert(last.back().scratch != scratch_file);

    // Promote the exact same active rows, not their new-encoder variants,
    // into a store where they really fit, then restart empty.
    const auto roomy = tmp.dir / "roomy";
    const auto pre_promotion = calls;
    auto first_63_edited = first(63);
    first_63_edited[25] = paths.back();
    assert(prepare(live, first_63_edited, next, roomy, budget * 2));
    same_prefix(last, next);
    assert(calls == pre_promotion);
    ProjectionCache restarted(0);
    assert(prepare(restarted, first_63_edited, next, roomy, budget * 2));
    same_prefix(last, next);
    assert(stats.disk == 63 && stats.encoded == 0 && calls == pre_promotion);
}

void projection_restart_depends_on_newest_mark() {
    TempDir tmp;
    fs::create_directories(tmp.dir);
    const auto storage = tmp.dir / "disk";
    constexpr uint64_t limit = 24000, payload = 11500;
    const auto context = projection_context("owner", "projector", 8, nullptr);
    std::vector<std::string> paths;
    for (int i = 0; i < 3; ++i) {
        const auto path = tmp.dir / (std::to_string(i) + ".img");
        std::ofstream(path, std::ios::binary).put(static_cast<char>(i));
        paths.push_back(path.string());
    }
    const auto fill = [](uint64_t, uint8_t* out, size_t n) { std::memset(out, 42, n); return true; };
    const std::vector<int32_t> ids{31, 32, 33, 34, 35, 36};
    const auto stale = name_for("stale", ids.data(), 3);
    {
        Store store(storage, limit, 32);
        assert(store.save("stale", ids.data(), 3, 22400, {}, fill, {}));
    }

    int calls = 0;
    const auto encode = [&](const std::vector<uint8_t>& src, ImageProjection& out, std::string&) {
        out.tokens = 40; out.nx = 10; out.ny = out.dim = 4;
        out.rows.assign(160, std::bit_cast<float>(0x3f800000u + (uint32_t(src[0]) << 12) + ++calls));
        return true;
    };
    ProjectionPreparation stats;
    std::string err;
    ProjectionCache live(640);
    std::vector<PreparedImageProjection> prepared;
    assert(prepare_projections(live, context, 4, storage, limit, 32, paths, prepared, stats, err,
                               {}, encode, 640, 2 * 640));
    assert(calls == 3 && stats.scratch_bytes == 1280);
    for (size_t i = 0; i < prepared.size(); ++i) {
        prepared[i].span.begin = static_cast<int>(i * 41 + 1);
        prepared[i].span.end += static_cast<int>(i * 41 + 1);
    }
    constexpr int p = 140, l = 130;
    const std::vector<int32_t> seq(p + 1, 142);
    std::vector<ImageSpan> spans;
    for (const auto& image : prepared) spans.push_back(image.span);
    const auto identity = [&](int depth) { return image_prefix_identity("model", "projector", spans, depth); };
    const auto p_name = name_for(identity(p), seq.data(), p);
    {
        Store store(storage, limit, 32);
        ProjectionProtection rows;
        uint64_t row_bytes = 0;
        const auto marked_bytes = [&](int depth) { return payload + identity(depth).size() + depth * 4 + 40; };
        assert(persist_working_set(store, storage, prepared, 4, p, 23000, p_name, rows, row_bytes, {}) ==
               RestartProjectionStatus::Quota);
        assert(store.has(stale) && rows.empty()); // impossible reservation is nondestructive
        assert(persist_working_set(store, storage, prepared, 4, p, marked_bytes(p), p_name, rows, row_bytes, {}) ==
               RestartProjectionStatus::Complete);
        assert(!store.has(stale) && rows.size() == 3 && row_bytes == 3 * (640 + 104));
        assert(marked_bytes(p) + row_bytes <= limit && marked_bytes(p) + row_bytes + marked_bytes(l) > limit);
        assert(store.save(identity(p), seq.data(), p, payload, {}, fill, {}, rows));
    }

    ProjectionCache restarted(0);
    std::vector<PreparedImageProjection> after;
    assert(prepare_projections(restarted, context, 4, storage, limit, 32, paths, after, stats, err,
                               {}, encode, 640, 2 * 640));
    assert(stats.disk == 3 && stats.encoded == 0 && calls == 3);
    for (size_t i = 0; i < after.size(); ++i) assert(after[i].span.digest == prepared[i].span.digest);
    Store store(storage, limit, 32);
    auto matches = store.candidates_by_prefix(seq, 0, identity);
    assert(matches.size() == 1 && matches[0].depth == p);
}

void projection_replace_while_ram_is_live() {
    TempDir tmp;
    constexpr uint64_t budget = 1u << 20;
    const auto context = projection_context("model", "projector", 8, nullptr);
    const std::vector<uint8_t> source{1, 2, 3};
    ProjectionKey key{};
    assert(projection_key(context, source, key, {}));
    ProjectionCache a(16), b(16), restarted(0);
    int calls = 0;
    uint32_t bits = 0x3f800001;
    const auto encode = [&](const std::vector<uint8_t>&, ImageProjection& image, std::string&) {
        ++calls;
        image.tokens = image.nx = image.ny = 1;
        image.dim = 4;
        image.rows.assign(4, std::bit_cast<float>(bits));
        return true;
    };
    ProjectionOrigin hit;
    std::string err;
    const auto use = [&](ProjectionCache& cache) {
        return cache.resolve(key, source, 4, tmp.dir, budget, 2, hit, err, {}, encode);
    };
    const auto old = use(a);
    assert(old && calls == 1 && hit == ProjectionOrigin::Encoded);
    for (const auto& file : fs::directory_iterator(tmp.dir))
        if (file.path().extension() == ".f32") assert(fs::remove(file.path()));
    ++bits;
    const auto newer = use(b);
    assert(newer && newer->digest != old->digest && calls == 2);
    {
        Store locked(tmp.dir, budget, 2);
        assert(locked.projection_conflicts(key, old->digest));
        assert(!locked.projection_conflicts(key, newer->digest));
        auto absent = key; absent[0] ^= 1;
        assert(!locked.projection_conflicts(absent, old->digest));
    }
    const auto adopted = use(a);
    assert(adopted && adopted->digest == newer->digest && hit == ProjectionOrigin::Disk);
    const auto cold = use(restarted);
    assert(cold && cold->digest == newer->digest && hit == ProjectionOrigin::Disk && calls == 2);
}

void projection_store_integrity_and_quota() {
    TempDir tmp;
    constexpr uint64_t limit = 8192;
    const auto ctx = projection_context("model", "projector", 8, nullptr);
    assert(ctx != projection_context("model", "projector", 8, "SCALAR"));
    assert(ctx != projection_context("model", "different projector", 8, nullptr));
    assert(ctx != projection_context("model", "projector", 12, nullptr));
    auto record = [&](uint8_t content) {
        std::vector<uint8_t> source(3, content);
        ProjectionKey key{};
        ImageProjection image;
        image.tokens = 40;
        image.nx = 10; image.ny = image.dim = 4;
        image.rows.assign(160, std::bit_cast<float>(0x3f800004u + content));
        assert(projection_key(ctx, source, key, {}));
        assert(projection_digest(image, source, image.digest, {}));
        return std::tuple{std::move(source), key, std::move(image)};
    };
    auto [a, ka, ia] = record(1);
    auto [b, kb, ib] = record(2);
    auto [c, kc, ic] = record(3);
    const auto fill = [](uint64_t, uint8_t* out, size_t n) { std::memset(out, 4, n); return true; };
    int polls = 0;
    {
        Store store(tmp.dir, limit, 2);
        Store locked(tmp.dir, limit, 2);
        assert(store.ok() && !locked.ok());
        assert(store.save_projection(ka, ia, {}));
        assert(!store.save_projection(ka, ib, {})); // existing canonical exact bits retained
        auto exact = store.read_projection(ka, a, 4, {});
        assert(exact && exact->digest == ia.digest && exact->rows == ia.rows);
        assert(!store.read_projection(ka, a, 4, [&] { return ++polls < 2; }));
        assert(store.read_projection(ka, a, 4, {})); // cancellation was not corruption
    }
    {
        auto record_file = *std::find_if(fs::directory_iterator(tmp.dir), fs::directory_iterator(),
            [](const auto& file) { return file.path().extension() == ".f32"; });
        std::fstream f(record_file.path(), std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(74); f.put('\x3f'); f.close();  // one payload byte, not just a header failure
        Store store(tmp.dir, limit, 2);
        assert(!store.read_projection(ka, a, 4, {}));
        assert(!fs::exists(record_file.path()));
        assert(store.save_projection(ka, ia, {})); // same key can be repaired
        polls = 0;
        assert(!store.save_projection(kb, ib, [&] { return ++polls < 2; }));
        assert(!store.read_projection(kb, b, 4, {}));
        assert(std::none_of(fs::directory_iterator(tmp.dir), fs::directory_iterator(),
                            [](const auto& file) { return file.path().extension() == ".partial"; }));
        assert(store.save_projection(kb, ib, {}));
        assert(store.save_projection(kc, ic, {})); // capped at 1/4; oldest must be gone
        assert(!store.read_projection(ka, a, 4, {}));
        assert(store.read_projection(kb, b, 4, {}));
        assert(store.read_projection(kc, c, 4, {}));

        const std::vector<int32_t> ids{11, 12, 13, 14};
        const auto first = name_for("a", ids.data(), 1);
        assert(store.save("a", ids.data(), 1, 4020, {}, fill, {}));
        // A tight protected KV reservation can reclaim both projection
        // sidecars instead of refusing an otherwise feasible second KV.
        assert(store.save("a", ids.data(), 2, 4020, {first}, fill, {}));
        assert(store.has(first));
        assert(!store.save_projection(ka, ia, {})); // never evict KV to admit an image
        assert(store.candidates("a", ids, 0).size() == 2);
        uint64_t used = 0;
        for (const auto& f : fs::directory_iterator(tmp.dir)) used += f.file_size();
        assert(used <= limit);
    }
}
}

int main() {
    ring_math();
    head_major_checkpoint_regions();
    swa_edit_second_edit_branch_identity();
    bounded_image_input();
    numerical_identity_test();
    wire();
    visual_wire_and_store();
    store_test();
    paired_disk_wins_tie_after_ram_switch();
    exact_projection_requests();
    projection_store_integrity_and_quota();
    projection_active_working_set_under_pressure();
    projection_restart_depends_on_newest_mark();
    projection_replace_while_ram_is_live();
    std::puts("Muse exact projection cache: append, long overflow, restart, integrity and shared quota passed");
}
