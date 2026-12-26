#undef NDEBUG
#include "glimmer_checkpoint.hpp"
#include "glimmer_protocol.hpp"

#include <cassert>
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
}

int main() {
    ring_math();
    bounded_image_input();
    numerical_identity_test();
    wire();
    visual_wire_and_store();
    store_test();
}
