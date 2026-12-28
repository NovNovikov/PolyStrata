// The same ModelFile::pread_at used by resident RAM planes and GPU staging, without a model or CUDA.
// On Windows QueryWorkingSetEx checks the *process mapping*, not the OS's buffered file cache.
#include "gguf_fixture.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "strata/hy4flash_gguf/peer_tier.hpp"
#include "strata/hy4flash_gguf/resident_peer_io.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
#include <thread>

#ifdef _WIN32
#include <psapi.h>
#include <winioctl.h>
#endif

namespace {
namespace fs = std::filesystem;
using strata::hy4_flash::ModelFile;
constexpr uint64_t k4GiB = uint64_t{1} << 32;
constexpr std::size_t kMiB = 1u << 20;
constexpr int kExperts = 12;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct TempDir {
    fs::path path = fs::temp_directory_path() /
        ("strata-hy4-pread-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directory(path); }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

struct Payload {
    const char* name;
    uint64_t offset; // relative to this shard's data section
    std::array<uint64_t, 4> shape;
    uint32_t type;
    uint8_t seed;
    std::size_t bytes() const {
        strata::TensorInfo t;
        t.shape.assign(shape.begin(), shape.end());
        t.type = type;
        return static_cast<std::size_t>(strata::tensor_payload_bytes(t));
    }
};

const Payload gate{"blk.1.ffn_gate_exps.weight", k4GiB - 64 * 1024, {256, 2048, kExperts, 1}, 13, 11};
const Payload up{"blk.1.ffn_up_exps.weight", k4GiB + 8 * kMiB, {256, 2048, kExperts, 1}, 13, 73};
const Payload down{"blk.1.ffn_down_exps.weight", k4GiB + 2 * kMiB, {256, 2048, kExperts, 1}, 14, 201};
const Payload engram{"per_layer_token_embd.weight", k4GiB + 16 * kMiB, {96, 2048, 1, 1}, 20, 42};

uint64_t write_shard(const fs::path& path, uint16_t index, std::array<const Payload*, 2> tensors) {
    std::vector<char> header;
    const auto put = [&](auto value) {
        const auto* p = reinterpret_cast<const char*>(&value);
        header.insert(header.end(), p, p + sizeof(value));
    };
    const auto str = [&](std::string_view s) {
        put(static_cast<uint64_t>(s.size()));
        header.insert(header.end(), s.begin(), s.end());
    };
    put(uint32_t{0x46554747}); put(uint32_t{3}); put(uint64_t{2}); put(uint64_t{index ? 3u : 4u});
    if (index == 0) {
        str("general.architecture"); put(uint32_t{8}); str("hy_v4_flash");
    }
    str("split.no"); put(uint32_t{2}); put(index);
    str("split.count"); put(uint32_t{2}); put(uint16_t{2});
    str("split.tensors.count"); put(uint32_t{5}); put(int32_t{4});
    for (const Payload* t : tensors) {
        str(t->name); put(uint32_t{4});
        for (const auto d : t->shape) put(d);
        put(t->type); put(t->offset);
    }
    header.resize((header.size() + 31) / 32 * 32, 0);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out.write(header.data(), header.size())), "cannot create GGUF header");
    }
#ifdef _WIN32
    // Fail on a filesystem that cannot make this sparse rather than allocating multiple GiB.
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    require(file != INVALID_HANDLE_VALUE, "cannot open sparse test shard");
    DWORD returned = 0;
    const BOOL sparse = DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr);
    CloseHandle(file);
    require(sparse != 0, "test requires a sparse-capable Windows temp filesystem");
#endif
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    std::array<char, 64 * 1024> buffer{};
    for (const auto* t : tensors) {
        f.seekp(static_cast<std::streamoff>(header.size() + t->offset));
        for (std::size_t at = 0, size = t->bytes(); at < size;) {
            const std::size_t n = std::min(buffer.size(), size - at);
            for (std::size_t i = 0; i < n; ++i) buffer[i] = static_cast<char>(fixture::pattern(t->seed, at + i));
            f.write(buffer.data(), n);
            at += n;
        }
    }
    f.close();
    require(static_cast<bool>(f), "cannot write sparse GGUF tensors");
    return header.size();
}

bool matches(const Payload& t, std::size_t offset, const uint8_t* bytes, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (bytes[i] != fixture::pattern(t.seed, offset + i)) return false;
    return true;
}

#ifdef _WIN32
struct MappedPages {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> pages;

    void add(const void* ptr, std::size_t n) {
        require(ptr != nullptr, "tensor has no mapped view");
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        const uintptr_t page = info.dwPageSize, base = reinterpret_cast<uintptr_t>(ptr);
        for (uintptr_t p = ((base + page - 1) / page) * page; p + page <= base + n; p += page) {
            PSAPI_WORKING_SET_EX_INFORMATION s{};
            s.VirtualAddress = reinterpret_cast<void*>(p);
            pages.push_back(s);
        }
    }
    std::size_t resident() {
        require(!pages.empty(), "test has no full tensor pages");
        require(K32QueryWorkingSetEx(GetCurrentProcess(), pages.data(), static_cast<DWORD>(pages.size() * sizeof(pages[0]))),
                "QueryWorkingSetEx failed");
        return std::count_if(pages.begin(), pages.end(), [](const auto& p) { return p.VirtualAttributes.Valid; });
    }
};
#endif
}

int main() try {
    TempDir dir;
    const auto first = dir.path / "hy41-00001-of-00002.gguf";
    const auto second = dir.path / "hy41-00002-of-00002.gguf";
    const auto head0 = write_shard(first, 0, {&gate, &up});
    const auto head1 = write_shard(second, 1, {&down, &engram});
    const ModelFile model(second.string()); // Open from shard 2: offsets must still route to the right file.
    const auto offset = [&](const Payload& p) {
        const auto* t = model.info(p.name);
        require(t && strata::tensor_payload_bytes(*t) == p.bytes(), "tensor missing or incorrect payload size");
        return model.data_start() + t->offset;
    };
    std::string physical_file;
    uint64_t physical_offset = 0;
    require(model.physical(offset(gate), gate.bytes(), physical_file, physical_offset) &&
            physical_file == first.string() && physical_offset == head0 + gate.offset &&
            physical_offset < k4GiB && physical_offset + gate.bytes() > k4GiB, "bad shard 1 offset");
    require(model.physical(offset(down), down.bytes(), physical_file, physical_offset) &&
            physical_file == second.string() && physical_offset == head1 + down.offset &&
            physical_offset > k4GiB, "bad shard 2 offset");

    const std::array<const Payload*, 3> roles = {&gate, &up, &down};
#ifdef _WIN32
    MappedPages expert_pages, engram_pages;
    for (const auto* p : roles) expert_pages.add(model.at(offset(*p), p->bytes()), p->bytes());
    engram_pages.add(model.at(offset(engram), engram.bytes()), engram.bytes());
    const auto before = expert_pages.resident();
#endif
    // Write directly to host pool slots and alternating GPU staging banks, using the same
    // per-plane/slice offsets as prepare_experts. Both are ordinary host buffers in this no-GPU test.
    for (const auto* p : roles) {
        const auto per = p->bytes() / kExperts;
        std::vector<uint8_t> ram(per * (kExperts - 3));
        std::vector<uint8_t> staging(2 * per);
        for (int e = 0; e < kExperts; ++e) {
            auto* target = e < 3 ? staging.data() + (e % 2) * per : ram.data() + (e - 3) * per;
            require(model.pread_at(offset(*p) + e * per, target, per), "cannot load resident plane");
            require(matches(*p, e * per, target, per), "incorrect resident plane bytes");
        }
    }
#ifdef _WIN32
    const auto after_init = expert_pages.resident();
    std::cout << "expert mapped pages before=" << before << " after resident load=" << after_init
              << " sampled=" << expert_pages.pages.size() << '\n';
    require(after_init <= before, "resident loading brought expert mmap pages into the process working set");
#endif

    // Window peer admission: mix an owned RAM plane with direct reads from both shards.
    uint64_t plane_base[3] = {offset(gate), offset(up), offset(down)};
    std::size_t plane_size[3] = {gate.bytes() / kExperts, up.bytes() / kExperts, down.bytes() / kExperts};
    const uint64_t expert = 4;
    std::vector<uint8_t> ram(plane_size[0]), peer_stage;
    require(model.pread_at(plane_base[0] + expert * plane_size[0], ram.data(), ram.size()), "bad RAM fixture slice");
    int reads = 0;
    const auto ram_plane = [&](int role) -> const uint8_t* { return role == 0 ? ram.data() : nullptr; };
    const auto pread = [&](uint64_t off, void* dst, std::size_t len) { ++reads; return model.pread_at(off, dst, len); };
    require(strata::hy4_flash::stage_resident_peer_expert(peer_stage, plane_base, plane_size, expert, ram_plane, pread) &&
            reads == 2, "peer staging did not use RAM for the resident plane and pread for the others");
    std::size_t pos = 0;
    for (int role = 0; role < 3; ++role) {
        require(matches(*roles[role], expert * plane_size[role], peer_stage.data() + pos, plane_size[role]),
                "peer staging differs byte-for-byte");
        pos += plane_size[role];
    }
    require(!strata::hy4_flash::stage_resident_peer_expert(peer_stage, plane_base, plane_size, expert, ram_plane,
                [](uint64_t, void*, std::size_t) { return false; }), "failed positioned read published peer staging");

    // Windows resident borrow/restore source strips every mapping/direct-DMA callback.
    strata::hy4_flash::PeerExpertTier::BorrowedHostSource borrow;
    borrow.map_at = [](uint64_t, std::size_t) -> const void* { throw std::logic_error("mmap expert trap"); };
    borrow.is_pinned = [](const void*, std::size_t) { throw std::logic_error("pinned expert trap"); return false; };
    borrow.copy_pinned_async = [](void*, const void*, std::size_t, void*) { throw std::logic_error("DMA expert trap"); return -1; };
    borrow.pread_at = pread;
    borrow.use_positioned_reads_only();
    require(!borrow.map_at && !borrow.is_pinned && !borrow.copy_pinned_async && borrow.pread_at &&
            borrow.pread_at(plane_base[2], peer_stage.data(), plane_size[2]) &&
            matches(down, 0, peer_stage.data(), plane_size[2]), "peer borrowed restore did not enforce pread-only input");

    // Shared handles, independent offsets. Include unaligned overlapping reads and both shards.
    constexpr int n_threads = 8, n_reads = 128;
    std::atomic<int> ready{0}, wrong{0};
    std::array<std::thread, n_threads> threads;
    for (int i = 0; i < n_threads; ++i) {
        threads[i] = std::thread([&, i] {
            std::array<uint8_t, 8195> bytes{};
            ready.fetch_add(1);
            while (ready.load() != n_threads) std::this_thread::yield();
            for (int j = 0; j < n_reads; ++j) {
                const auto& p = *roles[(i + j) % roles.size()];
                const auto pos = (std::size_t(i) * 65537 + std::size_t(j) * 32719) % (p.bytes() - bytes.size());
                if (!model.pread_at(offset(p) + pos, bytes.data(), bytes.size()) ||
                    !matches(p, pos, bytes.data(), bytes.size())) ++wrong;
            }
        });
    }
    for (auto& t : threads) t.join();
    require(wrong.load() == 0, "concurrent shard slices differ");

    // A read over the 64 MiB Windows chunk boundary, ending inside the mostly sparse fixture.
    constexpr std::size_t prefix = 64 * kMiB - 37, tail = 4099;
    {
        std::vector<uint8_t> large(prefix + tail, 0xff);
        require(model.pread_at(offset(gate) - prefix, large.data(), large.size()), "multi-chunk read failed");
        require(std::all_of(large.begin(), large.begin() + prefix, [](uint8_t b) { return b == 0; }) &&
                matches(gate, 0, large.data() + prefix, tail), "incorrect multi-chunk bytes");
    }
    const auto shard_end = offset(up) + up.bytes();
    uint8_t sentinel = 0xaa;
    require(model.pread_at(shard_end, nullptr, 0) && !model.pread_at(shard_end, &sentinel, 1) &&
            !model.pread_at(UINT64_MAX, &sentinel, 1) && sentinel == 0xaa, "EOF/out-of-range read accepted");
#ifdef _WIN32
    const auto after = expert_pages.resident();
    std::cout << "expert mapped pages after concurrent/chunked reads=" << after << '\n';
    require(after <= before, "positioned reads brought expert mmap pages into the process working set");
#endif

    // The Engram view remains the original mmap shard. Compare only after measuring expert pages.
    const auto* table = static_cast<const uint8_t*>(model.at(offset(engram), engram.bytes()));
    require(table && matches(engram, 0, table, engram.bytes()), "mmap Engram contents differ");
#ifdef _WIN32
    require(engram_pages.resident() > 0, "QueryWorkingSetEx did not detect the touched Engram view");
    // Positive control in the same expert ranges: the old copy path *does* fault expert pages.
    const auto* mapped = static_cast<const uint8_t*>(model.at(offset(up), up.bytes()));
    require(mapped && matches(up, 0, mapped, up.bytes()), "mmap expert bytes differ");
    require(expert_pages.resident() > after, "QueryWorkingSetEx did not detect the touched expert view");
#endif
    std::cout << "PASS 36 resident slices, " << n_threads * n_reads
              << " parallel reads, two shards, 64-bit offsets, peer staging/restore, chunk boundary, EOF, mmap Engram\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "hy4_resident_pread_test: " << e.what() << '\n';
    return 1;
}
