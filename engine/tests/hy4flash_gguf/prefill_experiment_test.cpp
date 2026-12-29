#include "strata/hy4flash_gguf/expert_heat.hpp"
#include "strata/hy4flash_gguf/prefill_experiment.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace strata::hy4_flash;
namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

using ExpertBytes = std::array<uint8_t, 4>;
ExpertBytes payload(int e, int r) {
    return {uint8_t(e), uint8_t(e * 11 + r), uint8_t(31 - e), uint8_t(195 - r)};
}

void admission_bytes() {
    // All three planes differ by role and key. Before the fix a sorted
    // priority order read physical row i and silently bound different bytes.
    const std::vector<int32_t> priority{4, 1, 3, 0, 2};
    const std::vector<int32_t> compact_source{3, -1, 2, 1, 0};
    for (int role = 0; role < 3; ++role) {
        std::array<ExpertBytes, 5> identity_bank{}, compact_bank{};
        for (int e = 0; e < 5; ++e) {
            identity_bank[e] = payload(e, role);
            if (compact_source[e] >= 0) compact_bank[compact_source[e]] = payload(e, role);
        }
        for (int e : priority) {
            const int row = prefill_admit_source(e, 5, nullptr);
            require(row >= 0 && identity_bank[row] == payload(e, role), "identity admission bytes");
            const int compact = prefill_admit_source(e, 4, &compact_source);
            if (e == 1) require(compact == -1, "unstaged compact expert must be rejected");
            else require(compact >= 0 && compact_bank[compact] == payload(e, role), "compact admission bytes");
        }
        require(identity_bank[0] != payload(priority[0], role), "test must expose old sorted-bank mismatch");
    }
    require(prefill_admit_source(-1, 5, nullptr) == -1 &&
            prefill_admit_source(5, 5, nullptr) == -1 &&
            prefill_admit_source(0, 2, &compact_source) == -1, "admit source bounds");
}

void pitched_dma_plan() {
    const std::vector<uint64_t> offsets{400, 440, 480, 520, 560};
    require(prefill_pitched_offsets(offsets, 1, 3, 12, 40, 100), "valid nonzero base pitch");
    require(prefill_pitched_offsets(offsets, 0, 5, 40, 40, 40), "pitch equality allowed");
    auto swapped = offsets;
    std::swap(swapped[1], swapped[2]); // both endpoint offsets still suggest a valid pitch
    require(!prefill_pitched_offsets(swapped, 0, 5, 12, 40, 100), "interior swap must reject pitched copy");
    require(prefill_pitched_offsets(swapped, 3, 2, 12, 40, 100), "later valid span independent");
    swapped[2] = UINT64_MAX;
    require(!prefill_pitched_offsets(swapped, 2, 2, 12, 40, 100), "absent RAM source must reject");
    require(!prefill_pitched_offsets(offsets, 4, 2, 12, 40, 100), "source extent");
    require(!prefill_pitched_offsets(offsets, 1, 1, 12, 40, 100), "one row should be ordinary DMA");
    require(!prefill_pitched_offsets(offsets, 1, 3, 41, 40, 100), "pitch smaller than payload");
    require(!prefill_pitched_offsets(offsets, 1, 3, 12, 40, 32), "unsupported pitch");
    require(!prefill_pitched_offsets({UINT64_MAX-8, UINT64_MAX-4}, 0, 2, 4, 8, 100), "offset overflow");
    require(!prefill_pitched_offsets(offsets, 1, 3, 0, 40, 100), "empty payload");
}

void sparse_and_heat() {
    require(prefill_sparse_extent(4091, 0, 4091) && prefill_sparse_extent(4109, 0, 4109), "4K A/B short prompts");
    require(prefill_sparse_extent(4352, 4000, 352), "checkpoint suffix inside short prompt");
    require(!prefill_sparse_extent(4353, 4000, 353), "long prompt must not take sparse path for short suffix");
    require(!prefill_sparse_extent(4109, 4108, 2) && !prefill_sparse_extent(4109, -1, 1), "invalid history");
    require(prefill_route_heat_begin(4109, 0, 512) == 512, "exclude distant prompt rows");
    require(prefill_route_heat_begin(4109, 3584, 512) == 397, "capture only requested prompt tail");
    require(prefill_route_heat_begin(4109, 4096, 13) == 0, "capture final fragment");
    require(prefill_route_heat_begin(4109, 4108, 2) == 2, "exclude positions beyond prompt end");
    std::array<uint16_t, 6> heat_counts{};
    const int32_t row1[] = {4, 2, 0}, row2[] = {2, 4, 1}, bad[] = {0, 6, 3};
    require(prefill_route_histogram_add(heat_counts.data(), 6, row1, 3), "valid first actual router row");
    require(prefill_route_histogram_add(heat_counts.data(), 6, row2, 3), "valid next router row");
    require(heat_counts == std::array<uint16_t, 6>{1,1,2,0,2,0}, "route histogram");
    require(!prefill_route_histogram_add(heat_counts.data(), 6, bad, 3) && heat_counts[0] == 1, "reject row without partial update");
    ExpertHeat heat;
    heat.reset(6);
    heat.observe(2, heat_counts[2]);
    heat.observe(4, UINT16_MAX);
    heat.observe(4, heat_counts[4]);
    require(heat.score(2) == 2 && heat.score(4) == UINT16_MAX, "rank score publication and saturation");
    heat.advance_tokens(ExpertHeat::decay_tokens);
    require(heat.score(2) == 1 && heat.score(4) == UINT16_MAX / 2, "normal epoch ageing remains");
}
}
int main() {
    admission_bytes();
    pitched_dma_plan();
    sparse_and_heat();
    std::puts("hy4 prefill source rows, pitched copies, sparse bounds, and exact route heat: PASS");
}
