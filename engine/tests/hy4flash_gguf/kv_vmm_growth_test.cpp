#include "kv_vmm_growth.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>
#include <vector>

namespace {
struct Buffer {
    int id;
    std::size_t mapped_chunks = 1;
    std::vector<int> handles;
};
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "kv_vmm_growth_test: %s\n", message);
        std::exit(1);
    }
}
}  // namespace

int main() {
    // Two latent planes grow by two chunks each, two rope planes by one each.
    // Fail at every acquisition, including after several planes already grew.
    for (int fail_at = 0; fail_at <= 6; ++fail_at) {
        std::vector<Buffer> lat{{0,1,{0}}, {1,1,{10}}}, pe{{2,1,{20}}, {3,1,{30}}};
        const std::set<std::pair<int, std::size_t>> initial{{0,0},{1,0},{2,0},{3,0}};
        auto mapped = initial;
        int attempt = 0;
        auto map = [&](Buffer& b, std::size_t i, int& h) {
            if (attempt++ == fail_at) return false;
            h = b.id * 10 + int(i);
            check(mapped.emplace(b.id, i).second, "map attempted twice");
            return true;
        };
        auto discard = [&](Buffer& b, std::size_t i, int h) {
            check(h == b.id * 10 + int(i), "released the wrong handle");
            check(mapped.erase({b.id, i}) == 1, "released an existing or absent chunk");
        };
        auto ready = [&] {
            for (const auto& planes : {lat, pe}) {
                for (const auto& b : planes)
                    check(b.mapped_chunks == 1, "handles published before zero-fill completes");
            }
            return attempt++ != fail_at;
        };
        const auto grow = [&] {
            return strata::hy4_flash::detail::grow_kv_vmm<Buffer, int>(lat, 3, pe, 2, map, discard, ready);
        };
        check(!grow(), "failure did not propagate");
        check(mapped == initial, "failed grow left mapped pages behind");
        for (const auto& planes : {lat, pe}) {
            for (const auto& b : planes)
                check(b.mapped_chunks == 1 && b.handles == std::vector<int>{b.id * 10},
                      "failed grow published handles");
        }
        check(grow(), "retry did not complete");
        check(mapped.size() == 10, "successful retry mapped the wrong number of chunks");
        for (const auto& b : lat) check(b.mapped_chunks == 3 && b.handles.size() == 3, "bad latent commit");
        for (const auto& b : pe) check(b.mapped_chunks == 2 && b.handles.size() == 2, "bad rope commit");
    }
    std::puts("kv_vmm_growth_test: PASS (failure at all six mapping positions and zero-fill sync, no leaked pages, retry commits)");
}
