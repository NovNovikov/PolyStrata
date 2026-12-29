#include "mimo2_attn_workspace.hpp"

#include <array>
#include <cstdio>
#include <vector>

using strata::poly::Mimo2Partials;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (false)

int main() {
    Mimo2Partials a, b;
    std::array<float, 4> memory{};
    std::vector<size_t> attempts;
    std::vector<float*> released;
    size_t i = 0, cap = 4096;
    auto allocate = [&](size_t n) -> float* {
        attempts.push_back(n);
        return n > cap ? nullptr : &memory.at(i++);
    };
    auto retire = [&](float* p) { released.push_back(p); };

    // Cold capture performs no allocation. Two engine owners do not share
    // addresses merely because their needed sizes happen to match.
    CHECK(a.get(64, true, allocate) == nullptr && attempts.empty());
    const auto* old = a.get(64, false, allocate);
    const auto* other = b.get(64, false, allocate);
    CHECK(old && other && old != other);
    CHECK(a.get(64, true, allocate) == old && attempts.size() == 2);
    CHECK(a.get(128, true, allocate) == nullptr && attempts.size() == 2);

    // Reproduce the OOM followed by a smaller compatible call, both eager
    // and recorded. Neither the old capacity nor the old pointer is lost.
    cap = 64;
    CHECK(a.get(65, false, allocate) == nullptr);
    CHECK(attempts == (std::vector<size_t>{64,64,128,65}));
    CHECK(a.get(64, false, allocate) == old);
    CHECK(a.get(64, true, allocate) == old && attempts.size() == 4);

    // Growth with a smaller exact fallback records the ACTUAL grant. A
    // captured graph keeps its old address alive until the owner's teardown.
    cap = 65;
    const auto* exact = a.get(65, false, allocate);
    CHECK(exact && exact != old && exact != other);
    CHECK(a.get(66, true, allocate) == nullptr);
    CHECK(a.get(65, true, allocate) == exact && released.empty());

    cap = 4096;
    const auto* grown = a.get(66, false, allocate);
    CHECK(grown && grown != exact && grown != old);
    CHECK(attempts.back() == 130 && a.get(130, true, allocate) == grown);
    a.release(retire);
    CHECK(released.size() == 3 && released[0] == old && released[1] == exact && released[2] == grown);
    CHECK(a.get(64, true, allocate) == nullptr);
    CHECK(b.get(64, true, allocate) == other);
    a.release(retire);
    b.release(retire);
    CHECK(released.size() == 4 && released.back() == other);
    std::puts("ok: split-K OOM transaction, exact-size fallback, capture retention and separate owners");
}
