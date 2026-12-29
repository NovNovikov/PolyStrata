#include "draft_tail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using strata::poly::target_draft_tail;

namespace {

using Row = std::array<float, 3>;
constexpr std::array<Row, 4> r{{{1.f, -2.f, 3.f}, {2.f, 5.f, -4.f}, {6.f, -4.f, 5.f}, {3.f, -7.f, 2.f}}};
constexpr Row lm_weight{2.f, 0.5f, 4.f}, mtp_weight{0.25f, 3.f, 1.5f};

Row norm(Row row, const Row& weight) {
    float sum = 0.f;
    for (float x : row) sum += x * x;
    const float inv = 1.f / std::sqrt(sum / row.size() + 1.e-6f);
    for (size_t i = 0; i < row.size(); ++i) row[i] *= inv * weight[i];
    return row;
}

void expect(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void test() {
    // MTP's saved row 0 is the preceding token and must survive a multi-row target call.
    std::array<float, 15> hn{}, scratch{};
    const Row preceding{11.f, 19.f, 31.f};
    std::copy(preceding.begin(), preceding.end(), hn.begin());
    int normed_count = 0, copied_count = 0;
    const auto copy = [&](int first, int rows, float* dst) {
        copied_count += rows;
        for (int i = 0; i < rows; ++i) std::copy(r[first + i].begin(), r[first + i].end(), dst + 3 * i);
    };
    const auto normalize = [&](int first, int rows, float* dst) {
        normed_count += rows;
        for (int i = 0; i < rows; ++i) {
            const Row row = norm(r[first + i], lm_weight);
            std::copy(row.begin(), row.end(), dst + 3 * i);
        }
    };
    const auto read = [](const float* p) { return Row{p[0], p[1], p[2]}; };

    // Verify/window needs every target row both as a raw draft state and as normalized logits input.
    float* out = target_draft_tail(1, 3, true, true, hn.data() + 3, scratch.data(), copy, normalize);
    expect(out == scratch.data() && normed_count == 3 && copied_count == 3, "MiMo output buffers alias");
    expect(read(hn.data()) == preceding, "target tail overwrote the prior committed hidden row");
    for (size_t i = 0; i < 3; ++i) {
        expect(read(hn.data() + 3 + i * 3) == r[1 + i], "MiMo did not stash the raw residual");
        expect(read(out + i * 3) == norm(r[1 + i], lm_weight), "target head no longer gets exactly one output norm");
    }
    const Row accepted = read(hn.data() + 6); // keep two, not the rejected third row
    expect(norm(accepted, mtp_weight) == norm(r[2], mtp_weight), "MTP head input differs from raw-then-hnorm");
    expect(norm(accepted, mtp_weight) != norm(norm(r[2], lm_weight), mtp_weight), "old and new paths not distinguished");

    // A read with no logits fills only the raw draft rows; no extra normalization needed.
    out = target_draft_tail(0, 2, false, true, hn.data() + 3, scratch.data(), copy, normalize);
    expect(!out && normed_count == 3 && copied_count == 5 && read(hn.data() + 6) == r[1], "MiMo prefill draft state");

    // MiMo without MTP and other architectures with MTP retain their original head inputs.
    out = target_draft_tail(3, 1, true, true, nullptr, scratch.data(), copy, normalize);
    expect(out == scratch.data() && read(out) == norm(r[3], lm_weight) && copied_count == 5, "no-draft logits changed");
    out = target_draft_tail(3, 1, true, false, hn.data() + 3, scratch.data(), copy, normalize);
    expect(out == hn.data() + 3 && read(out) == norm(r[3], lm_weight) && copied_count == 5, "legacy draft input changed");
    out = target_draft_tail(0, 1, false, false, hn.data() + 3, scratch.data(), copy, normalize);
    expect(out == hn.data() + 3 && read(out) == norm(r[0], lm_weight) && copied_count == 5, "legacy draft prefill changed");
}

}  // namespace

int main() {
    try {
        test();
        std::puts("draft tail PASS: MiMo prefill/verify/accepted raw rows, normed target head, no-draft and legacy");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
