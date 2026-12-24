// Standalone smoke test for Hy4.1-flash support in Strata (own_rows 14 quant formats + Engram FP8/IQ4_NL).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "own/act_format.hpp"
#include <array>
#include <random>
#include <algorithm>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Independent emulation of GPU lane ownership and simultaneous XOR shuffles, not the
// CPU kernel's superblock-first iteration or its in-place reduction. The real Q5_K_M
// experts have width 1536; two superblocks revisit each of the first 16 warp lanes.
static float q5_cuda_order(const std::uint8_t* w, int width, const strata::hy4_flash::own::ActBlock* x) {
    namespace rows = strata::hy4_flash::cpu::own_rows;
    auto fp16 = [](const std::uint8_t* p) {
        return rows::half_to_float(static_cast<std::uint16_t>(p[0] | (unsigned(p[1]) << 8)));
    };
    std::array<float, 32> sums{};
    for (int lane = 0; lane < 32; ++lane) {
        const int group = lane % 8;
        for (int block = lane / 8; block < width / 256; block += 4) {
            const auto* b = w + block * 176;
            const auto* sc = b + 4;
            int scale = 0, minimum = 0;
            if (group < 4) {
                scale = sc[group] % 64;
                minimum = sc[4 + group] % 64;
            } else {
                scale = sc[group + 4] % 16 + 16 * (sc[group - 4] / 64);
                minimum = sc[group + 4] / 16 + 16 * (sc[group] / 64);
            }
            const auto& a = x[8 * block + group];
            int dot = 0, qsum = 0;
            for (int i = 0; i < 32; ++i) {
                const int packed = b[48 + 32 * (group / 2) + i];
                const int nibble = group % 2 ? packed / 16 : packed % 16;
                const int high = (b[16 + i] >> group) & 1;
                dot += (nibble + 16 * high) * int(a.q[i]);
                qsum += int(a.q[i]);
            }
            sums[lane] = std::fma(float(dot), (fp16(b) * float(scale)) * a.d, sums[lane]);
            sums[lane] = std::fma(-float(qsum), (fp16(b + 2) * float(minimum)) * a.d, sums[lane]);
        }
    }
    for (int stride = 16; stride > 0; stride /= 2) {
        const auto old = sums;
        for (int lane = 0; lane < 32; ++lane) sums[lane] = old[lane] + old[lane ^ stride];
    }
    return sums[0];
}

static bool check_q5_cuda_order() {
    namespace rows = strata::hy4_flash::cpu::own_rows;
    using strata::hy4_flash::own::ActBlock;
    constexpr int width = 1536, nr = 3, nt = 11;
    const auto rb = rows::row_bytes(rows::kTypeQ5_K, width);
    std::mt19937 rng(11407);
    std::vector<std::uint8_t> weights(nr * rb);
    for (auto& byte : weights) byte = static_cast<std::uint8_t>(rng());
    // Finite, nonzero half scales and otherwise arbitrary 6-bit scales, minima and quants.
    for (size_t off = 0; off < weights.size(); off += 176) {
        for (int scale_off : {0, 2}) {
            const uint16_t scale = static_cast<uint16_t>(0x2400 + (rng() & 0x7ff));
            weights[off + scale_off] = static_cast<std::uint8_t>(scale);
            weights[off + scale_off + 1] = static_cast<std::uint8_t>(scale >> 8);
        }
    }
    std::array<std::vector<ActBlock>, nt> activations;
    std::array<const void*, nt> act;
    std::array<std::array<float, nr>, nt> values{};
    std::array<float*, nt> out;
    for (int t = 0; t < nt; ++t) {
        activations[t].resize(width / 32);
        std::array<float, width> x{};
        for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 257.0f;
        rows::scalar_kernels().quant(x.data(), width, activations[t].data());
        act[t] = activations[t].data();
        out[t] = values[t].data();
    }
    rows::scalar_kernels().for_type(rows::kTypeQ5_K)(weights.data(), rb, width, act.data(), nt, 0, nr, out.data());
    int different = 0;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < nr; ++r) {
            const float expected = q5_cuda_order(weights.data() + r * rb, width, activations[t].data());
            if (std::memcmp(&expected, &values[t][r], sizeof(float)) != 0) ++different;
        }
    std::printf("Q5_K CUDA-order CPU parity: %d/%d exact floats (1536 width, 3 rows, 11 activation rows)\n",
                nr * nt - different, nr * nt);
    return different == 0;
}

int main() {
    namespace rows = strata::hy4_flash::cpu::own_rows;
    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    struct Case { int type; int elems; std::size_t bytes; const char* name; };
    const Case cases[] = {
        {rows::kTypeQ8_0,    32,  34,  "Q8_0"},
        {rows::kTypeQ2_K,    256, 84,  "Q2_K"},
        {rows::kTypeQ3_K,    256, 110, "Q3_K"},
        {rows::kTypeQ4_K,    256, 144, "Q4_K"},
        {rows::kTypeQ5_K,    256, 176, "Q5_K"},
        {rows::kTypeQ6_K,    256, 210, "Q6_K"},
        {rows::kTypeIQ2_XXS, 256, 66,  "IQ2_XXS"},
        {rows::kTypeIQ2_XS,  256, 74,  "IQ2_XS"},
        {rows::kTypeIQ2_S,   256, 82,  "IQ2_S"},
        {rows::kTypeIQ3_XXS, 256, 98,  "IQ3_XXS"},
        {rows::kTypeIQ3_S,   256, 110, "IQ3_S"},
        {rows::kTypeIQ4_XS,  256, 136, "IQ4_XS"},
        {rows::kTypeMXFP4,   32,  17,  "MXFP4"},
        {rows::kTypeNVFP4,   64,  36,  "NVFP4"},
    };
    for (const auto& c : cases) {
        check(rows::type_supported(c.type), c.name);
        check(rows::block_elems(c.type) == c.elems, c.name);
        check(rows::block_bytes(c.type) == c.bytes, c.name);
        check(rows::row_bytes(c.type, 1536) == (std::size_t(1536) / c.elems) * c.bytes, c.name);
    }

    // Engram IQ4_NL (type 20): 32 values / 18 bytes.
    check(rows::block_elems(rows::kTypeIQ4_NL) == 32, "IQ4_NL elems");
    check(rows::block_bytes(rows::kTypeIQ4_NL) == 18, "IQ4_NL bytes");

    // Verify dequant_iq4_nl_row: scale = 1.0 (fp16 0x3C00), nibble 0 -> -127, nibble 15 -> +113.
    {
        std::uint8_t blk[18] = {};
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk[2] = 0xF0;  // lo=0 (-127), hi=15 (+113)
        float out[32] = {};
        strata::hy4_flash::dequant_iq4_nl_row(blk, 32, out);
        check(out[0] == -127.0f, "IQ4_NL lo=0 -> -127");
        check(out[16] == 113.0f, "IQ4_NL hi=15 -> +113");
    }

    // Verify dequant_f8_e4m3_row (AngelSlim Engram FP8 without scale): 0x38 -> 1.0, 0xB8 -> -1.0.
    {
        const std::uint8_t src[4] = {0x00, 0x38, 0xB8, 0x7F};
        float out[4] = {};
        strata::hy4_flash::dequant_f8_e4m3_row(src, 4, out);
        check(out[0] == 0.0f, "FP8 0x00 -> 0.0");
        check(out[1] == 1.0f, "FP8 0x38 -> 1.0");
        check(out[2] == -1.0f, "FP8 0xB8 -> -1.0");
        check(std::isnan(out[3]), "FP8 0x7F -> NaN");
    }

    check(check_q5_cuda_order(), "Q5_K row CPU reduction must equal CUDA lane/FMA order bitwise");

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (14 quant formats + IQ4_NL + F8_E4M3)\n");
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
