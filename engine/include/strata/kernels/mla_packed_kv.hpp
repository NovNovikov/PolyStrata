#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_PACKED_KV_HD __host__ __device__ __forceinline__
#else
#define STRATA_PACKED_KV_HD inline
#endif

namespace strata::kernels::packed_kv {

STRATA_PACKED_KV_HD unsigned nibble(const std::uint8_t* row, int i) {
    return (row[i >> 1] >> ((i & 1) * 4)) & 15u;
}
STRATA_PACKED_KV_HD int q4(const std::uint8_t* row, int i) {
    return static_cast<int>(nibble(row, i)) - 8;
}
STRATA_PACKED_KV_HD int q5(const std::uint8_t* row, int width, int i) {
    const unsigned high = (row[width / 2 + (i >> 3)] >> (i & 7)) & 1u;
    return static_cast<int>(nibble(row, i) | (high << 4)) - 16;
}

STRATA_PACKED_KV_HD float fp4_e2m1(unsigned raw) {
    constexpr float magnitudes[8] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    const float mag = magnitudes[raw & 7u];
    return raw & 8u ? -mag : mag;
}
STRATA_PACKED_KV_HD float ue4m3_decode(std::uint8_t raw) {
    const int e = (raw >> 3) & 15, m = raw & 7;
    if (e == 0) return ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f; // reserved, not a scale
    return ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}
// State the tie rule explicitly so the same source can be checked on the host without CUDA.
STRATA_PACKED_KV_HD int nearest_even(float x) {
    const int i = static_cast<int>(x);
    const float frac = x - static_cast<float>(i);
    return i + (frac > 0.5f || (frac == 0.5f && (i & 1)));
}
STRATA_PACKED_KV_HD std::uint8_t ue4m3_encode(float val) {
    if (!(val > 0.0f)) return 0u;
    if (val >= 448.0f) return 0x7Eu;
    int exp = 0;
    const float mant = frexpf(val, &exp);
    int e = exp - 1 + 7;
    if (e <= 0) return static_cast<std::uint8_t>(nearest_even(ldexpf(val, 9)));
    int m = nearest_even((mant * 2.0f - 1.0f) * 8.0f);
    if (m == 8) { m = 0; ++e; }
    // e=15 m=0..6 encode 256..448; only e=15 m=7 is reserved.
    return static_cast<std::uint8_t>((e << 3) | m);
}

}  // namespace strata::kernels::packed_kv

#undef STRATA_PACKED_KV_HD
