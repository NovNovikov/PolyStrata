#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::ds4::gguf::iq {

// IQ2_XXS, IQ2_XS and IQ2_S share this packed MMA operand loader. Match
// deq8<T> + mma_pack_w8_h2: multiply the FP32 block/sub-block scale by
// the integer grid value BEFORE rounding to half. Rounding dl itself
// first loses precision, and can round a nonzero scale to zero even
// when the actual weight is representable (e.g. d=0x0001, scale=0, g=43).
// Applying the sign after rounding is exact, including signed zero.
__device__ __forceinline__ uint4 mma_iq2_g_to_h2(uint2 g, uint32_t sg, float dl) {
    const __half2 p0 = __floats2half2_rn(dl * (float)(g.x & 255u), dl * (float)((g.x >> 8) & 255u));
    const __half2 p1 = __floats2half2_rn(dl * (float)((g.x >> 16) & 255u), dl * (float)(g.x >> 24));
    const __half2 p2 = __floats2half2_rn(dl * (float)(g.y & 255u), dl * (float)((g.y >> 8) & 255u));
    const __half2 p3 = __floats2half2_rn(dl * (float)((g.y >> 16) & 255u), dl * (float)(g.y >> 24));
    uint4 v;
    v.x = (*reinterpret_cast<const uint32_t*>(&p0)) ^ (((sg & 3u) * 0x40008000u) & 0x80008000u);
    v.y = (*reinterpret_cast<const uint32_t*>(&p1)) ^ ((((sg >> 2) & 3u) * 0x40008000u) & 0x80008000u);
    v.z = (*reinterpret_cast<const uint32_t*>(&p2)) ^ ((((sg >> 4) & 3u) * 0x40008000u) & 0x80008000u);
    v.w = (*reinterpret_cast<const uint32_t*>(&p3)) ^ ((((sg >> 6) & 3u) * 0x40008000u) & 0x80008000u);
    return v;
}
} // namespace strata::ds4::gguf::iq
