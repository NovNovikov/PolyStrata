#include "strata/kernels/mla_packed_kv.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::kernels::packed_kv;
namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "kv_packed_test: %s\n", message);
        std::exit(1);
    }
}
}
int main() {
    for (unsigned raw = 0; raw <= 126; ++raw) {
        const int e = raw >> 3, m = raw & 7;
        const float ref = e ? std::ldexp(float(8+m), e-10) : std::ldexp(float(m), -9);
        check(ue4m3_decode(raw) == ref, "wrong UE4M3 decode");
        check(ue4m3_encode(ref) == raw, "UE4M3 representable scale did not round trip");
        if (raw < 126) {
            const float next = ue4m3_decode(raw+1), middle = (ref+next)*0.5f;
            check(ue4m3_encode(middle) == raw+(raw&1), "UE4M3 tie not rounded to even");
            check(ue4m3_encode(std::nextafter(middle, ref)) == raw, "UE4M3 rounded up too early");
            check(ue4m3_encode(std::nextafter(middle, next)) == raw+1, "UE4M3 rounded down too late");
        }
    }
    check(ue4m3_encode(256.0f) == 0x78 && ue4m3_encode(416.0f) == 0x7D, "top exponent clamped incorrectly");
    check(ue4m3_encode(1.e20f) == 0x7E && ue4m3_encode(-1.0f) == 0, "UE4M3 saturation");
    check(ue4m3_encode(std::numeric_limits<float>::quiet_NaN()) == 0, "UE4M3 NaN guard");
    for (const int width : {32, 256, 512, 1024}) {
        std::vector<std::uint8_t> bytes(width/2+width/8, 0), compact4(width/2,0);
        std::vector<int> expected(width);
        for (int i = 0; i < width; ++i) {
            const int v = (i*19+(i>>5)*3+7)%32;
            expected[i]=v;
            compact4[i/2] |= (v&15) << ((i&1)*4);
            bytes[i/2] |= (v&15) << ((i&1)*4);
            bytes[width/2+i/8] |= (v>>4) << (i&7);
        }
        for (int i = 0; i < width; ++i) {
            check(q4(compact4.data(),i) == (expected[i]&15)-8, "Q4 nibble");
            check(nibble(bytes.data(),i) == unsigned(expected[i]&15), "NVFP4 nibble");
            check(q5(bytes.data(),width,i) == expected[i]-16, "Q5 high-bit plane");
        }
    }
    std::puts("kv_packed_test: PASS (UE4M3 all 127 codes and midpoint ties, Q4/Q5/NVFP4 row indexing 32/256/512/1024)");
}
