#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace strata::poly {

// The native disk header compares this entire byte string, not a shortened hash. It describes open file
// revisions and the effective state ABI; no prompt text, paths or model payload goes in it.
class CheckpointKey {
public:
    void number(uint64_t u) {
        for (int n = 0; n < 8; ++n) data_ += static_cast<char>(u >> (8 * n));
    }
    void text(std::string_view s) {
        number(s.size());
        data_.append(s);
    }
    void float_bits(float v) {
        uint32_t bits = 0;
        static_assert(sizeof bits == sizeof v);
        std::memcpy(&bits, &v, sizeof bits);
        number(bits);
    }
    const std::string& data() const { return data_; }
private:
    std::string data_;
};

// Short routing hint for the server's auto-save index, not the native compatibility check. A collision can
// choose an unnecessary candidate but cannot mount it into an engine with a different key.
inline std::string checkpoint_hint(std::string_view key) {
    uint64_t a = 14695981039346656037ull;
    uint64_t b = 0x9e3779b97f4a7c15ull;
    for (unsigned char c : key) {
        a = (a ^ c) * 1099511628211ull;
        b ^= uint64_t(c) + 0x9e3779b97f4a7c15ull + (b << 6) + (b >> 2);
    }
    char hint[33];
    std::snprintf(hint, sizeof hint, "%016llx%016llx", (unsigned long long) a, (unsigned long long) b);
    return hint;
}

} // namespace strata::poly
