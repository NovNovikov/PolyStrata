#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace strata::poly::mimo_dflash {

enum class TableLayout { invalid, private_tables, borrowed_target };
inline constexpr TableLayout table_layout(bool embedding, bool head, bool mask) {
    if (embedding && head && !mask) return TableLayout::private_tables;
    if (!embedding && !head && mask) return TableLayout::borrowed_target;
    return TableLayout::invalid;
}

// SHA-256 of the entire encoded tokenizer.ggml.tokens value (including the
// array element type and count), from the Xiaomi MOPD tokenizer as converted
// by ggml-org at fa1fa132b750e66281864dc378d15aac2cf6bf1d. Compact drafters
// deliberately have no token table; geometry alone is not a token-ID proof.
inline constexpr std::array<uint8_t, 32> kMopdVocabSha{
    0xbe,0x44,0xe8,0x37,0x29,0x12,0xdc,0x24,0x3e,0xe5,0x67,0x3f,0x46,0xf8,0xc4,0xdf,
    0x79,0xc1,0x81,0xb0,0xd2,0x66,0x4b,0x02,0xf9,0x2d,0x31,0x85,0xb2,0xff,0x97,0x65,
};

// Small streaming SHA-256, FIPS 180-4, to avoid a new platform crypto dependency
// for a one-time descriptor check. Tests include standard padding boundary vectors.
class VocabSha256 {
public:
    void update(const uint8_t* src, size_t size) {
        total_ += size;
        for (size_t i = 0; i < size; ++i) {
            block_[used_++] = src[i];
            if (used_ == block_.size()) { transform(); used_ = 0; }
        }
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = total_ * 8;
        block_[used_++] = 0x80;
        if (used_ > 56) {
            while (used_ < 64) block_[used_++] = 0;
            transform(); used_ = 0;
        }
        while (used_ < 56) block_[used_++] = 0;
        for (int i = 0; i < 8; ++i) block_[56+i] = uint8_t(bits >> (56-8*i));
        transform();
        std::array<uint8_t, 32> hash{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) hash[4*i+j] = uint8_t(state_[i] >> (24-8*j));
        return hash;
    }
private:
    void transform() {
        static constexpr uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = block_.data() + 4*i;
            w[i] = (uint32_t(p[0])<<24) | (uint32_t(p[1])<<16) | (uint32_t(p[2])<<8) | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t a=w[i-15], b=w[i-2];
            w[i] = w[i-16] + (std::rotr(a,7)^std::rotr(a,18)^(a>>3)) + w[i-7] + (std::rotr(b,17)^std::rotr(b,19)^(b>>10));
        }
        auto [a,b,c,d,e,f,g,h] = state_;
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1=h+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            const uint32_t t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        const uint32_t v[8]={a,b,c,d,e,f,g,h};
        for(int i=0;i<8;++i) state_[i]+=v[i];
    }
    std::array<uint32_t, 8> state_{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::array<uint8_t,64> block_{};
    uint64_t total_=0;
    size_t used_=0;
};

} // namespace strata::poly::mimo_dflash
