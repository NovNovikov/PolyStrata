#pragma once
// Image prefix binding for semantic checkpoints. SHA-256 implementation
// shared in algorithm with the first-party NemoChonk pack verifier.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <functional>

namespace strata::glimmer::checkpoint {

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
            0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
        };
        total_bytes_ = 0ull;
        buf_len_     = 0u;
    }

    void update(const void* data, size_t len) noexcept {
        if (!data || len == 0u) {
            return;
        }
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);

        if (buf_len_ > 0u) {
            const size_t take = std::min(len, size_t{64u} - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                transform(buf_.data());
                buf_len_ = 0u;
            }
        }

        while (len >= 64u) {
            transform(p);
            p += 64u;
            len -= 64u;
        }

        if (len > 0u) {
            std::memcpy(buf_.data(), p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> final() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            if (buf_len_ < 64u) {
                std::memset(buf_.data() + buf_len_, 0, 64u - buf_len_);
            }
            transform(buf_.data());
            buf_len_ = 0u;
        }
        if (buf_len_ < 56u) {
            std::memset(buf_.data() + buf_len_, 0, 56u - buf_len_);
        }

        const uint64_t bit_len = total_bytes_ * 8ull;
        for (int i = 0; i < 8; ++i) {
            buf_[56u + static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        transform(buf_.data());

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[static_cast<size_t>(i)] & 0xFFu);
        }
        return out;
    }

private:
    static inline constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> k = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
            0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
            0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
            0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
            0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
            0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
            0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
            0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
            0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
        };

        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1   = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch   = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[static_cast<size_t>(i)] + w[i];
            const uint32_t S0   = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8>  state_{};
    uint64_t                 total_bytes_ = 0ull;
    std::array<uint8_t, 64>  buf_{};
    size_t                   buf_len_     = 0u;
};

// A negative ID is internal only; every wire text ID is nonnegative.
inline constexpr int32_t kProjectedImageRow = -1;

struct ImageSpan {
    int begin = 0;
    int end = 0;
    std::array<uint8_t, 32> digest{};
    bool operator==(const ImageSpan& other) const noexcept {
        return begin == other.begin && end == other.end && digest == other.digest;
    }
};

// Either a shared immutable in-RAM projection or a positional reader
// backed by this request's bounded delete-on-close scratch. Prefix matching
// only needs span, so matched older images are never read from scratch.
class ProjectionScratch;
struct PreparedImageProjection {
    ImageSpan span;
    std::array<uint8_t, 32> projection_key{};
    size_t elements = 0;
    std::shared_ptr<const std::vector<float>> rows;
    std::function<bool(size_t offset, float* dst, size_t count)> read;
    int grid_x = 0, grid_y = 0;
    std::shared_ptr<ProjectionScratch> scratch;
};

// Text matching alone cannot distinguish equal-size images. Report the first
// difference without exposing the image bytes, their digests, or the token IDs.
enum class ImagePrefixIssue { None, Position, Digest, Partial, Missing };
inline const char* image_prefix_issue_name(ImagePrefixIssue issue) noexcept {
    switch (issue) {
    case ImagePrefixIssue::Position: return "position";
    case ImagePrefixIssue::Digest: return "digest";
    case ImagePrefixIssue::Partial: return "partial";
    case ImagePrefixIssue::Missing: return "missing";
    default: return "none";
    }
}
struct ImagePrefixMatch {
    int depth;
    size_t index = 0; // zero-based image ordinal, meaningful only for an issue
    ImagePrefixIssue issue = ImagePrefixIssue::None;
};
inline ImagePrefixMatch compare_image_prefix(int common, const std::vector<ImageSpan>& a,
                                              const std::vector<ImageSpan>& b) noexcept {
    size_t i = 0;
    for (; i < a.size() && i < b.size(); ++i) {
        const int boundary = std::min(a[i].begin, b[i].begin);
        if (common <= boundary) return {common};
        if (a[i].begin != b[i].begin || a[i].end != b[i].end)
            return {boundary, i, ImagePrefixIssue::Position};
        if (a[i].digest != b[i].digest)
            return {boundary, i, ImagePrefixIssue::Digest};
        if (common < a[i].end) return {boundary, i, ImagePrefixIssue::Partial};
    }
    if (i < a.size() && common > a[i].begin) return {a[i].begin, i, ImagePrefixIssue::Missing};
    if (i < b.size() && common > b[i].begin) return {b[i].begin, i, ImagePrefixIssue::Missing};
    return {common};
}
inline int matching_image_prefix(int common, const std::vector<ImageSpan>& a,
                                 const std::vector<ImageSpan>& b) noexcept {
    return compare_image_prefix(common, a, b).depth;
}

} // namespace strata::glimmer::checkpoint
