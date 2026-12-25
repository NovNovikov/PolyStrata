// Standalone unit test for Hy4.1-flash support in Strata (own_rows + Engram FP8/IQ4_NL + 15-format pgemm/dense_gemm).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "own/act_format.hpp"
#include <array>
#include <random>
#include <algorithm>
#if defined(STRATA_HY41_TEST_PGEMM)
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/kernels/mla_latent_attn.hpp"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdlib>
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
#if defined(STRATA_HY41_TEST_PGEMM)
    // Verify all 15 quantized formats in pgemm (MMA vs dp4a vs dense_gemm dequant_f32 reference).
    namespace pg = strata::hy4_flash::pgemm;
    bool gpu_checked = false;
    bool vmm_checked = false;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0 && pg::built()) {
        gpu_checked = true;
        const auto checked_cuda = [](cudaError_t status) {
            if (status == cudaSuccess) return;
            std::fprintf(stderr, "hy41_unit_test: CUDA operation failed: %s\n", cudaGetErrorString(status));
            std::exit(1);
        };
        const Case pg_cases[] = {
            {pg::kTypeQ8_0,    32,  34,  "pg:Q8_0"},
            {pg::kTypeQ2_K,    256, 84,  "pg:Q2_K"},
            {pg::kTypeQ3_K,    256, 110, "pg:Q3_K"},
            {pg::kTypeQ4_K,    256, 144, "pg:Q4_K"},
            {pg::kTypeQ5_K,    256, 176, "pg:Q5_K"},
            {pg::kTypeQ6_K,    256, 210, "pg:Q6_K"},
            {pg::kTypeIQ2_XXS, 256, 66,  "pg:IQ2_XXS"},
            {pg::kTypeIQ2_XS,  256, 74,  "pg:IQ2_XS"},
            {pg::kTypeIQ3_XXS, 256, 98,  "pg:IQ3_XXS"},
            {pg::kTypeIQ4_NL,  32,  18,  "pg:IQ4_NL"},
            {pg::kTypeIQ3_S,   256, 110, "pg:IQ3_S"},
            {pg::kTypeIQ2_S,   256, 82,  "pg:IQ2_S"},
            {pg::kTypeIQ4_XS,  256, 136, "pg:IQ4_XS"},
            {pg::kTypeMXFP4,   32,  17,  "pg:MXFP4"},
            {pg::kTypeNVFP4,   64,  36,  "pg:NVFP4"},
        };
        constexpr int M = 16, N = 8, K = 512;
        std::vector<float> h_x(N * K);
        for (int i = 0; i < N * K; ++i) h_x[i] = std::sin(0.13f * float(i + 1)) * 1.5f;

        float* d_x = nullptr;
        void* d_xq = nullptr;
        int32_t* d_bounds = nullptr;
        int32_t* d_ids = nullptr;
        float* d_out_mma = nullptr;
        float* d_out_dp4a = nullptr;
        float* d_wf32 = nullptr;
        checked_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        checked_cuda(cudaMalloc(&d_xq, pg::q8_bytes(N, K)));
        checked_cuda(cudaMalloc(&d_bounds, 2 * sizeof(int32_t)));
        checked_cuda(cudaMalloc(&d_ids, N * sizeof(int32_t)));
        checked_cuda(cudaMalloc(&d_out_mma, M * N * sizeof(float)));
        checked_cuda(cudaMalloc(&d_out_dp4a, M * N * sizeof(float)));
        checked_cuda(cudaMalloc(&d_wf32, M * K * sizeof(float)));
        checked_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int32_t h_bounds[2] = {0, N};
        checked_cuda(cudaMemcpy(d_bounds, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice));
        pg::iota(d_ids, N, nullptr);
        pg::quantize(d_x, nullptr, d_xq, pg::kTypeQ8_0, K, K, N, nullptr);
        checked_cuda(cudaGetLastError());

        // Read quantized activations back to host so CPU reference uses exact same quantized x.
        std::vector<std::uint8_t> h_xq(pg::q8_bytes(N, K));
        checked_cuda(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        std::vector<float> h_x_deq(N * K);
        const int nblk = K / 32;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < nblk; ++b) {
                const std::uint8_t* p = h_xq.data() + (std::size_t(n) * nblk + b) * strata::hy4_flash::own::kActBlockBytes;
                float d = 0.f;
                std::memcpy(&d, p, 4);
                const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 8);
                for (int i = 0; i < 32; ++i) h_x_deq[n * K + b * 32 + i] = d * float(q[i]);
            }
        }

        pg::Context ctx;
        std::uint32_t rng = 0x12345678u;
        auto next_u8 = [&]() -> std::uint8_t {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<std::uint8_t>(rng >> 24);
        };
        auto set_fp16 = [](std::uint8_t* p, std::uint16_t h) {
            p[0] = static_cast<std::uint8_t>(h & 0xFFu);
            p[1] = static_cast<std::uint8_t>(h >> 8);
        };

        for (const auto& c : pg_cases) {
            check(pg::supported(c.type), c.name);
            check(pg::fits(c.type, M), c.name);
            check(pg::dequant_supported(c.type), c.name);
            const std::size_t wbytes = pg::matrix_bytes(c.type, M, K);
            check(wbytes == std::size_t(M) * (K / c.elems) * c.bytes, c.name);

            std::vector<std::uint8_t> h_w(wbytes);
            for (auto& b : h_w) b = next_u8();
            // Ensure all block scale fields are finite normal values (~0.125..0.5).
            const int bpr = K / c.elems;
            const std::uint16_t fp16_scales[4] = {0x3000u, 0x3400u, 0x3800u, 0xB400u};
            for (int r = 0; r < M; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    std::uint8_t* blk = h_w.data() + (std::size_t(r) * bpr + b) * c.bytes;
                    const std::uint16_t s0 = fp16_scales[(r + b) & 3];
                    const std::uint16_t s1 = fp16_scales[(r + b + 1) & 3];
                    if (c.type == pg::kTypeQ2_K) { set_fp16(blk + 80, s0); set_fp16(blk + 82, s1); }
                    else if (c.type == pg::kTypeQ3_K) { set_fp16(blk + 108, s0); }
                    else if (c.type == pg::kTypeQ4_K || c.type == pg::kTypeQ5_K) { set_fp16(blk, s0); set_fp16(blk + 2, s1); }
                    else if (c.type == pg::kTypeQ6_K) { set_fp16(blk + 208, s0); }
                    else if (c.type == pg::kTypeMXFP4) { blk[0] = static_cast<std::uint8_t>(125 + ((r + b) & 3)); }
                    else if (c.type == pg::kTypeNVFP4) {
                        for (int k = 0; k < 4; ++k) blk[k] = static_cast<std::uint8_t>(0x30u + ((r + b + k) & 7));
                    } else {
                        set_fp16(blk, s0);
                    }
                }
            }

            void* d_w = nullptr;
            checked_cuda(cudaMalloc(&d_w, wbytes));
            checked_cuda(cudaMemcpy(d_w, h_w.data(), wbytes, cudaMemcpyHostToDevice));

            // Reference dequant via dense_gemm::dequant_f32
            check(pg::dequant_f32(c.type, d_w, 0, M, K, d_wf32, nullptr), c.name);
            std::vector<float> h_wf32(M * K);
            checked_cuda(cudaMemcpy(h_wf32.data(), d_wf32, M * K * sizeof(float), cudaMemcpyDeviceToHost));

            pg::Product prod;
            prod.w = d_w; prod.type = c.type; prod.w_rows = M; prod.w_cols = K;
            prod.expert_bytes = wbytes; prod.n = 1; prod.xq = d_xq;
            prod.bounds = d_bounds; prod.ids = d_ids; prod.total_rows = N;
            prod.max_rows = N; prod.ld_dst = M;

            prod.dst = d_out_mma;
            pg::test_force(0, 0);
            ctx.run(prod, nullptr);

            prod.dst = d_out_dp4a;
            pg::test_force(1, 0);
            ctx.run(prod, nullptr);
            pg::test_force(0, -1);

            std::vector<float> h_mma(M * N), h_dp4a(M * N);
            checked_cuda(cudaMemcpy(h_mma.data(), d_out_mma, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            checked_cuda(cudaMemcpy(h_dp4a.data(), d_out_dp4a, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            checked_cuda(cudaFree(d_w));

            float max_mma_dp4a = 0.f, max_ref_err = 0.f, max_ref_mag = 1.f;
            bool finite = true;
            for (int n = 0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += double(h_wf32[m * K + k]) * double(h_x_deq[n * K + k]);
                    const float vm = h_mma[n * M + m];
                    const float vd = h_dp4a[n * M + m];
                    finite = finite && std::isfinite(vm) && std::isfinite(vd) && std::isfinite(ref);
                    max_mma_dp4a = std::fmax(max_mma_dp4a, std::fabs(vm - vd));
                    max_ref_err = std::fmax(max_ref_err, std::fabs(vm - float(ref)));
                    max_ref_mag = std::fmax(max_ref_mag, std::fabs(float(ref)));
                }
            }
            const bool ok = finite && std::isfinite(max_mma_dp4a) && std::isfinite(max_ref_err) &&
                            max_mma_dp4a <= 1e-4f * max_ref_mag && max_ref_err <= 1e-3f * max_ref_mag;
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s (mma_vs_dp4a=%.6g, mma_vs_ref=%.6g, mag=%.6g)\n",
                             c.name, max_mma_dp4a, max_ref_err, max_ref_mag);
                ++fails;
            }
        }
        checked_cuda(cudaFree(d_x)); cudaFree(d_xq); cudaFree(d_bounds); cudaFree(d_ids);
        checked_cuda(cudaFree(d_out_mma)); cudaFree(d_out_dp4a); cudaFree(d_wf32);

        // A non-512 width forces generic MLA. Width 32 additionally gives an odd Q5
        // row a misaligned high-bit mask. Two equally scored rows expose both signs.
        {
            using namespace strata::hy4_flash;
            using namespace strata::kernels;
            struct Fixture { int fmt; MlaCacheType type; float mag; };
            const Fixture fixtures[] = {
                {kKvQ4, MlaCacheType::kQ4_0, 7.0f},
                {kKvQ5, MlaCacheType::kQ5_0, 15.0f},
                {kKvNvfp4, MlaCacheType::kNvfp4, 1536.0f}, // scale 256, not saturation at 448
            };
            constexpr int R = 32, P = 64;
            float* lat = nullptr;
            float* rope = nullptr;
            float* out = nullptr;
            checked_cuda(cudaMalloc(&lat, 2 * R * sizeof(float)));
            checked_cuda(cudaMalloc(&rope, 2 * P * sizeof(float)));
            checked_cuda(cudaMalloc(&out, R * sizeof(float)));
            checked_cuda(cudaMemset(rope, 0, 2 * P * sizeof(float)));
            const std::array<float, R> qa{};
            for (const Fixture& f : fixtures) {
                KvCache kv;
                std::string err;
                const bool init = kv_cache_init(kv, 1, R, P, 2, f.fmt, err, false);
                check(init, "packed KV init");
                if (!init) continue;
                std::array<float, 2 * R> h{};
                for (int d = 0; d < R; ++d) {
                    h[d] = f.mag;
                    h[R + d] = d % 2 ? -f.mag : f.mag;
                }
                checked_cuda(cudaMemcpy(lat, h.data(), sizeof(h), cudaMemcpyHostToDevice));
                const bool appended = kv_cache_append(kv, 0, 0, lat, rope, 2, err, nullptr);
                check(appended, "packed KV append");
                if (!appended) continue;
                // Overwrite source activations after append (default stream orders it).
                checked_cuda(cudaMemcpy(lat, qa.data(), sizeof(qa), cudaMemcpyHostToDevice));
                MlaLatentArgs a;
                a.n_head = a.n_tok = a.n_split = 1;
                a.R = R; a.P = P; a.scale = 1.0f;
                a.q_abs = lat; a.qa_tok = a.qa_head = R;
                a.q_rope = rope; a.qr_tok = a.qr_head = P;
                a.lat = kv.kv_cmpr[0]; a.type = f.type;
                const int scale_offset = R / 2 + (f.fmt == kKvQ5 ? R / 8 : 0);
                a.lat_scales = static_cast<const std::uint8_t*>(a.lat) + scale_offset;
                a.lat_stride = kv_cache_lat_row_bytes(R, f.fmt);
                a.scale_stride = a.lat_stride / 2;
                a.pe = kv.k_pe[0]; a.n_kv = a.max_kv = 2;
                a.out = out; a.out_tok = a.out_head = R;
                a.precision = MlaPrecision::kSimt;
                MlaLatentPlan plan;
                checked_cuda(mla_latent_plan(a, &plan));
                check(std::strcmp(plan.name, "generic") == 0, "packed fixture selects generic MLA");
                checked_cuda(mla_latent_attn(a, nullptr));
                std::array<float, R> got{};
                checked_cuda(cudaMemcpy(got.data(), out, sizeof(got), cudaMemcpyDeviceToHost));
                for (int d = 0; d < R; ++d)
                    check(got[d] == (d % 2 ? 0.0f : f.mag),
                          "packed generic MLA value for equal scores");
            }
            checked_cuda(cudaFree(lat));
            checked_cuda(cudaFree(rope));
            checked_cuda(cudaFree(out));
        }

        // Verify --elastic CUDA VMM grow + shrink on NVFP4 KV cache (4 blocks x 32768 max_pos).
        {
            strata::hy4_flash::KvCache kv;
            std::string kerr;
            const bool init_ok = strata::hy4_flash::kv_cache_init(
                kv, 4, 512, 64, 32768, strata::hy4_flash::kKvNvfp4, kerr, true);
            check(init_ok, "elastic kv_cache_init");
            if (init_ok && kv.elastic) {
                vmm_checked = true;
                const std::size_t m0 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(strata::hy4_flash::kv_cache_ensure_mapped(kv, 32768, kerr), "elastic grow 32768");
                const std::size_t m1 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m1 > m0, "elastic mapped bytes grew");
                strata::hy4_flash::kv_cache_shrink(kv, 256);
                const std::size_t m2 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m2 == m0, "elastic shrink restored initial mapped bytes");
                check(strata::hy4_flash::kv_cache_ensure_mapped(kv, 32768, kerr), "elastic restore regrows 32768");
                check(strata::hy4_flash::kv_cache_mapped_bytes(kv) == m1, "elastic restore regrew same extent");
                // Exercise the same full-prefix host-to-device copy used by parked conversations.
                const size_t bytes = 32768 * strata::hy4_flash::kv_cache_lat_row_bytes(512, strata::hy4_flash::kKvNvfp4);
                std::vector<std::uint8_t> saved(bytes, 0xA5);
                checked_cuda(cudaMemcpy(kv.kv_cmpr[0], saved.data(), bytes, cudaMemcpyHostToDevice));
                std::uint8_t end = 0;
                checked_cuda(cudaMemcpy(&end, static_cast<const std::uint8_t*>(kv.kv_cmpr[0]) + bytes - 1,
                                        1, cudaMemcpyDeviceToHost));
                check(end == 0xA5, "elastic restore copied into regrown tail");
            }
        }
        // At the 4096-token F16 boundary a DFly tail append can require new VMM
        // pages even before the verify forward. Use the same nonblocking stream.
        {
            using namespace strata::hy4_flash;
            KvCache kv;
            std::string err;
            const bool init = kv_cache_init(kv, 1, 512, 64, 8192, kKvF16, err, true);
            check(init, "F16 elastic boundary init");
            if (init && kv.elastic) {
                check(kv_cache_ensure_mapped(kv, 4096, err), "F16 map prefill prefix");
                const auto before = kv_cache_mapped_bytes(kv);
                float* input = nullptr;
                cudaStream_t stream = nullptr;
                checked_cuda(cudaMalloc(&input, 512 * sizeof(float)));
                checked_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                std::array<float, 512> ones;
                ones.fill(1.0f);
                checked_cuda(cudaMemcpy(input, ones.data(), sizeof(ones), cudaMemcpyHostToDevice));
                check(kv_cache_append(kv, 0, 4096, input, input, 1, err, stream),
                      "elastic host append maps DFly tail before writing");
                checked_cuda(cudaStreamSynchronize(stream));
                check(kv_cache_mapped_bytes(kv) >= before, "elastic map remains intact");
                std::uint16_t tail = 0;
                checked_cuda(cudaMemcpy(&tail, static_cast<const std::uint16_t*>(kv.kv_cmpr[0]) + 4096 * 512,
                                        sizeof(tail), cudaMemcpyDeviceToHost));
                check(tail == 0x3c00, "elastic boundary write survives default-stream zero-fill");
                checked_cuda(cudaStreamDestroy(stream));
                checked_cuda(cudaFree(input));
            }
        }
    }
#endif

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (14 own_rows + IQ4_NL + F8_E4M3 + Q5_K reduction order)\n");
#if defined(STRATA_HY41_TEST_PGEMM)
        std::printf("%s\n", gpu_checked ? "GPU checks passed (15 pgemm/dense_gemm formats)"
                                        : "GPU checks skipped (no usable CUDA device)");
        std::printf("%s\n", vmm_checked ? "Elastic VMM grow/shrink/restore check passed"
                                        : "Elastic VMM check skipped (no usable VMM)");
#endif
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
