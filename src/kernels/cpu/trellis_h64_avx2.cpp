// Four independent H64 blocks in AVX2 lanes; dot products remain in native_expert.cpp.
// This translation unit alone receives AVX2 flags. Call only after cpu_avx2_ok().
#include "basalt/kernels/cpu/trellis_h64.hpp"
#include <immintrin.h>
#include <array>

namespace basalt::kernels::cpu {
namespace {
constexpr float windows[] = {
#include <trellis_h64_windows.inc>
};
static_assert(std::size(windows) == 4096);

template<int Width>
void decode_row(const uint8_t* src, float (&row)[Width]) {
    constexpr int stride = Width / 64;
    static_assert(Width == 512 || Width == 2048);
    static constexpr auto signs = [] {
        std::array<double, Width> s{};
        for (unsigned k = 1; k <= Width; ++k)
            s[k - 1] = (((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31) ? -0.125 : 0.125;
        return s;
    }();

    // Four consecutive blocks map to four adjacent output columns. The
    // butterfly and the later dot keep the native order within each lane.
    for (int b = 0; b < stride; b += 4, src += 72) {
        float scales[4];
        int tail[4];
        for (int l = 0; l < 4; ++l) {
            const auto* p = src + l * 18;
            const unsigned bits = p[0] | (p[1] << 8);
            if (!bits || bits >= 0x7c00) {
                std::fill_n(row, Width, std::numeric_limits<float>::quiet_NaN());
                return;
            }
            scales[l] = ggml_fp16_to_fp32(bits);
            tail[l] = (p[16] | (p[17] << 8)) >> 6;
        }
        const auto scale = _mm_loadu_ps(scales);
        auto prev = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tail));
        __m256d v[64];
        for (int i = 0; i < 64; i += 8) {
            // Five prior symbols + eight new symbols. The generated windows
            // table reverses pairs so the oldest symbol occupies the low bits.
            int words[4];
            for (int l = 0; l < 4; ++l) {
                const auto* p = src + l * 18 + 2 + i / 4;
                words[l] = p[0] | (p[1] << 8);
            }
            const auto next = _mm_loadu_si128(reinterpret_cast<const __m128i*>(words));
            auto bits = _mm_or_si128(prev, _mm_slli_epi32(next, 10));
            prev = _mm_srli_epi32(next, 6);
            for (int j = 0; j < 8; ++j) {
                const auto index = _mm_and_si128(bits, _mm_set1_epi32(4095));
                v[i + j] = _mm256_cvtps_pd(_mm_mul_ps(scale, _mm_i32gather_ps(windows, index, 4)));
                bits = _mm_srli_epi32(bits, 2);
            }
        }
        for (int step = 1; step < 64; step *= 2) {
            for (int base = 0; base < 64; base += 2 * step) {
                for (int i = base; i < base + step; ++i) {
                    const auto a = v[i], c = v[i + step];
                    v[i] = _mm256_add_pd(a, c);
                    v[i + step] = _mm256_sub_pd(a, c);
                }
            }
        }
        for (int j = 0; j < 64; ++j) {
            const int k = j * stride + b;
            const auto value = _mm256_mul_pd(v[j], _mm256_loadu_pd(signs.data() + k));
            _mm_storeu_ps(row + k, _mm256_cvtpd_ps(value));
        }
    }
}

} // namespace

void h64_decode_row_avx2(const uint8_t* src, float (&row)[512]) { decode_row(src, row); }
void h64_decode_row_avx2(const uint8_t* src, float (&row)[2048]) { decode_row(src, row); }
} // namespace basalt::kernels::cpu

// Nano's two-projection experts use widths 768/4096. Rotate the activation,
// rather than every matrix row, then gather codebook coefficients directly.
namespace basalt::kernels::cpu {

void h64_rotate_act_avx2(const float* x, float* rotated, int width) {
    const int stride = width / 64;
    for (int b = 0; b < stride; b += 4) {
        __m256d v[64];
        for (int j = 0; j < 64; ++j) {
            const int k = j * stride + b;
            double signs[4];
            for (unsigned lane = 0; lane < 4; ++lane) {
                const unsigned n = unsigned(k) + lane + 1;
                signs[lane] = (((n * 2654435761u) ^ (n * n * 2246822519u)) >> 31) ? -0.125 : 0.125;
            }
            v[j] = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + k)), _mm256_loadu_pd(signs));
        }
        for (int step = 1; step < 64; step *= 2)
            for (int base = 0; base < 64; base += 2 * step)
                for (int j = base; j < base + step; ++j) {
                    const auto a = v[j], c = v[j + step];
                    v[j] = _mm256_add_pd(a, c);
                    v[j + step] = _mm256_sub_pd(a, c);
                }
        for (int j = 0; j < 64; ++j) {
            float values[4];
            _mm_storeu_ps(values, _mm256_cvtpd_ps(v[j]));
            for (int lane = 0; lane < 4; ++lane) rotated[(b + lane) * 64 + j] = values[lane];
        }
    }
}

void h64_rotated_rows_avx2(const uint8_t* matrix, size_t row_bytes, int width, const void* const* act,
                           int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const auto shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const auto mask = _mm256_set1_epi32(4095);
    // A single-token visit should keep both sums in registers. Make the
    // number of token accumulators constant without duplicating the decoder.
    // Every specialization uses the same reduction order for each token.
    const auto tile = [&]<int count>(int t0) {
        for (int r = r0; r < r1; ++r) {
            __m256d sums[count][2];
            for (int t = 0; t < count; ++t) sums[t][0] = sums[t][1] = _mm256_setzero_pd();
            bool valid = true;
            for (int b = 0; b < width / 64; ++b) {
                const auto* p = matrix + size_t(r) * row_bytes + b * 18;
                const unsigned scale_bits = p[0] | (p[1] << 8);
                if (!scale_bits || scale_bits >= 0x7c00) { valid = false; break; }
                const auto scale = _mm256_set1_ps(ggml_fp16_to_fp32(uint16_t(scale_bits)));
                unsigned previous = (p[16] | (p[17] << 8)) >> 6;
                for (int i = 0; i < 64; i += 8) {
                    const unsigned next = p[2 + i / 4] | (p[3 + i / 4] << 8);
                    const auto bits = _mm256_set1_epi32(int(previous | (next << 10)));
                    previous = next >> 6;
                    const auto index = _mm256_and_si256(_mm256_srlv_epi32(bits, shifts), mask);
                    const auto coeff = _mm256_mul_ps(_mm256_i32gather_ps(windows, index, 4), scale);
                    const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(coeff));
                    const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(coeff, 1));
                    for (int t = 0; t < count; ++t) {
                        const float* x = static_cast<const float*>(act[t0 + t]) + b * 64 + i;
                        sums[t][0] = _mm256_add_pd(sums[t][0], _mm256_mul_pd(lo, _mm256_cvtps_pd(_mm_loadu_ps(x))));
                        sums[t][1] = _mm256_add_pd(sums[t][1], _mm256_mul_pd(hi, _mm256_cvtps_pd(_mm_loadu_ps(x + 4))));
                    }
                }
            }
            for (int t = 0; t < count; ++t) {
                double lanes[4];
                _mm256_storeu_pd(lanes, _mm256_add_pd(sums[t][0], sums[t][1]));
                out[t0 + t][r] = valid ? float(((lanes[0] + lanes[1]) + lanes[2]) + lanes[3])
                                      : std::numeric_limits<float>::quiet_NaN();
            }
        }
    };
    int t = 0;
    for (; t + 4 <= nt; t += 4) tile.template operator()<4>(t);
    switch (nt - t) {
        case 3: tile.template operator()<3>(t); break;
        case 2: tile.template operator()<2>(t); break;
        case 1: tile.template operator()<1>(t); break;
    }
}

} // namespace basalt::kernels::cpu
