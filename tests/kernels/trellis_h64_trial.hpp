// Experimental circular H64 CPU decoder. Only the CPU parity test includes it.
// Keep the translation unit at its baseline ISA and dispatch after cpu_avx2_ok().
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/swiglu.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace h64_trial {

constexpr float windows[] = {
#include <trellis_h64_windows.inc>
};
static_assert(std::size(windows) == 4096);

template<int Width>
__attribute__((target("avx2"), noinline))
void decode(const uint8_t* src, float (&row)[Width]) {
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

template<int Width>
float dot(const float (&w)[Width], const float* x) {
    double sum = 0.;
    for (int j = 0; j < Width; ++j) sum += double(w[j]) * x[j];
    return float(sum);
}

void expert(const uint8_t* blob, const float* x, float* mid, float* y, int nt) {
    constexpr int hidden = 2048, ff = 512, packed = hidden * ff / 64 * 18;
    float g[hidden], u[hidden], d[ff];
    for (int r = 0; r < ff; ++r) {
        decode(blob + r * 576, g);
        decode(blob + packed + r * 576, u);
        for (int t = 0; t < nt; ++t) {
            const auto* a = x + t * hidden;
            mid[t * ff + r] = basalt::kernels::cpu::swiglu({}, dot(g, a), dot(u, a));
        }
    }
    for (int r = 0; r < hidden; ++r) {
        decode(blob + 2 * packed + r * 144, d);
        for (int t = 0; t < nt; ++t) y[t * hidden + r] = dot(d, mid + t * ff);
    }
}
} // namespace h64_trial