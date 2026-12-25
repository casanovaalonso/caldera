// Circular H64 row decoders. AVX2 calls require cpu_avx2_ok(); the portable
// decoder preserves the reference float/double rounding and butterfly order.
#pragma once

#include "basalt/ggml/ggml.h"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::kernels::cpu {

inline constexpr float h64_levels[] = {
#include <trellis_h64_levels.inc>
};
static_assert(sizeof(h64_levels) / sizeof(float) == 4096);

// Each block interleaves 64 columns at a stride of width/64. Round the scaled
// coefficients to float before the double Hadamard, then round the weights once.
template<unsigned Width>
void h64_decode_row_scalar(const uint8_t* src, float (&row)[Width]) {
    constexpr unsigned stride = Width / 64;
    for (unsigned b = 0; b < stride; ++b, src += 18) {
        const uint16_t bits = uint16_t(src[0] | (src[1] << 8));
        if (!bits || bits >= 0x7c00) {
            std::fill_n(row, Width, std::numeric_limits<float>::quiet_NaN());
            return;
        }
        const float scale = ggml_fp16_to_fp32(bits);
        auto code = [src](unsigned i) { return (src[2 + i / 4] >> (2 * (i % 4))) & 3u; };
        // The circular 12-bit window at symbol 0 begins with symbols 59..63.
        unsigned state = 0;
        for (unsigned i = 59; i < 64; ++i) state = (state << 2) | code(i);
        double v[64];
        for (unsigned i = 0; i < 64; ++i) {
            state = ((state << 2) | code(i)) & 4095u;
            v[i] = scale * h64_levels[state];
        }
        for (unsigned step = 1; step < 64; step *= 2) {
            for (unsigned base = 0; base < 64; base += 2 * step) {
                for (unsigned i = base; i < base + step; ++i) {
                    const double a = v[i], c = v[i + step];
                    v[i] = a + c;
                    v[i + step] = a - c;
                }
            }
        }
        for (unsigned j = 0; j < 64; ++j) {
            const unsigned k = j * stride + b + 1;
            const bool negative = ((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31;
            row[k - 1] = float(v[j] * (negative ? -0.125 : 0.125));
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
void h64_decode_row_avx2(const uint8_t* src, float (&row)[512]);
void h64_decode_row_avx2(const uint8_t* src, float (&row)[2048]);
#endif

} // namespace basalt::kernels::cpu
