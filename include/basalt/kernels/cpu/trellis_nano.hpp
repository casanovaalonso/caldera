// H64 matvecs in the signed/interleaved Hadamard basis. The activation is
// transformed once per token, and compressed matrix rows stay in that basis.
#pragma once
#include "basalt/kernels/cpu/trellis_h64.hpp"
#include <cstddef>

namespace basalt::kernels::cpu {

template<unsigned Width>
void h64_rotate_act_scalar(const float* x, float* rotated) {
    static_assert(Width % 256 == 0);
    constexpr unsigned stride = Width / 64;
    for (unsigned b = 0; b < stride; ++b) {
        double v[64];
        for (unsigned j = 0; j < 64; ++j) {
            const unsigned k = j * stride + b + 1;
            const bool negative = ((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31;
            v[j] = double(x[k - 1]) * (negative ? -0.125 : 0.125);
        }
        for (unsigned step = 1; step < 64; step *= 2)
            for (unsigned base = 0; base < 64; base += 2 * step)
                for (unsigned j = base; j < base + step; ++j) {
                    const double a = v[j], c = v[j + step];
                    v[j] = a + c;
                    v[j + step] = a - c;
                }
        for (unsigned j = 0; j < 64; ++j) rotated[b * 64 + j] = float(v[j]);
    }
}

template<unsigned Width>
void h64_rotated_rows_scalar(const uint8_t* matrix, size_t row_bytes, const void* const* act,
                             int nt, float* const* out, int r0, int r1) {
    if (nt <= 0) return;
    for (int r = r0; r < r1; ++r) {
        // Coefficients are decoded once per row and reused across the tokens;
        // unlike inverse_h64, this never reconstructs weights in input space.
        float coefficients[Width];
        bool valid = true;
        for (unsigned b = 0; b < Width / 64; ++b) {
            const auto* p = matrix + size_t(r) * row_bytes + b * 18;
            const unsigned bits = p[0] | (p[1] << 8);
            if (!bits || bits >= 0x7c00) { valid = false; break; }
            const float scale = ggml_fp16_to_fp32(uint16_t(bits));
            auto code = [p](unsigned i) { return (p[2 + i / 4] >> (2 * (i % 4))) & 3u; };
            unsigned state = 0;
            for (unsigned i = 59; i < 64; ++i) state = (state << 2) | code(i);
            for (unsigned i = 0; i < 64; ++i) {
                state = ((state << 2) | code(i)) & 4095u;
                coefficients[b * 64 + i] = scale * h64_levels[state];
            }
        }
        for (int t = 0; t < nt; ++t) {
            if (!valid) { out[t][r] = std::numeric_limits<float>::quiet_NaN(); continue; }
            const auto* x = static_cast<const float*>(act[t]);
            double sum = 0.;
            for (unsigned j = 0; j < Width; ++j) sum += double(coefficients[j]) * x[j];
            out[t][r] = float(sum);
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// width is 768 or 4096; calls require cpu_avx2_ok(). Same coefficient rounding
// and FP64 butterfly as the scalar reference, FP64 products/reductions.
void h64_rotate_act_avx2(const float* x, float* rotated, int width);
void h64_rotated_rows_avx2(const uint8_t* matrix, size_t row_bytes, int width, const void* const* act,
                           int nt, float* const* out, int r0, int r1);
#endif

} // namespace basalt::kernels::cpu
