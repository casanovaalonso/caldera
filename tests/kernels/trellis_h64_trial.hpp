// H64 CPU test harness. Reuse the production decoders; callers probe AVX2 first.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include "basalt/kernels/cpu/trellis_h64.hpp"
#include <cstdint>

namespace h64_trial {

template<int Width>
void decode(const uint8_t* src, float (&row)[Width], bool avx2 = true) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx2) {
        basalt::kernels::cpu::h64_decode_row_avx2(src, row);
        return;
    }
#else
    (void) avx2;
#endif
    basalt::kernels::cpu::h64_decode_row_scalar(src, row);
}

// Decode the v8 projections using their physical matrix offsets and row strides.
// This reference uses explicit nibble positions; it never asks native_gu/down_rows
// to select a format, so stale dispatch state cannot validate itself.
template<int Width>
void matrix_row(int type, const uint8_t* matrix, size_t stride, int r, float (&row)[Width], bool avx2) {
    const auto* src = matrix + size_t(r) * stride;
    if (type == basalt::kernels::kTrellisH64) return decode(src, row, avx2);
    src += sizeof(basalt::kernels::kH64DownQ4Header);
    for (int j = 0; j < Width; ++j) {
        const auto* block = src + (j / 64) * 34;
        const float scale = ggml_fp16_to_fp32(uint16_t(block[0] | (block[1] << 8)));
        const int code = (block[2 + (j % 64) / 2] >> (4 * (j % 2))) & 15;
        row[j] = float(code - 8) * scale;
    }
}

template<int Width>
float dot(const float (&w)[Width], const float* x) {
    double sum = 0.;
    for (int j = 0; j < Width; ++j) sum += double(w[j]) * x[j];
    return float(sum);
}

void expert(const basalt::kernels::cpu::NativeFmt& f, const uint8_t* blob, const float* x,
            float* mid, float* y, int nt, bool avx2 = true) {
    constexpr int hidden = 2048, ff = 512;
    if (nt <= 0) return;
    float g[hidden], u[hidden], d[ff];
    for (int r = 0; r < ff; ++r) {
        matrix_row(f.gu_type, blob, f.gu_row, r, g, avx2);
        matrix_row(f.up_type, blob + f.up_off, f.up_row, r, u, avx2);
        for (int t = 0; t < nt; ++t) {
            const auto* a = x + t * hidden;
            mid[t * ff + r] = basalt::kernels::cpu::swiglu({}, dot(g, a), dot(u, a));
        }
    }
    for (int r = 0; r < hidden; ++r) {
        matrix_row(f.d_type, blob + f.down_off, f.d_row, r, d, avx2);
        for (int t = 0; t < nt; ++t) y[t * hidden + r] = dot(d, mid + t * ff);
    }
}

void expert(const uint8_t* blob, const float* x, float* mid, float* y, int nt, bool avx2 = true) {
    basalt::kernels::cpu::NativeFmt f{};
    f.gu_type = f.up_type = f.d_type = basalt::kernels::kTrellisH64;
    f.gu_row = f.up_row = 576;
    f.d_row = 144;
    f.up_off = 294912;
    f.down_off = 2 * f.up_off;
    expert(f, blob, x, mid, y, nt, avx2);
}
} // namespace h64_trial
