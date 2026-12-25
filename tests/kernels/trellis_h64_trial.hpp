// H64 CPU test harness. Reuse the production decoders; callers probe AVX2 first.
#pragma once

#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/cpu/trellis_h64.hpp"
#include <cstdint>

namespace h64_trial {

template<int Width>
void decode(const uint8_t* src, float (&row)[Width]) {
    basalt::kernels::cpu::h64_decode_row_avx2(src, row);
}

template<int Width>
float dot(const float (&w)[Width], const float* x) {
    double sum = 0.;
    for (int j = 0; j < Width; ++j) sum += double(w[j]) * x[j];
    return float(sum);
}

void expert(const uint8_t* blob, const float* x, float* mid, float* y, int nt, bool avx2 = true) {
    constexpr int hidden = 2048, ff = 512, packed = hidden * ff / 64 * 18;
    float g[hidden], u[hidden], d[ff];
    for (int r = 0; r < ff; ++r) {
        if (avx2) {
            decode(blob + r * 576, g);
            decode(blob + packed + r * 576, u);
        } else {
            basalt::kernels::cpu::h64_decode_row_scalar(blob + r * 576, g);
            basalt::kernels::cpu::h64_decode_row_scalar(blob + packed + r * 576, u);
        }
        for (int t = 0; t < nt; ++t) {
            const auto* a = x + t * hidden;
            mid[t * ff + r] = basalt::kernels::cpu::swiglu({}, dot(g, a), dot(u, a));
        }
    }
    for (int r = 0; r < hidden; ++r) {
        if (avx2) decode(blob + 2 * packed + r * 144, d);
        else basalt::kernels::cpu::h64_decode_row_scalar(blob + 2 * packed + r * 144, d);
        for (int t = 0; t < nt; ++t) y[t * hidden + r] = dot(d, mid + t * ff);
    }
}
} // namespace h64_trial