// Included inside trellis_h64::fast after scale16() and level().
#pragma once

#if defined(__gfx1200__) || defined(__gfx1201__)
using H64Half8 = _Float16 __attribute__((ext_vector_type(8)));
using H64Float8 = float __attribute__((ext_vector_type(8)));

// Store the rounded high and scaled residual halves together so that
// one lookup feeds both WMMA instructions.
struct SplitLevel {
    _Float16 hi, lo;
    constexpr SplitLevel(float value)
        : hi(static_cast<_Float16>(value)), lo(static_cast<_Float16>((value - float(hi)) * 2048.f)) {}
};
__device__ __constant__ SplitLevel wmma_levels[4096] = {
#include <trellis_h64_windows.inc>
};

// A is [eight token rows, eight residual rows], B holds 16 H64
// output channels. Each half-wave supplies eight consecutive K values.
// The low halves recover the rounding error of both FP16 operands.
// Keep this on the explicit WMMA path: its FP32 reductions differ from
// the per-row reference. The caller pads missing rows with zeros.
template<unsigned Width>
__device__ __forceinline__ float wmma_group_dot(const unsigned char* matrix, const float* x,
                                                unsigned first, unsigned lane) {
    constexpr unsigned blocks = Width / 64;
    const unsigned half = lane >> 4;
    const unsigned char* row = matrix + Index(first + (lane & 15)) * blocks * 18;
    // Each wave computes one or two independent 64-channel products.
    // Preserve the original FMA order in the 128 output threads.
    __shared__ float partial[blocks][8][16];
    __shared__ float inverse[blocks][8];
    const unsigned tid = threadIdx.x;
    #pragma unroll 1
    for (unsigned b = tid >> 5; b < blocks; b += blockDim.x >> 5) {
        const auto* src = row + b*18;
        const float scale = scale16(src);
        float peak = 0.f;
        // One scale per token and H64 block. A large value in a nearby
        // token must not change this token's result.
        H64Float8 slices[4]{};
        #pragma unroll
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned word = 4*(s >> 1) + (s & 1) + 2*half;
            if (x) __builtin_memcpy(&slices[s], x + b*64 + word*8, sizeof(slices[s]));
            #pragma unroll
            for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(slices[s][i]));
        }
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        const unsigned exponent = (__float_as_uint(peak) >> 23) & 255;
        const unsigned e = exponent < 14 ? 14 : exponent;
        const float boost = __uint_as_float((267u - e) << 23);
        const float undo = __uint_as_float((e - 13u) << 23);
        H64Float8 major{}, cross{}, minor{};
        #pragma unroll
        for (unsigned s = 0; s < 4; ++s) {
            // Same K slices and reduction as the single-token WMMA.
            const unsigned word = 4*(s >> 1) + (s & 1) + 2*half;
            const unsigned bits = window26(src, word);
            H64Half8 a, hi, lo;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = slices[s][i] * boost;
                const _Float16 h = static_cast<_Float16>(v);
                a[i] = (lane & 8) ? static_cast<_Float16>((v - float(h))*2048.f) : h;
                const auto w = wmma_levels[(bits >> (2*i)) & 4095u];
                hi[i] = w.hi;
                lo[i] = w.lo;
            }
            const H64Float8 p = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, hi, H64Float8{});
            const H64Float8 q = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, lo, H64Float8{});
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                major[j] += p[j];
                cross[j] += __shfl_xor(p[j], 16, 32) + q[j];
                minor[j] += __shfl_xor(q[j], 16, 32);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float dot = fmaf(fmaf(minor[j], 0x1p-11f, cross[j]), 0x1p-11f, major[j]);
            if (lane < 16) partial[b][j][lane] = dot * scale;
        }
        if (lane < 8) inverse[b][lane] = undo;
    }
    __syncthreads();
    float sum = 0.f;
    if (tid < 128) {
        #pragma unroll
        for (unsigned b = 0; b < blocks; ++b)
            sum = fmaf(partial[b][tid / 16][tid & 15], inverse[b][tid / 16], sum);
    }
    // The next projection or group reuses this workspace.
    __syncthreads();
    return sum;
}
#endif
