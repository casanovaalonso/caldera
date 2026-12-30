// Included inside trellis_h64::fast after scale16() and level().
#pragma once

#if defined(__gfx1200__) || defined(__gfx1201__)
using H64Half8 = _Float16 __attribute__((ext_vector_type(8)));
using H64Float8 = float __attribute__((ext_vector_type(8)));

// A is [eight token rows, eight residual rows], B holds 16 H64
// output channels. Each half-wave supplies eight consecutive K values.
// The low halves recover the rounding error of both FP16 operands.
// Keep this on the explicit WMMA path: its FP32 reductions differ from
// the per-row reference. The caller pads missing rows with zeros.
template<unsigned Width>
__device__ __forceinline__ H64Float8 wmma_group_dot(const unsigned char* matrix, const float* x,
                                                    unsigned first, unsigned lane) {
    constexpr unsigned blocks = Width / 64;
    const unsigned half = lane >> 4;
    const unsigned char* row = matrix + Index(first + (lane & 15)) * blocks * 18;
    H64Float8 sum{};
    #pragma unroll 1
    for (unsigned b = 0; b < blocks; ++b) {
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
                const float w = level(bits >> (2*i));
                hi[i] = static_cast<_Float16>(w);
                lo[i] = static_cast<_Float16>((w - float(hi[i]))*2048.f);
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
            sum[j] = fmaf(dot * scale, __shfl(undo, j, 32), sum[j]);
        }
    }
    return sum;
}

// One full Wave32 per 16 rows. Put the weights in B so that column c of
// the result belongs to lane c, with no transpose or reduction across rows.
template<int Width>
__device__ __forceinline__ float wmma_dot(const unsigned char* matrix, const float* rotated,
                                         unsigned first_row, unsigned lane) {
    static_assert(Width > 0 && Width % 64 == 0);
    constexpr unsigned blocks = Width / 64;
    const unsigned half_wave = lane >> 4;
    const unsigned row = first_row + (lane & 15);
    const unsigned char* base = matrix + static_cast<unsigned long long>(row) * blocks * 18;
    float sum = 0.f;
    #pragma unroll 1
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned char* src = base + b * 18;
        const float scale = scale16(src);
        // Each half-wave loads two alternate 16-symbol segments. The
        // unaligned copies stay within this block, including the final row.
        unsigned word0, word1;
        __builtin_memcpy(&word0, src + 2 + half_wave * 4, 4);
        __builtin_memcpy(&word1, src + 10 + half_wave * 4, 4);
        const unsigned tails = (word0 >> 16) | (word1 & 0xffff0000u);
        const unsigned peer = __shfl_xor(tails, 16, 32);
        // Segments 0 and 2 follow 3 and 1; segments 1 and 3 follow 0 and 2.
        const unsigned prev = half_wave ? peer : ((peer >> 16) | (peer << 16));

        // A rows 0..3 hold the four K=16 slices, 4..7 their residuals.
        // Match the word layout in B: slice 0 pairs 0..7 with 16..23,
        // slice 1 pairs 8..15 with 24..31, then repeat for symbols 32..63.
        // Rows 8..15 duplicate the first eight.
        const unsigned offset = (lane & 2) * 16 + (lane & 1) * 8 + half_wave * 16;
        H64Float8 x;
        __builtin_memcpy(&x, rotated + 64 * b + offset, sizeof(x));
        float peak = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(x[i]));
        #pragma unroll
        for (unsigned mask = 1; mask <= 16; mask *= 2)
            if (mask != 4 && mask != 8) peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
        // Scale the largest activation to [2^13, 2^14). Clamp the exponent
        // for tiny or all-zero blocks so both powers of two remain normal.
        const unsigned exponent = (__float_as_uint(peak) >> 23) & 255;
        const unsigned e = exponent < 14 ? 14 : exponent;
        const float boost = __uint_as_float((267u - e) << 23);
        const float undo = __uint_as_float((e - 13u) << 23);
        H64Half8 a;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = x[i] * boost;
            const _Float16 hi = static_cast<_Float16>(v);
            a[i] = (lane & 4) ? static_cast<_Float16>((v - float(hi)) * 2048.f) : hi;
        }

        float major = 0.f, cross = 0.f, minor = 0.f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned word = s < 2 ? word0 : word1;
            const unsigned before = (s & 1) ? word : (prev >> (s < 2 ? 0 : 16));
            const unsigned current = (s & 1) ? (word >> 16) : word;
            // Five preceding symbols followed by eight new symbols.
            const unsigned window = ((before & 0xffffu) | (current << 16)) >> 6;
            H64Half8 hi, lo;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = level((window >> (2 * i)) & 4095u);
                hi[i] = static_cast<_Float16>(v);
                lo[i] = static_cast<_Float16>((v - float(hi[i])) * 2048.f);
            }
            // Only diagonal terms pair the same activation and weight slice.
            const H64Float8 p = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, hi, H64Float8{});
            const H64Float8 q = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, lo, H64Float8{});
            major += p[s];
            cross += p[s + 4] + q[s];
            minor += q[s + 4];
        }
        const float value = fmaf(fmaf(minor, 0x1p-11f, cross), 0x1p-11f, major);
        sum = fmaf(value * scale, undo, sum);
    }
    return sum;
}
#endif
