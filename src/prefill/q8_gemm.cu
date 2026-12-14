// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (>= 12 waves at 128x128): 16-warp unified 128x128 double-buffered TMA kernel (70 KiB SMEM, 128 regs, 0 spills).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::q8 {
namespace {

size_t pad16(size_t n) { return (n + 15) & ~size_t(15); }

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ rm, int64_t rows, int64_t nb,
                                        uint16_t* __restrict__ cm, int64_t ld) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    if (r >= ld || b >= nb) return;
    cm[b * ld + r] = (r < rows) ? rm[r * nb + b] : (uint16_t) 0;
}

template <int Kind>
__global__ void q8_quantize_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                   int8_t* __restrict__ codes, float* __restrict__ scales, int64_t sld) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (r >= rows || b >= nb) return;
    const int64_t idx = r * ld + b * 32 + lane;
    float v = 0.0f;
    if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[idx];
    else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[idx]);
    else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 127.0f / amax : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    codes[r * cols + b * 32 + lane] = (int8_t) q;
    if (lane == 0) scales[b * sld + r] = d;
}

__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t cols,
                                 int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t, int64_t sld) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (b >= nb) return;
    if (r >= rows) {
        if (r < sld && lane == 0) scales_t[b * sld + r] = 0;
        return;
    }
    const uint8_t* blk = blocks + ((row0 + r) * nb + b) * 34;
    if (lane == 0) scales_t[b * sld + r] = *reinterpret_cast<const uint16_t*>(blk);
    codes[r * cols + b * 32 + lane] = reinterpret_cast<const int8_t*>(blk + 2)[lane];
}

using v2i32 = int32_t __attribute__((ext_vector_type(2)));
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 load_i8_16(
    const int8_t* __restrict__ src, int64_t gr, int64_t max_rows, int64_t gk, int64_t w_cols, bool fast_k) {
    if (gr >= max_rows) return make_uint4(0, 0, 0, 0);
    if (fast_k) return *reinterpret_cast<const uint4*>(src + gr * w_cols + gk);
    uint4 v = make_uint4(0, 0, 0, 0);
    int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        vp[j] = (gk + j < w_cols) ? src[gr * w_cols + gk + j] : (int8_t) 0;
    }
    return v;
}

__device__ __forceinline__ void store_q8_epi(
    float* __restrict__ dst, int64_t ld_dst, int epi, int64_t t, int64_t r, float v) {
    const int64_t idx = t * ld_dst + r;
    if (epi == (int) Epilogue::Store) dst[idx] = v;
    else if (epi == (int) Epilogue::Add) dst[idx] += v;
    else reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
}

// Dual-arch (gfx11 / gfx12) Wave32 INT8 WMMA block-32 Q8_0 GEMM.
// <64,64>:  128T (2x2 warps, 32x32/warp), BK=64.
// <128,64>: 256T (4x2 warps, 32x32/warp), BK=64.
// <128,128>: 256T (4x2 warps, 32x64/warp), BK=64, kGroupN=8 MALL swizzle, streamed nj to stay <=192 VGPRs.
template <int BM, int BN>
__global__ __launch_bounds__(BM * 2, (BM == 128 && BN == 128) ? 4 : 2) void q8_gemm_wmma_kernel(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ ws_t, int64_t w_rows, int64_t w_cols,
    int64_t w_sld, const int8_t* __restrict__ a, const float* __restrict__ as_t, int64_t rows, int64_t a_sld,
    float* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    constexpr int kThreads = BM * 2;  // 128 for BM=64, 256 for BM=128
    constexpr int kWn = BN / 32;      // 2 for BN=64 (32/warp), 4 for BN=128 (64/warp)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    // 80B stride = 20 banks -> zero bank conflicts for 16-row ds_read_b128 on gfx11.
    constexpr int kLdsStride = 80;
#else
    // 72B stride = 18 banks -> zero bank conflicts for 16-row ds_read_b64 on gfx12.
    constexpr int kLdsStride = 72;
#endif
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..1 (BM=64) or 0..3 (BM=128)
    const int wn = warp & 1;   // 0..1

    int bx = (int) blockIdx.x;
    int by = (int) blockIdx.y;
    if constexpr (BM == 128 && BN == 128) {
        constexpr int kGroupN = 8;
        const int num_n = (int) gridDim.x;
        const int num_m = (int) gridDim.y;
        const int linear = by * num_n + bx;
        const int grp_tiles = kGroupN * num_m;
        const int grp = linear / grp_tiles;
        const int rem = linear - grp * grp_tiles;
        const int n_base = grp * kGroupN;
        const int n_width = min(kGroupN, num_n - n_base);
        by = rem / n_width;
        bx = n_base + (rem - by * n_width);
    }

    const int64_t m0 = (int64_t) by * BM;
    const int64_t n0 = (int64_t) bx * BN;

    alignas(16) __shared__ int8_t sa[BM][kLdsStride];
    alignas(16) __shared__ int8_t sw[BN][kLdsStride];
    alignas(16) __shared__ float s_as[2][BM];
    alignas(16) __shared__ float s_ws[2][BN];

    float acc[2][kWn][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < kWn; ++nj)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][nj][i] = 0.0f;

    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int d_r0 = (lane >> 4) * 8;
#else
    const int d_half = lane >> 4;
#endif

    // Prefetch K=64 tile into registers.
    auto prefetch_a = [&](int64_t k0, uint4& p0, uint4& p1) {
        const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
        const int c0 = tid;
        const int c1 = kThreads + tid;
        p0 = load_i8_16(a, m0 + (c0 >> 2), rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
        p1 = load_i8_16(a, m0 + (c1 >> 2), rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
    };
    auto prefetch_w = [&](int64_t k0, uint4& p0, uint4& p1) {
        const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
        if constexpr (BN == BM) {
            const int c0 = tid;
            const int c1 = kThreads + tid;
            p0 = load_i8_16(w, n0 + (c0 >> 2), w_rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
            p1 = load_i8_16(w, n0 + (c1 >> 2), w_rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
        } else {
            p0 = load_i8_16(w, n0 + (tid >> 2), w_rows, k0 + (tid & 3) * 16, w_cols, fast_k);
            p1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_a = [&](uint4 p0, uint4 p1) {
        const int c0 = tid;
        const int c1 = kThreads + tid;
        *reinterpret_cast<uint4*>(&sa[c0 >> 2][(c0 & 3) * 16]) = p0;
        *reinterpret_cast<uint4*>(&sa[c1 >> 2][(c1 & 3) * 16]) = p1;
    };
    auto store_w = [&](uint4 p0, uint4 p1) {
        if constexpr (BN == BM) {
            const int c0 = tid;
            const int c1 = kThreads + tid;
            *reinterpret_cast<uint4*>(&sw[c0 >> 2][(c0 & 3) * 16]) = p0;
            *reinterpret_cast<uint4*>(&sw[c1 >> 2][(c1 & 3) * 16]) = p1;
        } else {
            *reinterpret_cast<uint4*>(&sw[tid >> 2][(tid & 3) * 16]) = p0;
        }
    };

    uint4 pa0, pa1, pw0, pw1;
    prefetch_a(0, pa0, pa1);
    prefetch_w(0, pw0, pw1);

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        store_a(pa0, pa1);
        store_w(pw0, pw1);

        const int64_t b0 = k0 >> 5;
        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
        {
            const int kb_a = tid / BM;
            const int lm = tid - kb_a * BM;
            const int64_t gt = m0 + lm;
            s_as[kb_a][lm] = (kb_a < nkb && gt < rows) ? as_t[(b0 + kb_a) * a_sld + gt] : 0.0f;
        }
        if (tid < 2 * BN) {
            const int kb_w = tid / BN;
            const int ln = tid - kb_w * BN;
            const int64_t gr = n0 + ln;
            s_ws[kb_w][ln] = (kb_w < nkb && gr < w_rows)
                                 ? basalt::kernels::f32_from_f16(ws_t[(b0 + kb_w) * w_sld + gr])
                                 : 0.0f;
        }
        __syncthreads();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            prefetch_a(knext, pa0, pa1);
            prefetch_w(knext, pw0, pw1);
        }

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (kb == 1 && nkb < 2) break;
            if constexpr (kWn == 2) {
                v8i32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kb * 32 + kh * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d00, false);
                    d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, d01, false);
                    d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, d10, false);
                    d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d11, false);
#else
                    const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
                    const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
                    const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 0  + l_row][ks]);
                    const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 16 + l_row][ks]);
                    d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d00, false);
                    d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d01, false);
                    d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d10, false);
                    d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d11, false);
#endif
                }
                const float ws0 = s_ws[kb][wn * 32 + 0  + d_col];
                const float ws1 = s_ws[kb][wn * 32 + 16 + d_col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int ri = d_r0 + i;
#else
                    const int ri = d_half + 2 * i;
#endif
                    const float as0 = s_as[kb][wm * 32 + 0  + ri];
                    const float as1 = s_as[kb][wm * 32 + 16 + ri];
                    acc[0][0][i] = fmaf((float) d00[i], as0 * ws0, acc[0][0][i]);
                    acc[0][1][i] = fmaf((float) d01[i], as0 * ws1, acc[0][1][i]);
                    acc[1][0][i] = fmaf((float) d10[i], as1 * ws0, acc[1][0][i]);
                    acc[1][1][i] = fmaf((float) d11[i], as1 * ws1, acc[1][1][i]);
                }
            } else {
                // kWn == 4 (BN=128): hoist A fragments across nj=0..3 and stream d0/d1 to keep VGPRs low.
#if defined(__gfx1200__) || defined(__gfx1201__)
                const v2i32 a00 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 0  + l_hk]);
                const v2i32 a10 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 0  + l_hk]);
                const v2i32 a01 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 16 + l_hk]);
                const v2i32 a11 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 16 + l_hk]);
#else
                const v4i32 a00 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 0 ]);
                const v4i32 a10 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 0 ]);
                const v4i32 a01 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 16]);
                const v4i32 a11 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 16]);
#endif
#pragma unroll
                for (int nj = 0; nj < kWn; ++nj) {
                    v8i32 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    v8i32 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int nr = wn * 64 + nj * 16;
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[nr + l_row][kb * 32 + 0  + l_hk]);
                    const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[nr + l_row][kb * 32 + 16 + l_hk]);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a00, true, b0, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a10, true, b0, d1, false);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a01, true, b1, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a11, true, b1, d1, false);
#else
                    const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[nr + l_row][kb * 32 + 0 ]);
                    const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[nr + l_row][kb * 32 + 16]);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a00, true, b0, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a10, true, b0, d1, false);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a01, true, b1, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a11, true, b1, d1, false);
#endif
                    const float ws = s_ws[kb][nr + d_col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                        const int ri = d_r0 + i;
#else
                        const int ri = d_half + 2 * i;
#endif
                        acc[0][nj][i] = fmaf((float) d0[i], s_as[kb][wm * 32 + 0  + ri] * ws, acc[0][nj][i]);
                        acc[1][nj][i] = fmaf((float) d1[i], s_as[kb][wm * 32 + 16 + ri] * ws, acc[1][nj][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < kWn; ++nj) {
        const int64_t r = n0 + wn * (kWn * 16) + nj * 16 + d_col;
        if (r >= w_rows) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
#else
                const int64_t t = m0 + wm * 32 + mi * 16 + d_half + 2 * i;
#endif
                if (t < rows) {
                    store_q8_epi(dst, ld_dst, epi, t, r, acc[mi][nj][i]);
                }
            }
        }
    }
#endif
}

// Native gfx12 128x128x64 2-stage double-buffered INT8 WMMA kernel with kGroupN=8 MALL swizzle.
// 256 threads (4x2 warps -> 32x64 per warp), ~38 KiB LDS, 1 __syncthreads() per K=64 step.
__global__ __launch_bounds__(256) void q8_gemm_wmma_gfx12_kernel(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ ws_t, int64_t w_rows, int64_t w_cols, int64_t w_sld,
    const int8_t* __restrict__ a, const float* __restrict__ as_t, int64_t rows, int64_t a_sld,
    float* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int kGroupN = 8;
    const int gx = (int) gridDim.x;
    const int gy = (int) gridDim.y;
    const int linear = (int) blockIdx.y * gx + (int) blockIdx.x;
    const int group_size = kGroupN * gy;
    const int gid = linear / group_size;
    const int rem = linear - gid * group_size;
    const int n0_blk = gid * kGroupN;
    const int n_in_g = min(kGroupN, gx - n0_blk);
    const int bx = n0_blk + (rem % n_in_g);
    const int by = rem / n_in_g;

    const int64_t n0 = (int64_t) bx * 128;
    const int64_t m0 = (int64_t) by * 128;
    if (n0 >= w_rows || m0 >= rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3 -> 32 rows each
    const int wn = warp & 1;    // 0..1 -> 64 cols each
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    // Single-buffered LDS (19,456 B <= 32 KiB -> 2 WGs/CU on gfx12) with register prefetch overlapped with WMMA.
    alignas(16) __shared__ int8_t sa[128][68];
    alignas(16) __shared__ int8_t sw[128][68];
    alignas(16) __shared__ float  s_as[2][128];
    alignas(16) __shared__ float  s_ws[2][128];

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][nj][i] = 0.0f;

    const bool aligned_k = ((w_cols & 15) == 0);
    const int sc_kb = tid >> 7;
    const int sc_li = tid & 127;
    const int64_t sc_gt = m0 + sc_li;
    const int64_t sc_gr = n0 + sc_li;

    auto prefetch_tile = [&](int64_t k0, uint4& pa0, uint4& pa1, uint4& pw0, uint4& pw1, float& pas, float& pws) {
        const bool fast_k = (k0 + 64 <= w_cols) && aligned_k;
        const int c0 = tid;
        const int c1 = 256 + tid;
        pa0 = load_i8_16(a, m0 + (c0 >> 2), rows,   k0 + (c0 & 3) * 16, w_cols, fast_k);
        pa1 = load_i8_16(a, m0 + (c1 >> 2), rows,   k0 + (c1 & 3) * 16, w_cols, fast_k);
        pw0 = load_i8_16(w, n0 + (c0 >> 2), w_rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
        pw1 = load_i8_16(w, n0 + (c1 >> 2), w_rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
        const int64_t b0 = k0 >> 5;
        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
        pas = (sc_kb < nkb && sc_gt < rows) ? as_t[(b0 + sc_kb) * a_sld + sc_gt] : 0.0f;
        pws = (sc_kb < nkb && sc_gr < w_rows) ? basalt::kernels::f32_from_f16(ws_t[(b0 + sc_kb) * w_sld + sc_gr]) : 0.0f;
    };
    auto store_tile = [&](const uint4& pa0, const uint4& pa1, const uint4& pw0, const uint4& pw1, float pas, float pws) {
        const int c0 = tid;
        const int c1 = 256 + tid;
        *reinterpret_cast<uint4*>(&sa[c0 >> 2][(c0 & 3) * 16]) = pa0;
        *reinterpret_cast<uint4*>(&sa[c1 >> 2][(c1 & 3) * 16]) = pa1;
        *reinterpret_cast<uint4*>(&sw[c0 >> 2][(c0 & 3) * 16]) = pw0;
        *reinterpret_cast<uint4*>(&sw[c1 >> 2][(c1 & 3) * 16]) = pw1;
        s_as[sc_kb][sc_li] = pas;
        s_ws[sc_kb][sc_li] = pws;
    };

    uint4 pa0, pa1, pw0, pw1;
    float pas = 0.0f, pws = 0.0f;
    if (w_cols > 0) prefetch_tile(0, pa0, pa1, pw0, pw1, pas, pws);

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        store_tile(pa0, pa1, pw0, pw1, pas, pws);
        __syncthreads();
        const int64_t knext = k0 + 64;
        if (knext < w_cols) prefetch_tile(knext, pa0, pa1, pw0, pw1, pas, pws);

        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (kb == 1 && nkb < 2) break;
            v8i32 d0[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
            v8i32 d1[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kb * 32 + kh * 16;
                const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const v2i32 b = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + nj * 16 + l_row][ks + l_hk]);
                    d0[nj] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b, d0[nj], false);
                    d1[nj] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b, d1[nj], false);
                }
            }
            float ws[4];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) ws[nj] = s_ws[kb][wn * 64 + nj * 16 + d_col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float as0 = s_as[kb][wm * 32 + 0  + d_r0 + i];
                const float as1 = s_as[kb][wm * 32 + 16 + d_r0 + i];
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    acc[0][nj][i] = fmaf((float) d0[nj][i], as0 * ws[nj], acc[0][nj][i]);
                    acc[1][nj][i] = fmaf((float) d1[nj][i], as1 * ws[nj], acc[1][nj][i]);
                }
            }
        }
        if (knext < w_cols) __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        if (r >= w_rows) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (t < rows) store_q8_epi(dst, ld_dst, epi, t, r, acc[mi][nj][i]);
            }
        }
    }
#endif
}

bool is_gfx12_device() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 12) ? 1 : 0;
    return cached != 0;
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return pad16((size_t) rows * (size_t) cols) + (size_t)(cols / 32) * (size_t) act_scale_ld(rows) * sizeof(float);
}
float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + pad16((size_t) rows * (size_t) cols));
}
size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t)(cols / 32) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}
void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    const int64_t nb = cols / 32, ld = scale_plane_ld(rows);
    if (ld <= 0 || nb <= 0) return;
    dim3 grid((unsigned)((ld + 255) / 256), (unsigned) nb);
    transpose_scales_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(row_major, rows, nb, col_major, ld);
}
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t nb = cols / 32;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) rows);
    q8_quantize_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
}
void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t nb = cols / 32;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) rows);
    if (bf16)
        q8_quantize_kernel<2><<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
    else
        q8_quantize_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
}
void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t, void* stream) {
    const int64_t nb = cols / 32, sld = scale_plane_ld(rows);
    if (sld <= 0 || nb <= 0) return;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) sld);
    from_q8_0_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, cols, codes, scales_t, sld);
}
void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    if (rows <= 0 || w_rows <= 0) return;
    const auto* a = static_cast<const int8_t*>(act);
    const auto* as = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(act) + pad16((size_t) rows * (size_t) w_cols));
    const int64_t w_sld = scale_plane_ld(w_rows);
    const int64_t a_sld = act_scale_ld(rows);
    if (rows >= 128 && w_rows >= 128) {
        dim3 grid((unsigned)((w_rows + 127) / 128), (unsigned)((rows + 127) / 128));
        if (is_gfx12_device()) {
            q8_gemm_wmma_gfx12_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
        } else {
            q8_gemm_wmma_kernel<128, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(
                w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
        }
    } else if (rows >= 128) {
        dim3 grid((unsigned)((w_rows + 63) / 64), (unsigned)((rows + 127) / 128));
        q8_gemm_wmma_kernel<128, 64><<<grid, 256, 0, (cudaStream_t) stream>>>(
            w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
    } else {
        dim3 grid((unsigned)((w_rows + 63) / 64), (unsigned)((rows + 63) / 64));
        q8_gemm_wmma_kernel<64, 64><<<grid, 128, 0, (cudaStream_t) stream>>>(
            w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
    }
}
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    for (int i = 0; i < nseg; ++i)
        gemm(seg[i].w, seg[i].w_scales_t, seg[i].rows, w_cols, act, rows, seg[i].dst, seg[i].ld_dst, epi, stream);
}

}  // namespace basalt::prefill::q8
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int BK = 128, ST = 2;
constexpr int MAX_SEG = 3;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 3 * ST * 8;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Seg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(m), "r"(k), "r"(r), "r"(su(b)) : "memory");
}
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

__global__ __launch_bounds__(160, 2)
void gemm_64x64_ws_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 64, BR = 64, WT = 2, WR = 2;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;
    unsigned long long* empty = full_sc + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 32);
            mb_init(empty + s, WT * WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    if (threadIdx.x < 32) {
        const int lane = (int) threadIdx.x;
        const int ks_a0 = lane >> 4, off_a0 = (lane & 15) * 4;
        const int ks_w = lane >> 3, off_w = (lane & 7) * 8;
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt & 1;
            mb_wait(empty + st, 1u ^ ((kt >> 1) & 1u));
            if (lane == 0) {
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            if (kt < full_kt) {
                cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            } else {
                if (kb + ks_a0 < p.k_blocks)
                    cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_a0 + 2 < p.k_blocks)
                    cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_w < p.k_blocks)
                    cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            }
            cp_mb_arrive(full_sc + st);
        }
        return;
    }

    const int tid = (int) threadIdx.x - 32;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};

    const auto stage = [&]<int NKS>(int st, unsigned ph) {
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    };

    for (int kt = 0; kt < full_kt; kt += 2) {
        const unsigned ph = (unsigned) ((kt / 2) & 1);
        stage.template operator()<4>(0, ph);
        if (kt + 1 < full_kt) stage.template operator()<4>(1, ph);
    }
    if (full_kt < p.k_tiles) {
        stage.template operator()<2>(full_kt & 1, (unsigned) ((full_kt / 2) & 1));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld + r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(512, 1)
void gemm_128x128_u16_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 128, BR = 128, WR = 4;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 64);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    const auto issue_stage = [&](int kt) {
        const int st = kt & 1;
        if (threadIdx.x == 0) {
            mb_expect(full + st, (BT + BR) * BK);
            tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
            tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
        }
        if (threadIdx.x < 64) {
            const int tid = (int) threadIdx.x;
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            const int ks_a0 = tid >> 5, off_a = (tid & 31) * 4;
            const int ks_w  = tid >> 4, off_w = (tid & 15) * 8;
            if (kb + ks_a0 < p.k_blocks)
                cp16(ad + ks_a0 * BT + off_a, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_a0 + 2 < p.k_blocks)
                cp16(ad + (ks_a0 + 2) * BT + off_a, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_w < p.k_blocks)
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            cp_mb_arrive(full_sc + st);
        }
    };

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // ldsm4's four matrices of a pair of 8-row weight blocks: (block, k 0-15), (block, k 16-31), (block + 1, k 0-15), (block + 1, k 16-31),
    // so each block's B fragment is two adjacent registers
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};
    if (p.k_tiles > 0) issue_stage(0);

    const auto run_kt = [&]<int NKS>(int kt) {
        if (kt + 1 < p.k_tiles) issue_stage(kt + 1);
        const int st = kt & 1;
        const unsigned ph = (unsigned) ((kt >> 1) & 1);
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                ldsm4(b[m2][0], b[m2][1], b[m2 + 1][0], b[m2 + 1][1], su(ws + sw(wrw * WROW + m2 * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    };

    for (int kt = 0; kt < full_kt; ++kt) run_kt.template operator()<4>(kt);
    if (full_kt < p.k_tiles) run_kt.template operator()<2>(full_kt);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld + r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    const CUresult rc =
        f ? f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          : CUDA_ERROR_NOT_FOUND;
    if (rc != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill q8: tensor map for [%lld x %lld] failed (rc=%d)", (long long) rows,
                           (long long) cols, (int) rc);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    static std::atomic<bool> configured[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gemm_64x64_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<64, 64>());
        cudaFuncSetAttribute(gemm_128x128_u16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<128, 128>());
        configured[dev].store(true, std::memory_order_release);
    }
    int tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const bool use_128 = (rows >= 1024 && tiles_128 >= 32 && tok_128 * tiles_128 >= 800);
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, bt);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, br);
        p.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        gemm_128x128_u16_kernel<<<grid, 512, smem_bytes<128, 128>(), (cudaStream_t) stream>>>(p);
    } else {
        gemm_64x64_ws_kernel<<<grid, 160, smem_bytes<64, 64>(), (cudaStream_t) stream>>>(p);
    }
    ck("gemm");
}

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::q8
#endif  // BASALT_BACKEND_HIP
