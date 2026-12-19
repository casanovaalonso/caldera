// src/prefill/fp8_gemm.cu - see include/basalt/prefill/fp8_gemm.hpp.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
// The product follows Infernix's fp8_a8_tma_mma_kernel (src/ops/linear/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): one producer warp streams 128-byte-swizzled TMA tiles (128 tokens x 128 K of
// activations, 256 weight rows x 128 K) through a two-stage mbarrier ring, eight consumer warps as 2 (tokens) x 4
// (rows), each 64 tokens x 64 rows, ldmatrix fragments ping-ponged over the four k32 steps, one CTA per SM, the token
// tiles fastest in the grid.  The activations are the mma's A (m16) and the weight rows its B (n8), so a thread's
// accumulator pair is two adjacent weight rows of one token.  The mma is the block-scaled form with both scales 2^0 (the
// plain e4m3 form accumulates at half rate); fp32 accumulation over K in order, the two scales applied
// with rounded multiplies once at the end, so a row's bits do not depend on the chunk length or the tile it falls in.
// One product may span up to three weight matrices that share the activations (each with its own scale, output and
// stride): their row tiles run in one grid.
//
// BF16 outputs leave through shared memory: once the K loop is over, the weight stages' memory is the block's output
// tile, four slabs of 64 rows x 128 tokens in the 128-byte swizzle (the eight tokens a warp instruction touches fall in
// different banks).  An Add's residual slabs come in by TMA (their lines asked for a few stages before the K loop
// ends), the consumers write their rounded values into the tile and TMA stores write it out, so no thread waits on a
// load or a store of its own; the tile's token scales are copied into shared memory at the block's start for the same
// reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp8_gemm.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace basalt::prefill::fp8 {
namespace {

constexpr size_t kAlign16 = 16;
size_t pad16(size_t n) { return (n + kAlign16 - 1) & ~(kAlign16 - 1); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const uint32_t u = __float_as_uint(v);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return (uint8_t) (sign | 0x7Fu);
    if (ax >= 0x43E00000u) return (uint8_t) (sign | 0x7Eu);
    if (ax < 0x3C800000u) {
        const uint32_t m = (uint32_t) __float2int_rn(__uint_as_float(ax) * 512.0f);
        return (uint8_t) (sign | m);
    }
    const uint32_t mant_lsb = (ax >> 20) & 1u;
    const uint32_t rounded = ax + 0x0007FFFFu + mant_lsb;
    return (uint8_t) (sign | ((rounded - 0x3C000000u) >> 20));
#else
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
#endif
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, p, true);
    return p;
#else
    return (uint32_t) f32_to_e4m3(a)
         | ((uint32_t) f32_to_e4m3(b) << 8)
         | ((uint32_t) f32_to_e4m3(c) << 16)
         | ((uint32_t) f32_to_e4m3(d) << 24);
#endif
}
__device__ __forceinline__ float fp8_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
    const uint32_t exp = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__global__ void fp8_quantize_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                    uint8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* xr = x + r * ld;
    const bool vec4 = ((cols & 3) == 0) && ((ld & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0);
    float amax = 0.0f;
    if (vec4) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = xr4[c];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) amax = fmaxf(amax, fabsf(xr[c]));
    }
    amax = warp_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm[0] = amax;
    }
    __syncthreads();
    const float sc = sm[0] / 448.0f;
    const float raw_inv = sm[0] > 0.0f ? 448.0f / sm[0] : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    uint8_t* cr = codes + r * cols;
    if (vec4 && ((reinterpret_cast<uintptr_t>(cr) & 3u) == 0)) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        uint32_t* cr4 = reinterpret_cast<uint32_t*>(cr);
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = xr4[c];
            cr4[c] = f32x4_to_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) cr[c] = f32_to_e4m3(xr[c] * inv);
    }
    if (tid == 0) scales[r] = sc;
}

template <bool kUseLds>
__global__ __launch_bounds__(256) void fp8_gelu_mul_quantize_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int64_t rows, int64_t n, int64_t cols, int64_t ld,
    uint8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float sm_h[];
    __shared__ float sm_red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* gr = g + r * ld;
    const float* ur = u + r * ld;
    const bool vec4 = ((cols & 3) == 0) && ((ld & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(gr) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(ur) & 15u) == 0);
    float amax = 0.0f;
    if constexpr (kUseLds) {
        const float4* gr4 = reinterpret_cast<const float4*>(gr);
        const float4* ur4 = reinterpret_cast<const float4*>(ur);
        float4* sh4 = reinterpret_cast<float4*>(sm_h);
        const int64_t cols4 = cols >> 2;
        const int64_t n4_full = n >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            float4 hv;
            if (c < n4_full) {
                const float4 gv = gr4[c];
                const float4 uv = ur4[c];
                hv.x = fp8_gelu_tanh(gv.x) * uv.x;
                hv.y = fp8_gelu_tanh(gv.y) * uv.y;
                hv.z = fp8_gelu_tanh(gv.z) * uv.z;
                hv.w = fp8_gelu_tanh(gv.w) * uv.w;
            } else {
                const int64_t base = c << 2;
                hv.x = (base + 0 < n) ? fp8_gelu_tanh(gr[base + 0]) * ur[base + 0] : 0.0f;
                hv.y = (base + 1 < n) ? fp8_gelu_tanh(gr[base + 1]) * ur[base + 1] : 0.0f;
                hv.z = (base + 2 < n) ? fp8_gelu_tanh(gr[base + 2]) * ur[base + 2] : 0.0f;
                hv.w = (base + 3 < n) ? fp8_gelu_tanh(gr[base + 3]) * ur[base + 3] : 0.0f;
            }
            sh4[c] = hv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w))));
        }
    } else if (vec4) {
        const float4* gr4 = reinterpret_cast<const float4*>(gr);
        const float4* ur4 = reinterpret_cast<const float4*>(ur);
        const int64_t cols4 = cols >> 2;
        const int64_t n4_full = n >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            if (c < n4_full) {
                const float4 gv = gr4[c];
                const float4 uv = ur4[c];
                const float hx = fp8_gelu_tanh(gv.x) * uv.x;
                const float hy = fp8_gelu_tanh(gv.y) * uv.y;
                const float hz = fp8_gelu_tanh(gv.z) * uv.z;
                const float hw = fp8_gelu_tanh(gv.w) * uv.w;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hx), fabsf(hy)), fmaxf(fabsf(hz), fabsf(hw))));
            } else {
                const int64_t base = c << 2;
                for (int k = 0; k < 4; ++k) {
                    if (base + k < n) amax = fmaxf(amax, fabsf(fp8_gelu_tanh(gr[base + k]) * ur[base + k]));
                }
            }
        }
    } else {
        for (int64_t c = tid; c < n && c < cols; c += blockDim.x)
            amax = fmaxf(amax, fabsf(fp8_gelu_tanh(gr[c]) * ur[c]));
    }
    amax = warp_max(amax);
    if (lane == 0) sm_red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (int)(blockDim.x >> 5)) ? sm_red[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm_red[0] = amax;
    }
    __syncthreads();
    const float sc = sm_red[0] / 448.0f;
    const float raw_inv = sm_red[0] > 0.0f ? 448.0f / sm_red[0] : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    uint8_t* cr = codes + r * cols;
    if constexpr (kUseLds) {
        const float4* sh4 = reinterpret_cast<const float4*>(sm_h);
        uint32_t* cr4 = reinterpret_cast<uint32_t*>(cr);
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = sh4[c];
            cr4[c] = f32x4_to_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    } else if (vec4 && ((reinterpret_cast<uintptr_t>(cr) & 3u) == 0)) {
        const float4* gr4 = reinterpret_cast<const float4*>(gr);
        const float4* ur4 = reinterpret_cast<const float4*>(ur);
        uint32_t* cr4 = reinterpret_cast<uint32_t*>(cr);
        const int64_t cols4 = cols >> 2;
        const int64_t n4_full = n >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            float hx, hy, hz, hw;
            if (c < n4_full) {
                const float4 gv = gr4[c];
                const float4 uv = ur4[c];
                hx = fp8_gelu_tanh(gv.x) * uv.x;
                hy = fp8_gelu_tanh(gv.y) * uv.y;
                hz = fp8_gelu_tanh(gv.z) * uv.z;
                hw = fp8_gelu_tanh(gv.w) * uv.w;
            } else {
                const int64_t base = c << 2;
                hx = (base + 0 < n) ? fp8_gelu_tanh(gr[base + 0]) * ur[base + 0] : 0.0f;
                hy = (base + 1 < n) ? fp8_gelu_tanh(gr[base + 1]) * ur[base + 1] : 0.0f;
                hz = (base + 2 < n) ? fp8_gelu_tanh(gr[base + 2]) * ur[base + 2] : 0.0f;
                hw = (base + 3 < n) ? fp8_gelu_tanh(gr[base + 3]) * ur[base + 3] : 0.0f;
            }
            cr4[c] = f32x4_to_e4m3x4(hx * inv, hy * inv, hz * inv, hw * inv);
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            const float h = (c < n) ? fp8_gelu_tanh(gr[c]) * ur[c] : 0.0f;
            cr[c] = f32_to_e4m3(h * inv);
        }
    }
    if (tid == 0) scales[r] = sc;
}


// Register-cached 512-thread GELU*mul+FP8 quantize for gfx12 (cols <= 16384 -> <= 8 float4/thread, 0 dynamic LDS).
// Avoids the 61 KiB LDS occupancy cliff (1 WG/CU) on wide FFN layers such as n_ff = 15360.
__global__ __launch_bounds__(512) void fp8_gelu_mul_quantize_reg_gfx12_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int64_t rows, int64_t n, int64_t cols, int64_t ld,
    uint8_t* __restrict__ codes, float* __restrict__ scales) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm_red[16];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* gr = g + r * ld;
    const float* ur = u + r * ld;
    const float4* gr4 = reinterpret_cast<const float4*>(gr);
    const float4* ur4 = reinterpret_cast<const float4*>(ur);
    const int64_t cols4 = cols >> 2;
    const int64_t n4_full = n >> 2;
    float4 reg_h[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t c = (int64_t) tid + (int64_t) i * 512;
        if (c < cols4) {
            float4 hv;
            if (c < n4_full) {
                const float4 gv = gr4[c];
                const float4 uv = ur4[c];
                hv.x = fp8_gelu_tanh(gv.x) * uv.x;
                hv.y = fp8_gelu_tanh(gv.y) * uv.y;
                hv.z = fp8_gelu_tanh(gv.z) * uv.z;
                hv.w = fp8_gelu_tanh(gv.w) * uv.w;
            } else {
                const int64_t base = c << 2;
                hv.x = (base + 0 < n) ? fp8_gelu_tanh(gr[base + 0]) * ur[base + 0] : 0.0f;
                hv.y = (base + 1 < n) ? fp8_gelu_tanh(gr[base + 1]) * ur[base + 1] : 0.0f;
                hv.z = (base + 2 < n) ? fp8_gelu_tanh(gr[base + 2]) * ur[base + 2] : 0.0f;
                hv.w = (base + 3 < n) ? fp8_gelu_tanh(gr[base + 3]) * ur[base + 3] : 0.0f;
            }
            reg_h[i] = hv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w))));
        }
    }
    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };
    amax = warp_max(amax);
    if (lane == 0) sm_red[warp] = amax;
    lds_sync();
    if (warp == 0) {
        amax = (lane < 16) ? sm_red[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm_red[0] = amax;
    }
    lds_sync();
    const float sc = sm_red[0] / 448.0f;
    const float raw_inv = sm_red[0] > 0.0f ? 448.0f / sm_red[0] : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    uint32_t* cr4 = reinterpret_cast<uint32_t*>(codes + r * cols);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t c = (int64_t) tid + (int64_t) i * 512;
        if (c < cols4) {
            const float4 v = reg_h[i];
            cr4[c] = f32x4_to_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
    if (tid == 0) scales[r] = sc;
#endif
}

template <class T, bool kUseLds = false>
__global__ __launch_bounds__(256) void fp8_rmsnorm_quantize_kernel(const T* __restrict__ x, const float* __restrict__ w, float eps,
                                            int64_t rows, int64_t cols, uint8_t* __restrict__ codes,
                                            float* __restrict__ scales, T* __restrict__ xn) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float sm_buf[];
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const T* xr = x + r * cols;
    float ss = 0.0f;
    if constexpr (kUseLds && std::is_same_v<T, float>) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        float4* sb4 = reinterpret_cast<float4*>(sm_buf);
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = xr4[c];
            sb4[c] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            float v;
            if constexpr (std::is_same_v<T, float>) v = xr[c];
            else v = basalt::kernels::f32_from_bf16(xr[c]);
            ss += v * v;
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        ss = warp_sum(ss);
        if (lane == 0) sm[0] = rsqrtf(ss / (float) cols + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    float amax = 0.0f;
    if constexpr (kUseLds && std::is_same_v<T, float>) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* sb4 = reinterpret_cast<float4*>(sm_buf);
        float4* xn4 = xn ? reinterpret_cast<float4*>(xn + r * cols) : nullptr;
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = sb4[c];
            const float4 ww = w4[c];
            const float4 nv = make_float4(v.x * inv_rms * ww.x, v.y * inv_rms * ww.y,
                                          v.z * inv_rms * ww.z, v.w * inv_rms * ww.w);
            sb4[c] = nv;
            if (xn4) xn4[c] = nv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            float v;
            if constexpr (std::is_same_v<T, float>) v = xr[c];
            else v = basalt::kernels::f32_from_bf16(xr[c]);
            const float nv = v * inv_rms * w[c];
            if (xn) {
                if constexpr (std::is_same_v<T, float>) xn[r * cols + c] = nv;
                else xn[r * cols + c] = basalt::kernels::bf16_from_f32(nv);
            }
            amax = fmaxf(amax, fabsf(nv));
        }
    }
    amax = warp_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm[0] = amax;
    }
    __syncthreads();
    const float sc = sm[0] / 448.0f;
    const float raw_inv = sm[0] > 0.0f ? 448.0f / sm[0] : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    uint8_t* cr = codes + r * cols;
    if constexpr (kUseLds && std::is_same_v<T, float>) {
        const float4* sb4 = reinterpret_cast<const float4*>(sm_buf);
        uint32_t* cr4 = reinterpret_cast<uint32_t*>(cr);
        const int64_t cols4 = cols >> 2;
        for (int64_t c = tid; c < cols4; c += blockDim.x) {
            const float4 v = sb4[c];
            cr4[c] = f32x4_to_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            float v;
            if constexpr (std::is_same_v<T, float>) v = xr[c];
            else v = basalt::kernels::f32_from_bf16(xr[c]);
            cr[c] = f32_to_e4m3(v * inv_rms * w[c] * inv);
        }
    }
    if (tid == 0) scales[r] = sc;
}

__device__ __forceinline__ void store_epi(void* __restrict__ dst, int64_t idx, float v, int epi) {
    if (epi == (int) Epilogue::Store) reinterpret_cast<float*>(dst)[idx] = v;
    else if (epi == (int) Epilogue::Add) reinterpret_cast<float*>(dst)[idx] += v;
    else if (epi == (int) Epilogue::StoreBf16) reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
    else {
        auto* p = reinterpret_cast<uint16_t*>(dst) + idx;
        *p = basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(*p) + v);
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
__device__ __forceinline__ uint16_t fp8_e4m3_to_f16_bits(uint8_t b) {
    const uint32_t s = (uint32_t(b) & 0x80u) << 8;
    const uint32_t em = uint32_t(b) & 0x7Fu;
    if (em >= 8u) {
        return static_cast<uint16_t>(s | (em == 0x7Fu ? 0x7E00u : ((em << 7) + 0x2000u)));
    }
    static constexpr uint16_t kSub[8] = {0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
    return static_cast<uint16_t>(s | kSub[em]);
}
#endif

static int fp8_prefill_wmma_arch() {
    static int cached = -1;
    if (cached >= 0) return cached;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        if (prop.major == 11 || prop.major == 12) cached = prop.major;
        else if (prop.major == 10 && prop.minor >= 3) cached = 10;
        else cached = 0;
    } else {
        cached = 0;
    }
    return cached;
}

// Native gfx1200/gfx1201 128x128x64 FP8 WMMA GEMM:
// - 256 threads (8 warps = 4 M-warps x 2 N-warps; each warp computes 32x64 via 2x4 16x16x16 FP8 WMMAs)
// - Bank-conflict-free 80-byte-strided LDS (20 KiB -> 3 WGs/WGP) with half-K deinterleaved layout so
//   each ds_load_b128 fetches two 16-byte K-substeps (ks=0,1 or ks=2,3) in one instruction
// - Pipelined ks loads overlapped with WMMA, global loads overlapped with WMMA, LDS-only barrier
__global__ __launch_bounds__(256, 4) void fp8_gemm_wmma_gfx12_kernel(
    const uint8_t* __restrict__ w, int64_t w_rows, int64_t w_cols, const float* __restrict__ w_scale,
    const uint8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t rows,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v2i32 = int32_t __attribute__((ext_vector_type(2)));
    using v4i32 = int32_t __attribute__((ext_vector_type(4)));
    using v8f32 = float __attribute__((ext_vector_type(8)));

    constexpr int kGroupN = 8;
    const int num_m = (int)((rows + 127) >> 7);
    const int num_n = (int)((w_rows + 127) >> 7);
    const int pid = (int) blockIdx.x;
    const int tiles_per_group = kGroupN * num_m;
    const int grp = pid / tiles_per_group;
    const int first_n = grp * kGroupN;
    const int grp_n = min(num_n - first_n, kGroupN);
    const int in_grp = pid - grp * tiles_per_group;
    const int bn = first_n + (in_grp % grp_n);
    const int bm = in_grp / grp_n;

    const int64_t m0 = (int64_t) bm * 128;
    const int64_t n0 = (int64_t) bn * 128;

    // Single-buffered 64-byte-strided LDS with 16-byte XOR swizzle ((row >> 1) & 3):
    // 0 bank conflicts on ds_load_b128, 16 KiB total -> 4 WGs/WGP (8 waves/SIMD!).
    alignas(16) __shared__ uint8_t sa[128][64];
    alignas(16) __shared__ uint8_t sw[128][64];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..3 -> 32 M rows per warp
    const int wn = warp & 1;       // 0..1 -> 64 N rows per warp
    const int l_row = lane & 15;
    const int lh2 = (lane >> 4) * 2;  // 0 or 2

    const int load_r0 = tid >> 2;  // 0..63
    const int col16   = tid & 3;   // 0..3 -> ks = 0..3
    const int load_c  = col16 * 16;
    const int st_swz  = (load_r0 >> 1) & 3;
    const int sub8    = (col16 & 1) << 3;
    const int st_off0 = (((col16 >> 1) ^ st_swz) << 4) + sub8;
    const int st_off1 = (((2 + (col16 >> 1)) ^ st_swz) << 4) + sub8;

    const int64_t ga0 = m0 + load_r0;
    const int64_t ga1 = ga0 + 64;
    const int64_t gw0 = n0 + load_r0;
    const int64_t gw1 = gw0 + 64;
    const bool a0_ok = (ga0 < rows);
    const bool a1_ok = (ga1 < rows);
    const bool w0_ok = (gw0 < w_rows);
    const bool w1_ok = (gw1 < w_rows);

    const uint8_t* pa0 = a + ga0 * w_cols + load_c;
    const uint8_t* pa1 = a + ga1 * w_cols + load_c;
    const uint8_t* pw0 = w + gw0 * w_cols + load_c;
    const uint8_t* pw1 = w + gw1 * w_cols + load_c;

    const int a_r0 = wm * 32 + l_row;
    const int b_r0 = wn * 64 + l_row;
    const int a_swz = (a_r0 >> 1) & 3;
    const int b_swz = (b_r0 >> 1) & 3;
    const int a_off01 = ((lh2 + 0) ^ a_swz) << 4;
    const int a_off23 = ((lh2 + 1) ^ a_swz) << 4;
    const int b_off01 = ((lh2 + 0) ^ b_swz) << 4;
    const int b_off23 = ((lh2 + 1) ^ b_swz) << 4;

    v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    auto store_lds = [&](uint4 va0, uint4 va1, uint4 vw0, uint4 vw1) {
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off1]) = make_uint2(va1.z, va1.w);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off0]) = make_uint2(vw0.x, vw0.y);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off1]) = make_uint2(vw0.z, vw0.w);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off0]) = make_uint2(vw1.x, vw1.y);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off1]) = make_uint2(vw1.z, vw1.w);
    };

    auto wmma_step = [&](v2i32 a0, v2i32 a1, v2i32 b0, v2i32 b1, v2i32 b2, v2i32 b3) {
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc[0][1]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b2, acc[0][2]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b3, acc[0][3]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc[1][1]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b2, acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b3, acc[1][3]);
    };

    auto compute_tile = [&]() {
        const v4i32 A0_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off01]);
        const v4i32 A1_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off01]);
        const v4i32 B0_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off01]);
        const v4i32 B1_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off01]);
        const v4i32 B2_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off01]);
        const v4i32 B3_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off01]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[0], A0_01[1]}, v2i32{A1_01[0], A1_01[1]},
                  v2i32{B0_01[0], B0_01[1]}, v2i32{B1_01[0], B1_01[1]},
                  v2i32{B2_01[0], B2_01[1]}, v2i32{B3_01[0], B3_01[1]});

        const v4i32 A0_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off23]);
        const v4i32 A1_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off23]);
        const v4i32 B0_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off23]);
        const v4i32 B1_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off23]);
        const v4i32 B2_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off23]);
        const v4i32 B3_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off23]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[2], A0_01[3]}, v2i32{A1_01[2], A1_01[3]},
                  v2i32{B0_01[2], B0_01[3]}, v2i32{B1_01[2], B1_01[3]},
                  v2i32{B2_01[2], B2_01[3]}, v2i32{B3_01[2], B3_01[3]});
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_23[0], A0_23[1]}, v2i32{A1_23[0], A1_23[1]},
                  v2i32{B0_23[0], B0_23[1]}, v2i32{B1_23[0], B1_23[1]},
                  v2i32{B2_23[0], B2_23[1]}, v2i32{B3_23[0], B3_23[1]});
        wmma_step(v2i32{A0_23[2], A0_23[3]}, v2i32{A1_23[2], A1_23[3]},
                  v2i32{B0_23[2], B0_23[3]}, v2i32{B1_23[2], B1_23[3]},
                  v2i32{B2_23[2], B2_23[3]}, v2i32{B3_23[2], B3_23[3]});
        __builtin_amdgcn_sched_barrier(0);
    };

    if (w_cols > 0) {
        const bool k0_ok = (load_c < w_cols);
        uint4 va0 = (a0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 va1 = (a1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa1) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw0 = (w0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw1 = (w1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw1) : make_uint4(0u, 0u, 0u, 0u);
        store_lds(va0, va1, vw0, vw1);
        lds_sync();

        const int64_t k_main = (w_cols & ~63LL) - 64;
        const bool full_tile = (m0 + 128 <= rows) && (n0 + 128 <= w_rows);
        if (full_tile) {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = *reinterpret_cast<const uint4*>(pa0 + kn);
                va1 = *reinterpret_cast<const uint4*>(pa1 + kn);
                vw0 = *reinterpret_cast<const uint4*>(pw0 + kn);
                vw1 = *reinterpret_cast<const uint4*>(pw1 + kn);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        } else {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = a0_ok ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                va1 = a1_ok ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw0 = w0_ok ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw1 = w1_ok ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        }
        if (k_main >= 0 && k_main + 64 < w_cols) {
            const int64_t kn = k_main + 64;
            const bool kn_ok = (kn + load_c < w_cols);
            va0 = (a0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            va1 = (a1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw0 = (w0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw1 = (w1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            __builtin_amdgcn_sched_barrier(0);
            compute_tile();
            lds_sync();
            store_lds(va0, va1, vw0, vw1);
            lds_sync();
        }
        compute_tile();
    }

    const float ws = w_scale ? *w_scale : 1.0f;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (gt >= rows) continue;
            const float sc = ws * a_scales[gt];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t gr = n0 + wn * 64 + nj * 16 + d_col;
                if (gr < w_rows) store_epi(dst, gt * ld_dst + gr, acc[mi][nj][i] * sc, epi);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(128) void fp8_gemm_wmma_kernel(
    const uint8_t* __restrict__ w, int64_t w_rows, int64_t w_cols, const float* __restrict__ w_scale,
    const uint8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t rows,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v2i32 = int32_t __attribute__((ext_vector_type(2)));
    using v8f32 = float __attribute__((ext_vector_type(8)));
    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ uint8_t sa[64][72];
    alignas(16) __shared__ uint8_t sw[64][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int load_r0 = tid >> 2;
    const int load_c  = (tid & 3) * 16;

    v8f32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        const bool k_ok = (k0 + load_c < w_cols);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = load_r0 + p * 32;
            const int64_t gt = m0 + lr;
            uint4 vx = {0, 0, 0, 0};
            if (gt < rows && k_ok) vx = *reinterpret_cast<const uint4*>(a + gt * w_cols + k0 + load_c);
            *reinterpret_cast<uint4*>(&sa[lr][load_c]) = vx;

            const int64_t gr = n0 + lr;
            uint4 vw = {0, 0, 0, 0};
            if (gr < w_rows && k_ok) vw = *reinterpret_cast<const uint4*>(w + gr * w_cols + k0 + load_c);
            *reinterpret_cast<uint4*>(&sw[lr][load_c]) = vw;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }
    const float ws = w_scale ? *w_scale : 1.0f;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (gt >= rows) continue;
            const float sc = ws * a_scales[gt];
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int64_t gr = n0 + wn * 32 + nj * 16 + d_col;
                if (gr < w_rows) store_epi(dst, gt * ld_dst + gr, acc[mi][nj][i] * sc, epi);
            }
        }
    }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    using v8f32  = float __attribute__((ext_vector_type(8)));
    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ _Float16 sa[64][40];
    alignas(16) __shared__ _Float16 sw[64][40];

    auto e4m3_fast_f16 = [](uint32_t b) -> uint32_t {
        const uint32_t s = (b & 0x80u) << 8;
        const uint32_t em = b & 0x7Fu;
        const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, em << 8);
        const uint32_t norm = (em == 0x7Fu) ? 0x7E00u : ((em << 7) + 0x2000u);
        return s | ((em < 8u) ? sub : norm);
    };
    auto alu_unpack = [&](uint4 v, uint16_t* out_p) {
        uint4* dst4 = reinterpret_cast<uint4*>(out_p);
        dst4[0] = make_uint4(
            e4m3_fast_f16(v.x & 0xFFu) | (e4m3_fast_f16((v.x >> 8) & 0xFFu) << 16),
            e4m3_fast_f16((v.x >> 16) & 0xFFu) | (e4m3_fast_f16(v.x >> 24) << 16),
            e4m3_fast_f16(v.y & 0xFFu) | (e4m3_fast_f16((v.y >> 8) & 0xFFu) << 16),
            e4m3_fast_f16((v.y >> 16) & 0xFFu) | (e4m3_fast_f16(v.y >> 24) << 16));
        dst4[1] = make_uint4(
            e4m3_fast_f16(v.z & 0xFFu) | (e4m3_fast_f16((v.z >> 8) & 0xFFu) << 16),
            e4m3_fast_f16((v.z >> 16) & 0xFFu) | (e4m3_fast_f16(v.z >> 24) << 16),
            e4m3_fast_f16(v.w & 0xFFu) | (e4m3_fast_f16((v.w >> 8) & 0xFFu) << 16),
            e4m3_fast_f16((v.w >> 16) & 0xFFu) | (e4m3_fast_f16(v.w >> 24) << 16));
    };

    const int tid = (int) threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int l_row  = lane & 15;
    const int d_half = lane >> 4;
    const int load_r = tid >> 1;
    const int load_c = (tid & 1) * 16;

    v8f32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    const int64_t gt = m0 + load_r;
    const int64_t gr = n0 + load_r;
    auto load_tile = [&](int64_t k0, uint4& vx, uint4& vw) {
        const bool k_ok = (k0 + load_c < w_cols);
        vx = (gt < rows && k_ok) ? *reinterpret_cast<const uint4*>(a + gt * w_cols + k0 + load_c)
                                 : make_uint4(0u, 0u, 0u, 0u);
        vw = (gr < w_rows && k_ok) ? *reinterpret_cast<const uint4*>(w + gr * w_cols + k0 + load_c)
                                   : make_uint4(0u, 0u, 0u, 0u);
    };
    uint4 vx, vw;
    if (w_cols > 0) load_tile(0, vx, vw);
    for (int64_t k0 = 0; k0 < w_cols; k0 += 32) {
        alu_unpack(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
        alu_unpack(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
        __syncthreads();
        if (k0 + 32 < w_cols) load_tile(k0 + 32, vx, vw);
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const v16f16 a0 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][ks]);
            const v16f16 a1 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][ks]);
            const v16f16 b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 0  + l_row][ks]);
            const v16f16 b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 16 + l_row][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }
    const float ws = w_scale ? *w_scale : 1.0f;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + wm * 32 + mi * 16 + d_half + 2 * i;
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int64_t gr_o = n0 + wn * 32 + nj * 16 + l_row;
                if (gr_o < w_rows) store_epi(dst, gt_o * ld_dst + gr_o, acc[mi][nj][i] * sc, epi);
            }
        }
    }
#endif
}

struct Gfx11SegArgs {
    const uint8_t* w[3];
    const float* w_scale[3];
    void* dst[3];
    int64_t w_rows[3];
    int64_t ld_dst[3];
    int n_tiles_end[3];
    int nseg;
};

// High-throughput gfx11 FP8 WMMA kernel: BM=128, BN=256, BK=64, 8 warps (2x4, 4x4 WMMAs/warp),
// 48 KiB XOR-8 swizzled bank-conflict-free LDS (1 WG/CU = 8 waves/CU), packed 2x E4M3->FP16 unpack,
// LDS-only barriers (no L0 cache invalidation or premature vmcnt stalls), and MALL tile swizzle.
template <bool Segmented, int BN>
__global__ __launch_bounds__(256, BN == 128 ? 2 : 1) void fp8_gemm_wmma_128_gfx11_kernel(
    const uint8_t* __restrict__ w_arg, int64_t w_rows_arg, int64_t w_cols, const float* __restrict__ w_scale_arg,
    const uint8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t rows,
    void* __restrict__ dst_arg, int64_t ld_dst_arg, int epi, Gfx11SegArgs seg) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(BN == 128 || BN == 256, "BN must be 128 or 256");
    constexpr int kNTiles = BN / 64;   // 2 (32 cols/warp) or 4 (64 cols/warp)
    constexpr int kWarpN  = BN / 4;    // 32 or 64
    using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    using v8f32  = float __attribute__((ext_vector_type(8)));

    // Swizzle tile order in 8-wide M groups to improve MALL/L2 reuse of A and W tiles.
    constexpr int kGroupM = 8;
    const int num_m = (int) gridDim.y;
    const int num_n = (int) gridDim.x;
    const int linear = (int) blockIdx.y * num_n + (int) blockIdx.x;
    const int group_size = kGroupM * num_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * kGroupM;
    const int group_m = min(num_m - first_m, kGroupM);
    const int rem = linear - group_id * group_size;
    const int bm = first_m + (rem % group_m);
    const int bn_global = rem / group_m;

    const uint8_t* __restrict__ w = w_arg;
    const float* __restrict__ w_scale = w_scale_arg;
    void* __restrict__ dst = dst_arg;
    int64_t w_rows = w_rows_arg;
    int64_t ld_dst = ld_dst_arg;
    int bn = bn_global;
    if constexpr (Segmented) {
        int s = 0;
        if (seg.nseg > 1 && bn_global >= seg.n_tiles_end[0]) s = 1;
        if (seg.nseg > 2 && bn_global >= seg.n_tiles_end[1]) s = 2;
        bn = bn_global - (s > 0 ? seg.n_tiles_end[s - 1] : 0);
        w = seg.w[s];
        w_scale = seg.w_scale[s];
        dst = seg.dst[s];
        w_rows = seg.w_rows[s];
        ld_dst = seg.ld_dst[s];
    }

    const int64_t m0 = (int64_t) bm * 128;
    const int64_t n0 = (int64_t) bn * BN;

    // Single-buffered XOR-8 swizzled LDS (32 KiB for BN=128, 48 KiB for BN=256, 0 bank conflicts).
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[BN][8];

    // Bit-exact E4M3 -> 2^-8 * FP16 for both normal (e>=1) and subnormal (e==0) values:
    // placing each E4M3 byte in bits [15:8] / [31:24], (p & 0x80008000) | ((p >> 1) & 0x3F803F80)
    // yields exact FP16 scaled by 2^-8; the 2^16 factor is folded into ws in the epilogue.
    auto e4m3x2_to_f16x2 = [](uint32_t word, uint32_t sel) -> uint32_t {
        const uint32_t p = __builtin_amdgcn_perm(0u, word, sel);
        return (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    };
    auto unpack_swz = [&](uint4 v, uint4* row_u4, int sub, int row_id) {
        const int swz = row_id & 7;
        row_u4[(sub * 2) ^ swz] = make_uint4(
            e4m3x2_to_f16x2(v.x, 0x010C000Cu),
            e4m3x2_to_f16x2(v.x, 0x030C020Cu),
            e4m3x2_to_f16x2(v.y, 0x010C000Cu),
            e4m3x2_to_f16x2(v.y, 0x030C020Cu));
        row_u4[(sub * 2 + 1) ^ swz] = make_uint4(
            e4m3x2_to_f16x2(v.z, 0x010C000Cu),
            e4m3x2_to_f16x2(v.z, 0x030C020Cu),
            e4m3x2_to_f16x2(v.w, 0x010C000Cu),
            e4m3x2_to_f16x2(v.w, 0x030C020Cu));
    };
    auto load_frag = [](const uint4* row_u4, int ks, int row_id) -> v16f16 {
        const int swz = row_id & 7;
        uint4 v[2];
        v[0] = row_u4[(ks * 2) ^ swz];
        v[1] = row_u4[(ks * 2 + 1) ^ swz];
        v16f16 f;
        __builtin_memcpy(&f, v, 32);
        return f;
    };
    auto lds_barrier = []() {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    };
    auto wave_barrier = []() {
        asm volatile("s_barrier" ::: "memory");
    };

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1 (64 M rows per warp = 4x16)
    const int wn = warp & 3;     // 0..3 (64 N cols per warp = 4x16)
    const int l_row  = lane & 15;
    const int d_half = lane >> 4;
    const int l_row0 = tid >> 2;          // 0..63 (4 threads per row = 64B coalesced)
    const int l_row1 = l_row0 + 64;       // 64..127
    const int l_row2 = l_row0 + 128;      // 128..191 (BN==256)
    const int l_row3 = l_row0 + 192;      // 192..255 (BN==256)
    const int l_sub  = tid & 3;           // 0..3 (16B chunk within BK=64)
    const int load_c = l_sub * 16;

    v8f32 acc[4][kNTiles] = {};

    const int64_t gt0 = m0 + l_row0, gt1 = m0 + l_row1;
    const int64_t gr0 = n0 + l_row0, gr1 = n0 + l_row1, gr2 = n0 + l_row2, gr3 = n0 + l_row3;
    const bool a_ok0 = (gt0 < rows),   a_ok1 = (gt1 < rows);
    const bool w_ok0 = (gr0 < w_rows), w_ok1 = (gr1 < w_rows);
    const bool w_ok2 = (BN == 256) && (gr2 < w_rows);
    const bool w_ok3 = (BN == 256) && (gr3 < w_rows);
    const int64_t a_off0 = gt0 * w_cols + load_c, a_off1 = gt1 * w_cols + load_c;
    const int64_t w_off0 = gr0 * w_cols + load_c, w_off1 = gr1 * w_cols + load_c;
    const int64_t w_off2 = gr2 * w_cols + load_c, w_off3 = gr3 * w_cols + load_c;

    uint4 vx0 = a_ok0 ? *reinterpret_cast<const uint4*>(a + a_off0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vx1 = a_ok1 ? *reinterpret_cast<const uint4*>(a + a_off1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vw0 = w_ok0 ? *reinterpret_cast<const uint4*>(w + w_off0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vw1 = w_ok1 ? *reinterpret_cast<const uint4*>(w + w_off1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vw2 = make_uint4(0u, 0u, 0u, 0u), vw3 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BN == 256) {
        vw2 = w_ok2 ? *reinterpret_cast<const uint4*>(w + w_off2) : make_uint4(0u, 0u, 0u, 0u);
        vw3 = w_ok3 ? *reinterpret_cast<const uint4*>(w + w_off3) : make_uint4(0u, 0u, 0u, 0u);
    }

#pragma unroll 1
    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        unpack_swz(vx0, sa[l_row0], l_sub, l_row0);
        unpack_swz(vx1, sa[l_row1], l_sub, l_row1);
        unpack_swz(vw0, sw[l_row0], l_sub, l_row0);
        unpack_swz(vw1, sw[l_row1], l_sub, l_row1);
        if constexpr (BN == 256) {
            unpack_swz(vw2, sw[l_row2], l_sub, l_row2);
            unpack_swz(vw3, sw[l_row3], l_sub, l_row3);
        }
        lds_barrier();
        if (k0 + 64 < w_cols) {
            vx0 = a_ok0 ? *reinterpret_cast<const uint4*>(a + a_off0 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
            vx1 = a_ok1 ? *reinterpret_cast<const uint4*>(a + a_off1 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
            vw0 = w_ok0 ? *reinterpret_cast<const uint4*>(w + w_off0 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
            vw1 = w_ok1 ? *reinterpret_cast<const uint4*>(w + w_off1 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BN == 256) {
                vw2 = w_ok2 ? *reinterpret_cast<const uint4*>(w + w_off2 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
                vw3 = w_ok3 ? *reinterpret_cast<const uint4*>(w + w_off3 + k0 + 64) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            v16f16 b[kNTiles];
#pragma unroll
            for (int nj = 0; nj < kNTiles; ++nj) {
                const int wr = wn * kWarpN + nj * 16 + l_row;
                b[nj] = load_frag(sw[wr], ks, wr);
            }
            v16f16 a_cur = load_frag(sa[wm * 64 + l_row], ks, wm * 64 + l_row);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                v16f16 a_nxt;
                if (mi + 1 < 4) {
                    const int ar_n = wm * 64 + (mi + 1) * 16 + l_row;
                    a_nxt = load_frag(sa[ar_n], ks, ar_n);
                }
#pragma unroll
                for (int nj = 0; nj < kNTiles; ++nj) {
                    acc[mi][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_cur, b[nj], acc[mi][nj]);
                }
                if (mi + 1 < 4) a_cur = a_nxt;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (k0 + 64 < w_cols) wave_barrier();
    }

    const float ws = (w_scale ? *w_scale : 1.0f) * 65536.0f;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + wm * 64 + mi * 16 + d_half + 2 * i;
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
#pragma unroll
            for (int nj = 0; nj < kNTiles; ++nj) {
                const int64_t gr_o = n0 + wn * kWarpN + nj * 16 + l_row;
                if (gr_o < w_rows) store_epi(dst, gt_o * ld_dst + gr_o, acc[mi][nj][i] * sc, epi);
            }
        }
    }
#endif
}

// Native RDNA 2 (gfx1030/1031/1032) 128x128x32 FP8 GEMM using v_dot2_f32_f16 directly:
// - 256 threads (2x4 warps; 8x8 FP32 accumulator tile per thread -> 64 v_dot2_f32_f16 per 4 ds_read_b128)
// - Zero __shfl / ds_bpermute (eliminates emulated WMMA overhead completely)
// - Transposed [BK/2][BM/BN + 4] v2f16 LDS (16.5 KiB total -> 2 WG/CU) with conflict-free stores & loads
// - Bit-exact 3-instruction E4M3 -> 2^-8 * FP16 unpack (scale 2^16 folded into epilogue)
__global__ __launch_bounds__(256, 2) void fp8_gemm_vdot2_128_gfx103_kernel(
    const uint8_t* __restrict__ w, int64_t w_rows, int64_t w_cols, const float* __restrict__ w_scale,
    const uint8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t rows,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(BASALT_HIP_GFX103)
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));

    const int num_m = (int)((rows + 127) >> 7);
    const int num_n = (int)((w_rows + 127) >> 7);
    constexpr int kGroupM = 8;
    const int pid = (int)blockIdx.y * num_n + (int)blockIdx.x;
    const int tiles_per_group = kGroupM * num_n;
    const int grp = pid / tiles_per_group;
    const int first_m = grp * kGroupM;
    const int gm = min(kGroupM, num_m - first_m);
    const int rem = pid - grp * tiles_per_group;
    const int64_t m0 = (int64_t)(first_m + rem % gm) * 128;
    const int64_t n0 = (int64_t)(rem / gm) * 128;

    alignas(16) __shared__ uint32_t sa[2][16][132];
    alignas(16) __shared__ uint32_t sw[2][16][132];

    auto e4m3x2_to_f16x2 = [](uint32_t word, uint32_t sel) -> uint32_t {
        const uint32_t p = __builtin_amdgcn_perm(0u, word, sel);
        return (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    };

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int tm = lane >> 2;
    const int tn = lane & 3;
    const int m_base0 = wm * 64 + tm * 4;
    const int m_base1 = m_base0 + 32;
    const int n_base0 = wn * 32 + tn * 4;
    const int n_base1 = n_base0 + 16;

    const int load_r = tid >> 1;
    const int load_h = tid & 1;
    const int load_c = load_h * 16;

    auto unpack_store = [e4m3x2_to_f16x2, load_r, load_h](uint4 v, uint32_t (&s)[16][132]) {
        uint32_t u[8];
        u[0] = e4m3x2_to_f16x2(v.x, 0x010C000Cu);
        u[1] = e4m3x2_to_f16x2(v.x, 0x030C020Cu);
        u[2] = e4m3x2_to_f16x2(v.y, 0x010C000Cu);
        u[3] = e4m3x2_to_f16x2(v.y, 0x030C020Cu);
        u[4] = e4m3x2_to_f16x2(v.z, 0x010C000Cu);
        u[5] = e4m3x2_to_f16x2(v.z, 0x030C020Cu);
        u[6] = e4m3x2_to_f16x2(v.w, 0x010C000Cu);
        u[7] = e4m3x2_to_f16x2(v.w, 0x030C020Cu);
        const int base_k = load_h * 8;
        const int rot = load_h * 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int q = (p + rot) & 7;
            s[base_k + q][load_r] = u[q];
        }
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int64_t gt = m0 + load_r;
    const int64_t gr = n0 + load_r;
    const bool a_ok = (gt < rows);
    const bool w_ok = (gr < w_rows);
    const int64_t a_off = gt * w_cols + load_c;
    const int64_t w_off = gr * w_cols + load_c;

    if (w_cols > 0) {
        uint4 vx = a_ok ? *reinterpret_cast<const uint4*>(a + a_off) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw = w_ok ? *reinterpret_cast<const uint4*>(w + w_off) : make_uint4(0u, 0u, 0u, 0u);
        unpack_store(vx, sa[0]);
        unpack_store(vw, sw[0]);
        __syncthreads();

        int buf = 0;
#pragma unroll 1
        for (int64_t k0 = 0; k0 < w_cols; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < w_cols);
            if (has_nxt) {
                vx = a_ok ? *reinterpret_cast<const uint4*>(a + a_off + k0 + 32) : make_uint4(0u, 0u, 0u, 0u);
                vw = w_ok ? *reinterpret_cast<const uint4*>(w + w_off + k0 + 32) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                uint4 a_u0 = *reinterpret_cast<const uint4*>(&sa[buf][kp][m_base0]);
                uint4 a_u1 = *reinterpret_cast<const uint4*>(&sa[buf][kp][m_base1]);
                uint4 b_u0 = *reinterpret_cast<const uint4*>(&sw[buf][kp][n_base0]);
                uint4 b_u1 = *reinterpret_cast<const uint4*>(&sw[buf][kp][n_base1]);
                v2f16 va[8], vb[8];
                __builtin_memcpy(&va[0], &a_u0, 16);
                __builtin_memcpy(&va[4], &a_u1, 16);
                __builtin_memcpy(&vb[0], &b_u0, 16);
                __builtin_memcpy(&vb[4], &b_u1, 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = __builtin_amdgcn_fdot2(va[i], vb[j], acc[i][j], false);
                    }
                }
            }
            if (has_nxt) {
                unpack_store(vx, sa[buf ^ 1]);
                unpack_store(vw, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    const float ws = (w_scale ? *w_scale : 1.0f) * 65536.0f;
    const int64_t gr0 = n0 + n_base0;
    const int64_t gr1 = n0 + n_base1;
    const bool vec_range = ((ld_dst & 3) == 0) && (gr0 + 3 < w_rows) && (gr1 + 3 < w_rows);
    const bool vec_f32 = vec_range && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    const bool vec_bf16 = vec_range && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    if (vec_f32 && epi == (int) Epilogue::Store) {
        auto* dst_f = reinterpret_cast<float*>(dst);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + (i < 4 ? (m_base0 + i) : (m_base1 + (i - 4)));
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
            float* row = dst_f + gt_o * ld_dst;
            *reinterpret_cast<float4*>(row + gr0) = make_float4(
                acc[i][0] * sc, acc[i][1] * sc, acc[i][2] * sc, acc[i][3] * sc);
            *reinterpret_cast<float4*>(row + gr1) = make_float4(
                acc[i][4] * sc, acc[i][5] * sc, acc[i][6] * sc, acc[i][7] * sc);
        }
    } else if (vec_f32 && epi == (int) Epilogue::Add) {
        auto* dst_f = reinterpret_cast<float*>(dst);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + (i < 4 ? (m_base0 + i) : (m_base1 + (i - 4)));
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
            float* row = dst_f + gt_o * ld_dst;
            float4 d0 = *reinterpret_cast<const float4*>(row + gr0);
            float4 d1 = *reinterpret_cast<const float4*>(row + gr1);
            d0.x += acc[i][0] * sc; d0.y += acc[i][1] * sc; d0.z += acc[i][2] * sc; d0.w += acc[i][3] * sc;
            d1.x += acc[i][4] * sc; d1.y += acc[i][5] * sc; d1.z += acc[i][6] * sc; d1.w += acc[i][7] * sc;
            *reinterpret_cast<float4*>(row + gr0) = d0;
            *reinterpret_cast<float4*>(row + gr1) = d1;
        }
    } else if (vec_bf16 && epi == (int) Epilogue::StoreBf16) {
        auto* dst_b = reinterpret_cast<uint16_t*>(dst);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + (i < 4 ? (m_base0 + i) : (m_base1 + (i - 4)));
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
            uint16_t* row = dst_b + gt_o * ld_dst;
            const uint32_t b01 = uint32_t(basalt::kernels::bf16_from_f32(acc[i][0] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(acc[i][1] * sc)) << 16);
            const uint32_t b23 = uint32_t(basalt::kernels::bf16_from_f32(acc[i][2] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(acc[i][3] * sc)) << 16);
            const uint32_t b45 = uint32_t(basalt::kernels::bf16_from_f32(acc[i][4] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(acc[i][5] * sc)) << 16);
            const uint32_t b67 = uint32_t(basalt::kernels::bf16_from_f32(acc[i][6] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(acc[i][7] * sc)) << 16);
            *reinterpret_cast<uint2*>(row + gr0) = make_uint2(b01, b23);
            *reinterpret_cast<uint2*>(row + gr1) = make_uint2(b45, b67);
        }
    } else if (vec_bf16 && epi == (int) Epilogue::AddBf16) {
        auto* dst_b = reinterpret_cast<uint16_t*>(dst);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + (i < 4 ? (m_base0 + i) : (m_base1 + (i - 4)));
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
            uint16_t* row = dst_b + gt_o * ld_dst;
            const uint2 d0 = *reinterpret_cast<const uint2*>(row + gr0);
            const uint2 d1 = *reinterpret_cast<const uint2*>(row + gr1);
            const uint32_t b01 = uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d0.x)) + acc[i][0] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d0.x >> 16)) + acc[i][1] * sc)) << 16);
            const uint32_t b23 = uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d0.y)) + acc[i][2] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d0.y >> 16)) + acc[i][3] * sc)) << 16);
            const uint32_t b45 = uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d1.x)) + acc[i][4] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d1.x >> 16)) + acc[i][5] * sc)) << 16);
            const uint32_t b67 = uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d1.y)) + acc[i][6] * sc)) |
                                 (uint32_t(basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(uint16_t(d1.y >> 16)) + acc[i][7] * sc)) << 16);
            *reinterpret_cast<uint2*>(row + gr0) = make_uint2(b01, b23);
            *reinterpret_cast<uint2*>(row + gr1) = make_uint2(b45, b67);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t gt_o = m0 + (i < 4 ? (m_base0 + i) : (m_base1 + (i - 4)));
            if (gt_o >= rows) continue;
            const float sc = ws * a_scales[gt_o];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int64_t gr_o = n0 + (j < 4 ? (n_base0 + j) : (n_base1 + (j - 4)));
                if (gr_o < w_rows) store_epi(dst, gt_o * ld_dst + gr_o, acc[i][j] * sc, epi);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(256) void fp8_gemm_hip_kernel(
    const uint8_t* __restrict__ w, int64_t w_rows, int64_t w_cols, const float* __restrict__ w_scale,
    const uint8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t rows,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t r = (int64_t) blockIdx.x * 16 + tx;
    const int64_t t = (int64_t) blockIdx.y * 16 + ty;
    __shared__ float sa[16][32];
    __shared__ float sw[16][32];
    float acc = 0.0f;
    const int lin = ty * 16 + tx;
    for (int64_t k0 = 0; k0 < w_cols; k0 += 32) {
        for (int i = lin; i < 16 * 32; i += 256) {
            const int lt = i >> 5, lk = i & 31;
            const int64_t gt = (int64_t) blockIdx.y * 16 + lt;
            const int64_t gr = (int64_t) blockIdx.x * 16 + lt;
            sa[lt][lk] = (gt < rows && k0 + lk < w_cols) ? e4m3_to_f32(a[gt * w_cols + k0 + lk]) : 0.0f;
            sw[lt][lk] = (gr < w_rows && k0 + lk < w_cols) ? e4m3_to_f32(w[gr * w_cols + k0 + lk]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) acc = fmaf(sa[ty][kk], sw[tx][kk], acc);
        __syncthreads();
    }
    if (t >= rows || r >= w_rows) return;
    const float ws = w_scale ? *w_scale : 1.0f;
    const float v = acc * ws * a_scales[t];
    store_epi(dst, t * ld_dst + r, v, epi);
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return pad16((size_t) rows * (size_t) cols) + pad16((size_t) rows * sizeof(float));
}
float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + pad16((size_t) rows * (size_t) cols));
}
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    fp8_quantize_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, static_cast<uint8_t*>(act), act_scales(act, rows, cols));
}
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* xn, void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = static_cast<uint8_t*>(act);
    float* scales = act_scales(act, rows, cols);
    const bool can_lds = (cols <= 15360) && ((cols & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(codes) & 3u) == 0) &&
                         (!xn || ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0));
    if (can_lds) {
        const size_t smem = (size_t) cols * sizeof(float);
        fp8_rmsnorm_quantize_kernel<float, true><<<(unsigned) rows, 256, smem, (cudaStream_t) stream>>>(
            x, w, eps, rows, cols, codes, scales, xn);
    } else {
        fp8_rmsnorm_quantize_kernel<float, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
            x, w, eps, rows, cols, codes, scales, xn);
    }
}
void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    fp8_rmsnorm_quantize_kernel<uint16_t><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, rows, cols, static_cast<uint8_t*>(act), act_scales(act, rows, cols), xn);
}
void gelu_mul_quantize(const float* g, const float* u, int64_t rows, int64_t n, int64_t cols, int64_t ld, void* act,
                       void* stream) {
    if (rows <= 0) return;
    uint8_t* codes = static_cast<uint8_t*>(act);
    float* scales = act_scales(act, rows, cols);
    const bool can_lds = (cols <= 15360) && ((cols & 3) == 0) && ((ld & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(g) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(u) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(codes) & 3u) == 0);
    if (can_lds && cols <= 16384 && fp8_prefill_wmma_arch() == 12) {
        fp8_gelu_mul_quantize_reg_gfx12_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(
            g, u, rows, n, cols, ld, codes, scales);
    } else if (can_lds) {
        const size_t smem = (size_t) cols * sizeof(float);
        fp8_gelu_mul_quantize_kernel<true><<<(unsigned) rows, 256, smem, (cudaStream_t) stream>>>(
            g, u, rows, n, cols, ld, codes, scales);
    } else {
        fp8_gelu_mul_quantize_kernel<false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
            g, u, rows, n, cols, ld, codes, scales);
    }
}
void gemm(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const void* act, int64_t rows, void* dst,
          int64_t ld_dst, Epilogue epi, void* stream) {
    if (rows <= 0 || w_rows <= 0) return;
    const auto* a = static_cast<const uint8_t*>(act);
    const auto* as = reinterpret_cast<const float*>(a + pad16((size_t) rows * (size_t) w_cols));
    const int wmma_arch = fp8_prefill_wmma_arch();
    if (wmma_arch == 12 && (w_cols & 15) == 0 && rows >= 64 && w_rows >= 64) {
        const unsigned num_m = (unsigned)((rows + 127) / 128);
        const unsigned num_n = (unsigned)((w_rows + 127) / 128);
        fp8_gemm_wmma_gfx12_kernel<<<dim3(num_m * num_n), 256, 0, (cudaStream_t) stream>>>(
            w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi);
        return;
    }
    if (wmma_arch == 10 && rows > 32 && w_rows > 32 && (w_cols & 31) == 0) {
        dim3 grid((unsigned)((w_rows + 127) / 128), (unsigned)((rows + 127) / 128));
        fp8_gemm_vdot2_128_gfx103_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi);
        return;
    }
    if (wmma_arch == 11 && rows > 64 && w_rows > 64 && (w_cols & 63) == 0) {
        const unsigned m_tiles = (unsigned)((rows + 127) / 128);
        const unsigned n256 = (unsigned)((w_rows + 255) / 256);
        Gfx11SegArgs empty_seg{};
        if (w_rows >= 3840 && (int64_t) n256 * m_tiles >= 384) {
            fp8_gemm_wmma_128_gfx11_kernel<false, 256><<<dim3(n256, m_tiles), 256, 0, (cudaStream_t) stream>>>(
                w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi, empty_seg);
        } else {
            const unsigned n128 = (unsigned)((w_rows + 127) / 128);
            fp8_gemm_wmma_128_gfx11_kernel<false, 128><<<dim3(n128, m_tiles), 256, 0, (cudaStream_t) stream>>>(
                w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi, empty_seg);
        }
        return;
    }
    if (wmma_arch > 0 && (w_cols & 15) == 0) {
        dim3 grid((unsigned)((w_rows + 63) / 64), (unsigned)((rows + 63) / 64));
        fp8_gemm_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi);
        return;
    }
    dim3 grid((unsigned)((w_rows + 15) / 16), (unsigned)((rows + 15) / 16));
    fp8_gemm_hip_kernel<<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
        w, w_rows, w_cols, w_scale, a, as, rows, dst, ld_dst, (int) epi);
}
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    const int wmma_arch = fp8_prefill_wmma_arch();
    if (wmma_arch == 11 && nseg >= 2 && nseg <= 3 && rows > 64 && (w_cols & 63) == 0) {
        bool all_ok = true;
        bool all_ge3840 = true;
        Gfx11SegArgs args256{}, args128{};
        args256.nseg = args128.nseg = nseg;
        int total_n256 = 0, total_n128 = 0;
        for (int i = 0; i < nseg; ++i) {
            if (seg[i].rows <= 64) { all_ok = false; break; }
            if (seg[i].rows < 3840) all_ge3840 = false;
            args256.w[i] = args128.w[i] = seg[i].w;
            args256.w_scale[i] = args128.w_scale[i] = seg[i].w_scale;
            args256.dst[i] = args128.dst[i] = seg[i].dst;
            args256.w_rows[i] = args128.w_rows[i] = seg[i].rows;
            args256.ld_dst[i] = args128.ld_dst[i] = seg[i].ld_dst;
            total_n256 += (int)((seg[i].rows + 255) / 256);
            total_n128 += (int)((seg[i].rows + 127) / 128);
            args256.n_tiles_end[i] = total_n256;
            args128.n_tiles_end[i] = total_n128;
        }
        if (all_ok) {
            const auto* a = static_cast<const uint8_t*>(act);
            const auto* as = reinterpret_cast<const float*>(a + pad16((size_t) rows * (size_t) w_cols));
            const unsigned m_tiles = (unsigned)((rows + 127) / 128);
            if (all_ge3840 && (int64_t) total_n256 * m_tiles >= 384) {
                fp8_gemm_wmma_128_gfx11_kernel<true, 256><<<dim3((unsigned) total_n256, m_tiles), 256, 0, (cudaStream_t) stream>>>(
                    nullptr, 0, w_cols, nullptr, a, as, rows, nullptr, 0, (int) epi, args256);
            } else {
                fp8_gemm_wmma_128_gfx11_kernel<true, 128><<<dim3((unsigned) total_n128, m_tiles), 256, 0, (cudaStream_t) stream>>>(
                    nullptr, 0, w_cols, nullptr, a, as, rows, nullptr, 0, (int) epi, args128);
            }
            return;
        }
    }
    for (int i = 0; i < nseg; ++i)
        gemm(seg[i].w, seg[i].rows, w_cols, seg[i].w_scale, act, rows, seg[i].dst, seg[i].ld_dst, epi, stream);
}

}  // namespace basalt::prefill::fp8
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::fp8 {
namespace {

constexpr int BT = 128, BR = 256, BK = 128, ST = 2;     // tokens, weight rows, K per stage, stages
constexpr int WT = 2, WR = 4;                           // consumer warps over tokens, rows
constexpr int NCONS = WT * WR * 32, NT = NCONS + 32;    // consumer threads; plus the producer warp
constexpr int WTOK = BT / WT, WROW = BR / WR;           // a warp's 64 tokens x 64 rows
constexpr int MT = WTOK / 16, MR = WROW / 8;            // its mma tiles: 4 x 8
constexpr int ACT_BYTES = ST * BT * BK, W_BYTES = ST * BR * BK;
// A block's BF16 output tile takes the weight stages' memory: slabs of SLAB_ROWS rows (128 bytes a token)
constexpr int SLAB_ROWS = 64, SLABS = BR / SLAB_ROWS, SLAB_BYTES = BT * SLAB_ROWS * 2;
constexpr int OUT_BYTES = SLABS * SLAB_BYTES;
constexpr int FETCH_STAGES = 6;                         // stages before the K loop's end an Add asks for its residual lines
static_assert(OUT_BYTES <= W_BYTES && WROW == SLAB_ROWS && MR == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");
// the stages, the barriers (full and empty per stage, the output tile's two), the tile's token scales
constexpr int SMEM = ACT_BYTES + W_BYTES + (2 * ST + 2) * 8 + BT * 4;
constexpr int MAX_SEG = 3;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler (MSVC), so the
// argument carries the bytes at the 64-byte boundary the hardware requires and the kernel reads them as a descriptor.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Seg {
    const float* scale;
    void* dst;
    int64_t ld;
    int rows;
    int tile0;   // first row tile of this segment in the grid
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];   // activations, then each segment's weights
    TmaDesc tm_out[MAX_SEG];   // each segment's BF16 output rows
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, k_tiles, epi;
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
// m16n8k32 e4m3 x e4m3 -> f32, block-scaled with both scales 0x7f (2^0): the raw dot product at full accumulate rate
__device__ __forceinline__ void mma_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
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
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, unsigned long long* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(map), "r"(k), "r"(row), "r"(su(bar)) : "memory");
}
// The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block
// may then end, or reuse the memory).
__device__ __forceinline__ void tma_store2d(const TmaDesc* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(c0), "r"(c1), "r"(su(src))
                 : "memory");
}
__device__ __forceinline__ void stores_read() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
// 16 bytes to shared memory, the first `n` of them from src and zeros after
__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(n) : "memory");
}
// byte offset of (row, logical byte) in a 128-byte-row tile the TMA wrote with the 128-byte swizzle
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// BF16: the outputs are BF16 (Store rounds the product, Add widens the BF16 residual, adds in fp32 and rounds once)
template <bool BF16>
__global__ void __launch_bounds__(NT, 1) gemm_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_BYTES;
    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + ACT_BYTES + W_BYTES);
    unsigned long long* empty = full + ST;
    unsigned long long* tile_in = empty + ST;     // BF16: the output tile is the consumers' (an Add's residual is in it)
    unsigned long long* tile_out = tile_in + 1;   // BF16: every consumer warp has written its part of the tile
    float* scale_s = reinterpret_cast<float*>(tile_out + 1);   // BF16: the tile's token scales (zero past the call's tokens)
    // the grid: weight row tiles of every segment, the token tiles fastest (a weight tile serves them back to back)
    // (worked out where used, so the consumers carry nothing extra through the K loop: 9 warps leave 168 registers)
    const auto tile = [&](int& si, int& row0, int& tok0) {
        const int row_tile = blockIdx.x / p.tok_tiles, tok_tile = blockIdx.x - row_tile * p.tok_tiles;
        si = 0;
        for (int i = 1; i < p.nseg; ++i)
            if (row_tile >= p.seg[i].tile0) si = i;
        row0 = (row_tile - p.seg[si].tile0) * BR;
        tok0 = tok_tile * BT;
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, WT * WR);
        }
        mb_init(tile_in, 1);
        mb_init(tile_out, WT * WR);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        // the producer warp: every lane keeps the ring's pace (so the lanes can each do a share of the copies and
        // prefetches below), the first lane issues the tensor copies
        const bool lead = threadIdx.x == 0;
        int si, row0, tok0;
        tile(si, row0, tok0);
        const TmaDesc* tw = &p.tm[1 + si];
        const auto issue = [&](int kt) {
            const int st = kt % ST;
            mb_wait(empty + st, 1u ^ ((kt / ST) & 1u));
            if (lead) {
                mb_expect(full + st, (BT + BR) * BK);   // a box past the tensor still counts whole (zero filled)
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, tw, kt * BK, row0, full + st);
            }
        };
        const int first = min(ST, p.k_tiles);   // the ring's first fill waits for no stage
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (BF16) {   // the tile's token scales, a 16-byte piece a lane, while the first stages come in
            const int t = tok0 + (int) threadIdx.x * 4;
            cp16z(scale_s + threadIdx.x * 4, p.a_scale + t, min(max(p.ntok - t, 0), 4) * 4);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        const bool add = BF16 && p.epi == (int) Epilogue::AddBf16;
        const int fetch_at = max(first, p.k_tiles - FETCH_STAGES);
        for (int kt = first; kt < p.k_tiles; ++kt) {
            issue(kt);
            if constexpr (BF16) {
                if (add && kt == fetch_at) {   // the residual tile's lines (4 tokens x 4 lines a lane) toward the last level cache
                    const Seg sg = p.seg[si];
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int tk = tok0 + (int) threadIdx.x * 4 + (i >> 2), r = row0 + (i & 3) * 64;
                        if (tk < p.ntok && r < sg.rows)
                            asm volatile("prefetch.global.L2 [%0];" ::"l"(static_cast<const __nv_bfloat16*>(sg.dst) + (int64_t) tk * sg.ld + r) : "memory");
                    }
                }
            }
        }
        if constexpr (BF16) {
            // the stages are the consumers' until every warp has left the last one; then the weight stages' memory is the
            // output tile: an Add's residual comes in first, the consumers write it, and it goes out
            for (int kt = p.k_tiles; kt < p.k_tiles + ST; ++kt) mb_wait(empty + kt % ST, 1u ^ ((kt / ST) & 1u));
            if (lead) {
                if (add) {
                    mb_expect(tile_in, OUT_BYTES);
#pragma unroll
                    for (int s = 0; s < SLABS; ++s) tma2d(wt + s * SLAB_BYTES, &p.tm_out[si], row0 + s * SLAB_ROWS, tok0, tile_in);
                } else {
                    mb_arrive(tile_in);
                }
            }
            mb_wait(tile_out, 0);
            if (lead) {
#pragma unroll
                for (int s = 0; s < SLABS; ++s)
                    if (row0 + s * SLAB_ROWS < p.seg[si].rows) tma_store2d(&p.tm_out[si], row0 + s * SLAB_ROWS, tok0, wt + s * SLAB_BYTES);
                stores_read();
            }
        }
        return;
    }
    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5, wtk = warp / WR, wrw = warp % WR;
    float acc[MT][MR][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
    // the K loop a stage pair at a time, so each tile's stage (its shared-memory offsets and barriers) is a constant
    const auto stage = [&](const int st, const unsigned phase) {
        mb_wait(full + st, phase);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto load = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        load(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
                    mma_e4m3(acc[mt][mr][0], acc[mt][mr][1], acc[mt][mr][2], acc[mt][mr][3], af[slot][mt][0], af[slot][mt][1],
                             af[slot][mt][2], af[slot][mt][3], bf[slot][mr][0], bf[slot][mr][1]);
        }
        // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    };
    static_assert(ST == 2, "the K loop pairs the two stages");
    for (int kt = 0; kt < p.k_tiles; kt += 2) {
        const unsigned phase = (kt / 2) & 1u;
        stage(0, phase);
        if (kt + 1 < p.k_tiles) stage(1, phase);
    }
    int si, row0, tok0;
    tile(si, row0, tok0);
    const Seg sg = p.seg[si];
    const float ws = sg.scale ? *sg.scale : 1.0f;
    const bool add = p.epi == (int) Epilogue::Add || p.epi == (int) Epilogue::AddBf16;
    if constexpr (BF16) {
        // Into the block's tile: a token row at a time, its pairs read (Add) before any is written.  Rows and tokens past
        // the output are written too: the store leaves them out, and the residual load gave them zeros.
        mb_wait(tile_in, 0);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = wtk * WTOK + mt * 16 + (lane >> 2) + h * 8;
                const float as = scale_s[tl];
                // the thread's pair of fragment mr: the slab's token row tl, 16-byte piece mr (swizzled by the token)
                unsigned char* pr = wt + wrw * SLAB_BYTES + tl * 128 + (lane & 3) * 4;
                float2 res[MR];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    res[mr] = make_float2(0.0f, 0.0f);
                    if (add) res[mr] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pr + ((mr ^ (tl & 7)) << 4)));
                }
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    // rounded products, then the add: no contraction into an fma, so the bits do not depend on the instance
                    float2 v = make_float2(__fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), ws),
                                           __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), ws));
                    if (add) v = make_float2(__fadd_rn(res[mr].x, v.x), __fadd_rn(res[mr].y, v.y));
                    *reinterpret_cast<__nv_bfloat162*>(pr + ((mr ^ (tl & 7)) << 4)) = __floats2bfloat162_rn(v.x, v.y);
                }
            }
        // the tile's writes (generic proxy) are ordered before the store's async-proxy read
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(tile_out);
    } else {
        // a token row at a time: with Add, its residual pairs are all loaded before any is written back (the loads overlap),
        // and only one row's worth is live beside the accumulators (no spills at 168 registers)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * WTOK + mt * 16 + (lane >> 2) + h * 8;
                if (tk >= p.ntok) continue;
                const float as = __ldg(p.a_scale + tk);
                float* orow = static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld;
                float2 res[MR];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int r = row0 + wrw * WROW + mr * 8 + 2 * (lane & 3);
                    res[mr] = make_float2(0.0f, 0.0f);
                    if (add && r < sg.rows) res[mr] = __ldcg(reinterpret_cast<const float2*>(orow + r));
                }
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int r = row0 + wrw * WROW + mr * 8 + 2 * (lane & 3);
                    if (r >= sg.rows) continue;
                    // rounded products, then the add: no contraction into an fma, so the bits do not depend on the instance
                    float2 v = make_float2(__fmul_rn(__fmul_rn(acc[mt][mr][2 * h], as), ws),
                                           __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], as), ws));
                    if (add) v = make_float2(__fadd_rn(res[mr].x, v.x), __fadd_rn(res[mr].y, v.y));
                    *reinterpret_cast<float2*>(orow + r) = v;
                }
            }
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

// One block per row: amax over the row, then E4M3 codes of x * 448 / amax (saturating, round to nearest even).
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn.
// In: float or __nv_bfloat16 rows (xn, when written, in the same type).
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void store4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}
template <bool NORM, class In = float>
__global__ void __launch_bounds__(256) quantize_kernel(const In* __restrict__ x, int64_t cols, int64_t ld,
                                                      uint8_t* __restrict__ codes, float* __restrict__ scale,
                                                      const float* __restrict__ nw = nullptr, float eps = 0.0f,
                                                      In* __restrict__ xn = nullptr) {
    __shared__ float red[8];
    __shared__ float inv_s, inv_rms_s;
    const In* xr = x + (int64_t) blockIdx.x * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
            const float4 v = load4(xr + i);
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.0f;
            for (int i = 0; i < 8; ++i) t += red[i];
            inv_rms_s = rsqrtf(t / (float) cols + eps);
        }
        __syncthreads();
        inv_rms = inv_rms_s;
    }
    auto val4 = [&](int64_t i) -> float4 {
        float4 v = load4(xr + i);
        if (NORM) {
            const float4 w = *reinterpret_cast<const float4*>(nw + i);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float m = 0.0f;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        if (NORM && xn) store4(xn + (int64_t) blockIdx.x * cols + i, v);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t = fmaxf(t, red[i]);
        scale[blockIdx.x] = t / 448.0f;
        const float raw_inv = t > 0.0f ? 448.0f / t : 0.0f;
        inv_s = isfinite(raw_inv) ? raw_inv : 0.0f;
    }
    __syncthreads();
    const float inv = inv_s;
    uint8_t* cr = codes + (int64_t) blockIdx.x * cols;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(cr + i) = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float) + 16; }
float* act_scales(void* act, int64_t rows, int64_t cols) { return (float*) ((uint8_t*) act + scale_off(rows, cols)); }

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, codes, scale);
    ck("quantize");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, cols, codes, scale, w, eps, xn);
    ck("quantize");
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, uint16_t* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    quantize_kernel<true, __nv_bfloat16><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), cols, cols, codes, scale, w, eps, reinterpret_cast<__nv_bfloat16*>(xn));
    ck("quantize");
}

namespace {
__device__ __forceinline__ float cuda_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__global__ void gelu_mul_quantize_kernel(const float* __restrict__ g, const float* __restrict__ u, int64_t n, int64_t cols,
                                         int64_t ld, uint8_t* __restrict__ codes, float* __restrict__ scale) {
    __shared__ float red[8], inv_s;
    const float* gr = g + (int64_t) blockIdx.x * ld;
    const float* ur = u + (int64_t) blockIdx.x * ld;
    auto h4 = [&](int64_t i) -> float4 {
        if (i + 4 <= n) {
            const float4 gv = *reinterpret_cast<const float4*>(gr + i);
            const float4 uv = *reinterpret_cast<const float4*>(ur + i);
            return make_float4(cuda_gelu_tanh(gv.x) * uv.x, cuda_gelu_tanh(gv.y) * uv.y,
                               cuda_gelu_tanh(gv.z) * uv.z, cuda_gelu_tanh(gv.w) * uv.w);
        }
        return make_float4(i + 0 < n ? cuda_gelu_tanh(gr[i + 0]) * ur[i + 0] : 0.0f,
                           i + 1 < n ? cuda_gelu_tanh(gr[i + 1]) * ur[i + 1] : 0.0f,
                           i + 2 < n ? cuda_gelu_tanh(gr[i + 2]) * ur[i + 2] : 0.0f,
                           i + 3 < n ? cuda_gelu_tanh(gr[i + 3]) * ur[i + 3] : 0.0f);
    };
    float m = 0.0f;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = h4(i);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t = fmaxf(t, red[i]);
        scale[blockIdx.x] = t / 448.0f;
        const float raw_inv = t > 0.0f ? 448.0f / t : 0.0f;
        inv_s = isfinite(raw_inv) ? raw_inv : 0.0f;
    }
    __syncthreads();
    const float inv = inv_s;
    uint8_t* cr = codes + (int64_t) blockIdx.x * cols;
    for (int64_t i = threadIdx.x * 4; i < cols; i += 1024) {
        const float4 v = h4(i);
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(cr + i) = (uint32_t) lo | ((uint32_t) hi << 16);
    }
}
}  // namespace

void gelu_mul_quantize(const float* g, const float* u, int64_t rows, int64_t n, int64_t cols, int64_t ld, void* act,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (gelu_mul ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    float* scale = (float*) (codes + scale_off(rows, cols));
    gelu_mul_quantize_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(g, u, n, cols, ld, codes, scale);
    ck("gelu_mul_quantize");
}

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
// A row-major [rows][cols] byte matrix as a 128-byte-swizzled map with boxes of 128 bytes x box_rows.
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill fp8: tensor map for a [%lld x %lld] matrix", (long long) rows, (long long) cols);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

// BF16 output rows [tokens][ld] of `rows` values as a 128-byte-swizzled map with boxes of one slab of a block's tile.
void tmap_out(TmaDesc* out, void* dst, int64_t rows, int64_t tokens, int64_t ld) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) rows, (cuuint64_t) tokens}, str[1] = {(cuuint64_t) ld * 2};
    const cuuint32_t box[2] = {(cuuint32_t) SLAB_ROWS, (cuuint32_t) BT}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, dst, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill fp8: tensor map for [%lld x %lld] output rows", (long long) tokens, (long long) rows);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}
}  // namespace

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill fp8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "prefill fp8: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "prefill fp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    const bool bf16 = epi == Epilogue::StoreBf16 || epi == Epilogue::AddBf16;
    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, BT);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        // BF16 rows are written by tensor stores: 16-byte aligned, a multiple of 16 bytes apart
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & (bf16 ? 15 : 7)) != 0 ||
            s.ld_dst % (bf16 ? 8 : 2) != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill fp8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, BR);
        if (bf16) tmap_out(&p.tm_out[i], s.dst, s.rows, rows, s.ld_dst);
        p.seg[i] = {s.w_scale, s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) ((s.rows + BR - 1) / BR);
    }
    p.a_scale = (const float*) ((const uint8_t*) act + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + BT - 1) / BT);
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);   // a K tail past the tensor reads as zeros
    p.epi = (int) epi;
    if (bf16)
        gemm_kernel<true><<<(unsigned) (tiles * p.tok_tiles), NT, SMEM, (cudaStream_t) stream>>>(p);
    else
        gemm_kernel<false><<<(unsigned) (tiles * p.tok_tiles), NT, SMEM, (cudaStream_t) stream>>>(p);
    ck("gemm");
}

void gemm(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const void* act, int64_t rows, void* dst,
          int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scale, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::fp8
#endif  // BASALT_BACKEND_HIP
