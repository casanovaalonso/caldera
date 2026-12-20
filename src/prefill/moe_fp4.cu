// src/prefill/moe_fp4.cu - see include/basalt/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {

__device__ __forceinline__ float e2m1_lut(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15];
}
__device__ __forceinline__ uint8_t f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t c;
    if (a < 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a < 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a < 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a < 5.0f) c = 6;
    else c = 7;
    return sign | c;
}
__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = uint32_t(b) & 0x7Fu;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t mant = u & 0x7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}
__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    return __nv_cvt_float_to_fp8(fmaxf(0.0f, v), __NV_SATFINITE, __NV_E4M3) & 0x7fu;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float eval_act(float g, float u, bool gelu, float cg, float cu, float lim, const float* tail) {
    const float sg = tail[0], su = tail[1], sd = tail[2];
    g *= sg;
    u *= su;
    float h;
    if (gelu) {
        h = gelu_tanh(g) * u;
    } else if (cg > 0.0f || cu > 0.0f) {
        const float gc = (cg > 0.0f) ? cg * tanhf(g / cg) : g;
        const float uc = (cu > 0.0f) ? cu * tanhf(u / cu) : u;
        h = (gc / (1.0f + expf(-g))) * uc;
    } else if (lim > 0.0f) {
        const float gc = fminf(g, lim);
        const float uc = fmaxf(-lim, fminf(lim, u));
        h = (gc / (1.0f + expf(-gc))) * (uc + 1.0f);
    } else {
        h = (g / (1.0f + expf(-g))) * u;
    }
    return h * sd;
}

// Flat row-major token planes: codes [rows][cols/2], then UE4M3 scales [rows][cols/16].
__host__ __device__ __forceinline__ size_t tok_scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols / 2 + 15) & ~size_t(15);
}

// Tile planes: each tile is 64 rows x cols values -> codes [64 * cols / 2] + scales [64 * cols / 16].
__host__ __device__ __forceinline__ size_t tile_stride_bytes(int64_t cols) {
    return (size_t) kTileTokens * ((size_t) cols / 2 + (size_t) cols / 16);
}

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    tile_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        acc += (cnt + kTileTokens - 1) / kTileTokens;
        tile_off[i + 1] = acc;
    }
}

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_gate) {
    if (threadIdx.x != 0) return;
    int32_t tacc = 0, bacc = 0;
    tile_off[0] = 0;
    blk_off[0] = 0;
    if (blk_gate) blk_gate[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        int32_t nt = (cnt + kTileTokens - 1) / kTileTokens;
        int32_t nb = (cnt + 2 * kTileTokens - 1) / (2 * kTileTokens);
        tacc += nt;
        bacc += nb;
        tile_off[i + 1] = tacc;
        blk_off[i + 1] = bacc;
        if (blk_gate) blk_gate[i + 1] = bacc;
    }
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

template <int InKind>  // 0=f32, 1=f16, 2=bf16
__global__ void quantize_tokens_kernel(const void* __restrict__ x, int64_t tokens, int64_t cols, int64_t ld,
                                       uint8_t* __restrict__ a4, float* __restrict__ gs, bool two) {
    const int64_t r = blockIdx.x;
    if (r >= tokens) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float rmax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        rmax = fmaxf(rmax, fabsf(v));
    }
    rmax = warp_max(rmax);
    if (lane == 0) sm[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        rmax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        rmax = warp_max(rmax);
        if (lane == 0) sm[0] = rmax;
    }
    __syncthreads();
    const float gscale = sm[0] / (6.0f * 448.0f);
    if (tid == 0) gs[r] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
    const int64_t eff_cols = two ? 2 * cols : cols;
    uint8_t* codes = a4;
    uint8_t* scales = a4 + tok_scale_off(tokens, eff_cols);
    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int64_t c = g * 16 + j;
            float v = 0.0f;
            if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
            else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            vals[j] = v;
            gmax = fmaxf(gmax, fabsf(v));
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
        const int64_t g0 = two ? 2 * g : g;
        scales[r * (eff_cols / 16) + g0] = sb0;
        uint8_t* dst0 = codes + r * (eff_cols / 2) + g0 * 8;
        float rem[16];
        float rmax2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            dst0[j] = (uint8_t)((hi << 4) | lo);
            if (two) {
                rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
            }
        }
        if (two) {
            const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
            const float s1 = ue4m3_to_f32(sb1) * gscale;
            const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
            scales[r * (eff_cols / 16) + g0 + 1] = sb1;
            uint8_t* dst1 = codes + r * (eff_cols / 2) + (g0 + 1) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                dst1[j] = (uint8_t)((hi << 4) | lo);
            }
        }
    }
}

template <int InKind>
__global__ void quantize_tiled_kernel(const void* __restrict__ x, const int32_t* __restrict__ ids,
                                      const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                      uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols, int64_t ld, bool two) {
    const int32_t r = bounds[0] + (int32_t) blockIdx.x;
    if (r >= bounds[n]) return;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (bounds[mid] <= r) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t local_r = r - bounds[e];
    const int32_t src_r = ids ? ids[r] : r;
    const int32_t tile = tile_off[e] + (local_r / kTileTokens);
    const int32_t rt = local_r % kTileTokens;

    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float rmax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[(int64_t) src_r * ld + c];
        else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[(int64_t) src_r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[(int64_t) src_r * ld + c]);
        rmax = fmaxf(rmax, fabsf(v));
    }
    rmax = warp_max(rmax);
    if (lane == 0) sm[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        rmax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        rmax = warp_max(rmax);
        if (lane == 0) sm[0] = rmax;
    }
    __syncthreads();
    const float gscale = sm[0] / (6.0f * 448.0f);
    if (tid == 0) gs[(int64_t) tile * kTileTokens + rt] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    const int64_t eff_cols = two ? 2 * cols : cols;
    uint8_t* tbase = a4 + (size_t) tile * tile_stride_bytes(eff_cols);
    uint8_t* codes = tbase + (size_t) rt * (size_t)(eff_cols / 2);
    uint8_t* scales = tbase + (size_t) kTileTokens * (size_t)(eff_cols / 2) + (size_t) rt * (size_t)(eff_cols / 16);
    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
        if constexpr (InKind == 0) {
            const float* row_p = reinterpret_cast<const float*>(x) + (int64_t) src_r * ld + g * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 q = *reinterpret_cast<const float4*>(row_p + k * 4);
                vals[k * 4 + 0] = q.x; vals[k * 4 + 1] = q.y; vals[k * 4 + 2] = q.z; vals[k * 4 + 3] = q.w;
                gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w))));
            }
        } else if constexpr (InKind == 1) {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(x) + (int64_t) src_r * ld + g * 16;
            const uint4 q0 = *reinterpret_cast<const uint4*>(row_p);
            const uint4 q1 = *reinterpret_cast<const uint4*>(row_p + 8);
            const uint32_t u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v0 = basalt::kernels::f32_from_f16((uint16_t)(u[k] & 0xFFFFu));
                const float v1 = basalt::kernels::f32_from_f16((uint16_t)(u[k] >> 16));
                vals[2 * k] = v0; vals[2 * k + 1] = v1;
                gmax = fmaxf(gmax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        } else {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(x) + (int64_t) src_r * ld + g * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = basalt::kernels::f32_from_bf16(row_p[j]);
                vals[j] = v;
                gmax = fmaxf(gmax, fabsf(v));
            }
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
        const int64_t g0 = two ? 2 * g : g;
        scales[g0] = sb0;
        float rem[16];
        float rmax2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            codes[g0 * 8 + j] = (uint8_t)((hi << 4) | lo);
            if (two) {
                rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
            }
        }
        if (two) {
            const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
            const float s1 = ue4m3_to_f32(sb1) * gscale;
            const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
            scales[g0 + 1] = sb1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                codes[(g0 + 1) * 8 + j] = (uint8_t)((hi << 4) | lo);
            }
        }
    }
}

__device__ __forceinline__ float dot_nvfp4_row(const uint8_t* w_row_blocks, const uint8_t* a_codes,
                                               const uint8_t* a_scales, int64_t w_cols, bool two) {
    const int64_t nblk = w_cols / 64;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 36;
        const uint8_t* wd = wb;
        const uint8_t* wq = wb + 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ws = ue4m3_to_f32(wd[s]);
            const int64_t g = b * 4 + s;
            const int64_t g0 = two ? 2 * g : g;
            const float as0 = ue4m3_to_f32(a_scales[g0]);
            const uint8_t* ac0 = a_codes + g0 * 8;
            float sub0 = 0.0f;
            float sub1 = 0.0f;
            const float as1 = two ? ue4m3_to_f32(a_scales[g0 + 1]) : 0.0f;
            const uint8_t* ac1 = two ? (a_codes + (g0 + 1) * 8) : nullptr;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // ggml NVFP4: wq[8*s + j] holds value 16*s + j (low) and 16*s + j + 8 (high).
                const uint8_t wbyte = wq[8 * s + j];
                const float w_lo = e2m1_lut(wbyte & 15);
                const float w_hi = e2m1_lut(wbyte >> 4);
                // Activation byte k holds 2k (low) and 2k+1 (high).
                // Index j is in [0..7], index j+8 is in [8..15].
                const uint8_t ab_lo = ac0[j >> 1];
                const float a_lo = e2m1_lut((j & 1) ? (ab_lo >> 4) : (ab_lo & 15));
                const uint8_t ab_hi = ac0[(j + 8) >> 1];
                const float a_hi = e2m1_lut((j & 1) ? (ab_hi >> 4) : (ab_hi & 15));
                sub0 = fmaf(w_lo, a_lo, fmaf(w_hi, a_hi, sub0));
                if (two) {
                    const uint8_t ab1_lo = ac1[j >> 1];
                    const float a1_lo = e2m1_lut((j & 1) ? (ab1_lo >> 4) : (ab1_lo & 15));
                    const uint8_t ab1_hi = ac1[(j + 8) >> 1];
                    const float a1_hi = e2m1_lut((j & 1) ? (ab1_hi >> 4) : (ab1_hi & 15));
                    sub1 = fmaf(w_lo, a1_lo, fmaf(w_hi, a1_hi, sub1));
                }
            }
            sum = fmaf(sub0, ws * as0, sum);
            if (two) sum = fmaf(sub1, ws * as1, sum);
        }
    }
    return sum;
}

__global__ void moe_fp4_run_kernel(Product p) {
    const int e = blockIdx.z;
    if (e >= p.n) return;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;

    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_cols) return;

    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                        : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    const uint8_t* w = blob + p.w_off;
    const int64_t row_bytes = (p.w_cols / 64) * 36;

    const uint8_t* ac = nullptr;
    const uint8_t* as = nullptr;
    float gscale = 1.0f;
    const int64_t eff_cols = p.two ? 2 * p.w_cols : p.w_cols;
    if (p.ids && !p.tile_off) {
        const int32_t tok = p.ids[row];
        const auto* base_a = static_cast<const uint8_t*>(p.a4);
        ac = base_a + (size_t) tok * (size_t)(eff_cols / 2);
        as = base_a + tok_scale_off(p.tokens, eff_cols) + (size_t) tok * (size_t)(eff_cols / 16);
        gscale = p.gs[tok];
    } else {
        const int32_t tile = p.tile_off[e] + (local_r / kTileTokens);
        const int32_t rt = local_r % kTileTokens;
        const uint8_t* tbase = static_cast<const uint8_t*>(p.a4) + (size_t) tile * tile_stride_bytes(eff_cols);
        ac = tbase + (size_t) rt * (size_t)(eff_cols / 2);
        as = tbase + (size_t) kTileTokens * (size_t)(eff_cols / 2) + (size_t) rt * (size_t)(eff_cols / 16);
        gscale = p.gs[(int64_t) tile * kTileTokens + rt];
    }

    float out_val;
    if (p.swiglu) {
        const float g = dot_nvfp4_row(w + o * row_bytes, ac, as, p.w_cols, p.two) * gscale;
        const float u = dot_nvfp4_row(w + (o + out_cols) * row_bytes, ac, as, p.w_cols, p.two) * gscale;
        const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
        out_val = eval_act(g, u, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
    } else {
        out_val = dot_nvfp4_row(w + o * row_bytes, ac, as, p.w_cols, p.two) * gscale;
    }

    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(out_val);
    else p.dst[dst_row * p.ld_dst + o] = out_val;
}

__global__ void gather_tails_kernel(Product p, size_t tail_off, float* __restrict__ dst) {
    const int e = blockIdx.x;
    const int k = threadIdx.x;
    if (e >= p.n || k >= 4) return;
    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                        : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    dst[4 * e + k] = reinterpret_cast<const float*>(blob + tail_off)[k];
}

__global__ void batch_gate_up_kernel(Batch b) {
    const int e = blockIdx.z;
    if (e >= b.n) return;
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= b.ff) return;

    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int32_t tok = b.ids[row];
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* ac = base_a + (size_t) tok * (size_t)(b.n_embd / 2);
    const uint8_t* as = base_a + tok_scale_off(b.tokens, b.n_embd) + (size_t) tok * (size_t)(b.n_embd / 16);
    const float gscale = b.gsx[tok];

    const float g = dot_nvfp4_row(blob + o * row_bytes, ac, as, b.n_embd, false) * gscale;
    const float u = dot_nvfp4_row(blob + (o + b.ff) * row_bytes, ac, as, b.n_embd, false) * gscale;
    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const float h = eval_act(g, u, false, 0.0f, 0.0f, 0.0f, tail);
    b.h_bf16[(int64_t) row * b.ff + o] = basalt::kernels::bf16_from_f32(h);
}

__global__ void batch_down_kernel(Batch b) {
    const int e = blockIdx.z;
    if (e >= b.n) return;
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= b.n_embd) return;

    const uint8_t* w = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int32_t tile = b.tile_off[e] + (local_r / kTileTokens);
    const int32_t rt = local_r % kTileTokens;
    const uint8_t* tbase = static_cast<const uint8_t*>(b.a4h) + (size_t) tile * tile_stride_bytes(b.ff);
    const uint8_t* ac = tbase + (size_t) rt * (size_t)(b.ff / 2);
    const uint8_t* as = tbase + (size_t) kTileTokens * (size_t)(b.ff / 2) + (size_t) rt * (size_t)(b.ff / 16);
    const float gscale = b.gsh[(int64_t) tile * kTileTokens + rt];
    const float v = dot_nvfp4_row(w + o * row_bytes, ac, as, b.ff, false) * gscale;
    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
    else b.dm[(int64_t) row * b.n_embd + o] = v;
}


using v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float __attribute__((ext_vector_type(8)));

static bool is_wmma_device() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
              (prop.major == 11 || prop.major == 12 || (prop.major == 10 && prop.minor >= 3))) ? 1 : 0;
    return cached != 0;
}

__device__ __forceinline__ int find_expert_for_tile(const int32_t* __restrict__ tile_off, int n, int32_t gtile) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= gtile) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ uint32_t e2m1_pair_to_f16x2(uint32_t n0, uint32_t n1) {
    const uint32_t sel = ((n1 & 7u) << 24) | ((n0 & 7u) << 8);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
}

__device__ __forceinline__ _Float16 ue4m3_to_f16(uint8_t b) {
    const uint32_t u = uint32_t(b) & 0x7Fu;
    const uint32_t exp = u >> 3;
    const uint32_t mant = u & 7u;
    const uint16_t h = exp ? static_cast<uint16_t>(((exp + 8u) << 10) | (mant << 7))
                           : static_cast<uint16_t>(__builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, mant << 8));
    _Float16 out;
    __builtin_memcpy(&out, &h, 2);
    return out;
}

struct ActRaw { uint2 packed[2]; uint8_t sc[2]; bool valid[2]; };
struct WRaw   { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };

__device__ __forceinline__ void load_act_raw_64(
    ActRaw& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile) {
    const size_t code_row_bytes = (size_t)(cols >> 1);
    const size_t scale_row_bytes = (size_t)(cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(cols)) : nullptr;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        r.valid[p] = (lr < tile_rows);
        if (r.valid[p]) {
            const int64_t g = b * 4 + s;
            if (tiled_src) {
                r.packed[p] = *reinterpret_cast<const uint2*>(tbase + (size_t) lr * code_row_bytes + (size_t) g * 8);
                r.sc[p] = tbase[(size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g];
            } else {
                const int32_t tok = ids[row_base + lr];
                r.packed[p] = *reinterpret_cast<const uint2*>(a_codes_base + (size_t) tok * code_row_bytes + (size_t) g * 8);
                r.sc[p] = a_scales_base[(size_t) tok * scale_row_bytes + (size_t) g];
            }
        }
    }
}

#if defined(BASALT_HIP_GFX11)
__device__ __forceinline__ void moe_lds_barrier_gfx11() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
#endif

__device__ __forceinline__ void store_act_tile_64(_Float16 (&sa)[64][64], const ActRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const int c0 = (2 * s) ^ (lr & 7);
        const int c1 = (2 * s + 1) ^ (lr & 7);
        _Float16* dst0 = &sa[lr][c0 * 8];
        _Float16* dst1 = &sa[lr][c1 * 8];
#elif defined(BASALT_HIP_GFX11)
        const int c = s ^ (lr & 3);
        _Float16* dst0 = &sa[lr][c * 16];
        _Float16* dst1 = &sa[lr][c * 16 + 8];
#else
        _Float16* dst0 = &sa[lr][s * 16];
        _Float16* dst1 = &sa[lr][s * 16 + 8];
#endif
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.packed[p].x, w1 = r.packed[p].y;
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 4) & 15u),
                e2m1_pair_to_f16x2((w0 >> 8) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 20) & 15u),
                e2m1_pair_to_f16x2((w0 >> 24) & 15u, w0 >> 28)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 4) & 15u),
                e2m1_pair_to_f16x2((w1 >> 8) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 20) & 15u),
                e2m1_pair_to_f16x2((w1 >> 24) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst0) = z;
            *reinterpret_cast<v8f16*>(dst1) = z;
        }
    }
}

__device__ __forceinline__ void load_w_raw_64(
    WRaw& r, const uint8_t* __restrict__ w0_base, int64_t n0, int64_t max_n,
    const uint8_t* __restrict__ w1_base, int64_t n1, int64_t max_n1, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (w1_base != nullptr) {
            if (lr < 32) {
                const int64_t gr = n0 + lr;
                if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
            } else {
                const int64_t gr = n1 + (lr - 32);
                if (gr < max_n1) wb = w1_base + gr * row_bytes + b * 36;
            }
        } else {
            const int64_t gr = n0 + lr;
            if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
        }
        r.valid[p] = (wb != nullptr);
        if (r.valid[p]) {
            r.sc[p] = wb[s];
            const uint8_t* wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<const uint32_t*>(wq);
            r.w1[p] = *reinterpret_cast<const uint32_t*>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_64(_Float16 (&sw)[64][72], const WRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sw[lr][s * 16];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst)     = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst + 8) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}

struct WRaw128 { uint32_t w0[4]; uint32_t w1[4]; uint8_t sc[4]; bool valid[4]; };

__device__ __forceinline__ void load_w_raw_128(
    WRaw128& r, const uint8_t* __restrict__ w0_base, const uint8_t* __restrict__ w1_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (lr < 64) {
            const int64_t gr = n0 + lr;
            if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
        } else {
            const int64_t gr = n0 + (lr - 64);
            if (gr < max_n) wb = w1_base + gr * row_bytes + b * 36;
        }
        r.valid[p] = (wb != nullptr);
        if (r.valid[p]) {
            r.sc[p] = wb[s];
            const uint8_t* wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<const uint32_t*>(wq);
            r.w1[p] = *reinterpret_cast<const uint32_t*>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128(_Float16 (&sw)[128][64], const WRaw128& r, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const int c0 = (2 * s) ^ (lr & 7);
        const int c1 = (2 * s + 1) ^ (lr & 7);
        _Float16* dst0 = &sw[lr][c0 * 8];
        _Float16* dst1 = &sw[lr][c1 * 8];
#elif defined(BASALT_HIP_GFX11)
        const int c = s ^ (lr & 3);
        _Float16* dst0 = &sw[lr][c * 16];
        _Float16* dst1 = &sw[lr][c * 16 + 8];
#else
        _Float16* dst0 = &sw[lr][s * 16];
        _Float16* dst1 = &sw[lr][s * 16 + 8];
#endif
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst0) = z;
            *reinterpret_cast<v8f16*>(dst1) = z;
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
using v2i32_fp8 = int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float ue4m3_to_f32_fp8(uint8_t b) {
    return __builtin_amdgcn_cvt_f32_fp8(uint32_t(b) & 0x7Fu, 0);
}
__device__ __forceinline__ void lds_sync_gfx12() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ uint32_t e2m1_bytes_to_fp8x4(uint32_t bytes_lo4) {
    const uint32_t mag = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, bytes_lo4 & 0x07070707u);
    const uint32_t sgn = (bytes_lo4 & 0x08080808u) << 4;
    return mag | sgn;
}

__device__ __forceinline__ uint2 e2m1_seq8_to_fp8x8(uint32_t w) {
    const uint32_t fe = e2m1_bytes_to_fp8x4(w);
    const uint32_t fo = e2m1_bytes_to_fp8x4(w >> 4);
    const uint32_t lo = __builtin_amdgcn_perm(fo, fe, 0x05010400u);
    const uint32_t hi = __builtin_amdgcn_perm(fo, fe, 0x07030602u);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void store_act_tile_64_fp8(
    uint8_t (&sa)[64][64], float (&sa_sc)[4][64], const ActRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int swz = (lr >> 1) & 7;
        const int c0 = (2 * s) ^ swz;
        const int c1 = (2 * s + 1) ^ swz;
        if (r.valid[p]) {
            sa_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].x);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].y);
        } else {
            sa_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_fp8(
    uint8_t (&sw)[128][64], float (&sw_sc)[4][128], const WRaw128& r, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int swz = (lr >> 1) & 7;
        const int c0 = (2 * s) ^ swz;
        const int c1 = (2 * s + 1) ^ swz;
        if (r.valid[p]) {
            sw_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0),
                e2m1_bytes_to_fp8x4(w1));
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0 >> 4),
                e2m1_bytes_to_fp8x4(w1 >> 4));
        } else {
            sw_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}
#endif

// Native gfx1201 FP16 WMMA v3 fused gate+up+SwiGLU: BM=64, BN_feat=64 (128 w_rows), BK=64, 4 warps (2x2).
// Halves global activation reads and boosts WMMA/LDS-load ratio from 0.80 to 1.33 while fitting 2 WGs/CU (27 KiB LDS).
__global__ __launch_bounds__(128) void batch_gate_up_wmma_kernel(Batch b) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int32_t t0 = b.tile_off[0];
    const int32_t total_tiles = b.tile_off[b.n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(b.tile_off, b.n, gtile);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gtile - b.tile_off[e]) * kTileTokens;
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 64;
    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int64_t nblk = (int64_t) b.n_embd / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* base_as = base_a + tok_scale_off(b.tokens, b.n_embd);

#if defined(__gfx1200__) || defined(__gfx1201__)
    alignas(16) __shared__ uint8_t sa[64][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][64];
    alignas(16) __shared__ float sw_sc[4][128];
#else
    alignas(16) __shared__ _Float16 sa[64][64];
    alignas(16) __shared__ _Float16 sw[128][64];
#endif

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 (32 rows of M)
    const int wn = warp & 1;     // 0..1 (32 features of N)
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_c0  = lane >> 4;
#endif

    v8f32 acc_g[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    v8f32 acc_u[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    // Precompute per-thread activation and weight row base pointers once outside the K-loop.
    const size_t code_row_bytes = (size_t)(b.n_embd >> 1);
    const size_t scale_row_bytes = (size_t)(b.n_embd >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
    const int s_lane = tid & 3;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = (p * 128 + tid) >> 2;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const int32_t tok = b.ids[row_base + lr];
            a_code_p[p]  = base_a  + (size_t) tok * code_row_bytes  + (size_t) s_lane * 8;
            a_scale_p[p] = base_as + (size_t) tok * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }
    const uint8_t* up_base = blob + (int64_t) b.ff * row_bytes;
    const uint8_t* w_base_p[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = (p * 128 + tid) >> 2;
        const int64_t gr = n0 + (lr < 64 ? lr : lr - 64);
        w_base_p[p] = (gr < b.ff) ? ((lr < 64 ? blob : up_base) + gr * row_bytes) : nullptr;
    }

    auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            r.valid[p] = a_valid[p];
            if (a_valid[p]) {
                r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                r.sc[p] = a_scale_p[p][blk * 4];
            }
        }
    };
    auto load_w = [&](WRaw128& r, int64_t blk) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint8_t* wb = w_base_p[p];
            r.valid[p] = (wb != nullptr);
            if (wb != nullptr) {
                wb += blk * 36;
#if defined(BASALT_HIP_GFX11)
                using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
                r.sc[p] = __builtin_nontemporal_load(wb + s_lane);
                const v2u32_a4 w2 = __builtin_nontemporal_load(reinterpret_cast<const v2u32_a4*>(wb + 4 + s_lane * 8));
                r.w0[p] = w2[0];
                r.w1[p] = w2[1];
#else
                r.sc[p] = wb[s_lane];
                const uint2 w2 = *reinterpret_cast<const uint2*>(wb + 4 + s_lane * 8);
                r.w0[p] = w2.x;
                r.w1[p] = w2.y;
#endif
            }
        }
    };

    ActRaw ar; WRaw128 wr;
    if (nblk > 0) {
        load_a(ar, 0);
        load_w(wr, 0);
#if defined(__gfx1200__) || defined(__gfx1201__)
        store_act_tile_64_fp8(sa, sa_sc, ar, tid);
        store_w_tile_128_fp8(sw, sw_sc, wr, tid);
#else
        store_act_tile_64(sa, ar, tid);
        store_w_tile_128(sw, wr, tid);
#endif
        __syncthreads();
    }

    for (int64_t blk = 0; blk < nblk; ++blk) {
        if (blk + 1 < nblk) {
            load_a(ar, blk + 1);
            load_w(wr, blk + 1);
        }
        if (wm == 0 || tile_rows > 32) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int swz = (l_row >> 1) & 7;
            const int d_col = lane & 15;
            const int d_r0  = (lane >> 4) * 8;
            const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = ((ks * 2 + l_c0) ^ swz) * 8;
                const v2i32_fp8 a0  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
                const v2i32_fp8 a1  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
                const v2i32_fp8 bg0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 0  + l_row][col]);
                const v2i32_fp8 bg1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 16 + l_row][col]);
                const v2i32_fp8 bu0 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 0  + l_row][col]);
                const v2i32_fp8 bu1 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 16 + l_row][col]);

                const float wsg0 = sw_sc[ks][wn * 32 + 0  + d_col];
                const float wsg1 = sw_sc[ks][wn * 32 + 16 + d_col];
                const float wsu0 = sw_sc[ks][64 + wn * 32 + 0  + d_col];
                const float wsu1 = sw_sc[ks][64 + wn * 32 + 16 + d_col];
                const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
                const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
                const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
                const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
                const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
                const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

                v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, z8);
                v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[0][0][i] = fmaf(t0[i], as0[i] * wsg0, acc_g[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[1][0][i] = fmaf(t1[i], as1[i] * wsg0, acc_g[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[0][1][i] = fmaf(t0[i], as0[i] * wsg1, acc_g[0][1][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[1][1][i] = fmaf(t1[i], as1[i] * wsg1, acc_g[1][1][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[0][0][i] = fmaf(t0[i], as0[i] * wsu0, acc_u[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[1][0][i] = fmaf(t1[i], as1[i] * wsu0, acc_u[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[0][1][i] = fmaf(t0[i], as0[i] * wsu1, acc_u[0][1][i]);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[1][1][i] = fmaf(t1[i], as1[i] * wsu1, acc_u[1][1][i]);
            }
#elif defined(BASALT_HIP_GFX11)
            const int swz = l_row & 3;
#pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int col = (ks ^ swz) * 16;
                const v16f16 a0 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][col]);
                const v16f16 a1 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][col]);
                v16f16 b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 0  + l_row][col]);
                v16f16 b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 16 + l_row][col]);
                __builtin_amdgcn_s_setprio(1);
                acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_g[0][0]);
                acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_g[1][0]);
                b0 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 0  + l_row][col]);
                acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_g[0][1]);
                acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_g[1][1]);
                b1 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 16 + l_row][col]);
                acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_u[0][0]);
                acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_u[1][0]);
                acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_u[0][1]);
                acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_u[1][1]);
                __builtin_amdgcn_s_setprio(0);
                __builtin_amdgcn_sched_barrier(0);
            }
#else
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v16f16 a0  = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][ks]);
                const v16f16 a1  = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][ks]);
                const v16f16 bg0 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 0  + l_row][ks]);
                const v16f16 bg1 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 16 + l_row][ks]);
                const v16f16 bu0 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 0  + l_row][ks]);
                const v16f16 bu1 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 16 + l_row][ks]);

                acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[0][0]);
                acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg1, acc_g[0][1]);
                acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg0, acc_g[1][0]);
                acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[1][1]);
                acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[0][0]);
                acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu1, acc_u[0][1]);
                acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu0, acc_u[1][0]);
                acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[1][1]);
            }
#endif
        }
        if (blk + 1 < nblk) {
#if defined(BASALT_HIP_GFX11)
            moe_lds_barrier_gfx11();
            store_act_tile_64(sa, ar, tid);
            store_w_tile_128(sw, wr, tid);
            moe_lds_barrier_gfx11();
#else
            __syncthreads();
#if defined(__gfx1200__) || defined(__gfx1201__)
            store_act_tile_64_fp8(sa, sa_sc, ar, tid);
            store_w_tile_128_fp8(sw, sw_sc, wr, tid);
#else
            store_act_tile_64(sa, ar, tid);
            store_w_tile_128(sw, wr, tid);
#endif
            __syncthreads();
#endif
        }
    }

    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int d_r0  = (lane >> 4) * 8;
#else
    const int d_r0  = (lane >> 4);
#endif
    const int64_t o0 = n0 + wn * 32 + d_col;
    const int64_t o1 = n0 + wn * 32 + 16 + d_col;

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
#else
            const int lr = wm * 32 + mi * 16 + d_r0 + 2 * i;
#endif
            if (lr < tile_rows) {
                const int32_t row = row_base + lr;
                const float gscale = b.gsx[b.ids[row]];
                if (o0 < b.ff) {
                    const float h0 = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale, false, 0.0f, 0.0f, 0.0f, tail);
                    b.h_bf16[(int64_t) row * b.ff + o0] = basalt::kernels::bf16_from_f32(h0);
                }
                if (o1 < b.ff) {
                    const float h1 = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale, false, 0.0f, 0.0f, 0.0f, tail);
                    b.h_bf16[(int64_t) row * b.ff + o1] = basalt::kernels::bf16_from_f32(h1);
                }
            }
        }
    }
#endif
}

__device__ __forceinline__ void load_w_raw_128_single(
    WRaw128& r, const uint8_t* __restrict__ w0_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + lr;
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            const uint8_t* wb = w0_base + gr * row_bytes + b * 36;
#if defined(BASALT_HIP_GFX11)
            using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
            r.sc[p] = __builtin_nontemporal_load(wb + s);
            const v2u32_a4 w2 = __builtin_nontemporal_load(reinterpret_cast<const v2u32_a4*>(wb + 4 + s * 8));
            r.w0[p] = w2[0];
            r.w1[p] = w2[1];
#else
            r.sc[p] = wb[s];
            const uint2 w2 = *reinterpret_cast<const uint2*>(wb + 4 + s * 8);
            r.w0[p] = w2.x;
            r.w1[p] = w2.y;
#endif
        }
    }
}

// Native gfx1201 FP16 WMMA v3 down projection: BM=64, BN=128, BK=64, 4 warps (2x2), each warp computes 32x64.
// Halves a4h global reads and dequant work while fitting 2 WGs/CU (27 KiB LDS).
__global__ __launch_bounds__(128) void batch_down_wmma_kernel(Batch b) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int32_t t0 = b.tile_off[0];
    const int32_t total_tiles = b.tile_off[b.n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(b.tile_off, b.n, gtile);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gtile - b.tile_off[e]) * kTileTokens;
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 128;
    const uint8_t* w = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int64_t nblk = (int64_t) b.ff / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4h);

#if defined(__gfx1200__) || defined(__gfx1201__)
    alignas(16) __shared__ uint8_t sa[64][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][64];
    alignas(16) __shared__ float sw_sc[4][128];
#else
    alignas(16) __shared__ _Float16 sa[64][64];
    alignas(16) __shared__ _Float16 sw[128][64];
#endif

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 (32 rows of M)
    const int wn = warp & 1;     // 0..1 (64 cols of N)
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_c0  = lane >> 4;
#endif

    v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0,0,0,0,0,0,0,0};

    ActRaw ar; WRaw128 wr;
    if (nblk > 0) {
        load_act_raw_64(ar, base_a, nullptr, nullptr, row_base, tile_rows, b.ff, 0, tid, true, gtile);
        load_w_raw_128_single(wr, w, n0, b.n_embd, row_bytes, 0, tid);
#if defined(__gfx1200__) || defined(__gfx1201__)
        store_act_tile_64_fp8(sa, sa_sc, ar, tid);
        store_w_tile_128_fp8(sw, sw_sc, wr, tid);
#else
        store_act_tile_64(sa, ar, tid);
        store_w_tile_128(sw, wr, tid);
#endif
        __syncthreads();
    }

    for (int64_t blk = 0; blk < nblk; ++blk) {
        if (blk + 1 < nblk) {
            load_act_raw_64(ar, base_a, nullptr, nullptr, row_base, tile_rows, b.ff, blk + 1, tid, true, gtile);
            load_w_raw_128_single(wr, w, n0, b.n_embd, row_bytes, blk + 1, tid);
        }
        if (wm == 0 || tile_rows > 32) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int swz = (l_row >> 1) & 7;
            const int d_col = lane & 15;
            const int d_r0  = (lane >> 4) * 8;
            const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = ((ks * 2 + l_c0) ^ swz) * 8;
                const v2i32_fp8 a0 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
                const v2i32_fp8 a1 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
                const v2i32_fp8 b0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 0  + l_row][col]);
                const v2i32_fp8 b1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 16 + l_row][col]);
                const v2i32_fp8 b2 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 32 + l_row][col]);
                const v2i32_fp8 b3 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 48 + l_row][col]);

                const float ws0 = sw_sc[ks][wn * 64 + 0  + d_col];
                const float ws1 = sw_sc[ks][wn * 64 + 16 + d_col];
                const float ws2 = sw_sc[ks][wn * 64 + 32 + d_col];
                const float ws3 = sw_sc[ks][wn * 64 + 48 + d_col];
                const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
                const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
                const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
                const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
                const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
                const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

                v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, z8);
                v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][0][i] = fmaf(t0[i], as0[i] * ws0, acc[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][0][i] = fmaf(t1[i], as1[i] * ws0, acc[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][1][i] = fmaf(t0[i], as0[i] * ws1, acc[0][1][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b2, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][1][i] = fmaf(t1[i], as1[i] * ws1, acc[1][1][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b2, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][2][i] = fmaf(t0[i], as0[i] * ws2, acc[0][2][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b3, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][2][i] = fmaf(t1[i], as1[i] * ws2, acc[1][2][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b3, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][3][i] = fmaf(t0[i], as0[i] * ws3, acc[0][3][i]);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][3][i] = fmaf(t1[i], as1[i] * ws3, acc[1][3][i]);
            }
#elif defined(BASALT_HIP_GFX11)
            const int swz = l_row & 3;
#pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int col = (ks ^ swz) * 16;
                const v16f16 a0 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][col]);
                const v16f16 a1 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][col]);
                v16f16 b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 0  + l_row][col]);
                v16f16 b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 16 + l_row][col]);
                __builtin_amdgcn_s_setprio(1);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 32 + l_row][col]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 48 + l_row][col]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][3]);
                __builtin_amdgcn_s_setprio(0);
                __builtin_amdgcn_sched_barrier(0);
            }
#else
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v16f16 a0 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][ks]);
                const v16f16 a1 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][ks]);
                const v16f16 b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 0  + l_row][ks]);
                const v16f16 b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 16 + l_row][ks]);
                const v16f16 b2 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 32 + l_row][ks]);
                const v16f16 b3 = *reinterpret_cast<const v16f16*>(&sw[wn * 64 + 48 + l_row][ks]);

                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
            }
#endif
        }
        if (blk + 1 < nblk) {
#if defined(BASALT_HIP_GFX11)
            moe_lds_barrier_gfx11();
            store_act_tile_64(sa, ar, tid);
            store_w_tile_128(sw, wr, tid);
            moe_lds_barrier_gfx11();
#else
            __syncthreads();
#if defined(__gfx1200__) || defined(__gfx1201__)
            store_act_tile_64_fp8(sa, sa_sc, ar, tid);
            store_w_tile_128_fp8(sw, sw_sc, wr, tid);
#else
            store_act_tile_64(sa, ar, tid);
            store_w_tile_128(sw, wr, tid);
#endif
            __syncthreads();
#endif
        }
    }

    const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int d_r0  = (lane >> 4) * 8;
#else
    const int d_r0  = (lane >> 4);
#endif
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
#else
            const int lr = wm * 32 + mi * 16 + d_r0 + 2 * i;
#endif
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = b.gsh[(int64_t) gtile * kTileTokens + lr];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                if (o < b.n_embd) {
                    const float v = acc[mi][nj][i] * gscale;
                    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
                    else b.dm[(int64_t) row * b.n_embd + o] = v;
                }
            }
        }
    }
#endif
}

struct WRaw64 { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };
#if defined(__gfx1200__) || defined(__gfx1201__)

template <bool FULL_M>
__device__ __forceinline__ void store_act_tile_128_fp8(
    uint8_t (&sa)[128][64], float (&sa_sc)[4][128], const ActRaw& r, int tid) {
    const int lr0 = tid >> 2;
    const int s   = tid & 3;
    const int swz = (lr0 >> 1) & 7;
    const int c0  = (2 * s) ^ swz;
    const int c1  = (2 * s + 1) ^ swz;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        if (FULL_M || r.valid[p]) {
            sa_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].x);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].y);
        } else {
            sa_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

template <bool FULL_N>
__device__ __forceinline__ void store_w_tile_128_256t_fp8(
    uint8_t (&sw)[128][64], float (&sw_sc)[4][128], const WRaw64& r, int tid) {
    const int lr0 = tid >> 2;
    const int s   = tid & 3;
    const int swz = (lr0 >> 1) & 7;
    const int c0  = (2 * s) ^ swz;
    const int c1  = (2 * s + 1) ^ swz;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        if (FULL_N || r.valid[p]) {
            sw_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0),
                e2m1_bytes_to_fp8x4(w1));
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0 >> 4),
                e2m1_bytes_to_fp8x4(w1 >> 4));
        } else {
            sw_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

#endif

// Native gfx12 BM=128, BN_feat=64 (128 w_rows), BK=64 FP8 WMMA fused gate+up+SwiGLU (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU).
// Doubles weight reuse across M, halves per-thread weight loads/VGPRs, eliminates inner-loop pointer checks, and pipelines scale products.
__global__ __launch_bounds__(256, 3) void batch_gate_up_wmma_128_gfx12_kernel(Batch b) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int32_t b0 = b.blk_off[0];
    const int32_t total_blks = b.blk_off[b.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;

    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(b.blk_off, b.n, gblk);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gblk - b.blk_off[e]) * (2 * kTileTokens);
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 64;
    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int64_t nblk = (int64_t) b.n_embd / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* base_as = base_a + tok_scale_off(b.tokens, b.n_embd);

    alignas(16) __shared__ uint8_t sa[128][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][128];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 (32 rows of M each -> 128 total)
    const int wn = warp & 1;     // 0..1 (32 features of N each -> 64 total)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;
    const int s_lane = tid & 3;
    const int lr0 = tid >> 2;    // 0..63

    v8f32 acc_g[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    v8f32 acc_u[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    const size_t code_row_bytes = (size_t)(b.n_embd >> 1);
    const size_t scale_row_bytes = (size_t)(b.n_embd >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const int32_t tok = b.ids[row_base + lr];
            a_code_p[p]  = base_a  + (size_t) tok * code_row_bytes  + (size_t) s_lane * 8;
            a_scale_p[p] = base_as + (size_t) tok * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }

    const int64_t gr = n0 + lr0;
    const bool w_ok = (gr < b.ff);
    const int64_t up_stride = (int64_t) b.ff * row_bytes;
    const uint8_t* w_base = w_ok ? (blob + gr * row_bytes) : nullptr;
    const bool full_m = (tile_rows == 2 * kTileTokens);
    const bool full_n = (n0 + 64 <= b.ff);
    const bool warp_active = (wm * 32 < tile_rows);

    auto compute_k = [&]() {
        if (!warp_active) return;
        const int swz = (l_row >> 1) & 7;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = ((ks * 2 + l_c0) ^ swz) * 8;
            const v2i32_fp8 a0  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
            const v2i32_fp8 a1  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
            const v2i32_fp8 bg0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 0  + l_row][col]);
            const v2i32_fp8 bg1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 16 + l_row][col]);
            const v2i32_fp8 bu0 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 0  + l_row][col]);
            const v2i32_fp8 bu1 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 16 + l_row][col]);

            const float wsg0 = sw_sc[ks][wn * 32 + 0  + d_col];
            const float wsg1 = sw_sc[ks][wn * 32 + 16 + d_col];
            const float wsu0 = sw_sc[ks][64 + wn * 32 + 0  + d_col];
            const float wsu1 = sw_sc[ks][64 + wn * 32 + 16 + d_col];
            const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
            const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
            const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
            const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
            const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
            const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

            float s0[8], s1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsg0;
            v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsg0;
            v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[0][0][i] = fmaf(t0[i], s0[i], acc_g[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsg1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[1][0][i] = fmaf(t1[i], s1[i], acc_g[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsg1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[0][1][i] = fmaf(t0[i], s0[i], acc_g[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsu0;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[1][1][i] = fmaf(t1[i], s1[i], acc_g[1][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsu0;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[0][0][i] = fmaf(t0[i], s0[i], acc_u[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsu1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[1][0][i] = fmaf(t1[i], s1[i], acc_u[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsu1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[0][1][i] = fmaf(t0[i], s0[i], acc_u[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[1][1][i] = fmaf(t1[i], s1[i], acc_u[1][1][i]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    ActRaw ar; WRaw64 wr;
    if (full_m && full_n) {
        auto load_a_full = [&](ActRaw& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            r.packed[0] = *reinterpret_cast<const uint2*>(a_code_p[0] + (size_t) blk * 32);
            r.packed[1] = *reinterpret_cast<const uint2*>(a_code_p[1] + (size_t) blk * 32);
            r.sc[0] = a_scale_p[0][blk * 4];
            r.sc[1] = a_scale_p[1][blk * 4];
        };
        auto load_w_full = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            const uint8_t* wg = w_base + blk * 36;
            const uint8_t* wu = wg + up_stride;
            r.sc[0] = wg[s_lane];
            const uint2 g2 = *reinterpret_cast<const uint2*>(wg + 4 + s_lane * 8);
            r.w0[0] = g2.x; r.w1[0] = g2.y;
            r.sc[1] = wu[s_lane];
            const uint2 u2 = *reinterpret_cast<const uint2*>(wu + 4 + s_lane * 8);
            r.w0[1] = u2.x; r.w1[1] = u2.y;
        };
        if (nblk > 0) {
            load_a_full(ar, 0);
            load_w_full(wr, 0);
            store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
            lds_sync_gfx12();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a_full(ar, blk + 1);
                load_w_full(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                lds_sync_gfx12();
                store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
                lds_sync_gfx12();
            }
        }
    } else {
        auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                r.valid[p] = a_valid[p];
                if (a_valid[p]) {
                    r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                    r.sc[p] = a_scale_p[p][blk * 4];
                }
            }
        };
        auto load_w = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = w_ok; r.valid[1] = w_ok;
            if (w_ok) {
                const uint8_t* wg = w_base + blk * 36;
                const uint8_t* wu = wg + up_stride;
                r.sc[0] = wg[s_lane];
                const uint2 g2 = *reinterpret_cast<const uint2*>(wg + 4 + s_lane * 8);
                r.w0[0] = g2.x; r.w1[0] = g2.y;
                r.sc[1] = wu[s_lane];
                const uint2 u2 = *reinterpret_cast<const uint2*>(wu + 4 + s_lane * 8);
                r.w0[1] = u2.x; r.w1[1] = u2.y;
            }
        };
        if (nblk > 0) {
            load_a(ar, 0);
            load_w(wr, 0);
            store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
            __syncthreads();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a(ar, blk + 1);
                load_w(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
                __syncthreads();
            }
        }
    }

    if (!warp_active) return;
    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const float sg = tail[0], su = tail[1], sd = tail[2];
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
    const int64_t o0 = n0 + wn * 32 + d_col;
    const int64_t o1 = n0 + wn * 32 + 16 + d_col;

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr < tile_rows) {
                const int32_t row = row_base + lr;
                const float gscale = b.gsx[b.ids[row]];
                const float gs_g = gscale * sg;
                const float gs_u = gscale * su;
                if (o0 < b.ff) {
                    const float g = acc_g[mi][0][i] * gs_g;
                    const float u = acc_u[mi][0][i] * gs_u;
                    const float h0 = (g / (1.0f + __expf(-g))) * u * sd;
                    b.h_bf16[(int64_t) row * b.ff + o0] = basalt::kernels::bf16_from_f32(h0);
                }
                if (o1 < b.ff) {
                    const float g = acc_g[mi][1][i] * gs_g;
                    const float u = acc_u[mi][1][i] * gs_u;
                    const float h1 = (g / (1.0f + __expf(-g))) * u * sd;
                    b.h_bf16[(int64_t) row * b.ff + o1] = basalt::kernels::bf16_from_f32(h1);
                }
            }
        }
    }
#endif
}

// Native gfx12 BM=128, BN=128, BK=64 FP8 WMMA down projection (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU).
__global__ __launch_bounds__(256, 3) void batch_down_wmma_128_gfx12_kernel(Batch b) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int32_t b0 = b.blk_off[0];
    const int32_t total_blks = b.blk_off[b.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;

    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(b.blk_off, b.n, gblk);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_blk = gblk - b.blk_off[e];
    const int32_t local_r0 = local_blk * (2 * kTileTokens);
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 128;
    const uint8_t* down_base = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int64_t nblk = (int64_t) b.ff / 64;
    const int32_t gtile0 = b.tile_off[e] + 2 * local_blk;
    const size_t tile_stride = tile_stride_bytes(b.ff);
    const auto* base_a = static_cast<const uint8_t*>(b.a4h);

    alignas(16) __shared__ uint8_t sa[128][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][128];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 (32 rows of M each -> 128 total)
    const int wn = warp & 1;     // 0..1 (64 cols of N each -> 128 total)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;
    const int s_lane = tid & 3;
    const int lr0 = tid >> 2;    // 0..63

    v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0,0,0,0,0,0,0,0};

    const size_t code_row_bytes = (size_t)(b.ff >> 1);
    const size_t scale_row_bytes = (size_t)(b.ff >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const uint8_t* tbase = base_a + (size_t)(gtile0 + p) * tile_stride;
            a_code_p[p]  = tbase + (size_t) lr0 * code_row_bytes + (size_t) s_lane * 8;
            a_scale_p[p] = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr0 * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }

    const int64_t gr0 = n0 + lr0;
    const int64_t gr1 = gr0 + 64;
    const bool w_ok0 = (gr0 < b.n_embd);
    const bool w_ok1 = (gr1 < b.n_embd);
    const int64_t w_stride64 = 64 * row_bytes;
    const uint8_t* w_base0 = w_ok0 ? (down_base + gr0 * row_bytes) : nullptr;
    const bool full_m = (tile_rows == 2 * kTileTokens);
    const bool full_n = (n0 + 128 <= b.n_embd);
    const bool warp_active = (wm * 32 < tile_rows);

    auto compute_k = [&]() {
        if (!warp_active) return;
        const int swz = (l_row >> 1) & 7;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = ((ks * 2 + l_c0) ^ swz) * 8;
            const v2i32_fp8 a0 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
            const v2i32_fp8 a1 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
            const v2i32_fp8 b0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 0  + l_row][col]);
            const v2i32_fp8 b1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 16 + l_row][col]);
            const v2i32_fp8 b2 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 32 + l_row][col]);
            const v2i32_fp8 b3 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 48 + l_row][col]);

            const float ws0 = sw_sc[ks][wn * 64 + 0  + d_col];
            const float ws1 = sw_sc[ks][wn * 64 + 16 + d_col];
            const float ws2 = sw_sc[ks][wn * 64 + 32 + d_col];
            const float ws3 = sw_sc[ks][wn * 64 + 48 + d_col];
            const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
            const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
            const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
            const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
            const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
            const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

            float s0[8], s1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws0;
            v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws0;
            v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][0][i] = fmaf(t0[i], s0[i], acc[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][0][i] = fmaf(t1[i], s1[i], acc[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][1][i] = fmaf(t0[i], s0[i], acc[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws2;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b2, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][1][i] = fmaf(t1[i], s1[i], acc[1][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws2;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b2, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][2][i] = fmaf(t0[i], s0[i], acc[0][2][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws3;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b3, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][2][i] = fmaf(t1[i], s1[i], acc[1][2][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws3;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b3, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][3][i] = fmaf(t0[i], s0[i], acc[0][3][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][3][i] = fmaf(t1[i], s1[i], acc[1][3][i]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    ActRaw ar; WRaw64 wr;
    if (full_m && full_n) {
        auto load_a_full = [&](ActRaw& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            r.packed[0] = *reinterpret_cast<const uint2*>(a_code_p[0] + (size_t) blk * 32);
            r.packed[1] = *reinterpret_cast<const uint2*>(a_code_p[1] + (size_t) blk * 32);
            r.sc[0] = a_scale_p[0][blk * 4];
            r.sc[1] = a_scale_p[1][blk * 4];
        };
        auto load_w_full = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            const uint8_t* w0p = w_base0 + blk * 36;
            const uint8_t* w1p = w0p + w_stride64;
            r.sc[0] = w0p[s_lane];
            const uint2 d0 = *reinterpret_cast<const uint2*>(w0p + 4 + s_lane * 8);
            r.w0[0] = d0.x; r.w1[0] = d0.y;
            r.sc[1] = w1p[s_lane];
            const uint2 d1 = *reinterpret_cast<const uint2*>(w1p + 4 + s_lane * 8);
            r.w0[1] = d1.x; r.w1[1] = d1.y;
        };
        if (nblk > 0) {
            load_a_full(ar, 0);
            load_w_full(wr, 0);
            store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
            lds_sync_gfx12();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a_full(ar, blk + 1);
                load_w_full(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                lds_sync_gfx12();
                store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
                lds_sync_gfx12();
            }
        }
    } else {
        auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                r.valid[p] = a_valid[p];
                if (a_valid[p]) {
                    r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                    r.sc[p] = a_scale_p[p][blk * 4];
                }
            }
        };
        auto load_w = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = w_ok0; r.valid[1] = w_ok1;
            if (w_ok0) {
                const uint8_t* w0p = w_base0 + blk * 36;
                r.sc[0] = w0p[s_lane];
                const uint2 d0 = *reinterpret_cast<const uint2*>(w0p + 4 + s_lane * 8);
                r.w0[0] = d0.x; r.w1[0] = d0.y;
            }
            if (w_ok1) {
                const uint8_t* w1p = down_base + gr1 * row_bytes + blk * 36;
                r.sc[1] = w1p[s_lane];
                const uint2 d1 = *reinterpret_cast<const uint2*>(w1p + 4 + s_lane * 8);
                r.w0[1] = d1.x; r.w1[1] = d1.y;
            }
        };
        if (nblk > 0) {
            load_a(ar, 0);
            load_w(wr, 0);
            store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
            __syncthreads();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a(ar, blk + 1);
                load_w(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
                __syncthreads();
            }
        }
    }

    if (!warp_active) return;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = b.gsh[(int64_t)(gtile0 + (lr >> 6)) * kTileTokens + (lr & 63)];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                if (o < b.n_embd) {
                    const float v = acc[mi][nj][i] * gscale;
                    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
                    else b.dm[(int64_t) row * b.n_embd + o] = v;
                }
            }
        }
    }
#endif
}

// Compact tile-indexed quantization for run_batch (eliminates millions of empty blocks).
__global__ __launch_bounds__(128) void quantize_tiled_batch_bf16_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
    uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols) {
    const int32_t t0 = tile_off[0];
    const int32_t total_tiles = tile_off[n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(tile_off, n, gtile);
    const int32_t r0 = bounds[e], r1 = bounds[e + 1];
    const int32_t rt = (int32_t) blockIdx.x * 4 + warp;   // 4 rows per 128-thread WG, 1 warp per row
    if (rt >= kTileTokens) return;
    const int32_t row = r0 + (gtile - tile_off[e]) * kTileTokens + rt;
    if (row >= r1) return;

    const int64_t ng = cols >> 4;
    const uint16_t* xr = x + (int64_t) row * cols;
    uint8_t* tbase = a4 + (size_t) gtile * tile_stride_bytes(cols);
    uint8_t* codes = tbase + (size_t) rt * (size_t)(cols >> 1);
    uint8_t* scales = tbase + (size_t) kTileTokens * (size_t)(cols >> 1) + (size_t) rt * (size_t)(cols >> 4);

    if (ng <= 32) {
        float vals[16];
        float gmax = 0.0f;
        if (lane < ng) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xr + (int64_t) lane * 16);
            const uint4 p0 = x4[0], p1 = x4[1];
            const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
            }
        }
        const float rmax = warp_max(gmax);
        const float gscale = rmax / (6.0f * 448.0f);
        if (lane == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
        const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
        if (lane < ng) {
            const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
            const float s0 = ue4m3_to_f32(sb0) * gscale;
            const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
            scales[lane] = sb0;
            uint8_t bytes[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                bytes[j] = (uint8_t)((hi << 4) | lo);
            }
            uint2 packed;
            __builtin_memcpy(&packed, bytes, 8);
            *reinterpret_cast<uint2*>(codes + (int64_t) lane * 8) = packed;
        }
        return;
    }

    float rmax = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr + g * 16);
        const uint4 p0 = x4[0], p1 = x4[1];
        const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v0 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
            const float v1 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
            rmax = fmaxf(rmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    rmax = warp_max(rmax);
    const float gscale = rmax / (6.0f * 448.0f);
    if (lane == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    for (int64_t g = lane; g < ng; g += 32) {
        float vals[16];
        float gmax = 0.0f;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr + g * 16);
        const uint4 p0 = x4[0], p1 = x4[1];
        const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
            vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
            gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
        scales[g] = sb0;
        uint8_t bytes[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            bytes[j] = (uint8_t)((hi << 4) | lo);
        }
        uint2 packed;
        __builtin_memcpy(&packed, bytes, 8);
        *reinterpret_cast<uint2*>(codes + g * 8) = packed;
    }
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

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    const int64_t max_tiles = (rows + kTileTokens - 1) / kTileTokens + experts;
    return (size_t) max_tiles * tile_stride_bytes(cols);
}
size_t scale_count(int64_t rows, int experts) {
    const int64_t max_tiles = (rows + kTileTokens - 1) / kTileTokens + experts;
    return (size_t) max_tiles * (size_t) kTileTokens;
}
void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, (unsigned)(n + 1), 0, (cudaStream_t) stream>>>(bounds, n, out);
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    plan_blocks_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate);
}
size_t token_bytes(int64_t tokens, int64_t cols) {
    return tok_scale_off(tokens, cols) + (size_t) tokens * (size_t)(cols / 16);
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool two) {
    if (tokens <= 0) return;
    quantize_tokens_kernel<0><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, tokens, cols, ld, static_cast<uint8_t*>(a4), gs, two);
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    quantize_tokens_kernel<1><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, tokens, cols, ld, static_cast<uint8_t*>(a4), gs, false);
}
template <int InKind, bool Two>
__global__ __launch_bounds__(128) void quantize_tiled_compact_kernel(
    const void* __restrict__ x, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
    uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols, int64_t ld) {
    const int32_t r0_all = bounds[0];
    const int32_t total_rows = bounds[n] - r0_all;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t ng = cols >> 4;
    const int64_t eff_cols = Two ? (2 * cols) : cols;
    const size_t t_stride = tile_stride_bytes(eff_cols);
    const size_t code_rb  = (size_t)(eff_cols >> 1);
    const size_t scale_rb = (size_t)(eff_cols >> 4);
    __shared__ float sm[4];

    for (int32_t r_idx = (int32_t) blockIdx.x; r_idx < total_rows; r_idx += (int32_t) gridDim.x) {
        const int32_t row = r0_all + r_idx;
        const int e = find_expert_for_tile(bounds, n, row);
        const int32_t local_r = row - bounds[e];
        const int32_t gtile = tile_off[e] + (local_r >> 6);
        const int32_t rt = local_r & 63;
        const int32_t src_r = ids ? ids[row] : row;

        uint8_t* tbase  = a4 + (size_t) gtile * t_stride;
        uint8_t* codes  = tbase + (size_t) rt * code_rb;
        uint8_t* scales = tbase + (size_t) kTileTokens * code_rb + (size_t) rt * scale_rb;

        if (ng <= 128) {
            float vals[16];
            float gmax = 0.0f;
            if (tid < ng) {
                const int64_t base_c = (int64_t) src_r * ld + (int64_t) tid * 16;
                if constexpr (InKind == 0) {
                    const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 p = xf[k];
                        vals[4 * k + 0] = p.x; vals[4 * k + 1] = p.y;
                        vals[4 * k + 2] = p.z; vals[4 * k + 3] = p.w;
                        gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                    }
                } else {
                    const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                    const uint4 p0 = x4[0], p1 = x4[1];
                    const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if constexpr (InKind == 1) {
                            vals[2 * k + 0] = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                        } else {
                            vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                        }
                        gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
                    }
                }
            }
            float rmax = warp_max(gmax);
            if (lane == 0) sm[warp] = rmax;
            __syncthreads();
            if (warp == 0) {
                rmax = (lane < 4) ? sm[lane] : 0.0f;
                rmax = warp_max(rmax);
                if (lane == 0) sm[0] = rmax;
            }
            __syncthreads();
            const float gscale = sm[0] / (6.0f * 448.0f);
            if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
            const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
            if (tid < ng) {
                const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
                const float s0 = ue4m3_to_f32(sb0) * gscale;
                const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
                const int64_t g0 = Two ? (2 * (int64_t) tid) : (int64_t) tid;
                scales[g0] = sb0;
                uint8_t b0[8];
                float rem[16];
                float rmax2 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                    const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                    b0[j] = (uint8_t)((hi << 4) | lo);
                    if constexpr (Two) {
                        rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                        rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                        rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
                    }
                }
                uint2 pk0;
                __builtin_memcpy(&pk0, b0, 8);
                *reinterpret_cast<uint2*>(codes + g0 * 8) = pk0;
                if constexpr (Two) {
                    const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
                    const float s1 = ue4m3_to_f32(sb1) * gscale;
                    const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
                    scales[g0 + 1] = sb1;
                    uint8_t b1[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                        const uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                        b1[j] = (uint8_t)((hi << 4) | lo);
                    }
                    uint2 pk1;
                    __builtin_memcpy(&pk1, b1, 8);
                    *reinterpret_cast<uint2*>(codes + (g0 + 1) * 8) = pk1;
                }
            }
            __syncthreads();
            continue;
        }

        float rmax = 0.0f;
        for (int64_t g = tid; g < ng; g += 128) {
            const int64_t base_c = (int64_t) src_r * ld + g * 16;
            if constexpr (InKind == 0) {
                const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 p = xf[k];
                    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                }
            } else {
                const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                const uint4 p0 = x4[0], p1 = x4[1];
                const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v0, v1;
                    if constexpr (InKind == 1) {
                        v0 = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        v0 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                    }
                    rmax = fmaxf(rmax, fmaxf(fabsf(v0), fabsf(v1)));
                }
            }
        }
        rmax = warp_max(rmax);
        if (lane == 0) sm[warp] = rmax;
        __syncthreads();
        if (warp == 0) {
            rmax = (lane < 4) ? sm[lane] : 0.0f;
            rmax = warp_max(rmax);
            if (lane == 0) sm[0] = rmax;
        }
        __syncthreads();
        const float gscale = sm[0] / (6.0f * 448.0f);
        if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
        const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

        for (int64_t g = tid; g < ng; g += 128) {
            float vals[16];
            float gmax = 0.0f;
            const int64_t base_c = (int64_t) src_r * ld + g * 16;
            if constexpr (InKind == 0) {
                const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 p = xf[k];
                    vals[4 * k + 0] = p.x; vals[4 * k + 1] = p.y;
                    vals[4 * k + 2] = p.z; vals[4 * k + 3] = p.w;
                    gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                }
            } else {
                const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                const uint4 p0 = x4[0], p1 = x4[1];
                const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if constexpr (InKind == 1) {
                        vals[2 * k + 0] = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                    }
                    gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
                }
            }
            const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
            const float s0 = ue4m3_to_f32(sb0) * gscale;
            const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
            const int64_t g0 = Two ? (2 * g) : g;
            scales[g0] = sb0;
            uint8_t b0[8];
            float rem[16];
            float rmax2 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                b0[j] = (uint8_t)((hi << 4) | lo);
                if constexpr (Two) {
                    rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                    rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                    rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
                }
            }
            uint2 pk0;
            __builtin_memcpy(&pk0, b0, 8);
            *reinterpret_cast<uint2*>(codes + g0 * 8) = pk0;
            if constexpr (Two) {
                const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
                const float s1 = ue4m3_to_f32(sb1) * gscale;
                const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
                scales[g0 + 1] = sb1;
                uint8_t b1[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                    const uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                    b1[j] = (uint8_t)((hi << 4) | lo);
                }
                uint2 pk1;
                __builtin_memcpy(&pk1, b1, 8);
                *reinterpret_cast<uint2*>(codes + (g0 + 1) * 8) = pk1;
            }
        }
        __syncthreads();
    }
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0 || n <= 0) return;
    const unsigned grid = (unsigned) rows;
    if (two) {
        quantize_tiled_compact_kernel<0, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
            x, ids, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
    } else {
        quantize_tiled_compact_kernel<0, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
            x, ids, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
    }
}
void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    const unsigned grid = (unsigned) rows;
    quantize_tiled_compact_kernel<1, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
        x, nullptr, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
}

template <bool Two>
struct ActRaw256 {
    uint2 packed0;
    uint8_t sc0;
    bool valid;
};
template <>
struct ActRaw256<true> {
    uint2 packed0;
    uint2 packed1;
    uint8_t sc0;
    uint8_t sc1;
    bool valid;
};

template <bool Two>
__device__ __forceinline__ void load_act_raw_256(
    ActRaw256<Two>& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile) {
    const int64_t eff_cols = Two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const int lr = tid >> 2;
    const int s  = tid & 3;
    r.valid = (lr < tile_rows);
    if (r.valid) {
        const int64_t g  = b * 4 + s;
        const int64_t g0 = Two ? (2 * g) : g;
        const uint8_t* c_ptr;
        const uint8_t* s_ptr;
        if (tiled_src) {
            const uint8_t* tbase = a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols);
            c_ptr = tbase + (size_t) lr * code_row_bytes + (size_t) g0 * 8;
            s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g0;
        } else {
            const int32_t tok = ids[row_base + lr];
            c_ptr = a_codes_base + (size_t) tok * code_row_bytes + (size_t) g0 * 8;
            s_ptr = a_scales_base + (size_t) tok * scale_row_bytes + (size_t) g0;
        }
        r.packed0 = *reinterpret_cast<const uint2*>(c_ptr);
        r.sc0     = s_ptr[0];
        if constexpr (Two) {
            r.packed1 = *reinterpret_cast<const uint2*>(c_ptr + 8);
            r.sc1     = s_ptr[1];
        }
    }
}

__device__ __forceinline__ void dequant_e2m1_16(uint2 pk, uint8_t sb, v8f16& out0, v8f16& out1) {
    const _Float16 sc = ue4m3_to_f16(sb);
    const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
    const uint32_t w0 = pk.x, w1 = pk.y;
    uint32_t u0[4] = {
        e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 4) & 15u),
        e2m1_pair_to_f16x2((w0 >> 8) & 15u, (w0 >> 12) & 15u),
        e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 20) & 15u),
        e2m1_pair_to_f16x2((w0 >> 24) & 15u, w0 >> 28)
    };
    uint32_t u1[4] = {
        e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 4) & 15u),
        e2m1_pair_to_f16x2((w1 >> 8) & 15u, (w1 >> 12) & 15u),
        e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 20) & 15u),
        e2m1_pair_to_f16x2((w1 >> 24) & 15u, w1 >> 28)
    };
    v8f16 q0, q1;
    __builtin_memcpy(&q0, u0, 16);
    __builtin_memcpy(&q1, u1, 16);
    out0 = q0 * vsc;
    out1 = q1 * vsc;
}

template <bool Two>
__device__ __forceinline__ void store_act_tile_256(_Float16 (&sa)[64][72], const ActRaw256<Two>& r, int tid) {
    const int lr = tid >> 2;
    const int s  = tid & 3;
    _Float16* dst = &sa[lr][s * 16];
    if (r.valid) {
        v8f16 q0, q1;
        dequant_e2m1_16(r.packed0, r.sc0, q0, q1);
        if constexpr (Two) {
            v8f16 r0, r1;
            dequant_e2m1_16(r.packed1, r.sc1, r0, r1);
            q0 = q0 + r0;
            q1 = q1 + r1;
        }
        *reinterpret_cast<v8f16*>(dst)     = q0;
        *reinterpret_cast<v8f16*>(dst + 8) = q1;
    } else {
        const v8f16 z = {0,0,0,0,0,0,0,0};
        *reinterpret_cast<v8f16*>(dst)     = z;
        *reinterpret_cast<v8f16*>(dst + 8) = z;
    }
}

__device__ __forceinline__ void load_w_raw_128_256(
    WRaw& r, const uint8_t* __restrict__ w0_base, int64_t n0, int64_t max_n,
    const uint8_t* __restrict__ w1_base, int64_t n1, int64_t max_n1, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (w1_base != nullptr) {
            if (lr < 64) {
                const int64_t gr = n0 + lr;
                if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
            } else {
                const int64_t gr = n1 + (lr - 64);
                if (gr < max_n1) wb = w1_base + gr * row_bytes + b * 36;
            }
        } else {
            const int64_t gr = n0 + lr;
            if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
        }
        r.valid[p] = (wb != nullptr);
        if (r.valid[p]) {
            r.sc[p] = wb[s];
            const uint8_t* wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<const uint32_t*>(wq);
            r.w1[p] = *reinterpret_cast<const uint32_t*>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_256(_Float16 (&sw)[128][72], const WRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sw[lr][s * 16];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst)     = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst + 8) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}

// 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=64, BN=64(swiglu)/128(down), BK=64, 2x A-reuse, zero scratch spill on gfx11.
template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nblk = p.w_cols / 64;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));

    alignas(16) __shared__ _Float16 sa[64][72];
    alignas(16) __shared__ _Float16 sw[128][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk  = (lane >> 4) * 8;
#endif

    const int32_t total_work = (p.tile_off != nullptr)
        ? (p.tile_off[p.n] - p.tile_off[0])
        : ((p.blk_off[p.n] - p.blk_off[0]) * 2);

    for (int32_t work_id = (int32_t) blockIdx.y; work_id < total_work; work_id += (int32_t) gridDim.y) {
        int e = 0;
        int32_t local_r0 = 0;
        int32_t gtile = 0;
        if (p.tile_off != nullptr) {
            gtile = p.tile_off[0] + work_id;
            e = find_expert_for_tile(p.tile_off, p.n, gtile);
            local_r0 = (gtile - p.tile_off[e]) * kTileTokens;
        } else {
            const int32_t blk_id = work_id >> 1;
            const int32_t half   = work_id & 1;
            const int32_t gblk = p.blk_off[0] + blk_id;
            e = find_expert_for_tile(p.blk_off, p.n, gblk);
            local_r0 = ((gblk - p.blk_off[e]) * 2 + half) * kTileTokens;
        }
        const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
        const int32_t row_base = r0 + local_r0;
        const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
        if (tile_rows <= 0) continue;

        const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                            : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
        const uint8_t* w = blob + p.w_off;

        ActRaw256<Two> ar; WRaw wr;
        if (nblk > 0) {
            load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, 0, tid, tiled_src, gtile);
            if constexpr (Swiglu)
                load_w_raw_128_256(wr, w, n0, out_cols, w + out_cols * row_bytes, n0, out_cols, row_bytes, 0, tid);
            else
                load_w_raw_128_256(wr, w, n0, out_cols, nullptr, 0, 0, row_bytes, 0, tid);
            store_act_tile_256<Two>(sa, ar, tid);
            store_w_tile_128_256(sw, wr, tid);
            __syncthreads();
        }

        if constexpr (Swiglu) {
            const int wm = warp >> 1;   // 0..3 (16 M rows each)
            const int wn = warp & 1;    // 0..1 (32 N features each)
            v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
            v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
            for (int64_t blk = 0; blk < nblk; ++blk) {
                if (blk + 1 < nblk) {
                    load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile);
                    load_w_raw_128_256(wr, w, n0, out_cols, w + out_cols * row_bytes, n0, out_cols, row_bytes, blk + 1, tid);
                }
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
#else
#pragma unroll 1
#endif
                for (int ks = 0; ks < 64; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const v8f16 a0  = *reinterpret_cast<const v8f16*>(&sa[wm * 16 + l_row][ks + l_hk]);
                    const v8f16 bg0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 bg1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    const v8f16 bu0 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 bu1 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 16 + l_row][ks + l_hk]);
                    acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g0);
                    acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g1);
                    acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u0);
                    acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u1);
#else
                    const v16f16 a0  = *reinterpret_cast<const v16f16*>(&sa[wm * 16 + l_row][ks]);
                    const v16f16 bg0 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 0  + l_row][ks]);
                    const v16f16 bg1 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 16 + l_row][ks]);
                    acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g0);
                    acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg1, acc_g1);
                    const v16f16 bu0 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 0  + l_row][ks]);
                    const v16f16 bu1 = *reinterpret_cast<const v16f16*>(&sw[64 + wn * 32 + 16 + l_row][ks]);
                    acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u0);
                    acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu1, acc_u1);
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                if (blk + 1 < nblk) {
                    __syncthreads();
                    store_act_tile_256<Two>(sa, ar, tid);
                    store_w_tile_128_256(sw, wr, tid);
                    __syncthreads();
                }
            }
            const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
            const int64_t o0 = n0 + wn * 32 + l_row;
            const int64_t o1 = n0 + wn * 32 + 16 + l_row;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int lr = wm * 16 + (lane >> 4) * 8 + i;
#else
                const int lr = wm * 16 + (lane >> 4) + 2 * i;
#endif
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                if (o0 < out_cols) {
                    const float v0 = eval_act(acc_g0[i] * gscale, acc_u0[i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(v0);
                    else p.dst[dst_row * p.ld_dst + o0] = v0;
                }
                if (o1 < out_cols) {
                    const float v1 = eval_act(acc_g1[i] * gscale, acc_u1[i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(v1);
                    else p.dst[dst_row * p.ld_dst + o1] = v1;
                }
            }
        } else {
            const int wm = warp >> 2;   // 0..1 (32 M rows each)
            const int wn = warp & 3;    // 0..3 (32 N cols each)
            v8f32 acc[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
            for (int64_t blk = 0; blk < nblk; ++blk) {
                if (blk + 1 < nblk) {
                    load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile);
                    load_w_raw_128_256(wr, w, n0, out_cols, nullptr, 0, 0, row_bytes, blk + 1, tid);
                }
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
#else
#pragma unroll 1
#endif
                for (int ks = 0; ks < 64; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v8f16 b0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 b1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][0]);
                    acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[0][1]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[1][1]);
#else
                    const v16f16 b0 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 0  + l_row][ks]);
                    const v16f16 b1 = *reinterpret_cast<const v16f16*>(&sw[wn * 32 + 16 + l_row][ks]);
                    const v16f16 a0 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 0  + l_row][ks]);
                    acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                    acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                    const v16f16 a1 = *reinterpret_cast<const v16f16*>(&sa[wm * 32 + 16 + l_row][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                if (blk + 1 < nblk) {
                    __syncthreads();
                    store_act_tile_256<Two>(sa, ar, tid);
                    store_w_tile_128_256(sw, wr, tid);
                    __syncthreads();
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int lr = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                    const int lr = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        const int64_t o = n0 + wn * 32 + nj * 16 + l_row;
                        if (o < out_cols) {
                            const float v = acc[mi][nj][i] * gscale;
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=128, BN=128 (64 gate+64 up or 128 down), BK=32, 4x2 warps,
// hoisted row pointers, 2x weight reuse via blk_off, 20 KiB LDS (sa[128][40] + sw[128][40]) -> 3 WGs/CU on gfx11.
struct WRaw1 {
    uint32_t w0, w1;
    uint8_t sc;
    bool valid;
};

__device__ __forceinline__ void dequant_w_e2m1_16(uint32_t w0, uint32_t w1, uint8_t sb, v8f16& out0, v8f16& out1) {
    const _Float16 sc = ue4m3_to_f16(sb);
    const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
    uint32_t u0[4] = {
        e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
        e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
        e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
        e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
    };
    uint32_t u1[4] = {
        e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
        e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
        e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
        e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
    };
    v8f16 q0, q1;
    __builtin_memcpy(&q0, u0, 16);
    __builtin_memcpy(&q1, u1, 16);
    out0 = q0 * vsc;
    out1 = q1 * vsc;
}

template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_128_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const int64_t nblk = p.w_cols / 64;   // number of BK=64 blocks
    const int64_t row_bytes = nblk * 36;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const size_t t_stride = tile_stride_bytes(eff_cols);
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const size_t base_as_off = tiled_src ? 0u : tok_scale_off(p.tokens, eff_cols);

    // Exact 32 KiB XOR-swizzled LDS (2 WG/CU, 0 bank conflicts).
#if defined(BASALT_HIP_GFX103)
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    __shared__ __align__(16) uint32_t sa_t[32][128];
    __shared__ __align__(16) uint32_t sw_t[32][128];
#else
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];
#endif

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#if !defined(BASALT_HIP_GFX103)
    const int l_row = lane & 15;
#endif
    const int l_row0 = tid >> 2;          // 0..63 (4 consecutive threads/row = 32B/64B coalesced)
    const int l_row1 = l_row0 + 64;       // 64..127
    const int l_sub  = tid & 3;           // 0..3 (16-elem scale group within BK=64)

#if defined(__gfx1200__) || defined(__gfx1201__)
    auto load_frag = [lane](const uint4* row_u4, int ks, int row_id) -> v8f16 {
        const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ (row_id & 7)];
        v8f16 f;
        __builtin_memcpy(&f, &v, 16);
        return f;
    };
#elif !defined(BASALT_HIP_GFX103)
    auto load_frag = [](const uint4* row_u4, int ks, int row_id) -> v16f16 {
        const int swz = row_id & 7;
        uint4 v[2];
        v[0] = row_u4[(ks * 2) ^ swz];
        v[1] = row_u4[(ks * 2 + 1) ^ swz];
        v16f16 f;
        __builtin_memcpy(&f, v, 32);
        return f;
    };
#endif

    const int32_t total_blks = p.blk_off[p.n] - p.blk_off[0];
    for (int32_t blk_id = (int32_t) blockIdx.y; blk_id < total_blks; blk_id += (int32_t) gridDim.y) {
        const int32_t gblk = p.blk_off[0] + blk_id;
        const int e = find_expert_for_tile(p.blk_off, p.n, gblk);
        const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
        const int32_t local_blk = gblk - p.blk_off[e];
        const int32_t row_base = r0 + local_blk * (2 * kTileTokens);
        const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
        if (tile_rows <= 0) continue;

        const int32_t gtile0 = tiled_src ? (p.tile_off[e] + local_blk * 2) : 0;
        const int32_t gtile1 = gtile0 + 1;

#if defined(__HIPCC__)
        using GPtr8 = const __attribute__((address_space(1))) uint8_t*;
        using GPtr32 = const __attribute__((address_space(1))) uint32_t*;
        const GPtr8 blob = (GPtr8)(uintptr_t)(
            p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                    : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]));
        const GPtr8 w = blob + p.w_off;
#else
        using GPtr8 = const uint8_t*;
        using GPtr32 = const uint32_t*;
        const GPtr8 blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                         : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
        const GPtr8 w = blob + p.w_off;
#endif

        const bool av0 = (l_row0 < tile_rows);
        const bool av1 = (l_row1 < tile_rows);
        const int32_t tok0 = (!tiled_src && av0) ? p.ids[row_base + l_row0] : 0;
        const int32_t tok1 = (!tiled_src && av1) ? p.ids[row_base + l_row1] : 0;

        const bool wv0 = (n0 + l_row0 < out_cols);
        const bool wv1 = Swiglu ? wv0 : (n0 + l_row1 < out_cols);
        const size_t w_row1_delta = (size_t)(Swiglu ? out_cols : 64) * (size_t) row_bytes;
        const GPtr8 w_base0 = w + (size_t)(n0 + l_row0) * (size_t) row_bytes;
        const size_t a_sub_c = Two ? (size_t)(l_sub * 16) : (size_t)(l_sub * 8);
        const size_t a_sub_s = Two ? (size_t)(l_sub * 2)  : (size_t) l_sub;
        // Hoist integer byte offsets off base_a (no nullable generic pointers -> global_load, 0 flat_load).
        const size_t tile_scale_off = (size_t) kTileTokens * code_row_bytes + (size_t) l_row0 * scale_row_bytes;
        const size_t a0_c_base = (tiled_src
            ? ((size_t) gtile0 * t_stride + (size_t) l_row0 * code_row_bytes)
            : ((size_t) tok0 * code_row_bytes)) + a_sub_c;
        const size_t a0_s_base = (tiled_src
            ? ((size_t) gtile0 * t_stride + tile_scale_off)
            : (base_as_off + (size_t) tok0 * scale_row_bytes)) + a_sub_s;
        const size_t a1_c_base = (tiled_src
            ? ((size_t) gtile1 * t_stride + (size_t) l_row0 * code_row_bytes)
            : ((size_t) tok1 * code_row_bytes)) + a_sub_c;
        const size_t a1_s_base = (tiled_src
            ? ((size_t) gtile1 * t_stride + tile_scale_off)
            : (base_as_off + (size_t) tok1 * scale_row_bytes)) + a_sub_s;

        struct ActRawMin {
            uint2 packed0;
            uint2 packed1;
            uint8_t sc0;
            uint8_t sc1;
        };
        struct WRawMin {
            uint32_t w0, w1;
            uint8_t sc;
        };

        auto load_a1 = [&](ActRawMin& ar, bool valid, int half, int32_t /*tok*/, uint32_t blk) {
            if (!valid) return;
            const size_t cp_off = (half ? a1_c_base : a0_c_base) + (size_t) blk * (Two ? 64u : 32u);
            const size_t sp_off = (half ? a1_s_base : a0_s_base) + (size_t) blk * (Two ? 8u : 4u);
            ar.packed0 = *reinterpret_cast<const uint2*>(base_a + cp_off);
            ar.sc0     = base_a[sp_off];
            if constexpr (Two) {
                ar.packed1 = *reinterpret_cast<const uint2*>(base_a + cp_off + 8);
                ar.sc1     = base_a[sp_off + 1];
            }
        };
        auto load_w1 = [&](WRawMin& wr, bool valid, int half, uint32_t blk) {
            if (!valid) return;
            const GPtr8 wb = (half ? (w_base0 + w_row1_delta) : w_base0) + (size_t) blk * 36u;
            wr.sc = wb[l_sub];
            const GPtr8 wq = wb + 4 + l_sub * 8;
            wr.w0 = *reinterpret_cast<GPtr32>(wq);
            wr.w1 = *reinterpret_cast<GPtr32>(wq + 4);
        };
#if defined(BASALT_HIP_GFX103)
        auto store_a_row = [l_sub](const ActRawMin& ar, bool valid, uint32_t (&s)[32][128], int row_id) {
            const int col = row_id ^ (l_sub << 3);
            const int base_k = l_sub * 8;
            if (valid) {
                v8f16 q0, q1;
                dequant_e2m1_16(ar.packed0, ar.sc0, q0, q1);
                if constexpr (Two) {
                    v8f16 r0, r1;
                    dequant_e2m1_16(ar.packed1, ar.sc1, r0, r1);
                    q0 = q0 + r0;
                    q1 = q1 + r1;
                }
                uint32_t u[8];
                __builtin_memcpy(&u[0], &q0, 16);
                __builtin_memcpy(&u[4], &q1, 16);
#pragma unroll
                for (int p = 0; p < 8; ++p) s[base_k + p][col] = u[p];
            } else {
#pragma unroll
                for (int p = 0; p < 8; ++p) s[base_k + p][col] = 0u;
            }
        };
        auto store_w_row = [l_sub](const WRawMin& wr, bool valid, uint32_t (&s)[32][128], int row_id) {
            const int col = row_id ^ (l_sub << 3);
            const int base_k = l_sub * 8;
            if (valid) {
                v8f16 q0, q1;
                dequant_w_e2m1_16(wr.w0, wr.w1, wr.sc, q0, q1);
                uint32_t u[8];
                __builtin_memcpy(&u[0], &q0, 16);
                __builtin_memcpy(&u[4], &q1, 16);
#pragma unroll
                for (int p = 0; p < 8; ++p) s[base_k + p][col] = u[p];
            } else {
#pragma unroll
                for (int p = 0; p < 8; ++p) s[base_k + p][col] = 0u;
            }
        };

        const uint32_t nblk_u = (uint32_t) nblk;
        ActRawMin ar0, ar1;
        WRawMin wr0, wr1;
        if (nblk_u > 0u) {
            load_a1(ar0, av0, 0, tok0, 0u);
            load_a1(ar1, av1, 1, tok1, 0u);
            load_w1(wr0, wv0, 0, 0u);
            load_w1(wr1, wv1, 1, 0u);
            store_a_row(ar0, av0, sa_t, l_row0);
            store_a_row(ar1, av1, sa_t, l_row1);
            store_w_row(wr0, wv0, sw_t, l_row0);
            store_w_row(wr1, wv1, sw_t, l_row1);
            __syncthreads();
        }

        const int wm = warp >> 1;
        const int wn = warp & 1;
        const int tm = lane >> 3;
        const int tn = lane & 7;
        const int m_base0 = wm * 32 + tm * 4;
        const int m_base1 = m_base0 + 16;

        if constexpr (Swiglu) {
            const int ng_base = wn * 32 + tn * 4;
            const int nu_base = 64 + ng_base;
            float acc_g[8][4];
            float acc_u[8][4];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc_g[i][j] = 0.0f; acc_u[i][j] = 0.0f; }
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
#pragma unroll 1
                    for (int kp = 0; kp < 32; ++kp) {
                        const int swz = (kp >> 3) << 3;
                        const uint4 au0 = *reinterpret_cast<const uint4*>(&sa_t[kp][m_base0 ^ swz]);
                        const uint4 au1 = *reinterpret_cast<const uint4*>(&sa_t[kp][m_base1 ^ swz]);
                        const uint4 bg_u = *reinterpret_cast<const uint4*>(&sw_t[kp][ng_base ^ swz]);
                        const uint4 bu_u = *reinterpret_cast<const uint4*>(&sw_t[kp][nu_base ^ swz]);
                        v2f16 va[8], vbg[4], vbu[4];
                        __builtin_memcpy(&va[0], &au0, 16);
                        __builtin_memcpy(&va[4], &au1, 16);
                        __builtin_memcpy(&vbg[0], &bg_u, 16);
                        __builtin_memcpy(&vbu[0], &bu_u, 16);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                acc_g[i][j] = __builtin_amdgcn_fdot2(va[i], vbg[j], acc_g[i][j], false);
                                acc_u[i][j] = __builtin_amdgcn_fdot2(va[i], vbu[j], acc_u[i][j], false);
                            }
                        }
                    }
                }
                if (blk + 1u < nblk_u) {
                    __syncthreads();
                    store_a_row(ar0, av0, sa_t, l_row0);
                    store_a_row(ar1, av1, sa_t, l_row1);
                    store_w_row(wr0, wv0, sw_t, l_row0);
                    store_w_row(wr1, wv1, sw_t, l_row1);
                    __syncthreads();
                }
            }
            const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
            const int64_t o0 = n0 + ng_base;
            const bool vec_ok = ((p.ld_dst & 3) == 0) && (o0 + 3 < out_cols) &&
                (p.dst_f16 ? ((reinterpret_cast<uintptr_t>(p.dst_f16) & 7u) == 0u)
                           : ((reinterpret_cast<uintptr_t>(p.dst) & 15u) == 0u));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = (i < 4) ? (m_base0 + i) : (m_base1 + (i - 4));
                if (lr_out >= tile_rows) continue;
                const int32_t row = row_base + lr_out;
                const float gscale = tiled_src
                    ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                    : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] = (o0 + j < out_cols)
                        ? eval_act(acc_g[i][j] * gscale, acc_u[i][j] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail)
                        : 0.0f;
                }
                if (vec_ok) {
                    if (p.dst_f16) {
                        const uint32_t h01 = uint32_t(basalt::kernels::f16_from_f32(v[0])) | (uint32_t(basalt::kernels::f16_from_f32(v[1])) << 16);
                        const uint32_t h23 = uint32_t(basalt::kernels::f16_from_f32(v[2])) | (uint32_t(basalt::kernels::f16_from_f32(v[3])) << 16);
                        *reinterpret_cast<uint2*>(p.dst_f16 + dst_row * p.ld_dst + o0) = make_uint2(h01, h23);
                    } else {
                        *reinterpret_cast<float4*>(p.dst + dst_row * p.ld_dst + o0) = make_float4(v[0], v[1], v[2], v[3]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t o = o0 + j;
                        if (o < out_cols) {
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v[j]);
                            else p.dst[dst_row * p.ld_dst + o] = v[j];
                        }
                    }
                }
            }
        } else {
            const int n_base0 = wn * 64 + tn * 4;
            const int n_base1 = n_base0 + 32;
            float acc[8][8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
#pragma unroll 1
                    for (int kp = 0; kp < 32; ++kp) {
                        const int swz = (kp >> 3) << 3;
                        const uint4 au0 = *reinterpret_cast<const uint4*>(&sa_t[kp][m_base0 ^ swz]);
                        const uint4 au1 = *reinterpret_cast<const uint4*>(&sa_t[kp][m_base1 ^ swz]);
                        const uint4 bu0 = *reinterpret_cast<const uint4*>(&sw_t[kp][n_base0 ^ swz]);
                        const uint4 bu1 = *reinterpret_cast<const uint4*>(&sw_t[kp][n_base1 ^ swz]);
                        v2f16 va[8], vb[8];
                        __builtin_memcpy(&va[0], &au0, 16);
                        __builtin_memcpy(&va[4], &au1, 16);
                        __builtin_memcpy(&vb[0], &bu0, 16);
                        __builtin_memcpy(&vb[4], &bu1, 16);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                acc[i][j] = __builtin_amdgcn_fdot2(va[i], vb[j], acc[i][j], false);
                            }
                        }
                    }
                }
                if (blk + 1u < nblk_u) {
                    __syncthreads();
                    store_a_row(ar0, av0, sa_t, l_row0);
                    store_a_row(ar1, av1, sa_t, l_row1);
                    store_w_row(wr0, wv0, sw_t, l_row0);
                    store_w_row(wr1, wv1, sw_t, l_row1);
                    __syncthreads();
                }
            }
            const int64_t o0 = n0 + n_base0;
            const int64_t o1 = n0 + n_base1;
            const bool vec_ok = ((p.ld_dst & 3) == 0) && (o0 + 3 < out_cols) && (o1 + 3 < out_cols) &&
                (p.dst_f16 ? ((reinterpret_cast<uintptr_t>(p.dst_f16) & 7u) == 0u)
                           : ((reinterpret_cast<uintptr_t>(p.dst) & 15u) == 0u));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = (i < 4) ? (m_base0 + i) : (m_base1 + (i - 4));
                if (lr_out >= tile_rows) continue;
                const int32_t row = row_base + lr_out;
                const float gscale = tiled_src
                    ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                    : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                if (vec_ok) {
                    if (p.dst_f16) {
                        const uint32_t h01 = uint32_t(basalt::kernels::f16_from_f32(acc[i][0] * gscale)) | (uint32_t(basalt::kernels::f16_from_f32(acc[i][1] * gscale)) << 16);
                        const uint32_t h23 = uint32_t(basalt::kernels::f16_from_f32(acc[i][2] * gscale)) | (uint32_t(basalt::kernels::f16_from_f32(acc[i][3] * gscale)) << 16);
                        const uint32_t h45 = uint32_t(basalt::kernels::f16_from_f32(acc[i][4] * gscale)) | (uint32_t(basalt::kernels::f16_from_f32(acc[i][5] * gscale)) << 16);
                        const uint32_t h67 = uint32_t(basalt::kernels::f16_from_f32(acc[i][6] * gscale)) | (uint32_t(basalt::kernels::f16_from_f32(acc[i][7] * gscale)) << 16);
                        *reinterpret_cast<uint2*>(p.dst_f16 + dst_row * p.ld_dst + o0) = make_uint2(h01, h23);
                        *reinterpret_cast<uint2*>(p.dst_f16 + dst_row * p.ld_dst + o1) = make_uint2(h45, h67);
                    } else {
                        *reinterpret_cast<float4*>(p.dst + dst_row * p.ld_dst + o0) = make_float4(
                            acc[i][0] * gscale, acc[i][1] * gscale, acc[i][2] * gscale, acc[i][3] * gscale);
                        *reinterpret_cast<float4*>(p.dst + dst_row * p.ld_dst + o1) = make_float4(
                            acc[i][4] * gscale, acc[i][5] * gscale, acc[i][6] * gscale, acc[i][7] * gscale);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int64_t o = n0 + (j < 4 ? (n_base0 + j) : (n_base1 + (j - 4)));
                        if (o < out_cols) {
                            const float v = acc[i][j] * gscale;
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
#else
        auto store_a_row = [l_sub](const ActRawMin& ar, bool valid, uint4* row_u4, int row_id) {
            const int swz = row_id & 7;
            if (valid) {
                v8f16 q0, q1;
                dequant_e2m1_16(ar.packed0, ar.sc0, q0, q1);
                if constexpr (Two) {
                    v8f16 r0, r1;
                    dequant_e2m1_16(ar.packed1, ar.sc1, r0, r1);
                    q0 = q0 + r0;
                    q1 = q1 + r1;
                }
                uint4 u0, u1;
                __builtin_memcpy(&u0, &q0, 16);
                __builtin_memcpy(&u1, &q1, 16);
                row_u4[(l_sub * 2) ^ swz]     = u0;
                row_u4[(l_sub * 2 + 1) ^ swz] = u1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                row_u4[(l_sub * 2) ^ swz]     = z;
                row_u4[(l_sub * 2 + 1) ^ swz] = z;
            }
        };
        auto store_w_row = [l_sub](const WRawMin& wr, bool valid, uint4* row_u4, int row_id) {
            const int swz = row_id & 7;
            if (valid) {
                v8f16 q0, q1;
                dequant_w_e2m1_16(wr.w0, wr.w1, wr.sc, q0, q1);
                uint4 u0, u1;
                __builtin_memcpy(&u0, &q0, 16);
                __builtin_memcpy(&u1, &q1, 16);
                row_u4[(l_sub * 2) ^ swz]     = u0;
                row_u4[(l_sub * 2 + 1) ^ swz] = u1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                row_u4[(l_sub * 2) ^ swz]     = z;
                row_u4[(l_sub * 2 + 1) ^ swz] = z;
            }
        };

        const uint32_t nblk_u = (uint32_t) nblk;
        ActRawMin ar0, ar1;
        WRawMin wr0, wr1;
        if (nblk_u > 0u) {
            load_a1(ar0, av0, 0, tok0, 0u);
            load_a1(ar1, av1, 1, tok1, 0u);
            load_w1(wr0, wv0, 0, 0u);
            load_w1(wr1, wv1, 1, 0u);
            store_a_row(ar0, av0, sa[l_row0], l_row0);
            store_a_row(ar1, av1, sa[l_row1], l_row1);
            store_w_row(wr0, wv0, sw[l_row0], l_row0);
            store_w_row(wr1, wv1, sw[l_row1], l_row1);
            __syncthreads();
        }

        const int wm = warp >> 1;   // 0..3 (32 M rows each = 2x16)
        const int wn = warp & 1;    // 0..1 (32 N features for Swiglu, 64 N cols for Down)

        if constexpr (Swiglu) {
            v8f32 acc_g[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
            v8f32 acc_u[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
                    const int ma0 = wm * 32 + 0  + l_row;
                    const int ma1 = wm * 32 + 16 + l_row;
                    const int wg0 = wn * 32 + 0  + l_row;
                    const int wg1 = wn * 32 + 16 + l_row;
                    const int wu0 = 64 + wg0;
                    const int wu1 = 64 + wg1;
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const v8f16 a0  = load_frag(sa[ma0], ks, ma0);
                        const v8f16 a1  = load_frag(sa[ma1], ks, ma1);
                        const v8f16 bg0 = load_frag(sw[wg0], ks, wg0);
                        const v8f16 bg1 = load_frag(sw[wg1], ks, wg1);
                        acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g[0][0]);
                        acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g[0][1]);
                        acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg0, acc_g[1][0]);
                        acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg1, acc_g[1][1]);
                        const v8f16 bu0 = load_frag(sw[wu0], ks, wu0);
                        const v8f16 bu1 = load_frag(sw[wu1], ks, wu1);
                        acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u[0][0]);
                        acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u[0][1]);
                        acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu0, acc_u[1][0]);
                        acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu1, acc_u[1][1]);
                    }
#else
#pragma unroll 1
                    for (int ks = 0; ks < 4; ++ks) {
                        const v16f16 a0 = load_frag(sa[ma0], ks, ma0);
                        const v16f16 a1 = load_frag(sa[ma1], ks, ma1);
                        v16f16 b0 = load_frag(sw[wg0], ks, wg0);
                        v16f16 b1 = load_frag(sw[wg1], ks, wg1);
#if defined(BASALT_HIP_GFX11)
                        __builtin_amdgcn_s_setprio(1);
#endif
                        acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_g[0][0]);
                        acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_g[1][0]);
                        b0 = load_frag(sw[wu0], ks, wu0);
                        acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_g[0][1]);
                        acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_g[1][1]);
                        b1 = load_frag(sw[wu1], ks, wu1);
                        acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_u[0][0]);
                        acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_u[1][0]);
                        acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_u[0][1]);
                        acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_u[1][1]);
#if defined(BASALT_HIP_GFX11)
                        __builtin_amdgcn_s_setprio(0);
#endif
                        __builtin_amdgcn_sched_barrier(0);
                    }
#endif
                }
                if (blk + 1u < nblk_u) {
#if defined(BASALT_HIP_GFX11)
                    moe_lds_barrier_gfx11();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    moe_lds_barrier_gfx11();
#else
                    __syncthreads();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    __syncthreads();
#endif
                }
            }
            const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
            const int64_t o0 = n0 + wn * 32 + l_row;
            const int64_t o1 = n0 + wn * 32 + 16 + l_row;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                    if (lr_out >= tile_rows) continue;
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src
                        ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                        : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                    if (o0 < out_cols) {
                        const float v0 = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(v0);
                        else p.dst[dst_row * p.ld_dst + o0] = v0;
                    }
                    if (o1 < out_cols) {
                        const float v1 = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(v1);
                        else p.dst[dst_row * p.ld_dst + o1] = v1;
                    }
                }
            }
        } else {
            v8f32 acc[2][4] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
                    const int ma0 = wm * 32 + 0  + l_row;
                    const int ma1 = wm * 32 + 16 + l_row;
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const v8f16 a0 = load_frag(sa[ma0], ks, ma0);
                        const v8f16 a1 = load_frag(sa[ma1], ks, ma1);
#pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            const int wr = wn * 64 + nj * 16 + l_row;
                            const v8f16 b = load_frag(sw[wr], ks, wr);
                            acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                            acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                        }
                    }
#else
#pragma unroll 1
                    for (int ks = 0; ks < 4; ++ks) {
                        const v16f16 a0 = load_frag(sa[ma0], ks, ma0);
                        const v16f16 a1 = load_frag(sa[ma1], ks, ma1);
                        const int wr0_r = wn * 64 +  0 + l_row;
                        const int wr1_r = wn * 64 + 16 + l_row;
                        const int wr2_r = wn * 64 + 32 + l_row;
                        const int wr3_r = wn * 64 + 48 + l_row;
                        v16f16 b0 = load_frag(sw[wr0_r], ks, wr0_r);
                        v16f16 b1 = load_frag(sw[wr1_r], ks, wr1_r);
#if defined(BASALT_HIP_GFX11)
                        __builtin_amdgcn_s_setprio(1);
#endif
                        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                        b0 = load_frag(sw[wr2_r], ks, wr2_r);
                        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                        b1 = load_frag(sw[wr3_r], ks, wr3_r);
                        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][2]);
                        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][2]);
                        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][3]);
                        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][3]);
#if defined(BASALT_HIP_GFX11)
                        __builtin_amdgcn_s_setprio(0);
#endif
                        __builtin_amdgcn_sched_barrier(0);
                    }
#endif
                }
                if (blk + 1u < nblk_u) {
#if defined(BASALT_HIP_GFX11)
                    moe_lds_barrier_gfx11();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    moe_lds_barrier_gfx11();
#else
                    __syncthreads();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    __syncthreads();
#endif
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                    if (lr_out >= tile_rows) continue;
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src
                        ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                        : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const int64_t o = n0 + wn * 64 + nj * 16 + l_row;
                        if (o < out_cols) {
                            const float v = acc[mi][nj][i] * gscale;
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
#endif
        __syncthreads();
    }
#endif
}


struct ActRawEx {
    uint2 packed0[2];
    uint2 packed1[2];
    uint8_t sc0[2];
    uint8_t sc1[2];
    bool valid[2];
};

__device__ __forceinline__ void load_act_raw_64_ex(
    ActRawEx& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile, bool two) {
    const int64_t eff_cols = two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols)) : nullptr;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        r.valid[p] = (lr < tile_rows);
        if (r.valid[p]) {
            const int64_t g  = b * 4 + s;
            const int64_t g0 = two ? (2 * g) : g;
            const uint8_t* c_ptr;
            const uint8_t* s_ptr;
            if (tiled_src) {
                c_ptr = tbase + (size_t) lr * code_row_bytes + (size_t) g0 * 8;
                s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g0;
            } else {
                const int32_t tok = ids[row_base + lr];
                c_ptr = a_codes_base + (size_t) tok * code_row_bytes + (size_t) g0 * 8;
                s_ptr = a_scales_base + (size_t) tok * scale_row_bytes + (size_t) g0;
            }
            r.packed0[p] = *reinterpret_cast<const uint2*>(c_ptr);
            r.sc0[p]     = s_ptr[0];
            if (two) {
                r.packed1[p] = *reinterpret_cast<const uint2*>(c_ptr + 8);
                r.sc1[p]     = s_ptr[1];
            }
        }
    }
}

__device__ __forceinline__ void store_act_tile_64_ex(_Float16 (&sa)[64][72], const ActRawEx& r, int tid, bool two) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sa[lr][s * 16];
        if (r.valid[p]) {
            v8f16 q0, q1;
            dequant_e2m1_16(r.packed0[p], r.sc0[p], q0, q1);
            if (two) {
                v8f16 r0, r1;
                dequant_e2m1_16(r.packed1[p], r.sc1[p], r0, r1);
                q0 = q0 + r0;
                q1 = q1 + r1;
            }
            *reinterpret_cast<v8f16*>(dst)     = q0;
            *reinterpret_cast<v8f16*>(dst + 8) = q1;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}

struct ActRawEx256 {
    uint2 packed0;
    uint2 packed1;
    uint8_t sc0;
    uint8_t sc1;
    bool valid;
};

__device__ __forceinline__ void load_act_raw_64_ex_256(
    ActRawEx256& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile, bool two) {
    const int64_t eff_cols = two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols)) : nullptr;
    const int lr = tid >> 2;
    const int s  = tid & 3;
    r.valid = (lr < tile_rows);
    if (r.valid) {
        const int64_t g  = b * 4 + s;
        const int64_t g0 = two ? (2 * g) : g;
        const uint8_t* c_ptr;
        const uint8_t* s_ptr;
        if (tiled_src) {
            c_ptr = tbase + (size_t) lr * code_row_bytes + (size_t) g0 * 8;
            s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g0;
        } else {
            const int32_t tok = ids[row_base + lr];
            c_ptr = a_codes_base + (size_t) tok * code_row_bytes + (size_t) g0 * 8;
            s_ptr = a_scales_base + (size_t) tok * scale_row_bytes + (size_t) g0;
        }
        r.packed0 = *reinterpret_cast<const uint2*>(c_ptr);
        r.sc0     = s_ptr[0];
        if (two) {
            r.packed1 = *reinterpret_cast<const uint2*>(c_ptr + 8);
            r.sc1     = s_ptr[1];
        }
    }
}

__device__ __forceinline__ void store_act_tile_64_ex_256(_Float16 (&sa)[64][72], const ActRawEx256& r, int tid, bool two) {
    const int lr = tid >> 2;
    const int s  = tid & 3;
    _Float16* dst = &sa[lr][s * 16];
    if (r.valid) {
        v8f16 q0, q1;
        dequant_e2m1_16(r.packed0, r.sc0, q0, q1);
        if (two) {
            v8f16 r0, r1;
            dequant_e2m1_16(r.packed1, r.sc1, r0, r1);
            q0 = q0 + r0;
            q1 = q1 + r1;
        }
        *reinterpret_cast<v8f16*>(dst)     = q0;
        *reinterpret_cast<v8f16*>(dst + 8) = q1;
    } else {
        const v8f16 z = {0,0,0,0,0,0,0,0};
        *reinterpret_cast<v8f16*>(dst)     = z;
        *reinterpret_cast<v8f16*>(dst + 8) = z;
    }
}

struct WRaw128_256 { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };

using GBytePtr = const uint8_t __attribute__((address_space(1)))*;
using GU32Ptr  = const uint32_t __attribute__((address_space(1)))*;

__device__ __forceinline__ void load_w_raw_128_256(
    WRaw128_256& r, GBytePtr __restrict__ w0_base, GBytePtr __restrict__ w1_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + (lr < 64 ? lr : (lr - 64));
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            GBytePtr wb = (lr < 64 ? w0_base : w1_base) + gr * row_bytes + b * 36;
            r.sc[p] = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<GU32Ptr>(wq);
            r.w1[p] = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    }
}

__device__ __forceinline__ void load_w_raw_128_single_256(
    WRaw128_256& r, GBytePtr __restrict__ w0_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + lr;
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            GBytePtr wb = w0_base + gr * row_bytes + b * 36;
            r.sc[p] = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<GU32Ptr>(wq);
            r.w1[p] = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_256(_Float16 (&sw)[128][72], const WRaw128_256& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sw[lr][s * 16];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst)     = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst + 8) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}




template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_wide_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    int e = 0;
    int32_t local_r0 = 0;
    int32_t gtile = 0;
    if (p.tile_off != nullptr) {
        const int32_t t0 = p.tile_off[0];
        const int32_t total_tiles = p.tile_off[p.n] - t0;
        const int32_t tile_id = (int32_t) blockIdx.y;
        if (tile_id >= total_tiles) return;
        gtile = t0 + tile_id;
        e = find_expert_for_tile(p.tile_off, p.n, gtile);
        local_r0 = (gtile - p.tile_off[e]) * kTileTokens;
    } else {
        const int32_t b0 = p.blk_off[0];
        const int32_t total_blks = p.blk_off[p.n] - b0;
        const int32_t blk_id = (int32_t)(blockIdx.y >> 1);
        const int32_t half   = (int32_t)(blockIdx.y & 1);
        if (blk_id >= total_blks) return;
        const int32_t gblk = b0 + blk_id;
        e = find_expert_for_tile(p.blk_off, p.n, gblk);
        local_r0 = ((gblk - p.blk_off[e]) * 2 + half) * kTileTokens;
    }
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e]
                           : (uintptr_t)(p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    GBytePtr w = reinterpret_cast<GBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nblk = p.w_cols / 64;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = p.two ? (2 * p.w_cols) : p.w_cols;
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));

    alignas(16) __shared__ _Float16 sa[64][72];
    alignas(16) __shared__ _Float16 sw[128][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    ActRawEx256 ar; WRaw128_256 wr;
    if (nblk > 0) {
        load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, 0, tid, tiled_src, gtile, p.two);
        if constexpr (Swiglu)
            load_w_raw_128_256(wr, w, w + out_cols * row_bytes, n0, out_cols, row_bytes, 0, tid);
        else
            load_w_raw_128_single_256(wr, w, n0, out_cols, row_bytes, 0, tid);
        store_act_tile_64_ex_256(sa, ar, tid, p.two);
        store_w_tile_128_256(sw, wr, tid);
        __syncthreads();
    }

    if constexpr (Swiglu) {
        const int wm = warp >> 1;   // 0..3 -> 16 rows each
        const int wn = warp & 1;    // 0..1 -> 32 gate + 32 up cols each
        v8f32 acc_g[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        v8f32 acc_u[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile, p.two);
                load_w_raw_128_256(wr, w, w + out_cols * row_bytes, n0, out_cols, row_bytes, blk + 1, tid);
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const v8f16 bg = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    const v8f16 bu = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    acc_g[nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, acc_g[nj]);
                    acc_u[nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, acc_u[nj]);
                }
            }
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_64_ex_256(sa, ar, tid, p.two);
                store_w_tile_128_256(sw, wr, tid);
                __syncthreads();
            }
        }
        using GF32Ptr = const float __attribute__((address_space(1)))*;
        GF32Ptr tail = reinterpret_cast<GF32Ptr>(blob_u + p.tail_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 16 + (lane >> 4) * 8 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
            const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int64_t o = n0 + wn * 32 + nj * 16 + l_row;
                if (o < out_cols) {
                    const float v = eval_act(acc_g[nj][i] * gscale, acc_u[nj][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dst_row * p.ld_dst + o] = v;
                }
            }
        }
    } else {
        const int wm = warp >> 2;   // 0..1 -> 32 rows each
        const int wn = warp & 3;    // 0..3 -> 32 cols each
        v8f32 acc[2][2] = {
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
        };
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile, p.two);
                load_w_raw_128_single_256(wr, w, n0, out_cols, row_bytes, blk + 1, tid);
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const v8f16 b = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                    acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                }
            }
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_64_ex_256(sa, ar, tid, p.two);
                store_w_tile_128_256(sw, wr, tid);
                __syncthreads();
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int64_t o = n0 + wn * 32 + nj * 16 + l_row;
                    if (o < out_cols) {
                        const float v = acc[mi][nj][i] * gscale;
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                        else p.dst[dst_row * p.ld_dst + o] = v;
                    }
                }
            }
        }
    }
#endif
}


// Native gfx12 BM=128, BN=128, BK=32 FP16 WMMA kernel (256 threads = 4x2 warps, 16 KiB XOR-swizzled LDS).
// Doubles weight reuse (128 tokens/WG via blk_off), halves weight loads & dequant, hoists row pointers, and uses LDS-only barriers.
template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_128_gfx12_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int32_t b0 = p.blk_off[0];
    const int32_t total_blks = p.blk_off[p.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;
    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(p.blk_off, p.n, gblk);
    const int32_t blk_in_e = gblk - p.blk_off[e];
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t row_base = r0 + blk_in_e * 128;
    const int32_t blk_rows = min(128, r1 - row_base);
    if (blk_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e]
                           : (uintptr_t)(p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blob_u);
    GBytePtr w = reinterpret_cast<GBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nhalf = p.w_cols / 32;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));
    const int32_t gtile0 = tiled_src ? (p.tile_off[e] + blk_in_e * 2) : 0;

    // 16 KiB total LDS with 16-byte XOR swizzle ((row >> 1) & 3): 0 bank conflicts on ds_load_b128.
    alignas(16) __shared__ _Float16 sa[128][32];
    alignas(16) __shared__ _Float16 sw[128][32];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 64 weight cols each (32 gate + 32 up if Swiglu)
    const int l_row = lane & 15;
    const int l_half = lane >> 4;
    const int r_swz = (l_row >> 1) & 3;
    const int k_off0 = ((0 + l_half) ^ r_swz) * 8;
    const int k_off1 = ((2 + l_half) ^ r_swz) * 8;

    // Precompute per-thread activation and weight pointers for BK=32 (1 sub-block of 16 per thread).
    const int lr = tid >> 1;     // 0..127
    const int sl = tid & 1;      // 0..1 sub-block within K=32
    const int st_swz = (lr >> 1) & 3;
    const int st_off0 = ((sl * 2 + 0) ^ st_swz) * 8;
    const int st_off1 = ((sl * 2 + 1) ^ st_swz) * 8;
    const bool a_valid = (lr < blk_rows);
    const uint8_t* a_c_ptr = nullptr;
    const uint8_t* a_s_ptr = nullptr;
    if (a_valid) {
        const size_t sl_c = (size_t)(Two ? (2 * sl) : sl) * 8;
        const size_t sl_s = (size_t)(Two ? (2 * sl) : sl);
        if (tiled_src) {
            const int32_t gt = gtile0 + (lr >> 6);
            const int lrt = lr & 63;
            const uint8_t* tbase = base_a + (size_t) gt * tile_stride_bytes(eff_cols);
            a_c_ptr = tbase + (size_t) lrt * code_row_bytes + sl_c;
            a_s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lrt * scale_row_bytes + sl_s;
        } else {
            const int32_t tok = p.ids[row_base + lr];
            a_c_ptr = base_a  + (size_t) tok * code_row_bytes  + sl_c;
            a_s_ptr = base_as + (size_t) tok * scale_row_bytes + sl_s;
        }
    }

    const int64_t gr = Swiglu ? (n0 + (lr < 64 ? lr : (lr - 64))) : (n0 + lr);
    const bool w_valid = (gr < out_cols);
    GBytePtr w_row_ptr = nullptr;
    if (w_valid) {
        GBytePtr wb0 = (Swiglu && lr >= 64) ? (w + out_cols * row_bytes) : w;
        w_row_ptr = wb0 + gr * row_bytes;
    }

    constexpr size_t a_c_step = Two ? 32u : 16u;
    constexpr size_t a_s_step = Two ? 4u  : 2u;

    uint2 ap0{}, ap1{}; uint8_t as0 = 0, as1 = 0;
    uint32_t ww0 = 0, ww1 = 0; uint8_t ws0 = 0;

    auto prefetch = [&](int64_t hb) {
        if (a_valid) {
            const uint8_t* cp = a_c_ptr + (size_t) hb * a_c_step;
            const uint8_t* sp = a_s_ptr + (size_t) hb * a_s_step;
            ap0 = *reinterpret_cast<const uint2*>(cp);
            as0 = sp[0];
            if constexpr (Two) {
                ap1 = *reinterpret_cast<const uint2*>(cp + 8);
                as1 = sp[1];
            }
        }
        if (w_valid) {
            const int64_t blk = hb >> 1;
            const int s = (int)((hb & 1) * 2 + sl);
            GBytePtr wb = w_row_ptr + blk * 36;
            ws0 = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            ww0 = *reinterpret_cast<GU32Ptr>(wq);
            ww1 = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    };

    auto store_tiles = [&]() {
        _Float16* da0 = &sa[lr][st_off0];
        _Float16* da1 = &sa[lr][st_off1];
        if (a_valid) {
            v8f16 q0, q1;
            dequant_e2m1_16(ap0, as0, q0, q1);
            if constexpr (Two) {
                v8f16 r0, r1;
                dequant_e2m1_16(ap1, as1, r0, r1);
                q0 = q0 + r0;
                q1 = q1 + r1;
            }
            *reinterpret_cast<v8f16*>(da0) = q0;
            *reinterpret_cast<v8f16*>(da1) = q1;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(da0) = z;
            *reinterpret_cast<v8f16*>(da1) = z;
        }
        _Float16* dw0 = &sw[lr][st_off0];
        _Float16* dw1 = &sw[lr][st_off1];
        if (w_valid) {
            const _Float16 sc = ue4m3_to_f16(ws0);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(ww0 & 15u, (ww0 >> 8) & 15u),
                e2m1_pair_to_f16x2((ww0 >> 16) & 15u, (ww0 >> 24) & 15u),
                e2m1_pair_to_f16x2(ww1 & 15u, (ww1 >> 8) & 15u),
                e2m1_pair_to_f16x2((ww1 >> 16) & 15u, (ww1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((ww0 >> 4) & 15u, (ww0 >> 12) & 15u),
                e2m1_pair_to_f16x2((ww0 >> 20) & 15u, ww0 >> 28),
                e2m1_pair_to_f16x2((ww1 >> 4) & 15u, (ww1 >> 12) & 15u),
                e2m1_pair_to_f16x2((ww1 >> 20) & 15u, ww1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dw0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dw1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dw0) = z;
            *reinterpret_cast<v8f16*>(dw1) = z;
        }
    };

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    if (nhalf > 0) {
        prefetch(0);
        store_tiles();
        lds_sync();
    }

    if constexpr (Swiglu) {
        v8f32 acc_g[2][2] = {{{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}, {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}};
        v8f32 acc_u[2][2] = {{{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}, {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}};
        for (int64_t hb = 0; hb < nhalf; ++hb) {
            if (hb + 1 < nhalf) prefetch(hb + 1);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                const int k_off = (ks_i == 0) ? k_off0 : k_off1;
                const v8f16 a0  = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][k_off]);
                const v8f16 a1  = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][k_off]);
                const v8f16 bg0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][k_off]);
                const v8f16 bg1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][k_off]);
                const v8f16 bu0 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 0  + l_row][k_off]);
                const v8f16 bu1 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 16 + l_row][k_off]);
                acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g[0][0]);
                acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g[0][1]);
                acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg0, acc_g[1][0]);
                acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg1, acc_g[1][1]);
                acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u[0][0]);
                acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u[0][1]);
                acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu0, acc_u[1][0]);
                acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu1, acc_u[1][1]);
            }
            if (hb + 1 < nhalf) {
                lds_sync();
                store_tiles();
                lds_sync();
            }
        }
        const float* tail = p.tail_off ? reinterpret_cast<const float*>(blob + p.tail_off) : nullptr;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const int64_t o0 = n0 + wn * 32 + d_col;
        const int64_t o1 = n0 + wn * 32 + 16 + d_col;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = wm * 32 + mi * 16 + d_r0 + i;
                if (lr_out < blk_rows) {
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src ? p.gs[(int64_t)(gtile0 + (lr_out >> 6)) * kTileTokens + (lr_out & 63)]
                                                   : p.gs[p.ids[row]];
                    if (o0 < out_cols) {
                        const float h = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale,
                                                 p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[(int64_t) row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(h);
                        else p.dst[(int64_t) row * p.ld_dst + o0] = h;
                    }
                    if (o1 < out_cols) {
                        const float h = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale,
                                                 p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[(int64_t) row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(h);
                        else p.dst[(int64_t) row * p.ld_dst + o1] = h;
                    }
                }
            }
        }
    } else {
        v8f32 acc[2][4] = {
            {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}},
            {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}
        };
        for (int64_t hb = 0; hb < nhalf; ++hb) {
            if (hb + 1 < nhalf) prefetch(hb + 1);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                const int k_off = (ks_i == 0) ? k_off0 : k_off1;
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][k_off]);
                const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][k_off]);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const v8f16 b = *reinterpret_cast<const v8f16*>(&sw[wn * 64 + nj * 16 + l_row][k_off]);
                    acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                    acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                }
            }
            if (hb + 1 < nhalf) {
                lds_sync();
                store_tiles();
                lds_sync();
            }
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = wm * 32 + mi * 16 + d_r0 + i;
                if (lr_out < blk_rows) {
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src ? p.gs[(int64_t)(gtile0 + (lr_out >> 6)) * kTileTokens + (lr_out & 63)]
                                                   : p.gs[p.ids[row]];
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                        if (o < out_cols) {
                            const float v = acc[mi][nj][i] * gscale;
                            if (p.dst_f16) p.dst_f16[(int64_t) row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[(int64_t) row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
    }
#endif
}


void run(const Product& p, void* stream) {
    if (p.n <= 0) return;
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    if (is_wmma_device() && (p.w_cols & 63) == 0 && (p.tile_off != nullptr || p.blk_off != nullptr)) {
        if (is_gfx12_device()) {
            const unsigned max_tiles = p.blocks > 0
                ? (unsigned)(p.blocks * 2)
                : (unsigned)(((p.max_rows + kTileTokens - 1) / kTileTokens) * p.n);
            if (max_tiles > 0) {
                if (p.blk_off != nullptr && p.blocks > 0) {
                    const unsigned max_blks = (unsigned) p.blocks;
                    if (p.swiglu) {
                        dim3 grid((unsigned)((out_cols + 63) / 64), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_gfx12_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else moe_fp4_run_wmma_128_gfx12_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    } else {
                        dim3 grid((unsigned)((out_cols + 127) / 128), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_gfx12_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else moe_fp4_run_wmma_128_gfx12_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    }
                } else if (p.swiglu) {
                    dim3 grid((unsigned)((out_cols + 63) / 64), max_tiles);
                    moe_fp4_run_wmma_wide_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                } else {
                    dim3 grid((unsigned)((out_cols + 127) / 128), max_tiles);
                    moe_fp4_run_wmma_wide_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                }
                return;
            }
        } else {
            if (p.blk_off != nullptr) {
                const unsigned max_blks = p.blocks > 0
                    ? (unsigned) p.blocks
                    : (unsigned)((p.max_rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + p.n);
                if (max_blks > 0) {
                    if (p.swiglu) {
                        dim3 grid((unsigned)((out_cols + 63) / 64), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_128_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    } else {
                        dim3 grid((unsigned)((out_cols + 127) / 128), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_128_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    }
                    return;
                }
            }
            if (p.tile_off != nullptr) {
                const unsigned max_tiles = p.blocks > 0
                    ? (unsigned)(p.blocks * 2)
                    : (unsigned)((p.max_rows + kTileTokens - 1) / kTileTokens + p.n);
                if (max_tiles > 0) {
                    if (p.swiglu) {
                        dim3 grid((unsigned)((out_cols + 63) / 64), max_tiles);
                        if (p.two) moe_fp4_run_wmma_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    } else {
                        dim3 grid((unsigned)((out_cols + 127) / 128), max_tiles);
                        if (p.two) moe_fp4_run_wmma_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    }
                    return;
                }
            }
        }
    }
    const int64_t max_r = p.max_rows > 0 ? p.max_rows : (p.blocks > 0 ? p.blocks * 2 * kTileTokens : 1);
    dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned) max_r, (unsigned) p.n);
    moe_fp4_run_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(p);
}
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    if (p.n <= 0) return;
    gather_tails_kernel<<<(unsigned) p.n, 4, 0, (cudaStream_t) stream>>>(p, tail_off, dst);
}
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int64_t row0 = g.bounds_host[i0];
    const int64_t rows = g.bounds_host[i0 + n] - row0;
    if (rows <= 0) return;
    int64_t max_r = 0;
    for (int i = 0; i < n; ++i) max_r = std::max<int64_t>(max_r, g.bounds_host[i0 + i + 1] - g.bounds_host[i0 + i]);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    int dev = 0;
    (void) cudaGetDevice(&dev);
    static int32_t* s_blk_off[64] = {};
    int32_t* blk_off = nullptr;
    if (dev >= 0 && dev < 64 && n < 1024) {
        if (!s_blk_off[dev]) {
            (void) cudaMalloc(&s_blk_off[dev], 1024 * sizeof(int32_t));
        }
        blk_off = s_blk_off[dev];
    }
    if (blk_off) {
        plan_blocks(g.rel, n, g.toh, blk_off, stream, nullptr);
    } else {
        plan(g.rel, n, g.toh, stream);
    }
    Product gu{};
    gu.n = n;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0;
    gu.w_rows = 2 * g.ff;
    gu.w_cols = g.n_embd;
    gu.a4 = g.a4x;
    gu.gs = g.gsx;
    gu.bounds = g.rel;
    gu.tile_off = g.toh;
    gu.blk_off = blk_off;
    gu.dst = g.h;
    gu.ld_dst = g.ff;
    gu.max_rows = max_r;
    gu.swiglu = true;
    gu.ids = g.ids + row0;
    gu.tokens = g.tokens;
    gu.tail_off = g.tail_off;
    run(gu, stream);

    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, g.ff, g.ff, max_r, stream, false);

    Product dn{};
    dn.n = n;
    for (int i = 0; i < n; ++i) dn.blob[i] = g.blob[i0 + i];
    dn.w_off = g.down_off;
    dn.w_rows = g.n_embd;
    dn.w_cols = g.ff;
    dn.a4 = g.a4h;
    dn.gs = g.gsh;
    dn.bounds = g.rel;
    dn.tile_off = g.toh;
    dn.blk_off = blk_off;
    dn.dst = g.dm + row0 * g.n_embd;
    dn.ld_dst = g.n_embd;
    dn.max_rows = max_r;
    run(dn, stream);
}
int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    const int64_t start = g.bounds_host[i0];
    while (i0 + n < g.n && g.bounds_host[i0 + n + 1] - start <= row_cap) ++n;
    return n;
}
int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i = 0; i < g.n;) {
        const int len = run_length(g, i, row_cap);
        run_experts(g, i, len, stream);
        i += len;
        ++runs;
    }
    return runs;
}
bool tma_fits(int n_embd, int ff) { return is_wmma_device() && (n_embd % 64 == 0) && (ff % 64 == 0); }
void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (is_wmma_device()) {
        const unsigned max_tiles = (unsigned)((b.total_rows + kTileTokens - 1) / kTileTokens + b.n);
        if (is_gfx12_device() && b.blk_off != nullptr) {
            const unsigned max_blks = (unsigned)((b.total_rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + b.n);
            dim3 g_gu((unsigned)((b.ff + 63) / 64), max_blks);
            batch_gate_up_wmma_128_gfx12_kernel<<<g_gu, 256, 0, (cudaStream_t) stream>>>(b);
            dim3 g_q((unsigned)((kTileTokens + 3) / 4), max_tiles);
            quantize_tiled_batch_bf16_kernel<<<g_q, 128, 0, (cudaStream_t) stream>>>(
                b.h_bf16, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff);
            dim3 g_dn((unsigned)((b.n_embd + 127) / 128), max_blks);
            batch_down_wmma_128_gfx12_kernel<<<g_dn, 256, 0, (cudaStream_t) stream>>>(b);
            return;
        }
        dim3 g_gu((unsigned)((b.ff + 63) / 64), max_tiles);
        batch_gate_up_wmma_kernel<<<g_gu, 128, 0, (cudaStream_t) stream>>>(b);
        dim3 g_q((unsigned)((kTileTokens + 3) / 4), max_tiles);
        quantize_tiled_batch_bf16_kernel<<<g_q, 128, 0, (cudaStream_t) stream>>>(
            b.h_bf16, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff);
        dim3 g_dn((unsigned)((b.n_embd + 127) / 128), max_tiles);
        batch_down_wmma_kernel<<<g_dn, 128, 0, (cudaStream_t) stream>>>(b);
        return;
    }
    dim3 g_gu((unsigned)((b.ff + 127) / 128), (unsigned) b.total_rows, (unsigned) b.n);
    batch_gate_up_kernel<<<g_gu, 128, 0, (cudaStream_t) stream>>>(b);
    dim3 g_q((unsigned) b.total_rows, (unsigned) b.n);
    quantize_tiled_kernel<2><<<g_q, 256, 0, (cudaStream_t) stream>>>(
        b.h_bf16, nullptr, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff, b.ff, false);
    dim3 g_dn((unsigned)((b.n_embd + 127) / 128), (unsigned) b.total_rows, (unsigned) b.n);
    batch_down_kernel<<<g_dn, 128, 0, (cudaStream_t) stream>>>(b);
}
void warm() {}

}  // namespace basalt::prefill::fp4
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

// ------------------------------------------------------------------------------------------ planning

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

// tile_off and blk_off of n experts (n <= 1024): one block, a scan of each expert's tiles and blocks
__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_gate, int gate_tiles) {
    __shared__ int32_t ts[1024], bs[1024], gs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
    gs[j] = (cnt + gate_tiles * kTileTokens - 1) / (gate_tiles * kTileTokens);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {   // inclusive scans
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0, c = j >= o ? gs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        gs[j] += c;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
        if (blk_gate) blk_gate[j + 1] = gs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
        if (blk_gate) blk_gate[0] = 0;
    }
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

// ---------------------------------------------------------------------------------------- quantizer

// The widths built: rows of 2560 / 640 values (an MoE's expert input and output), 5120 / 17408 (a dense MLP's); NBL = the
// 16-value blocks per lane.
// One warp per row: token scale g = amax / (6 * 448); per 16 values a UE4M3 scale of block amax / (6 g); codes
// round to nearest even on x / (scale * g).  A sub-block's 8 bytes hold value j in the low nibble of byte j and value
// j + 8 in the high one (the layout of an NVFP4 weight sub-block).  TOKENS: row r goes to the token planes (codes
// [rows][cols / 2], then scales [rows][cols / 16], gs[r]), else to its expert's tile.  The arithmetic is the same.
// An E2M1 code's magnitude (the low three bits)
__device__ __forceinline__ float e2m1_mag(unsigned c) {
    const unsigned m = c & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}

// 16 values times inv into E2M1 codes (the sub-block layout below)
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned short c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
    }
}

// A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the second term rounds
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}

// TWO: each row as two terms, its FP4 rounding and the FP4 rounding of what that leaves (one token scale): the planes
// hold 2 * cols values a row, the k-tiles alternating first term / second term of the same 128 columns, so a product
// over them with each weight k-tile used twice is the product with x to about 8 bits.
// 16 consecutive values of a row as floats: FP32, or FP16 (uint16_t bits)
__device__ __forceinline__ void ld16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}
__device__ __forceinline__ void ld16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
        v[2 * q] = f.x; v[2 * q + 1] = f.y;
    }
}

template <int NBL, bool TOKENS, bool TWO = false, class XT = float>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;   // the segment: last j with bounds[j] <= r
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int) (pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile * (TWO ? 2 : 1), nb = cols / 16;
    const XT* xr = x + (ids ? ids[r] : r) * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        if constexpr (TWO) {
            float x[16];
            ld16(xr + 16 * b, x);
            e2m1_block(x, inv, w);
            {   // the second term: the residual, its own E4M3 scale per 16 (largest |value| to 6)
                const float m2 = e2m1_residual(x, w, sd_g);
                const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
                const float sd2_g = sd2 * g;
                const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
                const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
                uint32_t w2[2];
                e2m1_block(x, inv2, w2);
                // logical block (2 kt + t) * 8 + b % 8 of 2 nb
                const int b1 = (b / 8) * 16 + (b % 8), b2 = b1 + 8;
                if (TOKENS) {
                    *(uint2*) (a4 + r * cols + 8 * b1) = make_uint2(w[0], w[1]);
                    *(uint2*) (a4 + r * cols + 8 * b2) = make_uint2(w2[0], w2[1]);
                    a4[rows * cols + r * 2 * nb + b1] = (uint8_t) sb;
                    a4[rows * cols + r * 2 * nb + b2] = (uint8_t) sb2;
                } else {
                    const int lb = (b % 8) * 8;
                    uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
                    uint8_t* k2 = k1 + kAStage;
                    *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
                    k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
                    *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
                    k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
                }
                continue;
            }
        } else {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned short c;
                asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                    : "=h"(c) : "f"(v[j]), "f"(v[j + 8]));
                w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
            }
        }
        if (TOKENS) {
            *(uint2*) (a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = (uint8_t) sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------- GEMM

// Single-pass fp16 -> two-term FP4 quantizer for small NBL (e.g. cols = 1152 -> NBL = 3): loads each 16-value sub-block
// once as two uint4s (32 B) into registers, finds row amax, then quantizes both FP4 terms without re-reading global memory.
template <int NBL>
__global__ void quantize_f16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                    const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                    float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows || r >= bounds[n]) return;   // rows past the sorted ones belong to no expert (pairs left out)
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int64_t tile = pos / kTileTokens;
    const int rr = (int) (pos % kTileTokens);
    const int nkt = cols / kKTile * 2, nb = cols / 16;
    const uint16_t* xr = x + r * ld;

    float xv[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = (const uint4*) (xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                xv[i][2 * q] = fv.x;
                xv[i][2 * q + 1] = fv.y;
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        e2m1_block(xv[i], inv, w);
        const float m2 = e2m1_residual(xv[i], w, sd_g);
        const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
        const float sd2_g = sd2 * g;
        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv[i], inv2, w2);
        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
    }
}

struct GemmArgs {
    const uint8_t* blob[kMaxExperts];
    size_t w_off;
    int w_cols, half;
    const uint8_t* a4;        // tiles, or (GATHER) the token codes
    const uint8_t* a4s;       // GATHER: the token sub-block scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* ids;       // GATHER: row -> token
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    size_t tail_off;          // SWIGLU: the blob's {s_gate, s_up, s_down, -}
    const uint8_t* base;      // FLAT: expert j's blob at base + j * stride (or blobs[j]), its blocks from blk_off
    size_t stride;
    const unsigned long long* blobs;
    const int32_t* blk_off;
    int n;
    const int32_t* dst_ids;   // FLAT: output row r to dst row dst_ids[r] (null: r)
    float cg, cu;             // FLAT SWIGLU: the softcaps (each applied when > 0)
    float swiglu_limit;       // FLAT SWIGLU: optional clamped SwiGLU limit (> 0: gate <= limit, up in [-limit, limit])
    int gelu;                 // FLAT SWIGLU: the tail-scaled GELU gate in place of the SwiGLU
};

// The weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the
// 64 up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRowsPerBlock + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
// The first B tile row of a warp's n-tile r: with SWIGLU, tiles 0-1 are gate rows and 2-3 the up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}

// mmq::swiglu's tail-scaled SwiGLU in the instructions of its fast-math build (FTZ products, ex2 and rcp
// approximations, the division as a reciprocal product), so h is the same bits
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s);

// mmq::swiglu's softcapped form: (cg tanh(g / cg)) sigmoid(g) (cu tanh(u / cu)) s_down, g and u tail-scaled
// (either softcap <= 0 leaves that branch uncapped; both 0: the plain tail-scaled SwiGLU)
__device__ __forceinline__ float swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    if (!(cg > 0.0f) && !(cu > 0.0f)) return swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_cg));
        gc = cg * tg;
    }
    float uc = u;
    if (cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_cu));
        uc = cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}

// The tail-scaled GELU gate (tanh form): gelu_tanh(g s_gate) (u s_up) s_down
__device__ __forceinline__ float gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
// The FLAT gate/up product's activation: the GELU gate, clamped SwiGLU, or the softcapped SwiGLU
__device__ __forceinline__ float flat_gate(const GemmArgs& a, float g, float u, float4 s, float inv_cg, float inv_cu) {
    if (a.gelu) return gelu_gate(g, u, s);
    if (a.swiglu_limit > 0.0f) {
        g *= s.x;
        u *= s.y;
        g = fminf(g, a.swiglu_limit);
        u = fminf(fmaxf(u, -a.swiglu_limit), a.swiglu_limit);
        return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
    }
    return swiglu_cap(g, u, s, a.cg, a.cu, inv_cg, inv_cu);
}

__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

// One pipeline stage: the block's activation tiles (runs of the tiled planes, or GATHER: each row's token codes, their
// 16-byte chunks swizzled as quantize() places them, and its scales) and the block's weight rows
template <bool GATHER, bool SWIGLU, int TM = 1>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                           int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                           const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                           int rb, int half) {
    // kt is a weight k-tile; term u of it is activation k-tile TM kt + u, at as + u * kBlockTiles * kAStage
    uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage;
    uint8_t* bs = smem + stages<TM>() * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = TM * kt + u;
        if (GATHER) {   // chunk i of a thread lies in tile i, its scale row in tile threadIdx.x / 64
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // 256 threads cover 128 B rows (2 threads per row): 4x cp_async16 (.cg) + 1x cp_async8, shifted by 8B in smem when src is 8 mod 16
    {
        const int row = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes;
        const int odd = (int) (((uintptr_t) src >> 3) & 1u);
        uint8_t* dst = bs + row * kBRowStride;
        if (!odd) {
            if (part == 0) {
                cp_async16(dst + 0, src + 0);
                cp_async16(dst + 16, src + 16);
                cp_async16(dst + 32, src + 32);
            } else {
                cp_async16(dst + 48, src + 48);
                cp_async8(dst + 64, src + 64);
            }
        } else {
            if (part == 0) {
                cp_async8(dst + 8, src + 0);
                cp_async16(dst + 16, src + 8);
                cp_async16(dst + 32, src + 24);
            } else {
                cp_async16(dst + 48, src + 40);
                cp_async16(dst + 64, src + 56);
            }
        }
    }
}

// One block: up to two consecutive 64-token tiles of an expert x 128 weight rows; each warp owns one tile's 64 tokens
// and 32 rows, so a weight fragment feeds four token groups.  GATHER: a row's activations are its token's (token planes,
// row -> token from ids); SWIGLU: the gate/up product's outputs leave as the tail-scaled SwiGLU of each gate/up pair.
// Every output keeps the same MMA chain over K as the plain product of one tile, so the products are the same bits.
// TWO (FLAT only): the activations are two terms a row (quantize's TWO planes: 2 * w_cols values), each weight k-tile
// used for both.
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    constexpr int TM = TWO ? 2 : 1, NS = stages<TM>();
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    int j = blockIdx.z, tp = blockIdx.y;
    const int rb = blockIdx.x;
    if (FLAT) {   // block y of the layer's blocks: its expert (the last j with blk_off[j] <= y) and its place there
        const int y = blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;   // the block's first row inside the expert
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // weight k-tiles (TM activation k-tiles each); the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) TM * nkt * kAStage;
    const uint8_t* blob = !FLAT ? a.blob[j] : a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;          // the block's first absolute row
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        // a padded row reads the block's first token: its outputs are never stored
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // tile x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                       row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                       a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int u = 0; u < TM; ++u) {   // the weight fragments serve both terms
                const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                unsigned af[4][4], asc[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int row = mt * 16 + a_row;
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                    asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;   // this warp's tile inside the expert
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (FLAT && SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 2][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 2][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (FLAT) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            } else if (SWIGLU) {
                // the gate/up product's values as the plain product stores them, then mmq::swiglu's arithmetic
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail),
                                    swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail));
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// 256 weight rows x 128 tokens (2 tiles), 2 activation terms, 2 pipeline stages (76 KiB smem): halves activation
// loads across N-blocks and doubles MMA density per stage (8 warps, each 64 tokens x 64 rows = 4x8 MMA tiles).
constexpr int kRows256 = 256;
constexpr int kBRowStride256 = 112;   // a k-tile's 72 bytes from any 4-byte offset in whole 16-byte chunks; 28 words: no bank conflicts
constexpr int kBStage256 = kRows256 * kBRowStride256;                // 28672
constexpr int kSmem256 = 2 * (2 * kBlockTiles * kAStage + kBStage256); // 94208

template <bool SWIGLU> __device__ __forceinline__ int64_t b_row256(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRows256 + sr;
    return sr < 128 ? (int64_t) rb * 128 + sr : (int64_t) half + rb * 128 + (sr - 128);
}
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row256(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 64 + r * 8;
    return r < 4 ? warp_n * 32 + r * 8 : 128 + warp_n * 32 + (r - 4) * 8;
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage256(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                              int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                              const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                              int rb, int half) {
    uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage;
    uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = 2 * kt + u;
        if (GATHER) {
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // A row's k-tile as the 16-byte chunks that hold it (rows 4-byte aligned: five or six), eight lanes a row, coalesced
#pragma unroll
    for (int p = 0; p < kRows256 / (kThreads / 8); ++p) {
        const int row = p * (kThreads / 8) + (int) (threadIdx.x >> 3), c = (int) (threadIdx.x & 7);
        const uintptr_t src = (uintptr_t) (w_src + (size_t) b_row256<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes);
        const int shift = (int) (src & 15u);
        if (c < (shift + kBRowBytes + 15) / 16) cp_async16(bs + row * kBRowStride256 + 16 * c, (const void*) (src - shift + 16 * c));
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel_256(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    const int rb = blockIdx.x, y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) 2 * nkt * kAStage;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    int row_shift[8];   // each fragment row's weight row start, mod 16
#pragma unroll
    for (int r = 0; r < 8; ++r)
        row_shift[r] = (int) (((uintptr_t) w_src + (uintptr_t) b_row256<SWIGLU>(rb, b_tile_row256<SWIGLU>(warp_n, r) + group, a.half) *
                               row_bytes) & 15u);

    float acc[4][8][4] = {};
    load_stage256<GATHER, SWIGLU>(0, 0, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb,
                                  a.half);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage256<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst,
                                          w_src, row_bytes, rb, a.half);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (live) {
            const int stage = kt & 1;
            const uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage + warp_m * kAStage;
            const uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
                unsigned b0[8], b1[8], sb[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int sr = b_tile_row256<SWIGLU>(warp_n, r) + group;
                    // the row's k-tile sits at its source address's offset in its 16-byte chunk (a k-tile is 72 bytes)
                    const uint8_t* p = bs + sr * kBRowStride256 + ((row_shift[r] + 8 * kt) & 15) + s * 36;
                    b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                    b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                    unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                    sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                    unsigned af[4][4], asc[4];
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        const int row = mt * 16 + a_row;
                        ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                    smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                        for (int r = 0; r < 8; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
                }
            }
        }
        if (has_next) __syncthreads();
    }
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (SWIGLU && a.dst_f16) {
                uint16_t* out = a.dst_f16 + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half2 h2 = __floats2half2_rn(
                        flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                        flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else if (SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (a.dst_f16) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                uint16_t* out = a.dst_f16 + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const __half2 h2 = __floats2half2_rn(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

__global__ void tails_kernel(GemmArgs a, size_t off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) ((float4*) dst)[j] = *(const float4*) (a.blob[j] + off);
}

// ----------------------------------------------------------------- host-sync-free flat NVFP4 batch

struct BatchGemmArgs {
    const uint8_t* blob[kMaxBatch];
    size_t w_off;
    int w_cols, half, n;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;
    uint16_t* dst_bf16;
    float* dst;
    int64_t ld_dst;
    size_t tail_off;
};

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void batch_gemm_kernel(const BatchGemmArgs a) {
    constexpr int TM = 1, NS = stages<TM>();
    const int b0 = a.blk_off[0], b_end = a.blk_off[a.n];
    const int y = b0 + (int) blockIdx.y;
    if (y >= b_end) return;

    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                           row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                           a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as = smem + stage * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned b0r[4], b1r[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0r[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1r[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            unsigned af[4][4], asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0r[r], b1r[r], asc[mt], sb[r]);
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if constexpr (SWIGLU) {
                uint16_t* out = a.dst_bf16 + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail);
                    const float v1 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail);
                    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&bf2);
                }
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// Single-pass BF16 -> FP4 quantizer for cols = 640 or 512 (NBL = 2 or 1): reads each row once into registers (half the traffic of FP32
// and no second global load), placing tiles directly at tile_off[lo] for rows [bounds[0], bounds[n]).
template <int kCols>
__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                         const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                         float* __restrict__ gs) {
    constexpr int kNb = kCols / 16, kNkt = kCols / kKTile, kNbl = (kNb + 31) / 32;
    const int64_t r0 = bounds[0], r1 = bounds[n];
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t warp_stride = (int64_t) gridDim.x * (blockDim.x >> 5);
    for (int64_t r = r0 + warp_id; r < r1; r += warp_stride) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        const int64_t tile = pos / kTileTokens;
        const int rr = (int) (pos % kTileTokens);
        const uint16_t* xr = x + r * kCols;

        float xv[kNbl][16];
        float bm[kNbl];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            float m = 0.0f;
            if (b < kNb) {
                const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
                const uint4 u0 = p[0], u1 = p[1];
                const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[q]));
                    xv[i][2 * q] = f2.x;
                    xv[i][2 * q + 1] = f2.y;
                    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
            bm[i] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (lane == 0) gs[pos] = g;
        const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
        uint8_t* tbase = a4 + tile * ((int64_t) kNkt * kAStage);
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            if (b >= kNb) continue;
            const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
            const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
            const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
            uint32_t w[2];
            e2m1_block(xv[i], inv, w);
            const int kt = b / 8, lb = (b % 8) * 8;
            uint8_t* ktp = tbase + (int64_t) kt * kAStage;
            *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
            ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        }
    }
}

template <bool GATHER, bool SWIGLU> void launch_batch(const BatchGemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(batch_gemm_kernel<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                smem_bytes<1>()), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    batch_gemm_kernel<GATHER, SWIGLU><<<grid, kThreads, smem_bytes<1>(), s>>>(a);
    ck(cudaGetLastError(), "batch_gemm");
}


// ------------------------------------------------------------------- TMA expert batch (Qwen4-35B-A3B widths)
// The schedule of NInfer's shape-specialised NVFP4 expert kernel (h2048_i512_e256_k8, src/ops/moe/kernels/cuda/
// block_scaled/nvfp4/rtx5090/tma.cuh and h2048_tma.cu): a producer warp beside eight consumer warps over a two-stage
// mbarrier full/empty pipeline, the weight tile by TMA (K 256 a stage), persistent blocks that walk the layer's tiles
// with the producer running ahead into the next tile while the consumers store the last, the gate/up tile 128 tokens
// x 64 gate rows x the same 64 up rows, the down tile 128 tokens x 128 rows leaving through a per-warp staging tile.
// Adapted to the pack: a weight row's stage is four in-place NVFP4 blocks (scales then codes, 144 bytes, one TMA box
// per row run, one tensor map per expert), the activations are the token planes (gathered per row by cp.async) and the
// tiled H planes, and every output keeps the plain kernels' MMA chain over K, so the products are the same bits.
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
namespace tma {

constexpr int kStep = 256;                      // K values a stage
constexpr int kStepBytes = kStep / 64 * 36;     // a weight row's four blocks of one stage
constexpr int kStages = 2;

constexpr int kGateTiles = 3;   // 64-token tiles a gate/up block (the down keeps two)

template <bool GATE> struct Shape {
    static constexpr int bt = GATE ? kGateTiles : 2;   // 64-token tiles a block
    static constexpr int kCols = bt * kTileTokens;     // tokens a block
    static constexpr int kAStageBytes = 2 * bt * kAStage;   // [k-tile of the stage][token tile][4608]
    static constexpr int features = GATE ? 64 : 128;   // weight rows per branch
    static constexpr int branches = GATE ? 2 : 1;
    static constexpr int row_warps = GATE ? 2 : 4, token_warps = GATE ? kGateTiles * 2 : 2;
    static constexpr int warps = row_warps * token_warps, threads = (warps + 1) * 32;
    static constexpr int warp_cols = kCols / token_warps, warp_feat = features / row_warps;
    static constexpr int mt = warp_cols / 16, nt = warp_feat / 8;
    static constexpr int b_bytes = branches * features * kStepBytes;
    // GATE: the stage's token scales [token][16] (one 16-byte read a row), after the weights
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int stage = kAStageBytes + b_bytes + s_bytes;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 16 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
};

// The maps as kernel-argument bytes at the 64-byte boundary the hardware needs: CUtensorMap's own alignment is stricter
// than a by-value argument can carry on every host compiler (MSVC)
struct alignas(64) MapBytes {
    unsigned long long w[16];
};
static_assert(sizeof(MapBytes) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

struct Maps {
    MapBytes w[kMaxBatch];
};
static_assert(sizeof(CUtensorMap) == 16 * sizeof(unsigned long long), "a map slot is the descriptor's size");

struct Args {
    const uint8_t* blob[kMaxBatch];
    int n, rows, half, k;
    const uint8_t* a4;      // GATE: token codes; down: tiled H planes
    const uint8_t* a4s;     // GATE: token scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;     // the down's two-tile blocks
    const int32_t* blk_gate;    // the gate/up's blocks of kGateTiles tiles
    const int32_t* ids;
    uint16_t* h;
    float* dm;
    int64_t ld;
    size_t tail_off;
    uint16_t* dm16;           // down: BF16 rows, else FP32 rows in dm
};

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// A stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

template <bool GATE>
__global__ __launch_bounds__(Shape<GATE>::threads, 1) void kernel(const __grid_constant__ Maps maps,
                                                                  const __grid_constant__ Args a) {
    using S = Shape<GATE>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = GATE ? a.blk_gate : a.blk_off;
    const int b0 = bo[0];
    const int tasks = (bo[a.n] - b0) * row_tiles;
    if ((int) blockIdx.x >= tasks) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * S::stage + S::epi);
    uint64_t* empty = full + kStages;
    const int steps = a.k / kStep;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, 33);   // the producer's 32 cp.async arrivals and the TMA bytes' arrival
            mbar_init(empty + s, S::warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // task -> expert j, its block tp, the row tile rb (row tiles of one block run together: they share its activations)
    auto job = [&](int task, int& j, int& tp, int& rb) {
        const int y = b0 + task / row_tiles;
        rb = task % row_tiles;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - bo[lo];
    };
    const size_t tile_stride = (size_t) (a.k / kKTile) * kAStage;

    if (warp == 0) {   // producer
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, tp, rb;
            job(task, j, tp, rb);
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
            const CUtensorMap* wm = reinterpret_cast<const CUtensorMap*>(&maps.w[j]);
            // GATE: a lane pair copies whole 32-byte sectors of a row's codes (row (lane >> 1) + 16 i, the lane's
            // 16-byte half lane & 1); a lane copies the scales of row lane + 32 i
            int ctok[S::bt * 4] = {};
            const uint8_t* scale[S::bt * 2] = {};
            const uint8_t* a_src = nullptr;
            if constexpr (GATE) {
                // a padded row reads the block's first token: its outputs are never stored
#pragma unroll
                for (int i = 0; i < S::bt * 4; ++i) {
                    const int r = (lane >> 1) + 16 * i;
                    ctok[i] = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                }
#pragma unroll
                for (int i = 0; i < S::bt * 2; ++i) {
                    const int r = lane + 32 * i;
                    const int tok = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                    scale[i] = a.a4s + (size_t) tok * (size_t) (a.k / 16);
                }
            } else {
                a_src = a.a4 + (size_t) (a.tile_off[j] + S::bt * tp) * tile_stride;
            }
            for (int kt = 0; kt < steps; ++kt, ++step) {
                const int stage = step % kStages;
                mbar_wait(empty + stage, ((step / kStages) & 1) ^ 1);
                uint8_t* as = smem + stage * S::stage;
                uint8_t* bs = as + S::kAStageBytes;
                if (lane == 0) {
                    mbar_expect_tx(full + stage, S::b_bytes);
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
                        tma_load_2d(bs + b * S::features * kStepBytes, wm, kt * kStepBytes,
                                    (b ? a.half : 0) + rb * S::features, full + stage);
                }
                if constexpr (GATE) {
                    // a row's code bytes of the stage as four sectors: sector v holds 16-byte chunks 2 (v % 2) and 2 (v % 2) + 1 of k-tile v / 2
#pragma unroll
                    for (int i = 0; i < S::bt * 4; ++i) {
                        const int r = (lane >> 1) + 16 * i;
                        if (r >= ntiles * kTileTokens) continue;
                        const int q = r % kTileTokens;
                        const uint8_t* src = a.a4 + (size_t) ctok[i] * (size_t) (a.k / 2) + (size_t) kt * (kStep / 2) + 16 * (lane & 1);
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const int u = v >> 1, c = 2 * (v & 1) + (lane & 1);
                            uint8_t* dst = as + (u * S::bt + r / kTileTokens) * kAStage;
                            cp_async16(dst + q * 64 + ((c ^ ((q >> 1) & 3)) << 4), src + 32 * v);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < S::bt * 2; ++i) {
                        const int r = lane + 32 * i;
                        if (r < ntiles * kTileTokens) cp_async16(bs + S::b_bytes + r * 16, scale[i] + (size_t) kt * 16);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int ka = 2 * kt + u;
                        for (int c = lane; c < ntiles * (kAStage / 16); c += 32) {
                            const int tt = c / (kAStage / 16), off = c % (kAStage / 16);
                            cp_async16(as + (u * S::bt + tt) * kAStage + 16 * off,
                                       a_src + tt * tile_stride + (size_t) ka * kAStage + 16 * off);
                        }
                    }
                }
                cp_arrive(full + stage);
            }
        }
        return;
    }

    // consumers
    const int cw = warp - 1, warp_m = cw / S::row_warps, warp_n = cw % S::row_warps;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int col_begin = warp_m * S::warp_cols;
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, tp, rb;
        job(task, j, tp, rb);
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
            mbar_wait(full + stage, (step / kStages) & 1);
            if (col_begin < columns) {
                const uint8_t* as0 = smem + stage * S::stage;
                const uint8_t* bs = as0 + S::kAStageBytes;
#pragma unroll
                for (int hh = 0; hh < kStep / 64; ++hh) {
                    const int u = hh >> 1, s = hh & 1;
                    unsigned af[S::mt][4], asc[S::mt];
#pragma unroll
                    for (int m = 0; m < S::mt; ++m) {
                        const int base = col_begin + m * 16;
                        if (base >= columns) continue;
                        const uint8_t* as = as0 + (u * S::bt + base / kTileTokens) * kAStage;
                        const int q0 = base % kTileTokens, row = q0 + a_row;
                        ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3], smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        if constexpr (GATE) asc[m] = *(const uint32_t*) (bs + S::b_bytes + (base + sfa_row) * 16 + u * 8 + 4 * s);
                        else asc[m] = *(const uint32_t*) (as + kACodeBytes + (q0 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
#pragma unroll
                        for (int n = 0; n < S::nt; ++n) {
                            const uint8_t* p = bs + (b * S::features + warp_n * S::warp_feat + n * 8 + group) * kStepBytes + hh * 36;
                            const unsigned w0 = *(const uint32_t*) (p + 4 + 4 * tig);
                            const unsigned w1 = *(const uint32_t*) (p + 20 + 4 * tig);
                            // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                            const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                            const unsigned sb = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
#pragma unroll
                            for (int m = 0; m < S::mt; ++m)
                                if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[m], w0, w1, asc[m], sb);
                        }
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + stage);
        }
        if (col_begin >= columns) continue;
        if constexpr (GATE) {
            const float4 tail = *(const float4*) (a.blob[j] + a.tail_off);
#pragma unroll
            for (int m = 0; m < S::mt; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int col = col_begin + m * 16 + group + 8 * p;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const float g = a.gs[a.ids[row]];
                    uint16_t* out = a.h + row * a.ld + rb * S::features + warp_n * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n) {
                        const float v0 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p], g), __fmul_rn(acc[m][1][n][2 * p], g), tail);
                        const float v1 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p + 1], g), __fmul_rn(acc[m][1][n][2 * p + 1], g), tail);
                        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(out + 8 * n) = *reinterpret_cast<const uint32_t*>(&bf2);
                    }
                }
        } else {
            // one warp stages 16 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 16 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                const int base = col_begin + m * 16;
                if (base >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int fc = group + 8 * p, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                }
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 16 * (S::warp_feat / 4); idx += 32) {
                    const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                    const int col = base + lc;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const int f = rb * S::features + warp_n * S::warp_feat + r4;
                    const float4 v = *reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4);
                    if (a.dm16) {
                        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(a.dm16 + row * a.ld + f) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
                    } else {
                        *reinterpret_cast<float4*>(a.dm + row * a.ld + f) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// cuGetErrorName through the same entry-point query as the encoder: the engine links the CUDA runtime, not
// libcuda, so a direct driver call would add a link dependency this file does not have
using ErrorNameFn = CUresult (*)(CUresult, const char**);
ErrorNameFn error_name_fn() {
    static const ErrorNameFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuGetErrorName", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (ErrorNameFn) nullptr;
        }
        return reinterpret_cast<ErrorNameFn>(q);
    }();
    return f;
}

// widths the TMA kernels take: whole stages, 16-byte weight rows
bool fits(int n_embd, int ff) { return n_embd % kStep == 0 && ff % kStep == 0 && ff % 64 == 0 && n_embd % 128 == 0; }

// One product of the batch: the weight matrix at blob + w_off of map_rows rows of k values
template <bool GATE> void launch(const Args& a, int map_rows, size_t w_off, int64_t total_rows, cudaStream_t s) {
    using S = Shape<GATE>;
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "prefill fp4: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    static thread_local Maps maps;
    const uint64_t row_bytes = (uint64_t) a.k / 64 * 36;
    for (int j = 0; j < a.n; ++j) {
        const uint8_t* base = a.blob[j] + w_off;
        if (((uintptr_t) base & 15u) != 0) {
            basalt::log::error("basalt", "prefill fp4: an expert matrix is not 16-byte aligned");
            std::exit(1);
        }
        const cuuint64_t dim[2] = {row_bytes, (cuuint64_t) map_rows}, str[1] = {row_bytes};
        const cuuint32_t box[2] = {(cuuint32_t) kStepBytes, (cuuint32_t) S::features}, es[2] = {1, 1};
        const CUresult enc = f(reinterpret_cast<CUtensorMap*>(&maps.w[j]), CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
              GATE ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (enc != CUDA_SUCCESS) {
            // the code separates a sticky device error (an earlier fault wearing this label) from an argument failure
            const ErrorNameFn en = error_name_fn();
            const char* name = nullptr;
            if (en != nullptr) (void) en(enc, &name);
            basalt::log::error("basalt", "prefill fp4: expert tensor map failed (%s %d)", name != nullptr ? name : "?", (int) enc);
            core::end_engine(1);
        }
    }
    static std::atomic<int> sms[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        ck(cudaFuncSetAttribute(kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem), "smem");
        int c = 0;
        ck(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev), "sm count");
        sms[dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = max_blocks(total_rows, a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[dev].load(std::memory_order_acquire));
    kernel<GATE><<<grid, S::threads, S::smem, s>>>(maps, a);
    ck(cudaGetLastError(), "tma expert gemm");
}

}  // namespace tma

}  // namespace

bool tma_fits(int n_embd, int ff) { return tma::fits(n_embd, ff); }

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    plan_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    if (n <= 0 || n > 1024) { basalt::log::error("basalt", "prefill fp4: %d experts to plan", n); std::exit(1); }
    plan_blocks_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, tma::kGateTiles);
    ck(cudaGetLastError(), "plan blocks");
}

void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 1152) quantize_kernel<3, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else if (cols == 704) quantize_kernel<2, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else { basalt::log::error("basalt", "prefill fp4: %lld columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 2048) quantize_kernel<4, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_kernel<1, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 640) quantize_kernel<2, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 5120) quantize_kernel<10, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 17408) quantize_kernel<34, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { basalt::log::error("basalt", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize");
}

void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 1152 || cols == 1536) quantize_f16_kernel<3><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_f16_kernel<1><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { basalt::log::error("basalt", "prefill fp4: %lld fp16 columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize_f16");
}

void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 2560) quantize_kernel<5, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { basalt::log::error("basalt", "prefill fp4: %lld FP16 token columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens f16");
}

size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 2304) quantize_kernel<5, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2048) quantize_kernel<4, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2816) quantize_kernel<6, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 1536) quantize_kernel<3, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else { basalt::log::error("basalt", "prefill fp4: %lld token columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 512) quantize_kernel<1, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 640) quantize_kernel<2, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { basalt::log::error("basalt", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens");
}

void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}

// the shared-memory opt-in is per device and per kernel (a layer split runs these on several, from different threads)
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false> void launch(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU, FLAT, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                smem_bytes<TWO ? 2 : 1>()), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel<GATHER, SWIGLU, FLAT, TWO><<<grid, kThreads, smem_bytes<TWO ? 2 : 1>(), s>>>(a);
    ck(cudaGetLastError(), "gemm");
}
template <bool GATHER, bool SWIGLU> void launch256(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel_256<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel_256<GATHER, SWIGLU><<<grid, kThreads, kSmem256, s>>>(a);
    ck(cudaGetLastError(), "gemm256");
}

void run(const Product& p, void* stream) {
    if (p.base || p.blobs) {   // a layer's experts in one launch
        if (p.n <= 0 || p.blocks <= 0) return;
        if ((p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: a layer's experts need blk_off and token rows with the gate");
            std::exit(1);
        }
        const bool wide = p.two && p.w_rows % kRows256 == 0;
        if (p.w_cols % 64 || (!wide && (p.w_cols / 64 * 36) % 8)) {
            basalt::log::error("basalt", "prefill fp4: %lld weight columns (whole 64-value blocks; the 128-row tiles take 8-byte rows)",
                               (long long) p.w_cols);
            std::exit(1);
        }
        GemmArgs a{};
        a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
        a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.dst_f16 = p.dst_f16; a.ld_dst = p.ld_dst;
        a.tail_off = p.tail_off;
        a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) ((p.two ? 2 : 1) * p.w_cols / 2) : nullptr;
        a.base = p.base; a.stride = p.stride; a.blobs = p.blobs; a.blk_off = p.blk_off; a.n = p.n; a.dst_ids = p.dst_ids;
        a.cg = p.gate_softcap; a.cu = p.up_softcap; a.swiglu_limit = p.swiglu_limit; a.gelu = p.gelu;
        const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) p.blocks, 1);
        if (p.two) {
            if (wide) {
                const dim3 grid256((unsigned) (p.w_rows / kRows256), (unsigned) p.blocks, 1);
                if (p.swiglu) launch256<true, true>(a, grid256, (cudaStream_t) stream);
                else launch256<false, false>(a, grid256, (cudaStream_t) stream);
            } else {
                if (p.swiglu) launch<true, true, true, true>(a, grid, (cudaStream_t) stream);
                else launch<false, false, true, true>(a, grid, (cudaStream_t) stream);
            }
        } else if (p.swiglu) launch<true, true, true>(a, grid, (cudaStream_t) stream);
        else launch<false, false, true>(a, grid, (cudaStream_t) stream);
        return;
    }
    if (p.n <= 0 || p.max_rows <= 0) return;
    if ((p.ids != nullptr) != p.swiglu || p.gelu || p.w_cols % kKTile) {
        basalt::log::error("basalt", "prefill fp4: token rows go with the SwiGLU output only (whole k-tiles, no GELU)");
        std::exit(1);
    }
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
    a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.ld_dst = p.ld_dst;
    a.tail_off = p.tail_off;
    a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) (p.w_cols / 2) : nullptr;
    const int block_rows = kBlockTiles * kTileTokens;
    const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) ((p.max_rows + block_rows - 1) / block_rows),
                    (unsigned) p.n);
    if (p.swiglu) launch<true, true>(a, grid, (cudaStream_t) stream);
    else launch<false, false>(a, grid, (cudaStream_t) stream);
}

int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}

void run_experts(const Group& g, int i0, int n, void* stream) {
    const int kN = g.n_embd, kFF = g.ff;
    if (kN <= 0 || kFF <= 0) { basalt::log::error("basalt", "prefill fp4: the group names no expert widths"); std::exit(1); }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0], nr = bh[n] - r0;
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;   // gate/up from the token planes, straight to this run's H rows
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst = g.h - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);   // this run's own row bounds
    plan(g.rel, n, g.toh, stream);
    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, kFF, kFF, nr, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = g.gsh; dn.bounds = g.rel; dn.tile_off = g.toh;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}

int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}

void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch) {
        basalt::log::error("basalt", "prefill fp4: batch of %d experts exceeds %d", b.n, kMaxBatch);
        std::exit(1);
    }
    const int kN = b.n_embd, kFF = b.ff;
    if (kN <= 0 || kFF <= 0) { basalt::log::error("basalt", "prefill fp4: the batch names no expert widths"); std::exit(1); }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t blocks = max_blocks(b.total_rows, b.n);
    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);

    if (tma_fits(kN, kFF)) {
        tma::Args a{};
        for (int j = 0; j < b.n; ++j) a.blob[j] = b.blob[j];
        a.n = b.n; a.bounds = b.bounds; a.tile_off = b.tile_off; a.blk_off = b.blk_off; a.blk_gate = b.blk_gate; a.ids = b.ids;
        a.rows = kFF; a.half = kFF; a.k = kN;
        a.a4 = (const uint8_t*) b.a4x;
        a.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
        a.gs = b.gsx; a.h = b.h_bf16; a.ld = kFF; a.tail_off = b.tail_off;
        tma::launch<true>(a, 2 * kFF, 0, b.total_rows, s);
        if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        ck(cudaGetLastError(), "quantize_bf16");
        a.rows = kN; a.half = 0; a.k = kFF;
        a.a4 = (const uint8_t*) b.a4h; a.a4s = nullptr; a.gs = b.gsh; a.h = nullptr; a.dm = b.dm; a.ld = kN;
        a.dm16 = b.dm16;
        tma::launch<false>(a, kN, b.down_off, b.total_rows, s);
        return;
    }

    BatchGemmArgs gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0; gu.w_cols = kN; gu.half = kFF; gu.n = b.n;
    gu.a4 = (const uint8_t*) b.a4x;
    gu.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
    gu.gs = b.gsx;
    gu.bounds = b.bounds; gu.tile_off = b.tile_off; gu.blk_off = b.blk_off;
    gu.ids = b.ids;
    gu.dst_bf16 = b.h_bf16; gu.ld_dst = kFF; gu.tail_off = b.tail_off;
    launch_batch<true, true>(gu, dim3((unsigned) (2 * kFF / kRowsPerBlock), (unsigned) blocks, 1), s);

    if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    ck(cudaGetLastError(), "quantize_bf16");

    BatchGemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off; dn.w_cols = kFF; dn.half = kN / 2; dn.n = b.n;
    dn.a4 = (const uint8_t*) b.a4h; dn.gs = b.gsh;
    dn.bounds = b.bounds; dn.tile_off = b.tile_off; dn.blk_off = b.blk_off;
    dn.dst = b.dm; dn.ld_dst = kN;
    launch_batch<false, false>(dn, dim3((unsigned) (kN / kRowsPerBlock), (unsigned) blocks, 1), s);
}

void warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, rebase_kernel);
    (void) cudaGetLastError();
}
}  // namespace basalt::prefill::fp4
#endif  // BASALT_BACKEND_HIP
