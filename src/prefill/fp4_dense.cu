// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x 256 tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp4_dense.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/silu.cuh"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace basalt::prefill::fp4_dense {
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
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__host__ __device__ __forceinline__ size_t act_scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols / 2 + 15) & ~size_t(15);
}
__host__ __device__ __forceinline__ int64_t act_scale_idx(int64_t t, int64_t g, int64_t cols) {
    return ((t / 256) * (cols / 256) + g / 16) * 4096 + (t & 255) * 16 + (g & 15);
}

template <class T, bool UseRms, bool HasRowmax, bool StaticScale = false>
__global__ void fp4_quantize_kernel(const T* __restrict__ x, const float* __restrict__ w, float eps,
                                    const float* __restrict__ rowmax, int64_t rows, int64_t cols, int64_t ld,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                    float* __restrict__ gs, T* __restrict__ xn) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const T* xr = x + r * ld;

    float inv_rms = 1.0f;
    if constexpr (UseRms) {
        float ss = 0.0f;
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
            ss += v * v;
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
        inv_rms = sm[0];
    }

    float gscale = 0.0f;
    if constexpr (StaticScale) {
        gscale = *rowmax;
    } else {
        float rmax = 0.0f;
        if constexpr (HasRowmax) {
            rmax = rowmax[r];
        } else {
            for (int64_t c = tid; c < cols; c += blockDim.x) {
                float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
                if constexpr (UseRms) {
                    v = v * inv_rms * w[c];
                    if (xn) {
                        if constexpr (std::is_same_v<T, float>) xn[r * cols + c] = v;
                        else xn[r * cols + c] = basalt::kernels::bf16_from_f32(v);
                    }
                }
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
            rmax = sm[0];
        }
        gscale = rmax / (6.0f * 448.0f);
    }
    if (tid == 0) gs[r] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int64_t c = g * 16 + j;
            float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
            if constexpr (UseRms) v = v * inv_rms * w[c];
            vals[j] = v;
            gmax = fmaxf(gmax, fabsf(v));
        }
        const uint8_t sb = f32_to_ue4m3(gmax * inv_6g);
        scales[act_scale_idx(r, g, cols)] = sb;
        const float s = ue4m3_to_f32(sb) * gscale;
        const float inv_s = (s > 0.0f) ? 1.0f / s : 0.0f;
        uint8_t* dst_c = codes + r * (cols / 2) + g * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv_s);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv_s);
            dst_c[j] = (uint8_t)((hi << 4) | lo);
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define FP4_WMMA_GFX12 1
using fp4_frag = _Float16 __attribute__((ext_vector_type(8)));
#else
using fp4_frag = _Float16 __attribute__((ext_vector_type(16)));
#endif
using fp4_v8f32 = float __attribute__((ext_vector_type(8)));
using fp4_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ fp4_frag load_wmma_frag(const _Float16* row_ptr, int lane) {
    fp4_frag v;
#if defined(FP4_WMMA_GFX12)
    __builtin_memcpy(&v, row_ptr + (lane >> 4) * 8, 16);
#else
    __builtin_memcpy(&v, row_ptr, 32);
#endif
    return v;
}

__device__ __forceinline__ void wmma_f16_16x16x16(fp4_v8f32& acc, fp4_frag va, fp4_frag vb) {
#if defined(FP4_WMMA_GFX12)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
#else
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
#endif
}

__device__ __forceinline__ int wmma_m_row(int i, int lane) {
#if defined(FP4_WMMA_GFX12)
    return (lane >> 4) * 8 + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ fp4_f16x2 e2m1_pair_f16x2(uint32_t b) {
    // v_perm_b32 maps both 3-bit E2M1 magnitudes directly to FP16 high bytes (low bytes = 0x00 via sel=0x0C).
    const uint32_t sel = 0x000C000Cu | ((b & 0x07u) << 8) | ((b & 0x70u) << 20);
    const uint32_t pk = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
                      | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    fp4_f16x2 res;
    __builtin_memcpy(&res, &pk, 4);
    return res;
}

__device__ __forceinline__ fp4_f16x2 ue4m3_to_f16x2_2m8(uint32_t s) {
    // Bit-exact 2-op unsigned E4M3 (0..0x7F, bias 7) -> 2^-8 * packed FP16x2 (bias 15).
    // Both normal and subnormal UE4M3 map identically; every E2M1 * (2^-8 * UE4M3) product
    // stays exact in IEEE FP16 (min nonzero 2^-18, max 10.5). Epilogue folds * 65536.0f.
    const uint32_t h  = (s & 0x7Fu) << 7;
    const uint32_t h2 = h | (h << 16);
    fp4_f16x2 res;
    __builtin_memcpy(&res, &h2, 4);
    return res;
}

__device__ __forceinline__ void unpack_fp4_16_to_f16_swz(uint64_t packed, uint8_t scale_bits, uint4* row_u4, int g_sub,
                                                         int row_id) {
    const fp4_f16x2 vs = ue4m3_to_f16x2_2m8(scale_bits);
    const uint32_t lo = static_cast<uint32_t>(packed);
    const uint32_t hi = static_cast<uint32_t>(packed >> 32);
    fp4_f16x2 out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = i * 8;
        out[i]     = e2m1_pair_f16x2((lo >> s) & 0xFFu) * vs;
        out[4 + i] = e2m1_pair_f16x2((hi >> s) & 0xFFu) * vs;
    }
    uint4 v0, v1;
    __builtin_memcpy(&v0, out, 16);
    __builtin_memcpy(&v1, out + 4, 16);
    const int sw = row_id & 7;
    row_u4[(g_sub * 2) ^ sw]     = v0;
    row_u4[(g_sub * 2 + 1) ^ sw] = v1;
}

__device__ __forceinline__ void zero_16_f16_swz(uint4* row_u4, int g_sub, int row_id) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int sw = row_id & 7;
    row_u4[(g_sub * 2) ^ sw]     = z;
    row_u4[(g_sub * 2 + 1) ^ sw] = z;
}

__device__ __forceinline__ fp4_frag load_wmma_frag_swz(const uint4* row_u4, int ks, int row_id, int lane) {
    const int sw = row_id & 7;
    fp4_frag f;
#if defined(FP4_WMMA_GFX12)
    const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ sw];
    __builtin_memcpy(&f, &v, 16);
#else
    uint4 v[2];
    v[0] = row_u4[(ks * 2) ^ sw];
    v[1] = row_u4[(ks * 2 + 1) ^ sw];
    __builtin_memcpy(&f, v, 32);
#endif
    return f;
}

// Dual-arch (gfx11 / gfx12) FP16 WMMA NVFP4 GEMM:
// Every E2M1 x UE4M3 product is an exact normal FP16 value (max 2688, min nonzero 2^-10, <=5 mantissa bits).
// 256 threads (8 warps = 4x2), 128 tokens (BM) x 128 weight rows (BN), BK = 64 (4 scale groups) with register prefetch.
// LD_S = 64 (8 uint4s/row) with XOR-8 swizzle: exact 32 KiB LDS (2 blocks/CU), 100% bank-conflict-free ds_read_b128,
// 2x fewer __syncthreads(), and 4 consecutive threads/row (32B coalesced HBM loads).
template <int Mode>  // 0=f32 store, 1=f32 add, 2=bf16 store, 3=bf16 add
__global__ __launch_bounds__(256, 2) void fp4_product_hip_kernel(
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales, const float* __restrict__ w_scale,
    int64_t rows, int64_t K, const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
    const float* __restrict__ gs, int64_t tokens, void* __restrict__ dst, int64_t ld) {
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];

    // Swizzle tile order in 8-wide row groups to maximize MALL/L2 reuse of A and W tiles.
    constexpr int kGroupY = 8;
    const int num_x = (int) gridDim.x;
    const int num_y = (int) gridDim.y;
    const int linear = (int) blockIdx.y * num_x + (int) blockIdx.x;
    const int group_size = kGroupY * num_x;
    const int group_id = linear / group_size;
    const int first_y = group_id * kGroupY;
    const int group_y = min(num_y - first_y, kGroupY);
    const int rem = linear - group_id * group_size;
    const int by = first_y + (rem % group_y);
    const int bx = rem / group_y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;   // wm = 0..3 (4x32=128), wn = 0..1 (2x64=128)
    const int64_t t0 = (int64_t) bx * 128;
    const int64_t r0 = (int64_t) by * 128;

    const int l_row0 = tid >> 2;          // 0..63 (4 threads per row = 32B coalesced)
    const int l_row1 = l_row0 + 64;       // 64..127
    const int l_sub  = tid & 3;           // 0..3 (scale group within BK=64)
    const int64_t gt0 = t0 + l_row0, gt1 = t0 + l_row1;
    const int64_t gr0 = r0 + l_row0, gr1 = r0 + l_row1;
    const bool vt0 = gt0 < tokens, vt1 = gt1 < tokens;
    const bool vr0 = gr0 < rows,   vr1 = gr1 < rows;
    const int64_t k_half = K >> 1;
    const int ng = (int)(K >> 4);
    const uint8_t* a_row0 = a_codes + gt0 * k_half;
    const uint8_t* a_row1 = a_codes + gt1 * k_half;
    const uint8_t* w_row0 = w_codes + gr0 * k_half;
    const uint8_t* w_row1 = w_codes + gr1 * k_half;
    const uint8_t* a_sc0 = a_scales + ((gt0 >> 8) * (K >> 8)) * 4096 + (gt0 & 255) * 16;
    const uint8_t* a_sc1 = a_scales + ((gt1 >> 8) * (K >> 8)) * 4096 + (gt1 & 255) * 16;
    const uint8_t* w_sc0 = w_scales + ((gr0 >> 7) * (K >> 6)) * 512 + (((gr0 & 31) * 4 + ((gr0 >> 5) & 3)) * 4);
    const uint8_t* w_sc1 = w_scales + ((gr1 >> 7) * (K >> 6)) * 512 + (((gr1 & 31) * 4 + ((gr1 >> 5) & 3)) * 4);

    fp4_v8f32 acc[2][4];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            acc[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint64_t pa0 = 0, pa1 = 0, pw0 = 0, pw1 = 0;
    uint8_t sa0 = 0, sa1 = 0, sw0 = 0, sw1 = 0;
    auto prefetch = [&](int g0) {
        const int g = g0 + l_sub;
        if (g < ng) {
            const int64_t off = (int64_t)g * 8;
            const int a_si = (g >> 4) * 4096 + (g & 15);
            const int w_si = (g >> 2) * 512 + (g & 3);
            if (vt0) { pa0 = *reinterpret_cast<const uint64_t*>(a_row0 + off); sa0 = a_sc0[a_si]; }
            if (vt1) { pa1 = *reinterpret_cast<const uint64_t*>(a_row1 + off); sa1 = a_sc1[a_si]; }
            if (vr0) { pw0 = *reinterpret_cast<const uint64_t*>(w_row0 + off); sw0 = w_sc0[w_si]; }
            if (vr1) { pw1 = *reinterpret_cast<const uint64_t*>(w_row1 + off); sw1 = w_sc1[w_si]; }
        }
    };

    if (0 < ng) prefetch(0);
#pragma unroll 1
    for (int g0 = 0; g0 < ng; g0 += 4) {
        const bool valid_g = (g0 + l_sub) < ng;
        if (vt0 && valid_g) unpack_fp4_16_to_f16_swz(pa0, sa0, sa[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sa[l_row0], l_sub, l_row0);
        if (vt1 && valid_g) unpack_fp4_16_to_f16_swz(pa1, sa1, sa[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sa[l_row1], l_sub, l_row1);
        if (vr0 && valid_g) unpack_fp4_16_to_f16_swz(pw0, sw0, sw[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sw[l_row0], l_sub, l_row0);
        if (vr1 && valid_g) unpack_fp4_16_to_f16_swz(pw1, sw1, sw[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sw[l_row1], l_sub, l_row1);

        __syncthreads();
        if (g0 + 4 < ng) prefetch(g0 + 4);

        const int l16 = lane & 15;
        const int ma0 = wm * 32 + l16, ma1 = ma0 + 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const fp4_frag va0 = load_wmma_frag_swz(sa[ma0], ks, ma0, lane);
            const fp4_frag va1 = load_wmma_frag_swz(sa[ma1], ks, ma1, lane);
            const int wr0 = wn * 64 + l16;
            const int wr1 = wr0 + 16;
            const int wr2 = wr0 + 32;
            const int wr3 = wr0 + 48;
            fp4_frag vb0 = load_wmma_frag_swz(sw[wr0], ks, wr0, lane);
            fp4_frag vb1 = load_wmma_frag_swz(sw[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(acc[0][0], va0, vb0);
            wmma_f16_16x16x16(acc[1][0], va1, vb0);
            vb0 = load_wmma_frag_swz(sw[wr2], ks, wr2, lane);
            wmma_f16_16x16x16(acc[0][1], va0, vb1);
            wmma_f16_16x16x16(acc[1][1], va1, vb1);
            vb1 = load_wmma_frag_swz(sw[wr3], ks, wr3, lane);
            wmma_f16_16x16x16(acc[0][2], va0, vb0);
            wmma_f16_16x16x16(acc[1][2], va1, vb0);
            wmma_f16_16x16x16(acc[0][3], va0, vb1);
            wmma_f16_16x16x16(acc[1][3], va1, vb1);
#if !defined(FP4_WMMA_GFX12)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if (g0 + 4 < ng) __syncthreads();
    }

    const float ws = (*w_scale) * 65536.0f;
    const int l16 = lane & 15;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = wm * 32 + tm * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + m_base + wmma_m_row(i, lane);
            if (t >= tokens) continue;
            const float scale = gs[t] * ws;
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                const int64_t r = r0 + wn * 64 + tn * 16 + l16;
                if (r >= rows) continue;
                const float v = acc[tm][tn][i] * scale;
                const int64_t idx = t * ld + r;
                if constexpr (Mode == 0) reinterpret_cast<float*>(dst)[idx] = v;
                else if constexpr (Mode == 1) reinterpret_cast<float*>(dst)[idx] += v;
                else if constexpr (Mode == 2) reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
                else {
                    auto* p = reinterpret_cast<uint16_t*>(dst) + idx;
                    *p = basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(*p) + v);
                }
            }
        }
    }
}

template <bool OutF32 = false>
__global__ __launch_bounds__(256, 2) void fp4_swiglu_hip_kernel(
    const uint8_t* __restrict__ wg_c, const uint8_t* __restrict__ wg_s, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu_c, const uint8_t* __restrict__ wu_s, const float* __restrict__ su,
    int64_t rows, int64_t K, const uint8_t* __restrict__ a_c, const uint8_t* __restrict__ a_s,
    const float* __restrict__ gs, int64_t tokens, void* __restrict__ dst, int64_t ld) {
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 swg[64][8];
    __shared__ __align__(16) uint4 swu[64][8];

    // Swizzle tile order in 8-wide row groups to maximize MALL/L2 reuse of A and W tiles.
    constexpr int kGroupY = 8;
    const int num_x = (int) gridDim.x;
    const int num_y = (int) gridDim.y;
    const int linear = (int) blockIdx.y * num_x + (int) blockIdx.x;
    const int group_size = kGroupY * num_x;
    const int group_id = linear / group_size;
    const int first_y = group_id * kGroupY;
    const int group_y = min(num_y - first_y, kGroupY);
    const int rem = linear - group_id * group_size;
    const int by = first_y + (rem % group_y);
    const int bx = rem / group_y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;   // wm = 0..3 (4x32=128), wn = 0..1 (2x32=64)
    const int64_t t0 = (int64_t) bx * 128;
    const int64_t r0 = (int64_t) by * 64;

    const int l_row0 = tid >> 2;         // 0..63 (4 threads per row = 32B coalesced)
    const int l_row1 = l_row0 + 64;      // 64..127 for A
    const int l_sub  = tid & 3;          // 0..3 (scale group within BK=64)
    const int64_t gt0 = t0 + l_row0, gt1 = t0 + l_row1;
    const int64_t gr  = r0 + l_row0;
    const bool vt0 = gt0 < tokens, vt1 = gt1 < tokens;
    const bool vr  = gr < rows;
    const int64_t k_half = K >> 1;
    const int ng = (int)(K >> 4);
    const uint8_t* a_row0  = a_c  + gt0 * k_half;
    const uint8_t* a_row1  = a_c  + gt1 * k_half;
    const uint8_t* wg_row  = wg_c + gr  * k_half;
    const uint8_t* wu_row  = wu_c + gr  * k_half;
    const uint8_t* a_sc0   = a_s  + ((gt0 >> 8) * (K >> 8)) * 4096 + (gt0 & 255) * 16;
    const uint8_t* a_sc1   = a_s  + ((gt1 >> 8) * (K >> 8)) * 4096 + (gt1 & 255) * 16;
    const int64_t w_sc_off = ((gr >> 7) * (K >> 6)) * 512 + (((gr & 31) * 4 + ((gr >> 5) & 3)) * 4);
    const uint8_t* wg_sc   = wg_s + w_sc_off;
    const uint8_t* wu_sc   = wu_s + w_sc_off;

    fp4_v8f32 ag[2][2], au[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            ag[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            au[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

    uint64_t pa0 = 0, pa1 = 0, pwg = 0, pwu = 0;
    uint8_t sa0 = 0, sa1 = 0, swg_s = 0, swu_s = 0;
    auto prefetch = [&](int g0) {
        const int g = g0 + l_sub;
        if (g < ng) {
            const int64_t off = (int64_t)g * 8;
            const int a_si = (g >> 4) * 4096 + (g & 15);
            const int w_si = (g >> 2) * 512 + (g & 3);
            if (vt0) { pa0 = *reinterpret_cast<const uint64_t*>(a_row0 + off); sa0 = a_sc0[a_si]; }
            if (vt1) { pa1 = *reinterpret_cast<const uint64_t*>(a_row1 + off); sa1 = a_sc1[a_si]; }
            if (vr) {
                pwg   = *reinterpret_cast<const uint64_t*>(wg_row + off);
                swg_s = wg_sc[w_si];
                pwu   = *reinterpret_cast<const uint64_t*>(wu_row + off);
                swu_s = wu_sc[w_si];
            }
        }
    };

    if (0 < ng) prefetch(0);
#pragma unroll 1
    for (int g0 = 0; g0 < ng; g0 += 4) {
        const bool valid_g = (g0 + l_sub) < ng;
        if (vt0 && valid_g) unpack_fp4_16_to_f16_swz(pa0, sa0, sa[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sa[l_row0], l_sub, l_row0);
        if (vt1 && valid_g) unpack_fp4_16_to_f16_swz(pa1, sa1, sa[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sa[l_row1], l_sub, l_row1);
        if (vr && valid_g) {
            unpack_fp4_16_to_f16_swz(pwg, swg_s, swg[l_row0], l_sub, l_row0);
            unpack_fp4_16_to_f16_swz(pwu, swu_s, swu[l_row0], l_sub, l_row0);
        } else {
            zero_16_f16_swz(swg[l_row0], l_sub, l_row0);
            zero_16_f16_swz(swu[l_row0], l_sub, l_row0);
        }

        __syncthreads();
        if (g0 + 4 < ng) prefetch(g0 + 4);

        const int l16 = lane & 15;
        const int ma0 = wm * 32 + l16, ma1 = ma0 + 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const fp4_frag va0 = load_wmma_frag_swz(sa[ma0], ks, ma0, lane);
            const fp4_frag va1 = load_wmma_frag_swz(sa[ma1], ks, ma1, lane);
            const int wr0 = wn * 32 + l16;
            const int wr1 = wr0 + 16;
            fp4_frag vb0 = load_wmma_frag_swz(swg[wr0], ks, wr0, lane);
            fp4_frag vb1 = load_wmma_frag_swz(swu[wr0], ks, wr0, lane);
            wmma_f16_16x16x16(ag[0][0], va0, vb0);
            wmma_f16_16x16x16(ag[1][0], va1, vb0);
            vb0 = load_wmma_frag_swz(swg[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(au[0][0], va0, vb1);
            wmma_f16_16x16x16(au[1][0], va1, vb1);
            vb1 = load_wmma_frag_swz(swu[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(ag[0][1], va0, vb0);
            wmma_f16_16x16x16(ag[1][1], va1, vb0);
            wmma_f16_16x16x16(au[0][1], va0, vb1);
            wmma_f16_16x16x16(au[1][1], va1, vb1);
#if !defined(FP4_WMMA_GFX12)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if (g0 + 4 < ng) __syncthreads();
    }

    const float wsg = (*sg) * 65536.0f, wsu = (*su) * 65536.0f;
    const int l16 = lane & 15;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = wm * 32 + tm * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + m_base + wmma_m_row(i, lane);
            if (t >= tokens) continue;
            const float gt_s = gs[t];
            const float scg = gt_s * wsg;
            const float scu = gt_s * wsu;
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int64_t r = r0 + wn * 32 + tn * 16 + l16;
                if (r >= rows) continue;
                const float gv = ag[tm][tn][i] * scg;
                const float uv = au[tm][tn][i] * scu;
                const float h = (gv / (1.0f + __expf(-gv))) * uv;
                if constexpr (OutF32) static_cast<float*>(dst)[t * ld + r] = h;
                else static_cast<uint16_t*>(dst)[t * ld + r] = basalt::kernels::bf16_from_f32(h);
            }
        }
    }
}

__global__ void row_amax_bf16_kernel(const uint16_t* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                     float* __restrict__ amax) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* xr = x + r * ld;
    float m = 0.0f;
    if (((cols & 7) == 0) && ((((uintptr_t) xr) & 15u) == 0u)) {
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        const int64_t cols8 = cols >> 3;
        uint32_t m_bits = 0u;
        for (int64_t c = tid; c < cols8; c += blockDim.x) {
            const uint4 v = x8[c];
            // BF16 magnitude ordering matches uint16_t bit ordering after clearing sign bits.
            const uint32_t a0 = v.x & 0x7FFF7FFFu;
            const uint32_t a1 = v.y & 0x7FFF7FFFu;
            const uint32_t a2 = v.z & 0x7FFF7FFFu;
            const uint32_t a3 = v.w & 0x7FFF7FFFu;
            m_bits = max(m_bits, max(max(a0 & 0xFFFFu, a0 >> 16), max(a1 & 0xFFFFu, a1 >> 16)));
            m_bits = max(m_bits, max(max(a2 & 0xFFFFu, a2 >> 16), max(a3 & 0xFFFFu, a3 >> 16)));
        }
        m = basalt::kernels::f32_from_bf16(static_cast<uint16_t>(m_bits));
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x)
            m = fmaxf(m, fabsf(basalt::kernels::f32_from_bf16(xr[c])));
    }
    m = warp_max(m);
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) amax[r] = m;
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    const int64_t tiles = (rows + 255) / 256;
    return act_scale_off(rows, cols) + (size_t) tiles * (size_t)(cols / 256) * 4096;
}
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, false, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, nullptr, rows, cols, ld, codes, scales, gs, nullptr);
}
void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, false, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, input_scale, rows, cols, ld, codes, scales, gs, nullptr);
}
void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, true, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, input_scale, rows, cols, cols, codes, scales, gs, nullptr);
}
void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<uint16_t, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, rowmax, rows, cols, ld, codes, scales, gs, nullptr);
}
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, true, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, nullptr, rows, cols, cols, codes, scales, gs, xn);
}
void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<uint16_t, true, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, nullptr, rows, cols, cols, codes, scales, gs, xn);
}
void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
             int64_t tokens, float* dst, int64_t ld, bool add, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    if (add) fp4_product_hip_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
    else     fp4_product_hip_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    fp4_product_hip_kernel<2><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    fp4_product_hip_kernel<3><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wgc = static_cast<const uint8_t*>(w_gate);
    const auto* wgs = wgc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* wuc = static_cast<const uint8_t*>(w_up);
    const auto* wus = wuc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 63) / 64));
    fp4_swiglu_hip_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        wgc, wgs, s_gate, wuc, wus, s_up, rows, K, ac, as, gs, tokens, dst, ld);
    if (amax) row_amax_bf16_kernel<<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(dst, tokens, rows, ld, amax);
}
void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wgc = static_cast<const uint8_t*>(w_gate);
    const auto* wgs = wgc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* wuc = static_cast<const uint8_t*>(w_up);
    const auto* wus = wuc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 63) / 64));
    fp4_swiglu_hip_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(
        wgc, wgs, s_gate, wuc, wus, s_up, rows, K, ac, as, gs, tokens, dst, ld);
}
void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    float* tmp = nullptr;
    const size_t bytes = (size_t) tokens * (size_t) rows * sizeof(float);
    (void) hipMallocAsync(&tmp, bytes, (hipStream_t) stream);
    swiglu_f32(w_gate, w_up, s_gate, s_up, rows, K, act, gs, tokens, tmp, rows, stream);
    quantize_static(tmp, tokens, rows, rows, input_scale, out, out_gs, stream);
    (void) hipFreeAsync(tmp, (hipStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "basalt/log.hpp"

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;                  // tokens per block
constexpr int kBR = 128;                  // weight rows per block (SwiGLU: 64 gate rows and the same 64 up rows)
constexpr int kStages = 3;
constexpr int kConsumerWarps = 8;         // 4 token quarters x 2 row halves
constexpr int kProducerThreads = 128;     // one warpgroup, so setmaxnreg can move registers to the consumers
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kWarpTokens = kBT / 4, kWarpRows = kBR / 2;
constexpr int kMmaTokens = kWarpTokens / 16, kMmaRows = kWarpRows / 8;
constexpr int kK64 = 2;                   // 64-value MMA steps per stage (stage K = 128)
constexpr int kScaleSlots = (kStages + 2) / 2;   // an activation scale tile (256 values) serves two stages
constexpr int kScaleTileBytes = kBT * 16;        // 256 tokens x 16 groups

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ------------------------------------------------------------------------------------------------- device

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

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
// Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive
// alone orders them only against generic writes).
__device__ __forceinline__ void fence_reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block
// may then end).
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :
                 : "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(src))
                 : "memory");
}
__device__ __forceinline__ void stores_read() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// 16 bytes to shared memory, the first `n` of them from src and zeros after
__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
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

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Params {
    TmaDesc a_codes, a_scales, b_codes[2], b_scales[2];
    TmaDesc out;          // the BF16 output rows (SwiGLU's H, a BF16 product's rows or the BF16 add's residual)
    const float* gs;
    const float* ws[2];   // the matrix scales (SwiGLU: gate, up)
    float* dst;           // the plain product's output (FP32, or BF16 under BF)
    __nv_bfloat16* hdst;  // SwiGLU's output (BF16)
    int64_t ld;
    int tokens, K, tok_tiles;
    float* amax;          // SwiGLU (optional): each token's largest |output|, raised with atomicMax (zeroed by the caller)
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};
static_assert(offsetof(Params, a_codes) % 64 == 0 && sizeof(TmaDesc) % 64 == 0, "descriptors sit on the map boundary");

struct alignas(128) Shared {
    alignas(128) uint8_t a_codes[kStages][kBT * 64];
    alignas(128) uint8_t b_codes[kStages][kBR * 64];
    alignas(16) uint32_t a_scale4[kScaleSlots][kBT * 4];
    alignas(16) uint8_t b_scales[kStages][2][kBR * kK64 * 4];
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t tile_in;    // a BF16 output: the tile is the consumers' (an Add's residual is in it)
    alignas(8) uint64_t tile_out;   // a BF16 output: every consumer warp has written its part of the tile
    alignas(16) float gs[kBT];      // a BF16 output: the tile's token scales (zero past the call's tokens)
};
constexpr int kSmem = (int) sizeof(Shared);
static_assert(kSmem <= 99 * 1024, "one block's shared memory");
// A block's BF16 output tile takes the code stages' memory once the K loop is over: slabs of kSlabRows rows (128 bytes
// a token).
constexpr int kSlabRows = 64, kSlabBytes = kBT * kSlabRows * 2;
constexpr int kFetchStages = 12;   // stages before the K loop's end an Add asks for its residual lines
static_assert(offsetof(Shared, a_codes) == 0 && offsetof(Shared, b_codes) == sizeof(Shared::a_codes), "the code stages are one run");
static_assert(kBT * kBR * 2 <= (int) (sizeof(Shared::a_codes) + sizeof(Shared::b_codes)), "the output tile fits the code stages");
static_assert(kWarpRows == kSlabRows && kMmaRows == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");

template <int N, class F> __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) f(std::integral_constant<int, N>{});
    else if constexpr (N > 1) with_live<N - 1>(live, f);
}

// SWIGLU: a block's 128 rows are 64 gate rows and the same 64 up rows (two descriptor sets, each warp holds the gate and
// the up product of the same outputs), and the output is silu(s_gate g) (s_up u).  ADD: dst += the product.
// BF: the plain product's dst is BF16, rounded once (Add widens it, adds in fp32 and rounds once).  F32: SwiGLU's output
// is FP32 (dst), stored from the accumulators as the plain product's is.
template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ __launch_bounds__(kThreads, 1) void kernel(const __grid_constant__ Params p) {
    constexpr int branches = SWIGLU ? 2 : 1;
    constexpr int loaded_rows = kBR / branches;
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    Shared& sh = *reinterpret_cast<Shared*>(shared_bytes);
    const CUtensorMap* a_codes_map = reinterpret_cast<const CUtensorMap*>(&p.a_codes);
    const CUtensorMap* a_scales_map = reinterpret_cast<const CUtensorMap*>(&p.a_scales);
    const CUtensorMap* b_codes_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_codes[0]),
                                         reinterpret_cast<const CUtensorMap*>(&p.b_codes[1])};
    const CUtensorMap* b_scales_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_scales[0]),
                                          reinterpret_cast<const CUtensorMap*>(&p.b_scales[1])};
    // BF16 outputs go through the block's tile: `rows_out` rows of 256 tokens, in slabs
    constexpr bool staged = (SWIGLU && !F32) || BF;
    constexpr int rows_out = SWIGLU ? kBR / 2 : kBR;
    constexpr int slabs = rows_out / kSlabRows;
    const CUtensorMap* out_map = reinterpret_cast<const CUtensorMap*>(&p.out);
    unsigned char* tile = shared_bytes;

    // token tiles fastest: the CTAs that run together share one weight tile, so the matrix is read about once
    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * loaded_rows;
    const int token_begin = tok_tile * kBT;
    const int K = p.K;
    const int ktiles = K / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], kConsumerWarps);
        }
        mbar_init(&sh.tile_in, 1);
        mbar_init(&sh.tile_out, kConsumerWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < kProducerThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x >= 32) return;
        // the producer warp: every lane keeps the ring's pace (so the lanes can each do a share of the copies and
        // prefetches below), the first lane issues the tensor copies
        const bool lead = threadIdx.x == 0;
        const auto issue = [&](int kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.empty[stage], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                constexpr uint32_t kScaleBytes = kScaleTileBytes;
                constexpr uint32_t kTx = kBT * 64 + kBR * 64 + kScaleBytes + branches * kBR * kK64 * 4;
                // a scale tile covers two K stages: fetched on the even one, the odd one expects that many bytes fewer
                const bool load_scales = (kt & 1) == 0;
                mbar_expect_tx(&sh.full[stage], load_scales ? kTx : kTx - kScaleBytes);
                tma_load_2d(sh.a_codes[stage], a_codes_map, kt * 64, token_begin, &sh.full[stage]);
#pragma unroll
                for (int b = 0; b < branches; ++b)
                    tma_load_2d(sh.b_codes[stage] + b * loaded_rows * 64, b_codes_map[b], kt * 64, row_begin,
                                &sh.full[stage]);
                if (load_scales) {
                    const int scale_tile = tok_tile * (K / 256) + kt / 2;
                    tma_load_2d(sh.a_scale4[(kt / 2) % kScaleSlots], a_scales_map, 0, scale_tile * 16, &sh.full[stage]);
                }
#pragma unroll
                for (int b = 0; b < branches; ++b) {
                    const int scale_row = ((row_begin / 128) * (K / 64) + kt * kK64) * 32;
                    tma_load_2d(sh.b_scales[stage][b], b_scales_map[b], 0, scale_row, &sh.full[stage]);
                }
            }
        };
        const int first = min(kStages, ktiles);   // the ring's first fill waits for no stage
#pragma unroll 1
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (staged) {   // the tile's token scales, two 16-byte pieces a lane, while the first stages come in
#pragma unroll
            for (int i = 0; i < kBT / 4 / 32; ++i) {
                const int c = (int) threadIdx.x + i * 32;
                const int t = token_begin + c * 4;
                cp16z(sh.gs + c * 4, p.gs + t, min(max(p.tokens - t, 0), 4) * 4);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        const int fetch_at = max(first, ktiles - kFetchStages);
#pragma unroll 1
        for (int kt = first; kt < ktiles; ++kt) {
            issue(kt);
            if constexpr (ADD && BF) {
                if (kt == fetch_at) {   // the residual tile's lines (8 tokens x 2 lines a lane) toward the last level cache
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int t = token_begin + (int) threadIdx.x * 8 + (i >> 1);
                        if (t < p.tokens)
                            asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const __nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + row_begin + (i & 1) * 64) : "memory");
                    }
                }
            }
        }
        if constexpr (staged) {
            // the stages are the consumers' until every warp has left the last one; then the code stages' memory is the
            // output tile: an Add's residual comes in first, the consumers write it, and it goes out
            for (int kt = ktiles; kt < ktiles + kStages; ++kt) mbar_wait(&sh.empty[kt % kStages], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                if constexpr (ADD) {
                    mbar_expect_tx(&sh.tile_in, slabs * kSlabBytes);
#pragma unroll
                    for (int s = 0; s < slabs; ++s)
                        tma_load_2d(tile + s * kSlabBytes, out_map, row_begin + s * kSlabRows, token_begin, &sh.tile_in);
                } else {
                    mbar_arrive(&sh.tile_in);
                }
            }
            mbar_wait(&sh.tile_out, 0);
            if (lead) {
#pragma unroll
                for (int s = 0; s < slabs; ++s) tma_store_2d(out_map, row_begin + s * kSlabRows, token_begin, tile + s * kSlabBytes);
                stores_read();
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const int ct = (int) threadIdx.x - kProducerThreads;
    const int lane = ct & 31, warp = ct >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;   // token quarter, row half

    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;

    float acc[kMmaTokens][kMmaRows][4] = {};
    // `live` of this warp's 16-token fragments hold tokens of the call: the others run no MMA, their sums are never
    // stored, and every stored output keeps its own K order
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
#pragma unroll
            for (int k64 = 0; k64 < kK64; ++k64) {
                unsigned af[kMmaTokens][4], bf[kMmaRows][2], asc[kMmaTokens], bsc[kMmaRows];
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
                    const int plane_row = warp_m * kWarpTokens + mm * 16;
                    const int row = plane_row + a_row_offset;
                    const int lb = k64 * 32 + a_column_byte;
                    const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                    ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], smem_addr(sh.a_codes[stage] + row * 64 + pb));
                    asc[mm] = sh.a_scale4[(kt / 2) % kScaleSlots][(plane_row + sfa_row) * 4 + (kt & 1) * kK64 + k64];
                }
#pragma unroll
                for (int mn = 0; mn < kMmaRows; ++mn) {
                    constexpr int per_branch = kMmaRows / branches;
                    const int branch = mn / per_branch, fragment = mn % per_branch;
                    const int pair_row = warp_n * (kWarpRows / branches) + fragment * 8;
                    const int row = branch * loaded_rows + pair_row + b_row_offset;
                    const int lb = k64 * 32 + b_column_byte;
                    const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                    ldmatrix_x2(bf[mn][0], bf[mn][1], smem_addr(sh.b_codes[stage] + row * 64 + pb));
                    const int srow = (row_begin & 127) + pair_row + sfb_row;
                    bsc[mn] = *reinterpret_cast<const unsigned*>(sh.b_scales[stage][branch] +
                                                                 (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
                }
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
#pragma unroll
                    for (int mn = 0; mn < kMmaRows; ++mn) mma_fp4(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
                }
            }
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
    };
    const int live_fragments = (p.tokens - token_begin - warp_m * kWarpTokens + 15) / 16;
    if (live_fragments > 0) {
        with_live<kMmaTokens>(live_fragments, consume);
    } else {   // no live token: the barrier protocol alone keeps the producer's refills going
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
        if constexpr (staged)
            if (lane == 0) mbar_arrive(&sh.tile_out);   // it writes nothing into the tile
        if constexpr (SWIGLU && F32)
            if (p.q_codes)   // a quantized SwiGLU: its tokens' scales of the warp's two groups are zero
                for (int i = lane; i < kWarpTokens * 2; i += 32) {
                    const int t = token_begin + warp_m * kWarpTokens + i / 2, b = (row_begin + warp_n * 32) / 16 + (i & 1);
                    p.q_scales[((int64_t) (t / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] = 0;
                }
        return;
    }

    // The epilogue straight from the accumulators: thread (lane) holds tokens lane / 4 and lane / 4 + 8 of each 16-token
    // fragment, weight rows 2 * (lane & 3) and +1 of each 8-row fragment.  The scale is a rounded multiply, and the
    // add after it a separate rounded add, so a column's bits do not depend on whether its tile is full.
    const float s0 = *p.ws[0];
    const float s1 = SWIGLU ? *p.ws[1] : 0.0f;
    if constexpr (staged) {
        // Into the block's tile, a token row at a time.  A token past the call has a zero scale: its rows are written
        // too (the store leaves them out), so the loops have no branch and the rows' arithmetic runs side by side.
        mbar_wait(&sh.tile_in, 0);
        [[maybe_unused]] float amax[kMmaTokens][2];   // SwiGLU: each of the thread's tokens' largest |value|
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                const float g = sh.gs[tl];
                if constexpr (SWIGLU) {
                    // the thread's pair of output fragment f: token row tl, 16-byte piece 4 warp_n + f (swizzled by the token)
                    unsigned char* pr = tile + tl * 128 + (lane & 3) * 4;
                    const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                    float m = 0.0f;
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], ag);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[e] = __fmul_rn(kernels::silu_quotient(gg), uu);
                        }
                        const __nv_bfloat162 hv = __floats2bfloat162_rn(v[0], v[1]);   // the amax is of the stored values
                        m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                        *reinterpret_cast<__nv_bfloat162*>(pr + (((warp_n * 4 + f) ^ (tl & 7)) << 4)) = hv;
                    }
                    amax[mm][h] = m;
                } else {
                    // the thread's pair of fragment f: the warp's slab, token row tl, 16-byte piece f (swizzled by the token)
                    unsigned char* pr = tile + warp_n * kSlabBytes + tl * 128 + (lane & 3) * 4;
                    const float alpha = __fmul_rn(g, s0);
                    float2 res[kMmaRows];   // Add: every residual pair read before any is written back
                    if constexpr (ADD) {
#pragma unroll
                        for (int f = 0; f < kMmaRows; ++f)
                            res[f] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)));
                    }
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) {
                        float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                        *reinterpret_cast<__nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)) = __floats2bfloat162_rn(v.x, v.y);
                    }
                }
            }
        // the tile's writes (generic proxy) are ordered before the store's async-proxy read
        fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.tile_out);
        if constexpr (SWIGLU) {
            if (p.amax) {   // each token's largest |value|: the four lanes of the token, then one atomic (max is exact)
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                        float m = amax[mm][h];
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        if ((lane & 3) == 0 && t < p.tokens) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                    }
            }
        }
    } else {
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                // a quantized SwiGLU runs every token of the tile, as zeros past the call's (their group shuffles take
                // the whole warp, and their scales are zero)
                const bool live = t < p.tokens;
                if (!live && !(SWIGLU && p.q_codes)) continue;
                const float g = live ? p.gs[t] : 0.0f;
                float* out = p.dst + (int64_t) t * p.ld;
                const float alpha = __fmul_rn(g, s0);
                if constexpr (SWIGLU) {   // gate fragments f, up fragments f + 4: output rows warp_n 32 + 8 f
                    const float au = __fmul_rn(g, s1);
                    const int o0 = row_begin + warp_n * 32 + 2 * (lane & 3);
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], alpha);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;   // (a dead fragment's sums are not set)
                        }
                    if (!p.q_codes) {
#pragma unroll
                        for (int f = 0; f < 4; ++f) *reinterpret_cast<float2*>(out + o0 + 8 * f) = make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static's arithmetic on the warp's two groups of 16 outputs (fragments 0-1 and 2-3): the
                    // four lanes of the token hold pairs 4 f' + (lane & 3) of a group, codes byte (lane & 3) and 4 + (lane & 3)
                    const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            unsigned short c;
                            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                                : "=h"(c) : "f"(v[f][0] * inv), "f"(v[f][1] * inv));   // the first source is the high nibble
                            w[k] = (uint32_t) (c & 0xff) << (8 * (lane & 3));
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + warp_n * 32) / 16 + grp;   // the group's index in the row
                        if ((lane & 3) == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            p.q_scales[((int64_t) (t / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] =
                                (uint8_t) sb;
                        }
                    }
                    if (live && row_begin == 0 && warp_n == 0 && (lane & 3) == 0) p.q_gs[t] = qg;
                    continue;
                }
                const int r0 = row_begin + warp_n * kWarpRows + 2 * (lane & 3);
                float2 res[kMmaRows];   // ADD: every residual pair loaded before any is written back
                if constexpr (ADD) {
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) res[f] = __ldcg(reinterpret_cast<const float2*>(out + r0 + 8 * f));
                }
#pragma unroll
                for (int f = 0; f < kMmaRows; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                    *reinterpret_cast<float2*>(out + r0 + 8 * f) = v;
                }
            }
    }
}

// One warp per token row (and per padding row of the last scale tile).  Token scale g = amax / (6 * 448); per 16 values
// a UE4M3 scale of block amax / (6 g); codes round to nearest even on x / (scale * g), value 2b in byte b's low nibble.
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn (Xn: FP32,
// or rounded to BF16).
// AMAX: each row's largest |value| is given (rowmax), so the row is read once.  In: float or __nv_bfloat16 rows.
// fixed_g: one calibrated scale for every token (a checkpoint's static input_scale) in place of amax / (6 * 448); a
// value past 6 * 448 * g saturates.
template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows, const float* __restrict__ nw = nullptr,
                                float eps = 0.0f, Xn* __restrict__ xn = nullptr, const float* __restrict__ rowmax = nullptr,
                                const float* __restrict__ fixed_g = nullptr) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {   // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += 32) *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In* xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4*) (xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2*) (xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4*) (xr + c);
        } else {
            const uint2 u = *(const uint2*) (xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4*) (nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else if (!fixed_g || (NORM && xn)) {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4*) (xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(xn + r * cols + 16 * b + 4 * i) =
                            make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = fixed_g ? *fixed_g : amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));   // the first source is the high nibble
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------------- host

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

// A byte matrix [rows][cols] (row stride `stride` bytes), box [box_r][box_c], into a kernel argument.
TmaDesc map_2d(const void* base, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r,
               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promo, const char* what,
               CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "fp4 dense: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    CUtensorMap m;
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
    if (f(&m, type, 2, const_cast<void*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp4 dense: tensor map of %s failed", what);
        std::exit(1);
    }
    TmaDesc d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false> void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K,
                                             const void* act, int64_t tokens, cudaStream_t s) {
    constexpr int loaded_rows = kBR / (SWIGLU ? 2 : 1);
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<SWIGLU, ADD, BF, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    const uint8_t* a = (const uint8_t*) act;
    const int64_t code_bytes = tokens * (K / 2);
    p.a_codes = map_2d(a, K / 2, tokens, K / 2, 64, kBT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation codes");
    p.a_scales = map_2d(a + code_bytes, 256, padded(tokens) / kBT * (K / 256) * 16, 256, 256, 16,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    const void* w[2] = {w0, w1};
    for (int b = 0; b < (SWIGLU ? 2 : 1); ++b) {
        const uint8_t* wb = (const uint8_t*) w[b];
        p.b_codes[b] = map_2d(wb, K / 2, rows, K / 2, 64, loaded_rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "weight codes");
        p.b_scales[b] = map_2d(wb + rows * K / 2, 16, (uint64_t) rows * K / 256, 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    }
    if constexpr ((SWIGLU && !F32) || BF) {   // the BF16 rows a block's tile is stored to (and, for the add, loaded from)
        const void* out = SWIGLU ? (const void*) p.hdst : (const void*) p.dst;
        p.out = map_2d(out, (uint64_t) rows, (uint64_t) tokens, (uint64_t) p.ld * 2, kSlabRows, kBT, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, "output rows", CU_TENSOR_MAP_DATA_TYPE_UINT16);
    }
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kBT - 1) / kBT);
    const int64_t row_tiles = rows / loaded_rows;
    kernel<SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kThreads, kSmem, s>>>(p);
    ck(cudaGetLastError(), "product");
}

// `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst, int64_t ld,
           const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) || !al(b, 16) ||
        !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows, (long long) K,
                           (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows);
    ck(cudaGetLastError(), "quantize");
}

void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize_static %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                    (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "quantize_static");
}

void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize_static %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, cols, rows, w, eps,
                                                                   (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "rms_norm_quantize_static");
}

void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                          static_cast<float*>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, cols, rows, w, eps,
        reinterpret_cast<__nv_bfloat16*>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu_f32");
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.dst = dst;
    p.ld = ld;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, out, rows, "swiglu_quantize_static");
    if (rows % 256 || out == act || out_gs == gs) {
        basalt::log::error("basalt", "fp4 dense: swiglu_quantize_static: %lld rows, or its output over its input", (long long) rows);
        std::exit(1);
    }
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.q_codes = (uint8_t*) out;
    p.q_scales = p.q_codes + (size_t) tokens * (size_t) (rows / 2);
    p.q_gs = out_gs;
    p.q_g = input_scale;
    p.q_cols = (int) rows;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
#endif  // BASALT_BACKEND_HIP
