// src/models/inkling2/kernels/prompt_ops.cu - the prompt path's small kernels: the staged sliding-window keys moved into
// the window rings, the rows' positions, the experts' remap and combine.
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#endif

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

// One 16-byte piece of one position's cell (its key or value rows of every head): x = position, y = (value).
__global__ void stage_to_ring_kernel(const uint4* __restrict__ k_stage, const uint4* __restrict__ v_stage, int64_t stage_cap,
                                     uint4* __restrict__ k_ring, uint4* __restrict__ v_ring, int64_t ring_cap, int64_t first,
                                     int pieces) {
    const int64_t p = first + blockIdx.x;
    const uint4* src = (blockIdx.y ? v_stage : k_stage) + (size_t) (p % stage_cap) * pieces;
    uint4* dst = (blockIdx.y ? v_ring : k_ring) + (size_t) (p % ring_cap) * pieces;
    for (int i = threadIdx.x; i < pieces; i += blockDim.x) dst[i] = src[i];
}

__global__ void prompt_rows_kernel(int32_t* __restrict__ pos, int64_t pos0, int rows, int32_t* __restrict__ bounds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = (int32_t) (pos0 + i);
    if (i == 0) {
        bounds[0] = 0;
        bounds[1] = rows;
    }
}

}  // namespace

void prompt_rows(int32_t* pos, int64_t pos0, int rows, int32_t* bounds, void* stream) {
    if (rows <= 0) return;
    prompt_rows_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows, bounds);
    check("prompt_rows");
}

namespace {
__global__ void remap_ids_kernel(int32_t* __restrict__ ids, int n, const int32_t* __restrict__ map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = map[ids[i]];
}
}  // namespace

void remap_ids(int32_t* ids, int n, const int32_t* map, void* stream) {
    if (n <= 0) return;
    remap_ids_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ids, n, map);
    check("remap_ids");
}

void stage_to_ring(const void* k_stage, const void* v_stage, int64_t stage_cap, void* k_ring, void* v_ring, int64_t ring_cap,
                   int64_t pos0, int rows, int keep, int row_bytes, void* stream) {
    const int64_t end = pos0 + rows, first = end - keep > pos0 ? end - keep : pos0;
    const int n = (int) (end - first);
    if (n <= 0) return;
    const int pieces = kKvHeads * row_bytes / 16;
    stage_to_ring_kernel<<<dim3((unsigned) n, 2), 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(k_stage), static_cast<const uint4*>(v_stage), stage_cap, static_cast<uint4*>(k_ring),
        static_cast<uint4*>(v_ring), ring_cap, first, pieces);
    check("stage_to_ring");
}


namespace {

__device__ __forceinline__ unsigned tf32_of(float f) {
#if defined(__HIPCC__)
    return __float_as_uint(f) & 0xFFFFE000u;
#else
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
#endif
}

__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
#if defined(__HIPCC__)
    basalt::gpu::cp_sync_16(dst, src);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
#endif
}

__device__ __forceinline__ void mma_tf32_2(float (&acc)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                           unsigned l0, unsigned l1, unsigned l2, unsigned l3, unsigned wv) {
    const unsigned b0 = wv << 16, b1 = wv & 0xFFFF0000u;
#if defined(__HIPCC__)
    basalt::gpu::mma_m16n8k8_f32_tf32(acc[0], acc[1], acc[2], acc[3], l0, l1, l2, l3, b0, b1);
    basalt::gpu::mma_m16n8k8_f32_tf32(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(b0), "r"(b1));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float quad_sum_f(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// 16 rows x 64 outputs per block (4 warps, each 16 rows x 16 outputs), K=kWidth in 64-wide double-buffered stages.
constexpr int kCdT = 16, kCdN = 64, kCdK = 64, kCdW = 4;
constexpr int kCdXS = kCdK + 4, kCdWS = kCdK + 8;
static_assert(kWidth % kCdK == 0, "kWidth must be a multiple of kCdK");

#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103))
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ void split_f32_2bf16(float f, uint16_t& hi, uint16_t& lo) {
    hi = f32_to_bf16_rne(f);
    lo = f32_to_bf16_rne(f - __uint_as_float((uint32_t) hi << 16));
}
#endif

__global__ void __launch_bounds__(32 * kCdW) ctrl_down_prompt_kernel(const float* __restrict__ dest,
                                                                     const float* __restrict__ msg,
                                                                     const uint16_t* __restrict__ w_down,
                                                                     float* __restrict__ hid, int rows, int rank) {
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103))
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using vbf = __bf16 __attribute__((ext_vector_type(8)));
#else
    using vbf = __bf16 __attribute__((ext_vector_type(16)));
#endif
    __shared__ __align__(16) uint16_t xhi[kCdT][kCdWS];
    __shared__ __align__(16) uint16_t xlo[kCdT][kCdWS];
    __shared__ __align__(16) uint16_t ws[kCdN][kCdWS];
    __shared__ float s_inv_d[kCdT], s_inv_m[kCdT];

    const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int t0 = (int) blockIdx.x * kCdT, nb = (int) blockIdx.y * kCdN, n0 = nb + wid * 16;
    const int nkc = kWidth / kCdK;
    const int64_t w_ld = (int64_t) 2 * kWidth;

    auto run_half_wmma = [&](const float* xsrc, int w_col0, v8f32& acc, float* s_inv) {
        float ss_lo = 0.f, ss_hi = 0.f;
        const int r_lo = tid >> 4;         // 0..7, 16 threads/row
        const int r_hi = 8 + (tid >> 4);   // 8..15, 16 threads/row
        const int k4 = (tid & 15) * 4;
        for (int kc = 0; kc < nkc; ++kc) {
            const int k0 = kc * kCdK;
            {
                const float4 f0 = *reinterpret_cast<const float4*>(xsrc + (size_t) min(t0 + r_lo, rows - 1) * kWidth + k0 + k4);
                ss_lo = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f0.z, f0.z, fmaf(f0.w, f0.w, ss_lo))));
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                split_f32_2bf16(f0.x, h0, l0); split_f32_2bf16(f0.y, h1, l1);
                split_f32_2bf16(f0.z, h2, l2); split_f32_2bf16(f0.w, h3, l3);
                *reinterpret_cast<uint2*>(&xhi[r_lo][k4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&xlo[r_lo][k4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));

                const float4 f1 = *reinterpret_cast<const float4*>(xsrc + (size_t) min(t0 + r_hi, rows - 1) * kWidth + k0 + k4);
                ss_hi = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f1.z, f1.z, fmaf(f1.w, f1.w, ss_hi))));
                split_f32_2bf16(f1.x, h0, l0); split_f32_2bf16(f1.y, h1, l1);
                split_f32_2bf16(f1.z, h2, l2); split_f32_2bf16(f1.w, h3, l3);
                *reinterpret_cast<uint2*>(&xhi[r_hi][k4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&xlo[r_hi][k4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
            }
#pragma unroll
            for (int q = tid; q < kCdN * (kCdK / 8); q += 32 * kCdW) {
                const int r = q >> 3, k8 = (q & 7) * 8;
                *reinterpret_cast<uint4*>(&ws[r][k8]) =
                    *reinterpret_cast<const uint4*>(w_down + (size_t) min(nb + r, rank - 1) * w_ld + w_col0 + k0 + k8);
            }
            __syncthreads();
#pragma unroll 1
            for (int ks = 0; ks < kCdK; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const vbf ah = *reinterpret_cast<const vbf*>(&xhi[l_row][ks + l_hk]);
                const vbf al = *reinterpret_cast<const vbf*>(&xlo[l_row][ks + l_hk]);
                const vbf b  = *reinterpret_cast<const vbf*>(&ws[wid * 16 + l_row][ks + l_hk]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, b, acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, b, acc);
#else
                const vbf b  = *reinterpret_cast<const vbf*>(&ws[wid * 16 + l_row][ks]);
                const vbf al = *reinterpret_cast<const vbf*>(&xlo[l_row][ks]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, b, acc);
                const vbf ah = *reinterpret_cast<const vbf*>(&xhi[l_row][ks]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, b, acc);
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
            __syncthreads();
        }
        // Reduce ss_lo and ss_hi across 16-lane groups (lanes 0..15 and 16..31)
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, off);
            ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, off);
        }
        if ((tid & 15) == 0) {
            s_inv[r_lo] = rsqrtf(ss_lo / (float) kWidth + 1e-6f);
            s_inv[r_hi] = rsqrtf(ss_hi / (float) kWidth + 1e-6f);
        }
    };

    v8f32 acc_d = {0,0,0,0,0,0,0,0}, acc_m = {0,0,0,0,0,0,0,0};
    run_half_wmma(dest, 0, acc_d, s_inv_d);
    run_half_wmma(msg, kWidth, acc_m, s_inv_m);
    __syncthreads();

    const int col = n0 + l_row;
    if (col < rank) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int lr = (lane >> 4) * 8 + i;
#else
            const int lr = (lane >> 4) + 2 * i;
#endif
            const int gr = t0 + lr;
            if (gr < rows) {
                hid[(size_t) gr * rank + col] = acc_d[i] * s_inv_d[lr] + acc_m[i] * s_inv_m[lr];
            }
        }
    }
#else
    __shared__ __align__(16) float xs[2][kCdT][kCdXS];
    __shared__ __align__(16) uint16_t ws[2][kCdN][kCdWS];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int t0 = (int) blockIdx.x * kCdT, nb = (int) blockIdx.y * kCdN, n0 = nb + wid * 16;
    const int nkc = kWidth / kCdK;
    const int64_t w_ld = (int64_t) 2 * kWidth;

    const auto load_stage = [&](int buf, const float* xsrc, int w_col0, int kc) {
        const int k0 = kc * kCdK;
        for (int q = tid; q < kCdT * kCdK / 4; q += 32 * kCdW) {
            const int r = q / (kCdK / 4), k4 = (q % (kCdK / 4)) * 4;
            cp16_cg(&xs[buf][r][k4], xsrc + (size_t) min(t0 + r, rows - 1) * kWidth + k0 + k4);
        }
        for (int q = tid; q < kCdN * kCdK / 8; q += 32 * kCdW) {
            const int r = q / (kCdK / 8), k8 = (q % (kCdK / 8)) * 8;
            cp16_cg(&ws[buf][r][k8], w_down + (size_t) min(nb + r, rank - 1) * w_ld + w_col0 + k0 + k8);
        }
#if !defined(__HIPCC__)
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    };

    float acc_d[2][4] = {}, acc_m[2][4] = {};
    float ss_da = 0.f, ss_db = 0.f, ss_ma = 0.f, ss_mb = 0.f;

    const auto run_half = [&](const float* xsrc, int w_col0, float (&acc)[2][4], float& ss_a, float& ss_b) {
        load_stage(0, xsrc, w_col0, 0);
        for (int kc = 0; kc < nkc; ++kc) {
            if (kc + 1 < nkc) {
                load_stage((kc + 1) & 1, xsrc, w_col0, kc + 1);
#if !defined(__HIPCC__)
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
#endif
            }
            __syncthreads();
            const int buf = kc & 1;
            const float* xa = &xs[buf][g][2 * c];
            const float* xb = &xs[buf][g + 8][2 * c];
            const uint16_t* w0 = &ws[buf][wid * 16 + g][2 * c];
            const uint16_t* w1 = &ws[buf][wid * 16 + 8 + g][2 * c];
#pragma unroll
            for (int k = 0; k < kCdK; k += 8) {
                const float2 fa = *reinterpret_cast<const float2*>(xa + k);
                const float2 fb = *reinterpret_cast<const float2*>(xb + k);
                ss_a = fmaf(fa.y, fa.y, fmaf(fa.x, fa.x, ss_a));
                ss_b = fmaf(fb.y, fb.y, fmaf(fb.x, fb.x, ss_b));
                const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
                const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
                const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
                const unsigned wv0 = *reinterpret_cast<const unsigned*>(w0 + k);
                const unsigned wv1 = *reinterpret_cast<const unsigned*>(w1 + k);
                mma_tf32_2(acc[0], a0, a1, a2, a3, l0, l1, l2, l3, wv0);
                mma_tf32_2(acc[1], a0, a1, a2, a3, l0, l1, l2, l3, wv1);
            }
            __syncthreads();
        }
    };

    run_half(dest, 0, acc_d, ss_da, ss_db);
    run_half(msg, kWidth, acc_m, ss_ma, ss_mb);

    const float inv_da = rsqrtf(quad_sum_f(ss_da) / (float) kWidth + 1e-6f);
    const float inv_db = rsqrtf(quad_sum_f(ss_db) / (float) kWidth + 1e-6f);
    const float inv_ma = rsqrtf(quad_sum_f(ss_ma) / (float) kWidth + 1e-6f);
    const float inv_mb = rsqrtf(quad_sum_f(ss_mb) / (float) kWidth + 1e-6f);

    const int ta = t0 + g, tb = t0 + g + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = n0 + j * 8 + 2 * c;
        if (col + 1 < rank) {
            if (ta < rows) {
                *reinterpret_cast<float2*>(hid + (size_t) ta * rank + col) =
                    make_float2(acc_d[j][0] * inv_da + acc_m[j][0] * inv_ma,
                                acc_d[j][1] * inv_da + acc_m[j][1] * inv_ma);
            }
            if (tb < rows) {
                *reinterpret_cast<float2*>(hid + (size_t) tb * rank + col) =
                    make_float2(acc_d[j][2] * inv_db + acc_m[j][2] * inv_mb,
                                acc_d[j][3] * inv_db + acc_m[j][3] * inv_mb);
            }
        }
    }
#endif
}

// 64 rows x 64 channels per block (8 warps, 35.8 KiB SMEM -> 3 CTAs/SM):
// stages tanh(g) and 1-tanh(f) through shared memory so each warp reads/writes 1 contiguous row (256B float2x32 coalesced!) at a time.
constexpr int kCuT = 64, kCuC = 64, kCuK = 64, kCuW = 8;
constexpr int kCuHS = kCuK + 4, kCuWS = kCuK + 8;
static_assert(kWidth % kCuC == 0, "kWidth must be a multiple of kCuC");

__global__ void __launch_bounds__(32 * kCuW, 2)
ctrl_up_blend_prompt_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                            const float* __restrict__ hid, const uint16_t* __restrict__ w_gf,
                            float* __restrict__ out, int rows, int rank) {
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103))
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using vbf = __bf16 __attribute__((ext_vector_type(8)));
#else
    using vbf = __bf16 __attribute__((ext_vector_type(16)));
#endif
    union Smem {
        struct {
            alignas(16) uint16_t hhi[kCuT][kCuWS];
            alignas(16) uint16_t hlo[kCuT][kCuWS];
            alignas(16) uint16_t wg[kCuC][kCuWS];
            alignas(16) uint16_t wf[kCuC][kCuWS];
        } mma;
        struct {
            alignas(16) float sg[kCuT][kCuHS];
            alignas(16) float sf[kCuT][kCuHS];
        } epi;
    };
    __shared__ __align__(16) Smem sm;
    const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int wtk = wid >> 1, wc = wid & 1;
    const int t0 = (int) blockIdx.x * kCuT, c0 = (int) blockIdx.y * kCuC;

    v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
    v8f32 acc_f0 = {0,0,0,0,0,0,0,0}, acc_f1 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < rank; k0 += kCuK) {
        const int kend = min(kCuK, rank - k0);
#pragma unroll
        for (int q = tid; q < kCuT * (kCuK / 4); q += 32 * kCuW) {
            const int r = q >> 4, k4 = (q & 15) * 4;
            const float4 f = k4 < kend
                ? *reinterpret_cast<const float4*>(hid + (size_t) min(t0 + r, rows - 1) * rank + k0 + k4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
            split_f32_2bf16(f.x, h0, l0); split_f32_2bf16(f.y, h1, l1);
            split_f32_2bf16(f.z, h2, l2); split_f32_2bf16(f.w, h3, l3);
            *reinterpret_cast<uint2*>(&sm.mma.hhi[r][k4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
            *reinterpret_cast<uint2*>(&sm.mma.hlo[r][k4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
        }
#pragma unroll
        for (int q = tid; q < kCuC * (kCuK / 8); q += 32 * kCuW) {
            const int r = q >> 3, k8 = (q & 7) * 8;
            *reinterpret_cast<uint4*>(&sm.mma.wg[r][k8]) =
                k8 < kend ? *reinterpret_cast<const uint4*>(w_gf + (size_t) (c0 + r) * rank + k0 + k8)
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.mma.wf[r][k8]) =
                k8 < kend ? *reinterpret_cast<const uint4*>(w_gf + (size_t) (kWidth + c0 + r) * rank + k0 + k8)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
#pragma unroll 1
        for (int ks = 0; ks < kend; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const vbf ah  = *reinterpret_cast<const vbf*>(&sm.mma.hhi[wtk * 16 + l_row][ks + l_hk]);
            const vbf al  = *reinterpret_cast<const vbf*>(&sm.mma.hlo[wtk * 16 + l_row][ks + l_hk]);
            const vbf bg0 = *reinterpret_cast<const vbf*>(&sm.mma.wg[wc * 32 + 0  + l_row][ks + l_hk]);
            const vbf bg1 = *reinterpret_cast<const vbf*>(&sm.mma.wg[wc * 32 + 16 + l_row][ks + l_hk]);
            const vbf bf0 = *reinterpret_cast<const vbf*>(&sm.mma.wf[wc * 32 + 0  + l_row][ks + l_hk]);
            const vbf bf1 = *reinterpret_cast<const vbf*>(&sm.mma.wf[wc * 32 + 16 + l_row][ks + l_hk]);
            acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bg0, acc_g0);
            acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg0, acc_g0);
            acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bg1, acc_g1);
            acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg1, acc_g1);
            acc_f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bf0, acc_f0);
            acc_f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf0, acc_f0);
            acc_f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bf1, acc_f1);
            acc_f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf1, acc_f1);
#else
            const vbf al = *reinterpret_cast<const vbf*>(&sm.mma.hlo[wtk * 16 + l_row][ks]);
            const vbf ah = *reinterpret_cast<const vbf*>(&sm.mma.hhi[wtk * 16 + l_row][ks]);
            const vbf bg0 = *reinterpret_cast<const vbf*>(&sm.mma.wg[wc * 32 + 0  + l_row][ks]);
            acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bg0, acc_g0);
            acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bg0, acc_g0);
            const vbf bg1 = *reinterpret_cast<const vbf*>(&sm.mma.wg[wc * 32 + 16 + l_row][ks]);
            acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bg1, acc_g1);
            acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bg1, acc_g1);
            const vbf bf0 = *reinterpret_cast<const vbf*>(&sm.mma.wf[wc * 32 + 0  + l_row][ks]);
            acc_f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bf0, acc_f0);
            acc_f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bf0, acc_f0);
            const vbf bf1 = *reinterpret_cast<const vbf*>(&sm.mma.wf[wc * 32 + 16 + l_row][ks]);
            acc_f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bf1, acc_f1);
            acc_f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bf1, acc_f1);
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        __syncthreads();
    }

    auto& sg = sm.epi.sg;
    auto& sf = sm.epi.sf;
    const int lc0 = wc * 32 + l_row;
    const int lc1 = wc * 32 + 16 + l_row;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        const int r = wtk * 16 + (lane >> 4) * 8 + i;
#else
        const int r = wtk * 16 + (lane >> 4) + 2 * i;
#endif
        sg[r][lc0] = tanhf(acc_g0[i]);
        sf[r][lc0] = 1.f - tanhf(acc_f0[i]);
        sg[r][lc1] = tanhf(acc_g1[i]);
        sf[r][lc1] = 1.f - tanhf(acc_f1[i]);
    }
    __syncthreads();

    const int lc2 = 2 * lane;
    const int col = c0 + lc2;
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = wid * 8 + ri;
        const int gr = t0 + r;
        if (gr < rows) {
            const size_t off = (size_t) gr * kWidth + col;
            const float2 d = *reinterpret_cast<const float2*>(dest + off);
            const float2 m = *reinterpret_cast<const float2*>(msg + off);
            const float2 gv = *reinterpret_cast<const float2*>(&sg[r][lc2]);
            const float2 fv = *reinterpret_cast<const float2*>(&sf[r][lc2]);
            *reinterpret_cast<float2*>(out + off) = make_float2(fmaf(fv.x, d.x, __fmul_rn(gv.x, m.x)), fmaf(fv.y, d.y, __fmul_rn(gv.y, m.y)));
        }
    }
#else
    union Smem {
        struct {
            alignas(16) float hs[kCuT][kCuHS];
            alignas(16) uint16_t wg[kCuC][kCuWS];
            alignas(16) uint16_t wf[kCuC][kCuWS];
        } mma;
        struct {
            alignas(16) float sg[kCuT][kCuHS];
            alignas(16) float sf[kCuT][kCuHS];
        } epi;
    };
    __shared__ __align__(16) Smem sm;
    auto& hs = sm.mma.hs;
    auto& wg = sm.mma.wg;
    auto& wf = sm.mma.wf;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int wtk = wid >> 1, wc = wid & 1;
    const int t0 = (int) blockIdx.x * kCuT, c0 = (int) blockIdx.y * kCuC;

    float acc_g[4][4] = {}, acc_f[4][4] = {};
    for (int k0 = 0; k0 < rank; k0 += kCuK) {
        const int kend = min(kCuK, rank - k0);
        if (kend == kCuK) {
#pragma unroll
            for (int q = tid; q < kCuT * (kCuK / 4); q += 32 * kCuW) {
                const int r = q / (kCuK / 4), k4 = (q % (kCuK / 4)) * 4;
                cp16_cg(&hs[r][k4], hid + (size_t) min(t0 + r, rows - 1) * rank + k0 + k4);
            }
#pragma unroll
            for (int q = tid; q < kCuC * (kCuK / 8); q += 32 * kCuW) {
                const int r = q / (kCuK / 8), k8 = (q % (kCuK / 8)) * 8;
                cp16_cg(&wg[r][k8], w_gf + (size_t) (c0 + r) * rank + k0 + k8);
                cp16_cg(&wf[r][k8], w_gf + (size_t) (kWidth + c0 + r) * rank + k0 + k8);
            }
#if !defined(__HIPCC__)
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::);
#endif
        } else {
            for (int q = tid; q < kCuT * (kCuK / 4); q += 32 * kCuW) {
                const int r = q / (kCuK / 4), k4 = (q % (kCuK / 4)) * 4;
                *reinterpret_cast<float4*>(&hs[r][k4]) =
                    k4 < kend ? *reinterpret_cast<const float4*>(hid + (size_t) min(t0 + r, rows - 1) * rank + k0 + k4)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            for (int q = tid; q < kCuC * (kCuK / 8); q += 32 * kCuW) {
                const int r = q / (kCuK / 8), k8 = (q % (kCuK / 8)) * 8;
                *reinterpret_cast<uint4*>(&wg[r][k8]) =
                    k8 < kend ? *reinterpret_cast<const uint4*>(w_gf + (size_t) (c0 + r) * rank + k0 + k8)
                              : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&wf[r][k8]) =
                    k8 < kend ? *reinterpret_cast<const uint4*>(w_gf + (size_t) (kWidth + c0 + r) * rank + k0 + k8)
                              : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        const float* ha = &hs[wtk * 16 + g][2 * c];
        const float* hb = &hs[wtk * 16 + 8 + g][2 * c];
#pragma unroll
        for (int k = 0; k < kCuK; k += 8) {
            if (k >= kend) break;
            const float2 fa = *reinterpret_cast<const float2*>(ha + k);
            const float2 fb = *reinterpret_cast<const float2*>(hb + k);
            const unsigned a0 = tf32_of(fa.x), a1 = tf32_of(fb.x), a2 = tf32_of(fa.y), a3 = tf32_of(fb.y);
            const unsigned l0 = tf32_of(fa.x - __uint_as_float(a0)), l1 = tf32_of(fb.x - __uint_as_float(a1));
            const unsigned l2 = tf32_of(fa.y - __uint_as_float(a2)), l3 = tf32_of(fb.y - __uint_as_float(a3));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned vg = *reinterpret_cast<const unsigned*>(&wg[wc * 32 + j * 8 + g][k + 2 * c]);
                const unsigned vf = *reinterpret_cast<const unsigned*>(&wf[wc * 32 + j * 8 + g][k + 2 * c]);
                mma_tf32_2(acc_g[j], a0, a1, a2, a3, l0, l1, l2, l3, vg);
                mma_tf32_2(acc_f[j], a0, a1, a2, a3, l0, l1, l2, l3, vf);
            }
        }
        __syncthreads();
    }

    // Reuse shared memory via Smem::epi to stage sg[64][68] and sf[64][68] for 100% coalesced row-wise HBM access.
    auto& sg = sm.epi.sg;
    auto& sf = sm.epi.sf;
    const int ra = wtk * 16 + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int lc = wc * 32 + j * 8 + 2 * c;
        *reinterpret_cast<float2*>(&sg[ra][lc]) = make_float2(tanhf(acc_g[j][0]), tanhf(acc_g[j][1]));
        *reinterpret_cast<float2*>(&sf[ra][lc]) = make_float2(1.f - tanhf(acc_f[j][0]), 1.f - tanhf(acc_f[j][1]));
        *reinterpret_cast<float2*>(&sg[rb][lc]) = make_float2(tanhf(acc_g[j][2]), tanhf(acc_g[j][3]));
        *reinterpret_cast<float2*>(&sf[rb][lc]) = make_float2(1.f - tanhf(acc_f[j][2]), 1.f - tanhf(acc_f[j][3]));
    }
    __syncthreads();

    // Now each of the 8 warps processes 8 rows sequentially; within each row, 32 lanes read/write 256 contiguous bytes (float2 per lane)!
    const int lc2 = 2 * lane;
    const int col = c0 + lc2;
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = wid * 8 + ri;
        const int gr = t0 + r;
        if (gr < rows) {
            const size_t off = (size_t) gr * kWidth + col;
            const float2 d = *reinterpret_cast<const float2*>(dest + off);
            const float2 m = *reinterpret_cast<const float2*>(msg + off);
            const float2 gv = *reinterpret_cast<const float2*>(&sg[r][lc2]);
            const float2 fv = *reinterpret_cast<const float2*>(&sf[r][lc2]);
            *reinterpret_cast<float2*>(out + off) = make_float2(fmaf(fv.x, d.x, __fmul_rn(gv.x, m.x)), fmaf(fv.y, d.y, __fmul_rn(gv.y, m.y)));
        }
    }
#endif
}


#if defined(__HIPCC__)
using v8bf16_t = short __attribute__((ext_vector_type(8)));
using v8f32_t  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float bf16_to_f32_u16(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
__device__ __forceinline__ void split_bf16(float f, uint16_t& hi, uint16_t& lo) {
    hi = f32_to_bf16_rn(f);
    lo = f32_to_bf16_rn(f - bf16_to_f32_u16(hi));
}

// Native gfx12 2-term BF16 WMMA ctrl_down: 64 rows x 64 outputs, K=kWidth in 64-wide stages, 8 warps (256 threads), ~29 KiB LDS.
__global__ void __launch_bounds__(256)
ctrl_down_prompt_gfx12_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                              const uint16_t* __restrict__ w_down, float* __restrict__ hid,
                              int rows, int rank) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int kT = 64, kN = 64, kK = 64, kS = 72;
    __shared__ __align__(16) uint16_t x_hi[kT][kS];
    __shared__ __align__(16) uint16_t x_lo[kT][kS];
    __shared__ __align__(16) uint16_t ws[kN][kS];
    __shared__ __align__(16) float    s_ss[2][kT];  // 0=dest, 1=msg

    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;      // 0..3 -> 16 rows each
    const int wn = wid & 1;       // 0..1 -> 32 cols each (2x16)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int t0 = (int) blockIdx.x * kT;
    const int nb = (int) blockIdx.y * kN;
    const int64_t w_ld = (int64_t) 2 * kWidth;

    if (tid < kT) { s_ss[0][tid] = 0.0f; s_ss[1][tid] = 0.0f; }
    __syncthreads();

    v8f32_t acc_d[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    v8f32_t acc_m[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};

    const auto run_half = [&](int which, const float* xsrc, int w_col0, v8f32_t (&acc)[2]) {
        // Each of 64 rows is loaded by 4 threads (tid = row*4 + sub, sub=0..3 -> 16 floats = 4x float4).
        const int lr = tid >> 2;
        const int sub = tid & 3;
        const int gr = min(t0 + lr, rows - 1);
        float row_ss = 0.0f;
        for (int k0 = 0; k0 < kWidth; k0 += kK) {
            const float* xp = xsrc + (size_t) gr * kWidth + k0 + sub * 16;
            uint16_t hi[16], lo[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = *reinterpret_cast<const float4*>(xp + q * 4);
                row_ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, row_ss))));
                split_bf16(v.x, hi[q * 4 + 0], lo[q * 4 + 0]);
                split_bf16(v.y, hi[q * 4 + 1], lo[q * 4 + 1]);
                split_bf16(v.z, hi[q * 4 + 2], lo[q * 4 + 2]);
                split_bf16(v.w, hi[q * 4 + 3], lo[q * 4 + 3]);
            }
            *reinterpret_cast<uint4*>(&x_hi[lr][sub * 16 + 0]) = *reinterpret_cast<const uint4*>(&hi[0]);
            *reinterpret_cast<uint4*>(&x_hi[lr][sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&hi[8]);
            *reinterpret_cast<uint4*>(&x_lo[lr][sub * 16 + 0]) = *reinterpret_cast<const uint4*>(&lo[0]);
            *reinterpret_cast<uint4*>(&x_lo[lr][sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&lo[8]);

            const int wn_r = min(nb + lr, rank - 1);
            const uint16_t* wp = w_down + (size_t) wn_r * w_ld + w_col0 + k0 + sub * 16;
            *reinterpret_cast<uint4*>(&ws[lr][sub * 16 + 0]) = *reinterpret_cast<const uint4*>(wp + 0);
            *reinterpret_cast<uint4*>(&ws[lr][sub * 16 + 8]) = *reinterpret_cast<const uint4*>(wp + 8);
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < kK; ks += 16) {
                const v8bf16_t ah = *reinterpret_cast<const v8bf16_t*>(&x_hi[wm * 16 + l_row][ks + l_hk]);
                const v8bf16_t al = *reinterpret_cast<const v8bf16_t*>(&x_lo[wm * 16 + l_row][ks + l_hk]);
                const v8bf16_t b0 = *reinterpret_cast<const v8bf16_t*>(&ws[wn * 32 + 0  + l_row][ks + l_hk]);
                const v8bf16_t b1 = *reinterpret_cast<const v8bf16_t*>(&ws[wn * 32 + 16 + l_row][ks + l_hk]);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, b0, acc[0]);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, b0, acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, b1, acc[1]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, b1, acc[1]);
            }
            __syncthreads();
        }
        // Reduce row_ss across the 4 threads (sub=0..3) of each row lr.
        row_ss = quad_sum_f(row_ss);
        if (sub == 0) s_ss[which][lr] = rsqrtf(row_ss / (float) kWidth + 1e-6f);
    };

    run_half(0, dest, 0, acc_d);
    run_half(1, msg, kWidth, acc_m);
    __syncthreads();

    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int col = nb + wn * 32 + nj * 16 + d_col;
        if (col >= rank) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 16 + d_r0 + i;
            const int t = t0 + lr;
            if (t < rows) {
                hid[(size_t) t * rank + col] = acc_d[nj][i] * s_ss[0][lr] + acc_m[nj][i] * s_ss[1][lr];
            }
        }
    }
#endif
}

// Native gfx12 2-term BF16 WMMA ctrl_up_blend: 64 rows x 64 channels, K=rank in 64-wide stages, 8 warps (256 threads).
__global__ void __launch_bounds__(256)
ctrl_up_blend_prompt_gfx12_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                                  const float* __restrict__ hid, const uint16_t* __restrict__ w_gf,
                                  float* __restrict__ out, int rows, int rank) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int kT = 64, kC = 64, kK = 32, kS = 40;
    union Smem {
        struct {
            alignas(16) uint16_t h_hi[kT][kS];
            alignas(16) uint16_t h_lo[kT][kS];
            alignas(16) uint16_t wg[kC][kS];
            alignas(16) uint16_t wf[kC][kS];
        } mma;
        struct {
            alignas(16) float sg[kT][kC];
            alignas(16) float sf[kT][kC];
        } epi;
    };
    __shared__ __align__(16) Smem sm;

    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;      // 0..3 -> 16 rows
    const int wn = wid & 1;       // 0..1 -> 32 cols (2x16)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int t0 = (int) blockIdx.x * kT;
    const int c0 = (int) blockIdx.y * kC;

    const int lr = tid >> 2;
    const int sub = tid & 3;
    const int gr = min(t0 + lr, rows - 1);

    v8f32_t acc_g[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
    v8f32_t acc_f[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};

    for (int k0 = 0; k0 < rank; k0 += kK) {
        const int kend = min(kK, rank - k0);
        uint16_t hi[8], lo[8];
        const int k_base = sub * 8;
        if (k_base + 8 <= kend) {
            const float* hp = hid + (size_t) gr * rank + k0 + k_base;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float4 v = *reinterpret_cast<const float4*>(hp + q * 4);
                split_bf16(v.x, hi[q * 4 + 0], lo[q * 4 + 0]);
                split_bf16(v.y, hi[q * 4 + 1], lo[q * 4 + 1]);
                split_bf16(v.z, hi[q * 4 + 2], lo[q * 4 + 2]);
                split_bf16(v.w, hi[q * 4 + 3], lo[q * 4 + 3]);
            }
            const uint16_t* wgp = w_gf + (size_t)(c0 + lr) * rank + k0 + k_base;
            const uint16_t* wfp = w_gf + (size_t)(kWidth + c0 + lr) * rank + k0 + k_base;
            *reinterpret_cast<uint4*>(&sm.mma.wg[lr][k_base]) = *reinterpret_cast<const uint4*>(wgp);
            *reinterpret_cast<uint4*>(&sm.mma.wf[lr][k_base]) = *reinterpret_cast<const uint4*>(wfp);
        } else {
            for (int j = 0; j < 8; ++j) {
                if (k_base + j < kend) {
                    split_bf16(hid[(size_t) gr * rank + k0 + k_base + j], hi[j], lo[j]);
                    sm.mma.wg[lr][k_base + j] = w_gf[(size_t)(c0 + lr) * rank + k0 + k_base + j];
                    sm.mma.wf[lr][k_base + j] = w_gf[(size_t)(kWidth + c0 + lr) * rank + k0 + k_base + j];
                } else {
                    hi[j] = 0; lo[j] = 0;
                    sm.mma.wg[lr][k_base + j] = 0;
                    sm.mma.wf[lr][k_base + j] = 0;
                }
            }
        }
        *reinterpret_cast<uint4*>(&sm.mma.h_hi[lr][k_base]) = *reinterpret_cast<const uint4*>(&hi[0]);
        *reinterpret_cast<uint4*>(&sm.mma.h_lo[lr][k_base]) = *reinterpret_cast<const uint4*>(&lo[0]);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < kK; ks += 16) {
            if (ks >= kend) break;
            const v8bf16_t ah  = *reinterpret_cast<const v8bf16_t*>(&sm.mma.h_hi[wm * 16 + l_row][ks + l_hk]);
            const v8bf16_t al  = *reinterpret_cast<const v8bf16_t*>(&sm.mma.h_lo[wm * 16 + l_row][ks + l_hk]);
            const v8bf16_t bg0 = *reinterpret_cast<const v8bf16_t*>(&sm.mma.wg[wn * 32 + 0  + l_row][ks + l_hk]);
            const v8bf16_t bg1 = *reinterpret_cast<const v8bf16_t*>(&sm.mma.wg[wn * 32 + 16 + l_row][ks + l_hk]);
            const v8bf16_t bf0 = *reinterpret_cast<const v8bf16_t*>(&sm.mma.wf[wn * 32 + 0  + l_row][ks + l_hk]);
            const v8bf16_t bf1 = *reinterpret_cast<const v8bf16_t*>(&sm.mma.wf[wn * 32 + 16 + l_row][ks + l_hk]);
            acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bg0, acc_g[0]);
            acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg0, acc_g[0]);
            acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bg1, acc_g[1]);
            acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg1, acc_g[1]);
            acc_f[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bf0, acc_f[0]);
            acc_f[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf0, acc_f[0]);
            acc_f[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, bf1, acc_f[1]);
            acc_f[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf1, acc_f[1]);
        }
        __syncthreads();
    }

    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int lc = wn * 32 + nj * 16 + d_col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm * 16 + d_r0 + i;
            sm.epi.sg[r][lc] = tanhf(acc_g[nj][i]);
            sm.epi.sf[r][lc] = 1.0f - tanhf(acc_f[nj][i]);
        }
    }
    __syncthreads();

    const int lc2 = 2 * lane;
    const int col = c0 + lc2;
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = wid * 8 + ri;
        const int row_g = t0 + r;
        if (row_g < rows) {
            const size_t off = (size_t) row_g * kWidth + col;
            const float2 d = *reinterpret_cast<const float2*>(dest + off);
            const float2 m = *reinterpret_cast<const float2*>(msg + off);
            const float2 gv = *reinterpret_cast<const float2*>(&sm.epi.sg[r][lc2]);
            const float2 fv = *reinterpret_cast<const float2*>(&sm.epi.sf[r][lc2]);
            *reinterpret_cast<float2*>(out + off) = make_float2(fmaf(fv.x, d.x, __fmul_rn(gv.x, m.x)),
                                                                fmaf(fv.y, d.y, __fmul_rn(gv.y, m.y)));
        }
    }
#endif
}

bool is_gfx12_prompt_ops() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 12) ? 1 : 0;
    return cached != 0;
}
#endif

}  // namespace

void ctrl_down_prompt(const float* dest, const float* msg, const uint16_t* w_down, int rows, int rank, float* hid, void* stream) {
    if (rows <= 0) return;
    if (rank <= 0 || rank % 16 != 0) throw std::runtime_error("inkling2 ctrl_down_prompt: rank");
#if defined(__HIPCC__)
    if (is_gfx12_prompt_ops()) {
        const dim3 grid((unsigned) ((rows + 63) / 64), (unsigned) ((rank + 63) / 64));
        ctrl_down_prompt_gfx12_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(dest, msg, w_down, hid, rows, rank);
        check("ctrl_down_prompt");
        return;
    }
#endif
    const dim3 grid((unsigned) ((rows + kCdT - 1) / kCdT), (unsigned) ((rank + kCdN - 1) / kCdN));
    ctrl_down_prompt_kernel<<<grid, 32 * kCdW, 0, (cudaStream_t) stream>>>(dest, msg, w_down, hid, rows, rank);
    check("ctrl_down_prompt");
}

void ctrl_up_blend_prompt(const float* dest, const float* msg, const float* hid, const uint16_t* w_gf, int rows, int rank,
                          float* out, void* stream) {
    if (rows <= 0) return;
    if (rank <= 0 || rank % 8 != 0) throw std::runtime_error("inkling2 ctrl_up_blend_prompt: rank");
#if defined(__HIPCC__)
    if (is_gfx12_prompt_ops()) {
        const dim3 grid((unsigned) ((rows + 63) / 64), (unsigned) (kWidth / 64));
        ctrl_up_blend_prompt_gfx12_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(dest, msg, hid, w_gf, out, rows, rank);
        check("ctrl_up_blend_prompt");
        return;
    }
#endif
    const dim3 grid((unsigned) ((rows + kCuT - 1) / kCuT), (unsigned) (kWidth / kCuC));
    ctrl_up_blend_prompt_kernel<<<grid, 32 * kCuW, 0, (cudaStream_t) stream>>>(dest, msg, hid, w_gf, out, rows, rank);
    check("ctrl_up_blend_prompt");
}

namespace {

// Matches block_q8_1_mmq (MMQ_Q8_1_DS_LAYOUT_D4): 4 float scales + 128 int8 codes = 144 bytes per 128 values.
// Writes 4 floats of a 32-value block (8 consecutive lanes -> 32 values) into prefill::q8 planes:
// int8 codes [rows][cols] and coalesced fp32 scales [cols / 32][sc_ld] (sc_ld = act_scale_ld(rows)).
__device__ __forceinline__ void emit_q8_planes_sub32(float4 v, int col, int r, int cols, int64_t sc_ld,
                                                     int8_t* __restrict__ codes, float* __restrict__ scales) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.x * id);
    const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.y * id);
    const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.z * id);
    const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.w * id);
    *reinterpret_cast<uint32_t*>(codes + (size_t) r * cols + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if ((threadIdx.x & 7) == 0) scales[(int64_t) (col >> 5) * sc_ld + r] = d;
}

constexpr int kNormQ8Threads = 288;   // 288 * 8 floats = kWidth (2304); 2 float4s per thread, 8 threads per 32-block
constexpr int kNormQ8Vecs = (kWidth / 4) / kNormQ8Threads;
static_assert(kNormQ8Threads * 4 * kNormQ8Vecs == kWidth, "kWidth splits across kNormQ8Threads float4s");

__global__ void __launch_bounds__(kNormQ8Threads)
    rms_norm_q8_planes_prompt_kernel(const float* __restrict__ x, const float* __restrict__ w, int rows, float eps,
                                     int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[kNormQ8Threads / 32];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) r * kWidth);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4 xv[kNormQ8Vecs];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormQ8Vecs; ++j) {
        const float4 v = x4[j * kNormQ8Threads + tid];
        xv[j] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kNormQ8Threads / 32; ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float) kWidth + eps);
#pragma unroll
    for (int j = 0; j < kNormQ8Vecs; ++j) {
        const int c4 = j * kNormQ8Threads + tid;
        const float4 wv = w4[c4];
        const float4 nv = make_float4(xv[j].x * inv * wv.x, xv[j].y * inv * wv.y,
                                      xv[j].z * inv * wv.z, xv[j].w * inv * wv.w);
        emit_q8_planes_sub32(nv, c4 * 4, r, kWidth, sc_ld, codes, scales);
    }
}

constexpr int kGateQ8Threads = 256;
static_assert((kHeads * kHeadDim) % (4 * kGateQ8Threads) == 0, "kHeads * kHeadDim splits into float4 blocks");

__global__ void __launch_bounds__(kGateQ8Threads)
    attn_gate_q8_planes_prompt_kernel(const float* __restrict__ attn, const float* __restrict__ yq, int64_t yq_ld,
                                      int rows, int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int r = (int) blockIdx.x;
    const int c4 = (int) blockIdx.y * kGateQ8Threads + (int) threadIdx.x;
    const int col = c4 * 4;
    const float4 a = *reinterpret_cast<const float4*>(attn + (size_t) r * (kHeads * kHeadDim) + col);
    const float4 g = *reinterpret_cast<const float4*>(yq + (size_t) r * yq_ld + kOffGate + col);
    const float4 v = make_float4(a.x / (1.f + expf(-g.x)), a.y / (1.f + expf(-g.y)),
                                 a.z / (1.f + expf(-g.z)), a.w / (1.f + expf(-g.w)));
    emit_q8_planes_sub32(v, col, r, kHeads * kHeadDim, sc_ld, codes, scales);
}

}  // namespace

void rms_norm_q8_planes_prompt(const float* x, const float* w, int rows, float eps, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t sc_ld = basalt::prefill::q8::act_scale_ld(rows);
    const size_t sc_off = ((size_t) rows * kWidth + 15) & ~size_t(15);
    rms_norm_q8_planes_prompt_kernel<<<(unsigned) rows, kNormQ8Threads, 0, (cudaStream_t) stream>>>(
        x, w, rows, eps, sc_ld, static_cast<int8_t*>(act),
        reinterpret_cast<float*>(static_cast<uint8_t*>(act) + sc_off));
    check("rms_norm_q8_planes_prompt");
}

void attn_gate_q8_planes_prompt(const float* attn, const float* yq, int64_t yq_ld, int rows, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t sc_ld = basalt::prefill::q8::act_scale_ld(rows);
    const size_t sc_off = ((size_t) rows * (kHeads * kHeadDim) + 15) & ~size_t(15);
    const dim3 grid((unsigned) rows, (unsigned) ((kHeads * kHeadDim) / (4 * kGateQ8Threads)));
    attn_gate_q8_planes_prompt_kernel<<<grid, kGateQ8Threads, 0, (cudaStream_t) stream>>>(
        attn, yq, yq_ld, rows, sc_ld, static_cast<int8_t*>(act),
        reinterpret_cast<float*>(static_cast<uint8_t*>(act) + sc_off));
    check("attn_gate_q8_planes_prompt");
}

namespace {

constexpr int kCombF16Threads = kWidth / 8;   // 288 threads: each owns 8 channels (1 uint4 fp16 -> 2 float4 fp32)
static_assert(kWidth % 8 == 0 && kCombF16Threads <= 1024, "kWidth splits into 8-half uint4s");

__global__ void __launch_bounds__(kCombF16Threads)
    moe_combine_f16_kernel(const uint16_t* __restrict__ out, const float* __restrict__ w, int k, float* __restrict__ y,
                           const int32_t* __restrict__ ids) {
    __shared__ float sw[32];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (tid < k) sw[tid] = w[(size_t) r * k + tid];
    __syncthreads();
    const uint4* out8 = reinterpret_cast<const uint4*>(out);
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < k; ++s) {
        if (ids && ids[(size_t) r * k + s] < 0) continue;   // another card's pair: no row here
        const float ws = sw[s];
        const uint4 u = out8[((size_t) r * k + s) * kCombF16Threads + tid];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        a0.x = fmaf(ws, f0.x, a0.x); a0.y = fmaf(ws, f0.y, a0.y);
        a0.z = fmaf(ws, f1.x, a0.z); a0.w = fmaf(ws, f1.y, a0.w);
        a1.x = fmaf(ws, f2.x, a1.x); a1.y = fmaf(ws, f2.y, a1.y);
        a1.z = fmaf(ws, f3.x, a1.z); a1.w = fmaf(ws, f3.y, a1.w);
    }
    float4* y4 = reinterpret_cast<float4*>(y + (size_t) r * kWidth);
    y4[2 * tid] = a0;
    y4[2 * tid + 1] = a1;
}

}  // namespace

void moe_combine_f16(const uint16_t* out, const float* w, int rows, int k, float* y, void* stream, const int32_t* ids) {
    if (rows <= 0) return;
    if (k <= 0 || k > 32) throw std::runtime_error("inkling2 moe_combine_f16: k");
    moe_combine_f16_kernel<<<(unsigned) rows, kCombF16Threads, 0, (cudaStream_t) stream>>>(out, w, k, y, ids);
    check("moe_combine_f16");
}

namespace {
__global__ void add_rows_kernel(const float4* __restrict__ x, float4* __restrict__ y, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 a = x[i], b = y[i];
        y[i] = make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
}
}  // namespace

void add_rows(const float* x, float* y, int rows, void* stream) {
    if (rows <= 0) return;
    static_assert(kWidth % 4 == 0, "rows are whole float4s");
    const int64_t n4 = (int64_t) rows * kWidth / 4;
    add_rows_kernel<<<(unsigned) std::min<int64_t>((n4 + 255) / 256, 4096), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), n4);
    check("add_rows");
}

namespace {
constexpr int kPlanRows = 1024;   // one block scans a thousand rows a step

// The rows with a choice on the second card (slot_map[expert] < 0), in row order.
__global__ void __launch_bounds__(kPlanRows) peer_rows_plan_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                   const int32_t* __restrict__ slot_map,
                                                                   int32_t* __restrict__ row_ix, int32_t* __restrict__ count) {
    __shared__ int wsum[kPlanRows / 32];
    __shared__ int carry;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < rows; base += kPlanRows) {
        const int r = base + tid;
        int f = 0;
        if (r < rows)
            for (int s = 0; s < k; ++s) f |= slot_map[ids[(size_t) r * k + s]] < 0;
        const unsigned b = __ballot_sync(0xffffffffu, f);
        if (lane == 0) wsum[w] = __popc(b);
        __syncthreads();
        int off = 0, all = 0;
        for (int i = 0; i < kPlanRows / 32; ++i) {
            off += i < w ? wsum[i] : 0;
            all += wsum[i];
        }
        if (f) row_ix[carry + off + __popc(b & ((1u << lane) - 1u))] = r;
        __syncthreads();
        if (tid == 0) carry += all;
        __syncthreads();
    }
    if (tid == 0) *count = carry;
}

// Compact row c of the rows, choices and weights is row row_ix[c] of them.
__global__ void peer_rows_gather_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, const float* __restrict__ w,
                                        int k, const int32_t* __restrict__ row_ix, float* __restrict__ x_c,
                                        int32_t* __restrict__ ids_c, float* __restrict__ w_c) {
    const int c = blockIdx.x, r = row_ix[c];
    for (int i = threadIdx.x; i < kWidth; i += blockDim.x) x_c[(size_t) c * kWidth + i] = x[(size_t) r * kWidth + i];
    if (threadIdx.x < k) {
        ids_c[(size_t) c * k + threadIdx.x] = ids[(size_t) r * k + threadIdx.x];
        w_c[(size_t) c * k + threadIdx.x] = w[(size_t) r * k + threadIdx.x];
    }
}

__global__ void peer_rows_add_kernel(const float* __restrict__ part, const int32_t* __restrict__ row_ix, float* __restrict__ y) {
    const int c = blockIdx.x, r = row_ix[c];
    for (int i = threadIdx.x; i < kWidth; i += blockDim.x) y[(size_t) r * kWidth + i] += part[(size_t) c * kWidth + i];
}
}  // namespace

void peer_rows_plan(const int32_t* ids, int rows, int k, const int32_t* slot_map, int32_t* row_ix, int32_t* count, void* stream) {
    peer_rows_plan_kernel<<<1, kPlanRows, 0, (cudaStream_t) stream>>>(ids, rows, k, slot_map, row_ix, count);
    check("peer_rows_plan");
}

void peer_rows_gather(const float* x, const int32_t* ids, const float* w, int k, const int32_t* row_ix, int count, float* x_c,
                      int32_t* ids_c, float* w_c, void* stream) {
    if (count <= 0) return;
    peer_rows_gather_kernel<<<(unsigned) count, 256, 0, (cudaStream_t) stream>>>(x, ids, w, k, row_ix, x_c, ids_c, w_c);
    check("peer_rows_gather");
}

void peer_rows_add(const float* part, const int32_t* row_ix, int count, float* y, void* stream) {
    if (count <= 0) return;
    peer_rows_add_kernel<<<(unsigned) count, 256, 0, (cudaStream_t) stream>>>(part, row_ix, y);
    check("peer_rows_add");
}

}  // namespace basalt::models::inkling2
