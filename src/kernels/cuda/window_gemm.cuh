// src/kernels/cuda/window_gemm.cuh - the decode window products' kernel for NVFP4, BF16 and Q8 matrices (see
// include/basalt/kernels/window_gemm.hpp; FP8 runs window_gemm_sliced.cuh).  No kernel is instantiated here.
//
// A work item is RS rows of each of NM matrices (NM 2: a SwiGLU pair, gate rows in the first warps, up rows in the
// others) over one slice of K; a warp owns 16 MW rows.  The grid is at most one wave of blocks, each taking items
// blockIdx.x, + gridDim.x, ...: their chunks of CH values stream in order through shared memory as one sequence (cp.async,
// ST stages, the first ones issued before the PDL wait since weights are constant), and each warp runs its rows over them on mma m16n8k16 with the window's rows as the columns, NT tiles of 8.  Thread (g, c) holds weight rows
// g and g + 8 of its warp and activation column g of each tile; in every 64-value block of K it takes values
// 16c .. 16c + 15 (for NVFP4 exactly one UE4M3 group per row), step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and
// {2c+8, 2c+9} values 16c + 4s + 2, +3, and multiplies the same values of its activation column, so the sums are plain
// dot products.  With several slices each block writes its sums to the workspace, and the last block of a row tile to
// finish (a ticket) adds them in slice order and applies the epilogue.  The slice count depends on the call's shapes and
// the device only, never on T: a column's bits are the same at any T and any NT.
//
// Adapts the launch protocol of Infernix's decode products (Apache-2.0, by Ian Ranson and the Infernix contributors;
// see THIRD_PARTY_LICENSES): weights staged before the PDL wait, dependents started once the weights are read.
#pragma once

#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include "basalt/gpu/runtime.hpp"
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#elif !defined(BASALT_BACKEND_HIP)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace basalt::kernels::wgemm::detail {

struct Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];   // NVFP4 scale planes
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    const float* row_scales[kMaxMatrices];   // F8: a scale per row, or null
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int64_t row_off[kMaxMatrices];   // the matrix's first row in the workspace's rows
    int tile0[kMaxMatrices + 1];     // the matrix's first tile (tile0[n]: all tiles)
    int n;
    int64_t K, part_rows;
    int T, tiles, ks, cps, nchunks, epi;
    int groups;            // kRows-row groups of the T rows: group j is rows 64j .. 64j + 63, with its own workspace part
    const uint16_t* act;   // bf16 rows
    uint16_t* act_out;     // SwiGLU: h as the next product's bf16 rows ([16][rows]), or null
    float* partial;
    int32_t* tickets;
};

template <int F, int RS, int NM, int CH, int ST>
struct Cfg {
    static constexpr int kThreads = 32 * NM * RS / 16;   // with one 16-row tile per warp
    static constexpr int CB = F == (int) Format::Q8 ? CH : F == (int) Format::Bf16 ? 2 * CH : CH / 2;   // weight bytes per row per chunk
    static constexpr int P = CB / 16;                                        // 16-byte pieces per row per chunk
    static constexpr int SB = F == (int) Format::Nvfp4 ? (CH / 64) * RS * 4 : F == (int) Format::Q8 ? RS * (CH / 16) : 0;   // scale bytes per matrix per chunk
    static constexpr int MB = RS * CB + SB;                                  // bytes per matrix per stage
    static constexpr int kStage = NM * MB;
    static constexpr int kSmem = ST * kStage;
    static constexpr int kScalePiece = RS / 8;                               // a scale tile line's bytes for RS rows
    static_assert(RS % 16 == 0 && CH % 64 == 0, "window gemm: tile shape");
    static_assert(F != (int) Format::Nvfp4 || (RS == 32 || RS == 64 || RS == 128), "window gemm: NVFP4 rows per block");
};

// the piece a row's 16-byte piece q lands on in shared memory (bank spread for the reads below)
template <int F, int P> __device__ __forceinline__ int swz(int r) {
    if constexpr (F == (int) Format::Q8) return P >= 8 ? (r & 1) << 2 : 0;
    else if constexpr (F == (int) Format::Bf16) return P >= 16 ? (r & 1) << 3 : 0;
    else if constexpr (P >= 8) return (r & 3) << 1;
    else if constexpr (P == 4) return ((r >> 1) & 1) << 1;
    else return 0;
}

#if defined(__HIPCC__)
template <int N> __device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    if constexpr (N == 16) basalt::gpu::cp_sync_16(smem, gmem);
    else if constexpr (N == 8) basalt::gpu::cp_sync_8(smem, gmem);
    else basalt::gpu::cp_sync_4(smem, gmem);
}
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    basalt::gpu::mma_m16n8k16_f32_bf16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
}

#if defined(BASALT_HIP_GFX11) || defined(__gfx1200__) || defined(__gfx1201__)
#define BASALT_WGEMM_HIP_WMMA 1
__device__ __forceinline__ int wgemm_wmma_m_row(int i, int lane) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return (lane >> 4) * 8 + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ float wgemm_e4m3_to_f32(uint32_t byte) {
#if defined(BASALT_HIP_GFX11)
    const uint32_t h2 = basalt::gpu::e4m3x2_to_f16x2_bits(byte & 0xFFu);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
#else
    const __half_raw hr = __hip_cvt_fp8_to_halfraw(static_cast<__hip_fp8_storage_t>(byte & 0xFFu), __HIP_E4M3);
    return __half2float(__half(hr));
#endif
}

__device__ __forceinline__ float wgemm_e2m1_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t em = (mag <= 1u) ? (mag ? 0x3F000000u : 0u) : (0x3F000000u + (mag << 22));
    return __uint_as_float(em | ((nib & 8u) << 28));
}

#if defined(BASALT_HIP_GFX11)
__device__ __forceinline__ void wgemm_nvfp4_8_to_bf16x4_h2(uint32_t w, __half2 vs, uint32_t (&out)[4]) {
    // Every E2M1 x UE4M3 product is exact in both FP16 (max 2688, min nonzero 2^-10) and BF16 (<=7 sig bits).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint32_t sel = 0x000C000Cu | ((b & 0x07u) << 8) | ((b & 0x70u) << 20);
        const uint32_t pk = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
                          | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
        const float2 fl = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&pk), vs));
        out[i] = __builtin_amdgcn_perm(__float_as_uint(fl.y), __float_as_uint(fl.x), 0x07060302u);
    }
}
#endif

__device__ __forceinline__ void wgemm_nvfp4_8_to_bf16x4(uint32_t w, float sc, uint32_t (&out)[4]) {
#if defined(BASALT_HIP_GFX11)
    const __half hs = __float2half_rn(sc);
    wgemm_nvfp4_8_to_bf16x4_h2(w, __half2(hs, hs), out);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const float f0 = wgemm_e2m1_to_f32(b & 0xFu) * sc;
        const float f1 = wgemm_e2m1_to_f32(b >> 4) * sc;
        // Exact: E2M1 (3 sig bits) * E4M3 (4 sig bits) <= 7 sig bits -> low 16 bits of FP32 are 0.
        out[i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    }
#endif
}

__device__ __forceinline__ void wgemm_s8_8_to_bf16x4(uint32_t w0, uint32_t w1, float sc, uint32_t (&out)[4]) {
    const uint32_t ws[2] = {w0, w1};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int8_t b0 = static_cast<int8_t>(ws[j] & 0xFFu);
        const int8_t b1 = static_cast<int8_t>((ws[j] >> 8) & 0xFFu);
        const int8_t b2 = static_cast<int8_t>((ws[j] >> 16) & 0xFFu);
        const int8_t b3 = static_cast<int8_t>((ws[j] >> 24) & 0xFFu);
        const __hip_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc);
        const __hip_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
        out[2 * j]     = *reinterpret_cast<const uint32_t*>(&p0);
        out[2 * j + 1] = *reinterpret_cast<const uint32_t*>(&p1);
    }
}
#endif
__device__ __forceinline__ unsigned s8x2_bf16(unsigned x) {
    const float f0 = __int_as_float(0x4B000000 | ((x ^ 0x80u) & 0xffu)) - 8388736.0f;
    const float f1 = __int_as_float(0x4B000000 | (((x >> 8) ^ 0x80u) & 0xffu)) - 8388736.0f;
    const __nv_bfloat162 p = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const unsigned*>(&p);
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    const __nv_bfloat162 pa = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 pb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 pd = __hmul2(pa, pb);
    return *reinterpret_cast<const unsigned*>(&pd);
}
__device__ __forceinline__ uint4 ld_nc16(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}
#else
template <int N> __device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two int8 (the low 16 bits of x, the low byte the lower half) as bf16x2, exact
__device__ __forceinline__ unsigned s8x2_bf16(unsigned x) {
    const float f0 = __int_as_float(0x4B000000 | ((x ^ 0x80u) & 0xffu)) - 8388736.0f;
    const float f1 = __int_as_float(0x4B000000 | (((x >> 8) ^ 0x80u) & 0xffu)) - 8388736.0f;
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(f1), "f"(f0));
    return h;
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ uint4 ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
#endif

// CS: warps a row tile's columns are split over (each warp NT tiles of the call's CS NT): more warps an item for wide
// windows, every column's sums still made by one warp in the same order
template <int F, int RS, int NM, int CH, int ST, int NT, int MW, int CS = 1>
__global__ __launch_bounds__((Cfg<F, RS, NM, CH, ST>::kThreads * CS / MW), 1) void wgemm_kernel(const Args a) {
    using C = Cfg<F, RS, NM, CH, ST>;
    constexpr bool kBf16 = F == (int) Format::Bf16, kQ8 = F == (int) Format::Q8;
    constexpr int KB = CH / 64;                       // 64-value blocks per chunk
    constexpr int kWarpsPerM = RS / (16 * MW);        // warps per matrix
    constexpr int kThreads = 32 * NM * kWarpsPerM * CS;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last;
    // With ST == 1 (HIP), smem is dead during the epilogue; reuse it for SwiGLU xchg to cut LDS in half (+2.3x occupancy).
    constexpr bool kReuseSmemXchg = (ST == 1 && NM == 2 && C::kSmem >= (int) (RS * kRows * sizeof(float)));
    __shared__ float xchg_buf[(NM == 2 && !kReuseSmemXchg) ? RS * kRows : 1];
    float* const xchg = kReuseSmemXchg ? reinterpret_cast<float*>(smem) : xchg_buf;
#if defined(BASALT_BACKEND_HIP) && !defined(__gfx1200__) && !defined(__gfx1201__)
    constexpr bool kUseE2m1LdsLut = (F == (int) Format::Nvfp4);
#else
    constexpr bool kUseE2m1LdsLut = false;
#endif
    __shared__ float2 e2m1_lut[kUseE2m1LdsLut ? 256 : 1];
    if constexpr (kUseE2m1LdsLut) {
        constexpr float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (int idx = threadIdx.x; idx < 256; idx += kThreads) {
            const int lo = idx & 15, hi = idx >> 4;
            e2m1_lut[idx] = make_float2((lo & 8) ? -kE2m1[lo & 7] : kE2m1[lo & 7],
                                        (hi & 8) ? -kE2m1[hi & 7] : kE2m1[hi & 7]);
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    // an item of the grid is (row tile, K slice, row group), the group fastest: the blocks that run together read the
    // same weights, so a call of several groups reads each weight tile once from memory
    const int ks = a.ks, groups = a.groups, items = a.tiles * ks * groups, G = gridDim.x;
    const int64_t row_bytes = kQ8 ? a.K : kBf16 ? 2 * a.K : a.K / 2;

    // a work item is (row tile, K slice); a block takes items blockIdx.x, + G, ... and streams their chunks as one
    // sequence through the stages
    auto matrix_of = [&](int tile) {
        int mi = 0;
        if constexpr (NM == 1)
            while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
        return mi;
    };
    auto chunks_of = [&](int item) { return min(a.cps, a.nchunks - ((item / groups) % ks) * a.cps); };
    auto issue = [&](int item, int i, int stage) {
        item /= groups;
        const int tile = item / ks, mi = matrix_of(tile);
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int64_t kc = (int64_t) ((item % ks) * a.cps + i);   // chunk index along K
        uint8_t* st = smem + stage * C::kStage;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int mat = NM == 1 ? mi : m;
            const uint8_t* W = a.w[mat];
            const int64_t rows = a.rows[mat];
            uint8_t* sm = st + m * C::MB;
#ifdef BASALT_BACKEND_HIP
            if constexpr (F == (int) Format::Nvfp4 && (KB * 32) == kThreads &&
                          ((RS * C::P) == 4 * kThreads || (RS * C::P) == 2 * kThreads)) {
                const uint8_t* Wk = W + kc * C::CB;
                const uint8_t* S = a.sp[mat];
                const int64_t tbase = (row0 >> 7) * (a.K / 64);
                const int quart = (int) ((row0 & 127) >> 5) * 4;
                const int skb = threadIdx.x >> 5, sl = threadIdx.x & 31;
                const uint8_t* sp_src = S + (tbase + kc * KB + skb) * 512 + sl * 16 + quart;
                uint8_t* sp_dst = sm + RS * C::CB + skb * RS * 4 + sl * C::kScalePiece;
                // Issue scale load alongside the first pair of 16B weight loads so scale HBM latency is fully hidden.
                const int p0 = threadIdx.x, p1 = p0 + kThreads;
                const int r0 = p0 / C::P, q0 = p0 - r0 * C::P;
                const int r1 = p1 / C::P, q1 = p1 - r1 * C::P;
                const uint4 v0 = *(const uint4*) (Wk + min(row0 + r0, rows - 1) * row_bytes + q0 * 16);
                const uint4 v1 = *(const uint4*) (Wk + min(row0 + r1, rows - 1) * row_bytes + q1 * 16);
                if constexpr (C::kScalePiece == 8) {
                    const uint2 sv = *(const uint2*) sp_src;
                    *(uint4*) (sm + r0 * C::CB + ((q0 ^ swz<F, C::P>(r0)) << 4)) = v0;
                    *(uint4*) (sm + r1 * C::CB + ((q1 ^ swz<F, C::P>(r1)) << 4)) = v1;
                    *(uint2*) sp_dst = sv;
                } else {
                    const uint32_t sv = *(const uint32_t*) sp_src;
                    *(uint4*) (sm + r0 * C::CB + ((q0 ^ swz<F, C::P>(r0)) << 4)) = v0;
                    *(uint4*) (sm + r1 * C::CB + ((q1 ^ swz<F, C::P>(r1)) << 4)) = v1;
                    *(uint32_t*) sp_dst = sv;
                }
                if constexpr ((RS * C::P) == 4 * kThreads) {
                    const int p2 = p0 + 2 * kThreads, p3 = p0 + 3 * kThreads;
                    const int r2 = p2 / C::P, q2 = p2 - r2 * C::P;
                    const int r3 = p3 / C::P, q3 = p3 - r3 * C::P;
                    const uint4 v2 = *(const uint4*) (Wk + min(row0 + r2, rows - 1) * row_bytes + q2 * 16);
                    const uint4 v3 = *(const uint4*) (Wk + min(row0 + r3, rows - 1) * row_bytes + q3 * 16);
                    *(uint4*) (sm + r2 * C::CB + ((q2 ^ swz<F, C::P>(r2)) << 4)) = v2;
                    *(uint4*) (sm + r3 * C::CB + ((q3 ^ swz<F, C::P>(r3)) << 4)) = v3;
                }
            } else
#endif
            {
                for (int p = threadIdx.x; p < RS * C::P; p += kThreads) {
                    const int r = p / C::P, q = p - r * C::P;
                    const int64_t row = min(row0 + r, rows - 1);   // rows past the last read the last (not written)
                    cp_async<16>(sm + r * C::CB + ((q ^ swz<F, C::P>(r)) << 4), W + row * row_bytes + kc * C::CB + q * 16);
                }
                if constexpr (kQ8) {   // each row's CH / 32 fp16 scales of the chunk
                    const uint8_t* S = a.sp[mat];
                    for (int r = threadIdx.x; r < RS; r += kThreads) {
                        const int64_t row = min(row0 + r, rows - 1);
                        cp_async<CH / 16>(sm + RS * C::CB + r * (CH / 16), S + row * (a.K / 16) + kc * (CH / 16));
                    }
                }
                if constexpr (F == (int) Format::Nvfp4) {
                    const uint8_t* S = a.sp[mat];
                    const int64_t tbase = (row0 >> 7) * (a.K / 64);
                    const int quart = (int) ((row0 & 127) >> 5) * 4;
                    for (int p = threadIdx.x; p < KB * 32; p += kThreads) {
                        const int kb = p >> 5, l = p & 31;
                        cp_async<C::kScalePiece>(sm + RS * C::CB + kb * RS * 4 + l * C::kScalePiece,
                                                 S + (tbase + kc * KB + kb) * 512 + l * 16 + quart);
                    }
                }
            }
        }
    };
    int iss_item = blockIdx.x, iss_c = 0, iss_q = 0;
    int iss_n = iss_item < items ? chunks_of(iss_item) : 0;
    auto issue_next = [&]() {
        if (iss_item < items) {
            issue(iss_item, iss_c, iss_q % ST);
            ++iss_q;
            if (++iss_c == iss_n) {
                iss_c = 0;
                iss_item += G;
                if (iss_item < items) iss_n = chunks_of(iss_item);
            }
        }
        cp_commit();
    };

#pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue_next();
    pdl_wait();   // the activations and the workspace come from the kernels before this one
    // the next kernel may take SM room as blocks finish and stage its weights meanwhile; only after the wait, since a
    // dependent may read what the kernel before this one wrote before its own wait
    pdl_launch_dependents();

    const int wl = warp % (NM * kWarpsPerM), ct0 = (warp / (NM * kWarpsPerM)) * NT * 8;   // ct0: the warp's first column
    const int wm = NM == 1 ? 0 : wl / kWarpsPerM;   // this warp's matrix slot in the stage
    const int rw = wl % kWarpsPerM;
    int q = 0;   // chunks consumed
#if defined(BASALT_WGEMM_HIP_WMMA)
    constexpr int N16 = (NT + 1) / 2;   // 16-column native Wave32 WMMA tiles (NT=1,2 -> 1; NT=4 -> 2; NT=8 -> 4)
    constexpr int kWarpCols = NT * 8;
    const int l16 = lane & 15;
    const int lh = lane >> 4;
    for (int item = blockIdx.x; item < items; item += G) {
        const int grp = item % groups, wi = item / groups;
        const int tile = wi / ks, slice = wi % ks, mi = matrix_of(tile);
        const int T = min(kRows, a.T - grp * kRows), c0 = grp * kRows;
        const int col_lim = min(T, ct0 + kWarpCols);
        bool live16[N16];
        const uint16_t* xcol16[N16];
#pragma unroll
        for (int n16 = 0; n16 < N16; ++n16) {
            const int act_col = ct0 + n16 * 16 + l16;
            live16[n16] = act_col < col_lim;
            xcol16[n16] = a.act + (int64_t) (c0 + act_col) * a.K;
        }
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int n = chunks_of(item);
        const int64_t k0 = (int64_t) slice * a.cps * CH;
        basalt::gpu::wmma_v8f32 acc[MW][N16];
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int n16 = 0; n16 < N16; ++n16) acc[mt][n16] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
        for (int i = 0; i < n; ++i, ++q) {
            issue_next();
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* sm = smem + (q % ST) * C::kStage + wm * C::MB;
            const int64_t chunk_k = k0 + (int64_t) i * CH;
#pragma unroll 1
            for (int b = 0; b < KB; ++b) {
                const int64_t sub_k = chunk_k + b * 64;
                auto run_ks16 = [&](int ks16) {
                    const int64_t kk = sub_k + ks16 * 16;
                    // Load activation operands va[n16] (M = col, K = kk..kk+15) directly in native WMMA layout
#if defined(__gfx1200__) || defined(__gfx1201__)
                    basalt::gpu::wmma_v8bf16 va[N16];
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16) {
                        uint4 v0 = live16[n16] ? ld_nc16(xcol16[n16] + kk + lh * 8) : make_uint4(0, 0, 0, 0);
                        __builtin_memcpy(&va[n16], &v0, 16);
                    }
#else
                    basalt::gpu::wmma_v16bf16 va[N16];
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16) {
                        uint4 v[2];
                        if (live16[n16]) {
                            v[0] = ld_nc16(xcol16[n16] + kk);
                            v[1] = ld_nc16(xcol16[n16] + kk + 8);
                        } else {
                            v[0] = make_uint4(0, 0, 0, 0);
                            v[1] = make_uint4(0, 0, 0, 0);
                        }
                        __builtin_memcpy(&va[n16], v, 32);
                    }
#endif
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt) {
                        const int rl = (rw * MW + mt) * 16 + l16;
                        const uint8_t* qr = sm + rl * C::CB;
#if defined(__gfx1200__) || defined(__gfx1201__)
                        uint32_t wu[4];
                        if constexpr (kBf16) {
                            const int pc = 8 * b + 2 * ks16 + lh;
                            const uint4 p = *(const uint4*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4));
                            wu[0] = p.x; wu[1] = p.y; wu[2] = p.z; wu[3] = p.w;
                        } else if constexpr (kQ8) {
                            const int pc = 4 * b + ks16;
                            const uint2 w = *(const uint2*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4) + lh * 8);
                            const __half* ss = (const __half*) (sm + RS * C::CB);
                            const float sc_f = __bfloat162float(
                                __float2bfloat16_rn(__half2float(ss[rl * (CH / 32) + 2 * b + (ks16 >> 1)])));
                            wgemm_s8_8_to_bf16x4(w.x, w.y, sc_f, wu);
                        } else {
                            const int pc = 2 * b + (ks16 >> 1), half = (ks16 & 1) * 8 + lh * 4;
                            const uint32_t w = *(const uint32_t*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4) + half);
                            const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                            const float sc_f = wgemm_e4m3_to_f32(ss[(rl & 31) * C::kScalePiece + (rl >> 5) * 4 + ks16]);
                            wgemm_nvfp4_8_to_bf16x4(w, sc_f, wu);
                        }
                        basalt::gpu::wmma_v8bf16 vb;
                        __builtin_memcpy(&vb, wu, 16);
#pragma unroll
                        for (int n16 = 0; n16 < N16; ++n16) {
                            acc[mt][n16] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va[n16], vb, acc[mt][n16]);
                        }
#else
                        uint32_t wu[8];
                        if constexpr (kBf16) {
                            const int pc = 8 * b + 2 * ks16;
                            const uint4 p0 = *(const uint4*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4));
                            const uint4 p1 = *(const uint4*) (qr + (((pc + 1) ^ swz<F, C::P>(rl)) << 4));
                            wu[0] = p0.x; wu[1] = p0.y; wu[2] = p0.z; wu[3] = p0.w;
                            wu[4] = p1.x; wu[5] = p1.y; wu[6] = p1.z; wu[7] = p1.w;
                        } else if constexpr (kQ8) {
                            const int pc = 4 * b + ks16;
                            const uint4 w = *(const uint4*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4));
                            const __half* ss = (const __half*) (sm + RS * C::CB);
                            const float sc_f = __bfloat162float(
                                __float2bfloat16_rn(__half2float(ss[rl * (CH / 32) + 2 * b + (ks16 >> 1)])));
                            wgemm_s8_8_to_bf16x4(w.x, w.y, sc_f, *reinterpret_cast<uint32_t(*)[4]>(wu));
                            wgemm_s8_8_to_bf16x4(w.z, w.w, sc_f, *reinterpret_cast<uint32_t(*)[4]>(wu + 4));
                        } else {
                            const int pc = 2 * b + (ks16 >> 1), half = (ks16 & 1) * 8;
                            const uint2 w = *(const uint2*) (qr + ((pc ^ swz<F, C::P>(rl)) << 4) + half);
                            const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                            const uint32_t sb = ss[(rl & 31) * C::kScalePiece + (rl >> 5) * 4 + ks16];
                            const float sc_f = wgemm_e4m3_to_f32((uint8_t) sb);
                            auto unpack4 = [&](uint32_t word, int dst) {
                                const float2 p0 = e2m1_lut[word & 255u];
                                const float2 p1 = e2m1_lut[(word >> 8) & 255u];
                                const float2 p2 = e2m1_lut[(word >> 16) & 255u];
                                const float2 p3 = e2m1_lut[word >> 24];
                                auto pk = [&](float2 p) {
                                    uint32_t u0, u1;
                                    const float f0 = p.x * sc_f, f1 = p.y * sc_f;
                                    __builtin_memcpy(&u0, &f0, 4);
                                    __builtin_memcpy(&u1, &f1, 4);
                                    return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
                                };
                                wu[dst + 0] = pk(p0);
                                wu[dst + 1] = pk(p1);
                                wu[dst + 2] = pk(p2);
                                wu[dst + 3] = pk(p3);
                            };
                            unpack4(w.x, 0);
                            unpack4(w.y, 4);
                        }
                        basalt::gpu::wmma_v16bf16 vb;
                        __builtin_memcpy(&vb, wu, 32);
#pragma unroll
                        for (int n16 = 0; n16 < N16; ++n16) {
                            acc[mt][n16] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va[n16], vb, acc[mt][n16]);
                        }
#endif
                    }
                };
                if constexpr (kUseE2m1LdsLut && NT <= 2) {
#pragma unroll
                    for (int ks16 = 0; ks16 < 4; ++ks16) run_ks16(ks16);
                } else {
#pragma unroll 1
                    for (int ks16 = 0; ks16 < 4; ++ks16) run_ks16(ks16);
                }
            }
            __syncthreads();
        }

        // ---- native WMMA epilogue: col = ct0 + n16*16 + wgemm_wmma_m_row(j, lane), r = row0 + (rw*MW + mt)*16 + l16
        const int mat = NM == 1 ? mi : wm;
        const int64_t rows = a.rows[mat];
        bool final_block = true;
        if (ks > 1) {
            float* const gpart = a.partial + (int64_t) grp * ks * kRows * a.part_rows;
            int32_t* const gtick = a.tickets + (int64_t) grp * a.tiles;
            float* part = gpart + (int64_t) slice * kRows * a.part_rows + a.row_off[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int64_t r = row0 + (rw * MW + mt) * 16 + l16;
                if (r < rows) {
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16)
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int col = ct0 + n16 * 16 + wgemm_wmma_m_row(j, lane);
                            if (col < col_lim) part[(int64_t) col * a.part_rows + r] = acc[mt][n16][j];
                        }
                }
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(gtick + tile, 1) == ks - 1;
            __syncthreads();
            final_block = last;
            if (final_block) {
                __threadfence();
                const float* base = gpart + a.row_off[mat];
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16) acc[mt][n16] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int k = 0; k < ks; ++k) {
                    const float* bk = base + (int64_t) k * kRows * a.part_rows;
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt) {
                        const int64_t r = row0 + (rw * MW + mt) * 16 + l16;
                        if (r < rows) {
#pragma unroll
                            for (int n16 = 0; n16 < N16; ++n16)
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int col = ct0 + n16 * 16 + wgemm_wmma_m_row(j, lane);
                                    if (col < col_lim) acc[mt][n16][j] += __ldcg(bk + (int64_t) col * a.part_rows + r);
                                }
                        }
                    }
                }
                if (threadIdx.x == 0) gtick[tile] = 0;
            }
        }
        if (!final_block) continue;
        if constexpr (NM == 2) {
            const float su = a.scale[1] ? *a.scale[1] : 1.0f, sg = a.scale[0] ? *a.scale[0] : 1.0f;
            if (wm == 1) {
#pragma unroll
                for (int mt = 0; mt < MW; ++mt) {
                    const int rl = (rw * MW + mt) * 16 + l16;
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16)
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int col = ct0 + n16 * 16 + wgemm_wmma_m_row(j, lane);
                            if (col < col_lim) xchg[rl * kRows + col] = acc[mt][n16][j] * su;
                        }
                }
            }
            __syncthreads();
            if (wm == 0) {
#pragma unroll
                for (int mt = 0; mt < MW; ++mt) {
                    const int rl = (rw * MW + mt) * 16 + l16;
                    if (row0 + rl >= rows) continue;
#pragma unroll
                    for (int n16 = 0; n16 < N16; ++n16)
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int col = ct0 + n16 * 16 + wgemm_wmma_m_row(j, lane);
                            if (col >= col_lim) continue;
                            const float gv = acc[mt][n16][j] * sg, uv = xchg[rl * kRows + col];
                            const float hv = gv / (1.0f + expf(-gv)) * uv;
                            const int64_t cg = c0 + col;
                            if (a.y[0]) a.y[0][cg * a.ld_y[0] + row0 + rl] = hv;
                            if (a.act_out) a.act_out[cg * rows + row0 + rl] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                        }
                }
            }
            __syncthreads();
        } else {
            const float sc = a.scale[mat] ? *a.scale[mat] : 1.0f;
            float* y = a.y[mat];
            const int64_t ld = a.ld_y[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int64_t r = row0 + (rw * MW + mt) * 16 + l16;
                if (r >= rows) continue;
#pragma unroll
                for (int n16 = 0; n16 < N16; ++n16)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int col = ct0 + n16 * 16 + wgemm_wmma_m_row(j, lane);
                        if (col >= col_lim) continue;
                        const float v = acc[mt][n16][j] * sc;
                        const int64_t cg = c0 + col;
                        if (a.epi == (int) Epilogue::AddBf16) {
                            uint16_t* d16 = a.y16[mat] + cg * ld + r;
                            *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                                __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc[mt][n16][j], sc))));
                            continue;
                        }
                        float* dst = y + cg * ld + r;
                        if (a.epi == (int) Epilogue::Add) *dst += v;
                        else *dst = v;
                    }
            }
        }
    }
#else
    for (int item = blockIdx.x; item < items; item += G) {
        const int grp = item % groups, wi = item / groups;
        const int tile = wi / ks, slice = wi % ks, mi = matrix_of(tile);
        const int T = min(kRows, a.T - grp * kRows), c0 = grp * kRows;   // the group's rows and its first row
        bool live[NT];
        const uint16_t* xcol[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            live[t] = ct0 + t * 8 + g < T;
            xcol[t] = a.act + (int64_t) (c0 + ct0 + t * 8 + g) * a.K + 16 * c;
        }
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int n = chunks_of(item);
        const int64_t k0 = (int64_t) slice * a.cps * CH;
        float acc[MW][NT][4];
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[mt][t][0] = acc[mt][t][1] = acc[mt][t][2] = acc[mt][t][3] = 0.0f;

        // the activations of chunk i + 1 load while chunk i computes (NT <= 2), per-chunk (NT == 4), or per-subchunk (NT == 8).
        // On HIP (wave32 WMMA + synchronous staging), holding full KB=4 activation chunks for NT >= 2 spills 200+ bytes
        // per thread to scratch; loading per-subchunk keeps all NT >= 2 kernels at zero scratch spill.
#if defined(BASALT_BACKEND_HIP)
        constexpr bool kAhead = NT == 1;
        constexpr bool kPerSub = NT >= 2;
#else
        constexpr bool kAhead = NT <= 2;
        constexpr bool kPerSub = NT > 4;
#endif
        constexpr int kHoldB = kPerSub ? 1 : KB;
        uint4 na[kHoldB][NT], nb[kHoldB][NT];
        auto load_x = [&](int i) {
#pragma unroll
            for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint16_t* xp = xcol[t] + k0 + i * CH + b * 64;
                    na[b][t] = live[t] ? ld_nc16(xp) : make_uint4(0, 0, 0, 0);
                    nb[b][t] = live[t] ? ld_nc16(xp + 8) : make_uint4(0, 0, 0, 0);
                }
        };
        if constexpr (kAhead) load_x(0);
        for (int i = 0; i < n; ++i, ++q) {
            issue_next();
            if constexpr (!kAhead && !kPerSub) load_x(i);
            uint4 xa[kHoldB][NT], xb[kHoldB][NT];
            if constexpr (!kPerSub) {
#pragma unroll
                for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        xa[b][t] = na[b][t];
                        xb[b][t] = nb[b][t];
                    }
            }
            if (kAhead && i + 1 < n) load_x(i + 1);
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* sm = smem + (q % ST) * C::kStage + wm * C::MB;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int r0l = (rw * MW + mt) * 16 + g, r1l = r0l + 8;
                const uint8_t* q0 = sm + r0l * C::CB;
                const uint8_t* q1 = sm + r1l * C::CB;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    unsigned a0[4], a1[4], a2[4], a3[4];   // step s: rows g, g + 8 at k-slots 2c.., then 2c + 8..
                    if constexpr (kBf16) {   // values 16c .. 16c + 15 as eight bf16 pairs, two 16-byte pieces
                        const int pc = 8 * b + 2 * c;
                        const uint4 p0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p1 = *(const uint4*) (q0 + (((pc + 1) ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p2 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const uint4 p3 = *(const uint4*) (q1 + (((pc + 1) ^ swz<F, C::P>(r1l)) << 4));
                        const unsigned w0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                        const unsigned w1[8] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = w0[2 * s];
                            a1[s] = w1[2 * s];
                            a2[s] = w0[2 * s + 1];
                            a3[s] = w1[2 * s + 1];
                        }
                    } else if constexpr (kQ8) {   // values 16c .. 16c + 15: half of 32-value block 2b + c / 2
                        const int pc = 4 * b + c;
                        const uint4 w0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 w1 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const __half* ss = (const __half*) (sm + RS * C::CB);
                        const int jb = 2 * b + (c >> 1);
                        const unsigned short s0 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r0l * (CH / 32) + jb])));
                        const unsigned short s1 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r1l * (CH / 32) + jb])));
                        const unsigned sc0 = s0 | ((unsigned) s0 << 16), sc1 = s1 | ((unsigned) s1 << 16);
                        const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = bf16x2_mul(s8x2_bf16(u0[s]), sc0);
                            a1[s] = bf16x2_mul(s8x2_bf16(u1[s]), sc1);
                            a2[s] = bf16x2_mul(s8x2_bf16(u0[s] >> 16), sc0);
                            a3[s] = bf16x2_mul(s8x2_bf16(u1[s] >> 16), sc1);
                        }
                    } else {
                        const int pc = 2 * b + (c >> 1), half = (c & 1) * 8;
                        const uint2 w0 = *(const uint2*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4) + half);
                        const uint2 w1 = *(const uint2*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4) + half);
                        const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                        const unsigned s0 = ss[(r0l & 31) * C::kScalePiece + (r0l >> 5) * 4 + c];
                        const unsigned s1 = ss[(r1l & 31) * C::kScalePiece + (r1l >> 5) * 4 + c];
                        const unsigned sc0 = e4m3x2_bf16x2(s0 | (s0 << 8)), sc1 = e4m3x2_bf16x2(s1 | (s1 << 8));
                        unsigned h0[8], h1[8];
                        e2m1x8_bf16x2_scaled(w0.x, sc0, *reinterpret_cast<unsigned(*)[4]>(h0));
                        e2m1x8_bf16x2_scaled(w0.y, sc0, *reinterpret_cast<unsigned(*)[4]>(h0 + 4));
                        e2m1x8_bf16x2_scaled(w1.x, sc1, *reinterpret_cast<unsigned(*)[4]>(h1));
                        e2m1x8_bf16x2_scaled(w1.y, sc1, *reinterpret_cast<unsigned(*)[4]>(h1 + 4));
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = h0[2 * s];
                            a1[s] = h1[2 * s];
                            a2[s] = h0[2 * s + 1];
                            a3[s] = h1[2 * s + 1];
                        }
                    }
                    if constexpr (kPerSub) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const uint16_t* xp = xcol[t] + k0 + i * CH + b * 64;
                            xa[0][t] = live[t] ? ld_nc16(xp) : make_uint4(0, 0, 0, 0);
                            xb[0][t] = live[t] ? ld_nc16(xp + 8) : make_uint4(0, 0, 0, 0);
                        }
                    }
                    const int bi = !kPerSub ? b : 0;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const unsigned xw[8] = {xa[bi][t].x, xa[bi][t].y, xa[bi][t].z, xa[bi][t].w,
                                                xb[bi][t].x, xb[bi][t].y, xb[bi][t].z, xb[bi][t].w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) mma(acc[mt][t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
            __syncthreads();
        }
        // (dependents were started at the top: see the trigger before the wait)

        // ---- the item's epilogue: its slice's sums to the workspace, the last slice of the tile adds them in order
        const int mat = NM == 1 ? mi : wm;
        const int64_t rows = a.rows[mat];
        bool final_block = true;
        if (ks > 1) {
            float* const gpart = a.partial + (int64_t) grp * ks * kRows * a.part_rows;
            int32_t* const gtick = a.tickets + (int64_t) grp * a.tiles;
            float* part = gpart + (int64_t) slice * kRows * a.part_rows + a.row_off[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T && r < rows) part[col * a.part_rows + r] = acc[mt][t][j];
                    }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(gtick + tile, 1) == ks - 1;
            __syncthreads();
            final_block = last;
            if (final_block) {
                __threadfence();
                const float* base = gpart + a.row_off[mat];
                // slice by slice, every element's load of a slice issued together (each element still sums its
                // slices in order from 0)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[mt][t][j] = 0.0f;
                for (int k = 0; k < ks; ++k) {
                    const float* bk = base + (int64_t) k * kRows * a.part_rows;
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                        for (int t = 0; t < NT; ++t)
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int col = ct0 + t * 8 + 2 * c + (j & 1);
                                const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                                if (col < T && r < rows) acc[mt][t][j] += __ldcg(bk + (int64_t) col * a.part_rows + r);
                            }
                }
                if (threadIdx.x == 0) gtick[tile] = 0;
            }
        }
        if (!final_block) continue;
        if constexpr (NM == 2) {
            // SwiGLU: the up warps hand their rows to the gate warps
            const float su = a.scale[1] ? *a.scale[1] : 1.0f, sg = a.scale[0] ? *a.scale[0] : 1.0f;
            if (wm == 1)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int rl = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                            if (col < T) xchg[rl * kRows + col] = acc[mt][t][j] * su;
                        }
            __syncthreads();
            if (wm == 0)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int rl = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                            if (col >= T || row0 + rl >= rows) continue;
                            const float gv = acc[mt][t][j] * sg, uv = xchg[rl * kRows + col];
                            const float hv = gv / (1.0f + expf(-gv)) * uv;
                            const int64_t cg = c0 + col;
                            if (a.y[0]) a.y[0][cg * a.ld_y[0] + row0 + rl] = hv;
                            if (a.act_out) a.act_out[cg * rows + row0 + rl] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                        }
            __syncthreads();   // xchg is free for the next item
        } else {
            const float sc = a.scale[mat] ? *a.scale[mat] : 1.0f;
            float* y = a.y[mat];
            const int64_t ld = a.ld_y[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col >= T || r >= rows) continue;
                        const float v = acc[mt][t][j] * sc;
                        const int64_t cg = c0 + col;
                        if (a.epi == (int) Epilogue::AddBf16) {
                            uint16_t* d16 = a.y16[mat] + cg * ld + r;
                            // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
                            *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                                __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc[mt][t][j], sc))));
                            continue;
                        }
                        float* dst = y + cg * ld + r;
                        if (a.epi == (int) Epilogue::Add) *dst += v;
                        else *dst = v;
                    }
        }
    }
#endif
    cp_wait<0>();
}

/// A kernel instantiation as the host dispatch sees it.
struct Kernel {
    void (*fn)(Args) = nullptr;
    int threads = 0, smem = 0, rs = 0, ch = 0, nm = 1;
};

}  // namespace basalt::kernels::wgemm::detail
