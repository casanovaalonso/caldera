// src/kernels/cuda/window_gemm_sliced.cuh - the decode window products against FP8 E4M3 matrices, K sliced across a
// block's warps (see include/basalt/kernels/window_gemm.hpp).  No kernel is instantiated here.
//
// A block owns 16 rows of one matrix over the whole K; its KW warps each take a fixed slice of every group of KW * 64 KB
// values (warp w: values w * 64 KB .. + 64 KB - 1 of the group), so there is no split across blocks, no workspace and
// no ticket.  The group's weights and the window's activation rows stream through ST shared-memory stages together
// (cp.async; the first stages' weights issued before the PDL wait, since they are constant).  Thread (g, c) of a warp
// holds weight rows g and g + 8 and activation column g of each 8-column tile; in each 64-value block of its slice it
// takes values 16c .. 16c + 15, step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and {2c+8, 2c+9} values 16c + 4s + 2,
// +3, and multiplies the same values of its activation column, so the sums are plain dot products.  The warps' sums
// meet in shared memory and are added in warp order.  KW and KB depend on the call's shapes only, and the column tiles
// (NT) never meet: a column's bits are the same at any T and any NT.
//
// Adapts the layout of Infernix's fp8_a16_sliced_k_mma (Apache-2.0, by Ian Ranson and the Infernix contributors; see
// THIRD_PARTY_LICENSES): a 16-row block over the whole K, warps on fixed K slices, the activations staged beside the
// weights, the slices reduced in the block.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

template <int KW, int KB, int NT, int ST>
struct SlicedCfg {
    static constexpr int kThreads = 32 * KW;
    static constexpr int kTileK = 64 * KB;           // values of a warp's slice per group
    static constexpr int kGroupK = KW * kTileK;      // values per group
    static constexpr int kCols = 8 * NT;             // activation rows a stage holds
    static constexpr int kWBytes = 16 * kGroupK;     // E4M3 weights per stage: [KW][16][kTileK]
    static constexpr int kABytes = kCols * kGroupK * 2;   // bf16 activations per stage: [KW][kCols][kTileK]
    static constexpr int kStage = kWBytes + kABytes;
    static constexpr int kPartStride = 20;           // floats per column of a warp's sums (16 rows, padded for banks)
    static constexpr int kPart = KW * kCols * kPartStride * 4;   // over the stages once the last group is read
#if defined(__HIPCC__)
    static constexpr int kSmem = kPart;
#else
    static constexpr int kSmem = ST * kStage > kPart ? ST * kStage : kPart;
#endif
    static_assert(KW == 2 || KW == 4 || KW == 8, "window gemm: warps per block");
};

#if defined(__HIPCC__)
__device__ __forceinline__ uint16_t e4m3_to_bf16_exact(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t em   = b & 0x7Fu;
    if (em == 0u) return static_cast<uint16_t>(sign);
    if (em == 0x7Fu) return static_cast<uint16_t>(sign | 0x7FC0u);
    if (em >= 8u) {
        const uint32_t exp_f32   = (em >> 3) + 120u;
        const uint32_t mant_bf16 = (em & 7u) << 4;
        return static_cast<uint16_t>(sign | (exp_f32 << 7) | mant_bf16);
    }
    const uint32_t u = __float_as_uint(static_cast<float>(em) * 0.001953125f);
    return static_cast<uint16_t>(sign | (u >> 16));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
#endif

template <int N> __device__ __forceinline__ void cp_async_ca(void* smem, const void* gmem) {
#if defined(__HIPCC__)
    if constexpr (N == 16) basalt::gpu::cp_sync_16(smem, gmem);
    else if constexpr (N == 8) basalt::gpu::cp_sync_8(smem, gmem);
    else basalt::gpu::cp_sync_4(smem, gmem);
#else
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
#endif
}

// One block's 16 rows: tile `tile` of the call's tiles.
template <int KW, int KB, int NT, int ST>
__device__ __forceinline__ void sliced_stage(const Args& a, int tile, uint8_t* smem) {
    using C = SlicedCfg<KW, KB, NT, ST>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16, rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const int groups = (int) (K / C::kGroupK), T = a.T;

#if defined(__HIPCC__)
    using v8f32 = float __attribute__((ext_vector_type(8)));
    constexpr int kTBlocks = (C::kCols + 15) / 16;
    const int l_row = lane & 15;
    const int half  = lane >> 4;
    const int64_t wr = min(row0 + l_row, rows - 1);
    const uint8_t* W_row = W + wr * K;
    float* part = reinterpret_cast<float*>(smem);

    v8f32 acc[kTBlocks];
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) acc[tb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8bf16 = short __attribute__((ext_vector_type(8)));
    using v2f32 = float __attribute__((ext_vector_type(2)));
    const int l_hk = half * 8;
    const uint16_t* act_col[kTBlocks];
    bool col_ok[kTBlocks];
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        col_ok[tb] = (col < T);
        act_col[tb] = col_ok[tb] ? (a.act + (int64_t) col * K) : nullptr;
    }
    for (int grp = 0; grp < groups; ++grp) {
        const int64_t k_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK;
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            const int64_t kb_off = k_base + b * 64 + l_hk;
            const uint2 pk[4] = {
                *reinterpret_cast<const uint2*>(W_row + kb_off),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 16),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 32),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 48),
            };
            if constexpr (kTBlocks == 1) {
                const uint4 xp[4] = {
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off)      : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 16) : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 32) : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 48) : make_uint4(0u, 0u, 0u, 0u),
                };
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const v2f32 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, false);
                    const v2f32 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, true);
                    const v2f32 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, false);
                    const v2f32 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, true);
                    // E4M3->F32 has zero lower-20 mantissa bits (and quiet NaN 0x7FC00000); v_perm is exact BF16 RN.
                    const uint32_t bf[4] = {
                        __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f2[1]), __float_as_uint(f2[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f3[1]), __float_as_uint(f3[0]), 0x07060302u),
                    };
                    v8bf16 va, vb;
                    __builtin_memcpy(&va, bf, 16);
                    __builtin_memcpy(&vb, &xp[ks], 16);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc[0]);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int64_t k_off = kb_off + ks * 16;
                    const v2f32 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, false);
                    const v2f32 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, true);
                    const v2f32 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, false);
                    const v2f32 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, true);
                    const uint32_t bf[4] = {
                        __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f2[1]), __float_as_uint(f2[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f3[1]), __float_as_uint(f3[0]), 0x07060302u),
                    };
                    v8bf16 va;
                    __builtin_memcpy(&va, bf, 16);
#pragma unroll
                    for (int tb = 0; tb < kTBlocks; ++tb) {
                        uint4 xp = col_ok[tb] ? *reinterpret_cast<const uint4*>(act_col[tb] + k_off)
                                              : make_uint4(0u, 0u, 0u, 0u);
                        v8bf16 vb;
                        __builtin_memcpy(&vb, &xp, 16);
                        acc[tb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc[tb]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        if (col < T) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part[(warp * C::kCols + col) * C::kPartStride + (l_hk + i)] = acc[tb][i];
            }
        }
    }
#else
#if defined(BASALT_HIP_GFX103)
    constexpr bool kUse4Lane = true;
#elif defined(BASALT_HIP_GFX11)
    constexpr bool kUse4Lane = (NT <= 4);
#else
    constexpr bool kUse4Lane = false;
#endif
    if constexpr (kUse4Lane) {
    // Native RDNA 2 coalesced FP8xBF16 GEMV/small-T path:
    // - 4 lanes per weight row (64-byte coalesced cache line per row, 2 passes cover all 16 rows)
    // - Zero LDS LUT, zero emulated WMMA, zero __shfl inside K-loop, zero wasted columns for T < 16
    // - Bit-exact E4M3 -> 2^-8 * FP16 -> F32 unpack (scale 2^8 folded once after K-reduction)
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int k_sub = (lane & 3) * 16;
    const uint8_t* W0 = W + min(row0 + r0, rows - 1) * K;
    const uint8_t* W1 = W + min(row0 + r1, rows - 1) * K;

    auto e4m3x2_to_f16x2 = [](uint32_t word, uint32_t sel) -> uint32_t {
        const uint32_t p = __builtin_amdgcn_perm(0u, word, sel);
        return (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    };
    auto dot_u4_bf16 = [e4m3x2_to_f16x2](uint4 wq, uint4 xa, uint4 xb, float acc) -> float {
        const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
        const uint32_t xu[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t f0 = e4m3x2_to_f16x2(wu[u], 0x010C000Cu);
            const uint32_t f1 = e4m3x2_to_f16x2(wu[u], 0x030C020Cu);
            _Float16 h00, h01, h10, h11;
            const uint16_t lo0 = static_cast<uint16_t>(f0 & 0xFFFFu);
            const uint16_t hi0 = static_cast<uint16_t>(f0 >> 16);
            const uint16_t lo1 = static_cast<uint16_t>(f1 & 0xFFFFu);
            const uint16_t hi1 = static_cast<uint16_t>(f1 >> 16);
            __builtin_memcpy(&h00, &lo0, 2);
            __builtin_memcpy(&h01, &hi0, 2);
            __builtin_memcpy(&h10, &lo1, 2);
            __builtin_memcpy(&h11, &hi1, 2);
            const uint32_t x0 = xu[2 * u + 0];
            const uint32_t x1 = xu[2 * u + 1];
            acc = fmaf(static_cast<float>(h00), __uint_as_float(x0 << 16), acc);
            acc = fmaf(static_cast<float>(h01), __uint_as_float(x0 & 0xFFFF0000u), acc);
            acc = fmaf(static_cast<float>(h10), __uint_as_float(x1 << 16), acc);
            acc = fmaf(static_cast<float>(h11), __uint_as_float(x1 & 0xFFFF0000u), acc);
        }
        return acc;
    };

    if (T == 1) {
        float acc0 = 0.0f, acc1 = 0.0f;
        const uint16_t* act0 = a.act;
        if (groups > 0) {
            const int64_t k_first = (int64_t) warp * C::kTileK + k_sub;
            uint4 w0_cur = *reinterpret_cast<const uint4*>(W0 + k_first);
            uint4 w1_cur = *reinterpret_cast<const uint4*>(W1 + k_first);
            uint4 xa_cur = *reinterpret_cast<const uint4*>(act0 + k_first);
            uint4 xb_cur = *reinterpret_cast<const uint4*>(act0 + k_first + 8);
#pragma unroll 1
            for (int grp = 0; grp < groups; ++grp) {
                const int64_t k_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK + k_sub;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    const bool has_nxt = (b + 1 < KB) || (grp + 1 < groups);
                    const int64_t k_nxt = (b + 1 < KB)
                        ? (k_base + (b + 1) * 64)
                        : ((int64_t) (grp + 1) * C::kGroupK + (int64_t) warp * C::kTileK + k_sub);
                    uint4 w0_nxt, w1_nxt, xa_nxt, xb_nxt;
                    if (has_nxt) {
                        w0_nxt = *reinterpret_cast<const uint4*>(W0 + k_nxt);
                        w1_nxt = *reinterpret_cast<const uint4*>(W1 + k_nxt);
                        xa_nxt = *reinterpret_cast<const uint4*>(act0 + k_nxt);
                        xb_nxt = *reinterpret_cast<const uint4*>(act0 + k_nxt + 8);
                    }
                    acc0 = dot_u4_bf16(w0_cur, xa_cur, xb_cur, acc0);
                    acc1 = dot_u4_bf16(w1_cur, xa_cur, xb_cur, acc1);
                    w0_cur = w0_nxt;
                    w1_cur = w1_nxt;
                    xa_cur = xa_nxt;
                    xb_cur = xb_nxt;
                }
            }
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if ((lane & 3) == 0) {
            part[(warp * C::kCols + 0) * C::kPartStride + r0] = acc0 * 256.0f;
            part[(warp * C::kCols + 0) * C::kPartStride + r1] = acc1 * 256.0f;
        }
    } else {
        float acc0[C::kCols];
        float acc1[C::kCols];
#pragma unroll
        for (int col = 0; col < C::kCols; ++col) {
            acc0[col] = 0.0f;
            acc1[col] = 0.0f;
        }
        auto unpack_w_f32 = [e4m3x2_to_f16x2](uint4 wq, float (&wf)[16]) {
            const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t f0 = e4m3x2_to_f16x2(wu[u], 0x010C000Cu);
                const uint32_t f1 = e4m3x2_to_f16x2(wu[u], 0x030C020Cu);
                _Float16 h00, h01, h10, h11;
                const uint16_t lo0 = static_cast<uint16_t>(f0 & 0xFFFFu);
                const uint16_t hi0 = static_cast<uint16_t>(f0 >> 16);
                const uint16_t lo1 = static_cast<uint16_t>(f1 & 0xFFFFu);
                const uint16_t hi1 = static_cast<uint16_t>(f1 >> 16);
                __builtin_memcpy(&h00, &lo0, 2);
                __builtin_memcpy(&h01, &hi0, 2);
                __builtin_memcpy(&h10, &lo1, 2);
                __builtin_memcpy(&h11, &hi1, 2);
                wf[4 * u + 0] = static_cast<float>(h00);
                wf[4 * u + 1] = static_cast<float>(h01);
                wf[4 * u + 2] = static_cast<float>(h10);
                wf[4 * u + 3] = static_cast<float>(h11);
            }
        };
#pragma unroll 1
        for (int grp = 0; grp < groups; ++grp) {
            const int64_t k_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK + k_sub;
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const int64_t k_off = k_base + b * 64;
                const uint4 w0 = *reinterpret_cast<const uint4*>(W0 + k_off);
                const uint4 w1 = *reinterpret_cast<const uint4*>(W1 + k_off);
                float wf0[16], wf1[16];
                unpack_w_f32(w0, wf0);
                unpack_w_f32(w1, wf1);
                for (int col = 0; col < T; ++col) {
                    const uint16_t* act_c = a.act + (int64_t) col * K + k_off;
                    const uint4 xa = *reinterpret_cast<const uint4*>(act_c);
                    const uint4 xb = *reinterpret_cast<const uint4*>(act_c + 8);
                    const uint32_t xu[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float s0 = acc0[col], s1 = acc1[col];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float x_lo = __uint_as_float(xu[u] << 16);
                        const float x_hi = __uint_as_float(xu[u] & 0xFFFF0000u);
                        s0 = fmaf(wf0[2 * u + 0], x_lo, s0);
                        s0 = fmaf(wf0[2 * u + 1], x_hi, s0);
                        s1 = fmaf(wf1[2 * u + 0], x_lo, s1);
                        s1 = fmaf(wf1[2 * u + 1], x_hi, s1);
                    }
                    acc0[col] = s0;
                    acc1[col] = s1;
                }
            }
        }
        for (int col = 0; col < T; ++col) {
            float s0 = acc0[col];
            float s1 = acc1[col];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if ((lane & 3) == 0) {
                part[(warp * C::kCols + col) * C::kPartStride + r0] = s0 * 256.0f;
                part[(warp * C::kCols + col) * C::kPartStride + r1] = s1 * 256.0f;
            }
        }
    }
    } else {
    __shared__ uint32_t e4m3_bf16_lut[256];
    for (int i = threadIdx.x; i < 256; i += C::kThreads) {
        e4m3_bf16_lut[i] = static_cast<uint32_t>(e4m3_to_bf16_exact(static_cast<uint32_t>(i)));
    }
    __syncthreads();
    using v16bf16 = short __attribute__((ext_vector_type(16)));
    // Hoist activation row pointers and bounds outside the K loop (never nullptr -> global_load).
    const uint16_t* act_row[kTBlocks];
    bool col_ok[kTBlocks];
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        col_ok[tb] = (col < T);
        act_row[tb] = col_ok[tb] ? (a.act + (int64_t) col * K) : a.act;
    }
    auto unpack_w = [&](const uint4& wq) -> v16bf16 {
        const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
        uint32_t wa32[8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t p  = wu[u];
            const uint32_t l0 = e4m3_bf16_lut[p & 0xFFu];
            const uint32_t l1 = e4m3_bf16_lut[(p >> 8) & 0xFFu];
            const uint32_t l2 = e4m3_bf16_lut[(p >> 16) & 0xFFu];
            const uint32_t l3 = e4m3_bf16_lut[p >> 24];
            wa32[2 * u + 0] = __builtin_amdgcn_perm(l1, l0, 0x05040100u);
            wa32[2 * u + 1] = __builtin_amdgcn_perm(l3, l2, 0x05040100u);
        }
        v16bf16 va;
        __builtin_memcpy(&va, wa32, 32);
        return va;
    };
    auto consume_ks = [&](int64_t k_off, const uint4& wq) {
        const v16bf16 va = unpack_w(wq);
#pragma unroll
        for (int tb = 0; tb < kTBlocks; ++tb) {
            v16bf16 vb;
            if (col_ok[tb]) {
                const uint4 xa = *reinterpret_cast<const uint4*>(act_row[tb] + k_off);
                const uint4 xb = *reinterpret_cast<const uint4*>(act_row[tb] + k_off + 8);
                uint4 xab[2] = {xa, xb};
                __builtin_memcpy(&vb, xab, 32);
            } else {
                vb = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
            acc[tb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc[tb]);
        }
    };
    if constexpr (KB == 1) {
        if (groups > 0) {
            const int64_t k_cur = (int64_t) warp * C::kTileK;
            uint4 w_cur = *reinterpret_cast<const uint4*>(W_row + k_cur);
            if constexpr (kTBlocks == 1) {
                uint4 xa_cur = make_uint4(0u, 0u, 0u, 0u);
                uint4 xb_cur = make_uint4(0u, 0u, 0u, 0u);
                if (col_ok[0]) {
                    xa_cur = *reinterpret_cast<const uint4*>(act_row[0] + k_cur);
                    xb_cur = *reinterpret_cast<const uint4*>(act_row[0] + k_cur + 8);
                }
                for (int grp = 0; grp < groups; ++grp) {
                    const int64_t g_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const bool has_nxt = (ks < 3) || (grp + 1 < groups);
                        const int64_t k_nxt = (ks < 3)
                            ? (g_base + (ks + 1) * 16)
                            : ((int64_t) (grp + 1) * C::kGroupK + (int64_t) warp * C::kTileK);
                        uint4 w_nxt, xa_nxt = make_uint4(0u, 0u, 0u, 0u), xb_nxt = make_uint4(0u, 0u, 0u, 0u);
                        if (has_nxt) {
                            w_nxt = *reinterpret_cast<const uint4*>(W_row + k_nxt);
                            if (col_ok[0]) {
                                xa_nxt = *reinterpret_cast<const uint4*>(act_row[0] + k_nxt);
                                xb_nxt = *reinterpret_cast<const uint4*>(act_row[0] + k_nxt + 8);
                            }
                        }
                        const v16bf16 va = unpack_w(w_cur);
                        uint4 xab[2] = {xa_cur, xb_cur};
                        v16bf16 vb;
                        __builtin_memcpy(&vb, xab, 32);
                        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc[0]);
                        w_cur = w_nxt;
                        xa_cur = xa_nxt;
                        xb_cur = xb_nxt;
                    }
                }
            } else {
                for (int grp = 0; grp < groups; ++grp) {
                    const int64_t g_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int64_t k_off = g_base + ks * 16;
                        const bool has_nxt = (ks < 3) || (grp + 1 < groups);
                        const int64_t k_nxt = (ks < 3)
                            ? (g_base + (ks + 1) * 16)
                            : ((int64_t) (grp + 1) * C::kGroupK + (int64_t) warp * C::kTileK);
                        uint4 w_nxt;
                        if (has_nxt) w_nxt = *reinterpret_cast<const uint4*>(W_row + k_nxt);
                        consume_ks(k_off, w_cur);
                        w_cur = w_nxt;
                    }
                }
            }
        }
    } else {
        for (int grp = 0; grp < groups; ++grp) {
            const int64_t k_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK;
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const int64_t kb_off = k_base + b * 64;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int64_t k_off = kb_off + ks * 16;
                    const uint4 wq = *reinterpret_cast<const uint4*>(W_row + k_off);
                    consume_ks(k_off, wq);
                }
            }
        }
    }
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        if (col < T) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part[(warp * C::kCols + col) * C::kPartStride + (half + 2 * i)] = acc[tb][i];
            }
        }
    }
    }
#endif
    __syncthreads();
#else
    // a weight row's 16-byte piece q of a warp's slice lands on piece q ^ wz(r); an activation row's on q ^ (t & 1)
    auto wz = [](int r) { return KB >= 2 ? (r & 1) << 2 : 0; };
    auto issue_w = [&](int stage, int grp) {
        uint8_t* st = smem + stage * C::kStage;
        constexpr int kPieces = 16 * (C::kGroupK / 16), kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;
        for (int p = threadIdx.x; p < kPieces; p += C::kThreads) {
            const int r = p / kPerRow, j = p - r * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t row = min(row0 + r, rows - 1);   // rows past the last read the last (not written)
            cp_async<16>(st + (w * 16 + r) * C::kTileK + ((q ^ wz(r)) << 4), W + row * K + (int64_t) grp * C::kGroupK + j * 16);
        }
    };
    auto issue_a = [&](int stage, int grp) {   // the live rows only: the other columns' sums are never read
        uint8_t* st = smem + stage * C::kStage + C::kWBytes;
        constexpr int kPerRow = C::kGroupK / 8, kPerSlice = C::kTileK / 8;
        const int n = T * kPerRow;
        for (int p = threadIdx.x; p < n; p += C::kThreads) {
            const int t = p / kPerRow, j = p - t * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            cp_async_ca<16>(st + (w * C::kCols + t) * (2 * C::kTileK) + ((q ^ (t & 1)) << 4),
                            a.act + (int64_t) t * K + (int64_t) grp * C::kGroupK + j * 8);
        }
    };

#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < groups) issue_w(s, s);
        cp_commit();
    }
    pdl_wait();   // the activations come from the kernels before this one
    pdl_launch_dependents();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < groups) issue_a(s, s);
        cp_commit();
    }

    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    for (int grp = 0; grp < groups; ++grp) {
        const int stage = grp % ST;
        cp_wait<ST - 1>();
        __syncthreads();
        const uint8_t* ws = smem + stage * C::kStage + warp * 16 * C::kTileK;
        const uint8_t* as = smem + stage * C::kStage + C::kWBytes + warp * C::kCols * (2 * C::kTileK);
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            const int pc = 4 * b + c;
            const uint4 w0 = *(const uint4*) (ws + g * C::kTileK + ((pc ^ wz(g)) << 4));
            const uint4 w1 = *(const uint4*) (ws + (g + 8) * C::kTileK + ((pc ^ wz(g + 8)) << 4));
            const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
            unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                a0[s] = e4m3x2_bf16x2(u0[s]);
                a1[s] = e4m3x2_bf16x2(u1[s]);
                a2[s] = e4m3x2_bf16x2(u0[s] >> 16);
                a3[s] = e4m3x2_bf16x2(u1[s] >> 16);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t * 8 >= T) continue;   // the whole tile past the window
                const int col = t * 8 + g, xq = 8 * b + 2 * c;
                const uint8_t* xr = as + col * (2 * C::kTileK);
                const uint4 xa = *(const uint4*) (xr + ((xq ^ (col & 1)) << 4));
                const uint4 xb = *(const uint4*) (xr + (((xq + 1) ^ (col & 1)) << 4));
                const unsigned xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int s = 0; s < 4; ++s) mma(acc[t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
            }
        }
        __syncthreads();
        if (grp + ST < groups) {
            issue_w(stage, grp + ST);
            issue_a(stage, grp + ST);
        }
        cp_commit();
    }
    cp_wait<0>();

    // the warps' sums, added in warp order, then the epilogue (every warp is past its last read of the stages)
    float* part = (float*) smem;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = t * 8 + 2 * c + (j & 1), r = g + 8 * (j >> 1);
            part[(warp * C::kCols + col) * C::kPartStride + r] = acc[t][j];
        }
    __syncthreads();
#endif
    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    for (int e = threadIdx.x; e < T * 16; e += C::kThreads) {
        const int col = e >> 4, r = e & 15;
        float sum = part[col * C::kPartStride + r];
#pragma unroll
        for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
        const int64_t row = row0 + r;
        if (row >= rows) continue;
        const float scr = rsc ? rsc[row] : sc;
        if (a.epi == (int) Epilogue::AddBf16) {
            uint16_t* d16 = a.y16[mi] + col * ld + row;
            // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
#if defined(__HIPCC__)
            const float cur = __uint_as_float(static_cast<uint32_t>(*d16) << 16);
            float prod = __fmul_rn(sum, scr);
            asm volatile("" : "+v"(prod));
            *d16 = f32_to_bf16_rn_bits(__fadd_rn(cur, prod));
#else
            *d16 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, scr))));
#endif
            continue;
        }
        float* dst = a.y[mi] + col * ld + row;
        const float v = __fmul_rn(sum, scr);
        if (a.epi == (int) Epilogue::Add) *dst += v;
        else *dst = v;
    }
}

template <int KW, int KB, int NT, int ST>
__global__ __launch_bounds__((SlicedCfg<KW, KB, NT, ST>::kThreads)) void wgemm_sliced_kernel(const Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    sliced_stage<KW, KB, NT, ST>(a, blockIdx.x, smem);
}

}  // namespace basalt::kernels::wgemm::detail
