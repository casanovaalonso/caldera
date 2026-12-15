// src/models/gemma4/kernels/attn_mma.cu - the attention on the fp16 tensor cores, flash style: the prompt attention
// (basalt/models/gemma4/kernels.hpp) and the decode attention's chunks (attn_split.cuh). The m16n8k16 fragment use (the
// scores' accumulators reused as the probabilities' A fragments, keys and values through ldmatrix) follows
// FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A prompt block takes the query heads of one key/value head over a run of positions: its rows are (head, position)
// pairs, head-major, in groups of 16. A decode block takes one chunk of one row's keys for the query heads of one key/value
// head: one group of 16 rows, the heads first (the rest padding), its result the chunk's unnormalized output with its
// max and sum. A row group's head width is split in slices (of 128 dims, or the whole 256 for a prompt), a warp a
// (group, slice): each
// warp holds its rows' queries and outputs for its slice only, so the scores of a key tile are the sum of the slices'
// partial products, exchanged through shared memory and added in slice order (every slice of a group gets the same
// bits). Keys stream in tiles of kKeys on a fixed grid of positions: the raw cache rows of the next tile load while the
// current one is computed, and each tile is converted to fp16 key and value tiles first (a full layer whose keys are its
// values derives K = rope(V * k_norm) there). The softmax is online, in fp32, base 2.
#include "attn_split.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#endif

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4 {
namespace {
__device__ __forceinline__ int64_t kv_slot(int key, int64_t cap) {
    const int c = (int) cap;
    if (key < c) return (int64_t) key;
    if ((c & (c - 1)) == 0) return (int64_t) (key & (c - 1));
    return (int64_t) (key % c);
}


namespace bk = basalt::kernels;

// What a launch reads: the prompt's rows at pos0.. of one conversation (pos null), or the decode rows at their own
// positions in their segments' caches (`out` then the scratch). span_end > 0: the prompt's rows are one picture's, and a
// window layer's row sees every key up to span_end - 1.
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    int64_t pos0 = 0;
    int64_t span_end = 0;
    const float* k_norm = nullptr;
    RopeTab rope;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    float* out = nullptr;
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kKeys = 16;                  // keys a tile
constexpr float kLog2e = 1.4426950408889634f;

template <int HD, int RG, int NS = HD / 128, int KK = kKeys>
struct Cfg {
    static constexpr int kK = KK;                    // keys a tile (16 or 32)
    static constexpr int kSub = KK / 16;             // 16-key sub-tiles
    static constexpr int DS = NS;                    // slices of a head row
    static constexpr int SW = HD / DS;               // dims a slice
    static constexpr int kThreads = RG * DS * 32;
    static constexpr int kRows = 16 * RG;            // rows a block
    static constexpr bool kAliasSx = (KK > 16 && NS > 1) || (HD == 512 && NS >= 8);
    static constexpr bool kTightAlias = (HD == 512 && KK > 16 && NS > 1);
    static constexpr int kLd = kTightAlias ? HD : HD + 8;       // a tile row in halves (16B aligned)
#if defined(BASALT_HIP_GFX103)
    static constexpr int kVLd = kTightAlias ? KK : KK + 8;      // 16B aligned for ds_read_b128
#else
    static constexpr int kVLd = kTightAlias ? KK : (HD == 512 && KK == 16 ? 20 : KK + 8);
#endif
    static constexpr int kSLd = kTightAlias ? KK : KK + 4;      // a row of exchanged scores in floats
    // DIRECT: two stages of fp16 key and value tiles; else two stages of raw rows and one of converted tiles (and, `lo`,
    // the derived keys' second fp16 term)
    static size_t smem(int raw_stage, bool direct, bool lo) {
#if defined(__HIPCC__)
        (void) raw_stage;
        (void) direct;
        const size_t kt_bytes = (size_t) KK * kLd * 2;
        const size_t vt_bytes = (size_t) HD * kVLd * 2;
        const size_t kl_bytes = lo ? kt_bytes : 0;
        const size_t sx_bytes = DS > 1 ? (size_t) RG * DS * 16 * kSLd * 4 : 0;
        if constexpr (kAliasSx) {
            return (kt_bytes > sx_bytes ? kt_bytes : sx_bytes) + vt_bytes + kl_bytes;
        }
        return kt_bytes + vt_bytes + kl_bytes + sx_bytes;
#else
        return (direct ? 0 : 2 * (size_t) raw_stage) + (direct ? 4 : lo ? 3 : 2) * (size_t) KK * kLd * 2 +
               (size_t) RG * DS * 16 * kSLd * 4;
#endif
    }
};

#if defined(__HIPCC__)
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::gpu::ldmatrix_x4(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::gpu::ldmatrix_x4_trans(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    basalt::gpu::mma_m16n8k16_f32_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    basalt::gpu::cp_sync_masked_16(dst, src, ok ? 16 : 0);
}
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void cp_wait_all() {}
__device__ __forceinline__ void bar_sync(int /*id*/, int /*threads*/) { __syncthreads(); }
#else
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads)); }
#endif
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// value i of a raw cache row (fp16 or E4M3)
__device__ __forceinline__ float raw_at(const uint8_t* row, int i, bool f8) {
    return f8 ? float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i]) : __half2float(reinterpret_cast<const __half*>(row)[i]);
}

// DIRECT (an fp16 cache whose keys are stored): the cache rows go straight into the tiles, no conversion.
template <int HD, int RG, int NS, bool DEC, bool DIRECT, int KK = kKeys>
__global__ void __launch_bounds__((Cfg<HD, RG, NS, KK>::kThreads), 1) attn_mma_kernel(MmaArgs a, int rows) {
    using C = Cfg<HD, RG, NS, KK>;
    constexpr int KS = C::SW / 16, NT = C::SW / 8;   // a slice's 16-dim steps and 8-dim output tiles
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const bool f8 = a.kv_type == KvType::F8, one = sh.one;
    const int eb = f8 ? 1 : 2;
    const bool klo = DEC && !DIRECT && one;
#if defined(__HIPCC__)
    // Native WMMA 16x16x16 FP16 dual-transpose FlashAttention-2 (zero spill on gfx1100/gfx1101/gfx1201):
    //   S^T = K * Q^T  (M=16 keys, N=16 query rows, K=16 dims) -> lane & 15 = query row
    //   O^T = V^T * P^T (M=16 dims, N=16 query rows, K=16 keys) -> lane & 15 = query row
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using vf16 = _Float16 __attribute__((ext_vector_type(8)));
#else
    using vf16 = _Float16 __attribute__((ext_vector_type(16)));
#endif
    constexpr size_t kt_bytes = (size_t) C::kK * C::kLd * 2;
    constexpr size_t sx_bytes = C::DS > 1 ? (size_t) RG * C::DS * 16 * C::kSLd * 4 : 0;
    constexpr size_t kt_slot  = C::kAliasSx ? (kt_bytes > sx_bytes ? kt_bytes : sx_bytes) : kt_bytes;
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = reinterpret_cast<__half*>(sm + kt_slot);                            // [HD][kVLd] transposed
    __half* Kl = Vt + (size_t) HD * C::kVLd;                                         // [kK][kLd] if klo
    float* Sx  = C::kAliasSx ? reinterpret_cast<float*>(Kt)
                             : reinterpret_cast<float*>(Kl + (klo ? (size_t) C::kK * C::kLd : 0));

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp / C::DS, ds = warp % C::DS;
    const int l_row = lane & 15, half = lane >> 4;
    const int W = sh.window;

    int h, kmin, kmax, ch = 0;
    SegKv cache;
    int rlo, rhi, rrow, rhead;
    bool rok;
    if constexpr (DEC) {
        const int r = blockIdx.y / sh.n_kv;
        h = blockIdx.y % sh.n_kv;
        if (r >= rows) return;
        const int pos = a.pos[r];
        const Split sp = split_of(pos, W);
        ch = blockIdx.x;
        if (ch >= sp.chunks) return;
        kmin = (int) (sp.lo + ch * sp.len);
        kmax = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
        rok = l_row < G;
        rrow = r;
        rhead = h * G + (rok ? l_row : 0);
        rlo = kmin;
        rhi = kmax;
    } else {
        const int P = C::kRows / G;
        h = blockIdx.y;
        const int first = (int) (gridDim.x - 1 - blockIdx.x) * P;
        const int last = min(first + P, rows) - 1;
        const bool span = W > 0 && a.span_end > 0;
        kmax = span ? (int) a.span_end - 1 : (int) a.pos0 + last;
        kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
        cache = a.kv.c[0];
        const int rr = rg * 16 + l_row;
        const int row = first + rr % P;
        rok = row <= last;
        rrow = rok ? row : last;
        rhead = h * G + rr / P;
        const int p = (int) a.pos0 + rrow;
        rhi = span ? kmax : p;
        rlo = W > 0 ? p - W + 1 : 0;
    }
    const int t0 = kmin / C::kK, t1 = kmax / C::kK;

#if !defined(__gfx1200__) && !defined(__gfx1201__)
    // 256-entry E4M3->FP16 LUT in LDS (512 B) replaces VALU bit-twiddling on gfx11.
    __shared__ uint16_t e4m3_f16_lut[256];
    if constexpr (!DIRECT) {
        if (f8) {
            if constexpr (C::kThreads >= 256) {
                if (tid < 256) {
                    e4m3_f16_lut[tid] = static_cast<uint16_t>(basalt::gpu::e4m3x2_to_f16x2_bits(static_cast<uint32_t>(tid)) & 0xFFFFu);
                }
            } else if constexpr (C::kThreads == 128) {
                // Explicit 2-element unroll avoids an ROCm 7.1 LLVM AMDGPU miscompilation of the
                // 2-iteration strided loop (emitted `v_cmpx_ge_u32_e64 s9, 1`, skipping [0..127]).
                const uint16_t pos = static_cast<uint16_t>(basalt::gpu::e4m3x2_to_f16x2_bits(static_cast<uint32_t>(tid)) & 0xFFFFu);
                e4m3_f16_lut[tid] = pos;
                e4m3_f16_lut[tid + 128] = static_cast<uint16_t>(pos | 0x8000u);
            } else {
                for (int i = tid; i < 256; i += C::kThreads) {
                    e4m3_f16_lut[i] = static_cast<uint16_t>(basalt::gpu::e4m3x2_to_f16x2_bits(static_cast<uint32_t>(i)) & 0xFFFFu);
                }
            }
        }
    }
#endif

    // Query fragments for this lane's query row l_row.
    // On gfx11 decode (DEC=true), half-warp split stores [0..7] in lanes 0..15 and [8..15] in lanes 16..31
    // (64 VGPRs instead of 128 VGPRs), eliminating scratch spills with zero global reload or recomputation.
    const float* q_ptr = a.q + ((size_t) rrow * sh.n_head + rhead) * HD + ds * C::SW;
#if defined(__gfx1200__) || defined(__gfx1201__)
    vf16 qf[KS];
    vf16 ql[DEC ? KS : 1];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        const int d0 = ks * 16 + half * 8;
        if (rok || !DEC) {
            const float4 v0 = *reinterpret_cast<const float4*>(q_ptr + d0);
            const float4 v1 = *reinterpret_cast<const float4*>(q_ptr + d0 + 4);
            const float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half hi = __float2half_rn(vf[i]);
                qf[ks][i] = static_cast<_Float16>(hi);
                if constexpr (DEC) ql[ks][i] = static_cast<_Float16>(__float2half_rn(vf[i] - __half2float(hi)));
            }
        } else {
            qf[ks] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (DEC) ql[ks] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
#else
    vf16 qf[DEC ? 1 : KS];
    uint4 qf_h[DEC ? KS : 1];
    uint4 ql_h[DEC ? KS : 1];
    if constexpr (DEC) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int d0 = ks * 16 + half * 8;
            if (rok) {
                const float4 v0 = *reinterpret_cast<const float4*>(q_ptr + d0);
                const float4 v1 = *reinterpret_cast<const float4*>(q_ptr + d0 + 4);
                const float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                __half hi_a[8], lo_a[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half hi = __float2half_rn(vf[i]);
                    hi_a[i] = hi;
                    lo_a[i] = __float2half_rn(vf[i] - __half2float(hi));
                }
                __builtin_memcpy(&qf_h[ks], hi_a, 16);
                __builtin_memcpy(&ql_h[ks], lo_a, 16);
            } else {
                qf_h[ks] = make_uint4(0, 0, 0, 0);
                ql_h[ks] = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int d0 = ks * 16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = *reinterpret_cast<const float4*>(q_ptr + d0 + q * 4);
                const float vf[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half hi = __float2half_rn(vf[i]);
                    qf[ks][q * 4 + i] = static_cast<_Float16>(hi);
                }
            }
        }
    }
    if constexpr (!DIRECT) {
        if (f8) __syncthreads();
    }
#endif

    const auto load_tile = [&](int tile) {
        if constexpr (DIRECT) {
            constexpr int per_row = HD / 8, n = 2 * C::kK * per_row;
#pragma unroll 1
            for (int i = tid; i < n; i += C::kThreads) {
                const int isv = i >= C::kK * per_row;
                const int rem = isv ? i - C::kK * per_row : i;
                const int j = rem / per_row, c = rem - j * per_row;
                const int key = tile * C::kK + j;
                const bool ok = key >= kmin && key <= kmax;
                if (!isv) {
                    __half* dst = Kt + j * C::kLd + 8 * c;
                    if (ok) {
                        const __half* src = static_cast<const __half*>(cache.k) +
                                            kv_elem(cache.cs, kv_slot(key, cache.cap), sh.n_kv, h, HD, 2) + 8 * c;
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    __half vv[8];
                    if (ok) {
                        const __half* src = static_cast<const __half*>(cache.v) +
                                            kv_elem(cache.vcs, kv_slot(key, cache.cap), sh.n_kv, h, HD, 2) + 8 * c;
                        *reinterpret_cast<uint4*>(vv) = *reinterpret_cast<const uint4*>(src);
                    } else {
                        *reinterpret_cast<uint4*>(vv) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    const int d_base = 8 * c;
#pragma unroll
                    for (int u = 0; u < 8; ++u) Vt[(size_t) (d_base + u) * C::kVLd + j] = vv[u];
                }
            }
        } else if (one) {
            constexpr int H = HD / 2;
            constexpr int kPairsPerRow = H / 4;  // 4 elements (8 bytes FP16 / 4 bytes FP8) per half-row
            for (int it = tid; it < C::kK * kPairsPerRow; it += C::kThreads) {
                const int j = it / kPairsPerRow, i = (it - j * kPairsPerRow) * 4;
                float x[4], y[4];
                __half hx_raw[4], hy_raw[4];
                const int key = tile * C::kK + j;
                const bool ok = key >= kmin && key <= kmax;
                if (ok) {
                    const uint8_t* row = static_cast<const uint8_t*>(cache.k) +
                                         kv_elem(cache.cs, kv_slot(key, cache.cap), sh.n_kv, h, HD, eb) * eb;
                    if (!f8) {
                        const uint2 ux = *reinterpret_cast<const uint2*>(row + 2 * i);
                        const uint2 uy = *reinterpret_cast<const uint2*>(row + 2 * (i + H));
                        *reinterpret_cast<uint2*>(hx_raw) = ux;
                        *reinterpret_cast<uint2*>(hy_raw) = uy;
                        const float2 fx0 = __half22float2(*reinterpret_cast<const __half2*>(&ux.x));
                        const float2 fx1 = __half22float2(*reinterpret_cast<const __half2*>(&ux.y));
                        const float2 fy0 = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                        const float2 fy1 = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                        x[0] = fx0.x; x[1] = fx0.y; x[2] = fx1.x; x[3] = fx1.y;
                        y[0] = fy0.x; y[1] = fy0.y; y[2] = fy1.x; y[3] = fy1.y;
                    } else {
#if defined(__gfx1200__) || defined(__gfx1201__)
                        const uint32_t px = *reinterpret_cast<const uint32_t*>(row + i);
                        const uint32_t py = *reinterpret_cast<const uint32_t*>(row + i + H);
                        using v2f = float __attribute__((ext_vector_type(2)));
                        const v2f fx0 = __builtin_amdgcn_cvt_pk_f32_fp8(px, false);
                        const v2f fx1 = __builtin_amdgcn_cvt_pk_f32_fp8(px, true);
                        const v2f fy0 = __builtin_amdgcn_cvt_pk_f32_fp8(py, false);
                        const v2f fy1 = __builtin_amdgcn_cvt_pk_f32_fp8(py, true);
                        x[0] = fx0[0]; x[1] = fx0[1]; x[2] = fx1[0]; x[3] = fx1[1];
                        y[0] = fy0[0]; y[1] = fy0[1]; y[2] = fy1[0]; y[3] = fy1[1];
                        for (int c = 0; c < 4; ++c) {
                            hx_raw[c] = __float2half_rn(x[c]);
                            hy_raw[c] = __float2half_rn(y[c]);
                        }
#else
                        const uint32_t px = *reinterpret_cast<const uint32_t*>(row + i);
                        const uint32_t py = *reinterpret_cast<const uint32_t*>(row + i + H);
                        const uint32_t hx0_b = static_cast<uint32_t>(e4m3_f16_lut[px & 0xFFu]) |
                                               (static_cast<uint32_t>(e4m3_f16_lut[(px >> 8) & 0xFFu]) << 16);
                        const uint32_t hx1_b = static_cast<uint32_t>(e4m3_f16_lut[(px >> 16) & 0xFFu]) |
                                               (static_cast<uint32_t>(e4m3_f16_lut[px >> 24]) << 16);
                        const uint32_t hy0_b = static_cast<uint32_t>(e4m3_f16_lut[py & 0xFFu]) |
                                               (static_cast<uint32_t>(e4m3_f16_lut[(py >> 8) & 0xFFu]) << 16);
                        const uint32_t hy1_b = static_cast<uint32_t>(e4m3_f16_lut[(py >> 16) & 0xFFu]) |
                                               (static_cast<uint32_t>(e4m3_f16_lut[py >> 24]) << 16);
                        *reinterpret_cast<uint2*>(hx_raw) = make_uint2(hx0_b, hx1_b);
                        *reinterpret_cast<uint2*>(hy_raw) = make_uint2(hy0_b, hy1_b);
                        const float2 fx0 = __half22float2(*reinterpret_cast<const __half2*>(&hx0_b));
                        const float2 fx1 = __half22float2(*reinterpret_cast<const __half2*>(&hx1_b));
                        const float2 fy0 = __half22float2(*reinterpret_cast<const __half2*>(&hy0_b));
                        const float2 fy1 = __half22float2(*reinterpret_cast<const __half2*>(&hy1_b));
                        x[0] = fx0.x; x[1] = fx0.y; x[2] = fx1.x; x[3] = fx1.y;
                        y[0] = fy0.x; y[1] = fy0.y; y[2] = fy1.x; y[3] = fy1.y;
#endif
                    }
                } else {
                    x[0] = x[1] = x[2] = x[3] = 0.f;
                    y[0] = y[1] = y[2] = y[3] = 0.f;
                    *reinterpret_cast<uint2*>(hx_raw) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(hy_raw) = make_uint2(0u, 0u);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    Vt[(size_t) (i + c) * C::kVLd + j] = hx_raw[c];
                    Vt[(size_t) (i + H + c) * C::kVLd + j] = hy_raw[c];
                }
                const int pos = tile * C::kK + j;
                const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) (pos & 255) * H;
                const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (pos >> 8) * H;
                const float4 knx = *reinterpret_cast<const float4*>(a.k_norm + i);
                const float4 kny = *reinterpret_cast<const float4*>(a.k_norm + i + H);
                const float knx_a[4] = {knx.x, knx.y, knx.z, knx.w};
                const float kny_a[4] = {kny.x, kny.y, kny.z, kny.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float kx = x[c] * knx_a[c], ky = y[c] * kny_a[c];
                    if (i + c < sh.rot) {
                        const float2 p = hi[i + c], q = lo[i + c];
                        const float co = p.x * q.x - p.y * q.y, si = p.y * q.x + p.x * q.y;
                        x[c] = kx * co - ky * si;
                        y[c] = ky * co + kx * si;
                    } else {
                        x[c] = kx;
                        y[c] = ky;
                    }
                }
                __half2 kx2[2] = {__floats2half2_rn(x[0], x[1]), __floats2half2_rn(x[2], x[3])};
                __half2 ky2[2] = {__floats2half2_rn(y[0], y[1]), __floats2half2_rn(y[2], y[3])};
                *reinterpret_cast<uint2*>(Kt + j * C::kLd + i) = *reinterpret_cast<const uint2*>(kx2);
                *reinterpret_cast<uint2*>(Kt + j * C::kLd + i + H) = *reinterpret_cast<const uint2*>(ky2);
                if (klo) {
                    const float2 hx0 = __half22float2(kx2[0]), hx1 = __half22float2(kx2[1]);
                    const float2 hy0 = __half22float2(ky2[0]), hy1 = __half22float2(ky2[1]);
                    __half2 klx[2] = {__floats2half2_rn(x[0] - hx0.x, x[1] - hx0.y), __floats2half2_rn(x[2] - hx1.x, x[3] - hx1.y)};
                    __half2 kly[2] = {__floats2half2_rn(y[0] - hy0.x, y[1] - hy0.y), __floats2half2_rn(y[2] - hy1.x, y[3] - hy1.y)};
                    *reinterpret_cast<uint2*>(Kl + j * C::kLd + i) = *reinterpret_cast<const uint2*>(klx);
                    *reinterpret_cast<uint2*>(Kl + j * C::kLd + i + H) = *reinterpret_cast<const uint2*>(kly);
                }
            }
        } else {
            for (int it = tid; it < 2 * C::kK * HD / 8; it += C::kThreads) {
                const int isk = it >= C::kK * HD / 8, r = isk ? it - C::kK * HD / 8 : it;
                const int j = r / (HD / 8), d = (r - j * (HD / 8)) * 8;
                const int key = tile * C::kK + j;
                const bool ok = key >= kmin && key <= kmax;
                __half tmp[8];
                if (!ok) {
                    *reinterpret_cast<uint4*>(tmp) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const void* base = isk ? cache.k : cache.v;
                    const uint8_t* row = static_cast<const uint8_t*>(base) +
                                         kv_elem(isk ? cache.cs : cache.vcs, kv_slot(key, cache.cap), sh.n_kv, h, HD, eb) * eb;
                    if (f8) {
                        __half2 o[4];
#if defined(__gfx1200__) || defined(__gfx1201__)
                        const uint2 p8 = *reinterpret_cast<const uint2*>(row + d);
                        using v2f = float __attribute__((ext_vector_type(2)));
                        const v2f f0 = __builtin_amdgcn_cvt_pk_f32_fp8(p8.x, false);
                        const v2f f1 = __builtin_amdgcn_cvt_pk_f32_fp8(p8.x, true);
                        const v2f f2 = __builtin_amdgcn_cvt_pk_f32_fp8(p8.y, false);
                        const v2f f3 = __builtin_amdgcn_cvt_pk_f32_fp8(p8.y, true);
                        o[0] = __floats2half2_rn(f0[0], f0[1]);
                        o[1] = __floats2half2_rn(f1[0], f1[1]);
                        o[2] = __floats2half2_rn(f2[0], f2[1]);
                        o[3] = __floats2half2_rn(f3[0], f3[1]);
                        *reinterpret_cast<uint4*>(tmp) = *reinterpret_cast<const uint4*>(o);
#else
                        const uint2 p8 = *reinterpret_cast<const uint2*>(row + d);
                        *reinterpret_cast<uint4*>(tmp) = make_uint4(
                            static_cast<uint32_t>(e4m3_f16_lut[p8.x & 0xFFu]) |
                                (static_cast<uint32_t>(e4m3_f16_lut[(p8.x >> 8) & 0xFFu]) << 16),
                            static_cast<uint32_t>(e4m3_f16_lut[(p8.x >> 16) & 0xFFu]) |
                                (static_cast<uint32_t>(e4m3_f16_lut[p8.x >> 24]) << 16),
                            static_cast<uint32_t>(e4m3_f16_lut[p8.y & 0xFFu]) |
                                (static_cast<uint32_t>(e4m3_f16_lut[(p8.y >> 8) & 0xFFu]) << 16),
                            static_cast<uint32_t>(e4m3_f16_lut[(p8.y >> 16) & 0xFFu]) |
                                (static_cast<uint32_t>(e4m3_f16_lut[p8.y >> 24]) << 16));
#endif
                    } else {
                        *reinterpret_cast<uint4*>(tmp) = *reinterpret_cast<const uint4*>(row + 2 * d);
                    }
                }
                if (isk) {
                    *reinterpret_cast<uint4*>(Kt + j * C::kLd + d) = *reinterpret_cast<const uint4*>(tmp);
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) Vt[(size_t) (d + u) * C::kVLd + j] = tmp[u];
                }
            }
        }
    };

    v8f32 o[KS];
#pragma unroll
    for (int dt = 0; dt < KS; ++dt) o[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;
    float* sx_own = Sx + (size_t) (rg * C::DS + ds) * 16 * C::kSLd;
    const float* sx_grp = Sx + (size_t) rg * C::DS * 16 * C::kSLd;

    auto lds_sync = []() {
#if defined(__gfx1200__) || defined(__gfx1201__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
#else
        __syncthreads();
#endif
    };

    for (int tile = t0; tile <= t1; ++tile) {
        if (tile > t0) lds_sync();
        load_tile(tile);
        lds_sync();

        // S^T = K * Q^T: lane & 15 = query row l_row, sb = 0..kSub-1, i = 0..7 = 8 keys per sub-tile
        v8f32 s[C::kSub];
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) s[sb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
                const __half* kp = Kt + (size_t) (sb * 16 + l_row) * C::kLd + ds * C::SW + ks * 16 + half * 8;
                const uint4 kv = *reinterpret_cast<const uint4*>(kp);
                vf16 kf;
                __builtin_memcpy(&kf, &kv, 16);
                s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf[ks], s[sb]);
                if constexpr (DEC) {
                    s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, ql[ks], s[sb]);
                    if (klo) {
                        const __half* klp = Kl + (size_t) (sb * 16 + l_row) * C::kLd + ds * C::SW + ks * 16 + half * 8;
                        const uint4 klv = *reinterpret_cast<const uint4*>(klp);
                        vf16 klf;
                        __builtin_memcpy(&klf, &klv, 16);
                        s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(klf, qf[ks], s[sb]);
                    }
                }
            }
#else
            vf16 qf_k;
            vf16 ql_k;
            if constexpr (DEC) {
                const uint4 qf_m = qf_h[ks];
                const uint4 qf_o = make_uint4(
                    __shfl_xor_sync(0xffffffffu, qf_m.x, 16), __shfl_xor_sync(0xffffffffu, qf_m.y, 16),
                    __shfl_xor_sync(0xffffffffu, qf_m.z, 16), __shfl_xor_sync(0xffffffffu, qf_m.w, 16));
                const uint4 qf_pair[2] = {half ? qf_o : qf_m, half ? qf_m : qf_o};
                __builtin_memcpy(&qf_k, qf_pair, 32);
                const uint4 ql_m = ql_h[ks];
                const uint4 ql_o = make_uint4(
                    __shfl_xor_sync(0xffffffffu, ql_m.x, 16), __shfl_xor_sync(0xffffffffu, ql_m.y, 16),
                    __shfl_xor_sync(0xffffffffu, ql_m.z, 16), __shfl_xor_sync(0xffffffffu, ql_m.w, 16));
                const uint4 ql_pair[2] = {half ? ql_o : ql_m, half ? ql_m : ql_o};
                __builtin_memcpy(&ql_k, ql_pair, 32);
            } else {
                qf_k = qf[ks];
            }
#if defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
            v2f16 qf_v[8], ql_v[8];
            __builtin_memcpy(qf_v, &qf_k, 32);
            if constexpr (DEC) __builtin_memcpy(ql_v, &ql_k, 32);
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k_row = sb * 16 + half + 2 * i;
                    const __half* kp = Kt + (size_t) k_row * C::kLd + ds * C::SW + ks * 16;
                    const uint4 kv0 = *reinterpret_cast<const uint4*>(kp);
                    const uint4 kv1 = *reinterpret_cast<const uint4*>(kp + 8);
                    v2f16 kv[8];
                    __builtin_memcpy(&kv[0], &kv0, 16);
                    __builtin_memcpy(&kv[4], &kv1, 16);
                    float acc_s = s[sb][i];
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) acc_s = __builtin_amdgcn_fdot2(kv[kk], qf_v[kk], acc_s, false);
                    if constexpr (DEC) {
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) acc_s = __builtin_amdgcn_fdot2(kv[kk], ql_v[kk], acc_s, false);
                        if (klo) {
                            const __half* klp = Kl + (size_t) k_row * C::kLd + ds * C::SW + ks * 16;
                            const uint4 kl0 = *reinterpret_cast<const uint4*>(klp);
                            const uint4 kl1 = *reinterpret_cast<const uint4*>(klp + 8);
                            v2f16 klv[8];
                            __builtin_memcpy(&klv[0], &kl0, 16);
                            __builtin_memcpy(&klv[4], &kl1, 16);
#pragma unroll
                            for (int kk = 0; kk < 8; ++kk) acc_s = __builtin_amdgcn_fdot2(klv[kk], qf_v[kk], acc_s, false);
                        }
                    }
                    s[sb][i] = acc_s;
                }
            }
#else
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
                const __half* kp = Kt + (size_t) (sb * 16 + l_row) * C::kLd + ds * C::SW + ks * 16;
                const uint4 kv0 = *reinterpret_cast<const uint4*>(kp);
                const uint4 kv1 = *reinterpret_cast<const uint4*>(kp + 8);
                const uint4 kpair[2] = {kv0, kv1};
                vf16 kf;
                __builtin_memcpy(&kf, kpair, 32);
                s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf_k, s[sb]);
                if constexpr (DEC) {
                    s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, ql_k, s[sb]);
                    if (klo) {
                        const __half* klp = Kl + (size_t) (sb * 16 + l_row) * C::kLd + ds * C::SW + ks * 16;
                        const uint4 kl0 = *reinterpret_cast<const uint4*>(klp);
                        const uint4 kl1 = *reinterpret_cast<const uint4*>(klp + 8);
                        const uint4 klpair[2] = {kl0, kl1};
                        vf16 klf;
                        __builtin_memcpy(&klf, klpair, 32);
                        s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(klf, qf_k, s[sb]);
                    }
                }
            }
#endif
#endif
        }

        if constexpr (C::DS > 1) {
            if constexpr (C::kAliasSx) lds_sync();
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
                float* dst = sx_own + l_row * C::kSLd + sb * 16 + half * 8;
                *reinterpret_cast<float4*>(dst)     = make_float4(s[sb][0], s[sb][1], s[sb][2], s[sb][3]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(s[sb][4], s[sb][5], s[sb][6], s[sb][7]);
            }
#else
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int ki = sb * 16 + half + 2 * i;
                    sx_own[l_row * C::kSLd + ki] = s[sb][i];
                }
            }
#endif
            lds_sync();
        }

        float mx = -INFINITY;
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) {
            const int ki0 = sb * 16 + half * 8;
            if constexpr (C::DS == 2) {
                const float* peer = sx_grp + (1 - ds) * 16 * C::kSLd + l_row * C::kSLd + ki0;
                const float4 p0 = *reinterpret_cast<const float4*>(peer);
                const float4 p1 = *reinterpret_cast<const float4*>(peer + 4);
                s[sb][0] += p0.x; s[sb][1] += p0.y; s[sb][2] += p0.z; s[sb][3] += p0.w;
                s[sb][4] += p1.x; s[sb][5] += p1.y; s[sb][6] += p1.z; s[sb][7] += p1.w;
            } else if constexpr (C::DS > 2) {
                const int off = l_row * C::kSLd + ki0;
                float4 a0 = *reinterpret_cast<const float4*>(sx_grp + off);
                float4 a1 = *reinterpret_cast<const float4*>(sx_grp + off + 4);
#pragma unroll
                for (int d = 1; d < C::DS; ++d) {
                    const float4 b0 = *reinterpret_cast<const float4*>(sx_grp + d * 16 * C::kSLd + off);
                    const float4 b1 = *reinterpret_cast<const float4*>(sx_grp + d * 16 * C::kSLd + off + 4);
                    a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                    a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
                }
                s[sb][0] = a0.x; s[sb][1] = a0.y; s[sb][2] = a0.z; s[sb][3] = a0.w;
                s[sb][4] = a1.x; s[sb][5] = a1.y; s[sb][6] = a1.z; s[sb][7] = a1.w;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = tile * C::kK + ki0 + i;
                const bool ok = key >= rlo && key <= rhi;
                s[sb][i] = ok ? s[sb][i] * kLog2e : -INFINITY;
                mx = fmaxf(mx, s[sb][i]);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        vf16 pf[C::kSub];
        float sum = 0.f;
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pv = (!active || s[sb][i] == -INFINITY) ? 0.f : exp2f(s[sb][i] - mn);
                sum += pv;
                pf[sb][i] = static_cast<_Float16>(__float2half_rn(pv));
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
        }
        if (__any_sync(0xffffffffu, active && corr != 1.f)) {
            if (active && corr != 1.f) {
#pragma unroll
                for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
                }
            }
        }
#else
        float v[C::kSub][8];
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ki = sb * 16 + half + 2 * i;
                float x = s[sb][i];
                if constexpr (C::DS > 1) {
                    const int off = l_row * C::kSLd + ki;
                    x = sx_grp[off];
#pragma unroll
                    for (int d = 1; d < C::DS; ++d) x += sx_grp[d * 16 * C::kSLd + off];
                }
                const int key = tile * C::kK + ki;
                const bool ok = key >= rlo && key <= rhi;
                v[sb][i] = ok ? x * kLog2e : -INFINITY;
                mx = fmaxf(mx, v[sb][i]);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        float p_val[C::kSub][8], sum = 0.f;
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p_val[sb][i] = (!active || v[sb][i] == -INFINITY) ? 0.f : exp2f(v[sb][i] - mn);
                sum += p_val[sb][i];
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
            }
        }

        // Pack P fragment for O^T = V^T * P^T
        vf16 pf[C::kSub];
#pragma unroll
        for (int sb = 0; sb < C::kSub; ++sb) {
            uint32_t my_h2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) my_h2[i] = pack_h2(p_val[sb][2 * i], p_val[sb][2 * i + 1]);
            uint32_t ot_h2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ot_h2[i] = __shfl_xor_sync(0xffffffffu, my_h2[i], 16);
            __half p_reg[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ev = half == 0 ? my_h2[i] : ot_h2[i];
                const uint32_t od = half == 0 ? ot_h2[i] : my_h2[i];
                const __half2 eh = *reinterpret_cast<const __half2*>(&ev);
                const __half2 oh = *reinterpret_cast<const __half2*>(&od);
                p_reg[4 * i + 0] = __low2half(eh);
                p_reg[4 * i + 1] = __low2half(oh);
                p_reg[4 * i + 2] = __high2half(eh);
                p_reg[4 * i + 3] = __high2half(oh);
            }
            __builtin_memcpy(&pf[sb], p_reg, 32);
        }
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
        // RDNA4 WMMA: test direct WMMA on all active lanes (no scalar partial fallback)
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d_row = ds * C::SW + dt * 16 + l_row;
#pragma unroll
            for (int sb = 0; sb < C::kSub; ++sb) {
                const __half* vp = Vt + (size_t) d_row * C::kVLd + sb * 16 + half * 8;
                vf16 vf_a;
                if constexpr (C::kVLd % 8 == 0) {
                    const uint4 vv = *reinterpret_cast<const uint4*>(vp);
                    __builtin_memcpy(&vf_a, &vv, 16);
                } else {
                    const uint2 v0 = *reinterpret_cast<const uint2*>(vp);
                    const uint2 v1 = *reinterpret_cast<const uint2*>(vp + 4);
                    const uint4 vv = make_uint4(v0.x, v0.y, v1.x, v1.y);
                    __builtin_memcpy(&vf_a, &vv, 16);
                }
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf_a, pf[sb], o[dt]);
            }
        }
#else
        // On partial boundary tiles (<= 2 per block), masked keys have p=0 while Vt may be
        // non-zero or zero depending on chunk split; RDNA3 WMMA can differ by 1 ULP on 0 * x.
        const bool partial = !DEC && active && (tile * C::kK < rlo || tile * C::kK + C::kK - 1 > rhi);
        const bool any_full = __any_sync(0xffffffffu, active && !partial);
        if (any_full) {
#if defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                v8f32 o_next = o[dt];
#pragma unroll
                for (int sb = 0; sb < C::kSub; ++sb) {
                    v2f16 pf_v[8];
                    __builtin_memcpy(pf_v, &pf[sb], 32);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d_i = ds * C::SW + dt * 16 + half + 2 * i;
                        const __half* vp = Vt + (size_t) d_i * C::kVLd + sb * 16;
                        uint4 vv0, vv1;
                        if constexpr (C::kVLd % 8 == 0) {
                            vv0 = *reinterpret_cast<const uint4*>(vp);
                            vv1 = *reinterpret_cast<const uint4*>(vp + 8);
                        } else {
                            const uint2 a0 = *reinterpret_cast<const uint2*>(vp);
                            const uint2 a1 = *reinterpret_cast<const uint2*>(vp + 4);
                            const uint2 b0 = *reinterpret_cast<const uint2*>(vp + 8);
                            const uint2 b1 = *reinterpret_cast<const uint2*>(vp + 12);
                            vv0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                            vv1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
                        }
                        v2f16 vv[8];
                        __builtin_memcpy(&vv[0], &vv0, 16);
                        __builtin_memcpy(&vv[4], &vv1, 16);
                        float acc_o = o_next[i];
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) acc_o = __builtin_amdgcn_fdot2(vv[kk], pf_v[kk], acc_o, false);
                        o_next[i] = acc_o;
                    }
                }
                if (active && !partial) o[dt] = o_next;
            }
#else
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                const int d_row = ds * C::SW + dt * 16 + l_row;
                v8f32 o_next = o[dt];
#pragma unroll
                for (int sb = 0; sb < C::kSub; ++sb) {
                    const __half* vp = Vt + (size_t) d_row * C::kVLd + sb * 16;
                    uint4 vv0, vv1;
                    if constexpr (C::kVLd % 8 == 0) {
                        vv0 = *reinterpret_cast<const uint4*>(vp);
                        vv1 = *reinterpret_cast<const uint4*>(vp + 8);
                    } else {
                        const uint2 a0 = *reinterpret_cast<const uint2*>(vp);
                        const uint2 a1 = *reinterpret_cast<const uint2*>(vp + 4);
                        const uint2 b0 = *reinterpret_cast<const uint2*>(vp + 8);
                        const uint2 b1 = *reinterpret_cast<const uint2*>(vp + 12);
                        vv0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                        vv1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
                    }
                    const uint4 vpair[2] = {vv0, vv1};
                    vf16 vf_a;
                    __builtin_memcpy(&vf_a, vpair, 32);
                    o_next = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf_a, pf[sb], o_next);
                }
                if (active && !partial) o[dt] = o_next;
            }
#endif
        }
        if (__any_sync(0xffffffffu, partial)) {
            if (partial) {
                const int k_lo = max(0, rlo - tile * C::kK);
                const int k_hi = min(C::kK - 1, rhi - tile * C::kK);
                for (int k = k_lo; k <= k_hi; ++k) {
                    const int sb_k = k >> 4;
                    const int ki_k = k & 15;
                    float pk = 0.f;
#pragma unroll
                    for (int sb = 0; sb < C::kSub; ++sb) {
                        if (sb == sb_k) {
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                if (j == ki_k) pk = static_cast<float>(pf[sb][j]);
                        }
                    }
#pragma unroll
                    for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int d_idx = ds * C::SW + dt * 16 + half + 2 * i;
                            o[dt][i] = fmaf(__half2float(Vt[(size_t) d_idx * C::kVLd + k]), pk, o[dt][i]);
                        }
                    }
                }
            }
        }
#endif
    }

    if (rok) {
        if constexpr (DEC) {
            float* out = a.out + (((size_t) rrow * sh.n_head + rhead) * kMaxChunks + ch) * (HD + 2);
            if (ds == 0 && half == 0) {
                out[0] = m * 0.6931471805599453f;
                out[1] = l;
            }
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int di = half * 8 + i;
#else
                    const int di = half + 2 * i;
#endif
                    out[2 + ds * C::SW + dt * 16 + di] = o[dt][i];
                }
            }
        } else {
            const float inv = 1.f / l;
            float* out = a.out + ((size_t) rrow * sh.n_head + rhead) * HD + ds * C::SW;
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int di = half * 8 + i;
#else
                    const int di = half + 2 * i;
#endif
                    out[dt * 16 + di] = o[dt][i] * inv;
                }
            }
        }
    }
    return;
#else
    const int raw_row = HD * eb;                              // bytes of a key's head row
    const int raw_stage = kKeys * raw_row * (one ? 1 : 2);    // a tile's V rows, then its K rows
    uint8_t* raw = sm;
    // a decode row's derived keys as two fp16 terms (the rounding and what it leaves), so its scores keep fp32 keys
    __half* Kt = reinterpret_cast<__half*>(sm + (DIRECT ? 0 : 2 * raw_stage));   // DIRECT: [2] stages, K then V each
    __half* Vt = Kt + kKeys * C::kLd;
    __half* Kl = Vt + kKeys * C::kLd;                                            // klo: the keys' second terms
    float* Sx = reinterpret_cast<float*>(Kt + (DIRECT ? 4 : klo ? 3 : 2) * kKeys * C::kLd);   // [RG][DS][16][kSLd]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp / C::DS, ds = warp % C::DS;
    const int g = lane >> 2, t = lane & 3;
    const int W = sh.window;
    // the block's keys [kmin, kmax], its cache, and this thread's rows g and g + 8 of its group: (query head, row of the
    // call) and each one's keys [rlo, rhi]; a padding row reads a real one and is not stored
    int h, kmin, kmax, ch = 0;
    SegKv cache;
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
    if constexpr (DEC) {
        const int r = blockIdx.y / sh.n_kv;
        h = blockIdx.y % sh.n_kv;
        if (r >= rows) return;
        const int pos = a.pos[r];
        const Split sp = split_of(pos, W);
        ch = blockIdx.x;
        if (ch >= sp.chunks) return;
        kmin = (int) (sp.lo + ch * sp.len);
        kmax = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = g + 8 * e;
            rok[e] = rr < G;
            rrow[e] = r;
            rhead[e] = h * G + (rok[e] ? rr : 0);
            rlo[e] = kmin, rhi[e] = kmax;
        }
    } else {
        const int P = C::kRows / G;
        h = blockIdx.y;
        const int first = (int) (gridDim.x - 1 - blockIdx.x) * P;   // the longest key runs start first
        const int last = min(first + P, rows) - 1;
        const bool span = W > 0 && a.span_end > 0;
        kmax = span ? (int) a.span_end - 1 : (int) a.pos0 + last;
        kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
        cache = a.kv.c[0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = rg * 16 + g + 8 * e;
            const int row = first + rr % P;
            rok[e] = row <= last;
            rrow[e] = rok[e] ? row : last;
            rhead[e] = h * G + rr / P;
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = span ? kmax : p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    // the queries of this warp's slice as A fragments: 8 steps of 16 dims; a decode row's as two fp16 terms (the rounding
    // and what it leaves), so its scores keep the fp32 queries' precision
    unsigned qf[KS][4], ql[DEC ? KS : 1][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ds * C::SW + ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][r] = rok[e] || !DEC ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            if constexpr (DEC) {
                const float2 h = __half22float2(hi);
                ql[ks][r] = rok[e] ? pack_h2(v.x - h.x, v.y - h.y) : 0u;
            }
        }

#if !defined(__HIPCC__)
    const auto stage_raw = [&](int tile, int buf) {
        const int per_row = raw_row / 16, per_mat = kKeys * per_row, n = per_mat * (one ? 1 : 2);
        for (int i = tid; i < n; i += C::kThreads) {
            const int which = i / per_mat, rem = i - which * per_mat, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const void* base = which == 0 && !one ? cache.v : cache.k;
            const uint8_t* src = static_cast<const uint8_t*>(base) + kv_elem(which == 0 && !one ? cache.vcs : cache.cs, ok ? kv_slot(key, cache.cap) : 0, sh.n_kv, h, HD, eb) * eb + 16 * c;
            cp16(raw + buf * raw_stage + which * per_mat * 16 + j * raw_row + 16 * c, src, ok);
        }
    };
#endif
    const auto stage_tiles = [&](int tile, int buf) {   // DIRECT
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                kv_elem(isv ? cache.vcs : cache.cs, ok ? kv_slot(key, cache.cap) : 0, sh.n_kv, h, HD, 2) + 8 * c;
            cp16(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c, src, ok);
        }
    };
    const auto convert = [&](int tile, int buf) {
#if !defined(__HIPCC__)
        const uint8_t* rv = raw + buf * raw_stage;
#else
        (void) buf;
#endif
        if (one) {   // V as stored; K = rope(V * k_norm): two pairs (i, i + HD / 2) an item
            constexpr int H = HD / 2;
            for (int it = tid; it < kKeys * HD / 4; it += C::kThreads) {
                const int j = it / (HD / 4), i = (it - j * (HD / 4)) * 2;
                float x[2], y[2];
#if defined(__HIPCC__)
                const int key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                if (ok) {
                    const uint8_t* row = static_cast<const uint8_t*>(cache.k) +
                                         kv_elem(cache.cs, kv_slot(key, cache.cap), sh.n_kv, h, HD, eb) * eb;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        x[c] = raw_at(row, i + c, f8);
                        y[c] = raw_at(row, i + H + c, f8);
                    }
                } else {
                    x[0] = x[1] = y[0] = y[1] = 0.f;
                }
#else
                const uint8_t* row = rv + j * raw_row;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    x[c] = raw_at(row, i + c, f8);
                    y[c] = raw_at(row, i + H + c, f8);
                }
#endif
                *reinterpret_cast<__half2*>(Vt + j * C::kLd + i) = __floats2half2_rn(x[0], x[1]);
                *reinterpret_cast<__half2*>(Vt + j * C::kLd + i + H) = __floats2half2_rn(y[0], y[1]);
                const int pos = (int) (tile * kKeys + j);
                const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) (pos & 255) * H;
                const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (pos >> 8) * H;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float kx = x[c] * a.k_norm[i + c], ky = y[c] * a.k_norm[i + H + c];
                    if (i + c < sh.rot) {
                        const float2 p = hi[i + c], q = lo[i + c];
                        const float co = p.x * q.x - p.y * q.y, si = p.y * q.x + p.x * q.y;
                        x[c] = kx * co - ky * si;
                        y[c] = ky * co + kx * si;
                    } else {
                        x[c] = kx;
                        y[c] = ky;
                    }
                }
                const __half2 kx2 = __floats2half2_rn(x[0], x[1]), ky2 = __floats2half2_rn(y[0], y[1]);
                *reinterpret_cast<__half2*>(Kt + j * C::kLd + i) = kx2;
                *reinterpret_cast<__half2*>(Kt + j * C::kLd + i + H) = ky2;
                if (klo) {
                    const float2 hx = __half22float2(kx2), hy = __half22float2(ky2);
                    *reinterpret_cast<__half2*>(Kl + j * C::kLd + i) = __floats2half2_rn(x[0] - hx.x, x[1] - hx.y);
                    *reinterpret_cast<__half2*>(Kl + j * C::kLd + i + H) = __floats2half2_rn(y[0] - hy.x, y[1] - hy.y);
                }
            }
        } else {     // V and K as stored, 8 values an item
#if !defined(__HIPCC__)
            const uint8_t* rk = rv + kKeys * raw_row;
#endif
            for (int it = tid; it < 2 * kKeys * HD / 8; it += C::kThreads) {
                const int isk = it >= kKeys * HD / 8, r = isk ? it - kKeys * HD / 8 : it;
                const int j = r / (HD / 8), d = (r - j * (HD / 8)) * 8;
                __half* dst = (isk ? Kt : Vt) + j * C::kLd + d;
#if defined(__HIPCC__)
                const int key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                if (!ok) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                } else {
                    const void* base = isk ? cache.k : cache.v;
                    const uint8_t* row = static_cast<const uint8_t*>(base) +
                                         kv_elem(isk ? cache.cs : cache.vcs, kv_slot(key, cache.cap), sh.n_kv, h, HD, eb) * eb;
                    if (f8) {
                        __half2 o[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) o[c] = __floats2half2_rn(raw_at(row, d + 2 * c, true), raw_at(row, d + 2 * c + 1, true));
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(row + 2 * d);
                    }
                }
#else
                const uint8_t* row = (isk ? rk : rv) + j * raw_row;
                if (f8) {
                    __half2 o[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) o[c] = __floats2half2_rn(raw_at(row, d + 2 * c, true), raw_at(row, d + 2 * c + 1, true));
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o);
                } else {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(row + 2 * d);
                }
#endif
            }
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float* sx_own = Sx + (size_t) (rg * C::DS + ds) * 16 * C::kSLd;
    const float* sx_grp = Sx + (size_t) rg * C::DS * 16 * C::kSLd;

#if defined(__HIPCC__)
    for (int tile = t0; tile <= t1; ++tile) {
        if (tile > t0) __syncthreads();
        if constexpr (DIRECT) stage_tiles(tile, 0);
        else convert(tile, 0);
        __syncthreads();
#else
    if constexpr (DIRECT) stage_tiles(t0, 0);
    else stage_raw(t0, 0);
    cp_commit();
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (int) ((tile - t0) & 1);
        cp_wait_all();
        __syncthreads();   // the tile's rows are in; every warp is done with the last tile's K, V and scores
        if constexpr (DIRECT) {
            if (tile < t1) stage_tiles(tile + 1, buf ^ 1);
            cp_commit();
            Kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
            Vt = Kt + kKeys * C::kLd;
        } else {
            convert(tile, buf);
            if (tile < t1) stage_raw(tile + 1, buf ^ 1);
            cp_commit();
            __syncthreads();
        }
#endif
        // this slice's partial scores of the group's 16 rows against the tile's keys
        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
            if constexpr (DEC) {
                mma16816(s[0], ql[ks], b0, b1);
                mma16816(s[1], ql[ks], b2, b3);
                if (klo) {
                    ldsm_x4(b0, b1, b2, b3, Kl + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(s[0], qf[ks], b0, b1);
                    mma16816(s[1], qf[ks], b2, b3);
                }
            }
        }
        if constexpr (C::DS > 1) {   // the slices' partial scores to the group
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<float2*>(sx_own + g * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][0], s[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (g + 8) * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][2], s[nt][3]);
            }
            bar_sync(1 + rg, C::DS * 32);
        }
        float p[2][2][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x = s[nt][2 * e + c];
                    if constexpr (C::DS > 1) {
                        const int off = (g + 8 * e) * C::kSLd + nt * 8 + 2 * t + c;
                        x = sx_grp[off];
#pragma unroll
                        for (int d = 1; d < C::DS; ++d) x += sx_grp[d * 16 * C::kSLd + off];
                    }
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? x * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
        const unsigned pa[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]), pack_h2(p[0][1][0], p[0][1][1]),
                                pack_h2(p[1][1][0], p[1][1][1])};
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + ds * C::SW + dt * 8 + (lane >> 4) * 8);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e]) continue;
        if constexpr (DEC) {   // the chunk's unnormalized output, its max (natural log units) and sum
            float* out = a.out + (((size_t) rrow[e] * sh.n_head + rhead[e]) * kMaxChunks + ch) * (HD + 2);
            if (ds == 0 && t == 0) {
                out[0] = m[e] * 0.6931471805599453f;
                out[1] = L;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out[2 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e];
                out[3 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e + 1];
            }
        } else {
            const float inv = 1.f / L;
            float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + ds * C::SW + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
        }
    }
#endif
}

#if defined(__HIPCC__)
bool is_gfx12_device() {
    static int cached[64] = {};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (cached[dev] == 0) {
        cudaDeviceProp prop{};
        (void) cudaGetDeviceProperties(&prop, dev);
        cached[dev] = (prop.major >= 12) ? 2 : 1;
    }
    return cached[dev] == 2;
}
#endif

template <int HD, int RG, int NS, bool DEC, int KK = kKeys>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using C = Cfg<HD, RG, NS, KK>;
    const int raw_stage = KK * HD * kv_elem_bytes(a.kv_type) * (a.sh.one ? 1 : 2);
    const bool direct = a.kv_type == KvType::F16 && !a.sh.one;
    const size_t smem = C::smem(raw_stage, direct, DEC && !direct && a.sh.one);
    const auto run = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        bk::launch_pdl(kernel, grid, dim3(C::kThreads), smem, st, a, rows);
    };
    if (direct) run(attn_mma_kernel<HD, RG, NS, DEC, true, KK>);
    else run(attn_mma_kernel<HD, RG, NS, DEC, false, KK>);
}

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if ((sh.hd != 256 && sh.hd != 512) || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup || (G & (G - 1)) || sh.rot < 0 ||
        sh.rot > sh.hd / 2)
        throw std::invalid_argument("gemma4 attention: unsupported shape");
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    MmaArgs a;
    a.q = p.q, a.pos0 = p.pos0, a.k_norm = p.k_norm, a.rope = p.rope, a.sh = p.sh, a.kv_type = p.kv_type, a.out = p.out;
    a.span_end = p.span ? p.pos0 + rows : 0;
    a.kv.c[0] = p.kv;
    const int G = p.sh.n_head / p.sh.n_kv;
    const auto grid = [&](int block_rows) { return dim3((unsigned) ((rows + block_rows / G - 1) / (block_rows / G)), (unsigned) p.sh.n_kv); };
#if defined(__HIPCC__)
    if (is_gfx12_device()) {
        if (p.sh.hd == 256) launch<256, 8, 1, false, 16>(a, rows, grid(Cfg<256, 8, 1, 16>::kRows), (cudaStream_t) stream);
        else launch<512, 8, 2, false, 16>(a, rows, grid(Cfg<512, 8, 2, 16>::kRows), (cudaStream_t) stream);
    } else {
        if (p.sh.hd == 256) launch<256, 4, 2, false, 16>(a, rows, grid(Cfg<256, 4, 2, 16>::kRows), (cudaStream_t) stream);
        else launch<512, 4, 4, false, 16>(a, rows, grid(Cfg<512, 4, 4, 16>::kRows), (cudaStream_t) stream);
    }
#else
    if (p.sh.hd == 256) launch<256, 8, 1, false>(a, rows, grid(Cfg<256, 8, 1>::kRows), (cudaStream_t) stream);
    else launch<512, 4, 4, false>(a, rows, grid(Cfg<512, 4, 4>::kRows), (cudaStream_t) stream);
#endif
    check("attn_prompt");
}

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.k_norm = d.k_norm, a.rope = d.rope, a.sh = d.sh, a.kv_type = d.kv_type, a.kv = d.kv;
    a.out = d.scratch;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    const dim3 grid((unsigned) chunk_bound(keys), (unsigned) (rows * d.sh.n_kv));
#if defined(__HIPCC__)
    if (is_gfx12_device()) {
        if (d.sh.hd == 256) launch<256, 1, 4, true, 16>(a, rows, grid, st);
        else if (keys > 8192) launch<512, 1, 8, true, 16>(a, rows, grid, st);
        else launch<512, 1, 4, true, 16>(a, rows, grid, st);
    } else {
        if (d.sh.hd == 256) launch<256, 1, 2, true>(a, rows, grid, st);
        else launch<512, 1, 4, true>(a, rows, grid, st);
    }
#else
    if (d.sh.hd == 256) launch<256, 1, 2, true>(a, rows, grid, st);
    else launch<512, 1, 4, true>(a, rows, grid, st);
#endif
    check("attn_chunks");
}

}  // namespace basalt::models::gemma4
