// include/basalt/gpu/hip_mma.cuh - Wave32 HIP equivalents for CUDA PTX ldmatrix, mma.sync, cp.async,
// and narrow FP4/FP8 conversions on AMD RDNA (gfx1201 / gfx1101).
#pragma once

#if defined(__HIPCC__)

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/dp4a.hpp"

#include <cstdint>
#include <cstring>

namespace basalt::gpu {

// ---- E2M1 / E4M3 narrow conversions (exact, register LUT) ---------------------------------------

__device__ __forceinline__ uint16_t e2m1_nibble_to_f16_bits(uint32_t nib) {
    constexpr uint16_t kLut[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    return static_cast<uint16_t>(kLut[nib & 7u] | ((nib & 8u) << 12));
}

__device__ __forceinline__ uint16_t e2m1_nibble_to_bf16_bits(uint32_t nib) {
    constexpr uint16_t kLut[8] = {0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u};
    return static_cast<uint16_t>(kLut[nib & 7u] | ((nib & 8u) << 12));
}

__device__ __forceinline__ uint32_t e2m1x2_byte_to_f16x2(uint32_t byte) {
    const uint32_t sel = 0x000C000Cu | ((byte & 7u) << 8) | (((byte >> 4) & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ uint32_t e2m1x2_byte_to_bf16x2(uint32_t byte) {
    return uint32_t(e2m1_nibble_to_bf16_bits(byte & 0xFu)) |
           (uint32_t(e2m1_nibble_to_bf16_bits((byte >> 4) & 0xFu)) << 16);
}

__device__ __forceinline__ uint32_t f16x2_to_bf16x2_bits(uint32_t f) {
    const __half2 h = *reinterpret_cast<const __half2*>(&f);
    const float2 fl = __half22float2(h);
    const __hip_bfloat162 b = __floats2bfloat162_rn(fl.x, fl.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_bits(uint32_t x) {
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX103)
    auto cvt1 = [](uint32_t b) -> uint32_t {
        const uint32_t s = (b & 0x80u) << 8;
        const uint32_t em = b & 0x7Fu;
        const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, em << 8);
        const uint32_t norm = (em == 0x7Fu) ? 0x7E00u : ((em << 7) + 0x2000u);
        return s | ((em < 8u) ? sub : norm);
    };
    return cvt1(x & 0xFFu) | (cvt1((x >> 8) & 0xFFu) << 16);
#else
    const __half2_raw hr = __hip_cvt_fp8x2_to_halfraw2(static_cast<__hip_fp8x2_storage_t>(x & 0xFFFFu), __HIP_E4M3);
    const __half2 h(hr);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_bits(uint32_t x) {
    return f16x2_to_bf16x2_bits(e4m3x2_to_f16x2_bits(x));
}

__device__ __forceinline__ uint32_t bf16x2_mul_bits(uint32_t a, uint32_t b) {
    const __hip_bfloat162 ba = *reinterpret_cast<const __hip_bfloat162*>(&a);
    const __hip_bfloat162 bb = *reinterpret_cast<const __hip_bfloat162*>(&b);
    const __hip_bfloat162 bc = __hmul2(ba, bb);
    return *reinterpret_cast<const uint32_t*>(&bc);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float hi, float lo) {
    const __hip_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// ---- Synchronous LDS copy helpers (cp.async replacements) ---------------------------------------

__device__ __forceinline__ void cp_sync_16(void* dst, const void* src) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ void cp_sync_8(void* dst, const void* src) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}

__device__ __forceinline__ void cp_sync_4(void* dst, const void* src) {
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
}

__device__ __forceinline__ void cp_sync_masked_16(void* dst, const void* src, int bytes) {
    if (bytes >= 16) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else if (bytes <= 0) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    } else {
        auto* d = reinterpret_cast<uint8_t*>(dst);
        const auto* s = reinterpret_cast<const uint8_t*>(src);
#pragma unroll
        for (int i = 0; i < 16; ++i) d[i] = i < bytes ? s[i] : 0;
    }
}

__device__ __forceinline__ void cp_sync_masked_8(void* dst, const void* src, int bytes) {
    if (bytes >= 8) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
    } else if (bytes <= 0) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
    } else {
        auto* d = reinterpret_cast<uint8_t*>(dst);
        const auto* s = reinterpret_cast<const uint8_t*>(src);
#pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = i < bytes ? s[i] : 0;
    }
}

// ---- Wave32 ldmatrix.sync.aligned.m8n8.x{2,4}[.trans] -------------------------------------------

__device__ __forceinline__ const void* shfl_ptr_w32(const void* p, int src_lane) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __shfl(static_cast<uint32_t>(u), src_lane, 32);
    const uint32_t hi = __shfl(static_cast<uint32_t>(u >> 32), src_lane, 32);
    return reinterpret_cast<const void*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    r0 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, g))[t];
    r1 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, 8 + g))[t];
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    r0 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, g))[t];
    r1 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, 8 + g))[t];
    r2 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, 16 + g))[t];
    r3 = reinterpret_cast<const uint32_t*>(shfl_ptr_w32(p, 24 + g))[t];
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const auto* p0e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 2 * t));
    const auto* p0o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 2 * t + 1));
    const auto* p1e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 8 + 2 * t));
    const auto* p1o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 8 + 2 * t + 1));
    r0 = uint32_t(p0e[g]) | (uint32_t(p0o[g]) << 16);
    r1 = uint32_t(p1e[g]) | (uint32_t(p1o[g]) << 16);
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const auto* p0e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 2 * t));
    const auto* p0o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 2 * t + 1));
    const auto* p1e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 8 + 2 * t));
    const auto* p1o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 8 + 2 * t + 1));
    const auto* p2e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 16 + 2 * t));
    const auto* p2o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 16 + 2 * t + 1));
    const auto* p3e = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 24 + 2 * t));
    const auto* p3o = reinterpret_cast<const uint16_t*>(shfl_ptr_w32(p, 24 + 2 * t + 1));
    r0 = uint32_t(p0e[g]) | (uint32_t(p0o[g]) << 16);
    r1 = uint32_t(p1e[g]) | (uint32_t(p1o[g]) << 16);
    r2 = uint32_t(p2e[g]) | (uint32_t(p2o[g]) << 16);
    r3 = uint32_t(p3e[g]) | (uint32_t(p3o[g]) << 16);
}

// ---- Wave32 mma.sync.aligned.m16n8k16 / m16n8k8 / m16n8k32 equivalents --------------------------


#if defined(BASALT_HIP_GFX103)
using wmma_v2f16 = basalt_hip_gfx103::v2f16;
#endif

#if defined(BASALT_HIP_GFX11)
using wmma_v4i32   = int __attribute__((ext_vector_type(4)));
using wmma_v8i32   = int __attribute__((ext_vector_type(8)));
using wmma_v8f32   = float __attribute__((ext_vector_type(8)));
using wmma_v16f16  = _Float16 __attribute__((ext_vector_type(16)));
using wmma_v16bf16 = __bf16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ void wmma_unpack_f32_m16n8_gfx11(
    const wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v_lo = acc[r];
        const float v_hi = acc[4 + r];
        const float x0 = __shfl(v_lo, l0, 32);
        const float x1 = __shfl(v_lo, l1, 32);
        const float x2 = __shfl(v_hi, l0, 32);
        const float x3 = __shfl(v_hi, l1, 32);
        if (r_idx == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

__device__ __forceinline__ void wmma_unpack_f32_m16n16_gfx11(
    const wmma_v8f32& acc,
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v_lo = acc[r];
        const float v_hi = acc[4 + r];
        const float x0 = __shfl(v_lo, l0, 32);
        const float x1 = __shfl(v_lo, l1, 32);
        const float x2 = __shfl(v_hi, l0, 32);
        const float x3 = __shfl(v_hi, l1, 32);
        const float y0 = __shfl(v_lo, l0 + 8, 32);
        const float y1 = __shfl(v_lo, l1 + 8, 32);
        const float y2 = __shfl(v_hi, l0 + 8, 32);
        const float y3 = __shfl(v_hi, l1 + 8, 32);
        if (r_idx == r) {
            s0 = x0; s1 = x1; s2 = x2; s3 = x3;
            t0 = y0; t1 = y1; t2 = y2; t3 = y3;
        }
    }
    d0_0 += s0; d1_0 += s1; d2_0 += s2; d3_0 += s3;
    d0_1 += t0; d1_1 += t1; d2_1 += t2; d3_1 += t3;
}

__device__ __forceinline__ wmma_v16f16 wmma_pack_a_m16k16_f16_gfx11(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
    }
    wmma_v16f16 va;
    __builtin_memcpy(&va, au, 32);
    return va;
}

__device__ __forceinline__ void wmma_unpack_i32_m16n8_gfx11(
    const wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int v_lo = acc[r];
        const int v_hi = acc[4 + r];
        const int x0 = __shfl(v_lo, l0, 32);
        const int x1 = __shfl(v_lo, l1, 32);
        const int x2 = __shfl(v_hi, l0, 32);
        const int x3 = __shfl(v_hi, l1, 32);
        if (r_idx == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}
#endif

#if defined(BASALT_HIP_GFX12)

using wmma_v2i32  = int __attribute__((ext_vector_type(2)));
using wmma_v8i32  = int __attribute__((ext_vector_type(8)));
using wmma_v8f32  = float __attribute__((ext_vector_type(8)));
using wmma_v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using wmma_v8bf16 = __bf16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void wmma_unpack_f32_m16n8(
    const wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = acc[r];
        const float x0 = __shfl(v, c0, 32);
        const float x1 = __shfl(v, c1, 32);
        const float x2 = __shfl(v, 16 + c0, 32);
        const float x3 = __shfl(v, 16 + c1, 32);
        if (g == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

__device__ __forceinline__ void wmma_unpack_f32_m16n16(
    const wmma_v8f32& acc,
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = acc[r];
        const float x0 = __shfl(v, c0, 32);
        const float x1 = __shfl(v, c1, 32);
        const float x2 = __shfl(v, 16 + c0, 32);
        const float x3 = __shfl(v, 16 + c1, 32);
        const float y0 = __shfl(v, 8 + c0, 32);
        const float y1 = __shfl(v, 8 + c1, 32);
        const float y2 = __shfl(v, 24 + c0, 32);
        const float y3 = __shfl(v, 24 + c1, 32);
        if (g == r) {
            s0 = x0; s1 = x1; s2 = x2; s3 = x3;
            t0 = y0; t1 = y1; t2 = y2; t3 = y3;
        }
    }
    d0_0 += s0; d1_0 += s1; d2_0 += s2; d3_0 += s3;
    d0_1 += t0; d1_1 += t1; d2_1 += t2; d3_1 += t3;
}

__device__ __forceinline__ wmma_v8f16 wmma_pack_a_m16k16_f16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
    }
    wmma_v8f16 va;
    __builtin_memcpy(&va, au, 16);
    return va;
}

__device__ __forceinline__ void wmma_unpack_i32_m16n8(
    const wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v = acc[r];
        const int x0 = __shfl(v, c0, 32);
        const int x1 = __shfl(v, c1, 32);
        const int x2 = __shfl(v, 16 + c0, 32);
        const int x3 = __shfl(v, 16 + c1, 32);
        if (g == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}
#endif

__device__ __forceinline__ void mma_m16n8k16_s32_s8_s8(int&, int&, int&, int&, uint32_t, uint32_t, uint32_t);

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float& d0, float& d1, float& d2, float& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4], bu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        bu[s] = l_h ? v1 : v0;
    }
    wmma_v8f16 va, vb;
    __builtin_memcpy(&va, au, 16);
    __builtin_memcpy(&vb, bu, 16);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    wmma_unpack_f32_m16n8(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8], bu[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
        bu[s]     = __shfl(b0, src, 32);
        bu[4 + s] = __shfl(b1, src, 32);
    }
    wmma_v16f16 va, vb;
    __builtin_memcpy(&va, au, 32);
    __builtin_memcpy(&vb, bu, 32);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
    wmma_unpack_f32_m16n8_gfx11(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX103)
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
    auto dot2 = [](uint32_t ua, uint32_t ub, float acc) -> float {
        wmma_v2f16 va2, vb2;
        __builtin_memcpy(&va2, &ua, 4);
        __builtin_memcpy(&vb2, &ub, 4);
        return __builtin_amdgcn_fdot2(va2, vb2, acc, false);
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = dot2(ua0, ub0, d0);
        d1 = dot2(ua0, ub1, d1);
        d2 = dot2(ua1, ub0, d2);
        d3 = dot2(ua1, ub1, d3);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        d0 = dot2(ua2, ub0, d0);
        d1 = dot2(ua2, ub1, d1);
        d2 = dot2(ua3, ub0, d2);
        d3 = dot2(ua3, ub1, d3);
    }
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#if defined(BASALT_HIP_GFX103)
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        v2f16 va0, va1, vb0, vb1;
        __builtin_memcpy(&va0, &ua0, 4);
        __builtin_memcpy(&va1, &ua1, 4);
        __builtin_memcpy(&vb0, &ub0, 4);
        __builtin_memcpy(&vb1, &ub1, 4);
        d0 = __builtin_amdgcn_fdot2(va0, vb0, d0, false);
        d1 = __builtin_amdgcn_fdot2(va0, vb1, d1, false);
        d2 = __builtin_amdgcn_fdot2(va1, vb0, d2, false);
        d3 = __builtin_amdgcn_fdot2(va1, vb1, d3, false);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        v2f16 va2, va3, vb0, vb1;
        __builtin_memcpy(&va2, &ua2, 4);
        __builtin_memcpy(&va3, &ua3, 4);
        __builtin_memcpy(&vb0, &ub0, 4);
        __builtin_memcpy(&vb1, &ub1, 4);
        d0 = __builtin_amdgcn_fdot2(va2, vb0, d0, false);
        d1 = __builtin_amdgcn_fdot2(va2, vb1, d1, false);
        d2 = __builtin_amdgcn_fdot2(va3, vb0, d2, false);
        d3 = __builtin_amdgcn_fdot2(va3, vb1, d3, false);
    }
#else
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&ua0));
        const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&ua1));
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&ub0));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&ub1));
        d0 = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, d0));
        d1 = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, d1));
        d2 = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, d2));
        d3 = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, d3));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&ua2));
        const float2 fa3 = __half22float2(*reinterpret_cast<const __half2*>(&ua3));
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&ub0));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&ub1));
        d0 = fmaf(fa2.x, fb0.x, fmaf(fa2.y, fb0.y, d0));
        d1 = fmaf(fa2.x, fb1.x, fmaf(fa2.y, fb1.y, d1));
        d2 = fmaf(fa3.x, fb0.x, fmaf(fa3.y, fb0.y, d2));
        d3 = fmaf(fa3.x, fb1.x, fmaf(fa3.y, fb1.y, d3));
    }
#endif
#endif
}

__device__ __forceinline__ void mma_m16n16k16_f32_f16(
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_0, uint32_t b1_0, uint32_t b0_1, uint32_t b1_1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4], bu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
        const uint32_t v0_0 = __shfl(b0_0, src, 32);
        const uint32_t v1_0 = __shfl(b1_0, src, 32);
        const uint32_t v0_1 = __shfl(b0_1, src, 32);
        const uint32_t v1_1 = __shfl(b1_1, src, 32);
        bu[s] = hi_row ? (l_h ? v1_1 : v0_1) : (l_h ? v1_0 : v0_0);
    }
    wmma_v8f16 va, vb;
    __builtin_memcpy(&va, au, 16);
    __builtin_memcpy(&vb, bu, 16);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    wmma_unpack_f32_m16n16(acc, d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8], bu[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
        const uint32_t v0_0 = __shfl(b0_0, src, 32);
        const uint32_t v1_0 = __shfl(b1_0, src, 32);
        const uint32_t v0_1 = __shfl(b0_1, src, 32);
        const uint32_t v1_1 = __shfl(b1_1, src, 32);
        bu[s]     = hi_row ? v0_1 : v0_0;
        bu[4 + s] = hi_row ? v1_1 : v1_0;
    }
    wmma_v16f16 va, vb;
    __builtin_memcpy(&va, au, 32);
    __builtin_memcpy(&vb, bu, 32);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
    wmma_unpack_f32_m16n16_gfx11(acc, d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1);
#else
    mma_m16n8k16_f32_f16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0_0, b1_0);
    mma_m16n8k16_f32_f16(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0_1, b1_1);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(uint32_t& d0, uint32_t& d1,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
    float f0 = c0.x, f1 = c0.y, f2 = c1.x, f3 = c1.y;
    mma_m16n8k16_f32_f16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
    const __half2 h0 = __floats2half2_rn(f0, f1);
    const __half2 h1 = __floats2half2_rn(f2, f3);
    d0 = *reinterpret_cast<const uint32_t*>(&h0);
    d1 = *reinterpret_cast<const uint32_t*>(&h1);
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(float& d0, float& d1, float& d2, float& d3,
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4], bu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        bu[s] = l_h ? v1 : v0;
    }
    wmma_v8bf16 va, vb;
    __builtin_memcpy(&va, au, 16);
    __builtin_memcpy(&vb, bu, 16);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
    wmma_unpack_f32_m16n8(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8], bu[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
        bu[s]     = __shfl(b0, src, 32);
        bu[4 + s] = __shfl(b1, src, 32);
    }
    wmma_v16bf16 va, vb;
    __builtin_memcpy(&va, au, 32);
    __builtin_memcpy(&vb, bu, 32);
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
    wmma_unpack_f32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ua0));
        const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ua1));
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ub0));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ub1));
        d0 = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, d0));
        d1 = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, d1));
        d2 = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, d2));
        d3 = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, d3));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        const float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ua2));
        const float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ua3));
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ub0));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&ub1));
        d0 = fmaf(fa2.x, fb0.x, fmaf(fa2.y, fb0.y, d0));
        d1 = fmaf(fa2.x, fb1.x, fmaf(fa2.y, fb1.y, d1));
        d2 = fmaf(fa3.x, fb0.x, fmaf(fa3.y, fb0.y, d2));
        d3 = fmaf(fa3.x, fb1.x, fmaf(fa3.y, fb1.y, d3));
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(float& d0, float& d1, float& d2, float& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float fa0 = __uint_as_float(__shfl(a0, g * 4 + s, 32));
        const float fa1 = __uint_as_float(__shfl(a1, g * 4 + s, 32));
        const float fb0 = __uint_as_float(__shfl(b0, n0 + s, 32));
        const float fb1 = __uint_as_float(__shfl(b0, n1 + s, 32));
        d0 = fmaf(fa0, fb0, d0);
        d1 = fmaf(fa0, fb1, d1);
        d2 = fmaf(fa1, fb0, d2);
        d3 = fmaf(fa1, fb1, d3);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float fa2 = __uint_as_float(__shfl(a2, g * 4 + s, 32));
        const float fa3 = __uint_as_float(__shfl(a3, g * 4 + s, 32));
        const float fb0 = __uint_as_float(__shfl(b1, n0 + s, 32));
        const float fb1 = __uint_as_float(__shfl(b1, n1 + s, 32));
        d0 = fmaf(fa2, fb0, d0);
        d1 = fmaf(fa2, fb1, d1);
        d2 = fmaf(fa3, fb0, d2);
        d3 = fmaf(fa3, fb1, d3);
    }
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, true, vb0, acc, false);

    const int a2_0 = static_cast<int>(__shfl(a2, base, 32));
    const int a2_1 = static_cast<int>(__shfl(a2, base + 1, 32));
    const int a3_0 = static_cast<int>(__shfl(a3, base, 32));
    const int a3_1 = static_cast<int>(__shfl(a3, base + 1, 32));
    const wmma_v2i32 va1 = {hi_row ? a3_0 : a2_0, hi_row ? a3_1 : a2_1};
    const wmma_v2i32 vb1 = {static_cast<int>(__shfl(b1, base, 32)), static_cast<int>(__shfl(b1, base + 1, 32))};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1, true, vb1, acc, false);
    wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    wmma_v4i32 va0, vb0, va1, vb1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
        const int u2 = static_cast<int>(__shfl(a2, base + s, 32));
        const int u3 = static_cast<int>(__shfl(a3, base + s, 32));
        va1[s] = hi_row ? u3 : u2;
        vb1[s] = static_cast<int>(__shfl(b1, base + s, 32));
    }
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb0, acc, false);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1, true, vb1, acc, false);
    wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = DP4A(ua0, ub0, d0);
        d1 = DP4A(ua0, ub1, d1);
        d2 = DP4A(ua1, ub0, d2);
        d3 = DP4A(ua1, ub1, d3);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        d0 = DP4A(ua2, ub0, d0);
        d1 = DP4A(ua2, ub1, d1);
        d2 = DP4A(ua3, ub0, d2);
        d3 = DP4A(ua3, ub1, d3);
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    mma_m16n8k32_s32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_m16n8k16_s32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    mma_m16n8k16_s32_s8_s8(d0, d1, d2, d3, a0, a1, b0);
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    const uint32_t f32 = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32);
}

__device__ __forceinline__ float dot4_e4m3(uint32_t a, uint32_t b, float acc) {
    acc = fmaf(e4m3_byte_to_f32(a & 0xFFu),         e4m3_byte_to_f32(b & 0xFFu),         acc);
    acc = fmaf(e4m3_byte_to_f32((a >> 8) & 0xFFu),  e4m3_byte_to_f32((b >> 8) & 0xFFu),  acc);
    acc = fmaf(e4m3_byte_to_f32((a >> 16) & 0xFFu), e4m3_byte_to_f32((b >> 16) & 0xFFu), acc);
    acc = fmaf(e4m3_byte_to_f32((a >> 24) & 0xFFu), e4m3_byte_to_f32((b >> 24) & 0xFFu), acc);
    return acc;
}

__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(va0, vb0, acc);

    const int a2_0 = static_cast<int>(__shfl(a2, base, 32));
    const int a2_1 = static_cast<int>(__shfl(a2, base + 1, 32));
    const int a3_0 = static_cast<int>(__shfl(a3, base, 32));
    const int a3_1 = static_cast<int>(__shfl(a3, base + 1, 32));
    const wmma_v2i32 va1 = {hi_row ? a3_0 : a2_0, hi_row ? a3_1 : a2_1};
    const wmma_v2i32 vb1 = {static_cast<int>(__shfl(b1, base, 32)), static_cast<int>(__shfl(b1, base + 1, 32))};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(va1, vb1, acc);
    wmma_unpack_f32_m16n8(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = dot4_e4m3(ua0, ub0, d0);
        d1 = dot4_e4m3(ua0, ub1, d1);
        d2 = dot4_e4m3(ua1, ub0, d2);
        d3 = dot4_e4m3(ua1, ub1, d3);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        d0 = dot4_e4m3(ua2, ub0, d0);
        d1 = dot4_e4m3(ua2, ub1, d1);
        d2 = dot4_e4m3(ua3, ub0, d2);
        d3 = dot4_e4m3(ua3, ub1, d3);
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s32_u8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, va0, true, vb0, acc, false);

    const int a2_0 = static_cast<int>(__shfl(a2, base, 32));
    const int a2_1 = static_cast<int>(__shfl(a2, base + 1, 32));
    const int a3_0 = static_cast<int>(__shfl(a3, base, 32));
    const int a3_1 = static_cast<int>(__shfl(a3, base + 1, 32));
    const wmma_v2i32 va1 = {hi_row ? a3_0 : a2_0, hi_row ? a3_1 : a2_1};
    const wmma_v2i32 vb1 = {static_cast<int>(__shfl(b1, base, 32)), static_cast<int>(__shfl(b1, base + 1, 32))};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, va1, true, vb1, acc, false);
    wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    wmma_v4i32 va0, vb0, va1, vb1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
        const int u2 = static_cast<int>(__shfl(a2, base + s, 32));
        const int u3 = static_cast<int>(__shfl(a3, base + s, 32));
        va1[s] = hi_row ? u3 : u2;
        vb1[s] = static_cast<int>(__shfl(b1, base + s, 32));
    }
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, va0, true, vb0, acc, false);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, va1, true, vb1, acc, false);
    wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX103)
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
    int b0_sum = 0, b1_sum = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int ua0 = static_cast<int>(__shfl(a0, g * 4 + s, 32) ^ 0x80808080u);
        const int ua1 = static_cast<int>(__shfl(a1, g * 4 + s, 32) ^ 0x80808080u);
        const int ub0 = static_cast<int>(__shfl(b0, n0 + s, 32));
        const int ub1 = static_cast<int>(__shfl(b0, n1 + s, 32));
        b0_sum = __builtin_amdgcn_sdot4(0x01010101, ub0, b0_sum, false);
        b1_sum = __builtin_amdgcn_sdot4(0x01010101, ub1, b1_sum, false);
        d0 = __builtin_amdgcn_sdot4(ua0, ub0, d0, false);
        d1 = __builtin_amdgcn_sdot4(ua0, ub1, d1, false);
        d2 = __builtin_amdgcn_sdot4(ua1, ub0, d2, false);
        d3 = __builtin_amdgcn_sdot4(ua1, ub1, d3, false);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int ua2 = static_cast<int>(__shfl(a2, g * 4 + s, 32) ^ 0x80808080u);
        const int ua3 = static_cast<int>(__shfl(a3, g * 4 + s, 32) ^ 0x80808080u);
        const int ub0 = static_cast<int>(__shfl(b1, n0 + s, 32));
        const int ub1 = static_cast<int>(__shfl(b1, n1 + s, 32));
        b0_sum = __builtin_amdgcn_sdot4(0x01010101, ub0, b0_sum, false);
        b1_sum = __builtin_amdgcn_sdot4(0x01010101, ub1, b1_sum, false);
        d0 = __builtin_amdgcn_sdot4(ua2, ub0, d0, false);
        d1 = __builtin_amdgcn_sdot4(ua2, ub1, d1, false);
        d2 = __builtin_amdgcn_sdot4(ua3, ub0, d2, false);
        d3 = __builtin_amdgcn_sdot4(ua3, ub1, d3, false);
    }
    b0_sum <<= 7;
    b1_sum <<= 7;
    d0 += b0_sum; d1 += b1_sum; d2 += b0_sum; d3 += b1_sum;
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = __builtin_amdgcn_sudot4(false, ua0, true, ub0, d0, false);
        d1 = __builtin_amdgcn_sudot4(false, ua0, true, ub1, d1, false);
        d2 = __builtin_amdgcn_sudot4(false, ua1, true, ub0, d2, false);
        d3 = __builtin_amdgcn_sudot4(false, ua1, true, ub1, d3, false);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        d0 = __builtin_amdgcn_sudot4(false, ua2, true, ub0, d0, false);
        d1 = __builtin_amdgcn_sudot4(false, ua2, true, ub1, d1, false);
        d2 = __builtin_amdgcn_sudot4(false, ua3, true, ub0, d2, false);
        d3 = __builtin_amdgcn_sudot4(false, ua3, true, ub1, d3, false);
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k16_s32_s8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, true, vb0, acc, false);
    wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif defined(BASALT_HIP_GFX11)
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    wmma_v4i32 va0, vb0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
    }
    wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb0, acc, false);
    wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = DP4A(ua0, ub0, d0);
        d1 = DP4A(ua0, ub1, d1);
        d2 = DP4A(ua1, ub0, d2);
        d3 = DP4A(ua1, ub1, d3);
    }
#endif
}

// ---------------------------------------------------------------------------
// Wave32 movmatrix.sync.aligned.m8n8.trans.b16
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t movmatrix_m8n8_trans_b16(uint32_t pair) {
    const int lane = __lane_id();
    const int r = lane >> 2;
    const int c0 = (lane & 3) << 1;
    const int c1 = c0 | 1;
    const uint32_t v0 = __shfl(pair, (c0 << 2) | (r >> 1));
    const uint32_t v1 = __shfl(pair, (c1 << 2) | (r >> 1));
    const uint32_t lo = (r & 1) ? (v0 >> 16) : (v0 & 0xFFFFu);
    const uint32_t hi = (r & 1) ? (v1 >> 16) : (v1 & 0xFFFFu);
    return lo | (hi << 16);
}

// ---------------------------------------------------------------------------
// CTA-local software mbarrier (shared memory uint64_t: [expected, arrived])
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t expected) {
    uint32_t* p = reinterpret_cast<uint32_t*>(b);
    p[0] = expected;
    __hip_atomic_store(&p[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    uint32_t* p = reinterpret_cast<uint32_t*>(b);
    __hip_atomic_fetch_add(&p[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    uint32_t* p = reinterpret_cast<uint32_t*>(b);
    const uint32_t expected = p[0];
    while (((__hip_atomic_load(&p[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) / expected) & 1u) == (phase & 1u)) {
        __builtin_amdgcn_s_sleep(1);
    }
}

}  // namespace basalt::gpu

#endif  // __HIPCC__
