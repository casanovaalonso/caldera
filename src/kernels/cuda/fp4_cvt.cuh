#pragma once

#include "basalt/gpu/runtime.hpp"
#if defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#elif !defined(BASALT_BACKEND_HIP)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__HIPCC__)
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = basalt::gpu::e2m1x2_byte_to_f16x2((w >> (8 * i)) & 0xFFu);
#else
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__HIPCC__)
    lo = basalt::gpu::e4m3x2_to_f16x2_bits(w & 0xFFFFu);
    hi = basalt::gpu::e4m3x2_to_f16x2_bits(w >> 16);
#else
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
#if defined(__HIPCC__) && defined(BASALT_HIP_GFX11)
    const uint32_t bits = basalt::gpu::e4m3x2_to_f16x2_bits(db & 0xFFFFu);
    return *reinterpret_cast<const __half2*>(&bits);
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
#endif
}

}  // namespace basalt::kernels
