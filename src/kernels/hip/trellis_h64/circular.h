#pragma once

#include <hip/hip_runtime.h>
#ifdef BASALT_TRELLIS_H64
#include <basalt/kernels/iq_kernels.hpp>
#endif

namespace trellis_h64 {
hipError_t dequant_u2(const void* blob, uint16_t* gu, uint16_t* down, void* stream);

// Device pointers only. Each row has width/64 contiguous 18-byte blocks.
// levels contains 4096 FP32 values in encoder order. Zero the device-side
// invalid flag before launch and check it after synchronizing the stream.
// A bad FP16 scale sets the flag to 1 and invalidates the entire result.
// Input and output buffers must be disjoint and live through completion.
hipError_t decode(const unsigned char* blocks, const float* levels, unsigned rows,
                  unsigned width, float* output, unsigned* invalid, hipStream_t stream);

// Same layout. x has width entries and output has rows entries.
hipError_t gemv(const unsigned char* blocks, const float* levels, unsigned rows,
                unsigned width, const float* x, float* output, unsigned* invalid,
                hipStream_t stream);

#ifdef BASALT_TRELLIS_H64
// Allocate native_expert_scratch_bytes(L, cap_entries). The first cap_entries
// FP32 [512] rows hold SwiGLU. The prompt path interleaves gate and up.
// Invalid scales decode to NaNs, which propagate through the affected dots.
hipError_t expert_grouped(const basalt::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x,
                          void* scratch, float* out, void* stream, int64_t grid_groups = 0);
#ifdef BASALT_H64_DIAGNOSTICS
hipError_t expert_grouped_variant(int variant, const basalt::kernels::NativeExpertLayout& L,
                          const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                          int64_t cap_groups, int64_t cap_entries, const void* x, void* scratch,
                          float* out, void* stream, int64_t grid_groups = 0);
#endif
hipError_t dequant_gu_f16(const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                          uint16_t* dst, void* stream, bool exact = false);
hipError_t dequant_down_f16(const void* down, int64_t n, uint16_t* dst, void* stream, bool exact = false);
#endif

} // namespace trellis_h64
