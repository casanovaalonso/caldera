#pragma once

#include <hip/hip_runtime.h>

namespace trellis_h64 {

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

} // namespace trellis_h64
