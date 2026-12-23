#include "circular.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace trellis_h64 {
namespace {

using Index = unsigned long long;
constexpr unsigned groups = 8;
constexpr unsigned lanes = 32;

// The newest symbol occupies the low two bits. The first five positions
// use the tail of this same block, even at a row boundary.
__device__ inline double coefficient(const unsigned char* codes, const float* levels,
                                     float scale, unsigned j) {
    unsigned state = 0;
    #pragma unroll
    for (unsigned age = 0; age < 6; ++age) {
        const unsigned i = (j + 64 - age) & 63;
        const unsigned symbol = (codes[i / 4] >> (2 * (i % 4))) & 3;
        state |= symbol << (2 * age);
    }
    // Round the product to FP32 before widening for the inverse transform.
    const float value = scale * levels[state];
    return static_cast<double>(value);
}

__device__ inline float unrotate(double value, unsigned column) {
    // The sign hash intentionally uses wrapping 32-bit arithmetic.
    const unsigned k = column + 1;
    const unsigned neg = ((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31;
    return static_cast<float>(value * (neg ? -0.125 : 0.125));
}

// Each 32-lane subgroup owns one H64 block. A lane holds both halves
// of its last butterfly, so no inter-wave exchange is needed for the FWHT.
template<bool project>
__device__ inline void read_rows(const unsigned char* blocks, const float* levels,
                                 unsigned rows, unsigned width, const float* x,
                                 float* output, unsigned* invalid) {
    const unsigned lane = threadIdx.x % lanes;
    const unsigned group = threadIdx.x / lanes;
    const unsigned stride = width / 64;
    for (Index row = blockIdx.x; row < rows; row += gridDim.x) {
        double dot = 0;
        for (unsigned b = group; b < stride; b += groups) {
            const unsigned char* src = blocks + (row * stride + b) * 18;
            const unsigned bits = src[0] | (unsigned(src[1]) << 8);
            if (!bits || bits >= 0x7c00u) {
                if (lane == 0) atomicExch(invalid, 1u);
                continue;
            }
            const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
            double lo = coefficient(src + 2, levels, scale, lane);
            double hi = coefficient(src + 2, levels, scale, lane + lanes);
            #pragma unroll
            for (unsigned bit = 1; bit < lanes; bit *= 2) {
                const double peer_lo = __shfl_xor(lo, bit, lanes);
                const double peer_hi = __shfl_xor(hi, bit, lanes);
                lo = (lane & bit) ? peer_lo - lo : lo + peer_lo;
                hi = (lane & bit) ? peer_hi - hi : hi + peer_hi;
            }
            const unsigned col0 = lane * stride + b;
            const unsigned col1 = col0 + lanes * stride;
            const float w0 = unrotate(lo + hi, col0);
            const float w1 = unrotate(lo - hi, col1);
            if constexpr (project) {
                dot += static_cast<double>(w0) * x[col0];
                dot += static_cast<double>(w1) * x[col1];
            } else {
                output[row * width + col0] = w0;
                output[row * width + col1] = w1;
            }
        }
        if constexpr (project) {
            __shared__ double partials[groups];
            #pragma unroll
            for (unsigned delta = lanes / 2; delta; delta /= 2)
                dot += __shfl_down(dot, delta, lanes);
            if (lane == 0) partials[group] = dot;
            __syncthreads();
            if (threadIdx.x == 0) {
                double sum = 0;
                #pragma unroll
                for (unsigned g = 0; g < groups; ++g) sum += partials[g];
                output[row] = static_cast<float>(sum);
            }
            __syncthreads(); // Keep the next row from overwriting partials.
        }
    }
}

template<bool project>
__global__ void circular_kernel(const unsigned char* blocks, const float* levels,
                                unsigned rows, unsigned width, const float* x,
                                float* output, unsigned* invalid) {
    read_rows<project>(blocks, levels, rows, width, x, output, invalid);
}

template<bool project>
hipError_t launch(const unsigned char* blocks, const float* levels,
                  unsigned rows, unsigned width, const float* x,
                  float* output, unsigned* invalid, hipStream_t stream) {
    // Dense FP32 is the largest possible byte span, including the packed input.
    if (!blocks || !levels || !output || !invalid || (project && !x) ||
        !rows || !width || width % 64 || Index(rows) * width > SIZE_MAX / sizeof(float))
        return hipErrorInvalidValue;

    const unsigned grid = rows < 65535u ? rows : 65535u;
    circular_kernel<project><<<grid, groups * lanes, 0, stream>>>(
        blocks, levels, rows, width, x, output, invalid);
    return hipGetLastError();
}

} // namespace

hipError_t decode(const unsigned char* blocks, const float* levels, unsigned rows,
                  unsigned width, float* output, unsigned* invalid, hipStream_t stream) {
    return launch<false>(blocks, levels, rows, width, nullptr, output, invalid, stream);
}

hipError_t gemv(const unsigned char* blocks, const float* levels, unsigned rows,
                unsigned width, const float* x, float* output, unsigned* invalid,
                hipStream_t stream) {
    return launch<true>(blocks, levels, rows, width, x, output, invalid, stream);
}

} // namespace trellis_h64
