#pragma once

// A packed 18-byte block is always 16-bit aligned, but adjacent blocks
// alternate their alignment modulo 4. Never load across a block boundary.
__device__ __constant__ float window_levels[4096] = {
#include <trellis_h64_windows.inc>
};

__device__ __forceinline__ unsigned word16(const unsigned char* src) {
    unsigned short bits;
    __builtin_memcpy(&bits, src, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float scale16(const unsigned char* block) {
    const unsigned bits = word16(block);
    return bits && bits < 0x7c00u ? __half2float(__ushort_as_half(bits)) : NAN;
}

// Five preceding symbols + eight new symbols. Unlike the reset variant
// in the Vulkan reader the first word takes its tail from the last word.
__device__ __forceinline__ unsigned window26(const unsigned char* block, unsigned i) {
    const unsigned char* codes = block + 2;
    const unsigned before = word16(codes + 2 * ((i + 7) & 7));
    return (before >> 6) | (word16(codes + 2 * i) << 10);
}

__device__ __forceinline__ float level(unsigned raw) {
    return window_levels[raw & 4095u];
}

__device__ __forceinline__ float symbol(const unsigned char* block, unsigned j) {
    return level(window26(block, j >> 3) >> (2 * (j & 7)));
}
