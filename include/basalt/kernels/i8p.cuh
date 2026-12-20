// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// A row keeps its 2048 bytes, in tiles of 128 values that keep their 128 bytes (so a [rows][128] tile of the int8 rows and
// of the planes are the same bytes of a row): for every code u = q + 128 of the tile its upper 4 bits (bits 4..7, 16 bytes
// a block of 32 values), then its lower 4 bits (bits 0..3, 16 bytes a block).  A screen reads only the first 64 bytes of
// every tile; the scales are untouched.
#pragma once

#include "basalt/gpu/runtime.hpp"
#include <cstdint>
#include "basalt/gpu/runtime.hpp"

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                 // values a row
constexpr int kBlocks = kIn / 32;
constexpr int kRowBytes = kIn;
constexpr int kTile = 128;                // values (and bytes) a tile
// byte offsets of block b's planes in a row
#if defined(__gfx1200__) || defined(__gfx1201__)
// Contiguous upper/lower nibble planes per row (1024 B each) to avoid 128 B cache-line overfetch during screen.
__host__ __device__ constexpr int hi4_at(int b) { return 16 * b; }
__host__ __device__ constexpr int lo4_at(int b) { return 1024 + 16 * b; }
#else
__host__ __device__ constexpr int hi4_at(int b) { return kTile * (b / 4) + 16 * (b % 4); }
__host__ __device__ constexpr int lo4_at(int b) { return kTile * (b / 4) + 64 + 16 * (b % 4); }
#endif

// The raw words of block b of a row: its four upper-nibble words (bits 4..7) and four lower-nibble words (bits 0..3).
struct Block {
    uint4 hi4, lo4;
};

// The block's codes u >> 4, one per byte: h[2p] values 8p..8p+3, h[2p + 1] values 8p+4..8p+7.
__device__ __forceinline__ void hi4(const Block& b, uint32_t (&h)[8]) {
    const uint32_t hi[4] = {b.hi4.x, b.hi4.y, b.hi4.z, b.hi4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        h[2 * p] = hi[p] & 0x0f0f0f0fu;
        h[2 * p + 1] = (hi[p] >> 4) & 0x0f0f0f0fu;
    }
}

// The block's int8 codes as the int8 row holds them, four a word in the same order as hi4.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t hi[4] = {b.hi4.x, b.hi4.y, b.hi4.z, b.hi4.w};
    const uint32_t lo[4] = {b.lo4.x, b.lo4.y, b.lo4.z, b.lo4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        q[2 * p] = (((hi[p] & 0x0f0f0f0fu) << 4) | (lo[p] & 0x0f0f0f0fu)) ^ 0x80808080u;
        q[2 * p + 1] = ((hi[p] & 0xf0f0f0f0u) | ((lo[p] >> 4) & 0x0f0f0f0fu)) ^ 0x80808080u;
    }
}

}  // namespace basalt::kernels::i8p
