#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <basalt/kernels/trellis_h64.hpp>

#if defined(__FAST_MATH__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1201__))
#error "Exact packed H64 projections require gfx1201 and strict floating-point operations"
#endif

namespace basalt::prefill::h64_tile {
namespace table {
#include "windows.cuh"
}

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

// Each H64 block scatters over all of K. Decode 16 complete matrix rows
// into an LDS tile, then let one wave consume each contiguous split of K.
// A 16 x 2048 tile fits exactly in 64 KiB. Reuse it for split reduction.
template<int K, int SK, int Waves, bool Q4>
union Tile {
    Half8 w[Q4 ? 1 : K / 8][16];
    float sum[SK == 1 ? 1 : Waves][8][32];
};

template <int K> __device__ __forceinline__ int swizzle(int row, int vector) {
    return row ^ ((vector / (K / 64)) & 7);
}

namespace {
// One lane handles one word (eight coefficients) in two adjacent blocks.
// Store both groups of eight signs in the high bits of their FP16 lanes.
// For coefficient k the sign bits are (mask << k) & 0x80008000.
template <unsigned K> struct SignTable {
    unsigned mask[K / 16]{};

    __host__ __device__ constexpr SignTable() {
        constexpr unsigned pitch = K / 64;
        for (unsigned word = 0; word < 8; ++word) {
            for (unsigned b = 0; b < pitch; b += 2) {
                unsigned signs = 0;
                for (unsigned k = 0; k < 8; ++k) {
                    for (unsigned j = 0; j < 2; ++j) {
                        const unsigned x = (word * 8 + k) * pitch + b + j + 1;
                        const unsigned hash = (x * 2654435761u) ^ (x * x * 2246822519u);
                        signs |= (hash >> 31) << (15 + j * 16 - k);
                    }
                }
                mask[(word * pitch + b) / 2] = signs;
            }
        }
    }
};

__device__ __constant__ SignTable<2048> signs2048{};
__device__ __constant__ SignTable<512> signs512{};
} // namespace

template <int bit> __device__ __forceinline__ float butterfly(float v, unsigned lane) {
    static_assert(bit == 1 || bit == 2 || bit == 4);
    // Lane bit clear selects peer + v, lane bit set selects peer - v.
    const unsigned neg = ((lane & bit) ? 0x80000000u : 0u);
    const float w = __uint_as_float(__float_as_uint(v) ^ neg);
#if defined(__gfx1201__)
    float out;
    if constexpr (bit == 1)
        asm("v_add_f32_dpp %0, %1, %2 row_xmask:1 row_mask:0xf bank_mask:0xf" : "=v"(out) : "v"(v), "v"(w));
    if constexpr (bit == 2)
        asm("v_add_f32_dpp %0, %1, %2 row_xmask:2 row_mask:0xf bank_mask:0xf" : "=v"(out) : "v"(v), "v"(w));
    if constexpr (bit == 4)
        asm("v_add_f32_dpp %0, %1, %2 row_xmask:4 row_mask:0xf bank_mask:0xf" : "=v"(out) : "v"(v), "v"(w));
    return out;
#else
    return __shfl_xor(v, bit, 32) + w;
#endif
}

template <int bit> __device__ __forceinline__ void fwht(float (&h)[8], unsigned lane) {
    // The first three butterflies stay within a word. DPP exchanges the
    // other three across an aligned group of eight lanes in the same row.
    if constexpr (bit < 8) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (!(i & bit)) {
                const float a = h[i], b = h[i + bit];
                h[i] = a + b;
                h[i + bit] = a - b;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++)
            h[i] = butterfly<bit / 8>(h[i], lane);
    }
    if constexpr (bit < 32)
        fwht<2 * bit>(h, lane);
}

template <bool GU> __device__ __forceinline__ void expand(const uint8_t* src, Half8 (*tile)[16]) {
#pragma clang fp contract(off)
    constexpr unsigned K = GU ? 2048 : 512, pitch = K / 64;
    // Each wave expands eight adjacent H64 blocks in each of two rows.
    // A quartet of eight-lane groups writes one contiguous vector of halves.
    const unsigned word = threadIdx.x & 7, pair = (threadIdx.x / 8) & 3;
    // A workgroup may process four down tiles, each with its own 256 threads.
    const unsigned wave = (threadIdx.x / 32) % (GU ? 32 : 8);
    const unsigned first = wave / (pitch / 8);
    const unsigned b = (wave * 8) % pitch + pair * 2;
    const unsigned col = 16 * blockIdx.x + first;
    const auto* matrix = src + (GU && (col & 1) ? kernels::kH64MatrixBytes : 0);
    const auto* start = matrix + ((GU ? col / 2 : col) * pitch + b) * 18;
    const unsigned signs = (GU ? signs2048.mask : signs512.mask)[(word * pitch + b) / 2];
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll 2
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned row = first + i * 8;
        const auto* block = start + i * (GU ? 4 : 8) * pitch * 18;
        Half2 out[8];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const auto* p = block + j * 18;
            const float scale = table::scale16(p);
            const unsigned bits = __float_as_uint(scale);
            const float mantissa = __uint_as_float((bits & 0x7fffffu) | 0x3f800000u);
            const float factor = scale > 0 ? __uint_as_float((bits & 0x7f800000u) - (3u << 23)) : NAN;
            const unsigned raw = table::window26(p, word);
            // Keep the rounded product and high/residual split from expand_exact.
            float h[8], l[8];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                const float a = mantissa * table::level(raw >> (2 * k));
                h[k] = (a + 192.f) - 192.f;
                l[k] = a - h[k];
            }
            fwht<1>(h, word);
            fwht<1>(l, word);
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                const float v = (h[k] + l[k]) * factor;
                out[k][j] = static_cast<_Float16>(v);
            }
        }
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            // Here vec / pitch == word, matching the WMMA swizzle.
            const unsigned vec = ((word * 8 + k) * pitch + b) / 8;
            // Rounding is symmetric, including signed zeros and subnormals.
            unsigned packed;
            __builtin_memcpy(&packed, &out[k], sizeof(packed));
            packed ^= (signs << k) & 0x80008000u;
            __builtin_memcpy(&reinterpret_cast<Half2*>(&tile[vec][row ^ word])[pair], &packed, sizeof(packed));
        }
    }
}

template<bool GU>
__device__ __forceinline__ Half8 q4_fragment(const uint8_t* src, int col, int k) {
    constexpr int K = GU ? 2048 : 512;
    const auto* matrix = src + (GU && (col & 1) ? kernels::kH64Q4MatrixBytes : 0);
    const auto* block = matrix + 16 + ((GU ? col / 2 : col) * (K / 64) + k / 64) * 34;
    const float scale = __half2float(__ushort_as_half(table::word16(block)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int code = block[2 + ((k & 63) / 2) + j];
        result[2 * j] = static_cast<_Float16>(scale * ((code & 15) - 8));
        result[2 * j + 1] = static_cast<_Float16>(scale * ((code >> 4) - 8));
    }
    return result;
}

template<bool GU, bool Q4, int SK, int Waves>
__device__ __forceinline__ void stage(const uint16_t* __restrict__ X, const uint8_t* __restrict__ src,
                                      float* __restrict__ Y, int T) {
#if defined(__gfx1201__)
    constexpr int K = GU ? 2048 : 512, N = GU ? 1024 : 2048;
    constexpr int width = 16 * (Waves / SK);
    __shared__ Tile<K, SK, Waves, Q4> tile;
    if constexpr (!Q4) {
        expand<GU>(src, tile.w);
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    const int row = lane & 15, hi = lane / 16;
    const int split = wave % SK;
    const int base = width * blockIdx.y + (wave / SK) * 16;
    const int col = 16 * blockIdx.x + row;
    const int token = base + row;
    Float8 acc{};
    if (base < T) {
#pragma unroll 4
        for (int offset = 0; offset < K / SK; offset += 16) {
            const int k = split * (K / SK) + offset + hi * 8;
            const Half8 a = token < T ? *reinterpret_cast<const Half8*>(X + token * K + k) : Half8{};
            Half8 b;
            if constexpr (Q4) b = q4_fragment<GU>(src, col, k);
            else b = tile.w[k / 8][swizzle<K>(row, k / 8)];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        }
    }
    if constexpr (SK == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = base + 8 * hi + i;
            if (t < T) Y[t * N + col] = acc[i];
        }
    } else {
        if constexpr (!Q4) __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) tile.sum[wave][i][lane] = acc[i];
        __syncthreads();
#pragma unroll
        for (int i = split; i < 8; i += SK) {
            const int t = base + 8 * hi + i;
            if (t < T) {
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < SK; ++j) sum += tile.sum[wave - split + j][i][lane];
                Y[t * N + col] = sum;
            }
        }
    }
#endif
}

template<bool GU, bool Q4, int SK, int Waves>
__global__ void __launch_bounds__(Waves * 32)
kernel(const uint16_t* X, const uint8_t* src, float* Y, int T) {
    stage<GU, Q4, SK, Waves>(X, src, Y, T);
}

template<bool GU, bool Q4, int SK>
inline void launch(const uint16_t* X, const uint8_t* src, float* Y, int T, hipStream_t stream) {
    constexpr int waves = Q4 ? 8 : GU ? 32 : 8;
    constexpr int width = 16 * (waves / SK);
    const dim3 grid(GU ? 64 : 128, (T + width - 1) / width);
    kernel<GU, Q4, SK, waves><<<grid, waves * 32, 0, stream>>>(X, src, Y, T);
}

// The calling GEMM must have enough workspace for the generic split choice.
// src starts at gate (followed by up) or at down. Q4 offsets include headers.
// small combines groups originally no longer than 32 rows, preserving
// their 8 / 4 splits even when their concatenation exceeds 32 rows.
template<bool GU, bool Q4 = false>
inline hipError_t project(const uint16_t* X, const uint8_t* src, float* Y, int T, hipStream_t stream,
                          bool small = false) {
    if (!X || !src || !Y || T <= 0 || (reinterpret_cast<uintptr_t>(X) & 15)) return hipErrorInvalidValue;
    if (small || T <= 32) launch<GU, Q4, GU ? 8 : 4>(X, src, Y, T, stream);
    else if (GU && T <= 64) launch<GU, Q4, 4>(X, src, Y, T, stream);
    else launch<GU, Q4, 1>(X, src, Y, T, stream);
    return hipGetLastError();
}

struct Item {
    const uint16_t* X;
    const uint8_t* src;
    float* Y;
    int T;
};
struct Batch {
    static constexpr int capacity = 16;
    Item items[capacity];
};

template<bool GU, bool Q4, int SK, int Waves>
__global__ void __launch_bounds__(Waves * 32) grouped_kernel(Batch batch) {
    const auto& item = batch.items[blockIdx.z];
    if (blockIdx.y * (16 * Waves / SK) >= item.T) return;
    stage<GU, Q4, SK, Waves>(item.X, item.src, item.Y, item.T);
}

// Each matrix family has a homogeneous encoding in this batch. The caller
// selects SK from the individual window lengths before joining the windows.
template<bool GU, bool Q4, int SK>
inline hipError_t project_grouped(const Batch& batch, int count, int rows_max, hipStream_t stream) {
    static_assert(SK == 1 || SK == 4 || (GU && SK == 8));
    if (count < 1 || count > Batch::capacity || rows_max < 1 || rows_max > 4096) return hipErrorInvalidValue;
    constexpr int waves = Q4 ? 8 : GU ? 32 : 8;
    constexpr int width = 16 * (waves / SK);
    const dim3 grid(GU ? 64 : 128, (rows_max + width - 1) / width, count);
    grouped_kernel<GU, Q4, SK, waves><<<grid, waves * 32, 0, stream>>>(batch);
    return hipGetLastError();
}
}  // namespace basalt::prefill::h64_tile
