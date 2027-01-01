#pragma once

#include "h64_tile.cuh"

namespace basalt::prefill::grouped_h64 {

// Row bands preserve the original 256-token split-K reductions. Each band
// starts on a fresh WMMA tile, but its activation rows need no padding.
struct Mixed {
    const uint16_t* x;
    const uint8_t* src;
    float* y;
    uint16_t rows[3];
    uint16_t tiles;
};

struct MixedBatch {
    static constexpr int capacity = 16;
    Mixed items[capacity];
};

template<bool GU>
__device__ __forceinline__ void expand_q4(const uint8_t* src, h64_tile::Half8 (*weight)[16], unsigned tid) {
#pragma clang fp contract(off)
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int K = GU ? 2048 : 512, pitch = K / 64;
    const unsigned row = (tid / 2) / pitch, block = (tid / 2) % pitch;
    const unsigned col = 16 * blockIdx.x + row;
    const auto* matrix = src + (GU && (col & 1) ? kernels::kH64Q4MatrixBytes : 0);
    const auto* p = matrix + 16 + ((GU ? col / 2 : col) * pitch + block) * 34;
    const float scale = __half2float(__ushort_as_half(h64_tile::table::word16(p)));
    const auto* codes = p + 2 + (tid & 1) * 16;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        uint32_t raw;
        __builtin_memcpy(&raw, codes + 4 * part, sizeof(raw));
        h64_tile::Half8 result;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Half bits 0x6400 | n represent exactly 1024 + n for a nibble.
            const uint32_t code = raw >> (8 * j);
            const uint32_t bits = 0x64006400u | (code & 15u) | ((code & 0xf0u) << 12);
            const Half2 v = __builtin_bit_cast(Half2, bits) - Half2{1032, 1032};
            const Half2 z = v * static_cast<_Float16>(scale);
            result[2 * j] = z[0];
            result[2 * j + 1] = z[1];
        }
        const unsigned vec = block * 8 + (tid & 1) * 4 + part;
        weight[vec][h64_tile::swizzle<K>(row, vec)] = result;
    }
}

template<bool GU, bool Q4>
__global__ void __launch_bounds__(GU ? 1024 : 512) mixed_kernel(MixedBatch batch) {
#if defined(__gfx1201__)
    constexpr int K = GU ? 2048 : 512, N = GU ? 1024 : 2048;
    constexpr int planes = GU ? 1 : 2, unroll = GU ? 8 : 4;
    constexpr int stride = (N / planes) * (K / 64) * (Q4 ? 34 : 18);
    const auto& it = batch.items[blockIdx.z];
    const int first = blockIdx.y * (GU ? 32 : 16);
    if (first >= it.tiles) return;

    // Down shares each X fragment between two 16-column tiles. Each half
    // of the block expands one tile using plane-local wave numbers 0..7.
    __shared__ h64_tile::Half8 weight[planes][K / 8][16];
    const unsigned plane = GU ? 0 : threadIdx.x / 256;
    const auto* src = it.src + plane * stride;
    if constexpr (Q4) expand_q4<GU>(src, weight[plane], GU ? threadIdx.x : threadIdx.x % 256);
    else h64_tile::expand<GU>(src, weight[plane]);
    __syncthreads();

    const int tile = first + threadIdx.x / 32;
    if (tile >= it.tiles) return;
    const int small = it.rows[0], mid = it.rows[1];
    const int s = (small + 15) / 16, m = (mid + 15) / 16;
    int base, end, shift;
    if (tile < s) {
        base = tile * 16;
        end = small;
        shift = GU ? 3 : 2;
    } else if (tile < s + m) {
        base = small + (tile - s) * 16;
        end = small + mid;
        shift = GU ? 2 : 0;
    } else {
        base = small + mid + (tile - s - m) * 16;
        end = small + mid + it.rows[2];
        shift = 0;
    }
    const int lane = threadIdx.x & 31, row = lane & 15, hi = lane / 16;
    const int step = K >> shift, token = base + row, col = 16 * blockIdx.x + row;
    h64_tile::Float8 sum[planes]{};
#pragma unroll 1
    for (int part = 0; part < K; part += step) {
        h64_tile::Float8 acc[planes]{};
#pragma unroll 1
        for (int i = 0; i < step; i += 16 * unroll) {
#pragma unroll
            for (int v = 0; v < unroll; ++v) {
                const int k = part + i + 16 * v + 8 * hi;
                const auto x = token < end ? *reinterpret_cast<const h64_tile::Half8*>(it.x + token * K + k)
                                           : h64_tile::Half8{};
#pragma unroll
                for (int j = 0; j < planes; ++j) {
                    const auto w = weight[j][k / 8][h64_tile::swizzle<K>(row, k / 8)];
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, w, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < planes; ++j) sum[j] = shift ? sum[j] + acc[j] : acc[j];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = base + 8 * hi + i;
        if (t < end) {
#pragma unroll
            for (int j = 0; j < planes; ++j) it.y[t * N + col + j * (N / planes)] = sum[j][i];
        }
    }
#endif
}

template<bool GU, bool Q4>
inline hipError_t launch_mixed(const MixedBatch& batch, int count, hipStream_t stream) {
    constexpr int waves = GU ? 32 : 16;
    if (count < 1 || count > MixedBatch::capacity) return hipErrorInvalidValue;
    int tiles = 0;
    for (int j = 0; j < count; ++j)
        if (batch.items[j].tiles > tiles) tiles = batch.items[j].tiles;
    if (!tiles) return hipErrorInvalidValue;
    const dim3 grid(64, (tiles + waves - 1) / waves, count);
    mixed_kernel<GU, Q4><<<grid, waves * 32, 0, stream>>>(batch);
    return hipGetLastError();
}
}  // namespace basalt::prefill::grouped_h64
