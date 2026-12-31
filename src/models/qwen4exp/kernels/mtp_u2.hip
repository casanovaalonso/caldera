// The file layout favors sequential encoding. A one-off, size-preserving
// transpose gives each lane four 16-bit streams, one per input column.
#include "basalt/gpu/runtime.hpp"
#include "basalt/models/qwen4exp/kernels/mtp_u2.hpp"
#include <cstdio>

namespace basalt::kernels::mtp_u2 {
namespace {

template<int K>
__global__ void pack_groups(uint8_t* bank) {
    constexpr unsigned pitch = K / 4;
    uint8_t* dst = bank + blockIdx.y * stride + (K == 512 ? gu_bytes : 0) + blockIdx.x * (8 * pitch);
    __shared__ uint8_t tile[8 * pitch];
    for (unsigned i = threadIdx.x; i < 8 * pitch; i += blockDim.x)
        tile[i] = dst[i];
    __syncthreads();
    for (unsigned i = threadIdx.x; i < pitch; i += blockDim.x) {
        unsigned v[4] = {};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            unsigned c = tile[r * pitch + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * 4 + ((c >> (j * 2)) & 3);
        }
        reinterpret_cast<ushort4*>(dst)[i] = make_ushort4(v[0], v[1], v[2], v[3]);
    }
}

// One wave per tile. H is symmetric, so (H w / 128) . x = w . (H x / 128).
template<bool swiglu>
__global__ void rotate(const float* in, float* out) {
    constexpr unsigned K = swiglu ? 512 : 2048;
    const unsigned i = blockIdx.x * 128 + threadIdx.x;
    const unsigned lane = threadIdx.x & 31;
    const float* src = in + blockIdx.y * (swiglu ? 1024 : 2048) + i * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = src[j];
        if constexpr (swiglu) a = (a / (1.0f + expf(-a))) * src[j + 512];
        v[j] = a;
    }
    const float ab = v[0] + v[1], ba = v[0] - v[1];
    const float cd = v[2] + v[3], dc = v[2] - v[3];
    v[0] = ab + cd; v[1] = ba + dc;
    v[2] = ab - cd; v[3] = ba - dc;
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor(v[j], bit, 32);
            v[j] = (lane & bit) ? other - v[j] : other + v[j];
        }
    }
    reinterpret_cast<float4*>(out + blockIdx.y * K)[i] =
        make_float4(v[0] / 128, v[1] / 128, v[2] / 128, v[3] / 128);
}

__device__ __forceinline__ float mad_value(unsigned stream, unsigned shift) {
    const unsigned state = (stream >> shift) & 32767u;
    const unsigned h = state * 0xB5297Bu + 0x2545F491u;
    return static_cast<float>(__dp4a(static_cast<int>(h & 0x3f3f3f3fu), 0x01010101, -126));
}

template<int K, int N, int waves>
__global__ void project(const uint8_t* bank, const int32_t* ids, int top, const float* x, float* out) {
    const unsigned entry = blockIdx.y;
    const unsigned group = blockIdx.x;
    const unsigned prev = (group & ~15u) | ((group + 15) & 15u); // wrap within 128 rows
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x >> 5;
    const uint8_t* matrix = bank + ids[entry] * stride + (K == 512 ? gu_bytes : 0);
    const auto* scales = reinterpret_cast<const float*>(matrix + N * K / 4);
    const auto* packed = reinterpret_cast<const ushort4*>(matrix);
    const auto* input = reinterpret_cast<const float4*>(x + (K == 512 ? entry : entry / top) * K);
    float acc[8] = {};
#pragma unroll
    for (unsigned b = wave; b < K / 128; b += waves) {
        const unsigned col = b * 32 + lane;
        const float4 v = input[col];
        const ushort4 a = packed[prev * (K / 4) + col];
        const ushort4 c = packed[group * (K / 4) + col];
        const unsigned x0 = (unsigned(a.x) << 16) | c.x, x1 = (unsigned(a.y) << 16) | c.y;
        const unsigned x2 = (unsigned(a.z) << 16) | c.z, x3 = (unsigned(a.w) << 16) | c.w;
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            const unsigned shift = 14 - 2 * r;
            const float dot = v.x * mad_value(x0, shift) + v.y * mad_value(x1, shift)
                            + v.z * mad_value(x2, shift) + v.w * mad_value(x3, shift);
            acc[r] += dot * scales[(group * 8 + r) * (K / 128) + b];
        }
    }
    __shared__ float partial[waves][8];
#pragma unroll
    for (unsigned r = 0; r < 8; ++r) {
#pragma unroll
        for (int d = 16; d; d /= 2) acc[r] += __shfl_down(acc[r], d, 32);
        if (!lane) partial[wave][r] = acc[r];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        float sum = 0;
#pragma unroll
        for (unsigned w = 0; w < waves; ++w) sum += partial[w][lane];
        out[entry * N + group * 8 + lane] = sum;
    }
}

} // namespace

bool pack(uint8_t* bank, int n_experts) {
    if (!bank || n_experts <= 0 || n_experts > 256) return false;
    const auto ok = [](hipError_t code, const char* stage) {
        if (code == hipSuccess) return true;
        std::fprintf(stderr, "U2 pack %s failed: %s (%d) %s\n", stage, hipGetErrorName(code),
                     int(code), hipGetErrorString(code));
        return false;
    };
    if (!ok(hipGetLastError(), "prior HIP operation")) return false;
    pack_groups<2048><<<dim3(1024 / 8, n_experts), 256>>>(bank);
    if (!ok(hipGetLastError(), "gate+up launch")) return false;
    pack_groups<512><<<dim3(2048 / 8, n_experts), 256>>>(bank);
    return ok(hipGetLastError(), "down launch") && ok(hipStreamSynchronize(nullptr), "synchronize");
}

void forward(const uint8_t* bank, const int32_t* ids, int tokens, int top,
             const float* x, void* workspace, float* out, void* stream) {
    const auto cs = static_cast<hipStream_t>(stream);
    const int entries = tokens * top;
    auto* rotated = static_cast<float*>(workspace);
    auto* gu = rotated + tokens * 2048;
    auto* hidden = gu + entries * 1024;
    rotate<false><<<dim3(4, tokens), 128, 0, cs>>>(x, rotated);
    project<2048, 1024, 8><<<dim3(128, entries), 256, 0, cs>>>(bank, ids, top, rotated, gu);
    rotate<true><<<dim3(1, entries), 128, 0, cs>>>(gu, hidden);
    project<512, 2048, 4><<<dim3(256, entries), 128, 0, cs>>>(bank, ids, top, hidden, out);
}

} // namespace basalt::kernels::mtp_u2
