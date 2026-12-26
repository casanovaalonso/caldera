// Grouped Nano H64 up -> capped ReLU² -> down. Four device stages rotate
// activations once, rather than inverse-transform every decoded weight row.
#include "nano.h"

#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <climits>

namespace trellis_h64 {
namespace nano_detail {

// Reuse the checked resident chronological-window table and packed-block
// accessors of the existing H64 reader. No table upload on the serving path.
#include "windows.cuh"

using Index = unsigned long long;
constexpr unsigned lanes = 32, waves = 4, threads = lanes * waves;

struct Plan {
    const Index* ptr;
    const int32_t* start;
    const int32_t* count;
    const int32_t* dst;
    const int32_t* tok;
    int capacity_groups;
    int capacity_entries;
};

__device__ __forceinline__ int group_count(Plan p) {
    return min(max(*p.count, 0), p.capacity_groups);
}

__device__ __forceinline__ bool entries(Plan p, int g, int& first, int& end) {
    first = p.start[g];
    end = p.start[g + 1];
    return first >= 0 && end > first && end <= p.capacity_entries && p.ptr[g] != 0;
}

__device__ __forceinline__ float signed_value(float value, unsigned column) {
    const unsigned k = column + 1;
    return (((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31) ? -value : value;
}

template<unsigned width, bool inplace>
__global__ void rotate(Plan p, const float* input, float* rotated) {
    constexpr unsigned stride = width / 64;
    const unsigned lane = threadIdx.x & 31;
    const unsigned b = blockIdx.x * waves + threadIdx.x / lanes;
    if (b >= stride) return; // Whole waves return; no block-wide barriers.
    for (int g = blockIdx.y; g < group_count(p); g += gridDim.y) {
        int first, end;
        if (!entries(p, g, first, end)) continue;
        for (int e = first; e < end; ++e) {
            if (p.tok[e] < 0 || p.dst[e] < 0 || p.dst[e] >= p.capacity_entries) continue;
            float lo, hi;
            if constexpr (inplace) {
                // Up wrote raw activations in [block,64] order. Each wave
                // reads and writes exactly its own 64 locations, so an
                // in-place FWHT cannot overwrite another wave's input.
                const float* src = rotated + Index(e) * width + b * 64;
                lo = src[lane];
                hi = src[lane + lanes];
            } else {
                const float* src = input + Index(p.tok[e]) * width;
                lo = src[lane * stride + b];
                hi = src[(lane + lanes) * stride + b];
            }
            lo = signed_value(lo, lane * stride + b);
            hi = signed_value(hi, (lane + lanes) * stride + b);
#pragma unroll
            for (unsigned bit = 1; bit < lanes; bit *= 2) {
                const float other_lo = __shfl_xor(lo, bit, lanes);
                const float other_hi = __shfl_xor(hi, bit, lanes);
                lo = (lane & bit) ? other_lo - lo : lo + other_lo;
                hi = (lane & bit) ? other_hi - hi : hi + other_hi;
            }
            float* dst = rotated + Index(e) * width + b * 64;
            dst[lane] = (lo + hi) * 0.125f;
            dst[lane + lanes] = (lo - hi) * 0.125f;
        }
    }
}

// A wave owns a weight row. A lane owns eight consecutive symbols in each
// 256-column chunk. Retain packed windows/scales across all entries of a group;
// each expert's packed rows are loaded once, independent of routed token count.
template<unsigned width>
struct PackedRow {
    static constexpr unsigned chunks = width / 256;
    unsigned windows[chunks];
    float scales[chunks];

    __device__ void load(const unsigned char* matrix, unsigned row) {
        const unsigned lane = threadIdx.x & 31;
#pragma unroll
        for (unsigned i = 0; i < chunks; ++i) {
            const unsigned b = 4 * i + lane / 8;
            const auto* block = matrix + (Index(row) * (width / 64) + b) * 18;
            windows[i] = window26(block, lane & 7);
            scales[i] = scale16(block);
        }
    }

    __device__ float dot(const float* rotated) const {
        const unsigned lane = threadIdx.x & 31;
        float sum = 0.f;
#pragma unroll
        for (unsigned i = 0; i < chunks; ++i) {
            const float* src = rotated + i * 256 + lane * 8;
            // Reversed chronological windows use the existing pinned LUT.
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                sum = fmaf(level(windows[i] >> (2 * j)) * scales[i], src[j], sum);
        }
#pragma unroll
        for (unsigned delta = 16; delta; delta /= 2)
            sum += __shfl_down(sum, delta, lanes);
        return sum;
    }
};

template<bool up>
__global__ void project(Plan p, const float* rotated, float* output) {
    constexpr unsigned width = up ? nano_width : nano_ff;
    constexpr unsigned rows = up ? nano_ff : nano_width;
    const unsigned row = blockIdx.x * waves + threadIdx.x / lanes;
    const unsigned lane = threadIdx.x & 31;
    if (row >= rows) return;
    for (int g = blockIdx.y; g < group_count(p); g += gridDim.y) {
        int first, end;
        if (!entries(p, g, first, end)) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        PackedRow<width> weights;
        weights.load(blob + (up ? 0 : nano_matrix_bytes), row);
        for (int e = first; e < end; ++e) {
            if (p.tok[e] < 0 || p.dst[e] < 0 || p.dst[e] >= p.capacity_entries) continue;
            const float value = weights.dot(rotated + Index(e) * width);
            if (!lane) {
                if constexpr (up) {
                    const float limited = 16.f * tanhf(value * 0.0625f);
                    // fmaxf alone would hide NaNs from poisoned packed scales.
                    const float positive = isnan(limited) ? limited : fmaxf(limited, 0.f);
                    const unsigned transposed = (row % (nano_ff / 64)) * 64 + row / (nano_ff / 64);
                    output[Index(e) * nano_ff + transposed] = positive * positive;
                } else {
                    output[Index(p.dst[e]) * nano_width + row] = value;
                }
            }
        }
    }
}

} // namespace nano_detail

hipError_t nano_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst,
                        const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* x, void* scratch, float* out, void* stream) {
    using namespace nano_detail;
    if (cap_entries < 0 || cap_groups < 0 || cap_groups > 512) return hipErrorInvalidValue;
    if (!cap_entries) return hipSuccess;
    if (!cap_groups || cap_entries > INT_MAX ||
        static_cast<uint64_t>(cap_entries) > SIZE_MAX / (sizeof(float) * nano_scratch_floats_per_entry) ||
        !grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x || !scratch || !out)
        return hipErrorInvalidValue;
    const auto st = static_cast<hipStream_t>(stream);
    hipError_t status = hipMemsetAsync(out, 0, size_t(cap_entries) * nano_width * sizeof(float), st);
    if (status != hipSuccess) return status;
    const Plan p{grp_ptr, grp_start, n_groups, ent_dst, ent_tok, int(cap_groups), int(cap_entries)};
    const unsigned gy = static_cast<unsigned>(cap_groups < cap_entries ? cap_groups : cap_entries);
    auto* mid = static_cast<float*>(scratch);
    float* rot_input = mid + size_t(cap_entries) * nano_ff;
    rotate<nano_width, false><<<dim3((nano_width / 64 + waves - 1) / waves, gy), threads, 0, st>>>(p, x, rot_input);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    project<true><<<dim3(nano_ff / waves, gy), threads, 0, st>>>(p, rot_input, mid);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    rotate<nano_ff, true><<<dim3(nano_ff / 64 / waves, gy), threads, 0, st>>>(p, nullptr, mid);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    project<false><<<dim3(nano_width / waves, gy), threads, 0, st>>>(p, mid, out);
    return hipGetLastError();
}

} // namespace trellis_h64
