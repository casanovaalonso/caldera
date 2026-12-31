#include "circular.h"
#include "basalt/kernels/trellis_h64.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

namespace trellis_h64 {
#if defined(BASALT_TRELLIS_H64) && (BASALT_H64_DECODE || defined(BASALT_H64_DIAGNOSTICS))
namespace fast {
#include "windows.cuh"
}
#endif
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
struct Pair { float lo, hi; };

template<bool windows = false>
__device__ inline Pair decode_pair(const unsigned char* src, const float* levels, unsigned stride,
                                    unsigned b, unsigned* invalid) {
    const unsigned lane = threadIdx.x % lanes;
    const unsigned bits = src[0] | (unsigned(src[1]) << 8);
    if (!bits || bits >= 0x7c00u) {
        if (invalid && lane == 0) atomicExch(invalid, 1u);
        return {NAN, NAN};
    }
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    double lo, hi;
#if defined(BASALT_TRELLIS_H64) && (BASALT_H64_DECODE || defined(BASALT_H64_DIAGNOSTICS))
    if constexpr (windows) {
        lo = scale * fast::symbol(src, lane);
        hi = scale * fast::symbol(src, lane + lanes);
    } else
#endif
    {
        lo = coefficient(src + 2, levels, scale, lane);
        hi = coefficient(src + 2, levels, scale, lane + lanes);
    }
    #pragma unroll
    for (unsigned bit = 1; bit < lanes; bit *= 2) {
        const double peer_lo = __shfl_xor(lo, bit, lanes);
        const double peer_hi = __shfl_xor(hi, bit, lanes);
        lo = (lane & bit) ? peer_lo - lo : lo + peer_lo;
        hi = (lane & bit) ? peer_hi - hi : hi + peer_hi;
    }
    return {unrotate(lo + hi, lane * stride + b), unrotate(lo - hi, (lane + lanes) * stride + b)};
}

// Only thread 0 consumes the result. All threads enter both barriers.
__device__ inline float reduce_row(double dot) {
    __shared__ double partials[groups];
    #pragma unroll
    for (unsigned delta = lanes / 2; delta; delta /= 2)
        dot += __shfl_down(dot, delta, lanes);
    if (threadIdx.x % lanes == 0) partials[threadIdx.x / lanes] = dot;
    __syncthreads();
    double sum = 0;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (unsigned g = 0; g < groups; ++g) sum += partials[g];
    }
    __syncthreads(); // Keep the next row from overwriting partials.
    return static_cast<float>(sum);
}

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
            const Pair w = decode_pair(src, levels, stride, b, invalid);
            const unsigned col0 = lane * stride + b;
            const unsigned col1 = col0 + lanes * stride;
            if constexpr (project) {
                dot += static_cast<double>(w.lo) * x[col0];
                dot += static_cast<double>(w.hi) * x[col1];
            } else {
                output[row * width + col0] = w.lo;
                output[row * width + col1] = w.hi;
            }
        }
        if constexpr (project) {
            const float value = reduce_row(dot);
            if (threadIdx.x == 0) output[row] = value;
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

#ifdef BASALT_TRELLIS_H64
namespace {
constexpr unsigned hidden = 2048, ff = 512;
constexpr unsigned matrix_bytes = hidden * ff / 64 * 18;
__device__ __constant__ float native_levels[4096] = {
#include <trellis_h64_levels.inc>
};

// Decode one expert row per block. Keep each lane's pairs in registers
// while the block processes every token routed to the expert.
template<unsigned width, bool windows = false>
struct Row {
    static constexpr unsigned stride = width / 64, pairs = stride / groups;
    static_assert(width % (64 * groups) == 0);
    Pair weights[pairs];

    __device__ void load(const unsigned char* matrix, unsigned row) {
        #pragma unroll
        for (unsigned i = 0; i < pairs; ++i) {
            const unsigned b = threadIdx.x / lanes + i * groups;
            weights[i] = decode_pair<windows>(matrix + (row * stride + b) * 18, native_levels, stride, b, nullptr);
        }
    }

    __device__ unsigned column(unsigned i) const {
        return (threadIdx.x % lanes) * stride + threadIdx.x / lanes + i * groups;
    }

    __device__ float dot(const float* x) const {
        double sum = 0;
        #pragma unroll
        for (unsigned i = 0; i < pairs; ++i) {
            const unsigned c = column(i);
            sum += static_cast<double>(weights[i].lo) * x[c];
            sum += static_cast<double>(weights[i].hi) * x[c + width / 2];
        }
        return reduce_row(sum);
    }

    __device__ void store(uint16_t* dst) const {
        #pragma unroll
        for (unsigned i = 0; i < pairs; ++i) {
            const unsigned c = column(i);
            dst[c] = __half_as_ushort(__float2half_rn(weights[i].lo));
            dst[c + width / 2] = __half_as_ushort(__float2half_rn(weights[i].hi));
        }
    }
};

// The loader validates the complete header and physical extent per expert.
// Check the tag as well so a poisoned H64 scale alone cannot select Q4.
constexpr unsigned q4_bytes = basalt::kernels::kH64Q4MatrixBytes;
__device__ inline bool q4_matrix(const unsigned char* d, char tag) {
    return !(d[0] | d[1]) && d[2] == 'H' && d[3] == '6' && d[4] == '4' &&
           d[5] == 'Q' && d[6] == '4' && d[7] == tag;
}

__device__ inline const unsigned char* down_matrix(const unsigned char* blob) {
    return blob + 2 * (q4_matrix(blob, 'G') ? q4_bytes : matrix_bytes);
}

template<unsigned width>
__device__ inline Pair q4_pair(const unsigned char* d, unsigned row, unsigned pair) {
    const auto* block = d + 16 + (row * (width / 64) + pair / 32) * 34;
    const unsigned short bits = block[0] | (unsigned(block[1]) << 8);
    const float scale = __half2float(__ushort_as_half(bits));
    const int codes = block[2 + pair % 32];
    return {scale * ((codes & 15) - 8), scale * ((codes >> 4) - 8)};
}

__device__ inline float q4_gu_dot(const unsigned char* matrix, unsigned row, const float* token) {
    double sum = 0;
    #pragma unroll
    for (unsigned offset = 0; offset < hidden / 2; offset += groups * lanes) {
        const unsigned i = offset + threadIdx.x;
        const Pair w = q4_pair<hidden>(matrix, row, i);
        sum += double(w.lo) * token[2*i];
        sum += double(w.hi) * token[2*i+1];
    }
    return reduce_row(sum);
}

struct Plan {
    const Index* ptr;
    const int32_t* start;
    const int32_t* count;
    const int32_t* dst;
    const int32_t* tok;
    const float* input;
};

template<bool gu, bool windows>
__device__ inline void grouped_stage(Plan p, const float* x, float* y) {
    const unsigned r = blockIdx.x;
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        const int first = p.start[g], end = p.start[g + 1];
        if (first >= end) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        if constexpr (gu) {
            if (q4_matrix(blob, 'G')) {
                for (int e = first; e < end; ++e) {
                    const float* token = x + Index(p.tok[e]) * hidden;
                    const float a = q4_gu_dot(blob, r, token);
                    const float b = q4_gu_dot(blob + q4_bytes, r, token);
                    if (threadIdx.x == 0) y[Index(e) * ff + r] = (a / (1.f + expf(-a))) * b;
                }
                continue;
            }
            Row<hidden, windows> gate, up;
            gate.load(blob, r);
            up.load(blob + matrix_bytes, r);
            for (int e = first; e < end; ++e) {
                const float* token = x + Index(p.tok[e]) * hidden;
                const float a = gate.dot(token);
                const float b = up.dot(token);
                if (threadIdx.x == 0) y[Index(e) * ff + r] = (a / (1.f + expf(-a))) * b;
            }
        } else {
            const auto* d = down_matrix(blob);
            if (q4_matrix(d, 'D')) {
                const Pair w = q4_pair<ff>(d, r, threadIdx.x);
                for (int e = first; e < end; ++e) {
                    const float* a = x + Index(e) * ff + 2 * threadIdx.x;
                    const float value = reduce_row(double(w.lo) * a[0] + double(w.hi) * a[1]);
                    if (threadIdx.x == 0) y[Index(p.dst[e]) * hidden + r] = value;
                }
                continue;
            }
            Row<ff, windows> down;
            down.load(d, r);
            for (int e = first; e < end; ++e) {
                const float value = down.dot(x + Index(e) * ff);
                if (threadIdx.x == 0) y[Index(p.dst[e]) * hidden + r] = value;
            }
        }
    }
}

template<bool gu, bool windows>
__global__ void grouped_kernel(Plan plan, const float* x, float* y) {
    grouped_stage<gu, windows>(plan, x, y);
}

#if defined(BASALT_H64_PREFILL_EXACT)
#if BASALT_H64_DECODE != 4 || defined(__FAST_MATH__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1201__))
#error "Exact H64 prefill requires gfx1201 mode 4 and strict floating-point operations"
#endif

template<unsigned width>
__device__ __forceinline__ void expand_exact(const unsigned char* matrix, unsigned src_row,
                                              uint16_t* dst, unsigned r) {
    // Split a normalized, rounded product into multiples of 2^-16 and
    // a residual on the 2^-35 grid. Both parts sum exactly for the pinned
    // H64 table. Keep this local to FP16 expansion, not target decode.
    Row<width, true> row;
    constexpr unsigned pitch = width / 64;
    const unsigned lane = threadIdx.x % lanes;
    #pragma unroll
    for (unsigned i = 0; i < row.pairs; ++i) {
        const unsigned b = threadIdx.x / lanes + i * groups;
        const auto* src = matrix + (src_row * pitch + b) * 18;
        const float sc = fast::scale16(src);
        const unsigned bits = __float_as_uint(sc);
        const float mantissa = __uint_as_float((bits & 0x7fffffu) | 0x3f800000u);
        const float factor = __uint_as_float((bits & 0x7f800000u) - (3u << 23));
        const float a = mantissa * fast::symbol(src, lane);
        const float z = mantissa * fast::symbol(src, lane + lanes);
        float h = (a + 192.f) - 192.f, l = a - h;
        float g = (z + 192.f) - 192.f, m = z - g;
        #pragma unroll
        for (unsigned bit = 1; bit < lanes; bit *= 2) {
            const float hp = __shfl_xor(h, bit, lanes);
            const float lp = __shfl_xor(l, bit, lanes);
            const float gp = __shfl_xor(g, bit, lanes);
            const float mp = __shfl_xor(m, bit, lanes);
            h = (lane & bit) ? hp - h : h + hp;
            l = (lane & bit) ? lp - l : l + lp;
            g = (lane & bit) ? gp - g : g + gp;
            m = (lane & bit) ? mp - m : m + mp;
        }
        const float p = (h + g) + (l + m), q = (h - g) + (l - m);
        const unsigned x = lane * pitch + b + 1, y = x + width / 2;
        const unsigned sx = (x * 2654435761u) ^ (x * x * 2246822519u);
        const unsigned sy = (y * 2654435761u) ^ (y * y * 2246822519u);
        row.weights[i] = {p * ((sx >> 31) ? -factor : factor), q * ((sy >> 31) ? -factor : factor)};
        if (!(sc > 0)) row.weights[i] = {NAN, NAN};
    }
    row.store(dst + r * width);
}
#endif

template<bool gu, bool exact = false>
__global__ void dequant_kernel(const unsigned char* first, const unsigned char* up, uint16_t* dst) {
    constexpr unsigned width = gu ? hidden : ff;
    const unsigned r = blockIdx.x;
    const auto* matrix = gu && (r & 1) ? up : first;
    const unsigned src_row = gu ? r / 2 : r;
    if (q4_matrix(matrix, gu ? ((r & 1) ? 'U' : 'G') : 'D')) {
        #pragma unroll
        for (unsigned offset = 0; offset < width / 2; offset += groups * lanes) {
            const unsigned i = offset + threadIdx.x;
            const Pair w = q4_pair<width>(matrix, src_row, i);
            const unsigned col = r * width + 2 * i;
            dst[col] = __half_as_ushort(__float2half_rn(w.lo));
            dst[col + 1] = __half_as_ushort(__float2half_rn(w.hi));
        }
        return;
    }
#ifdef BASALT_H64_PREFILL_EXACT
    if constexpr (exact) {
        expand_exact<width>(matrix, src_row, dst, r);
        return;
    }
#endif
    Row<width> row;
    row.load(matrix, src_row);
    row.store(dst + r * width);
}
} // namespace

#include "u2.cuh"
#if BASALT_H64_DECODE >= 2 || defined(BASALT_H64_DIAGNOSTICS)
namespace fast {
#include "rotated.cuh"
}
#endif

static hipError_t dispatch(int variant, const basalt::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x,
                          void* scratch, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return hipSuccess;
    if ((L.gu_type != basalt::kernels::kTrellisH64 && L.gu_type != basalt::kernels::kTrellisU2) ||
        L.up_type != L.gu_type || L.d_type != L.gu_type ||
        L.n_embd != hidden || L.n_ff != ff ||
        L.gu_row != hidden / 64 * 18 || L.up_row != L.gu_row || L.d_row != ff / 64 * 18 ||
        L.up_off != matrix_bytes || L.down_off != 2 * matrix_bytes || L.bytes != 3 * matrix_bytes ||
        L.gelu || L.swiglu_limit || L.gate_softcap || L.up_softcap || L.relu2_cap ||
        !grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x || !scratch || !out)
        return hipErrorInvalidValue;
    if (grid_groups <= 0 || grid_groups > cap_groups) grid_groups = cap_groups;
    const unsigned gy = grid_groups > 65535 ? 65535u : static_cast<unsigned>(grid_groups);
    auto* h = static_cast<float*>(scratch);
    auto s = static_cast<hipStream_t>(stream);
    const auto* input = static_cast<const float*>(x);
    const Plan p{grp_ptr, grp_start, n_groups, ent_dst, ent_tok, input};
    if (L.gu_type == basalt::kernels::kTrellisU2) {
#if BASALT_H64_DECODE >= 2
        if (cap_entries > 0x7fffffff) return hipErrorInvalidValue;
        return u2::run(p,input,h,out,unsigned(cap_entries),gy,s);
#else
        return hipErrorNotSupported;
#endif
    }
    if (variant < 2) {
        if (variant == 0) {
            grouped_kernel<true, false><<<dim3(ff, gy), groups * lanes, 0, s>>>(p, input, h);
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) return status;
            grouped_kernel<false, false><<<dim3(hidden, gy), groups * lanes, 0, s>>>(p, h, out);
        }
#if BASALT_H64_DECODE || defined(BASALT_H64_DIAGNOSTICS)
        else {
            grouped_kernel<true, true><<<dim3(ff, gy), groups * lanes, 0, s>>>(p, input, h);
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) return status;
            grouped_kernel<false, true><<<dim3(hidden, gy), groups * lanes, 0, s>>>(p, h, out);
        }
#endif
        return hipGetLastError();
    }
#if BASALT_H64_DECODE >= 2 || defined(BASALT_H64_DIAGNOSTICS)
    if (cap_entries > 0x7fffffff) return hipErrorInvalidValue;
    return fast::launch_rotated(variant, p, input, h, out, static_cast<unsigned>(cap_entries), gy, s);
#else
    return hipErrorInvalidValue;
#endif
}

hipError_t expert_grouped(const basalt::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x,
                          void* scratch, float* out, void* stream, int64_t grid_groups) {
    return dispatch(BASALT_H64_DECODE, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                    cap_groups, cap_entries, x, scratch, out, stream, grid_groups);
}

#ifdef BASALT_H64_DIAGNOSTICS
hipError_t expert_grouped_variant(int variant, const basalt::kernels::NativeExpertLayout& L,
                          const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                          int64_t cap_groups, int64_t cap_entries, const void* x, void* scratch,
                          float* out, void* stream, int64_t grid_groups) {
    if (variant < 0 || variant > 4) return hipErrorInvalidValue;
    return dispatch(variant, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                    cap_groups, cap_entries, x, scratch, out, stream, grid_groups);
}
#endif

hipError_t dequant_gu_f16(const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                          uint16_t* dst, void* stream, bool exact) {
    if (!gate || !up || !dst || n_ff != ff || n_embd != hidden) return hipErrorInvalidValue;
    if (exact) {
#ifdef BASALT_H64_PREFILL_EXACT
        dequant_kernel<true, true><<<2 * ff, groups * lanes, 0, static_cast<hipStream_t>(stream)>>>(
            static_cast<const unsigned char*>(gate), static_cast<const unsigned char*>(up), dst);
        return hipGetLastError();
#else
        return hipErrorInvalidValue;
#endif
    }
    dequant_kernel<true><<<2 * ff, groups * lanes, 0, static_cast<hipStream_t>(stream)>>>(
        static_cast<const unsigned char*>(gate), static_cast<const unsigned char*>(up), dst);
    return hipGetLastError();
}

hipError_t dequant_down_f16(const void* down, int64_t n, uint16_t* dst, void* stream, bool exact) {
    if (!down || !dst || n != hidden * ff) return hipErrorInvalidValue;
    if (exact) {
#ifdef BASALT_H64_PREFILL_EXACT
        dequant_kernel<false, true><<<hidden, groups * lanes, 0, static_cast<hipStream_t>(stream)>>>(
            static_cast<const unsigned char*>(down), nullptr, dst);
        return hipGetLastError();
#else
        return hipErrorInvalidValue;
#endif
    }
    dequant_kernel<false><<<hidden, groups * lanes, 0, static_cast<hipStream_t>(stream)>>>(
        static_cast<const unsigned char*>(down), nullptr, dst);
    return hipGetLastError();
}
#endif

} // namespace trellis_h64
