#pragma once
#include "wmma.cuh"

// Scratch contains the public SwiGLU rows, an optional up plane, and
// one reusable rotation plane. Index the latter by entry, never by a
// potentially sparse token ID. All routes to the first token share it.
__device__ __forceinline__ int owner(Plan p, int e) {
    const int first = p.start[0];
    return p.tok[e] == p.tok[first] ? first : e;
}

__device__ __forceinline__ float signed_value(float v, unsigned col) {
    const unsigned k = col + 1;
    return (((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31) ? -v : v;
}

// (W H^T) x = W (H^T x), including the signed, interleaved basis.
// Eight waves per CTA transform eight disjoint blocks of 64 channels.
template<unsigned width, bool combine>
__device__ inline void rotate_stage(Plan p, const float* src, const float* up,
                                    float* mid, float* rotated) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned b = blockIdx.x * 8 + threadIdx.x / 32;
    constexpr unsigned stride = width / 64;
    const unsigned c = lane * stride + b;
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        for (int e = p.start[g]; e < p.start[g+1]; ++e) {
            if constexpr (width == hidden) {
                if (owner(p, e) != e) continue;
            }
            const Index base = Index(width == hidden ? p.tok[e] : e) * width;
            float v[2];
            #pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned column = c + j * width / 2;
                float a = src[base + column];
                if constexpr (combine) {
                    a = (a / (1.f + expf(-a))) * up[base + column];
                    mid[base + column] = a;
                }
                v[j] = signed_value(a, column);
            }
            #pragma unroll
            for (unsigned bit = 1; bit < 32; bit *= 2) {
                #pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const float t = __shfl_xor(v[j], bit, 32);
                    v[j] = (lane & bit) ? t - v[j] : v[j] + t;
                }
            }
            float* dst = rotated + Index(e) * width + b * 64;
            dst[lane] = (v[0] + v[1]) * 0.125f;
            dst[lane + 32] = (v[0] - v[1]) * 0.125f;
        }
    }
}

template<unsigned width, bool combine>
__global__ void rotate_kernel(Plan p, const float* src, const float* up, float* mid, float* rotated) {
    rotate_stage<width, combine>(p, src, up, mid, rotated);
}

template<unsigned entries>
__device__ __forceinline__ void dot8(const unsigned char* block, unsigned word,
                                      const float4 (&lo)[entries], const float4 (&hi)[entries],
                                      float (&sum)[entries]) {
    const unsigned window = window26(block, word);
    const float scale = scale16(block);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const float weight = level(window >> (2*j)) * scale;
        #pragma unroll
        for (unsigned k = 0; k < entries; ++k) {
            const float x[8] = {lo[k].x, lo[k].y, lo[k].z, lo[k].w, hi[k].x, hi[k].y, hi[k].z, hi[k].w};
            sum[k] = fmaf(weight, x[j], sum[k]);
        }
    }
}

__device__ __forceinline__ float4 vector_load(const float* src) {
    float4 v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
}

// Q4 uses the original input and public SwiGLU plane, never the rotated plane.
template<bool gu, bool fused>
__device__ inline void q4_rows(Plan p, int64_t g, const unsigned char* matrix,
                               const float* src, float* dst, unsigned first, unsigned count) {
    constexpr unsigned width = gu ? hidden : ff;
    const unsigned lane = threadIdx.x & 31;
    for (unsigned r = first; r < first + count; ++r) {
        for (int e = p.start[g]; e < p.start[g+1]; ++e) {
            const float* x = src + Index(gu ? p.tok[e] : e) * width;
            float a = 0.f, b = 0.f;
            #pragma unroll 8
            for (unsigned j = 0; j < width / 64; ++j) {
                const unsigned i = j * 32 + lane;
                const Pair w = q4_pair<width>(matrix, r, i);
                a = fmaf(w.lo, x[2*i], a);
                a = fmaf(w.hi, x[2*i+1], a);
                if constexpr (gu && fused) {
                    const Pair u = q4_pair<width>(matrix + q4_bytes, r, i);
                    b = fmaf(u.lo, x[2*i], b);
                    b = fmaf(u.hi, x[2*i+1], b);
                }
            }
            #pragma unroll
            for (unsigned delta = 16; delta; delta /= 2) {
                a += __shfl_down(a, delta, 32);
                if constexpr (gu && fused) b += __shfl_down(b, delta, 32);
            }
            if (!lane) {
                if constexpr (gu && fused) a = (a / (1.f + expf(-a))) * b;
                dst[Index(gu ? e : p.dst[e]) * (gu ? ff : hidden) + r] = a;
            }
        }
    }
}

// One wave per row. Pair only entries in the same H64 expert. Each
// half of the CTA loads one activation tile, shared by all four waves.
// Keep the original accumulation and shuffle order for each token.
template<bool gu, bool fused, unsigned entries>
__device__ __forceinline__ void apply_rows(Plan p, const unsigned char* w, const float* rotated,
                                            float* mid, float* up, float* out, unsigned row,
                                            unsigned map, int e, float4 (&tiles)[2][128]) {
    constexpr unsigned width = gu ? hidden : ff;
    constexpr unsigned chunks = width / 256;
    const unsigned t = threadIdx.x, lane = t & 31;
    const int load_entry = e + (entries == 2 ? t / 64 : 0);
    const float* x = rotated + Index(gu ? owner(p, load_entry) : load_entry) * width + 4*(t & 63);
    if (t < 64*entries) tiles[0][t] = vector_load(x);
    float a[entries]{}, b[entries]{};
    #pragma unroll 1
    for (unsigned i = 0; i < chunks; ++i) {
        __syncthreads();
        float4 next{};
        if (i + 1 < chunks && t < 64*entries) next = vector_load(x + (i+1)*256);
        float4 lo[entries], hi[entries];
        #pragma unroll
        for (unsigned k = 0; k < entries; ++k) {
            lo[k] = tiles[i & 1][64*k + 2*lane];
            hi[k] = tiles[i & 1][64*k + 2*lane + 1];
        }
        const auto* block = w + (i*4 + lane/8)*18;
        dot8(block, lane & 7, lo, hi, a);
        if constexpr (gu && fused) dot8(block + matrix_bytes, lane & 7, lo, hi, b);
        if (i + 1 < chunks && t < 64*entries) tiles[(i+1) & 1][t] = next;
    }
    // The last read uses tile 1. The next group can overwrite tile 0.
    static_assert(chunks % 2 == 0);
    #pragma unroll
    for (unsigned k = 0; k < entries; ++k) {
        #pragma unroll
        for (unsigned delta = 16; delta; delta /= 2) {
            a[k] += __shfl_down(a[k], delta, 32);
            if constexpr (gu && fused) b[k] += __shfl_down(b[k], delta, 32);
        }
        if (!lane) {
            if constexpr (!gu) out[Index(p.dst[e+k])*hidden + row] = a[k];
            else if constexpr (fused) mid[Index(e+k)*ff + row] = (a[k] / (1.f + expf(-a[k]))) * b[k];
            else (map ? up : mid)[Index(e+k)*ff + row] = a[k];
        }
    }
}

template<bool gu, bool fused>
__device__ inline void rows_stage(Plan p, const float* rotated, float* mid, float* up, float* out) {
    constexpr unsigned width = gu ? hidden : ff;
    constexpr unsigned nrows = gu ? ff : hidden;
    const unsigned row = (blockIdx.x % (nrows / 4)) * 4 + threadIdx.x / 32;
    const unsigned map = gu ? blockIdx.x / (nrows / 4) : 2;
    __shared__ float4 tiles[2][128];
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        if (p.start[g] >= p.start[g+1]) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        const auto* base = gu ? blob : down_matrix(blob);
        if (q4_matrix(base, gu ? 'G' : 'D')) {
            if constexpr (gu)
                q4_rows<true, fused>(p, g, blob + map * q4_bytes, p.input, map ? up : mid, row, 1);
            else
                q4_rows<false, false>(p, g, base, mid, out, row, 1);
            continue;
        }
        const auto* w = blob + map * matrix_bytes + row * (width / 64) * 18;
        int e = p.start[g];
        const int end = p.start[g+1];
        for (; e < end - 1; e += 2)
            apply_rows<gu, fused, 2>(p, w, rotated, mid, up, out, row, map, e, tiles);
        if (e < end)
            apply_rows<gu, fused, 1>(p, w, rotated, mid, up, out, row, map, e, tiles);
    }
}

template<bool gu, bool fused>
__global__ void rows_kernel(Plan p, const float* rot, float* mid, float* up, float* out) {
    rows_stage<gu, fused>(p, rot, mid, up, out);
}

template<bool gu>
__device__ inline void matrix_stage(Plan p, const float* rot, float* dst, const float* mid) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const unsigned lane = threadIdx.x & 31;
    const unsigned first = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    constexpr unsigned width = gu ? hidden : ff;
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        if (p.start[g] >= p.start[g+1]) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        const auto* base = gu ? blob : down_matrix(blob);
        if (q4_matrix(base, gu ? 'G' : 'D')) {
            q4_rows<gu, gu>(p, g, base, gu ? p.input : mid, dst, first, 16);
            continue;
        }
        for (int e = p.start[g]; e < p.start[g+1]; ++e) {
            const float* x = rot + Index(gu ? owner(p, e) : e) * width;
            if constexpr (gu) {
                const float a = wmma_dot<hidden>(blob, x, first, lane);
                const float b = wmma_dot<hidden>(blob + matrix_bytes, x, first, lane);
                if (lane < 16) dst[Index(e)*ff + first + lane] = (a / (1.f + expf(-a))) * b;
            } else {
                const float a = wmma_dot<ff>(blob + 2*matrix_bytes, x, first, lane);
                if (lane < 16) dst[Index(p.dst[e])*hidden + first + lane] = a;
            }
        }
    }
#endif
}

template<bool gu>
__global__ void matrix_kernel(Plan p, const float* rot, float* dst, const float* mid) {
    matrix_stage<gu>(p, rot, dst, mid);
}

inline hipError_t launch_rotated(int variant, Plan p, const float* input, float* mid, float* out,
                                 unsigned cap, unsigned gy, hipStream_t stream) {
#ifdef BASALT_H64_DIAGNOSTICS
    if (variant == 3) {
        int device = 0;
        hipError_t status = hipGetDevice(&device);
        if (status != hipSuccess) return status;
        static thread_local int verified = -1;
        if (device != verified) {
            hipDeviceProp_t prop{};
            status = hipGetDeviceProperties(&prop, device);
            if (status != hipSuccess) return status;
            if (std::strncmp(prop.gcnArchName, "gfx1200", 7) && std::strncmp(prop.gcnArchName, "gfx1201", 7))
                return hipErrorNotSupported;
            verified = device;
        }
    }
#endif
    float* up = mid + Index(cap) * ff;
    float* rot = up + Index(cap) * ff;
    rotate_kernel<hidden, false><<<dim3(hidden/512, gy), 256, 0, stream>>>(p, input, nullptr, nullptr, rot);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (variant == 3)
        matrix_kernel<true><<<dim3(ff/64, gy), 128, 0, stream>>>(p, rot, mid, nullptr);
    else if (variant == 4)
        rows_kernel<true, true><<<dim3(ff/4, gy), 128, 0, stream>>>(p, rot, mid, up, out);
    else
        rows_kernel<true, false><<<dim3(2*ff/4, gy), 128, 0, stream>>>(p, rot, mid, up, out);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (variant == 2)
        rotate_kernel<ff, true><<<dim3(ff/512, gy), 256, 0, stream>>>(p, mid, up, mid, rot);
    else
        rotate_kernel<ff, false><<<dim3(ff/512, gy), 256, 0, stream>>>(p, mid, nullptr, mid, rot);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (variant == 3)
        matrix_kernel<false><<<dim3(hidden/64, gy), 128, 0, stream>>>(p, rot, out, mid);
    else
        rows_kernel<false, false><<<dim3(hidden/4, gy), 128, 0, stream>>>(p, rot, mid, up, out);
    return hipGetLastError();
}
