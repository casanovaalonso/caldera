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

template<bool cached, unsigned entries>
__device__ __forceinline__ void dot8(const unsigned char* block, unsigned word,
                                      const float4 (&lo)[entries], const float4 (&hi)[entries],
                                      float (&sum)[entries], const float* table) {
    const unsigned window = window26(block, word);
    const float scale = scale16(block);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const unsigned raw = window >> (2*j);
        const float weight = (cached ? table[raw & 4095u] : level(raw)) * scale;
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

// One wave computes a gate/up pair or two adjacent down rows. Read each
// activation vector once for both products. Keep dot and shuffle order per
// token, including the three-entry tail with a duplicated register row.
template<bool gu, bool fused, unsigned entries>
__device__ __forceinline__ void apply_rows(Plan p, const unsigned char* w, const float* rotated,
                                            float* mid, float* up, float* out, unsigned row,
                                            unsigned map, int e, const float* table, unsigned live = entries) {
    constexpr unsigned width = gu ? hidden : ff;
    constexpr unsigned second = gu ? matrix_bytes : (ff / 64) * 18;
    const unsigned lane = threadIdx.x & 31;
    const float* x[entries];
    #pragma unroll
    for (unsigned k = 0; k < entries; ++k) {
        const int r = e + (k == 3 && live == 3 ? 2 : k);
        x[k] = rotated + Index(gu ? owner(p, r) : r) * width + 8*lane;
    }
    float a[entries]{}, b[entries]{};
    #pragma unroll 1
    for (unsigned i = 0; i < width / 256; ++i) {
        float4 lo[entries], hi[entries];
        #pragma unroll
        for (unsigned k = 0; k < entries; ++k) {
            lo[k] = vector_load(x[k] + i*256);
            hi[k] = vector_load(x[k] + i*256 + 4);
        }
        const auto* block = w + (i*4 + lane/8)*18;
        dot8<gu>(block, lane & 7, lo, hi, a, table);
        if constexpr (!gu || fused) dot8<gu>(block + second, lane & 7, lo, hi, b, table);
    }
    #pragma unroll
    for (unsigned k = 0; k < entries; ++k) {
        #pragma unroll
        for (unsigned delta = 16; delta; delta /= 2) {
            a[k] += __shfl_down(a[k], delta, 32);
            if constexpr (!gu || fused) b[k] += __shfl_down(b[k], delta, 32);
        }
        if (!lane && k < live) {
            if constexpr (!gu) {
                float* dst = out + Index(p.dst[e+k])*hidden + row;
                dst[0] = a[k];
                dst[1] = b[k];
            } else if constexpr (fused) {
                mid[Index(e+k)*ff + row] = (a[k] / (1.f + expf(-a[k]))) * b[k];
            } else {
                (map ? up : mid)[Index(e+k)*ff + row] = a[k];
            }
        }
    }
}

constexpr unsigned row_threads = 128;
constexpr unsigned row_waves = row_threads / 32;
constexpr unsigned gu_tiles = 4;
constexpr unsigned gu_blocks = ff / (row_waves * gu_tiles);
constexpr unsigned down_blocks = hidden / (2 * row_waves);
static_assert(ff % (row_waves * gu_tiles) == 0 && hidden % (2 * row_waves) == 0);

template<bool gu, bool fused>
__device__ inline void rows_stage(Plan p, const float* rotated, float* mid, float* up, float* out) {
    constexpr unsigned width = gu ? hidden : ff;
    constexpr unsigned tiles = gu ? gu_tiles : 1;
    constexpr unsigned rows = gu ? 1 : 2;
    const unsigned lane_row = threadIdx.x / 32;
    if (blockIdx.y >= *p.count) return;

    // Amortize one 16 KiB LDS fill over 16 long gate/up rows. The
    // shorter down products access the original table directly.
    __shared__ float table[gu ? 4096 : 1];
    if constexpr (gu) {
        #pragma unroll
        for (unsigned i = 0; i < 4096; i += row_threads)
            table[i + threadIdx.x] = window_levels[i + threadIdx.x];
        __syncthreads();
    }
    // Variant 2 launches separate gate and up planes. In that case the
    // second half of the grid owns the up plane for all four tiles.
    const unsigned map = gu ? (fused ? 0 : blockIdx.x / gu_blocks) : 2;
    const unsigned first = gu ? blockIdx.x % gu_blocks : blockIdx.x;
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        const int begin = p.start[g], end = p.start[g+1];
        if (begin >= end) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        const auto* base = gu ? blob : down_matrix(blob);
        const bool q4 = q4_matrix(base, gu ? 'G' : 'D');
        #pragma unroll 1
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const unsigned row = ((first + tile*gu_blocks) * row_waves + lane_row) * rows;
            if (q4) {
                if constexpr (gu)
                    q4_rows<true, fused>(p, g, blob + map * q4_bytes, p.input, map ? up : mid, row, rows);
                else
                    q4_rows<false, false>(p, g, base, mid, out, row, rows);
                continue;
            }
            const auto* w = blob + map * matrix_bytes + row * (width / 64) * 18;
            int e = begin;
            while (end - e >= 3) {
                const unsigned live = end - e == 3 ? 3 : 4;
                apply_rows<gu, fused, 4>(p, w, rotated, mid, up, out, row, map, e, table, live);
                e += live;
            }
            if (end - e == 2)
                apply_rows<gu, fused, 2>(p, w, rotated, mid, up, out, row, map, e, table);
            else if (e < end)
                apply_rows<gu, fused, 1>(p, w, rotated, mid, up, out, row, map, e, table);
        }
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
    // Independent waves. Spread small expert groups over more CUs.
    const unsigned first = blockIdx.x * 16;
    constexpr unsigned width = gu ? hidden : ff;
    for (int64_t g = blockIdx.y; g < *p.count; g += gridDim.y) {
        if (p.start[g] >= p.start[g+1]) continue;
        const auto* blob = reinterpret_cast<const unsigned char*>(p.ptr[g]);
        const auto* base = gu ? blob : down_matrix(blob);
        if (q4_matrix(base, gu ? 'G' : 'D')) {
            q4_rows<gu, gu>(p, g, base, gu ? p.input : mid, dst, first, 16);
            continue;
        }
        int e = p.start[g];
        const int end = p.start[g+1];
        for (; end - e >= 4; e += 8) {
            const int r = e + int(lane & 7);
            const float* x = r < end ? rot + Index(gu ? owner(p, r) : r) * width : nullptr;
            const auto a = wmma_group_dot<width>(base, x, first, lane);
            H64Float8 b{};
            if constexpr (gu) b = wmma_group_dot<width>(base + matrix_bytes, x, first, lane);
            if (lane < 16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (e+j >= end) continue;
                    if constexpr (gu)
                        dst[Index(e+j)*ff + first + lane] = (a[j] / (1.f + expf(-a[j]))) * b[j];
                    else
                        dst[Index(p.dst[e+j])*hidden + first + lane] = a[j];
                }
            }
        }
        for (; e < end; ++e) {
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
        matrix_kernel<true><<<dim3(ff/16, gy), 32, 0, stream>>>(p, rot, mid, nullptr);
    else if (variant == 4)
        rows_kernel<true, true><<<dim3(gu_blocks, gy), row_threads, 0, stream>>>(p, rot, mid, up, out);
    else
        rows_kernel<true, false><<<dim3(2*gu_blocks, gy), row_threads, 0, stream>>>(p, rot, mid, up, out);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (variant == 2)
        rotate_kernel<ff, true><<<dim3(ff/512, gy), 256, 0, stream>>>(p, mid, up, mid, rot);
    else
        rotate_kernel<ff, false><<<dim3(ff/512, gy), 256, 0, stream>>>(p, mid, nullptr, mid, rot);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    if (variant == 3)
        matrix_kernel<false><<<dim3(hidden/16, gy), 32, 0, stream>>>(p, rot, out, mid);
    else
        rows_kernel<false, false><<<dim3(down_blocks, gy), row_threads, 0, stream>>>(p, rot, mid, up, out);
    return hipGetLastError();
}
