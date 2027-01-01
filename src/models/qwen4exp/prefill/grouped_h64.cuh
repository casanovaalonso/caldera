#pragma once

#include "grouped_h64.hpp"
#include "h64_chunks.hpp"
#include "h64_mixed.cuh"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>

namespace basalt::prefill::grouped_h64 {

template<bool GU>
struct Queue {
    h64_tile::Batch batch;
    int count = 0;
    int max_rows = 0;

    hipError_t flush(int sk, bool q4, hipStream_t stream) {
        if (!count) return hipSuccess;
        const int rows = max_rows, n = count;
        count = max_rows = 0;
        if constexpr (GU) {
            if (sk == 8) return q4 ? h64_tile::project_grouped<true, true, 8>(batch, n, rows, stream)
                                  : h64_tile::project_grouped<true, false, 8>(batch, n, rows, stream);
        }
        if (sk == 4) return q4 ? h64_tile::project_grouped<GU, true, 4>(batch, n, rows, stream)
                              : h64_tile::project_grouped<GU, false, 4>(batch, n, rows, stream);
        return q4 ? h64_tile::project_grouped<GU, true, 1>(batch, n, rows, stream)
                  : h64_tile::project_grouped<GU, false, 1>(batch, n, rows, stream);
    }
};

template<bool GU>
static hipError_t project_layer(const Resident* experts, int count, const int32_t* tokens, const uint16_t* x,
                                float* y, bool split, hipStream_t stream) {
    constexpr int K = GU ? 2048 : 512, N = GU ? 1024 : 2048;
    constexpr int variants = GU ? 3 : 2;
    constexpr int splits[] = {1, 4, 8};
    Queue<GU> queues[2][variants]{};
    // Long reads reuse each LDS tile across the whole expert. With
    // fewer rows keep parallel split-K for uniform H64 groups.
    const bool wide = experts[count - 1].offset + experts[count - 1].rows > 1024 * 8;
    Mixed mixed[2][256];
    int pending[2]{};
    for (int j = 0; j < count; ++j) {
        const auto& item = experts[j];
        const bool q4 = GU ? item.gate_q4 : item.down_q4;
        const auto bytes = item.gate_q4 ? kernels::kH64Q4MatrixBytes : kernels::kH64MatrixBytes;
        const auto* src = GU ? item.blob : item.blob + 2 * bytes;
        if (wide || q4 || (split && item.rows > 32)) {
            Mixed task{x + item.offset * K, src, y + item.offset * N, {}, 0};
            int prev = -1;
            const bool ordered = h64_segments(tokens + item.offset, item.rows, split, GU, [&](int, int rows, int sk) {
                const int band = sk == 1 ? 2 : GU && sk == 4 ? 1 : 0;
                if (band <= prev) return false;
                prev = band;
                task.rows[band] = (uint16_t) rows;
                task.tiles += (uint16_t) ((rows + 15) / 16);
                return true;
            });
            const int bands = (task.rows[0] != 0) + (task.rows[1] != 0) + (task.rows[2] != 0);
            if (ordered && (wide || q4 || bands > 1)) {
                mixed[q4][pending[q4]++] = task;
                continue;
            }
        }
        hipError_t status = hipSuccess;
        h64_segments(tokens + item.offset, item.rows, split, GU, [&](int first, int rows, int sk) {
            auto& q = queues[q4][sk / 4];
            const int start = item.offset + first;
            q.batch.items[q.count++] = {x + start * K, src, y + start * N, rows};
            q.max_rows = std::max(q.max_rows, rows);
            if (q.count == h64_tile::Batch::capacity) status = q.flush(sk, q4, stream);
            return status == hipSuccess;
        });
        if (status != hipSuccess) return status;
    }
    for (int q4 = 0; q4 < 2; ++q4)
        for (int v = 0; v < variants; ++v) {
            const auto status = queues[q4][v].flush(splits[v], q4 != 0, stream);
            if (status != hipSuccess) return status;
        }
    for (int q4 = 0; q4 < 2; ++q4) {
        auto* jobs = mixed[q4];
        std::sort(jobs, jobs + pending[q4], [](const auto& a, const auto& b) { return a.tiles > b.tiles; });
        for (int start = 0; start < pending[q4]; start += MixedBatch::capacity) {
            const int n = std::min(pending[q4] - start, MixedBatch::capacity);
            MixedBatch batch{};
            std::copy_n(jobs + start, n, batch.items);
            const auto status = q4 ? launch_mixed<GU, true>(batch, n, stream)
                                   : launch_mixed<GU, false>(batch, n, stream);
            if (status != hipSuccess) return status;
        }
    }
    return hipSuccess;
}

hipError_t layer(const Resident* experts, int count, const int32_t* tokens,
                 const uint16_t* x, float* gu, uint16_t* h, float* out, bool split, void* stream) {
    auto s = static_cast<hipStream_t>(stream);
    if (!experts || count < 1 || count > 256 || !tokens || !x || !gu || !h || !out) return hipErrorInvalidValue;
    int total = 0;
    for (int j = 0; j < count; ++j) {
        const auto& item = experts[j];
        if (!item.blob || item.offset != total || item.rows < 1 || item.rows > 4096) return hipErrorInvalidValue;
        total += item.rows;
    }
    auto status = project_layer<true>(experts, count, tokens, x, gu, split, s);
    if (status != hipSuccess) return status;
    swiglu_interleaved(gu, h, total, stream);
    return project_layer<false>(experts, count, tokens, h, out, split, s);
}

}  // namespace basalt::prefill::grouped_h64
