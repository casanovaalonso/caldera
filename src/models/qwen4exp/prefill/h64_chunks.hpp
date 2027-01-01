#pragma once

#include <cstdint>

namespace basalt::prefill {

inline int64_t h64_chunk_length(int64_t len, bool split) {
    return split && len > 256 ? len / 256 * 256 : len;
}

// Route by expert and then by split-K size. The inverse map still indexes
// the original top-8 positions, so recombination sums in the original order.
// Each 256-token group stays together and in token order within its class.
inline void h64_route_rows(int length, const int32_t* ids, const int32_t* off, int32_t* slot, int32_t* src) {
    constexpr int experts = 256, top = 8, window = 256;
    int32_t cursor[4096 / window][experts]{};
    for (int i = 0; i < length * top; ++i) ++cursor[i / (top * window)][ids[i]];
    const int windows = (length + window - 1) / window;
    for (int e = 0; e < experts; ++e) {
        int size[3]{};
        const auto band = [](int n) { return (n > 32) + (n > 64); };
        for (int w = 0; w < windows; ++w) size[band(cursor[w][e])] += cursor[w][e];
        int next[3]{off[e], off[e] + size[0], off[e] + size[0] + size[1]};
        for (int w = 0; w < windows; ++w) {
            const int n = cursor[w][e];
            int& start = next[band(n)];
            cursor[w][e] = start;
            start += n;
        }
    }
    for (int i = 0; i < length * top; ++i) {
        const int row = cursor[i / (top * window)][ids[i]]++;
        slot[i] = row;
        src[row] = i / top;
    }
}

// Each window's rows remain contiguous within an expert. Merge adjacent
// groups only if their FP32 split reduction agrees.
template<class F>
inline bool h64_segments(const int32_t* tokens, int rows, bool split, bool gate_up, F consume) {
    const auto partition = [gate_up](int n) {
        return n <= 32 ? (gate_up ? 8 : 4) : (gate_up && n <= 64 ? 4 : 1);
    };
    if (!split || rows <= 32) return consume(0, rows, partition(rows));
    int start = 0, sk = 0;
    for (int i = 0; i < rows;) {
        int next = i + 1;
        while (next < rows && tokens[next] / 256 == tokens[i] / 256) ++next;
        const int group = partition(next - i);
        if (i && group != sk) {
            if (!consume(start, i - start, sk)) return false;
            start = i;
        }
        sk = group;
        i = next;
    }
    return consume(start, rows - start, sk);
}

}  // namespace basalt::prefill
