#pragma once
#include <cstdint>
#include <cstring>

namespace basalt::kernels::mtp_u2 {

// Headerless little-endian bank. Each matrix is stored as row-major two-bit
// labels (LSB first), then one float per row and contiguous group of 128 K.
inline constexpr unsigned gu_bytes = 1024 * 2048 / 4 + 1024 * 16 * sizeof(float);
inline constexpr unsigned stride = gu_bytes + 2048 * 512 / 4 + 2048 * 4 * sizeof(float);
static_assert(stride == 884736);

inline bool valid_scales(const uint8_t* expert) {
    for (unsigned m = 0; m < 2; ++m) {
        const unsigned begin = m ? gu_bytes + 2048 * 512 / 4 : 1024 * 2048 / 4;
        const unsigned end = m ? stride : gu_bytes;
        for (unsigned i = begin; i < end; i += sizeof(float)) {
            uint32_t bits;
            std::memcpy(&bits, expert + i, sizeof(bits));
            if (!bits || bits >= 0x7f800000u) return false; // positive and finite
        }
    }
    return true;
}

constexpr uint64_t scratch(uint64_t tokens, uint64_t top) {
    return (tokens * 2048 + tokens * top * (1024 + 512)) * sizeof(float);
}

// Pack exactly once in device memory, after loading and before graph capture.
bool pack(uint8_t* bank, int n_experts);

// ids[t * top + i] selects the unweighted output at out[(t * top + i) * 2048].
void forward(const uint8_t* bank, const int32_t* ids, int tokens, int top,
             const float* x, void* workspace, float* out, void* stream);

} // namespace basalt::kernels::mtp_u2
