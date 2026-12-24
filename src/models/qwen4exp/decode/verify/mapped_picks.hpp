#pragma once
#include <cstdint>
#include <string>
#include <cmath>

namespace basalt::core::verify_detail {

// A successful stream sync alone cannot distinguish an unwritten mapped
// slot from a real token zero or the last window's token. Call before the
// existing publication fence, only for rows expected from the final stage.
inline void invalidate_picks(volatile int32_t* mapped_ids, int first, int count) {
    for (int i = first; i < count; ++i) mapped_ids[i] = -1;
}

inline bool read_picks(const volatile int32_t* mapped_ids, int first, int count,
                       int64_t vocab, int32_t* out, std::string& err) {
    for (int i = 0; i < count; ++i) {
        const int32_t id = mapped_ids[i];
        if (i >= first && (id < 0 || id >= vocab)) {
            err = "verify: missing or invalid mapped token at row " + std::to_string(i) +
                  " (id " + std::to_string(id) + "), discard window and restart engine";
            return false;
        }
        out[i] = id;
    }
    return true;
}

// Screened heads can deliberately suppress some rows with -infinity.
// Inspect the original scores: rebuilding the head can conceal the fault.
inline bool valid_greedy_zero(const float* scores, int64_t n, bool screened) {
    if (n <= 1 || !std::isfinite(scores[0])) return false;
    bool lower = false;
    for (int64_t i = 1; i < n; ++i) {
        const float s = scores[i];
        if (!std::isfinite(s) && !(screened && s == -INFINITY)) return false;
        if (s > scores[0]) return false;
        lower |= s < scores[0];
    }
    return lower;
}

}  // namespace basalt::core::verify_detail
