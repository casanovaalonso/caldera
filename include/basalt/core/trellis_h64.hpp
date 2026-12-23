#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include <algorithm>

namespace basalt::core {

// Check the section before resident or streamed expert addresses become visible.
// The bounded pass also catches bad scales in experts never selected by a smoke test.
inline bool validate_h64_experts(const FileRange& range, uint64_t expected, std::string& err) {
    if (!expected || expected % 18 || range.bytes != expected) {
        err = "circular H64: expert section size does not match the layout";
        return false;
    }
    constexpr uint64_t chunk = 18ull << 19;
    std::vector<uint8_t> data(static_cast<size_t>(std::min(chunk, expected)));
    for (uint64_t pos = 0; pos < expected;) {
        const uint64_t count = std::min(chunk, expected - pos);
        if (!read_range_at(range, pos, data.data(), count, err)) return false;
        for (size_t j = 0; j < count; j += 18) {
            const unsigned bits = data[j] | (unsigned(data[j+1]) << 8);
            if (!bits || bits > kernels::kTrellisH64MaxScale) {
                err = "circular H64: invalid or unsafe FP16 scale at byte " + std::to_string(pos+j);
                return false;
            }
        }
        pos += count;
    }
    return true;
}

} // namespace basalt::core
