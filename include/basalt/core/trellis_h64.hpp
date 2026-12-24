#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include <algorithm>

namespace basalt::core {

inline bool has_h64_experts(const kernels::cpu::ExpertLayout& layout) {
    return layout.native && std::any_of(layout.fmt.begin(), layout.fmt.end(),
        [](const auto& f) { return f.gu_type == kernels::kTrellisH64; });
}

// Check the section before resident or streamed expert addresses become visible.
// The bounded pass also catches bad scales in experts never selected by a smoke test.
inline bool validate_h64_experts(const FileRange& range, const kernels::cpu::ExpertLayout& layout, std::string& err) {
    if (!layout.total || range.bytes != layout.total || layout.version != 7 || !has_h64_experts(layout) ||
        layout.n_layers != int64_t(layout.fmt.size()) || layout.offset.size() != layout.fmt.size() ||
        layout.bytes.size() != layout.fmt.size() || layout.n_expert <= 0) {
        err = "circular H64: expert section size does not match the layout";
        return false;
    }
    constexpr uint64_t chunk = 18ull << 19;  // whole 18-byte H64 and 144-byte Q4_K blocks
    std::vector<uint8_t> data(static_cast<size_t>(std::min(chunk, layout.total)));
    auto fp16 = [&](size_t j) { return data[j] | (unsigned(data[j + 1]) << 8); };
    uint64_t pos = 0;
    for (int64_t l = 0; l < layout.n_layers; ++l) {
        const auto& f = layout.fmt[size_t(l)];
        const bool h64 = f.gu_type == kernels::kTrellisH64;
        const size_t block = h64 ? 18 : 144;
        if ((!h64 && f.gu_type != 12) || f.d_type != f.gu_type || f.up_type != f.gu_type ||
            layout.has_per_expert(l) || layout.layer_offset(l) != pos || !f.bytes || f.bytes % block ||
            layout.blob_bytes(l) != f.bytes || f.bytes > (layout.total - pos) / uint64_t(layout.n_expert)) {
            err = "circular H64: invalid layer range or format at layer " + std::to_string(l);
            return false;
        }
        const uint64_t end = pos + layout.layer_total_bytes(l);
        while (pos < end) {
            const uint64_t count = std::min(chunk, end - pos);
            if (!read_range_at(range, pos, data.data(), count, err)) return false;
            for (size_t j = 0; j < count; j += block) {
                const unsigned d = fp16(j);
                if (h64) {
                    if (d && d <= kernels::kTrellisH64MaxScale) continue;
                    err = "circular H64: invalid or unsafe FP16 scale at byte " + std::to_string(pos + j);
                } else {
                    // Q4_K = d * scale6 * code4 - dmin * min6. Accept either zero
                    // sign and bound each term by 65504 for FP16 dequantization.
                    const unsigned dmin = fp16(j + 2);
                    const bool safe_d = d <= 0x5455 || d == 0x8000;  // <= 65504 / (63 * 15)
                    if (safe_d && (dmin <= 0x640f || dmin == 0x8000)) continue;  // <= 65504 / 63
                    err = "Q4_K: invalid or unsafe FP16 scale at byte " + std::to_string(pos + j + (safe_d ? 2 : 0));
                }
                return false;
            }
            pos += count;
        }
    }
    if (pos != layout.total) {
        err = "circular H64: unclaimed bytes in expert section";
        return false;
    }
    return true;
}

} // namespace basalt::core
