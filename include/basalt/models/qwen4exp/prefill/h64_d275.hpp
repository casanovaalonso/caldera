#pragma once

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/trellis_h64.hpp"

namespace basalt::prefill {

// The loader independently validates offsets, Q4 headers and every scale.
// Limit compact prompt expansion to the measured 128 / 96 / 32 policy,
// without assuming expert IDs are ordered by precision.
inline bool is_d275_layout(const kernels::cpu::ExpertLayout& layout) {
    using namespace kernels;
    constexpr int layers = 40, experts = 256;
    if (!layout.native || layout.version != 8 || layout.n_layers != layers ||
        layout.n_expert != experts || layout.fmt.size() != layers) return false;
    for (int l = 0; l < layers; ++l) {
        const auto& f = layout.fmt[l];
        auto complete = [l](const auto& rows) {
            return rows.size() == layers && rows[l].size() == experts;
        };
        if (f.n_embd != 2048 || f.n_ff != 512 || f.gu_type != kTrellisH64 ||
            f.up_type != kTrellisH64 || f.d_type != kTrellisH64 ||
            !complete(layout.expert_bytes) || !complete(layout.expert_off) ||
            !complete(layout.expert_gu_type) || !complete(layout.expert_up_type) ||
            !complete(layout.expert_d_type)) return false;
        int full = 0, down = 0;
        for (int e = 0; e < experts; ++e) {
            const unsigned bytes = h64_v8_blob_bytes(layout.gu_type(l, e), layout.d_type(l, e),
                                                     layout.up_type(l, e));
            if (!bytes || bytes != layout.blob_size(l, e)) return false;
            full += bytes == kH64FullQ4BlobBytes;
            down += bytes == kH64MixedBlobBytes;
        }
        if (full != 32 || down != 96) return false;
    }
    return true;
}

} // namespace basalt::prefill
