#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include <algorithm>
#include <cstdlib>
#include <vector>

namespace basalt::core::mtp_detail {

// A bank contains exactly 256 consecutive gate/up/down triples. The packed
// sizes are distinct. A 216 MiB Q2_0 bank is not a valid circular H64 bank.
struct DraftBank {
    FileRange file;
    unsigned stride = 0;
    bool resolve(const ModelGeometry& g, std::string& err) {
        using namespace kernels;
        const char* path = std::getenv("BASALT_QWEN4_MTP_BANK");
        if (!path || !*path) return true;
        if (g.n_expert != 256 || g.n_embd != 2048 || g.n_ff != 512 ||
            !native_expert_supported(kTrellisH64, kTrellisH64, 2048, 512, kTrellisH64)) {
            err = "mtp: external banks require Qwen4 35B and a reader built with the H64 table";
            return false;
        }
        file = FileRange(path);
        const uint64_t n = file.size();
        if (n == 256ull * 3 * kH64MatrixBytes) stride = 3 * kH64MatrixBytes;
        else if (n == 256ull * kH64FullQ4BlobBytes) stride = kH64FullQ4BlobBytes;
        else {
            err = "mtp: missing or incorrectly sized BASALT_QWEN4_MTP_BANK";
            return false;
        }
        return true;
    }

    bool validate(std::string& err) const {
        using namespace kernels;
        const bool q4 = stride == kH64FullQ4BlobBytes;
        const unsigned block = q4 ? 34 : 18;
        const unsigned limit = q4 ? kH64DownQ4MaxScale : kTrellisH64MaxScale;
        const unsigned char* headers[] = {kH64GateQ4Header, kH64UpQ4Header, kH64DownQ4Header};
        std::vector<uint8_t> buf(4 * stride);
        for (unsigned base = 0; base < 256; base += 4) {
            if (!read_range_at(file, uint64_t(base) * stride, buf.data(), buf.size(), err)) return false;
            for (unsigned i = 0; i < 12; ++i) {
                const auto* p = buf.data() + i * (stride / 3);
                if (q4 && !std::equal(headers[i % 3], headers[i % 3] + 16, p)) {
                    err = "mtp: invalid Q4 matrix header";
                    return false;
                }
                if (q4) p += 16;
                for (unsigned j = 0; j < 16384; ++j, p += block) {
                    const unsigned scale = p[0] | (unsigned(p[1]) << 8);
                    if (!scale || scale > limit) {
                        err = "mtp: invalid expert scale in BASALT_QWEN4_MTP_BANK";
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

inline auto draft_bank_layout() {
    using namespace kernels;
    return native_expert_layout(kTrellisH64, kTrellisH64, 2048, 512, 0.f, kTrellisH64);
}
}  // namespace basalt::core::mtp_detail
