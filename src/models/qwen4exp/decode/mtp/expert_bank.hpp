#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/mtp_u2.hpp"
#include <algorithm>
#include <cstdlib>
#include <vector>

namespace basalt::core::mtp_detail {

// The U2 and H64 banks have the same size, with different symbol order and scales.
struct DraftBank {
    FileRange file;
    unsigned stride = 0;
    bool u2 = false;
    bool resolve(const ModelGeometry& g, std::string& err) {
        using namespace kernels;
        const char* path = std::getenv("BASALT_QWEN4_MTP_BANK");
        const char* alternate = std::getenv("BASALT_QWEN4_MTP_U2_BANK");
        if (alternate && *alternate) {
#if defined(BASALT_BACKEND_HIP)
            if (path && *path) {
                err = "mtp: select only one of BASALT_QWEN4_MTP_BANK and BASALT_QWEN4_MTP_U2_BANK";
                return false;
            }
            path = alternate;
            u2 = true;
#else
            err = "mtp: U2 L15 requires HIP";
            return false;
#endif
        }
        if (!path || !*path) return true;
        if (g.n_expert != 256 || g.n_embd != 2048 || g.n_ff != 512 ||
            !native_expert_supported(kTrellisH64, kTrellisH64, 2048, 512, kTrellisH64)) {
            err = "mtp: external banks require Qwen4 35B and a reader built with the H64 table";
            return false;
        }
        file = FileRange(path);
        const uint64_t n = file.size();
        if (u2) {
            if (n != 256ull * mtp_u2::stride) {
                err = "mtp: missing or incorrectly sized BASALT_QWEN4_MTP_U2_BANK";
                return false;
            }
            stride = mtp_u2::stride;
        }
        else if (n == 256ull * 3 * kH64MatrixBytes) stride = 3 * kH64MatrixBytes;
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
            if (u2) {
                for (unsigned i = 0; i < 4; ++i) {
                    if (!mtp_u2::valid_scales(buf.data() + i * stride)) {
                        err = "mtp: invalid U2 L15 expert scales in BASALT_QWEN4_MTP_U2_BANK";
                        return false;
                    }
                }
                continue;
            }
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
