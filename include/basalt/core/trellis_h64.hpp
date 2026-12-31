#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include <algorithm>
#include <cstring>

namespace basalt::core {

inline bool has_h64_experts(const kernels::cpu::ExpertLayout& layout) {
    return layout.native && std::any_of(layout.fmt.begin(), layout.fmt.end(),
        [](const auto& f) { return f.gu_type == kernels::kTrellisH64 || f.gu_type == kernels::kTrellisU2; });
}

// Validate a contiguous group of whole experts at a time. Each Q4 matrix header
// must match all 16 bytes, including the reserved bytes.
inline bool validate_h64_mixed_down(const FileRange& range, const kernels::cpu::ExpertLayout& layout,
                                    std::string& err) {
    constexpr int batch = 16;
    constexpr int count = 256;
    constexpr size_t matrix = kernels::kH64MatrixBytes;
    constexpr size_t q4_matrix = kernels::kH64Q4MatrixBytes;
    std::vector<uint8_t> data(batch * kernels::kH64FullQ4BlobBytes);
    uint64_t pos = 0;
    for (int64_t l = 0; l < layout.n_layers; ++l) {
        const auto& f = layout.fmt[size_t(l)];
        auto complete = [l](const auto& rows) {
            return size_t(l) < rows.size() && rows[size_t(l)].size() == count;
        };
        const auto slot = layout.blob_bytes(l);
        if (layout.n_expert != count || layout.layer_offset(l) != pos ||
            (slot != kernels::kH64MixedBlobBytes && slot != kernels::kH64FullQ4BlobBytes) ||
            f.gu_type != kernels::kTrellisH64 || f.up_type != f.gu_type || f.d_type != f.gu_type ||
            f.bytes != 3 * matrix || f.down_off != 2 * matrix || f.up_off != matrix ||
            !complete(layout.expert_bytes) || !complete(layout.expert_off) || !complete(layout.expert_gu_type) ||
            !complete(layout.expert_up_type) || !complete(layout.expert_d_type)) {
            err = "mixed H64: invalid layer " + std::to_string(l);
            return false;
        }
        bool has_full = false;
        for (int first = 0; first < count; first += batch) {
            const uint64_t start = pos;
            for (int e = first; e < first + batch; ++e) {
                const auto bytes = layout.blob_size(l, e);
                const auto expected = kernels::h64_v8_blob_bytes(layout.gu_type(l, e), layout.d_type(l, e),
                                                                 layout.up_type(l, e));
                has_full |= expected == kernels::kH64FullQ4BlobBytes;
                if (!expected || bytes != expected || bytes > slot || layout.blob_offset(l, e) != pos ||
                    bytes > layout.total - pos) {
                    err = "mixed H64: invalid expert at byte " + std::to_string(pos);
                    return false;
                }
                pos += bytes;
            }
            if (!read_range_at(range, start, data.data(), pos - start, err)) return false;
            for (int e = first; e < first + batch; ++e) {
                const uint64_t offset = layout.blob_offset(l, e);
                const auto* p = data.data() + (offset - start);
                auto scales = [&](size_t begin, size_t end, size_t stride, unsigned limit) {
                    for (size_t j = begin; j < end; j += stride) {
                        const unsigned d = p[j] | (unsigned(p[j + 1]) << 8);
                        if (!d || d > limit) {
                            err = "mixed H64: invalid or unsafe FP16 scale at byte " + std::to_string(offset + j);
                            return false;
                        }
                    }
                    return true;
                };
                auto q4 = [&](size_t begin, const unsigned char (&header)[16]) {
                    if (!std::equal(header, header + sizeof(header), p + begin)) {
                        err = "mixed H64: invalid Q4 header at byte " + std::to_string(offset + begin);
                        return false;
                    }
                    return scales(begin + sizeof(header), begin + q4_matrix, 34, kernels::kH64DownQ4MaxScale);
                };
                if (layout.gu_type(l, e) == kernels::kH64DownQ4) {
                    if (!q4(0, kernels::kH64GateQ4Header) || !q4(q4_matrix, kernels::kH64UpQ4Header) ||
                        !q4(2 * q4_matrix, kernels::kH64DownQ4Header)) return false;
                } else if (layout.d_type(l, e) == kernels::kH64DownQ4) {
                    if (!scales(0, 2 * matrix, 18, kernels::kTrellisH64MaxScale) ||
                        !q4(2 * matrix, kernels::kH64DownQ4Header)) return false;
                } else if (!scales(0, 3 * matrix, 18, kernels::kTrellisH64MaxScale)) return false;
            }
        }
        if (!has_full && slot == kernels::kH64FullQ4BlobBytes) {
            err = "mixed H64: full Q4 slot without a full Q4 expert";
            return false;
        }
    }
    if (pos == layout.total) return true;
    err = "mixed H64: unclaimed bytes in expert section";
    return false;
}

// Check the section before resident or streamed expert addresses become visible.
// The bounded pass also catches bad scales in experts never selected by a smoke test.
inline bool validate_h64_experts(const FileRange& range, const kernels::cpu::ExpertLayout& layout, std::string& err) {
    if (!layout.total || range.bytes != layout.total || (layout.version != 7 && layout.version != 8) ||
        !has_h64_experts(layout) ||
        layout.n_layers != int64_t(layout.fmt.size()) || layout.offset.size() != layout.fmt.size() ||
        layout.bytes.size() != layout.fmt.size() || layout.n_expert <= 0) {
        err = "circular H64: expert section size does not match the layout";
        return false;
    }
    if (layout.version == 8) return validate_h64_mixed_down(range, layout, err);
    if (layout.fmt.front().gu_type == kernels::kTrellisU2) {
        constexpr unsigned size = 884736, matrix = size/3;
        if (layout.n_layers != 40 || layout.n_expert != 256 || layout.total != uint64_t(size)*10240) {
            err = "U2: invalid bank size";
            return false;
        }
        std::vector<uint8_t> batch(size*16);
        for (int l=0; l<40; ++l) {
            auto& f = layout.fmt[l];
            if (f.gu_type != kernels::kTrellisU2 || f.d_type!=f.gu_type || f.up_type!=f.gu_type ||
                layout.has_per_expert(l) || layout.layer_offset(l)!=uint64_t(l)*256*size ||
                f.bytes!=size || layout.blob_bytes(l)!=size) {
                err = "U2: inconsistent bank layout";
                return false;
            }
            for (int t=0; t<256; t+=16) {
                if (!read_range_at(range, uint64_t(l*256+t)*size, batch.data(), batch.size(), err)) return false;
                for (unsigned m=0;m<48;m++) for (unsigned j=262144;j<matrix;j+=4) {
                    uint32_t bits;
                    std::memcpy(&bits, batch.data()+m*matrix+j, 4);
                    if (bits==0 || bits>0x44000000u) {
                        err = "U2: zero, negative, nonfinite or unsafe scale";
                        return false;
                    }
                }
            }
        }
        return true;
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
