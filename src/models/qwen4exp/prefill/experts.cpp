#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#if defined(BASALT_H64_PREFILL_EXACT) || defined(BASALT_H64_PREFILL_D275)
#include "basalt/kernels/trellis_h64.hpp"
#include "grouped_h64.hpp"
#endif
#include "basalt/core/peer_experts.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::execute() {
    if (fused_l) {
        if (!fused()) return false;
    } else if (fp4_fused_l) {
        if (!fp4_fused()) return false;
    } else if (mx8_flat_l) {
        if (!mx8_flat()) return false;
    } else {
        Group group(*this);
        if (!group.execute()) {
            if (cpu_fut.valid()) (void) cpu_fut.get();
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            return false;
        }
    }
    return finish();
}

bool Prefill::Run::Chunk::Experts::Group::execute() {
    if (!group()) return false;
    if (!cpu_start()) return false;
    prepare_products();
    if (!peer_experts()) return false;
    if (!start_staging()) return false;
    return walk();
}

#if defined(BASALT_H64_PREFILL_EXACT) || defined(BASALT_H64_PREFILL_D275)
// Consume consecutive local experts in one pass. A streamed blob must wait
// for its copy in walk(), and stays live through the last down projection.
bool Prefill::Run::Chunk::Experts::Group::compute_h64(size_t j, const uint8_t* blob, int slot) {
    if (j < h64_until) return true;
    static_assert(GEMM_WS >= 32 * 1024 * 8 * sizeof(float));
    grouped_h64::Resident items[256];
    const int first = m.off[order[j]];
    int rows = 0;
    h64_until = j;
    while (h64_until < order.size() && h64_until - j < 256) {
        const auto e = order[h64_until];
        if (h64_until != j) {
            if (slot >= 0 || !m.cache || !m.host_res || m.off[e] != first + rows ||
                m.host_res[(size_t) l * m.g->n_expert + e] < 0) break;
            blob = resident_blob(h64_until);
        }
        items[h64_until - j] = {blob, rows, m.cnt[e], lay.gu_type(l, e) == kernels::kH64DownQ4,
                                lay.d_type(l, e) == kernels::kH64DownQ4};
        rows += m.cnt[e];
        ++h64_until;
    }
    const auto status = grouped_h64::layer(items, (int) (h64_until - j), src_h + first,
                                           m.Xs + first * N, m.GU + first * 2 * FF, m.Hh + first * FF,
                                           m.Dm + first * N, run.split_prompt && T > 256, m.cs);
    if (status != hipSuccess) {
        err = std::string("prefill: direct H64 experts: ") + hipGetErrorString(status);
        return false;
    }
    if (slot >= 0) {
        cudaEventRecord(m.used[slot], m.cs);
        m.used_of[slot] = slot;
    }
    return true;
}
#endif

// one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
// expert) is released once the blob is read
bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot) {
    core::progress_beat();   // a layer is its experts: one landing is progress, so a drive-bound layer is not a stall
    if (blob_dev == nullptr && slot < 0) {   // a resolved expert with no place: the streamed walk refuses with these words
        err = "prefill: an expert is neither resident, streamed nor on the peer";
        return false;
    }
    if (mx8_l) return compute_mx8(j, blob_dev, slot);
    if (fp4_l) return compute_fp4(j, blob_dev, slot);
    if (use_mmq) return compute_mmq(j, blob_dev, slot);
#if defined(BASALT_H64_PREFILL_EXACT) || defined(BASALT_H64_PREFILL_D275)
    if (m.h64_exact && !m.dq_slots) return compute_h64(j, blob_dev, slot);
#endif
    return compute_fp16(j, blob_dev, slot);
}

}  // namespace basalt::prefill
