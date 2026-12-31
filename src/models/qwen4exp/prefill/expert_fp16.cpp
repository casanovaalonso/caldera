#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#ifdef BASALT_TRELLIS_H64
#include "basalt/kernels/trellis_h64.hpp"
#include "circular.h"
#endif
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cstring>

namespace basalt::prefill {

namespace {
bool prefill_is_gfx12() {
#if defined(__HIPCC__) || defined(BASALT_BACKEND_HIP)
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void) hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess)
            cached = (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) ? 1 : 0;
        else
            cached = 0;
    }
    return cached == 1;
#else
    return false;
#endif
}
}  // namespace
using namespace detail;

// The blob of the expert order[j] holds where the dequantizer can read it, or null when it must be streamed
const uint8_t* Prefill::Run::Chunk::Experts::Group::resident_blob(size_t j) {
    const int32_t e = order[j];
    const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
    return rs >= 0 && m.cache ? m.cache->device_slot(rs) : (m.ring_peer ? m.ring_peer->slot_ptr(l, e) : nullptr);
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int dq_slots = m.dq_slots;
    const int dq_batch = m.dq_batch;
    const int q = (int) (j % dq_slots);
    if (m.dq_of[q] == -(int) j - 2) return true;   // already computed by a grouped batch
    int grouped_run = 0;
    bool use_fp8 = false;
    const size_t gu_sc_off = (((size_t) (2 * FF) * (size_t) N) + 15u) & ~size_t(15u);
    const size_t dn_sc_off = (((size_t) N * (size_t) FF) + 15u) & ~size_t(15u);
    if (m.dq_of[q] != (int) j) {
        // The ring buffer holds another expert: dequantize this one, and the resident experts after it whose ring
        // buffers are free, in one launch per matrix kind.  One expert's gate and up are 200 tiles, about one per SM,
        // so a launch covering four experts keeps the machine busy instead of running a wave and a tail.
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e);
            if (basalt::kernels::cpu::exl3_supported(gt) || basalt::kernels::cpu::stq_pair_supported(gt)) {
                // EXL3 / STQ-PAIR1: both transforms and the scale vectors go into the weights, so the inputs stay
                // as they are. The trellis is dequantized on its own stream, so the GEMMs of the batch before still
                // reading their half of the ring run beside it instead of ahead of it.
                const auto L = basalt::kernels::exl3_expert_layout(gt, dt, f.n_embd, f.n_ff);
                if (!m.dq_live) {
                    if (cudaStreamCreateWithFlags(&m.dq_s, cudaStreamNonBlocking) != cudaSuccess) return false;
                    for (int i = 0; i < dq_slots; ++i)
                        if (cudaEventCreateWithFlags(&m.dq_done[i], cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&m.dq_free[i], cudaEventDisableTiming) != cudaSuccess)
                            return false;
                    m.dq_live = true;
                }
                const void* bd[kMaxDqBatch] = {blob_dev};
                int run = 1;
                while (run < dq_batch && j + (size_t) run < order.size() && stage_of[j + run] < 0) {
                    const int32_t ne = order[j + (size_t) run];
                    if (lay.gu_type(l, ne) != gt || lay.d_type(l, ne) != dt) break;
                    const uint8_t* nb = resident_blob(j + (size_t) run);
                    if (nb == nullptr) break;
                    bd[run++] = nb;
                }
                use_fp8 = prefill_is_gfx12() && (f.n_embd % 128) == 0 && (f.n_ff % 128) == 0;
                uint16_t* gu[kMaxDqBatch];
                uint16_t* dn[kMaxDqBatch];
                uint8_t* gu8[kMaxDqBatch];
                uint8_t* dn8[kMaxDqBatch];
                float* gus[kMaxDqBatch];
                float* dns[kMaxDqBatch];
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % dq_slots);
                    gu[i] = m.dq_gu[qi];
                    dn[i] = m.dq_d[qi];
                    gu8[i] = reinterpret_cast<uint8_t*>(m.dq_gu[qi]);
                    dn8[i] = reinterpret_cast<uint8_t*>(m.dq_d[qi]);
                    gus[i] = reinterpret_cast<float*>(gu8[i] + gu_sc_off);
                    dns[i] = reinterpret_cast<float*>(dn8[i] + dn_sc_off);
                    cudaStreamWaitEvent(m.dq_s, m.dq_free[qi], 0);   // an unrecorded event is no wait
                }
                if (slot >= 0) cudaStreamWaitEvent(m.dq_s, m.copied[slot], 0);   // wait for the staged blob's H2D copy
                if (use_fp8) {
                    basalt::kernels::exl3_dequant_gu_fp8_multi(L, bd, gu8, gus, run, m.dq_s);
                    basalt::kernels::exl3_dequant_down_fp8_multi(L, bd, dn8, dns, run, m.dq_s);
                } else {
                    basalt::kernels::exl3_dequant_gu_f16_multi(L, bd, gu, run, m.dq_s);
                    basalt::kernels::exl3_dequant_down_f16_multi(L, bd, dn, run, m.dq_s);
                }
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % dq_slots);
                    cudaEventRecord(m.dq_done[qi], m.dq_s);
                    m.dq_of[qi] = (int) (j + (size_t) i);
                }
                if (slot >= 0) { cudaEventRecord(m.used[slot], m.dq_s); m.used_of[slot] = slot; }
                slot = -1;   // the blob is released by the dequantizer's stream, above
                grouped_run = run;
#ifdef BASALT_TRELLIS_H64
            } else if (gt == basalt::kernels::kTrellisU2) {
                const auto status = trellis_h64::dequant_u2(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                if (status != hipSuccess) {
                    err = std::string("prefill: U2 projection failed: ") + hipGetErrorString(status);
                    return false;
                }
            } else if (gt == basalt::kernels::kTrellisH64 || gt == basalt::kernels::kH64DownQ4) {
                const size_t matrix = gt == basalt::kernels::kH64DownQ4
                                          ? basalt::kernels::kH64Q4MatrixBytes : f.up_off;
                // The H64 kernel writes interleaved gate/up rows directly into the FP16 ring.
                hipError_t status = trellis_h64::dequant_gu_f16(blob_dev, blob_dev + matrix, f.n_ff, f.n_embd,
                                                                m.dq_gu[q], m.cs, m.h64_exact);
                if (status == hipSuccess)
                    status = trellis_h64::dequant_down_f16(blob_dev + 2 * matrix, f.n_embd * f.n_ff, m.dq_d[q], m.cs, m.h64_exact);
                if (status != hipSuccess) {
                    err = std::string("prefill: H64 expert dequantization failed: ") + hipGetErrorString(status);
                    return false;
                }
#endif
            } else {
                // NVFP4: the tail's FP32 scales {s_gate, s_up, s_down} go into the fp16 weights
                const float* tail = f.tail ? (const float*) (blob_dev + f.bytes - f.tail) : nullptr;
                basalt::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                   m.dq_gu[q], m.cs, tail, f.up_type);
                basalt::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                tail ? tail + 2 : nullptr);
            }
        } else {
            blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
        }
        m.dq_of[q] = (int) j;
    }
    if (use_fp8 && grouped_run >= 1) {
        const int q_last = (int) ((j + (size_t) (grouped_run - 1)) % dq_slots);
        cudaStreamWaitEvent(m.cs, m.dq_done[q_last], 0);
        Gemm::Fp8W128GroupItem gu_items[kMaxDqBatch], dn_items[kMaxDqBatch];
        for (int i = 0; i < grouped_run; ++i) {
            const int32_t ei = order[j + (size_t) i];
            const int qi = (int) ((j + (size_t) i) % dq_slots);
            const int64_t o0 = m.off[(size_t) ei], ne = m.cnt[(size_t) ei];
            const uint8_t* gu8 = reinterpret_cast<const uint8_t*>(m.dq_gu[qi]);
            const uint8_t* dn8 = reinterpret_cast<const uint8_t*>(m.dq_d[qi]);
            gu_items[i] = {m.Xs + o0 * N, gu8, reinterpret_cast<const float*>(gu8 + gu_sc_off), m.GU + o0 * 2 * FF, ne};
            dn_items[i] = {m.Hh + o0 * FF, dn8, reinterpret_cast<const float*>(dn8 + dn_sc_off), m.Dm + o0 * N, ne};
        }
        m.gemm.fp8_w128_grouped(gu_items, grouped_run, 2 * FF, N);
        SwigluGroupItem sg_items[kMaxDqBatch];
        for (int i = 0; i < grouped_run; ++i) {
            const int32_t ei = order[j + (size_t) i];
            const int64_t o0 = m.off[(size_t) ei], ne = m.cnt[(size_t) ei];
            sg_items[i] = {m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne};
        }
        swiglu_interleaved_grouped(sg_items, grouped_run, m.cs);
        m.gemm.fp8_w128_grouped(dn_items, grouped_run, N, FF);
        for (int i = 0; i < grouped_run; ++i) {
            const int qi = (int) ((j + (size_t) i) % dq_slots);
            cudaEventRecord(m.dq_free[qi], m.cs);
            m.dq_of[qi] = -(int) (j + (size_t) i) - 2;
        }
        return true;
    }
    if (grouped_run > 1) {
        const int q_last = (int) ((j + (size_t) (grouped_run - 1)) % dq_slots);
        cudaStreamWaitEvent(m.cs, m.dq_done[q_last], 0);
        Gemm::F16GroupItem gu_items[kMaxDqBatch], dn_items[kMaxDqBatch];
        for (int i = 0; i < grouped_run; ++i) {
            const int32_t ei = order[j + (size_t) i];
            const int qi = (int) ((j + (size_t) i) % dq_slots);
            const int64_t o0 = m.off[(size_t) ei], ne = m.cnt[(size_t) ei];
            gu_items[i] = {m.Xs + o0 * N, m.dq_gu[qi], m.GU + o0 * 2 * FF, ne};
            dn_items[i] = {m.Hh + o0 * FF, m.dq_d[qi], m.Dm + o0 * N, ne};
        }
        m.gemm.f16_grouped(gu_items, grouped_run, 2 * FF, N);
        SwigluGroupItem sg_items[kMaxDqBatch];
        for (int i = 0; i < grouped_run; ++i) {
            const int32_t ei = order[j + (size_t) i];
            const int64_t o0 = m.off[(size_t) ei], ne = m.cnt[(size_t) ei];
            sg_items[i] = {m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne};
        }
        swiglu_interleaved_grouped(sg_items, grouped_run, m.cs);
        m.gemm.f16_grouped(dn_items, grouped_run, N, FF);
        for (int i = 0; i < grouped_run; ++i) {
            const int qi = (int) ((j + (size_t) i) % dq_slots);
            cudaEventRecord(m.dq_free[qi], m.cs);
            m.dq_of[qi] = -(int) (j + (size_t) i) - 2;
        }
        return true;
    }
    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (m.dq_live) cudaStreamWaitEvent(m.cs, m.dq_done[q], 0);   // this slot's fp16 weights are made
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 2 * FF, ne, 2 * FF, N);
    swiglu_interleaved(m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne, m.cs);
    m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
    if (m.dq_live) cudaEventRecord(m.dq_free[q], m.cs);   // both of this slot's weights are read
    return true;
}

}  // namespace basalt::prefill
