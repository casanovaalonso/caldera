// include/basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp - single-CTA-per-head fused GDN decode recurrence for HIP.
//
// Fuses alpha/beta projections, causal conv1d + SiLU + L2 norm, GDN state recurrence, gated RMS norm, Q8_1 quantization,
// and (for T == 1 with single_in_place) in-place state and conv-history update into one kernel launch per GDN layer.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

namespace basalt::kernels {

/// True when `dec_gdn_rec_hip` handles this GDN decode launch on the current backend.
bool dec_gdn_rec_hip_supported(const DecRecArgs& a, int n_tok);

/// Fused single-launch GDN decode recurrence (+ in-place state/conv commit when `a.single_in_place && n_tok == 1`).
void dec_gdn_rec_hip(const DecRecArgs& a, int n_tok, void* stream);

}  // namespace basalt::kernels
