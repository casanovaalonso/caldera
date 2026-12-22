#pragma once
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"

namespace basalt::kernels {

// Pinned CUDA topk-moe contract for ONE token, n_expert experts, top k, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads n_expert finite F32 logits; writes k I32 IDs and k F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
// Built for 512 or 256 experts and 10 or 8 picks (native_router_supported); anything else throws.
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream);
/// n_tok rows at once (logits [n,n_expert], ids/weights [n,k]); each row exactly as the single call.  `norm` false: the k
/// weights are the softmax probabilities as they are, not renormalised to sum to one.
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// Where native_router_plan writes the plan of a window whose routed experts are all resident (resident_plan's
/// arguments, verify_kernels.hpp, without `skip`: an expert not in VRAM empties the plan and sets *plan_err).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;   ///< the layer's residency table [n_expert]: slot or -1
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
    uint32_t* tally = nullptr;   ///< the layer's routed-expert counts [n_expert] (device, added to; null: none kept)
    const float* q8_x = nullptr;   ///< optional activation [n_tok, q8_n_embd] to quantize into q8_out in the same launch
    void* q8_out = nullptr;        ///< optional Q8_1 output [n_tok, q8_n_embd / 32]
    int q8_n_embd = 0;             ///< activation width (multiple of 32)
};
/// native_router_multi followed by resident_plan over its n_tok * k entries, in one launch with the same outputs
/// (n_tok * k at most kRoutePlanMax).
inline constexpr int kRoutePlanMax = 1024;
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);
#if defined(BASALT_BACKEND_HIP)
/// Single-token fused BF16 router + shared-expert gate GEMV + route_plan1 (same bit-exact outputs as
/// bf16_gemv_fp32_mmvf_pair followed by native_router_plan for n_tok == 1).
void native_router_bf16_pair_plan_t1(const float* x, const uint16_t* w_router, float* logits, int n_expert,
                                     const uint16_t* w_gate, float* gate_out, int n_in, int32_t* ids, float* weights,
                                     int k, bool norm, const ResidentPlanArgs& plan, void* stream);
/// Small-window (2..8 tokens, n_tok * k <= 64) fused BF16 router + shared-expert gate GEMV + resident plan.
void native_router_bf16_pair_plan_multi(const float* x, const uint16_t* w_router, float* logits, int n_expert,
                                        const uint16_t* w_gate, float* gate_out, int n_in, int n_tok, int32_t* ids,
                                        float* weights, int k, bool norm, const ResidentPlanArgs& plan, void* stream);
#endif
/// Residency-biased routing (opt-in, changes the output): n_tok rows as native_router_multi, except that an
/// expert a GPU holds (any table of `held` has a slot for it) is picked as if its probability were exp(lambda) times
/// larger. Only the selection is biased: the weights are the router's own probabilities of the picked experts,
/// renormalised over the ten. lambda 0 gives native_router_multi's output bit for bit (512 experts, 10 picks only).
/// counts (device, optional): [3] entries, [4] entries picked only because of the bias, [5] entries no GPU holds (added to).
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream);
}
