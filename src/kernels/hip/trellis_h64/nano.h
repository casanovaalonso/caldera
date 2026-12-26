#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace trellis_h64 {

inline constexpr unsigned nano_width = 768;
inline constexpr unsigned nano_ff = 4096;
inline constexpr unsigned nano_matrix_bytes = 884736;
inline constexpr unsigned nano_scratch_floats_per_entry = nano_ff + nano_width;

// Device pointers, with the same grouping/entry order as moe_plan. Every blob
// is up[4096,768] | down[768,4096], two raw circular H64 matrices, no gate.
// x is original FP32 [tokens,768], not q8_1 or pre-rotated input. ent_tok must
// name valid x rows; ent_dst must be unique and in [0,cap_entries).
//
// Allocate cap_entries*4864 floats of scratch. Its first cap_entries*4096
// floats hold the transposed activated-up plane, rotated in place; the tail
// holds cap_entries*768 rotated inputs. Scratch is private to this operation.
// out is FP32 [cap_entries,768] in ent_dst order, before routing weights.
// The entire out plane is cleared, including CPU/nonresident destinations
// omitted by moe_plan. Null group blobs are also skipped. Supply CPU results
// after this operation, or in a disjoint buffer, never before its clear.
//
// Fixed FP32 rotation/reduction order across token/window widths. Invalid H64
// scales propagate NaNs. Buffers must be disjoint, except the internal in-place
// scratch rotation, and remain live until stream completion. No synchronization
// or device-to-host copies occur. At most 512 group slots are supported.
// cap_entries==0 is a no-op; negative capacities are refused.
hipError_t nano_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst,
                        const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* x, void* scratch, float* out, void* stream);

} // namespace trellis_h64
