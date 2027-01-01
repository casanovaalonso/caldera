#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace basalt::prefill::grouped_h64 {

struct Resident {
    const uint8_t* blob;
    int offset, rows;
    bool gate_q4, down_q4;
};
// Local expert groups in contiguous row arrays, using the original 256-token split contract.
hipError_t layer(const Resident* experts, int count, const int32_t* tokens,
                 const uint16_t* x, float* gu, uint16_t* h, float* out, bool split, void* stream);

}  // namespace basalt::prefill::grouped_h64
