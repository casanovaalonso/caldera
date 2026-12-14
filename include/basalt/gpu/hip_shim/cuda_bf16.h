#pragma once
#include "basalt/gpu/runtime.hpp"
#include <hip/hip_bf16.h>
#if defined(BASALT_BACKEND_HIP) && !defined(__HIPCC__)
inline __hip_bfloat16 __float2bfloat16_rn(float x) {
    return __float2bfloat16(x);
}
#endif
