#pragma once
#include "basalt/gpu/runtime.hpp"
#include <hip/hip_fp16.h>
#if !defined(__HIPCC__)
#include <cstring>
inline unsigned short __half_as_ushort(__half h) {
    unsigned short u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}
inline __half __ushort_as_half(unsigned short u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}
#endif
