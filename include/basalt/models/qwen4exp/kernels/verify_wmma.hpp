#pragma once

#if defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"
#include <cstring>

namespace basalt::kernels {

inline bool verify_wmma_supported() {
    // A thread can record graphs on more than one device.
    static thread_local int cached = -1;
    static thread_local bool available = false;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (cached != dev) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        available = !std::strncmp(prop.gcnArchName, "gfx1200", 7) || !std::strncmp(prop.gcnArchName, "gfx1201", 7);
        cached = dev;
    }
    return available;
}

}  // namespace basalt::kernels
#endif
