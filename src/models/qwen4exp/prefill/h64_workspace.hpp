#pragma once

#include <cstdint>

namespace basalt::prefill {

// Non-owning view. The loader owns this allocation until the server returns.
struct H64Workspace {
    void* data = nullptr;
    uint64_t bytes = 0;
};

bool h64_direct_workspace(int64_t chunk);

}  // namespace basalt::prefill
