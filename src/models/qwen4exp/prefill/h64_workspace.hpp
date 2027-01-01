#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::prefill {

// Non-owning view. The loader owns this allocation until the server returns.
struct H64Workspace {
    void* data = nullptr;
    uint64_t bytes = 0;
};

inline constexpr int64_t kH64MaxChunk = 4096;
bool h64_direct_workspace(int64_t chunk);

// Keep bare auto on the packed reader's 256-token grid. Smaller prompts
// already get their own (rounded) layout at read time.
inline int64_t h64_auto_limit(int64_t context) {
    return std::clamp<int64_t>(context / 256 * 256, 256, kH64MaxChunk);
}

inline int64_t h64_smaller_chunk(int64_t chunk) {
    for (int64_t n = kH64MaxChunk / 2; n >= 256; n /= 2)
        if (n < chunk) return n;
    return 0;
}

// Price the original 256-token windows from largest to smallest. If the
// allocator refuses a size that should have fit, back off to a smaller
// power of two instead of repeatedly probing nearly identical sizes.
// Zero leaves the existing loan planner in charge.
template<class Bytes, class Allocate>
int64_t h64_reserve_chunk(int64_t limit, bool automatic, uint64_t free, uint64_t cache, uint64_t keep,
                          Bytes bytes_for, Allocate allocate) {
    if (free < cache || free - cache <= keep) return 0;
    const uint64_t room = free - cache - keep;
    for (int64_t chunk = limit; chunk >= 256;) {
        const uint64_t bytes = bytes_for(chunk);
        const bool fits = bytes && bytes <= room;
        if (fits && allocate(bytes)) return chunk;
        if (!automatic) break;
        chunk = fits ? h64_smaller_chunk(chunk) : chunk - 256;
    }
    return 0;
}

}  // namespace basalt::prefill
