// Real Windows address reservations, synthetic HIP device addresses. No GPU calls.
#include "basalt/gpu/runtime.hpp"

#include <cstdint>
#include <cstdio>

int main() {
    auto& aliases = basalt::gpu::HostAlias::get();
    constexpr uintptr_t piece = 65536;
    int handle = 0, occupied = 0;
    auto* const page = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(&occupied) & ~(piece - 1));
    auto* const before = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(page) - 1);
    auto* const after = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(page) + piece);
    aliases.added(&handle, &handle, sizeof(handle));
    if (aliases.stats().ranges) return 1;
    aliases.added(&handle, &occupied, sizeof(occupied));
    const auto stats = aliases.stats();
    if (stats.ranges != 1 || stats.taken != 1 || stats.bytes != piece) return 2;
    if (!aliases.reroute(&occupied, sizeof(occupied)) || !aliases.reroute(before, 2)) return 3;
    if (aliases.reroute(before, 1) || aliases.reroute(after, 1)) return 4;
    if (!host_alias_reroute(&handle, &occupied, 4, hipMemcpyHostToDevice) ||
        !host_alias_reroute(&occupied, &handle, 4, hipMemcpyDeviceToHost) ||
        host_alias_reroute(&occupied, &occupied, 4, hipMemcpyDeviceToDevice) ||
        host_alias_reroute(&occupied, &occupied, 0, hipMemcpyDeviceToHost)) return 5;
    aliases.removed(&handle);
    if (aliases.reroute(page, 1) || aliases.stats().ranges || aliases.stats().taken) return 6;

    void* hole = basalt::platform::reserve_noaccess(nullptr, piece);
    if (!hole) return 7;
    basalt::platform::release_noaccess(hole);
    aliases.added(&handle, hole, piece);
    if (!aliases.shares(hole, 1) || aliases.reroute(hole, 1)) return 8;
    if (basalt::platform::reserve_noaccess(hole, piece)) return 9;
    aliases.removed(&handle);
    void* again = basalt::platform::reserve_noaccess(hole, piece);
    if (again != hole) return 10;
    basalt::platform::release_noaccess(again);
    std::puts("HIP registered address overlap and release checks passed");
    return 0;
}
