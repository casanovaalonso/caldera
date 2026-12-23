#pragma once

namespace basalt::kernels {
// Fork-private native expert type. Never pass it to ggml's type registry.
inline constexpr int kTrellisH64 = 224;
// 2474 is a conservative binary16 scale ceiling for the pinned table.
// The signed H64 inverse has maximum absolute row sum 8.
inline constexpr unsigned kTrellisH64MaxScale = 0x68d5;
inline constexpr char kTrellisH64Marker[] =
    "# format trellis-h64-circular-v1 table_sha256 "
    "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f";
} // namespace basalt::kernels
