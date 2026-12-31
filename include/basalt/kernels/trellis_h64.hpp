#pragma once

namespace basalt::kernels {
// Fork-private native expert type. Never pass it to ggml's type registry.
inline constexpr int kTrellisH64 = 224;
inline constexpr int kTrellisU2 = 226;
inline constexpr char kU2Marker[] = "# format trellis-u2-mad15-vertical8-fwht128-f32-v1";
// 2474 is a conservative binary16 scale ceiling for the pinned table.
// The signed H64 inverse has maximum absolute row sum 8.
inline constexpr unsigned kTrellisH64MaxScale = 0x68d5;
inline constexpr char kTrellisH64Marker[] =
    "# format trellis-h64-circular-v1 table_sha256 "
    "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f";

// In v8 either down alone or all three matrices use this private Q4 type.
// Each role-specific header starts with an invalid H64 scale.
inline constexpr int kH64DownQ4 = 225;
inline constexpr char kH64MixedDownMarker[] =
    "# format trellis-h64-mixed-down-v1 table_sha256 "
    "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f";
inline constexpr unsigned char kH64GateQ4Header[16] = {0, 0, 'H', '6', '4', 'Q', '4', 'G'};
inline constexpr unsigned char kH64UpQ4Header[16] = {0, 0, 'H', '6', '4', 'Q', '4', 'U'};
inline constexpr unsigned char kH64DownQ4Header[16] = {0, 0, 'H', '6', '4', 'Q', '4', 'D'};
inline constexpr unsigned kH64DownQ4MaxScale = 0x6fff; // 8188 * 8 = 65504
inline constexpr unsigned kH64MatrixBytes = 16384 * 18;
inline constexpr unsigned kH64Q4MatrixBytes = sizeof(kH64DownQ4Header) + 16384 * 34;
inline constexpr unsigned kH64MixedBlobBytes = 2 * kH64MatrixBytes + kH64Q4MatrixBytes;
inline constexpr unsigned kH64FullQ4BlobBytes = 3 * kH64Q4MatrixBytes;

inline constexpr unsigned h64_v8_blob_bytes(int gate, int down, int up) {
    if (gate != up) return 0;
    if (gate == kH64DownQ4 && down == kH64DownQ4) return kH64FullQ4BlobBytes;
    if (gate != kTrellisH64) return 0;
    if (down == kH64DownQ4) return kH64MixedBlobBytes;
    return down == kTrellisH64 ? 3 * kH64MatrixBytes : 0;
}
} // namespace basalt::kernels
