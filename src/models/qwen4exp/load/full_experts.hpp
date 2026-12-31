// Host checks for --require-full-experts. The sized cache assigns slots in profile order.
#pragma once

#include "basalt/core/exact_slots.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::generate {

using ExpertRanking = std::vector<std::pair<int32_t, int32_t>>;

// Check the profile before scheduling any copies. A duplicate would reuse a slot and shift
// following experts into slots sized for different blobs.
inline std::string full_profile_error(const ExpertRanking& profile, int64_t layers, int64_t experts) {
    if ((int64_t) profile.size() != layers * experts || profile.empty())
        return "--require-full-experts: expected " + std::to_string(layers * experts) + " ranked pairs, found " +
               std::to_string(profile.size());
    std::vector<bool> seen(profile.size());
    for (const auto& [l, e] : profile) {
        if (l < 0 || l >= layers || e < 0 || e >= experts || seen[(size_t) (l * experts + e)])
            return "--require-full-experts: invalid or duplicate profile pair " + std::to_string(l) + "/" + std::to_string(e);
        seen[(size_t) (l * experts + e)] = true;
    }
    return {};
}

// Use the original auto budget down to the last byte, including open_sized's trailing guard.
// Rounding down to a whole number of the largest blob can undercount a mixed pack.
inline int64_t full_experts_fit(const std::vector<int64_t>& blobs, uint64_t free_bytes, uint64_t planned_room,
                                uint64_t reserve, uint64_t guard) {
    const uint64_t room = std::min(planned_room, free_bytes > reserve ? free_bytes - reserve : 0);
    return basalt::core::blobs_within(blobs, room > guard ? room - guard : 0);
}

// Called only after place_start and the slot readback. A fill count alone counts scheduled copies.
inline std::string full_residency_error(const ExpertRanking& profile, int64_t experts, int64_t slots,
                                        int64_t admitted, int64_t fills, const std::vector<int32_t>& host,
                                        const std::vector<int32_t>& device) {
    const int64_t n = (int64_t) profile.size();
    if (slots != n || admitted != n || fills != n || n == 0)
        return "--require-full-experts: expected " + std::to_string(n) + " populated slots, got " +
               std::to_string(slots) + " slots, " + std::to_string(admitted) + " admitted, " +
               std::to_string(fills) + " fills";
    if (host.size() != profile.size() || host != device)
        return "--require-full-experts: missing or mismatched GPU residency table";
    for (int64_t slot = 0; slot < n; ++slot) {
        const auto [l, e] = profile[(size_t) slot];
        const size_t index = (size_t) (l * experts + e);
        if (index >= host.size() || host[index] != slot)
            return "--require-full-experts: wrong slot for expert " + std::to_string(l) + "/" + std::to_string(e);
    }
    return {};
}

}  // namespace basalt::models::qwen4exp::generate
