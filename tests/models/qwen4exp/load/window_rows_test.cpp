// tests/models/qwen4exp/load/window_rows_test.cpp - auto-sized batch window row bounds (full-resident vs partial-resident)
#include "models/qwen4exp/load/window_rows.hpp"
#include "models/qwen4exp/load/full_experts.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static void check_full_experts() {
    using namespace basalt::models::qwen4exp::generate;
    constexpr int layers = 40, experts = 256, n = layers * experts;
    ExpertRanking ranking;
    std::vector<int32_t> host(n);
    for (int i = n - 1; i >= 0; --i) {
        host[(size_t) i] = (int32_t) ranking.size();
        ranking.emplace_back(i / experts, i % experts);
    }
    check(full_profile_error(ranking, layers, experts).empty(), "10240 distinct pairs in non-layer order");
    const auto last = ranking.back();
    ranking.back() = ranking.front();
    check(!full_profile_error(ranking, layers, experts).empty(), "duplicate pair with correct profile length refused");
    ranking.back() = {0, experts};
    check(!full_profile_error(ranking, layers, experts).empty(), "out-of-range expert refused");
    ranking.pop_back();
    check(!full_profile_error(ranking, layers, experts).empty(), "incomplete ranking refused");
    ranking.push_back(last);
    auto device = host;
    auto complete = [&](int slots, int admitted, int fills) {
        return full_residency_error(ranking, experts, slots, admitted, fills, host, device).empty();
    };
    check(complete(n, n, n), "all GPU slots populated in profile order");
    check(!complete(n - 1, n, n), "smaller live cache refused");
    check(!complete(n, n - 1, n), "missing admission refused even with full fill count");
    check(!complete(n, n, n - 1), "missing fill refused even with full admission count");
    device[17] = -1;
    check(!complete(n, n, n), "stale GPU table refused");
    host[17] = -1;
    check(!complete(n, n, n), "missing expert refused");
    host[17] = device[17] = host[18];
    check(!complete(n, n, n), "duplicate slot refused");
    host[17] = device[17] = n;
    check(!complete(n, n, n), "out-of-range slot refused");
    host.pop_back();
    device.pop_back();
    check(!complete(n, n, n), "short tables refused");

    // Padded sizes are 512 and 256. At the exact limit only one maximum-sized blob would fit.
    const std::vector<int64_t> mixed = {511, 1};
    constexpr uint64_t guard = 4096, reserve = 700ull << 20, budget = 768 + guard;
    check(full_experts_fit(mixed, reserve + budget, budget, reserve, guard) == 2, "mixed slots fit exactly");
    check(full_experts_fit(mixed, reserve + budget, budget - 1, reserve, guard) == 1, "planned budget protects guard and padding");
    check(full_experts_fit(mixed, reserve + budget - 1, budget, reserve, guard) == 1, "later free-memory drop respected");
    check(full_experts_fit(mixed, reserve - 1, budget, reserve, guard) == 0, "no room below reserve");
}

int main() {
    check_full_experts();
    using basalt::models::qwen4exp::generate::auto_window_rows;
    constexpr int64_t GiB = 1ll << 30;
    constexpr int64_t MiB = 1ll << 20;
    const auto wb = [](int rows) -> int64_t {
        return (int64_t) std::max(0, rows - basalt::kernels::kVerifySegMaxT) * (6ll << 20);
    };

    // Solo: never expands past solo spec rows
    check(auto_window_rows(0, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=0) stays at spec");
    check(auto_window_rows(1, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=1) stays at spec");

    // Full-resident card: takes full want when it fits
    check(auto_window_rows(32, 8, 8, true, false, 25 * GiB, 19 * GiB, wb) == 256,
          "full-resident card takes 256 rows");
    // Borderline full-resident card: never displaces experts to grow past min_floor
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 20 * MiB, 19 * GiB, wb) == 8,
          "borderline full-resident keeps min_floor (8) so every expert stays in VRAM");
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 60 * MiB, 19 * GiB, wb) == 16,
          "full-resident steps up to widest multiple fitting every expert (16)");

    // Partial-resident single card (k=8): uses device-planned tail cap for 2..8 slots
    const int cap8 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 8));
    check(auto_window_rows(2, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(16, cap8),
          "partial-resident 2 slots (k=8) unlocks 16 rows");
    check(auto_window_rows(3, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(24, cap8),
          "partial-resident 3 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(4, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(32, cap8),
          "partial-resident 4 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(8, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == cap8,
          "partial-resident 8 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(64, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == 64,
          "partial-resident 64 slots keeps host floor 64");

    // Partial-resident single card (k=10, Flash-Next)
    const int cap10 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 10));
    check(auto_window_rows(8, 8, 10, true, false, 20 * GiB, 74 * GiB, wb) == cap10,
          "partial-resident 8 slots (k=10) unlocks kDmCap/10");

    // Layer split stays at min_floor
    check(auto_window_rows(4, 8, 8, true, true, 11 * GiB, 18 * GiB, wb) == 8, "layer split stays at min_floor");

    // Drafting off or short spec: never allocates rows beyond slots * spec
    check(auto_window_rows(4, 0, 8, true, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=0 keeps 1 row/slot");
    check(auto_window_rows(4, 1, 8, true, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=1 keeps 1 row/slot");
    check(auto_window_rows(3, 4, 8, true, false, 11 * GiB, 18 * GiB, wb) == 12, "3 slots x spec=4 caps at 12 rows");

    // Tight VRAM guard: counts extra arena bytes against remaining expert-cache VRAM at min_floor
    check(auto_window_rows(4, 8, 8, true, false, 500 * MiB, 18 * GiB, wb) == 8,
          "tiny available VRAM stays at min_floor");
    const auto wb_full = [](int rows) -> int64_t {
        return 100 * MiB + (int64_t) std::max(0, rows - basalt::kernels::kVerifySegMaxT) * (6ll << 20);
    };
    check(auto_window_rows(4, 8, 8, true, false, 800 * MiB, 18 * GiB, wb_full) == 8,
          "non-zero base arena subtracted before applying tiny-VRAM budget");
    check(auto_window_rows(4, 8, 8, true, false, 1024 * MiB, 18 * GiB, wb_full) == 16,
          "partial-resident steps down to highest affordable row count");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
