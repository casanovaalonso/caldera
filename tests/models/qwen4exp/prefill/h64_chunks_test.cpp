// Host-only check of the split-K choice for each routed row against separate 256-token reads.
#include "models/qwen4exp/prefill/h64_chunks.hpp"
#include "models/qwen4exp/prefill/h64_workspace.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <random>
#include <vector>

using basalt::prefill::h64_chunk_length;
using basalt::prefill::h64_segments;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); return false; } } while (0)

// Each count denotes one expert's rows in a reference window, including windows it skips.
static bool check_routes(const std::vector<int>& counts) {
    std::vector<int32_t> tokens;
    std::vector<int> reference;
    int start = 0;
    for (int n : counts) {
        for (int i = 0; i < n; ++i) {
            // Exercise both ends of a window and gaps in the stable routing table.
            tokens.push_back(start + (n == 1 ? 255 : i * 255 / (n - 1)));
            reference.push_back(n);
        }
        start += 256;
    }
    const int rows = static_cast<int>(tokens.size());
    CHECK(rows > 0);
    for (bool gu : {true, false}) {
        int cursor = 0, previous = 0;
        const auto expected = [gu](int n) {
            if (gu) return n > 64 ? 1 : n > 32 ? 4 : 8;
            return n > 32 ? 1 : 4;
        };
        CHECK(h64_segments(tokens.data(), rows, true, gu, [&](int first, int size, int sk) {
            if (first != cursor || size <= 0 || size > rows - cursor || sk == previous) return false;
            for (int i = first; i < first + size; ++i)
                if (sk != expected(reference[i])) return false;
            previous = sk;
            cursor += size;
            return true;
        }));
        CHECK(cursor == rows);
        CHECK(h64_segments(nullptr, rows, false, gu, [&](int first, int size, int sk) {
            return first == 0 && size == rows && sk == expected(rows);
        }));
    }
    return true;
}

static bool check_workspace() {
    using basalt::prefill::h64_auto_limit;
    using basalt::prefill::h64_reserve_chunk;
    CHECK(h64_auto_limit(127) == 256);
    CHECK(h64_auto_limit(1024) == 1024);
    CHECK(h64_auto_limit(3100) == 3072);
    CHECK(h64_auto_limit(65536) == 4096);
    CHECK(basalt::prefill::h64_smaller_chunk(3072) == 2048);
    CHECK(basalt::prefill::h64_smaller_chunk(2048) == 1024);
    CHECK(basalt::prefill::h64_smaller_chunk(256) == 0);

    // Illustrative sizes in MiB. The same headroom fits a larger block on
    // a smaller pack. A drafter or a larger operator reserve costs room.
    const auto bytes = [](int64_t n) -> uint64_t { return 128 + n / 4; };
    const auto accept = [](uint64_t) { return true; };
    CHECK(h64_reserve_chunk(4096, true, 12000, 9512, 1536, bytes, accept) == 3072);
    CHECK(h64_reserve_chunk(4096, true, 12000, 8000, 1536, bytes, accept) == 4096);
    CHECK(h64_reserve_chunk(4096, true, 12000, 9512, 1336, bytes, accept) == 4096);
    CHECK(h64_reserve_chunk(4096, true, 12000, 9512, 1337, bytes, accept) == 3840);
    CHECK(h64_reserve_chunk(4096, true, 12000, 9512, 1848, bytes, accept) == 2048);
    CHECK(h64_reserve_chunk(4096, false, 12000, 9512, 1337, bytes, accept) == 0);
    CHECK(h64_reserve_chunk(3072, true, 12000, 8000, 1536, bytes, accept) == 3072);
    CHECK(h64_reserve_chunk(3072, false, 12000, 8000, 1536, bytes, accept) == 3072);
    int allocations = 0;
    const auto refuse = [&](uint64_t) { ++allocations; return false; };
    CHECK(h64_reserve_chunk(4096, true, 100, 101, 100, bytes, refuse) == 0);
    CHECK(h64_reserve_chunk(4096, true, 100, 90, 20, bytes, refuse) == 0);
    CHECK(h64_reserve_chunk(4096, true, 291, 80, 20, bytes, refuse) == 0);
    CHECK(allocations == 0);
    CHECK(h64_reserve_chunk(4096, true, 292, 80, 20, bytes, accept) == 256);
    CHECK(h64_reserve_chunk(4096, true, 1800, 80, 20, bytes, refuse) == 0);
    CHECK(allocations == 5);
    allocations = 0;
    const auto retry = [&](uint64_t) { return ++allocations == 2; };
    CHECK(h64_reserve_chunk(1024, true, 1800, 80, 20, bytes, retry) == 512);
    CHECK(allocations == 2);
    for (uint64_t room = 0; room <= 1200; ++room) {
        const auto n = h64_reserve_chunk(4096, true, room, 0, 0, bytes, accept);
        CHECK(!n || (n % 256 == 0 && n <= 4096 && bytes(n) <= room));
        CHECK(n == 4096 || bytes(n + 256) > room);
    }
    return true;
}

static bool check_chunks() {
    CHECK(h64_chunk_length(0, true) == 0);
    for (int cap : {1024, 4096}) {
        for (int n = 1; n <= 2 * cap + 257; ++n) {
            for (int64_t left = n; left > 0;) {
                const int64_t wanted = std::min<int64_t>(left, cap);
                CHECK(h64_chunk_length(wanted, false) == wanted);
                const int64_t take = h64_chunk_length(wanted, true);
                CHECK(take > 0 && take <= wanted);
                if (left < 256) {
                    CHECK(take == left);
                } else {
                    CHECK(take % 256 == 0 && wanted - take < 256);
                }
                left -= take;
            }
        }
    }
    return true;
}

static bool check_stop() {
    std::vector<int32_t> tokens;
    for (int t = 0; t < 1024; ++t)
        if (t % 256 < (t < 512 ? 32 : t < 768 ? 33 : 1)) tokens.push_back(t);
    // Two small windows coalesce, then a large window, then a trailing small one.
    for (int stop : {1, 2, 3, 4}) {
        int calls = 0;
        const bool ok = h64_segments(tokens.data(), static_cast<int>(tokens.size()), true, true,
                                     [&](int, int, int) { return ++calls != stop; });
        CHECK(ok == (stop == 4));
        CHECK(calls == std::min(stop, 3));
    }
    return true;
}

static bool check_inverse_route(int length) {
    std::vector<int32_t> ids(length * 8), slot(ids.size()), src(ids.size());
    std::vector<bool> used(ids.size());
    int32_t off[257]{}, counts[16][256]{};
    constexpr int sizes[] = {33, 64, 32, 1, 0, 65, 256, 63, 31};
    for (int t = 0; t < length; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int expert = t % 256 < sizes[(t / 256 + k) % std::size(sizes)] ? k : 255 - k;
            ids[t * 8 + k] = expert;
            ++off[expert + 1];
            ++counts[t / 256][expert];
        }
    }
    for (int e = 0; e < 256; ++e) off[e + 1] += off[e];
    basalt::prefill::h64_route_rows(length, ids.data(), off, slot.data(), src.data());
    for (int i = 0; i < length * 8; ++i) {
        const int row = slot[i], e = ids[i];
        CHECK(row >= off[e] && row < off[e + 1] && !used[row] && src[row] == i / 8);
        used[row] = true;
    }
    for (int e = 0; e < 256; ++e) {
        const int n = off[e + 1] - off[e];
        if (!n) continue;
        for (bool gu : {true, false}) {
            int previous = 9;
            CHECK(h64_segments(src.data() + off[e], n, true, gu, [&](int first, int size, int sk) {
                if (sk >= previous) return false;
                previous = sk;
                for (int i = first; i < first + size; ++i) {
                    const int count = counts[src[off[e] + i] / 256][e];
                    if (sk != (count <= 32 ? (gu ? 8 : 4) : (gu && count <= 64 ? 4 : 1))) return false;
                }
                return true;
            }));
        }
    }
    return true;
}

int main() {
    if (!check_workspace() || !check_chunks() || !check_stop()) return 1;
    for (int n : {1, 255, 256, 257, 512, 768, 1024, 1025, 2048, 4095, 4096})
        if (!check_inverse_route(n)) return 1;
    if (!check_routes({1}) || !check_routes({32, 32, 32, 32}) ||
        !check_routes({33, 0, 64, 65}) || !check_routes({256, 1, 0, 256})) return 1;
    std::mt19937 rng(1024);
    constexpr int edges[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256};
    for (int windows : {4, 16}) {
        for (int trial = 0; trial < 1024; ++trial) {
            std::vector<int> counts(windows);
            for (auto& n : counts) n = trial % 2 ? edges[rng() % std::size(edges)] : static_cast<int>(rng() % 257);
            if (std::all_of(counts.begin(), counts.end(), [](int n) { return n == 0; })) counts.back() = 1;
            if (!check_routes(counts)) return 1;
        }
    }
    std::printf("qwen4exp_h64_chunks_test: ok\n");
    return 0;
}
