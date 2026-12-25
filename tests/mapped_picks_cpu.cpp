#include "src/models/qwen4exp/decode/verify/mapped_picks.hpp"
#include <cstdio>

// Keep every check active in Release, including calls with side effects.
#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (false)

int main() {
    using namespace basalt::core::verify_detail;
    int32_t ids[3]{}, out[3]{};
    std::string err;
    float logits[] = {2, 1, 2};
    CHECK(valid_greedy_zero(logits, 3, false));  // first maximum wins a tie
    logits[1] = 2;
    CHECK(!valid_greedy_zero(logits, 3, false));
    logits[1] = 3;
    CHECK(!valid_greedy_zero(logits, 3, false));
    logits[1] = -INFINITY;
    CHECK(!valid_greedy_zero(logits, 3, false));
    CHECK(valid_greedy_zero(logits, 3, true));
    logits[1] = INFINITY;
    CHECK(!valid_greedy_zero(logits, 3, true));
    logits[1] = NAN;
    CHECK(!valid_greedy_zero(logits, 3, true));
    logits[0] = NAN;
    CHECK(!valid_greedy_zero(logits, 3, false));
    CHECK(!valid_greedy_zero(nullptr, 0, true));
    const float zeros[3]{};
    CHECK(!valid_greedy_zero(zeros, 3, false));
    CHECK(!valid_greedy_zero(zeros, 3, true));
    invalidate_picks(ids, 0, 1);
    CHECK(ids[0] == -1);
    CHECK(!read_picks(ids, 0, 1, 248320, out, err));
    CHECK(err.find("row 0") != std::string::npos);
    ids[0] = 0;
    CHECK(read_picks(ids, 0, 1, 248320, out, err) && out[0] == 0);
    ids[2] = 42;
    invalidate_picks(ids, 0, 3);
    ids[0] = 7;
    ids[1] = 8;
    CHECK(!read_picks(ids, 0, 3, 248320, out, err));
    CHECK(err.find("row 2") != std::string::npos);
    ids[2] = 248320;
    CHECK(!read_picks(ids, 0, 3, 248320, out, err));
    ids[2] = 248319;
    CHECK(read_picks(ids, 0, 3, 248320, out, err) && out[2] == 248319);
    ids[0] = -1;
    invalidate_picks(ids, 2, 3);
    CHECK(ids[1] == 8 && !read_picks(ids, 2, 3, 248320, out, err));
    ids[2] = 0;
    CHECK(read_picks(ids, 2, 3, 248320, out, err));
    invalidate_picks(ids, 3, 3);
    CHECK(read_picks(ids, 3, 3, 248320, out, err));
}
