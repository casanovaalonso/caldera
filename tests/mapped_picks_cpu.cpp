#include "src/models/qwen4exp/decode/verify/mapped_picks.hpp"
#include <cassert>

int main() {
    using namespace basalt::core::verify_detail;
    int32_t ids[3]{}, out[3]{};
    std::string err;
    float logits[] = {2, 1, 2};
    assert(valid_greedy_zero(logits, 3, false));  // first maximum wins a tie
    logits[1] = 2;
    assert(!valid_greedy_zero(logits, 3, false));
    logits[1] = 3;
    assert(!valid_greedy_zero(logits, 3, false));
    logits[1] = -INFINITY;
    assert(!valid_greedy_zero(logits, 3, false));
    assert(valid_greedy_zero(logits, 3, true));
    logits[1] = INFINITY;
    assert(!valid_greedy_zero(logits, 3, true));
    logits[1] = NAN;
    assert(!valid_greedy_zero(logits, 3, true));
    logits[0] = NAN;
    assert(!valid_greedy_zero(logits, 3, false));
    assert(!valid_greedy_zero(nullptr, 0, true));
    invalidate_picks(ids, 0, 1);
    assert(!read_picks(ids, 0, 1, 248320, out, err));
    ids[0] = 0;
    assert(read_picks(ids, 0, 1, 248320, out, err) && out[0] == 0);
    ids[2] = 42;
    invalidate_picks(ids, 0, 3);
    ids[0] = 7;
    ids[1] = 8;
    assert(!read_picks(ids, 0, 3, 248320, out, err));
    assert(err.find("row 2") != std::string::npos);
    ids[2] = 248320;
    assert(!read_picks(ids, 0, 3, 248320, out, err));
    ids[2] = 248319;
    assert(read_picks(ids, 0, 3, 248320, out, err) && out[2] == 248319);
    ids[0] = -1;
    invalidate_picks(ids, 2, 3);
    assert(ids[1] == 8 && !read_picks(ids, 2, 3, 248320, out, err));
    ids[2] = 0;
    assert(read_picks(ids, 2, 3, 248320, out, err));
    invalidate_picks(ids, 3, 3);
    assert(read_picks(ids, 3, 3, 248320, out, err));
}
