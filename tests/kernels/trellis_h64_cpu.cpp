// Native circular H64 on the CPU, including the real expert layout parser.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/trellis_h64.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
constexpr int hidden = 2048, ff = 512, packed = 294912, tokens = 3;
constexpr int type = basalt::kernels::kTrellisH64;
static_assert(type == 224);

void require(bool ok, const std::string& message) {
    if (!ok) {
        std::printf("FAIL: %s\n", message.c_str());
        std::exit(1);
    }
}

void check_layout() {
    cpu::NativeFmt f;
    std::string err;
    require(cpu::native_fmt(type, type, hidden, ff, f, err), "default up type");
    require(!cpu::native_fmt(8, type, hidden, ff, f, err, 0.f, type), "mixed gate");
    require(!cpu::native_fmt(type, 8, hidden, ff, f, err), "mixed down");
    require(!cpu::native_fmt(8, 8, hidden, ff, f, err, 0.f, type), "mixed up");
    require(!cpu::native_fmt(type, type, hidden, ff, f, err, 0.f, -2), "invalid up");
    require(!cpu::native_fmt(type, type, hidden, ff, f, err, 1.f), "clamp");
    require(!cpu::native_fmt(type, type, hidden + 64, ff, f, err), "wrong hidden width");
    require(!cpu::native_fmt(type, type, hidden, ff + 64, f, err), "wrong ff width");

    const std::string header = "# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert 2)\n";
    const std::string marker = "# format trellis-h64-circular-v1 table_sha256 "
                               "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f\n";
    const std::string first = "0 224 224 0 884736 224\n";
    const std::string second = "1 224 224 1769472 884736 224\n";
    auto reject = [&](const std::string& text, int layers = 1) {
        err.clear();
        require(!cpu::expert_layout_load_text(text, layers, 2, err, hidden, ff) && !err.empty(),
                "expected layout rejection with diagnostic: " + text);
    };
    reject(header + first);
    reject(header + marker + marker + first);
    reject(header + marker.substr(0, marker.size() - 2) + "0\n" + first);
    reject("# experts v8: (n_expert 2)\n" + marker + first);
    reject(header + marker + "0 224 224 0 884735 224\n");
    reject(header + marker + "0 224 224 0 884736\n");
    reject(header + marker + "0 224 224 0 884736 8\n");
    reject(header + marker + "0 224 224 0 884736 -1\n");
    reject(header + marker + "0 224 224 0 884736 -2\n");
    reject(header + marker + "0 224 224 0 884736 224 extra\n");
    reject(header + marker + "0 224 224 1 884736 224\n");
    // Q8_0 (34 bytes per 32 weights) would have a valid slot on its own.
    reject(header + marker + first + "1 8 8 1769472 3342336 8\n", 2);
    if (!cpu::expert_layout_load_text(header + marker + first + second, 2, 2, err, hidden, ff))
        require(false, "valid v7 layout: " + err);
    const auto& layout = cpu::expert_layout();
    require(layout.native && layout.version == 7 && layout.max_blob == 3 * packed && layout.total == 12 * packed &&
            layout.blob_offset(1, 1) == 9 * packed && !layout.has_per_expert(1), "v7 offsets");
    const auto& fmt = layout.fmt.at(1);
    require(fmt.gu_type == type && fmt.up_type == type && fmt.d_type == type && fmt.gu_row == 576 &&
            fmt.up_row == 576 && fmt.d_row == 144 && fmt.up_off == packed && fmt.down_off == 2 * packed &&
            fmt.bytes == 3 * packed && !fmt.tail && fmt.n_ffk == ff, "H64 blob");
    require(fmt.gu_act == cpu::kNativeActF32 && fmt.d_act == cpu::kNativeActF32 &&
            fmt.act_bytes == 8192 && fmt.h_bytes == 2048 && cpu::native_act_stride() == 8192, "F32 activations");
}

// Independent state extraction from six wrapped symbols and a dense Walsh
// matrix. No rolling state, butterfly transform, or production half conversion.
void reference_row(const uint8_t* src, int width, float* row) {
    static constexpr float levels[] = {
#include <trellis_h64_levels.inc>
    };
    const int blocks = width / 64;
    for (int b = 0; b < blocks; ++b, src += 18) {
        const int half = src[0] + 256 * src[1], exp = half / 1024;
        const float scale = std::ldexp(float(half % 1024 + (exp ? 1024 : 0)), std::max(exp, 1) - 25);
        float coeff[64];
        for (int i = 0; i < 64; ++i) {
            unsigned index = 0;
            for (int j = 0; j < 6; ++j) {
                const int slot = (64 + i - j) % 64;
                index |= ((src[2 + slot / 4] >> (2 * (slot % 4))) & 3u) << (2 * j);
            }
            coeff[i] = scale * levels[index];
        }
        for (int j = 0; j < 64; ++j) {
            double sum = 0.;
            for (int i = 0; i < 64; ++i) sum += (std::popcount(unsigned(i & j)) & 1) ? -coeff[i] : coeff[i];
            const uint32_t col = j * blocks + b, k = col + 1;
            const bool neg = ((k * 0x9e3779b1u) ^ (k * k * 0x85ebca77u)) & 0x80000000u;
            row[col] = float(sum / (neg ? -8. : 8.));
        }
    }
}

double dot(const float* w, const float* x, int n) {
    double sum = 0.;
    for (int i = 0; i < n; ++i) sum += double(w[i]) * x[i];
    return sum;
}

struct Errors {
    double absolute = 0., relative = 0.;
    void add(float actual, double ref) {
        const double err = std::abs(actual - ref);
        require(err <= 2e-6 * (1. + std::abs(ref)), "expert disagrees with FP64 reference");
        absolute = std::max(absolute, err);
        if (ref != 0.) relative = std::max(relative, err / std::abs(ref));
    }
};
} // namespace

int main() {
    check_layout();
    const auto& f = cpu::expert_layout().fmt.at(1);
    std::mt19937 rng(173);
    std::vector<uint8_t> blob(f.bytes);
    for (size_t i = 0; i < blob.size(); i += 18) {
        const unsigned scale = i == 0 ? 1u : 0x2000u + rng() % 0x800u;
        blob[i] = uint8_t(scale);
        blob[i + 1] = uint8_t(scale >> 8);
        for (int j = 2; j < 18; ++j) blob[i + j] = uint8_t(rng());
    }
    std::vector<float> x(tokens * hidden), a(x.size()), h(tokens * ff), q(h.size()), y(x.size());
    for (auto& v : x) v = (int(rng() >> 8) - 8388608) / 8388608.f;
    const void *act[tokens], *hq[tokens];
    float *mid[tokens], *out[tokens];
    for (int t = 0; t < tokens; ++t) {
        cpu::native_quant_act(f, &x[t * hidden], &a[t * hidden]);
        act[t] = &a[t * hidden];
        mid[t] = &h[t * ff];
        hq[t] = &q[t * ff];
        out[t] = &y[t * hidden];
    }
    cpu::native_gu_rows(f, blob.data(), act, tokens, mid, 0, ff);
    for (int t = 0; t < tokens; ++t) cpu::native_quant_h(f, mid[t], &q[t * ff]);
    require(x == a && h == q, "F32 copies");
    cpu::native_down_rows(f, blob.data(), hq, tokens, out, 0, hidden);

    Errors gu, down;
    float g[hidden], u[hidden], d[ff];
    std::vector<double> expected(tokens * ff);
    for (int r = 0; r < ff; ++r) {
        reference_row(blob.data() + r * 576, hidden, g);
        reference_row(blob.data() + packed + r * 576, hidden, u);
        for (int t = 0; t < tokens; ++t) {
            const double gate = dot(g, &x[t * hidden], hidden), up = dot(u, &x[t * hidden], hidden);
            expected[t * ff + r] = gate * up / (1. + std::exp(-gate));
            gu.add(mid[t][r], expected[t * ff + r]);
        }
    }
    for (int r = 0; r < hidden; ++r) {
        reference_row(blob.data() + 2 * packed + r * 144, ff, d);
        for (int t = 0; t < tokens; ++t) {
            double sum = 0.;
            for (int j = 0; j < ff; ++j) sum += d[j] * expected[t * ff + j];
            down.add(out[t][r], sum);
        }
    }
    std::printf("H64 FP64 reference: gu max_abs=%g max_rel=%g, down max_abs=%g max_rel=%g\n",
                gu.absolute, gu.relative, down.absolute, down.relative);

    // Split rows at non-block boundaries. Each token alone must retain every bit.
    for (int t = 0; t < tokens; ++t) {
        float* m = g;
        float* o = u;
        m[16] = o[43] = 12345.f;
        cpu::native_gu_rows(f, blob.data(), act + t, 1, &m, 17, ff);
        require(m[16] == 12345.f, "gate wrote before first row");
        cpu::native_gu_rows(f, blob.data(), act + t, 1, &m, 0, 17);
        cpu::native_down_rows(f, blob.data(), hq + t, 1, &o, 0, 43);
        require(o[43] == 12345.f, "down wrote past last row");
        cpu::native_down_rows(f, blob.data(), hq + t, 1, &o, 43, hidden);
        require(!std::memcmp(m, mid[t], ff * sizeof(float)) && !std::memcmp(o, out[t], hidden * sizeof(float)),
                "batch or row partition changed output");
    }
    for (unsigned invalid : {0u, 0x8000u, 0xbc00u, 0x7c00u, 0x7e00u}) {
        for (int p : {0, packed, 2 * packed}) {
            const int i = p + (p == 2 * packed ? 144 : 576) - 18;
            const auto lo = blob[i], hi = blob[i + 1];
            blob[i] = uint8_t(invalid);
            blob[i + 1] = uint8_t(invalid >> 8);
            h[0] = y[0] = 0.f;
            if (p == 2 * packed) cpu::native_down_rows(f, blob.data(), hq, 1, out, 0, 1);
            else cpu::native_gu_rows(f, blob.data(), act, 1, mid, 0, 1);
            require(std::isnan(p == 2 * packed ? y[0] : h[0]), "invalid scale did not propagate NaN");
            blob[i] = lo;
            blob[i + 1] = hi;
        }
    }
    std::printf("H64 v7 layout, native F32 expert, batch invariance and invalid scale checks passed\n");
    return 0;
}
