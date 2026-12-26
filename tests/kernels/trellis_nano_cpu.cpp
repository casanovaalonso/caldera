// CPU-only Nano H64 parity and compressed-matvec microbenchmark.
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/trellis_nano.hpp"
#include "basalt/kernels/trellis_h64.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
constexpr int W = 768, F = 4096, T = 5;
void require(bool ok, const char* message) {
    if (!ok) { std::printf("FAIL: %s\n", message); std::exit(1); }
}
void compare(const std::vector<float>& actual, const std::vector<float>& expected, const char* name) {
    double max_abs = 0., max_rel = 0.;
    require(actual.size() == expected.size(), "reference geometry");
    for (size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(double(actual[i]) - expected[i]);
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(1.e-3, std::abs(double(expected[i]))));
        require(std::isfinite(actual[i]) && error <= 1.e-5 + 2.e-5 * std::abs(expected[i]), name);
    }
    std::printf("%s max_abs=%.9g max_rel_floor1e-3=%.9g\n", name, max_abs, max_rel);
}
template<unsigned Width>
void reference(const uint8_t* matrix, size_t stride, const float* x, int nt, int nr, float* out) {
    float row[Width];
    for (int r = 0; r < nr; ++r) {
        cpu::h64_decode_row_scalar(matrix + size_t(r) * stride, row);
        for (int t = 0; t < nt; ++t) {
            double sum = 0.;
            for (unsigned j = 0; j < Width; ++j) sum += double(row[j]) * x[t * Width + j];
            out[t * nr + r] = float(sum);
        }
    }
}
}

int main(int argc, char** argv) {
    cpu::NativeFmt f, old;
    std::string err;
    require(cpu::native_fmt(224, 224, W, F, f, err), "Nano native format");
    cpu::native_fmt_gateless(f, 16.f);
    require(f.up_off == 0 && f.up_row == 216 && f.d_row == 1152 && f.down_off == 884736 &&
            f.bytes == 1769472 && f.act_bytes == W * sizeof(float) && f.h_bytes == F * sizeof(float), "Nano offsets");
    require(cpu::native_fmt(224, 224, 2048, 512, old, err) && old.bytes == 884736 && old.down_off == 589824,
            "Qwen layout preserved");
    require(!cpu::native_fmt(224, 224, W + 64, F, old, err), "unsupported geometry rejected");
    require(!cpu::native_fmt(225, 224, W, F, old, err), "Nano mixed projection rejected");

    std::mt19937 rng(7684096);
    std::normal_distribution<float> normal(0.f, .2f);
    std::vector<uint8_t> blob(f.bytes);
    for (size_t i = 0; i < blob.size(); i += 18) {
        blob[i] = 0; blob[i + 1] = 0x20; // positive FP16 scale = 1/128
        for (int j = 2; j < 18; ++j) blob[i + j] = uint8_t(rng());
    }
    std::vector<float> x(T * W), act(T * W), mid(T * F), hq(T * F), y(T * W);
    for (float& value : x) value = normal(rng);
    const void* acts[T]; const void* hs[T]; float* mids[T]; float* ys[T];
    for (int t = 0; t < T; ++t) {
        cpu::native_quant_act(f, x.data() + t * W, act.data() + t * W);
        acts[t] = act.data() + t * W; hs[t] = hq.data() + t * F;
        mids[t] = mid.data() + t * F; ys[t] = y.data() + t * W;
    }
    cpu::native_gu_rows(f, blob.data(), acts, T, mids, 0, F);
    for (int t = 0; t < T; ++t) cpu::native_quant_h(f, mids[t], hq.data() + t * F);
    cpu::native_down_rows(f, blob.data(), hs, T, ys, 0, W);

    std::vector<float> ref_mid(T * F), ref_y(T * W);
    reference<W>(blob.data(), f.up_row, x.data(), T, F, ref_mid.data());
    for (float& value : ref_mid) { const float v = value <= 0.f ? 0.f : 16.f * std::tanh(value / 16.f); value = v * v; }
    reference<F>(blob.data() + f.down_off, f.d_row, ref_mid.data(), T, W, ref_y.data());
    compare(mid, ref_mid, "up+clamped_relu2 vs reconstructed FP64 dot");
    compare(y, ref_y, "down vs reconstructed FP64 dot");

#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::cpu_avx2_ok()) {
        std::vector<float> scalar(W), avx(W);
        cpu::h64_rotate_act_scalar<W>(x.data(), scalar.data());
        cpu::h64_rotate_act_avx2(x.data(), avx.data(), W);
        require(std::memcmp(scalar.data(), avx.data(), W * sizeof(float)) == 0, "AVX2 activation bits");
        std::vector<float> scalar_down(F), avx_down(F);
        cpu::h64_rotate_act_scalar<F>(mid.data(), scalar_down.data());
        cpu::h64_rotate_act_avx2(mid.data(), avx_down.data(), F);
        require(std::memcmp(scalar_down.data(), avx_down.data(), F * sizeof(float)) == 0, "AVX2 hidden bits");
        std::vector<float> scalar_rows(T * W), avx_rows(T * W);
        float* sp[T]; float* ap[T];
        for (int t = 0; t < T; ++t) { sp[t] = scalar_rows.data() + t * W; ap[t] = avx_rows.data() + t * W; }
        cpu::h64_rotated_rows_scalar<F>(blob.data() + f.down_off, f.d_row, hs, T, sp, 0, W);
        for (int nt = 1; nt <= T; ++nt) {
            std::fill(avx_rows.begin(), avx_rows.end(), 0.f);
            cpu::h64_rotated_rows_avx2(blob.data() + f.down_off, f.d_row, F, hs, nt, ap, 0, W);
            const auto used = nt * W;
            compare({avx_rows.begin(), avx_rows.begin() + used},
                    {scalar_rows.begin(), scalar_rows.begin() + used}, "AVX2 vs scalar rotated down");
            require(std::all_of(avx_rows.begin() + used, avx_rows.end(), [](float v) { return v == 0.f; }),
                    "AVX2 wrote past active tokens");
        }
    }
#endif

    // Per-token and arbitrary row partitions retain exactly the same bits.
    std::vector<float> split_mid(F), split_y(W);
    float* mp = split_mid.data(); float* yp = split_y.data();
    for (int t = 0; t < T; ++t) {
        cpu::native_gu_rows(f, blob.data(), acts + t, 1, &mp, 0, 17);
        cpu::native_gu_rows(f, blob.data(), acts + t, 1, &mp, 17, F);
        cpu::native_down_rows(f, blob.data(), hs + t, 1, &yp, 0, 43);
        cpu::native_down_rows(f, blob.data(), hs + t, 1, &yp, 43, W);
        require(!std::memcmp(mp, mids[t], F * sizeof(float)), "up batch/partition invariance");
        require(!std::memcmp(yp, ys[t], W * sizeof(float)), "down batch/partition invariance");
    }
    cpu::native_gu_rows(f, nullptr, nullptr, 0, nullptr, 0, F);
    cpu::native_down_rows(f, nullptr, nullptr, 0, nullptr, 0, W);
    for (size_t offset : {size_t(0), f.down_off}) {
        const uint8_t saved = blob[offset + 1];
        blob[offset + 1] = 0;
        if (offset == 0) cpu::native_gu_rows(f, blob.data(), acts, 1, mids, 0, 1);
        else cpu::native_down_rows(f, blob.data(), hs, 1, ys, 0, 1);
        require(std::isnan(offset == 0 ? mids[0][0] : ys[0][0]), "invalid scale must propagate NaN");
        blob[offset + 1] = saved;
    }

    if (argc > 1 && std::string(argv[1]) == "--bench") {
        // Ten distinct blobs represent actual routed host misses. This measures
        // only expert compute; it makes no end-to-end or memory-traffic claim.
        std::vector<std::vector<uint8_t>> experts(10, blob);
        for (int nt : {1, T}) {
            const auto start = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 3; ++rep)
                for (const auto& expert : experts) {
                    cpu::native_gu_rows(f, expert.data(), acts, nt, mids, 0, F);
                    for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, mids[t], hq.data() + t * F);
                    cpu::native_down_rows(f, expert.data(), hs, nt, ys, 0, W);
                }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 3.;
            std::printf("CPU Nano H64 ten host experts x %d tokens: %.3f ms, %.3f MB compressed weights per pass\n",
                        nt, ms, 10. * double(f.bytes) / 1.e6);
        }
    }
    std::printf("Nano H64 CPU parity passed\n");
    return 0;
}
