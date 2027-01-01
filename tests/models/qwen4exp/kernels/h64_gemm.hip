// Real expert projections, compared to the generic split-K path and CPU FP64.
// Pass --bench to measure alternating launches with hot and rotating weights.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
void check(hipError_t status, const char* expr, int line) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, line, expr, hipGetErrorString(status));
        std::exit(2);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

template <typename T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CHECK(hipMalloc((void**) &p, n * sizeof(T))); }
    ~Device() { CHECK(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// Deterministic binary16 values with random signs, normal exponents 3..14
// and 10 random fraction bits, plus signed zeros. No device converters.
std::vector<uint16_t> inputs(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> data(n);
    for (auto& h : data) {
        const uint32_t v = rng();
        const int e = int(v >> 16) % 12 + 3;
        h = (uint16_t) ((v & 0x8000) | ((v & 0x3c00) == 0 ? 0 : (e << 10) | (v & 0x3ff)));
    }
    return data;
}

double exact_half(uint16_t h) {
    if ((h & 0x7fff) == 0) return 0.0;
    const int e = (h >> 10) & 31;
    const int significand = 1024 + (h & 1023);
    return std::ldexp((h & 0x8000) ? -significand : significand, e - 25);
}

uint32_t bits(float x) {
    uint32_t v;
    std::memcpy(&v, &x, sizeof(v));
    return v;
}

struct Error {
    double absolute = 0.0, relative = 0.0;
    void update(double x, double ref) {
        const double err = std::abs(x - ref);
        absolute = std::max(absolute, err);
        relative = std::max(relative, err / std::max(std::abs(ref), 1.0e-30));
    }
};

template <int N, int K, int SK>
struct Case {
    static_assert(N * SK == 8192);
    static constexpr int elements = 32 * N + 128;
    static constexpr int weights = N * K;
    static constexpr int copies = (128 << 20) / (weights * sizeof(uint16_t));
    Device<uint16_t> x{32 * K}, w{copies * weights};
    Device<float> old_y{elements}, new_y{elements};
    basalt::prefill::Gemm gemm;
    hipStream_t stream{};

    Case() {
        CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        std::string err;
        if (!gemm.init(stream, 1024, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            std::exit(1);
        }
    }
    ~Case() {
        CHECK(hipStreamDestroy(stream));
    }

    void baseline(int t, const uint16_t* weight) {
        gemm.f16(x.p, weight, old_y.p, t, N, K);
    }

    void candidate(int t, const uint16_t* weight) {
        gemm.f16_expert(x.p, weight, new_y.p, t, N, K, true);
    }

    bool verify() {
        const auto hx = inputs(32 * K, N + 111);
        const auto hw = inputs(weights, K + 234);
        std::vector<double> dx(hx.size()), dw(hw.size()), ref(32 * N), scale(32 * N);
        std::transform(hx.begin(), hx.end(), dx.begin(), exact_half);
        std::transform(hw.begin(), hw.end(), dw.begin(), exact_half);
        for (int r = 0; r < 32; ++r) {
            for (int n = 0; n < N; ++n) {
                double sum = 0.0, abs_sum = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double v = dx[r * K + k] * dw[n * K + k];
                    sum += v;
                    abs_sum += std::abs(v);
                }
                ref[r * N + n] = sum;
                scale[r * N + n] = abs_sum;
            }
        }
        CHECK(hipMemcpyAsync(w.p, hw.data(), weights * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
        std::vector<float> a(elements), b(elements), fixed(32 * N);
        std::vector<uint16_t> ordered(32 * K);
        Error vs_old, vs_ref, old_ref;
        size_t tested = 0;
        double max_scaled = 0.0;
        // First establish the full-width reference. Then move token 0 to
        // position t-1 for every t. Additional rotations move all tokens
        // through all 32 positions across both tiles.
        for (int pass = 0; pass <= 63; ++pass) {
            const int t = pass == 0 ? 32 : std::min(pass, 32);
            const int shift = pass == 0 ? 0 : ((33 - pass) & 31);
            for (int r = 0; r < t; ++r)
                std::copy_n(&hx[((r + shift) & 31) * K], K, &ordered[r * K]);
            CHECK(hipMemcpyAsync(x.p, ordered.data(), t * K * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            CHECK(hipMemsetAsync(old_y.p, 0xff, elements * sizeof(float), stream));
            CHECK(hipMemsetAsync(new_y.p, 0xff, elements * sizeof(float), stream));
            baseline(t, w.p);
            candidate(t, w.p);
            CHECK(hipGetLastError());
            CHECK(hipMemcpyAsync(a.data(), old_y.p, elements * sizeof(float), hipMemcpyDeviceToHost, stream));
            CHECK(hipMemcpyAsync(b.data(), new_y.p, elements * sizeof(float), hipMemcpyDeviceToHost, stream));
            CHECK(hipStreamSynchronize(stream));
            if (pass == 0) std::copy_n(a.data(), 32 * N, fixed.data());
            for (int idx = 0; idx < t * N; ++idx) {
                const int ref_idx = (idx + shift * N) % (32 * N);
                if (!std::isfinite(a[idx]) || !std::isfinite(b[idx]) || bits(a[idx]) != bits(b[idx]) ||
                    bits(b[idx]) != bits(fixed[ref_idx])) {
                    std::fprintf(stderr, "mismatch N=%d K=%d t=%d shift=%d row=%d col=%d old=%08x new=%08x full=%08x ref=%.12g\n",
                                 N, K, t, shift, idx / N, idx % N, bits(a[idx]), bits(b[idx]), bits(fixed[ref_idx]), ref[ref_idx]);
                    return false;
                }
                vs_old.update(b[idx], a[idx]);
                vs_ref.update(b[idx], ref[ref_idx]);
                old_ref.update(a[idx], ref[ref_idx]);
                const double scaled = std::abs(b[idx] - ref[ref_idx]) / std::max(scale[ref_idx], 1.0e-30);
                max_scaled = std::max(max_scaled, scaled);
                ++tested;
            }
            for (int idx = t * N; idx < elements; ++idx) {
                if (bits(a[idx]) != 0xffffffffu || bits(b[idx]) != 0xffffffffu) {
                    std::fprintf(stderr, "out-of-range write N=%d K=%d t=%d idx=%d\n", N, K, t, idx);
                    return false;
                }
            }
        }
        std::printf("parity N=%d K=%d SK=%d T=1..32 compared=%zu old_abs=%.8g old_rel=%.8g double_abs=%.8g double_rel=%.8g "
                    "old_double_abs=%.8g old_double_rel=%.8g max_abs_over_sum_abs=%.8g\n",
                    N, K, SK, tested, vs_old.absolute, vs_old.relative, vs_ref.absolute, vs_ref.relative,
                    old_ref.absolute, old_ref.relative, max_scaled);
        if (max_scaled > 1e-5) {
            std::fprintf(stderr, "FP64 error bound exceeded N=%d K=%d scaled=%.8g\n", N, K, max_scaled);
            return false;
        }
        return true;
    }

    double time_us(int t, int ring, bool use_new) {
        // Include host submission and wait for completion. HIP event
        // timestamps can undercount a long sequence of short launches.
        constexpr int reps = 1024;
        CHECK(hipStreamSynchronize(stream));
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            const uint16_t* weight = w.p + (i % ring) * weights;
            if (use_new) candidate(t, weight);
            else baseline(t, weight);
        }
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(stream));
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        return std::chrono::duration<double, std::micro>(elapsed).count() / reps;
    }

    void bench() {
        for (int i = 1; i < copies; ++i)
            CHECK(hipMemcpyAsync(w.p + i * weights, w.p, weights * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream));
        for (int ring : {1, copies}) {
            for (int t : {1, 4, 8, 12, 16, 17, 24, 32}) {
                for (int i = 0; i < 64; ++i) {
                    baseline(t, w.p + (i % ring) * weights);
                    candidate(t, w.p + (i % ring) * weights);
                }
                CHECK(hipGetLastError());
                CHECK(hipStreamSynchronize(stream));
                const double a1 = time_us(t, ring, false);
                const double b1 = time_us(t, ring, true);
                const double b2 = time_us(t, ring, true);
                const double a2 = time_us(t, ring, false);
                const double a = 0.5 * (a1 + a2), b = 0.5 * (b1 + b2);
                const double tflops_us = 2.0 * t * N * K / 1e6;
                const double gb_us = (2.0 * (weights + t * K) + 4.0 * t * N) / 1e3;
                std::printf("N=%d K=%d T=%2d ring=%2d ABBA_us=[%.3f %.3f %.3f %.3f] old_us=%.3f new_us=%.3f speedup=%.3fx "
                            "useful_TFLOPs=%.3f/%.3f useful_GBs=%.1f/%.1f\n",
                            N, K, t, ring, a1, b1, b2, a2, a, b, a / b, tflops_us / a, tflops_us / b, gb_us / a, gb_us / b);
            }
        }
    }
};

template <int N, int K, int SK>
bool run(bool bench) {
    Case<N, K, SK> test;
    if (!test.verify()) return false;
    if (bench) test.bench();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    hipDeviceProp_t prop{};
    int device = 0, runtime = 0;
    CHECK(hipGetDevice(&device));
    CHECK(hipGetDeviceProperties(&prop, device));
    CHECK(hipRuntimeGetVersion(&runtime));
    std::printf("device=%s arch=%s wave=%d runtime=%d\n", prop.name, prop.gcnArchName, prop.warpSize, runtime);
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0 || prop.warpSize != 32) {
        std::fprintf(stderr, "gfx1201 wave32 required\n");
        return 2;
    }
    return run<1024, 2048, 8>(bench) && run<2048, 512, 4>(bench) ? 0 : 1;
}
