// tests/kernels/flash_next_i8_parity.cpp - HIP int8-row MMVQ and fused SwiGLU-down parity for Flash-Next shapes
// (K=640 partial-512 step and K=2560, 1..8 columns), plus negative control on the larger tiled path.
#include "basalt/kernels/native_mmvq.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kNativeI8Row = 1001;

double h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (1024 + m), e - 25);
    return (h >> 15) ? -v : v;
}

std::vector<uint8_t> make_i8row_weights(int n_in, int n_out, std::mt19937& rng) {
    const std::size_t bytes = basalt::kernels::native_mmvq_weight_bytes(kNativeI8Row, n_in, n_out);
    std::vector<uint8_t> w(bytes);
    for (std::size_t i = 0; i < (std::size_t) n_out * n_in; ++i) w[i] = (uint8_t) (rng() & 0xff);
    std::normal_distribution<float> sd(0.01f, 0.002f);
    for (int r = 0; r < n_out; ++r) {
        const float v = sd(rng);
        std::memcpy(&w[(std::size_t) n_out * n_in + (std::size_t) r * 4], &v, 4);
    }
    return w;
}

std::vector<double> cpu_i8row_ref(const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq, int n_in, int n_out,
                                  int ncols) {
    const int nb = n_in / 32;
    const std::size_t qcol = (std::size_t) nb * 36;
    std::vector<double> y((std::size_t) ncols * n_out);
    for (int c = 0; c < ncols; ++c) {
        for (int r = 0; r < n_out; ++r) {
            float rs = 0.0f;
            std::memcpy(&rs, &w[(std::size_t) n_out * n_in + (std::size_t) r * 4], 4);
            double sum = 0.0;
            for (int b = 0; b < nb; ++b) {
                const int8_t* wr = reinterpret_cast<const int8_t*>(&w[(std::size_t) r * n_in + (std::size_t) b * 32]);
                const uint8_t* xb = &xq[(std::size_t) c * qcol + (std::size_t) b * 36];
                uint16_t dxh = 0;
                std::memcpy(&dxh, xb, 2);
                long dot = 0;
                for (int k = 0; k < 32; ++k) dot += (long) wr[k] * (int8_t) xb[4 + k];
                sum += h2f(dxh) * (double) dot;
            }
            y[(std::size_t) c * n_out + r] = sum * (double) rs;
        }
    }
    return y;
}

bool check_rms(const char* label, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double sd = 0.0, sr = 0.0, maxd = 0.0;
    long long nonfinite = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfinite;
        const double d = std::fabs((double) got[i] - ref[i]);
        maxd = std::max(maxd, d);
        sd += d * d;
        sr += ref[i] * ref[i];
    }
    const double rms = std::sqrt(sd / std::max(sr, 1e-300));
    const bool ok = nonfinite == 0 && rms < tol;
    std::printf("%-36s max|d|=%.3e rms=%.3e %s\n", label, maxd, rms, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_i8row_shape(int n_in, int n_out, cudaStream_t s) {
    constexpr int kMaxC = 8;
    std::mt19937 rng(1234u + (unsigned) n_in * 17u + (unsigned) n_out);
    const std::vector<uint8_t> w = make_i8row_weights(n_in, n_out, rng);
    std::vector<float> gate((std::size_t) kMaxC * n_in), up(gate.size()), x(gate.size());
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : gate) v = nd(rng);
    for (auto& v : up) v = nd(rng);
    for (auto& v : x) v = nd(rng);

    const std::size_t qbytes = basalt::kernels::native_q8_1_bytes(n_in, kMaxC);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *dg = nullptr, *du = nullptr, *y = nullptr, *y_unfused = nullptr;
    if (cudaMalloc(&dw, w.size()) != cudaSuccess || cudaMalloc(&xq, qbytes) != cudaSuccess ||
        cudaMalloc(&dx, x.size() * 4) != cudaSuccess || cudaMalloc(&dg, gate.size() * 4) != cudaSuccess ||
        cudaMalloc(&du, up.size() * 4) != cudaSuccess || cudaMalloc(&y, (std::size_t) kMaxC * n_out * 4) != cudaSuccess ||
        cudaMalloc(&y_unfused, (std::size_t) kMaxC * n_out * 4) != cudaSuccess)
        return false;

    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, up.data(), up.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    basalt::kernels::native_quantize_q8_1(dx, xq, n_in, kMaxC, s);
    cudaStreamSynchronize(s);
    std::vector<uint8_t> xh(qbytes);
    cudaMemcpy(xh.data(), xq, qbytes, cudaMemcpyDeviceToHost);

    bool ok = true;
    for (int ncols = 1; ncols <= kMaxC; ++ncols) {
        std::vector<double> ref = cpu_i8row_ref(w, xh, n_in, n_out, ncols);
        std::vector<float> got((std::size_t) ncols * n_out);

        cudaMemsetAsync(y, 0xff, got.size() * 4, s);
        basalt::kernels::native_i8row_mmvq(dw, xq, y, n_in, n_out, ncols, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "i8row_mmvq K=%d N=%d C=%d", n_in, n_out, ncols);
        ok = check_rms(lbl, got, ref, 1e-5) && ok;

        // Also test launch_q8p_chain path via native_i8row_mmvq_segments when K%256==0 or C<=3 (or C<=8 on gfx12)
        int major = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        if (n_in % 256 == 0 || ncols <= (major == 12 ? 8 : 3)) {
            basalt::kernels::Q80Segments seg{};
            seg.n = 1;
            seg.row0[0] = 0;
            seg.n_out[0] = n_out;
            seg.x[0] = xq;
            seg.y[0] = y;
            cudaMemsetAsync(y, 0xff, got.size() * 4, s);
            basalt::kernels::native_i8row_mmvq_segments(dw, n_out, seg, n_in, ncols, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
            std::snprintf(lbl, sizeof(lbl), "q8p_seg    K=%d N=%d C=%d", n_in, n_out, ncols);
            ok = check_rms(lbl, got, ref, 1e-5) && ok;
        }

        // Fused SwiGLU-down vs unfused native_swiglu_quantize_q8_1 + native_i8row_mmvq
        if (basalt::kernels::native_i8row_swiglu_down_supported(n_in, ncols, dw)) {
            cudaMemsetAsync(y, 0xff, got.size() * 4, s);
            cudaMemsetAsync(y_unfused, 0xaa, got.size() * 4, s);
            basalt::kernels::native_i8row_swiglu_down(dg, du, dw, y, n_in, n_out, ncols, s);
            basalt::kernels::native_swiglu_quantize_q8_1(dg, du, xq, n_in, ncols, s);
            basalt::kernels::native_i8row_mmvq(dw, xq, y_unfused, n_in, n_out, ncols, s);
            cudaStreamSynchronize(s);
            std::vector<float> unf(got.size());
            cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(unf.data(), y_unfused, unf.size() * 4, cudaMemcpyDeviceToHost);
            long long diff = 0;
            for (std::size_t i = 0; i < got.size(); ++i)
                if (std::memcmp(&got[i], &unf[i], 4) != 0) ++diff;
            const bool sw_ok = (diff == 0);
            std::printf("swiglu_down K=%d N=%d C=%d bitwise=%s (%lld diff) %s\n", n_in, n_out, ncols,
                        sw_ok ? "yes" : "NO", diff, sw_ok ? "PASS" : "FAIL");
            ok = ok && sw_ok;

            // Restore xq for remaining iterations
            basalt::kernels::native_quantize_q8_1(dx, xq, n_in, kMaxC, s);
            cudaStreamSynchronize(s);
        }
    }

    // Negative control: K=640 with ncols=9 (>8) hits the larger tiled path which still requires K%256==0
    if (n_in == 640) {
        bool threw = false;
        try {
            basalt::kernels::native_i8row_mmvq(dw, xq, y, n_in, n_out, 9, s);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        std::printf("K=640 ncols=9 tiled-path rejection: %s\n", threw ? "PASS" : "FAIL");
        ok = ok && threw;
    }

    cudaFree(dw);
    cudaFree(xq);
    cudaFree(dx);
    cudaFree(dg);
    cudaFree(du);
    cudaFree(y);
    cudaFree(y_unfused);
    (void) qcol;
    return ok;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);

    bool ok = true;
    ok = test_i8row_shape(640, 2560, s) && ok;
    ok = test_i8row_shape(2560, 1024, s) && ok;

    cudaStreamDestroy(s);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
