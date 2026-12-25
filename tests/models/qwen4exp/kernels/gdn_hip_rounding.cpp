// tests/models/qwen4exp/kernels/gdn_hip_rounding.cpp - HIP GDN q/k reduction rounding regression.
//
// Two nonzero SiLU outputs occupy lanes 0 and 16 of one warp. Their separately rounded squares sum to 4096;
// contracting either square into the first XOR reduction instead produces 4096 + 2^-11. The former has the
// exact reciprocal square root 1/64, making every expected q/k bit independent of a host math library.
#include "basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp"
#include "basalt/gpu/runtime.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(BASALT_BACKEND_HIP)
namespace {

using namespace basalt::kernels;
constexpr int S = 128, C = 3 * S, N = 2048;
constexpr float EPS = 1e-6f;

#define CK(call)                                                                                 \
    do {                                                                                         \
        const cudaError_t e = (call);                                                             \
        if (e != cudaSuccess) {                                                                   \
            std::printf("HIP %s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e));     \
            std::exit(1);                                                                         \
        }                                                                                        \
    } while (0)

template <typename T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(const std::vector<T>& values) {
        CK(cudaMalloc(&p, values.size() * sizeof(T)));
        CK(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { CK(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

bool parity() {
    const float x = std::bit_cast<float>(uint32_t{0x424418a2});
    const float y = std::bit_cast<float>(uint32_t{0x42249123});
    // Volatile stores pin FP32 rounding independently of the test translation unit's contraction mode.
    volatile float xx = x * x, yy = y * y;
    const float separate = xx + yy;
    const float fused_x = std::fma(x, x, static_cast<float>(yy));
    const float fused_y = std::fma(y, y, static_cast<float>(xx));
    volatile float with_eps = separate + EPS;
    if (separate != 4096.0f || with_eps != 4096.0f ||
        fused_x != 0x1.000002p+12f || fused_y != 0x1.000002p+12f) {
        std::printf("gdn_hip_rounding: invalid fixture: separate=%a fused=(%a,%a) eps=%a\n",
                    static_cast<double>(separate), static_cast<double>(fused_x),
                    static_cast<double>(fused_y), static_cast<double>(with_eps));
        return false;
    }

    std::vector<float> qkv(C, 0.0f), conv(C * 4, 0.0f), expected(2 * S, 0.0f);
    qkv[0] = x; qkv[16] = y;
    qkv[S] = y; qkv[S + 16] = x;
    for (int i = 0; i < C; ++i) conv[4 * i + 3] = 1.0f;
    // For these positive inputs, 1 + exp(-x) rounds to exactly 1 in FP32, so SiLU returns x unchanged.
    expected[0] = x * 0x1p-6f; expected[16] = y * 0x1p-6f;
    expected[S] = y * 0x1p-6f; expected[S + 16] = x * 0x1p-6f;

    Buffer<float> state(std::vector<float>(S * S + C * 3, 0.0f));
    Buffer<float> d_qkv(qkv), d_conv(conv), input(std::vector<float>(N, 0.0f));
    Buffer<uint16_t> wa(std::vector<uint16_t>(N, 0)), wb(std::vector<uint16_t>(N, 0));
    Buffer<float> dt(std::vector<float>(1, 0.0f)), ssm_a(std::vector<float>(1, 0.0f));
    Buffer<float> z(std::vector<float>(S, 0.0f)), gamma(std::vector<float>(S, 1.0f));
    Buffer<float> h(std::vector<float>(C, std::numeric_limits<float>::quiet_NaN()));
    Buffer<uint8_t> yq(std::vector<uint8_t>(4 * 36, 0));
    // Complete pageable uploads before the kernel, including the output sentinel.
    CK(cudaDeviceSynchronize());

    DecRecArgs a{};
    a.state = state.p; a.qkv = d_qkv.p; a.conv_w = d_conv.p; a.x = input.p;
    a.w_alpha = wa.p; a.w_beta = wb.p; a.dt = dt.p; a.ssm_a = ssm_a.p;
    a.z = z.p; a.gamma = gamma.p; a.h = h.p; a.yq = yq.p;
    a.C = C; a.n_embd = N; a.h_k = 1; a.h_v = 1;
    a.eps = EPS; a.single_in_place = false;
    if (!dec_gdn_rec_hip_supported(a, 1)) {
        std::printf("gdn_hip_rounding: fixture unexpectedly unsupported\n");
        return false;
    }
    dec_gdn_rec_hip(a, 1, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> observed(C);
    CK(cudaMemcpy(observed.data(), h.p, C * sizeof(float), cudaMemcpyDeviceToHost));

    int different = 0;
    for (int i = 0; i < 2 * S; ++i) {
        const uint32_t got = std::bit_cast<uint32_t>(observed[i]);
        const uint32_t want = std::bit_cast<uint32_t>(expected[i]);
        if (got != want) {
            if (different < 8)
                std::printf("gdn_hip_rounding: %s[%d] got=%a (0x%08x), expected=%a (0x%08x)\n",
                            i < S ? "q" : "k", i % S, static_cast<double>(observed[i]), got,
                            static_cast<double>(expected[i]), want);
            ++different;
        }
    }
    std::printf("gdn_hip_rounding: q/k different=%d/256; square sums separate=%a fused=%a\n",
                different, static_cast<double>(separate), static_cast<double>(fused_x));
    return different == 0;
}

}  // namespace
#endif

int main() {
#if !defined(BASALT_BACKEND_HIP)
    std::printf("gdn_hip_rounding: needs HIP\n");
    return 77;
#else
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev == 0) {
        std::printf("gdn_hip_rounding: no HIP device\n");
        return 77;
    }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    if (std::strncmp(p.gcnArchName, "gfx1201", 7) != 0) {
        std::printf("gdn_hip_rounding: needs gfx1201, found %s\n", p.gcnArchName);
        return 77;
    }
    CK(cudaSetDevice(0));
    const bool ok = parity();
    std::printf("gdn_hip_rounding: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
#endif
}
