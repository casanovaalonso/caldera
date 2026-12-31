// Full expert parity against a scalar, serial decoder of the original file.
// Usage: mtp_u2_parity [bank.bin]    (no argument uses generated experts).
#include "basalt/models/qwen4exp/kernels/mtp_u2.hpp"
#include "basalt/gpu/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

namespace {
using namespace basalt::kernels::mtp_u2;
constexpr int top = 8, max_t = 4;
constexpr int entries = max_t * top;

#define CHECK(call) do { \
    const auto rc = (call); \
    if (rc != hipSuccess) { \
        std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(rc)); \
        std::exit(1); \
    } \
} while (false)

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

std::vector<uint8_t> read_bank(const char* path) {
    if (path) {
        std::ifstream src(path, std::ios::binary | std::ios::ate);
        const auto n = static_cast<std::streamoff>(src.tellg());
        require(n > 0 && n <= 256 * stride && n % stride == 0, "Invalid expert file size");
        std::vector<uint8_t> bytes(n);
        src.seekg(0);
        require(bool(src.read(reinterpret_cast<char*>(bytes.data()), n)), "Cannot read expert bank");
        return bytes;
    }
    std::mt19937 rng(238);
    std::vector<uint8_t> bytes(top * stride);
    for (auto& b : bytes) b = uint8_t(rng());
    for (unsigned base = 0; base < bytes.size(); base += stride) {
        for (unsigned m = 0; m < 2; ++m) {
            unsigned begin = m ? gu_bytes + 262144 : 524288;
            unsigned end = m ? stride : gu_bytes;
            for (unsigned j = begin; j < end; j += 4) {
                const float v = float(1 + rng() % 1000) * 0.000004f;
                std::memcpy(bytes.data() + base + j, &v, 4);
            }
        }
    }
    return bytes;
}

int mad(unsigned state) {
    unsigned code = state * 0xB5297Bu + 0x2545F491u;
    int sum = 0;
    for (int j = 0; j < 4; ++j) {
        sum += code & 63;
        code >>= 8;
    }
    return sum - 126;
}

template <int K, int N>
void cpu_project(const uint8_t* src, const double* x, double* y) {
    double v[K];
    std::copy(x, x + K, v);
    for (int h = 1; h < 128; h *= 2) {
        for (int i = 0; i < K; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                double a = v[i+j], b = v[i+j+h];
                v[i+j] = a + b;
                v[i+j+h] = a - b;
            }
        }
    }
    for (int first = 0; first < N; first += 128) {
        unsigned state[K] = {};
        for (int offset = -8; offset < 128; ++offset) {
            int row = first + ((offset + 128) % 128);
            double result = 0;
            for (int col = 0; col < K; col += 128) {
                float scale;
                std::memcpy(&scale, src + N*K/4 + (row*(K/128) + col/128)*4, 4);
                double dot = 0;
                for (int k = col; k < col + 128; ++k) {
                    const unsigned c = (src[row*(K/4) + k/4] >> (2*(k%4))) & 3;
                    state[k] = (state[k] * 4 + c) % 32768;
                    dot += mad(state[k]) * v[k];
                }
                result += dot * scale;
            }
            if (offset >= 0) y[row] = result / 128;
        }
    }
}

void cpu_expert(const uint8_t* expert, const float* in, double* out) {
    double x[2048], z[1024];
    std::copy(in, in + 2048, x);
    cpu_project<2048, 1024>(expert, x, z);
    for (int j = 0; j < 512; ++j) z[j] = z[j] * z[j + 512] / (1 + std::exp(-z[j]));
    cpu_project<512, 2048>(expert + gu_bytes, z, out);
}

template <typename T>
T* alloc(size_t n) {
    void* p = nullptr;
    CHECK(hipMalloc(&p, sizeof(T)*n));
    return static_cast<T*>(p);
}
} // namespace

int main(int argc, char** argv) {
    require(argc <= 2, "Usage: mtp_u2_parity [bank.bin]");
    auto bytes = read_bank(argc > 1 ? argv[1] : nullptr);
    int experts = int(bytes.size() / stride);
    for (int i = 0; i < experts; ++i)
        require(valid_scales(bytes.data() + stride*i), "Invalid U2 expert scales");
    auto bad = std::vector<uint8_t>(bytes.begin(), bytes.begin() + stride);
    for (unsigned pos : {524288u, gu_bytes - 4, gu_bytes + 262144, stride - 4}) {
        for (uint32_t bits : {0u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xbf800000u}) {
            std::memcpy(bad.data() + pos, &bits, 4);
            require(!valid_scales(bad.data()), "Invalid U2 scale accepted");
        }
        std::memcpy(bad.data() + pos, bytes.data() + pos, 4);
    }
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::fprintf(stderr, "U2 device 0: %s (%s) warp=%d\n", prop.name, prop.gcnArchName, prop.warpSize);
    require(prop.warpSize == 32, "U2 requires a wave32 GPU");
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto* bank = alloc<uint8_t>(bytes.size());
    auto* ids = alloc<int32_t>(entries);
    auto* x = alloc<float>(max_t * 2048);
    auto* out = alloc<float>(entries * 2048);
    auto* work = alloc<uint8_t>(scratch(max_t, top));
    CHECK(hipMemcpy(bank, bytes.data(), bytes.size(), hipMemcpyHostToDevice));
    require(pack(bank, experts), "U2 pack failed");
    std::mt19937 rng(57);
    std::vector<float> input(max_t * 2048), batch(entries * 2048), small(entries * 2048);
    for (auto& v : input) v = (int(rng() % 65536) - 32768) / 16384.0f;
    CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
    double max_abs = 0, max_ratio = 0;
    int checked = 0;
    for (int base = 0; base < experts; base += entries) {
        int32_t routes[entries];
        for (int i = 0; i < entries; ++i) routes[i] = (base + i) % experts;
        CHECK(hipMemcpy(ids, routes, sizeof(routes), hipMemcpyHostToDevice));
        CHECK(hipMemsetAsync(out, 0xff, batch.size() * sizeof(float), stream));
        forward(bank, ids, max_t, top, x, work, out, stream);
        CHECK(hipMemcpyAsync(batch.data(), out, batch.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        CHECK(hipStreamSynchronize(stream));
        for (int t : {1, 2}) {
            CHECK(hipMemsetAsync(out, 0xff, batch.size() * sizeof(float), stream));
            for (int j = 0; j < max_t; j += t)
                forward(bank, ids + j*top, t, top, x + j*2048, work, out + j*top*2048, stream);
            CHECK(hipMemcpyAsync(small.data(), out, small.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            CHECK(hipStreamSynchronize(stream));
            require(batch == small, "U2 output changed across batch widths");
        }
        for (int i = 0; i < entries; ++i) {
            double ref[2048];
            cpu_expert(bytes.data() + routes[i]*stride, input.data() + (i/top)*2048, ref);
            double err = 0, peak = 0;
            for (int j = 0; j < 2048; ++j) {
                double actual = batch[i*2048+j];
                require(std::isfinite(ref[j]) && std::isfinite(actual), "Nonfinite result");
                err = std::max(err, std::abs(actual - ref[j]));
                peak = std::max(peak, std::abs(ref[j]));
            }
            if (!(peak > 0 && err <= peak * 5e-5)) {
                std::fprintf(stderr, "U2 mismatch expert=%d abs=%.9g peak=%.9g\n", routes[i], err, peak);
                return 1;
            }
            max_abs = std::max(max_abs, err);
            max_ratio = std::max(max_ratio, err / peak);
            ++checked;
        }
    }
    std::printf("U2 L15 PASS experts=%d routes=%d T=1,2,4 max_abs=%.9g max_abs_over_peak=%.9g\n",
                experts, checked, max_abs, max_ratio);
    hipEvent_t start, end;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&end));
    for (int t : {1, 2, 4}) {
        constexpr int reps = 100;
        for (int i = 0; i < 10; ++i) forward(bank, ids, t, top, x, work, out, stream);
        CHECK(hipEventRecord(start, stream));
        for (int i = 0; i < reps; ++i) forward(bank, ids, t, top, x, work, out, stream);
        CHECK(hipEventRecord(end, stream));
        CHECK(hipEventSynchronize(end));
        float ms = 0;
        CHECK(hipEventElapsedTime(&ms, start, end));
        const double us = 1000.0 * ms / reps;
        const double logical_gbs = t * top * stride / (1e3 * us);
        std::printf("U2 L15 repeated-routes T=%d top=%d GPU_us=%.3f logical_GBps=%.2f\n",
                    t, top, us, logical_gbs);
    }
    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(end));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(bank));
    CHECK(hipFree(ids));
    CHECK(hipFree(x));
    CHECK(hipFree(out));
    CHECK(hipFree(work));
    return 0;
}
