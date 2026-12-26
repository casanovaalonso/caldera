// Real Nano geometry, standalone H64 GEMV and portable CPU reference parity.
// GPU work is opt-in by running this executable; --bench adds event timings.
#include "nano.h"
#include "circular.h"
#include <basalt/kernels/cpu/trellis_h64.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int width = 768, ff = 4096, matrix_bytes = 884736, guard = 16;
constexpr float sentinel = 12345.f;

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void check(hipError_t status) {
    require(status == hipSuccess, hipGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) {
        check(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    }
    ~Device() { if (p) check(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const T* src, size_t count, size_t offset = 0) {
        require(offset + count <= n, "upload range");
        check(hipMemcpy(p + offset, src, count * sizeof(T), hipMemcpyHostToDevice));
    }
    void read(T* dst, size_t count, size_t offset = 0) const {
        require(offset + count <= n, "read range");
        check(hipMemcpy(dst, p + offset, count * sizeof(T), hipMemcpyDeviceToHost));
    }
};

struct Error {
    double absolute = 0, relative = 0, squared = 0, energy = 0;
    void add(float ref, float actual) {
        const double err = std::abs(double(actual) - ref);
        absolute = std::max(absolute, err);
        if (ref != 0) relative = std::max(relative, err / std::abs(double(ref)));
        squared += err * err;
        energy += double(ref) * ref;
        if (!std::isfinite(actual) || err > 2e-4 + 1e-4 * std::abs(double(ref))) {
            std::fprintf(stderr, "reference=%.9g actual=%.9g abs=%.9g\n", ref, actual, err);
            require(false, "Nano FP32 parity tolerance");
        }
    }
    void report(const char* label) const {
        std::printf("%s max_abs=%.9g max_rel=%.9g relative_l2=%.9g\n", label, absolute,
                    relative, energy ? std::sqrt(squared / energy) : 0.);
    }
};

template<unsigned Width>
std::vector<float> decode(const unsigned char* blob, unsigned rows) {
    std::vector<float> result(size_t(rows) * Width);
    float row[Width];
    for (unsigned r = 0; r < rows; ++r) {
        basalt::kernels::cpu::h64_decode_row_scalar<Width>(blob + size_t(r) * Width / 64 * 18, row);
        std::copy(row, row + Width, result.begin() + size_t(r) * Width);
    }
    return result;
}

__global__ void activation(float* x, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float limited = 16.f * tanhf(x[i] * 0.0625f);
        const float positive = isnan(limited) ? limited : fmaxf(limited, 0.f);
        x[i] = positive * positive;
    }
}

struct Fixture {
    std::vector<unsigned char> packed = std::vector<unsigned char>(2 * matrix_bytes);
    std::vector<float> profiles = std::vector<float>(4 * width);
    std::vector<float> reference = std::vector<float>(4 * width);
    std::vector<float> standalone = std::vector<float>(4 * width);
    Device<unsigned char> weights{2 * matrix_bytes};
    Device<float> table{4096};
    std::array<std::vector<float>, 4> invariant;

    Fixture() {
        std::mt19937 rng(20261226);
        for (size_t i = 0; i < packed.size(); i += 18) {
            packed[i] = 0;
            packed[i + 1] = 0x24; // 1/64, exactly representable binary16.
            for (int j = 2; j < 18; ++j) packed[i + j] = uint8_t(rng());
        }
        std::uniform_real_distribution<float> distribution(-1.f, 1.f);
        const float magnitudes[4] = {1.f, 0.f, 20.f, .125f};
        for (int t = 0; t < 4; ++t)
            for (int i = 0; i < width; ++i) profiles[t * width + i] = distribution(rng) * magnitudes[t];
        weights.upload(packed.data(), packed.size());
        table.upload(basalt::kernels::cpu::h64_levels, 4096);
        cpu_reference();
        standalone_reference();
    }

    void cpu_reference() {
        const auto up = decode<width>(packed.data(), ff);
        const auto down = decode<ff>(packed.data() + matrix_bytes, width);
        std::vector<float> hidden(ff);
        for (int t = 0; t < 4; ++t) {
            for (int r = 0; r < ff; ++r) {
                double sum = 0;
                for (int c = 0; c < width; ++c) sum += double(up[size_t(r) * width + c]) * profiles[t * width + c];
                // Public GEMV rounds its double dot to FP32 before activation.
                const double limited = 16. * std::tanh(double(float(sum)) / 16.);
                const double positive = std::max(limited, 0.);
                hidden[r] = float(positive * positive);
            }
            for (int r = 0; r < width; ++r) {
                double sum = 0;
                for (int c = 0; c < ff; ++c) sum += double(down[size_t(r) * ff + c]) * hidden[c];
                reference[t * width + r] = float(sum);
            }
        }
    }

    void standalone_reference() {
        Device<float> input(width), mid(ff), out(width);
        Device<unsigned> invalid(1);
        Error error;
        for (int t = 0; t < 4; ++t) {
            input.upload(profiles.data() + t * width, width);
            check(hipMemset(invalid.p, 0, sizeof(unsigned)));
            check(trellis_h64::gemv(weights.p, table.p, ff, width, input.p, mid.p, invalid.p, nullptr));
            activation<<<ff / 256, 256>>>(mid.p, ff);
            check(hipGetLastError());
            check(trellis_h64::gemv(weights.p + matrix_bytes, table.p, width, ff, mid.p, out.p, invalid.p, nullptr));
            out.read(standalone.data() + t * width, width);
            unsigned flag;
            invalid.read(&flag, 1);
            require(!flag, "standalone invalid scale");
            for (int r = 0; r < width; ++r) error.add(reference[t * width + r], standalone[t * width + r]);
        }
        error.report("standalone_GEMV_vs_CPU_double");
    }

    // The CPU and GPU share only the existing scalar format decoder/table;
    // grouped order, nonlinear evaluation and the new transformed dots differ.
    void run(int tokens, int top_k, bool all_groups = false, bool bench = false) {
        const int entries = tokens * top_k;
        const int groups = all_groups ? 512 : 3;
        std::vector<unsigned long long> addresses(groups, reinterpret_cast<unsigned long long>(weights.p));
        std::vector<int32_t> starts(groups + 1), destinations(entries), token(entries);
        const int used = all_groups ? entries : entries - 2;
        for (int g = 0; g <= groups; ++g) starts[g] = g * used / groups;
        if (!all_groups) addresses[1] = 0; // Defensive null-group support; normal planner omits it.
        for (int e = 0; e < entries; ++e) {
            destinations[e] = e * 17 % entries; // Permutation: all test entry counts are coprime to 17.
            token[e] = (e * 7) % tokens;
        }
        std::vector<float> input(size_t(tokens) * width), result(size_t(entries) * width + guard, sentinel);
        for (int t = 0; t < tokens; ++t)
            std::copy_n(profiles.data() + (t % 4) * width, width, input.data() + size_t(t) * width);
        Device<unsigned long long> ptr(groups);
        Device<int32_t> first(groups + 1), count(1), dst(entries), tok(entries);
        Device<float> x(input.size()), scratch(size_t(entries) * trellis_h64::nano_scratch_floats_per_entry + guard);
        Device<float> output(result.size());
        ptr.upload(addresses.data(), groups); first.upload(starts.data(), groups + 1);
        count.upload(&groups, 1); dst.upload(destinations.data(), entries); tok.upload(token.data(), entries);
        x.upload(input.data(), input.size()); output.upload(result.data(), result.size());
        std::array<float, guard> fence;
        fence.fill(sentinel);
        scratch.upload(fence.data(), guard, scratch.n - guard);
        auto launch = [&] {
            return trellis_h64::nano_grouped(ptr.p, first.p, count.p, dst.p, tok.p, groups,
                                             entries, x.p, scratch.p, output.p, nullptr);
        };
        check(launch());
        output.read(result.data(), result.size());
        std::array<float, guard> actual_fence;
        scratch.read(actual_fence.data(), guard, scratch.n - guard);
        require(actual_fence == fence, "scratch fence overwritten");
        require(std::all_of(result.end() - guard, result.end(), [](float v) { return v == sentinel; }), "output fence overwritten");
        std::vector<bool> written(entries, false);
        Error cpu_error, baseline_error;
        for (int g = 0; g < groups; ++g) {
            if (!addresses[g]) continue;
            for (int e = starts[g]; e < starts[g + 1]; ++e) {
                const int d = destinations[e], profile = token[e] % 4;
                written[d] = true;
                const float* actual = result.data() + size_t(d) * width;
                for (int r = 0; r < width; ++r) {
                    cpu_error.add(reference[profile * width + r], actual[r]);
                    baseline_error.add(standalone[profile * width + r], actual[r]);
                }
                if (invariant[profile].empty()) invariant[profile].assign(actual, actual + width);
                else require(!std::memcmp(invariant[profile].data(), actual, width * sizeof(float)), "batch/window/position changed output bits");
            }
        }
        for (int d = 0; d < entries; ++d)
            if (!written[d]) require(std::all_of(result.begin() + size_t(d) * width, result.begin() + size_t(d + 1) * width,
                                               [](float v) { return v == 0.f; }), "CPU/missing destination is not zero");
        std::printf("tokens=%d entries=%d groups=%d ", tokens, entries, groups);
        cpu_error.report("grouped_vs_CPU_double");
        baseline_error.report("grouped_vs_standalone_GEMV");

        // A no-GPU-expert window must clear previous contents as well.
        const int zero = 0;
        count.upload(&zero, 1);
        check(launch());
        output.read(result.data(), result.size());
        require(std::all_of(result.begin(), result.end() - guard, [](float v) { return v == 0.f; }), "empty plan retained prior output");
        count.upload(&groups, 1);
        if (bench) {
            hipEvent_t begin, end;
            check(hipEventCreate(&begin)); check(hipEventCreate(&end));
            for (int i = 0; i < 2; ++i) check(launch());
            check(hipEventRecord(begin));
            for (int i = 0; i < 10; ++i) check(launch());
            check(hipEventRecord(end)); check(hipEventSynchronize(end));
            float ms;
            check(hipEventElapsedTime(&ms, begin, end));
            std::printf("nano_grouped tokens=%d groups=%d mean_us=%.3f scratch_bytes=%zu (aliased synthetic weights; no DRAM-bandwidth claim)\n",
                        tokens, groups, ms * 100., (scratch.n - guard) * sizeof(float));
            check(hipEventDestroy(begin)); check(hipEventDestroy(end));
        }
    }

    void poison() {
        const unsigned long long address = reinterpret_cast<unsigned long long>(weights.p);
        const int32_t starts[] = {0, 1}, one = 1, zero = 0;
        Device<unsigned long long> ptr(1);
        Device<int32_t> first(2), count(1), dst(1), tok(1);
        Device<float> input(width), scratch(trellis_h64::nano_scratch_floats_per_entry), output(width);
        ptr.upload(&address, 1); first.upload(starts, 2); count.upload(&one, 1);
        dst.upload(&zero, 1); tok.upload(&zero, 1); input.upload(profiles.data(), width);
        auto launch = [&] { return trellis_h64::nano_grouped(ptr.p, first.p, count.p, dst.p, tok.p,
                                                            1, 1, input.p, scratch.p, output.p, nullptr); };
        std::vector<float> actual(width);
        check(hipMemset(weights.p, 0, 2));
        check(launch()); output.read(actual.data(), width);
        require(std::all_of(actual.begin(), actual.end(), [](float v) { return std::isnan(v); }), "invalid up scale lost through ReLU");
        weights.upload(packed.data(), packed.size());
        check(hipMemset(weights.p + 2 * matrix_bytes - 18, 0xff, 2));
        check(launch()); output.read(actual.data(), width);
        require(std::isnan(actual.back()), "invalid down scale lost");
        for (int r = 0; r < width - 1; ++r) require(std::isfinite(actual[r]), "down poison escaped its row");
        weights.upload(packed.data(), packed.size());
        require(trellis_h64::nano_grouped(ptr.p, first.p, count.p, dst.p, tok.p, 513, 1,
                                         input.p, scratch.p, output.p, nullptr) == hipErrorInvalidValue, "accepted >512 groups");
        require(trellis_h64::nano_grouped(nullptr, first.p, count.p, dst.p, tok.p, 1, 1,
                                         input.p, scratch.p, output.p, nullptr) == hipErrorInvalidValue, "accepted null pointer");
    }
};
} // namespace

int main(int argc, char** argv) {
    require(argc <= 2 && (argc == 1 || !std::strcmp(argv[1], "--bench")), "usage: trellis_nano_gpu [--bench]");
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) { std::puts("SKIP: no HIP device"); return 77; }
    require(trellis_h64::nano_grouped(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0,
                                     nullptr, nullptr, nullptr, nullptr) == hipSuccess, "empty capacity is not a no-op");
    int device;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device)); check(hipGetDeviceProperties(&prop, device));
    std::printf("GPU=%s arch=%s Nano 768->4096->768 FP32 atol=2e-4 rtol=1e-4\n", prop.name, prop.gcnArchName);
    Fixture fixture;
    for (int tokens = 1; tokens <= 4; ++tokens) fixture.run(tokens, 10);
    fixture.run(16, 10);
    fixture.run(64, 10, false, argc == 2);
    fixture.run(64, 10, true, argc == 2);
    fixture.poison();
    std::puts("PASS");
}
