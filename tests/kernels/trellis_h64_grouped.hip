#include "circular.h"
#include <basalt/core/trellis_h64.hpp>
#include <basalt/program/model_registry.hpp>
#include <basalt/kernels/cpu/expert_layout.hpp>
#include <basalt/kernels/trellis_h64.hpp>
#include <basalt/ggml/ggml.h>
#include <basalt/kernels/cpu/native_expert.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
constexpr int hidden = 2048, ff = 512, matrix = hidden * ff, packed = matrix / 64 * 18;
constexpr int cap_groups = 5, cap_entries = 8, tokens = 4;
constexpr float sentinel = 12345.f;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
void check(hipError_t status) {
    if (status != hipSuccess) require(false, hipGetErrorString(status));
}
template<class T> struct Device {
    T* p;
    size_t n;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    explicit Device(size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { check(hipFree(p)); }
    void upload(const T* src) { check(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice)); }
    void read(T* dst) { check(hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

void compare(const char* label, const std::vector<float>& expected, const std::vector<float>& actual) {
    double worst = 0, relative = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double ref = expected[i], err = std::abs(actual[i] - ref);
        if (!(ref == sentinel ? err == 0 : err <= 2e-6 + 2e-6 * std::abs(ref))) {
            std::fprintf(stderr, "%s[%zu] CPU=%.9g HIP=%.9g\n", label, i, ref, actual[i]);
            require(false, "grouped parity");
        }
        worst = std::max(worst, err);
        if (ref != 0) relative = std::max(relative, err / std::abs(ref));
    }
    std::printf("%s max_abs=%.9g max_rel=%.9g\n", label, worst, relative);
}

// Compare the native prompt layouts to the standalone decoder, whose FP32
// weights are checked bitwise against the serial CPU decoder in trellis_h64_parity.
void prefill(const uint8_t* blob) {
    static const float levels[4096] = {
#include <trellis_h64_levels.inc>
    };
    Device<float> table(4096), decoded(matrix);
    Device<unsigned> invalid(1);
    Device<uint16_t> fp16(3 * matrix);
    table.upload(levels);
    check(hipMemset(invalid.p, 0, sizeof(unsigned)));
    check(trellis_h64::dequant_gu_f16(blob, blob + packed, ff, hidden, fp16.p, nullptr));
    check(trellis_h64::dequant_down_f16(blob + 2 * packed, matrix, fp16.p + 2 * matrix, nullptr));
    std::vector<uint16_t> actual(3 * matrix);
    fp16.read(actual.data());
    std::vector<float> ref(matrix);
    for (int m = 0; m < 3; ++m) {
        const int width = m == 2 ? ff : hidden;
        check(trellis_h64::decode(blob + m * packed, table.p, matrix / width, width,
                                   decoded.p, invalid.p, nullptr));
        decoded.read(ref.data());
        for (int i = 0; i < matrix; ++i) {
            const int j = m == 2 ? 2 * matrix + i : (2 * (i / width) + m) * width + i % width;
            require(actual[j] == ggml_fp32_to_fp16(ref[i]), "prompt FP16 weight mismatch");
        }
    }
    unsigned flag;
    invalid.read(&flag);
    require(!flag, "invalid reference scale");
    std::printf("prompt bitwise_fp16=%d\n", 3 * matrix);
}

template<class Launch> void benchmark(Launch launch) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int i = 0; i < 10; ++i) check(launch());
    check(hipEventRecord(start));
    constexpr int reps = 100;
    for (int i = 0; i < reps; ++i) check(launch());
    check(hipEventRecord(stop));
    check(hipEventSynchronize(stop));
    float ms = 0;
    check(hipEventElapsedTime(&ms, start, stop));
    require(ms > 0, "event timing");
    const double us = 1000. * ms / reps;
    std::printf("2 experts, 5 entries mean_us=%.3f packed_payload_GB_s=%.3f\n", us, 6 * packed / (us * 1000.));
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
}
} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool fixture = argc == 3 && std::strcmp(argv[1], "--fixture") == 0;
    require(argc == 1 || bench || fixture, "usage: trellis_h64_grouped [--bench | --fixture pack]");
    namespace gpu = basalt::kernels;
    constexpr int type = gpu::kTrellisH64;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, hidden, ff, f, err)) require(false, err.c_str());
    require(gpu::native_expert_supported(type, type, hidden, ff) &&
            !gpu::native_expert_supported(type, 192, hidden, ff) &&
            !gpu::native_expert_supported(type, type, hidden, ff, 192) &&
            !gpu::native_expert_supported(type, type, hidden, 1024), "native support matrix");
    require(f.gu_act == cpu::kNativeActF32 && f.d_act == cpu::kNativeActF32 &&
            f.bytes == 3 * packed && !f.tail, "unexpected H64 format");

    std::mt19937 random(17);
    std::vector<uint8_t> blobs(2 * f.bytes);
    for (size_t i = 0; i < blobs.size(); i += 18) {
        const unsigned scale = 0x2400 + random() % 0x800;
        blobs[i] = scale & 255;
        blobs[i + 1] = scale >> 8;
        for (int j = 2; j < 18; ++j) blobs[i + j] = random() & 255;
    }
    if (fixture) {
        basalt::core::ModelFile model;
        std::vector<uint8_t> text;
        if (!model.open(argv[2], err) || !model.load_meta(err) || !model.read("experts.layout", text, err) ||
            !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err, hidden, ff))
            require(false, err.c_str());
        const auto& layout = cpu::expert_layout();
        require(basalt::program::identify_pack(model).quant == "Trellis-H64-2.25", "pack identity");
        const auto region = model.range("experts");
        require(layout.total == region.bytes && layout.fmt.at(1).gu_type == type, "wrong fixture geometry");
        if (!basalt::core::validate_h64_experts(region, layout.total, err)) require(false, err.c_str());
        f = layout.fmt.at(1);
        if (!basalt::core::read_range_at(region, layout.blob_offset(1, 0), blobs.data(), blobs.size(), err))
            require(false, err.c_str());
        std::puts("loaded two H64 experts from layer 1 of the converted fixture");
    }
    auto L = gpu::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.f, f.up_type);
    require(L.bytes == f.bytes && L.up_off == f.up_off && L.down_off == f.down_off &&
            gpu::native_expert_act_bytes(f) == hidden * sizeof(float), "CPU/GPU layout mismatch");
    std::vector<float> x(tokens * hidden);
    for (float& v : x) v = (int(random() >> 8) - 8388608) / 8388608.f;

    // Two experts in reverse address order, an empty group, and two inactive
    // slots with null addresses. First and last scratch rows are unused.
    const int32_t start[cap_groups + 1] = {1, 4, 4, 6, -1, -1};
    const int32_t tok[cap_entries] = {-1, 3, 0, 2, 1, 3, -1, -1};
    const int32_t dst[cap_entries] = {-1, 4, 7, 3, 0, 2, -1, -1};
    const int32_t active = 3, none = 0;
    std::vector<float> mid(cap_entries * ff, sentinel), out(cap_entries * hidden, sentinel);
    for (int g : {0, 2}) {
        const uint8_t* blob = blobs.data() + (g == 0 ? f.bytes : 0);
        const int n = start[g + 1] - start[g];
        const void* input[3];
        const void* h[3];
        float* intermediate[3];
        float* output[3];
        for (int t = 0; t < n; ++t) {
            const int e = start[g] + t;
            input[t] = x.data() + tok[e] * hidden;
            h[t] = intermediate[t] = mid.data() + e * ff;
            output[t] = out.data() + dst[e] * hidden;
        }
        cpu::native_gu_rows(f, blob, input, n, intermediate, 0, ff);
        cpu::native_down_rows(f, blob, h, n, output, 0, hidden);
    }

    Device<uint8_t> weights(blobs.size());
    Device<float> input(x.size()), scratch(mid.size()), output(out.size());
    Device<unsigned long long> addresses(cap_groups);
    Device<int32_t> starts(cap_groups + 1), count(1), destinations(cap_entries), ids(cap_entries);
    const unsigned long long ptr[cap_groups] = {reinterpret_cast<uintptr_t>(weights.p + f.bytes), 0,
                                                reinterpret_cast<uintptr_t>(weights.p), 0, 0};
    weights.upload(blobs.data());
    addresses.upload(ptr);
    starts.upload(start);
    destinations.upload(dst);
    ids.upload(tok);
    input.upload(x.data());
    auto launch = [&](int grid) {
        gpu::native_expert_grouped(L, addresses.p, starts.p, count.p, destinations.p, ids.p,
                                   cap_groups, cap_entries, input.p, scratch.p, output.p, nullptr, grid);
        return hipGetLastError();
    };
    std::vector<float> actual(out.size()), actual_mid(mid.size()), baseline;
    const std::vector<float> empty(out.size(), sentinel), empty_mid(mid.size(), sentinel);
    for (int grid : {-1, 0, 1, 2}) {
        const bool disabled = grid == -1;
        count.upload(disabled ? &none : &active);
        output.upload(empty.data());
        scratch.upload(empty_mid.data());
        check(launch(disabled ? 0 : grid));
        output.read(actual.data());
        scratch.read(actual_mid.data());
        std::printf("groups=%d grid=%d\n", disabled ? 0 : active, disabled ? 0 : grid);
        compare("SwiGLU", disabled ? empty_mid : mid, actual_mid);
        compare("down", disabled ? empty : out, actual);
        if (grid == 0) baseline = actual;
        if (grid > 0) require(!std::memcmp(baseline.data(), actual.data(), actual.size() * sizeof(float)),
                              "grid stride changed output");
    }
    // The same route, alone and moved to token/entry/destination zero.
    const int32_t solo_start[cap_groups + 1] = {0, 1};
    const int32_t zero_ids[cap_entries] = {};
    const int32_t one = 1;
    count.upload(&one);
    starts.upload(solo_start);
    ids.upload(zero_ids);
    destinations.upload(zero_ids);
    check(hipMemcpy(input.p, x.data() + tok[1] * hidden, hidden * sizeof(float), hipMemcpyHostToDevice));
    output.upload(empty.data());
    check(launch(1));
    output.read(actual.data());
    require(!std::memcmp(baseline.data() + dst[1] * hidden, actual.data(), hidden * sizeof(float)),
            "single-entry output changed");
    require(std::equal(actual.begin() + hidden, actual.end(), empty.begin() + hidden),
            "single-entry launch overwrote other destinations");
    prefill(weights.p);
    input.upload(x.data());
    count.upload(&active);
    starts.upload(start);
    ids.upload(tok);
    destinations.upload(dst);
    if (bench) {
        benchmark([&] { return launch(0); });
    }

    L.swiglu_limit = 1.f;
    require(trellis_h64::expert_grouped(L, addresses.p, starts.p, count.p, destinations.p, ids.p,
                cap_groups, cap_entries, input.p, scratch.p, output.p, nullptr, 0) == hipErrorInvalidValue,
            "accepted a clamped gate");
    L.swiglu_limit = 0.f;
    Device<uint16_t> half_weights(3 * matrix);
    require(trellis_h64::dequant_gu_f16(weights.p, weights.p + packed, hidden, ff, half_weights.p, nullptr)
                == hipErrorInvalidValue,
            "accepted swapped gate dimensions");

    // Poison the first gate block of one expert and the last down block of
    // the other. The gate affects the entire output, the down block one row.
    check(hipMemset(weights.p + f.bytes, 0, 2));
    check(hipMemset(weights.p + f.bytes - 18, 0xff, 2));
    check(launch(1));
    output.read(actual.data());
    scratch.read(actual_mid.data());
    for (int e = 1; e < 6; ++e) {
        require(std::isnan(actual_mid[e * ff]) == (e < 4), "bad gate scale propagation");
        for (int r = 0; r < hidden; ++r) {
            const int j = dst[e] * hidden + r;
            require((e < 4 || r == hidden - 1) ? std::isnan(actual[j]) : actual[j] == baseline[j],
                    "bad down scale propagation");
        }
    }
    const uint8_t* expert = weights.p + f.bytes;
    check(trellis_h64::dequant_gu_f16(expert, expert + packed, ff, hidden, half_weights.p, nullptr));
    check(trellis_h64::dequant_down_f16(weights.p + 2 * packed, matrix, half_weights.p + 2 * matrix, nullptr));
    std::vector<uint16_t> prompt(3 * matrix);
    half_weights.read(prompt.data());
    for (int i = 0; i < 3 * matrix; ++i) {
        const bool poisoned = (i < hidden && i % (hidden / 64) == 0) ||
                              (i >= 3 * matrix - ff && (i + 1) % (ff / 64) == 0);
        require(((prompt[i] & 0x7fff) > 0x7c00) == poisoned, "bad prompt scale propagation");
    }
    std::puts("PASS");
}
