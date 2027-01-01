#include "circular.h"
#include "basalt/models/qwen4exp/prefill/h64_d275.hpp"
#include <basalt/core/trellis_h64.hpp>
#include <basalt/program/model_registry.hpp>
#include <basalt/kernels/cpu/expert_layout.hpp>
#include <basalt/kernels/trellis_h64.hpp>
#include <basalt/ggml/ggml.h>
#include <basalt/kernels/cpu/native_expert.hpp>
#include <basalt/kernels/cpu/trellis_h64.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
namespace gpu = basalt::kernels;
constexpr int hidden = 2048, ff = 512, matrix = hidden * ff, packed = matrix / 64 * 18;
constexpr int cap_groups = 5, cap_entries = 8, tokens = 8;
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
    void upload(const T* src, size_t count) {
        require(count <= n, "upload overrun");
        check(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice));
    }
    void read(T* dst, size_t count) {
        require(count <= n, "read overrun");
        check(hipMemcpy(dst, p, count * sizeof(T), hipMemcpyDeviceToHost));
    }
    void upload(const T* src) { upload(src, n); }
    void read(T* dst) { read(dst, n); }
};

size_t scratch_floats(const gpu::NativeExpertLayout& L, size_t capacity) {
    const size_t bytes = gpu::native_expert_scratch_bytes(L, capacity);
#ifdef BASALT_H64_ROTATION_SCRATCH
    require(bytes >= capacity * (hidden + 2 * ff) * sizeof(float), "insufficient H64 rotation scratch");
#endif
    require(bytes >= capacity * ff * sizeof(float) && bytes % sizeof(float) == 0, "bad H64 scratch size");
    return bytes / sizeof(float);
}

void random_experts(std::vector<uint8_t>& blobs, std::mt19937& random) {
    for (size_t i = 0; i < blobs.size(); i += 18) {
        const unsigned scale = 0x2400 + random() % 0x800;
        blobs[i] = scale & 255;
        blobs[i + 1] = scale >> 8;
        for (int j = 2; j < 18; ++j) blobs[i + j] = random() & 255;
    }
}

bool within_tolerance(double ref, double err) {
    return err <= 2e-6 + 2e-6 * std::abs(ref);
}

struct Errors {
    size_t count = 0;
    double worst = 0, relative = 0, squared = 0, energy = 0;

    void add(double ref, double err) {
        ++count;
        worst = std::max(worst, err);
        if (ref != 0) relative = std::max(relative, err / std::abs(ref));
        squared += err * err;
        energy += ref * ref;
    }

    void report(const char* label) const {
        std::printf("%s count=%zu max_abs=%.9g max_rel=%.9g relative_l2=%.9g\n", label, count,
                    worst, relative, energy > 0 ? std::sqrt(squared / energy) : 0.);
    }
};

void compare(const char* label, const std::vector<float>& expected, const std::vector<float>& actual,
             Errors* total = nullptr) {
    Errors local;
    Errors& stats = total ? *total : local;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double ref = expected[i], err = std::abs(actual[i] - ref);
        if (!std::isfinite(ref) || !std::isfinite(actual[i]) ||
            !(ref == sentinel ? err == 0 : within_tolerance(ref, err))) {
            std::fprintf(stderr, "%s[%zu] CPU=%.9g HIP=%.9g\n", label, stats.count, ref, actual[i]);
            require(false, "grouped parity");
        }
        if (!total && ref == sentinel) continue;
        stats.add(ref, err);
    }
    if (!total) local.report(label);
}

// Independently check all lanes, both halves and both ends of each
// projection against the scalar FP64 transform, including the row layout.
template<unsigned width>
void check_scalar_rows(const uint8_t* src, const uint16_t* out, int projection) {
    constexpr unsigned rows = matrix / width;
    for (unsigned r : {0u, rows / 2, rows - 1}) {
        float row[width];
        cpu::h64_decode_row_scalar(src + r * (width / 64) * 18, row);
        const unsigned offset = projection == 2 ? 2 * matrix + r * width : (2 * r + projection) * width;
        for (unsigned c = 0; c < width; ++c)
            require(out[offset + c] == ggml_fp32_to_fp16(row[c]), "prefill row differs from scalar FP64");
    }
}

// Compare the native prompt layouts to the standalone decoder, whose FP32
// weights are checked bitwise against the serial CPU decoder in trellis_h64_parity.
struct Prefill {
    Device<float> table{4096}, decoded{matrix};
    Device<unsigned> invalid{1};
    Device<uint16_t> fp16{3 * matrix};
    std::vector<uint16_t> actual = std::vector<uint16_t>(3 * matrix);
    std::vector<float> ref = std::vector<float>(matrix);

    Prefill() {
        static const float levels[4096] = {
#include <trellis_h64_levels.inc>
        };
        table.upload(levels);
    }
    void verify(const uint8_t* blob, int expert, const uint8_t* host = nullptr,
                bool gu_q4 = false, bool down_q4 = false);
};

void Prefill::verify(const uint8_t* blob, int expert, const uint8_t* host, bool gu_q4, bool down_q4) {
    const size_t stride = gu_q4 ? gpu::kH64Q4MatrixBytes : packed;
    check(hipMemset(fp16.p, 0xff, actual.size() * sizeof(uint16_t)));
    check(hipMemset(invalid.p, 0, sizeof(unsigned)));
    check(trellis_h64::dequant_gu_f16(blob, blob + stride, ff, hidden, fp16.p, nullptr));
    check(trellis_h64::dequant_down_f16(blob + 2 * stride, matrix, fp16.p + 2 * matrix, nullptr));
    fp16.read(actual.data());
#ifdef BASALT_H64_PREFILL_EXACT
    std::vector<uint16_t> split(3 * matrix);
    check(hipMemset(fp16.p, 0xff, split.size() * sizeof(uint16_t)));
    check(trellis_h64::dequant_gu_f16(blob, blob + stride, ff, hidden, fp16.p, nullptr, true));
    check(trellis_h64::dequant_down_f16(blob + 2 * stride, matrix, fp16.p + 2 * matrix, nullptr, true));
    fp16.read(split.data());
    if (split != actual) {
        const auto first = std::mismatch(split.begin(), split.end(), actual.begin());
        std::fprintf(stderr, "expert=%d index=%zu split=%04x FP64=%04x gu_q4=%d down_q4=%d\n",
                     expert, size_t(first.first - split.begin()), unsigned(*first.first), unsigned(*first.second),
                     int(gu_q4), int(down_q4));
        require(false, "exact H64 prefill disagrees with FP64 expansion");
    }
#endif
    for (int m = 0; m < 3; ++m) {
        const int width = m == 2 ? ff : hidden;
        if (m == 2 ? down_q4 : gu_q4) {
            require(host != nullptr, "missing Q4 reference");
            const auto* base = host + m * stride + 16;
            for (int i = 0; i < matrix; ++i) {
                const auto* block = base + (i / 64) * 34;
                const float scale = ggml_fp16_to_fp32(block[0] | (unsigned(block[1]) << 8));
                const int code = (block[2 + (i % 64) / 2] >> (4 * (i % 2))) & 15;
                ref[i] = scale * (code - 8);
            }
        } else {
            check(trellis_h64::decode(blob + m * stride, table.p, matrix / width, width,
                                       decoded.p, invalid.p, nullptr));
            decoded.read(ref.data());
            if (host) {
                if (m == 2) check_scalar_rows<ff>(host + m * stride, actual.data(), m);
                else check_scalar_rows<hidden>(host + m * stride, actual.data(), m);
            }
        }
        for (int i = 0; i < matrix; ++i) {
            const int j = m == 2 ? 2 * matrix + i : (2 * (i / width) + m) * width + i % width;
            if ((actual[j] & 0x7c00) == 0x7c00 || actual[j] != ggml_fp32_to_fp16(ref[i])) {
                std::fprintf(stderr, "expert=%d matrix=%d index=%d ref=%.9g HIP=0x%04x\n",
                             expert, m, i, ref[i], unsigned(actual[j]));
                require(false, "nonfinite or mismatched prompt FP16 weight");
            }
        }
    }
    unsigned flag;
    invalid.read(&flag);
    require(!flag, "invalid reference scale");
}

#ifdef BASALT_TEST_PREFILL_D275
// Isolate launch plus expansion time, reusing one real expert and one output.
// The engine's mixed workload has a different cache footprint.
void bench_expansion(const uint8_t* blob, uint16_t* out, int tier) {
    const size_t stride = tier == 2 ? gpu::kH64Q4MatrixBytes : packed;
    auto expand = [&](bool exact) {
        check(trellis_h64::dequant_gu_f16(blob, blob + stride, ff, hidden, out, nullptr, exact));
        check(trellis_h64::dequant_down_f16(blob + 2 * stride, matrix, out + 2 * matrix, nullptr, exact));
    };
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    constexpr int repeats = 512;
    for (bool exact : {false, true, true, false}) {
        for (int i = 0; i < 32; ++i) expand(exact);
        check(hipEventRecord(start));
        for (int i = 0; i < repeats; ++i) expand(exact);
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, end));
        std::printf("D275 expansion tier=%d exact=%d repeats=%d us=%.4f\n", tier, int(exact), repeats,
                    ms * 1000 / repeats);
    }
    check(hipEventDestroy(end));
    check(hipEventDestroy(start));
}

// Sample two experts of each precision tier from every layer. The byte offsets
// come from the file, never from a fixed maximum slot size.
void verify_d275_prefill(const char* path, bool bench) {
    basalt::core::ModelFile model;
    std::vector<uint8_t> text;
    std::string err;
    if (!model.open(path, err) || !model.load_meta(err) || !model.read("experts.layout", text, err) ||
        !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 40, 256, err, hidden, ff))
        require(false, err.c_str());
    const auto& layout = cpu::expert_layout();
    const auto region = model.range("experts");
    require(basalt::program::identify_pack(model).quant == "Trellis-H64-Mixed-Down" &&
            basalt::prefill::is_d275_layout(layout), "expected a mixed D275 pack");
    if (!basalt::core::validate_h64_experts(region, layout, err)) require(false, err.c_str());
    std::vector<uint8_t> blob(gpu::kH64FullQ4BlobBytes);
    Device<uint8_t> weights(blob.size());
    Prefill prompt;
    int count[3] = {};
    for (int l = 0; l < 40; ++l) {
        int seen[3] = {};
        for (int e = 0; e < 256; ++e) {
            const bool gu = layout.gu_type(l, e) == gpu::kH64DownQ4;
            const bool down = layout.d_type(l, e) == gpu::kH64DownQ4;
            const int tier = gu ? 2 : down ? 1 : 0;
            if (++seen[tier] > 2) continue;
            const size_t n = layout.blob_size(l, e);
            if (!basalt::core::read_range_at(region, layout.blob_offset(l, e), blob.data(), n, err))
                require(false, err.c_str());
            weights.upload(blob.data(), n);
            prompt.verify(weights.p, l * 256 + e, blob.data(), gu, down);
            if (bench && l == 18 && seen[tier] == 1) bench_expansion(weights.p, prompt.fp16.p, tier);
            ++count[tier];
        }
    }
    for (int n : count) require(n == 80, "incomplete D275 tier coverage");
    std::printf("PASS D275 H64=%d mixed=%d Q4=%d bitwise_fp16=%d\n",
                count[0], count[1], count[2], 240 * 3 * matrix);
}
#endif

basalt::core::FileRange load_pack(const char* path, int layers, int experts) {
    basalt::core::ModelFile model;
    std::vector<uint8_t> text;
    std::string err;
    if (!model.open(path, err) || !model.load_meta(err) || !model.read("experts.layout", text, err) ||
        !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), layers, experts, err, hidden, ff))
        require(false, err.c_str());
    const auto& layout = cpu::expert_layout();
    // The single-layer test pack carries source provenance and no model architecture.
    if (model.meta().get("gguf_kv") || layers != 1)
        require(basalt::program::identify_pack(model).quant == "Trellis-H64-2.25", "pack identity");
    const auto region = model.range("experts");
    require(layout.version == 7 && layout.n_expert == experts && layout.n_layers == layers &&
            layout.total == region.bytes && layout.total == uint64_t(layers) * experts * 3 * packed,
            "wrong v7 expert geometry");
    for (int l = 0; l < layers; ++l)
        require(layout.fmt.at(l).gu_type == gpu::kTrellisH64 && layout.blob_bytes(l) == 3 * packed &&
                layout.layer_offset(l) == uint64_t(l) * experts * 3 * packed, "wrong H64 layer layout");
    if (!basalt::core::validate_h64_experts(region, layout, err)) require(false, err.c_str());
    return region;
}

// Each raw input/output file has 256 rows in expert order and 2048 little-endian
// FP32 values per row. Without an input file, use a distinct unit vector per expert.
void real_layer(const char* path, const char* inputs, const char* dump) {
    constexpr int experts = 256, batch = 16;
    static_assert(experts % batch == 0 && sizeof(float) == 4);
    const auto region = load_pack(path, 1, experts);
    const auto& layout = cpu::expert_layout();
    const auto& f = layout.fmt.at(0);
    const auto L = gpu::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.f, f.up_type);
    require(L.bytes == f.bytes && L.up_off == f.up_off && L.down_off == f.down_off &&
            gpu::native_expert_act_bytes(f) == hidden * sizeof(float), "CPU/GPU layout mismatch");
    std::vector<float> x(experts * hidden), result(experts * hidden);
    if (inputs) {
        std::FILE* file = std::fopen(inputs, "rb");
        require(file != nullptr, "cannot open --inputs");
        const size_t n = std::fread(x.data(), sizeof(float), x.size(), file);
        const bool exact = n == x.size() && std::fgetc(file) == EOF && !std::ferror(file);
        require(!std::fclose(file) && exact, "expected exactly 256 x 2048 FP32 inputs");
        for (float v : x) require(std::isfinite(v), "nonfinite --inputs activation");
    } else {
        const float unit = float(1. / std::sqrt(double(hidden)));
        for (uint32_t k = 1; k <= x.size(); ++k)
            x[k - 1] = (((k * 2654435761u) ^ (k * k * 2246822519u)) >> 31) ? -unit : unit;
    }

    std::vector<uint8_t> blobs(batch * f.bytes);
    std::vector<float> mid(batch * ff), out(batch * hidden), actual_mid(mid.size()), actual(out.size());
    Device<uint8_t> weights(blobs.size());
    Device<float> input(batch * hidden), scratch(scratch_floats(L, batch)), output(out.size());
    Device<unsigned long long> addresses(batch);
    Device<int32_t> starts(batch + 1), count(1);
    unsigned long long ptr[batch];
    int32_t index[batch + 1];
    for (int i = 0; i < batch; ++i) {
        ptr[i] = reinterpret_cast<uintptr_t>(weights.p + i * f.bytes);
        index[i] = i;
    }
    index[batch] = batch;
    addresses.upload(ptr);
    starts.upload(index);
    count.upload(index + batch);
    Prefill prompt;
    Errors gu, down;
    std::string err;
    for (int first = 0; first < experts; first += batch) {
        if (!basalt::core::read_range_at(region, layout.blob_offset(0, first), blobs.data(), blobs.size(), err))
            require(false, err.c_str());
        weights.upload(blobs.data());
        input.upload(x.data() + first * hidden);
        check(hipMemset(scratch.p, 0xff, scratch.n * sizeof(float)));
        check(hipMemset(output.p, 0xff, output.n * sizeof(float)));
        // Every group has one entry, so the prefix offsets are also the token and destination IDs.
        gpu::native_expert_grouped(L, addresses.p, starts.p, count.p, starts.p, starts.p,
                                   batch, batch, input.p, scratch.p, output.p, nullptr, 4);
        check(hipGetLastError());
        std::fill(mid.begin(), mid.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < batch; ++i) {
            const uint8_t* blob = blobs.data() + i * f.bytes;
            const void* token = x.data() + (first + i) * hidden;
            float* h = mid.data() + i * ff;
            float* y = out.data() + i * hidden;
            cpu::native_gu_rows(f, blob, &token, 1, &h, 0, ff);
            const void* activation = h;
            cpu::native_down_rows(f, blob, &activation, 1, &y, 0, hidden);
        }
        scratch.read(actual_mid.data(), actual_mid.size());
        output.read(actual.data());
        compare("SwiGLU", mid, actual_mid, &gu);
        compare("down", out, actual, &down);
        std::copy(actual.begin(), actual.end(), result.begin() + first * hidden);
        for (int i = 0; i < batch; ++i) prompt.verify(weights.p + i * f.bytes, first + i);
    }
    std::printf("real_layer experts=%d inputs=%s prompt_bitwise_fp16=%d\n",
                experts, inputs ? "provided" : "unit", experts * 3 * matrix);
    gu.report("SwiGLU");
    down.report("down");
    if (dump) {
        std::FILE* file = std::fopen(dump, "wbx");
        require(file != nullptr, "--dump requires a new output file");
        const size_t n = std::fwrite(result.data(), sizeof(float), result.size(), file);
        require(!std::fclose(file) && n == result.size(), "incomplete --dump output");
        std::printf("dump_f32le_bytes=%zu\n", n * sizeof(float));
    }
    std::puts("PASS");
}

template<class Launch> void benchmark(Launch launch, int experts = 2, int entries = 5) {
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
    std::printf("%d experts, %d entries mean_us=%.3f packed_payload_GB_s=%.3f\n",
                experts, entries, us, experts * 3 * packed / (us * 1000.));
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
}

// Eight routes per token. The histogram gives the number of experts with
// one, two, ... entries. For example, the eight-row case has 33 experts,
// 20 of them singletons. A round-robin assignment gives distinct tokens
// within each group. Split the exact same routes to check every output.
void resident_window(const gpu::NativeExpertLayout& L, const float* input, int width,
                     std::initializer_list<int> histogram) {
    const int entries = width * 8;
    int groups = 0;
    for (int n : histogram) groups += n;
    std::vector<uint8_t> blobs(groups * L.bytes);
    std::mt19937 random(73);
    random_experts(blobs, random);
    Device<uint8_t> weights(blobs.size());
    weights.upload(blobs.data());
    Device<unsigned long long> addresses(entries);
    Device<int32_t> starts(entries+1), count(1), dst(entries), tok(entries);
    Device<float> scratch(scratch_floats(L, entries)), output(entries*hidden);
    std::vector<unsigned long long> ptr(entries), single(entries);
    std::vector<int32_t> offsets(entries+1), ids(entries), scatter(entries);
    int e = 0, g = 0, size = 0;
    for (int n : histogram) {
        ++size;
        for (int j = 0; j < n; ++j) {
            require(size <= width && e + size <= entries, "invalid window histogram");
            ptr[g] = reinterpret_cast<uintptr_t>(weights.p + g * L.bytes);
            for (int k = 0; k < size; ++k, ++e) {
                ids[e] = e % width;
                scatter[e] = ids[e]*8 + e/width;
                single[e] = ptr[g];
            }
            offsets[++g] = e;
        }
    }
    require(e == entries, "incomplete window histogram");
    dst.upload(scatter.data());
    tok.upload(ids.data());
    auto run = [&] {
        gpu::native_expert_grouped(L, addresses.p, starts.p, count.p, dst.p, tok.p, entries, entries,
                                   input, scratch.p, output.p, nullptr, 0);
        return hipGetLastError();
    };
    addresses.upload(ptr.data());
    starts.upload(offsets.data());
    count.upload(&groups);
    std::printf("resident T=%d ", width);
    benchmark(run, groups, entries);
    std::vector<float> grouped(output.n), split(output.n);
    output.read(grouped.data());
    for (int i = 0; i <= entries; ++i) offsets[i] = i;
    addresses.upload(single.data());
    starts.upload(offsets.data());
    count.upload(&entries);
    check(hipMemset(output.p, 0xff, output.n * sizeof(float)));
    check(run());
    output.read(split.data());
    require(std::all_of(split.begin(), split.end(), [](float v) { return std::isfinite(v); }) &&
            !std::memcmp(grouped.data(), split.data(), output.n * sizeof(float)), "resident window changed down bits");
}

#ifdef BASALT_H64_DIAGNOSTICS
// Eight tokens all choosing the same eight experts, with token-major destinations.
// A favorable bound for the matrix path, not a typical router distribution.
void dense_groups(const gpu::NativeExpertLayout& L, const float* input, bool bench) {
    constexpr int groups = 8, entries = 8 * groups;
    Device<uint8_t> weights(groups * L.bytes);
    Device<unsigned long long> addresses(groups);
    Device<int32_t> starts(groups+1), count(1), dst(entries), tok(entries);
    Device<float> scratch(scratch_floats(L, entries)), output(entries*hidden);
    std::vector<uint8_t> blobs(weights.n);
    std::mt19937 random(419);
    random_experts(blobs, random);
    weights.upload(blobs.data());
    unsigned long long ptr[groups];
    int32_t offsets[groups+1], ids[entries], scatter[entries];
    for (int g = 0; g < groups; ++g) {
        ptr[g] = reinterpret_cast<uintptr_t>(weights.p + g * L.bytes);
        offsets[g] = 8*g;
        for (int t = 0; t < 8; ++t) {
            ids[8*g+t] = t;
            scatter[8*g+t] = t*groups+g;
        }
    }
    offsets[groups] = entries;
    count.upload(&groups);
    addresses.upload(ptr);
    starts.upload(offsets);
    dst.upload(scatter);
    tok.upload(ids);
    std::vector<float> rows(output.n), matrix_out(output.n);
    for (int variant : {4, 3}) {
        auto run = [&] {
            return trellis_h64::expert_grouped_variant(variant, L, addresses.p, starts.p, count.p, dst.p, tok.p,
                                                      groups, entries, input, scratch.p, output.p, nullptr, groups);
        };
        check(run());
        output.read((variant == 4 ? rows : matrix_out).data());
        if (bench) {
            std::printf("%s ", variant == 4 ? "rows" : "WMMA");
            benchmark(run, groups, entries);
        }
    }
    compare("WMMA vs rows 8x8 down", rows, matrix_out);
}
#endif

#include "trellis_h64_routes.hpp"
#ifdef BASALT_H64_DIAGNOSTICS
#include "trellis_h64_decode_bench.hpp"
#endif
} // namespace

int main(int argc, char** argv) {
    if ((argc == 3 || (argc == 4 && !std::strcmp(argv[3], "--bench"))) &&
        !std::strcmp(argv[1], "--prefill-d275")) {
#ifdef BASALT_TEST_PREFILL_D275
        verify_d275_prefill(argv[2], argc == 4);
        return 0;
#else
        std::fprintf(stderr, "--prefill-d275 requires BASALT_H64_PREFILL_D275=ON\n");
        return 2;
#endif
    }
    if (argc == 3 && !std::strcmp(argv[1], "--prefill-pack")) {
#ifndef BASALT_TEST_PREFILL_UNIFORM
        std::fprintf(stderr, "--prefill-pack requires BASALT_H64_PREFILL_EXACT=ON\n");
        return 2;
#else
        const auto region = load_pack(argv[2], 40, 256);
        const auto& layout = cpu::expert_layout();
        std::vector<uint8_t> blob(3 * packed);
        Device<uint8_t> weights(blob.size());
        Prefill prompt;
        std::string err;
        for (int layer : {3, 18, 33}) {
            for (int expert : {0, 31, 63, 95, 127, 159, 191, 255}) {
                if (!basalt::core::read_range_at(region, layout.blob_offset(layer, expert),
                                                 blob.data(), blob.size(), err))
                    require(false, err.c_str());
                weights.upload(blob.data());
                prompt.verify(weights.p, layer * 256 + expert, blob.data());
            }
        }
        std::printf("PASS split=on real experts=24 prompt bitwise_fp16=%d\n", 24 * 3 * matrix);
        return 0;
#endif
    }
    if (argc == 6 && !std::strcmp(argv[1], "--routes")) return run_routes(argv[2], argv[3], argv[4], argv[5]);
    constexpr const char* usage = "usage: trellis_h64_grouped [--bench | --fixture pack | --prefill-pack pack | "
                                  "--prefill-d275 pack [--bench] | "
#ifdef BASALT_H64_DIAGNOSTICS
                                  "--decode-check | --decode-bench [layer-XX.bin [layer-XX.bf16 layer-XX.ids]] | "
#endif
                                  "--real-layer pack [--inputs file] [--dump file] | "
                                  "--routes pack capture.f32 routes.i32 output.f32]";
    if (argc >= 3 && std::strcmp(argv[1], "--real-layer") == 0) {
        const char* inputs = nullptr;
        const char* dump = nullptr;
        for (int i = 3; i < argc; i += 2) {
            require(i + 1 < argc, usage);
            if (!inputs && !std::strcmp(argv[i], "--inputs")) inputs = argv[i + 1];
            else if (!dump && !std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
            else require(false, usage);
        }
        real_layer(argv[2], inputs, dump);
        return 0;
    }
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool fixture = argc == 3 && std::strcmp(argv[1], "--fixture") == 0;
#ifdef BASALT_H64_DIAGNOSTICS
    const bool decode_check = argc == 2 && !std::strcmp(argv[1], "--decode-check");
    const bool decode_bench = decode_check ||
        ((argc == 2 || argc == 3 || argc == 5) && !std::strcmp(argv[1], "--decode-bench"));
#else
    constexpr bool decode_bench = false;
#endif
    require(argc == 1 || bench || fixture || decode_bench, usage);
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

#ifdef BASALT_H64_DIAGNOSTICS
    if (decode_bench && !decode_check) return run_decode_bench(f, true, argc >= 3 ? argv[2] : nullptr,
                                              argc == 5 ? argv[3] : nullptr, argc == 5 ? argv[4] : nullptr);
#endif
    std::mt19937 random(17);
    std::vector<uint8_t> blobs(2 * f.bytes);
    random_experts(blobs, random);
    if (fixture) {
        const auto region = load_pack(argv[2], 2, 2);
        const auto& layout = cpu::expert_layout();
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
    Device<float> input(x.size()), scratch(scratch_floats(L, cap_entries)), output(out.size());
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
        scratch.upload(empty_mid.data(), empty_mid.size());
        check(launch(disabled ? 0 : grid));
        output.read(actual.data());
        scratch.read(actual_mid.data(), actual_mid.size());
        std::printf("groups=%d grid=%d\n", disabled ? 0 : active, disabled ? 0 : grid);
        compare("SwiGLU", disabled ? empty_mid : mid, actual_mid);
        compare("down", disabled ? empty : out, actual);
        if (grid == 0) baseline = actual;
        if (grid > 0) require(!std::memcmp(baseline.data(), actual.data(), actual.size() * sizeof(float)),
                              "grid stride changed output");
    }
    // Compare every speculative width against the same expert run one
    // token at a time. Use different permutations for inputs and outputs.
    {
        const int32_t one_group = 1;
        const int32_t order[cap_entries] = {6, 3, 5, 0, 4, 7, 1, 2};
        const int32_t scatter[cap_entries] = {1, 7, 3, 4, 2, 0, 6, 5};
        std::vector<float> solo_mid(mid.size()), solo_out(out.size());
        count.upload(&one_group);
        ids.upload(order);
        destinations.upload(scatter);
        for (int e = 0; e < cap_entries; ++e) {
            const int32_t single[] = {e, e + 1};
            starts.upload(single, 2);
            check(launch(1));
        }
        output.read(solo_out.data());
        scratch.read(solo_mid.data(), solo_mid.size());
        for (int n = 1; n <= cap_entries; ++n) {
            const int32_t group[] = {0, n};
            starts.upload(group, 2);
            output.upload(empty.data());
            scratch.upload(empty_mid.data(), empty_mid.size());
            check(launch(1));
            output.read(actual.data());
            scratch.read(actual_mid.data(), actual_mid.size());
            for (int e = 0; e < cap_entries; ++e) {
                const int offset = scatter[e] * hidden;
                require(!std::memcmp(actual_mid.data() + e*ff, (e < n ? solo_mid : empty_mid).data() + e*ff,
                                     ff * sizeof(float)), "group changed SwiGLU bits");
                require(!std::memcmp(actual.data() + offset, (e < n ? solo_out : empty).data() + offset,
                                     hidden * sizeof(float)), "group changed down bits");
            }
        }
        std::printf("bitwise_groups=1..%d SwiGLU+down\n", cap_entries);
#ifdef BASALT_H64_DIAGNOSTICS
        int device = 0;
        hipDeviceProp_t prop{};
        check(hipGetDevice(&device));
        check(hipGetDeviceProperties(&prop, device));
        if (!std::strncmp(prop.gcnArchName, "gfx1200", 7) || !std::strncmp(prop.gcnArchName, "gfx1201", 7)) {
            auto wmma = [&]() {
                return trellis_h64::expert_grouped_variant(3, L, addresses.p, starts.p, count.p, destinations.p, ids.p,
                                                          cap_groups, cap_entries, input.p, scratch.p, output.p, nullptr, 1);
            };
            std::vector<float> ref_mid(mid.size()), ref_out(out.size()), single_mid(mid.size()), single_out(out.size());
            for (int e = 0; e < cap_entries; ++e) {
                const int32_t single[] = {e, e + 1};
                starts.upload(single, 2);
                check(wmma());
                const void* src = x.data() + order[e]*hidden;
                float* h = ref_mid.data() + e*ff;
                float* y = ref_out.data() + scatter[e]*hidden;
                const void* act = h;
                const auto* blob = blobs.data() + f.bytes;
                cpu::native_gu_rows(f, blob, &src, 1, &h, 0, ff);
                cpu::native_down_rows(f, blob, &act, 1, &y, 0, hidden);
            }
            output.read(single_out.data());
            scratch.read(single_mid.data(), single_mid.size());
            for (int n = 1; n <= cap_entries; ++n) {
                const int32_t group[] = {0, n};
                starts.upload(group, 2);
                output.upload(empty.data());
                scratch.upload(empty_mid.data(), empty_mid.size());
                check(wmma());
                output.read(actual.data());
                scratch.read(actual_mid.data(), actual_mid.size());
                for (int e = 0; e < cap_entries; ++e) {
                    const int off = scatter[e]*hidden;
                    require(!std::memcmp(actual_mid.data()+e*ff, (e<n ? single_mid : empty_mid).data()+e*ff,
                                         ff*sizeof(float)), "WMMA group changed SwiGLU bits");
                    require(!std::memcmp(actual.data()+off, (e<n ? single_out : empty).data()+off,
                                         hidden*sizeof(float)), "WMMA group changed down bits");
                }
                if (bench) {
                    std::printf("WMMA ");
                    benchmark(wmma, 1, n);
                    std::printf("rows ");
                    benchmark([&]() { return launch(1); }, 1, n);
                }
            }
            compare("WMMA vs CPU SwiGLU", ref_mid, actual_mid);
            compare("WMMA vs CPU down", ref_out, actual);
            compare("WMMA vs rows SwiGLU", solo_mid, actual_mid);
            compare("WMMA vs rows down", solo_out, actual);
            std::puts("bitwise_wmma_groups=1..8 SwiGLU+down");
            dense_groups(L, input.p, bench);
        }
#endif
        count.upload(&active);
        starts.upload(start);
        ids.upload(tok);
        destinations.upload(dst);
    }
    // Split the first group across full Q4 and H64 with Q4 down. The last
    // group keeps its H64 weights, token indices and destinations.
    if (!fixture) {
        constexpr int header = 16, block = 34;
        std::vector<uint8_t> mixed(2 * packed + header + matrix / 64 * block);
        std::copy_n(blobs.data() + f.bytes, 2 * packed, mixed.data());
        constexpr int wide = header + matrix / 64 * block;
        std::vector<uint8_t> full(3 * wide);
        auto make_q4 = [&](uint8_t* d, const char* tag) {
            std::memcpy(d + 2, tag, 6);
            std::vector<float> values(matrix);
            for (int b = 0; b < matrix / 64; ++b) {
                auto* src = d + header + b * block;
                const uint16_t bits = 0x1400 + random() % 0x800;
                std::memcpy(src, &bits, sizeof(bits));
                const float scale = ggml_fp16_to_fp32(bits);
                for (int j = 0; j < 64; ++j) {
                    const int code = random() & 15;
                    src[2 + j/2] |= code << (4 * (j & 1));
                    values[64*b + j] = scale * (code - 8);
                }
            }
            return values;
        };
        const auto dense = make_q4(mixed.data() + 2 * packed, "H64Q4D");
        const auto gate = make_q4(full.data(), "H64Q4G");
        const auto up = make_q4(full.data() + wide, "H64Q4U");
        const auto down = make_q4(full.data() + 2 * wide, "H64Q4D");
        Device<uint8_t> q4(mixed.size());
        q4.upload(mixed.data());
        Prefill().verify(q4.p, 0, mixed.data(), false, true);
        Device<uint16_t> half(matrix);
        check(trellis_h64::dequant_down_f16(q4.p + 2 * packed, matrix, half.p, nullptr));
        std::vector<uint16_t> prompt(matrix);
        half.read(prompt.data());
        for (int i = 0; i < matrix; ++i)
            require(prompt[i] == ggml_fp32_to_fp16(dense[i]), "Q4 prompt FP16 mismatch");

        Device<uint8_t> all_q4(full.size());
        all_q4.upload(full.data());
        Prefill().verify(all_q4.p, 1, full.data(), true, true);
        Device<uint16_t> fp16(3 * matrix);
        check(trellis_h64::dequant_gu_f16(all_q4.p, all_q4.p + wide, ff, hidden, fp16.p, nullptr));
        check(trellis_h64::dequant_down_f16(all_q4.p + 2 * wide, matrix, fp16.p + 2 * matrix, nullptr));
        prompt.resize(3 * matrix);
        fp16.read(prompt.data());
        for (int i = 0; i < matrix; ++i) {
            const int j = 2 * (i / hidden) * hidden + i % hidden;
            require(prompt[j] == ggml_fp32_to_fp16(gate[i]) &&
                    prompt[j + hidden] == ggml_fp32_to_fp16(up[i]) &&
                    prompt[2 * matrix + i] == ggml_fp32_to_fp16(down[i]), "full Q4 prompt FP16 mismatch");
        }

        const int32_t split[cap_groups + 1] = {1, 2, 4, 6, -1, -1};
        starts.upload(split);
        std::vector<float> expected = out, expected_mid = mid;
        for (int e = split[0]; e < split[1]; ++e) {
            for (int r = 0; r < ff; ++r) {
                double a = 0, b = 0;
                for (int j = 0; j < hidden; ++j) {
                    const double v = x[tok[e] * hidden + j];
                    a += gate[r * hidden + j] * v;
                    b += up[r * hidden + j] * v;
                }
                expected_mid[e * ff + r] = float(a / (1 + std::exp(-a)) * b);
            }
        }
        for (int e = start[0]; e < start[1]; ++e) {
            for (int r = 0; r < hidden; ++r) {
                double sum = 0;
                for (int j = 0; j < ff; ++j)
                    sum += double((e < split[1] ? down : dense)[r * ff + j]) * expected_mid[e * ff + j];
                expected[dst[e] * hidden + r] = float(sum);
            }
        }
        const unsigned long long mixed_ptr[cap_groups] = {
            reinterpret_cast<uintptr_t>(all_q4.p), reinterpret_cast<uintptr_t>(q4.p), ptr[2]};
        addresses.upload(mixed_ptr);
        std::vector<float> single_grid;
        for (int grid : {1, cap_groups}) {
            output.upload(empty.data());
            scratch.upload(empty_mid.data(), empty_mid.size());
            check(launch(grid));
            output.read(actual.data());
            scratch.read(actual_mid.data(), actual_mid.size());
            compare("mixed Q4 SwiGLU", expected_mid, actual_mid);
            compare("mixed Q4 down", expected, actual);
            for (int e = start[2]; e < start[3]; ++e) {
                const int offset = dst[e] * hidden;
                require(!std::memcmp(actual.data() + offset, baseline.data() + offset, hidden * sizeof(float)),
                        "Q4 neighbor changed H64 output");
            }
            if (grid == 1) single_grid = actual;
            else require(!std::memcmp(actual.data(), single_grid.data(), actual.size() * sizeof(float)),
                         "grid stride changed mixed down output");
        }
#ifdef BASALT_H64_DIAGNOSTICS
        if (decode_check) {
            for (int v = 0; v < variants; ++v) {
                output.upload(empty.data());
                scratch.upload(empty_mid.data(), empty_mid.size());
                const auto status = trellis_h64::expert_grouped_variant(v, L, addresses.p, starts.p,
                    count.p, destinations.p, ids.p, cap_groups, cap_entries, input.p, scratch.p,
                    output.p, nullptr, 1);
                if (v == 3 && status == hipErrorNotSupported) continue;
                check(status);
                output.read(actual.data());
                scratch.read(actual_mid.data(), actual_mid.size());
                compare("variant mixed Q4 SwiGLU", expected_mid, actual_mid);
                compare("variant mixed Q4 down", expected, actual);
            }
        }
#endif
        addresses.upload(ptr);
        starts.upload(start);
    }
#ifdef BASALT_H64_DIAGNOSTICS
    if (decode_check) {
        std::vector<float> control_mid, control_out;
        bool valid = true;
        for (int v = 0; v < variants; ++v) {
            std::vector<float> first_mid, first_out;
            for (int grid : {1, cap_groups}) {
                check(hipMemset(scratch.p, 0xff, scratch.n * sizeof(float)));
                scratch.upload(empty_mid.data(), empty_mid.size());
                output.upload(empty.data());
                const auto status = trellis_h64::expert_grouped_variant(v, L, addresses.p, starts.p,
                    count.p, destinations.p, ids.p, cap_groups, cap_entries, input.p, scratch.p,
                    output.p, nullptr, grid);
                if (v == 3 && status == hipErrorNotSupported) break;
                check(status);
                scratch.read(actual_mid.data(), actual_mid.size());
                output.read(actual.data());
                if (grid == 1) {
                    first_mid = actual_mid;
                    first_out = actual;
                    if (v == 0) {
                        control_mid = actual_mid;
                        control_out = actual;
                    }
                    Diagnostics stats;
                    stats.compare_to(v, "mixed_cpu", "SwiGLU", mid, actual_mid);
                    stats.compare_to(v, "mixed_cpu", "down", out, actual);
                    valid &= stats.within;
                    if (v == 1)
                        require(!std::memcmp(control_mid.data(), actual_mid.data(), mid.size()*sizeof(float)) &&
                                !std::memcmp(control_out.data(), actual.data(), out.size()*sizeof(float)),
                                "direct extraction changed mixed routes");
                    for (size_t j = 0; j < mid.size(); ++j)
                        if (mid[j] == sentinel) require(actual_mid[j] == sentinel, "mixed scratch padding");
                    for (size_t j = 0; j < out.size(); ++j)
                        if (out[j] == sentinel) require(actual[j] == sentinel, "mixed output padding");
                } else {
                    require(!std::memcmp(first_mid.data(), actual_mid.data(), mid.size()*sizeof(float)) &&
                            !std::memcmp(first_out.data(), actual.data(), out.size()*sizeof(float)),
                            "mixed routes changed with grid stride");
                }
            }
        }
        const int result = run_decode_bench(f, false, nullptr, nullptr, nullptr);
        require(valid, "mixed routes failed CPU tolerance");
        return result;
    }
#endif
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
    Prefill().verify(weights.p, 0, blobs.data());
#ifdef BASALT_H64_PREFILL_EXACT
    // Exercise every supported scale, including half subnormals and exponent transitions.
    auto probe = blobs;
    for (size_t block = 0; block < 3 * packed / 18; ++block) {
        const unsigned bits = 1 + block % 0x68d5u;
        probe[18 * block] = static_cast<uint8_t>(bits);
        probe[18 * block + 1] = static_cast<uint8_t>(bits >> 8);
    }
    weights.upload(probe.data());
    Prefill().verify(weights.p, 0, probe.data());
    weights.upload(blobs.data());
#endif
    std::printf("prompt bitwise_fp16=%d\n", 3 * matrix);
    input.upload(x.data());
    count.upload(&active);
    starts.upload(start);
    ids.upload(tok);
    destinations.upload(dst);
    if (bench) {
        benchmark([&] { return launch(0); });
        resident_window(L, input.p, 1, {8});
        resident_window(L, input.p, 4, {14, 4, 2, 1});
        resident_window(L, input.p, 8, {20, 6, 3, 1, 1, 1, 0, 1});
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
    scratch.read(actual_mid.data(), actual_mid.size());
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
#ifdef BASALT_H64_PREFILL_EXACT
    check(hipMemset(half_weights.p, 0, prompt.size() * sizeof(uint16_t)));
    check(trellis_h64::dequant_gu_f16(expert, expert + packed, ff, hidden, half_weights.p, nullptr, true));
    check(trellis_h64::dequant_down_f16(weights.p + 2 * packed, matrix, half_weights.p + 2 * matrix, nullptr, true));
    std::vector<uint16_t> exact_prompt(3 * matrix);
    half_weights.read(exact_prompt.data());
#endif
    for (int i = 0; i < 3 * matrix; ++i) {
        const bool poisoned = (i < hidden && i % (hidden / 64) == 0) ||
                              (i >= 3 * matrix - ff && (i + 1) % (ff / 64) == 0);
        require(((prompt[i] & 0x7fff) > 0x7c00) == poisoned, "bad prompt scale propagation");
#ifdef BASALT_H64_PREFILL_EXACT
        require(poisoned ? (exact_prompt[i] & 0x7fff) > 0x7c00 : exact_prompt[i] == prompt[i],
                "bad exact prompt scale propagation");
#endif
    }
    std::puts("PASS");
}
