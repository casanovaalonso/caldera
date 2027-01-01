// Fused H64/Q4 prompt projections against exact expansion + the generic
// FP16 GEMM, and an independent scalar inverse transform + FP64 dot products.
// --bench also times hot weights on one synchronized HIP stream.
#include "models/qwen4exp/prefill/h64_tile.cuh"
#include "models/qwen4exp/prefill/grouped_h64.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/cpu/trellis_h64.hpp"
#include "basalt/ggml/ggml.h"
#include "circular.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace tile = basalt::prefill::h64_tile;
namespace gpu = basalt::kernels;

void check(hipError_t status, const char* expr, int line) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "line %d %s: %s\n", line, expr, hipGetErrorString(status));
        std::exit(2);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CHECK(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { CHECK(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

constexpr int max_rows = 129, guard = 128;
constexpr std::array<int, 20> lengths{1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 128, 129};

void random_matrix(std::mt19937& rng, uint8_t* dst, const unsigned char* q4_header) {
    if (q4_header) std::copy_n(q4_header, 16, dst);
    auto* p = dst + (q4_header ? 16 : 0);
    const int stride = q4_header ? 34 : 18;
    for (int i = 0; i < 16384; ++i, p += stride) {
        const unsigned scale = 0x2000 + (rng() & 0xfff);
        p[0] = scale & 255;
        p[1] = scale >> 8;
        for (int j = 2; j < stride; ++j) p[j] = rng() & 255;
    }
}

struct Errors {
    double absolute = 0, relative = 0, normalized = 0;
    void add(double got, double ref, double norm) {
        const double diff = std::abs(ref - got);
        absolute = std::max(absolute, diff);
        relative = std::max(relative, diff / std::max(std::abs(ref), 1e-30));
        normalized = std::max(normalized, diff / std::max(norm, 1e-30));
    }
};

template<bool GU, bool Q4>
struct Projection {
    static constexpr int N = GU ? 1024 : 2048, K = GU ? 2048 : 512, SK = GU ? 8 : 4;
    static constexpr int stride = Q4 ? gpu::kH64Q4MatrixBytes : gpu::kH64MatrixBytes;
    static constexpr int capacity = max_rows * N + 2 * guard;
    static constexpr int bytes = stride * (GU ? 2 : 1);
    basalt::prefill::Gemm& gemm;
    hipStream_t stream;
    Device<uint8_t> packed{bytes};
    Device<uint16_t> expanded{N * K}, input{max_rows * K};
    Device<float> before{capacity}, after{capacity}, grouped{2 * capacity};
    std::vector<uint16_t> original = std::vector<uint16_t>(max_rows * K);
    std::vector<double> ref = std::vector<double>(max_rows * N);
    std::vector<double> magnitude = std::vector<double>(max_rows * N);

    Projection(basalt::prefill::Gemm& g, hipStream_t s) : gemm(g), stream(s) {
        std::mt19937 rng(981 + N + Q4);
        std::vector<uint8_t> host(bytes);
        for (int i = 0; i < bytes; i += stride) {
            const auto* header = GU ? (i ? gpu::kH64UpQ4Header : gpu::kH64GateQ4Header) : gpu::kH64DownQ4Header;
            random_matrix(rng, host.data() + i, Q4 ? header : nullptr);
        }
        for (auto& h : original) {
            const unsigned r = rng();
            h = (r & 0x8000) | ((r & 7) ? (0x2200 + (r & 0x19ff)) : 0);
        }
        CHECK(hipMemcpy(packed.p, host.data(), bytes, hipMemcpyHostToDevice));
        reference(host);
    }

    void reference(const std::vector<uint8_t>& host) {
        std::vector<double> weights(N * K), x(original.size());
        for (int r = 0; r < N; ++r) {
            const auto* src = host.data() + ((GU && (r & 1)) ? stride : 0);
            const int row = GU ? r / 2 : r;
            float w[K];
            if constexpr (Q4) {
                for (int j = 0; j < K; ++j) {
                    const auto* b = src + 16 + (row * (K / 64) + j / 64) * 34;
                    const float scale = ggml_fp16_to_fp32(uint16_t(b[0] | (b[1] << 8)));
                    const int code = (b[2 + (j % 64) / 2] >> (4 * (j % 2))) & 15;
                    w[j] = scale * (code - 8);
                }
            } else {
                gpu::cpu::h64_decode_row_scalar(src + row * (K / 64) * 18, w);
            }
            for (int j = 0; j < K; ++j) weights[r * K + j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w[j]));
        }
        for (size_t j = 0; j < x.size(); ++j) x[j] = ggml_fp16_to_fp32(original[j]);
        for (int i = 0; i < max_rows; ++i) {
            for (int r = 0; r < N; ++r) {
                double sum = 0, norm = 0;
                for (int j = 0; j < K; ++j) {
                    const double v = x[i * K + j] * weights[r * K + j];
                    sum += v;
                    norm += std::abs(v);
                }
                ref[i * N + r] = sum;
                magnitude[i * N + r] = norm;
            }
        }
    }

    void expand() {
        if constexpr (GU) {
            CHECK(trellis_h64::dequant_gu_f16(packed.p, packed.p + stride, 512, 2048, expanded.p, stream, true));
        } else {
            CHECK(trellis_h64::dequant_down_f16(packed.p, N * K, expanded.p, stream, true));
        }
    }

    bool verify() {
        std::vector<float> a(capacity), b(capacity), group(2 * capacity);
        std::vector<uint16_t> reordered(original.size());
        Errors errors;
        size_t tested = 0, batch_tested = 0;
        expand();
        for (const int t : lengths) {
            // small joins multiple independently routed windows. The reference
            // issues a fresh GEMM with no more than 32 rows for each one.
            for (bool small : {false, true}) {
                if (small && (t <= 32 || t > 128)) continue;
                const int offset = (max_rows + 1 - t) % max_rows;
                for (int i = 0; i < t; ++i)
                    std::copy_n(original.data() + ((offset + i) % max_rows) * K, K, reordered.data() + i * K);
                CHECK(hipMemcpyAsync(input.p, reordered.data(), t * K * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                CHECK(hipMemsetAsync(before.p, 0xff, capacity * sizeof(float), stream));
                CHECK(hipMemsetAsync(after.p, 0xff, capacity * sizeof(float), stream));
                const int limit = small ? 32 : t;
                for (int first = 0; first < t; first += limit)
                    gemm.f16(input.p + first * K, expanded.p, before.p + guard + first * N,
                             std::min(limit, t - first), N, K);
                CHECK((tile::project<GU, Q4>(input.p, packed.p, after.p + guard, t, stream, small)));

                // A one-row tail shares a grid with the longest member.
                const bool batch = small || t <= 32;
                if (batch) {
                    CHECK(hipMemsetAsync(grouped.p, 0xff, group.size() * sizeof(float), stream));
                    tile::Batch items{};
                    items.items[0] = {input.p, packed.p, grouped.p + guard, t};
                    items.items[1] = {input.p + (t - 1) * K, packed.p, grouped.p + capacity + guard, 1};
                    CHECK((tile::project_grouped<GU, Q4, SK>(items, 2, t, stream)));
                    CHECK(hipMemcpyAsync(group.data(), grouped.p, group.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                }
                CHECK(hipMemcpyAsync(a.data(), before.p, capacity * sizeof(float), hipMemcpyDeviceToHost, stream));
                CHECK(hipMemcpyAsync(b.data(), after.p, capacity * sizeof(float), hipMemcpyDeviceToHost, stream));
                CHECK(hipStreamSynchronize(stream));

                auto bits = [](float f) { return std::bit_cast<unsigned>(f); };
                for (int i = 0; i < capacity; ++i) {
                    const bool inside = i >= guard && i < guard + t * N;
                    const unsigned last = i >= guard && i < guard + N ? bits(a[i + (t - 1) * N]) : ~0u;
                    if (bits(a[i]) != bits(b[i]) || (inside ? !std::isfinite(b[i]) : bits(b[i]) != ~0u) ||
                        (batch && (bits(a[i]) != bits(group[i]) || bits(group[i + capacity]) != last))) {
                        std::fprintf(stderr, "Mismatch GU=%d Q4=%d T=%d small=%d index=%d old=%a new=%a grouped=%a\n",
                                     GU, Q4, t, small, i - guard, a[i], b[i], group[i]);
                        return false;
                    }
                    if (!inside) continue;
                    const int j = (i - guard + offset * N) % (max_rows * N);
                    errors.add(b[i], ref[j], magnitude[j]);
                }
                tested += t * N;
                if (batch) batch_tested += (t + 1) * N;
            }
        }
        std::printf("GU=%d Q4=%d identical=%zu grouped=%zu max_abs=%.9g max_rel=%.9g normalized=%.9g\n",
                    GU, Q4, tested, batch_tested, errors.absolute, errors.relative, errors.normalized);
        return errors.normalized <= 5e-6;
    }

    void time_hot() {
        using Clock = std::chrono::steady_clock;
        constexpr int repeats = 256;
        for (int t : {8, 32, 64, 128}) {
            for (bool fused : {false, true, true, false}) {
                CHECK(hipStreamSynchronize(stream));
                const auto start = Clock::now();
                for (int i = 0; i < repeats; ++i) {
                    if (fused) {
                        CHECK((tile::project<GU, Q4>(input.p, packed.p, after.p + guard, t, stream)));
                    } else {
                        expand();
                        gemm.f16_expert(input.p, expanded.p, before.p + guard, t, N, K, true);
                    }
                }
                CHECK(hipStreamSynchronize(stream));
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
                // Logical reads and writes, including the old FP16 intermediate.
                const double traffic = bytes + t * K * 2 + t * N * 4 + (fused ? 0 : 4 * N * K);
                std::printf("GU=%d Q4=%d T=%d %c us=%.4f logical_GBps=%.2f\n",
                            GU, Q4, t, fused ? 'B' : 'A', us, traffic / (us * 1000));
            }
        }
    }
};

template<bool GU, bool Q4>
bool test(basalt::prefill::Gemm& gemm, hipStream_t stream, bool bench) {
    Projection<GU, Q4> p(gemm, stream);
    if (!p.verify()) return false;
    if (bench) p.time_hot();
    return true;
}

// Compare the entire queued layer, including the two ends of each buffer.
// The all-ones sentinel is a NaN for both output types, so it also catches
// any rows missed by both implementations.
template<class T>
struct Plane {
    size_t size;
    Device<T> ref, got;
    explicit Plane(size_t n, hipStream_t stream) : size(n + 2 * guard), ref(size), got(size) {
        CHECK(hipMemsetAsync(ref.p, 0xff, size * sizeof(T), stream));
        CHECK(hipMemsetAsync(got.p, 0xff, size * sizeof(T), stream));
    }
    bool equal(const char* label, hipStream_t stream) const {
        std::vector<T> a(size), b(size);
        CHECK(hipMemcpyAsync(a.data(), ref.p, size * sizeof(T), hipMemcpyDeviceToHost, stream));
        CHECK(hipMemcpyAsync(b.data(), got.p, size * sizeof(T), hipMemcpyDeviceToHost, stream));
        CHECK(hipStreamSynchronize(stream));
        for (size_t i = 0; i < size; ++i) {
            const bool inside = i >= guard && i < size - guard;
            const bool valid = [&]() {
                if constexpr (sizeof(T) == 4)
                    return inside ? std::isfinite(a[i]) : std::bit_cast<unsigned>(a[i]) == ~0u;
                else
                    return inside ? (a[i] & 0x7c00) != 0x7c00 : a[i] == 0xffff;
            }();
            if (!valid || std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
                std::fprintf(stderr, "Grouped %s mismatch at index %lld (including signed zero and guard bits)\n",
                             label, static_cast<long long>(i) - guard);
                return false;
            }
        }
        return true;
    }
};

using Counts = std::array<int, 16>;  // original 256-token windows for one expert

bool check_layer(basalt::prefill::Gemm& gemm, hipStream_t stream, int windows, const std::vector<Counts>& counts) {
    namespace group = basalt::prefill::grouped_h64;
    constexpr int n = 2048, ff = 512;
    std::mt19937 rng(1701 + windows);
    std::vector<group::Resident> experts;
    std::vector<int32_t> tokens;
    Device<uint8_t> weights(counts.size() * gpu::kH64FullQ4BlobBytes);
    std::vector<uint8_t> blob(gpu::kH64FullQ4BlobBytes);
    for (size_t e = 0; e < counts.size(); ++e) {
        const bool gate_q4 = e % 3 == 2, down_q4 = e % 3 != 0;
        const int gate_bytes = gate_q4 ? gpu::kH64Q4MatrixBytes : gpu::kH64MatrixBytes;
        const int down_bytes = down_q4 ? gpu::kH64Q4MatrixBytes : gpu::kH64MatrixBytes;
        random_matrix(rng, blob.data(), gate_q4 ? gpu::kH64GateQ4Header : nullptr);
        random_matrix(rng, blob.data() + gate_bytes, gate_q4 ? gpu::kH64UpQ4Header : nullptr);
        random_matrix(rng, blob.data() + 2 * gate_bytes, down_q4 ? gpu::kH64DownQ4Header : nullptr);
        auto* device_blob = weights.p + e * gpu::kH64FullQ4BlobBytes;
        CHECK(hipMemcpy(device_blob, blob.data(), 2 * gate_bytes + down_bytes, hipMemcpyHostToDevice));
        const int offset = static_cast<int>(tokens.size());
        for (int w = 0; w < windows; ++w)
            for (int r = 0; r < counts[e][w]; ++r)
                tokens.push_back(w * 256 + 256 - counts[e][w] + r);
        experts.push_back({device_blob, offset, static_cast<int>(tokens.size()) - offset, gate_q4, down_q4});
    }

    const size_t rows = tokens.size();
    Device<uint16_t> x(rows * n), gate(2 * ff * n), down(n * ff);
    std::vector<uint16_t> input(rows * n);
    for (auto& h : input) h = (rng() & 0x8000) | (0x2200 + (rng() & 0x0fff));
    CHECK(hipMemcpyAsync(x.p, input.data(), input.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    Plane<float> gu(rows * 2 * ff, stream), out(rows * n, stream);
    Plane<uint16_t> h(rows * ff, stream);
    // Independent reference: the counts are known before bucketing. Never
    // consult the layer's segment planner or its split-K selection here.
    for (size_t e = 0; e < experts.size(); ++e) {
        const auto& item = experts[e];
        const auto stride = item.gate_q4 ? gpu::kH64Q4MatrixBytes : gpu::kH64MatrixBytes;
        CHECK(trellis_h64::dequant_gu_f16(item.blob, item.blob + stride, ff, n, gate.p, stream, true));
        CHECK(trellis_h64::dequant_down_f16(item.blob + 2 * stride, n * ff, down.p, stream, true));
        int pos = item.offset;
        for (int w = 0; w < windows; ++w) {
            const int count = counts[e][w];
            if (!count) continue;
            auto* g = gu.ref.p + guard + pos * (2 * ff);
            auto* hidden = h.ref.p + guard + pos * ff;
            gemm.f16(x.p + pos * n, gate.p, g, count, 2 * ff, n);
            basalt::prefill::swiglu_interleaved(g, hidden, count, stream);
            gemm.f16(hidden, down.p, out.ref.p + guard + pos * n, count, n, ff);
            pos += count;
        }
    }
    CHECK(group::layer(experts.data(), static_cast<int>(experts.size()), tokens.data(), x.p, gu.got.p + guard,
                       h.got.p + guard, out.got.p + guard, windows > 1, stream));
    if (!gu.equal("gate/up", stream) || !h.equal("SwiGLU", stream) || !out.equal("down", stream)) return false;
    std::printf("Grouped layer tokens=%d experts=%zu rows=%zu identical_fp32=%zu identical_fp16=%zu\n",
                windows * 256, experts.size(), rows, rows * (2 * ff + n), rows * ff);
    return true;
}

bool test_layers(basalt::prefill::Gemm& gemm, hipStream_t stream) {
    namespace qwen = basalt::models::qwen4exp;
    qwen::active_shape_index_ref() = qwen::kA3bShape;
    if (!check_layer(gemm, stream, 1, {{1}, {32}, {33}, {64}, {65}, {256}})) return false;
    if (!check_layer(gemm, stream, 4, {{1, 0, 32, 33}, {65, 64, 33, 32}, {32, 32, 0, 1},
                                      {256, 1, 256, 1}, {64, 64, 64, 64}, {65, 0, 65, 65}})) return false;
    // Fill each 16-entry queue twice and leave a tail, mixing encodings
    // and all three gate/up split choices in the same pass.
    std::vector<Counts> routes(3 * 33);
    for (size_t e = 0; e < routes.size(); ++e) {
        const int i = static_cast<int>(e / 3), w = static_cast<int>(e % 16);
        routes[e][w] = 1 + i % 32;
        routes[e][(w + 5) % 16] = 33 + i % 32;
        routes[e][(w + 10) % 16] = 65 + i;
    }
    if (!check_layer(gemm, stream, 16, routes)) return false;
    // The longest coalesced runs have 512, 1024 and 4096 rows.
    routes.resize(9);
    for (size_t i = 0; i < routes.size(); ++i) routes[i].fill(i < 3 ? 32 : i < 6 ? 64 : 256);
    return check_layer(gemm, stream, 16, routes);
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) return 2;
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    bool ok;
    {
        basalt::prefill::Gemm gemm;
        std::string err;
        if (!gemm.init(stream, 1024, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        ok = test<true, false>(gemm, stream, bench) && test<false, false>(gemm, stream, bench) &&
             test<true, true>(gemm, stream, bench) && test<false, true>(gemm, stream, bench) &&
             test_layers(gemm, stream);
    }
    CHECK(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
