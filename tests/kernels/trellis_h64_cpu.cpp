// Native circular H64 on the CPU, including the real expert layout parser.
#include "basalt/core/trellis_h64.hpp"
#include "basalt/models/qwen4exp/prefill/h64_d275.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/trellis_h64.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define H64_TRIAL_AVX2 1
#endif
#include "trellis_h64_trial.hpp"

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

void check_ranges(cpu::ExpertLayout layout) {
    // Keep real rows and block boundaries but trim the synthetic file to six
    // experts per layer. Q4_K now crosses the validator's 9 MiB read boundary.
    layout.n_expert = 6;
    layout.total = 0;
    for (int l = 0; l < 3; ++l) {
        layout.offset[l] = layout.total;
        layout.total += layout.layer_total_bytes(l);
    }
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("h64-layers-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    basalt::core::FileRange range(path.string(), 37, layout.total);
    std::vector<uint8_t> data(range.offset + range.bytes, 0xff);
    for (int l = 0; l < 3; ++l) {
        for (size_t j = 0; j < layout.layer_total_bytes(l); j += l == 1 ? 18 : 144) {
            auto* p = &data[range.offset + layout.offset[l] + j];
            p[0] = l == 1 ? 1 : 0;
            p[1] = 0;
            if (l != 1) { p[2] = 0; p[3] = 0x80; }  // Q4_K d = +0, dmin = -0
        }
    }
    std::string err;
    auto valid = [&] { err.clear(); return basalt::core::validate_h64_experts(range, layout, err); };
    auto write = [&](uint64_t pos, unsigned bits) {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(range.offset + pos);
        f.put(char(bits)).put(char(bits >> 8));
        require(bool(f), "write scale");
    };
    auto reject = [&](uint64_t pos, unsigned bits) {
        write(pos, bits);
        const bool rejected = !valid();
        require(rejected && err.ends_with("byte " + std::to_string(pos)), "bad scale location: " + err);
        write(pos, 1);
    };
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
    require(valid(), "Q4_K payload must not be read as H64");
    write(0, 0x5455);
    write(2, 0x640f);
    require(valid(), "largest safe Q4_K scales");
    reject(0, 0x5456);
    reject(2, 0x6410);
    reject(layout.offset[1] - 144, 0xbc00);   // negative d
    reject(layout.offset[1], 0);              // H64 zero
    reject(layout.offset[2] - 18, 0x68d6);    // H64 overflow
    reject(layout.offset[2] + 2, 0x7c00);     // infinite dmin
    reject(layout.total - 144, 0x7e00);       // NaN d
    require(valid(), "restored scales");
    range.bytes++;
    require(!valid(), "extra bytes");
    range.bytes -= 2;
    require(!valid(), "short range");
    range.bytes++;
    fs::resize_file(path, data.size() - 1);
    require(!valid(), "truncated file");
    fs::remove(path);
}

void check_q4_cpu_rows() {
    // Scale=1, codes 0 except in the final pair of the second row. Test the
    // high and low nibble, block and row stride, and the 16-byte role header.
    cpu::NativeFmt f;
    std::string err;
    for (int gu : {224, 225}) {
        require(cpu::native_fmt(gu, 225, hidden, ff, f, err, 0.f, gu), "Q4 CPU format");
        std::vector<uint8_t> blob(f.bytes);
        auto set_row = [&](size_t matrix, size_t stride, uint8_t last) {
            uint8_t* row = blob.data() + matrix + 16 + stride;
            for (size_t j = 0; j < stride; j += 34) {
                row[j + 1] = 0x3c;
                std::fill_n(row + j + 2, 32, 0x88);
            }
            row[stride - 1] = last;
        };
        float a[hidden] = {}, y[2] = {-1.f, -1.f};
        const void* src[] = {a};
        float* dest[] = {y};
        set_row(f.down_off, f.d_row, 0x7b);
        a[ff - 2] = 2.f;
        a[ff - 1] = 1.f;
        cpu::native_down_rows(f, blob.data(), src, 1, dest, 1, 2);
        require(y[0] == -1.f && y[1] == 5.f, "Q4 CPU down row");
        if (gu == 225) {
            set_row(0, f.gu_row, 0x98);
            set_row(f.up_off, f.up_row, 0x89);
            a[hidden - 2] = 2.f;
            a[hidden - 1] = 1.f;
            cpu::native_gu_rows(f, blob.data(), src, 1, dest, 1, 2);
            require(y[0] == -1.f && std::abs(y[1] - 2.f / (1.f + std::exp(-1.f))) < 1.e-6f,
                    "Q4 CPU gate and up rows");
        }
    }
}

// D275 interleaves three physical blob sizes. Exercise every projection type
// with one reused blob/activation/output allocation and changing token counts.
void check_mixed_cpu_reuse() {
    constexpr float guard = -12345.25f;
    const float poison = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(275);
    std::vector<uint8_t> blob(basalt::kernels::kH64FullQ4BlobBytes);
    std::vector<float> x(tokens * hidden), a(x.size());
    std::vector<float> h(tokens * (ff + 2)), q(h.size()), y(tokens * (hidden + 2));
    std::vector<float> ref_h(tokens * ff), ref_y(tokens * hidden);
    const void *act[tokens], *hq[tokens];
    float *mid[tokens], *out[tokens];
    for (int t = 0; t < tokens; ++t) {
        act[t] = a.data() + t * hidden;
        mid[t] = h.data() + t * (ff + 2) + 1;
        hq[t] = q.data() + t * (ff + 2) + 1;
        out[t] = y.data() + t * (hidden + 2) + 1;
    }
    // Return to H64 after the larger Q4 blobs. A decoder cached by an earlier
    // call's format or offsets must not survive either direction of the switch.
    for (int variant : {0, 1, 2, 0}) {
        const int gu = variant == 2 ? basalt::kernels::kH64DownQ4 : type;
        const int down = variant == 0 ? type : basalt::kernels::kH64DownQ4;
        cpu::NativeFmt f;
        std::string err;
        require(cpu::native_fmt(gu, down, hidden, ff, f, err, 0.f, gu), "reused mixed CPU format");
        require(f.gu_act == cpu::kNativeActF32 && f.d_act == cpu::kNativeActF32, "mixed CPU F32 activations");
        std::fill(blob.begin(), blob.end(), 0xff);
        auto fill_matrix = [&](int fmt, size_t offset, size_t bytes, const unsigned char (&tag)[16]) {
            auto* p = blob.data() + offset;
            const int block = fmt == type ? 18 : 34;
            if (fmt != type) {
                std::memcpy(p, tag, sizeof(tag));
                p += sizeof(tag);
                bytes -= sizeof(tag);
            }
            for (size_t j = 0; j < bytes; j += block) {
                const unsigned scale = 0x1800u + rng() % 0x800u;
                p[j] = uint8_t(scale);
                p[j + 1] = uint8_t(scale >> 8);
                for (int k = 2; k < block; ++k) p[j + k] = uint8_t(rng());
            }
        };
        fill_matrix(gu, 0, f.up_off, basalt::kernels::kH64GateQ4Header);
        fill_matrix(gu, f.up_off, f.down_off - f.up_off, basalt::kernels::kH64UpQ4Header);
        fill_matrix(down, f.down_off, f.bytes - f.down_off, basalt::kernels::kH64DownQ4Header);
        for (int nt : {tokens, 1, 0}) {
            // New inputs and poisoned active rows make skipping a kernel fail,
            // even after a successful call with the same destination pointers.
            for (auto& v : x) v = (int(rng() >> 8) - 8388608) / 8388608.f;
            std::fill(h.begin(), h.end(), guard);
            std::fill(q.begin(), q.end(), guard);
            std::fill(y.begin(), y.end(), guard);
            for (int t = 0; t < nt; ++t) {
                cpu::native_quant_act(f, x.data() + t * hidden, a.data() + t * hidden);
                std::fill_n(mid[t], ff, poison);
                std::fill_n(out[t], hidden, poison);
            }
            h64_trial::expert(f, blob.data(), x.data(), ref_h.data(), ref_y.data(), nt, false);
            cpu::native_gu_rows(f, blob.data(), act, nt, mid, 17, ff);
            cpu::native_gu_rows(f, blob.data(), act, nt, mid, 0, 17);
            for (int t = 0; t < nt; ++t)
                cpu::native_quant_h(f, mid[t], q.data() + t * (ff + 2) + 1);
            cpu::native_down_rows(f, blob.data(), hq, nt, out, 43, hidden);
            cpu::native_down_rows(f, blob.data(), hq, nt, out, 0, 43);
            auto check = [&](const std::vector<float>& actual, const std::vector<float>& reference, int width) {
                for (int t = 0; t < tokens; ++t) {
                    const float* row = actual.data() + t * (width + 2);
                    require(row[0] == guard && row[width + 1] == guard, "mixed CPU token guard overwritten");
                    if (t < nt) {
                        require(!std::memcmp(row + 1, reference.data() + t * width, width * sizeof(float)),
                                "mixed CPU reused output differs from portable reference");
                        require(std::all_of(row + 1, row + width + 1, [](float v) { return std::isfinite(v); }),
                                "mixed CPU output retained poison");
                    } else {
                        require(std::all_of(row + 1, row + width + 1, [](float v) { return v == guard; }),
                                "mixed CPU wrote an inactive token");
                    }
                }
            };
            check(h, ref_h, ff);
            check(q, ref_h, ff);
            check(y, ref_y, hidden);
        }
    }
    std::puts("H64/down-Q4/full-Q4 reused buffers: portable parity, token guards, nt=3/1/0 passed");
}

void check_mixed_down() {
    constexpr int wide = 1146896, narrow = 884736;
    cpu::NativeFmt fmt;
    std::string err;
    require(cpu::native_fmt(type, 225, hidden, ff, fmt, err, 0.f, type) && fmt.bytes == wide &&
            fmt.down_off == 2 * packed && fmt.d_row == 272 && fmt.d_type == 225, "mixed-down native format");
    constexpr int q4_matrix = 557072, full = 1671216;
    require(cpu::native_fmt(225, 225, hidden, ff, fmt, err, 0.f, 225) && fmt.bytes == full &&
            fmt.up_off == q4_matrix && fmt.down_off == 2 * q4_matrix && fmt.gu_row == 1088 &&
            fmt.up_row == 1088 && fmt.d_row == 272 && fmt.gu_type == 225 && fmt.up_type == 225 &&
            fmt.d_type == 225, "full Q4 native format");
    const std::string header = "# experts v8: (n_expert 256)\n";
    const std::string marker = "# format trellis-h64-mixed-down-v1 table_sha256 "
                               "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f\n";
    const std::string layer = "0 224 224 0 1146896 224\n";
    const std::string first = "e 0 0 224 225 224 1146896\n";
    std::string rest, second;
    for (int e = 255; e >= 0; --e) {
        if (e) rest += "e 0 " + std::to_string(e) + (e == 16 ? " 224 225 224 1146896\n" : " 224 224 224 884736\n");
        second += "e 1 " + std::to_string(e) + " 224 224 224 884736\n";
    }
    const auto prefix = header + marker + layer;
    const auto text = prefix + rest + first;
    auto parse = [&](const std::string& input, int layers = 1) {
        err.clear();
        return cpu::expert_layout_load_text(input, layers, 256, err, hidden, ff);
    };
    auto reject = [&](const std::string& input, int layers = 1) {
        require(!parse(input, layers) && !err.empty(), "expected mixed-down rejection");
    };
    reject(header + layer + rest + first);
    reject(header + marker + marker + layer + rest + first);
    reject(header + marker.substr(0, marker.size() - 2) + "0\n" + layer + rest + first);
    reject("# experts v7: (n_expert 256)\n" + marker + layer + rest + first);
    reject(header + marker + "0 224 225 0 1146896 224\n" + rest + first);
    reject(header + marker + "0 224 224 0 1146897 224\n" + rest + first);
    reject(prefix);
    reject(prefix + rest);
    reject(text + first);
    for (const char* invalid : {"225 225 224 1146896", "224 225 225 1146896", "224 12 224 1146896",
                                "224 224 224 1146896", "224 225 224 884736", "224 225 224 1146896 extra"})
        reject(prefix + rest + "e 0 0 " + invalid + "\n");
    constexpr uint64_t total = 254 * narrow + 2 * wide;
    reject(text + "1 224 224 " + std::to_string(total + 1) + " 1146896 224\n" + second, 2);
    require(parse(text + "1 224 224 " + std::to_string(total) + " 1146896 224\n" + second, 2) &&
            cpu::expert_layout().total == total + 256 * narrow, "mixed-down variable layer counts");
    require(parse(text), "mixed-down v8 layout");
    auto layout = cpu::expert_layout();
    require(layout.total == total && layout.fmt[0].bytes == narrow && layout.max_blob == wide &&
            layout.blob_size(0, 0) == wide && layout.blob_size(0, 1) == narrow &&
            layout.blob_offset(0, 16) == wide + 15 * narrow && layout.d_type(0, 16) == 225 &&
            layout.blob_offset(0, 255) == total - narrow, "mixed-down packed offsets");

    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("h64-down-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto full_prefix = header + marker + "0 224 224 0 1671216 224\n";
    const std::string premium = "e 0 0 225 225 225 1671216\n";
    reject(prefix + rest + premium);
    reject(full_prefix + rest + first);
    for (const char* invalid : {"225 224 225 1671216", "225 225 224 1671216", "224 225 225 1671216",
                                "225 225 225 1146896", "224 225 224 1671216"})
        reject(full_prefix + rest + "e 0 0 " + invalid + "\n");
    auto three = rest;
    const std::string plain = "e 0 2 224 224 224 884736\n";
    three.replace(three.find(plain), plain.size(), "e 0 2 225 225 225 1671216\n");
    require(parse(full_prefix + three + first), "three-tier v8 layout");
    layout = cpu::expert_layout();
    constexpr int full_start = wide + narrow;
    require(layout.total == total + full - narrow && layout.max_blob == full && layout.fmt[0].bytes == narrow &&
            layout.blob_size(0, 2) == full && layout.blob_offset(0, 2) == full_start &&
            layout.blob_offset(0, 3) == full_start + full && layout.gu_type(0, 2) == 225 &&
            layout.up_type(0, 2) == 225 && layout.d_type(0, 2) == 225, "three-tier packed offsets");
    basalt::core::FileRange range(path.string(), 7, layout.total);
    constexpr int down = 2 * packed;
    std::vector<char> h64(narrow, 1), q4(wide, 1);
    std::memcpy(q4.data() + down, "\0\0H64Q4D\0\0\0\0\0\0\0", 16);
    std::vector<char> all_q4(full, 1);
    std::memcpy(all_q4.data(), "\0\0H64Q4G\0\0\0\0\0\0\0", 16);
    std::memcpy(all_q4.data() + q4_matrix, "\0\0H64Q4U\0\0\0\0\0\0\0", 16);
    std::memcpy(all_q4.data() + 2 * q4_matrix, "\0\0H64Q4D\0\0\0\0\0\0\0", 16);
    q4[wide - 34] = char(0xff);
    q4[wide - 33] = char(0x6f);
    {
        std::ofstream file(path, std::ios::binary);
        file.write("padding", 7);
        for (int e = 0; e < 256; ++e) {
            const auto& blob = e == 2 ? all_q4 : (e == 0 || e == 16 ? q4 : h64);
            file.write(blob.data(), blob.size());
        }
        require(bool(file), "write mixed-down fixture");
    }
    auto valid = [&] { err.clear(); return basalt::core::validate_h64_experts(range, layout, err); };
    if (!valid()) require(false, err);
    layout.expert_off[0][1]++;
    require(!valid(), "invalid expert offset");
    layout.expert_off[0][1]--;
    auto write = [&](int pos, unsigned bits) {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(range.offset + pos);
        f.put(char(bits)).put(char(bits >> 8));
        require(bool(f), "write mixed-down corruption");
    };
    for (int start : {0, q4_matrix, 2 * q4_matrix}) {
        const int pos = full_start + start;
        write(pos + 6, '4' | ((start == 0 ? 'U' : 'G') << 8));
        require(!valid() && err.ends_with("byte " + std::to_string(pos)), "wrong Q4 matrix role");
        write(pos + 6, '4' | (unsigned(all_q4[start + 7]) << 8));
        for (int scale : {pos + 16, pos + q4_matrix - 34}) {
            write(scale, 0x7000);
            require(!valid() && err.ends_with("byte " + std::to_string(scale)), "unsafe full Q4 scale");
            write(scale, 0x0101);
        }
    }
    for (int pos : {down, down + 6, down + 14}) {
        write(pos, 1);
        require(!valid() && err.ends_with("byte " + std::to_string(down)), "invalid Q4 header");
        write(pos, unsigned(q4[pos]) | (unsigned(q4[pos + 1]) << 8));
    }
    for (unsigned bits : {0u, 0x7000u, 0x8000u, 0x7c00u, 0x7e00u}) {
        write(wide - 34, bits);
        require(!valid() && err.ends_with("byte " + std::to_string(wide - 34)), "unsafe Q4 scale");
    }
    write(wide - 34, 0x6fff);
    for (int pos : {0, down - 18, wide + down}) {
        write(pos, 0x68d6);
        require(!valid() && err.ends_with("byte " + std::to_string(pos)), "unsafe mixed H64 scale");
        write(pos, 0x0101);
    }
    fs::remove(path);
}

void check_mixed_layout() {
    std::string err;
    const std::string header = "# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert 256)\n";
    const std::string marker = std::string(basalt::kernels::kTrellisH64Marker) + "\n";
    const std::string q = "0 12 12 0 1769472 12\n", h = "1 224 224 452984832 884736 224\n";
    const std::string last = "2 12 12 679477248 1769472 12\n";
    auto parse = [&](const std::string& text, int layers, int experts = 256) {
        err.clear();
        return cpu::expert_layout_load_text(text, layers, experts, err, hidden, ff);
    };
    require(parse(header + marker + q + h + last, 3), "valid Q4_K/H64/Q4_K");
    const auto& layout = cpu::expert_layout();
    require(basalt::core::has_h64_experts(layout), "H64 after a Q4_K first layer");
    check_ranges(layout);
    require(layout.max_blob == 1769472 && layout.total == 1132462080 &&
            layout.blob_offset(0, 255) == 452984832 - 1769472 &&
            layout.blob_offset(1, 255) == 679477248 - 884736 &&
            layout.blob_offset(2, 255) == layout.total - 1769472, "mixed offsets");
    require(layout.fmt[0].gu_row == 1152 && layout.fmt[0].d_row == 288 &&
            layout.fmt[0].down_off == 1179648 && layout.fmt[1].down_off == 589824, "mixed rows");
    require(parse(header + marker + "0 224 224 0 884736 224\n1 12 12 226492416 1769472 12\n", 2),
            "valid H64/Q4_K");
    require(!parse(header + marker + q, 1), "marker without H64");
    // The unset offset sentinel must not let a second row hide the only H64 layer.
    require(!parse(header + marker + "0 224 224 18446744073709551615 884736 224\n" + q, 1),
            "duplicate layer using the unset offset");
    require(!parse(header + q + h, 2), "missing marker");
    require(!parse(header + q + marker + h, 2), "late marker");
    require(!parse(header + marker + "0 224 224 0 884736 224\n1 8 8 226492416 3342336 8\n", 2),
            "H64/Q8_0");
    require(!parse(header + marker + "0 12 12 0 1769472 -1\n" + h, 2), "implicit Q4_K up");
    require(!parse(header + marker + "0 12 12 0 1769472 12 extra\n" + h, 2), "extra Q4_K columns");
    require(!parse(header + marker + "0 12 12 0 1769471 12\n" + h, 2), "short Q4_K slot");
    require(!parse(header + marker + q + "1 224 224 452984831 884736 224\n", 2), "overlap");
    require(!parse(header + marker + q + "1 224 224 452984833 884736 224\n", 2), "gap");
    require(!parse("# experts v7: (n_expert 2)\n" + marker + q + "1 224 224 3538944 884736 224\n", 2, 2),
            "pruned mixed pack");
    require(parse(header + q, 1), "unmarked Q4_K");
    require(!basalt::core::has_h64_experts(cpu::expert_layout()), "ordinary Q4_K pack");

    // Real geometry and 64-bit offsets, without materializing the weights.
    std::string full = header + marker;
    uint64_t offset = 0;
    for (int l = 0; l < 40; ++l) {
        const bool q4 = l % 2 == 0;
        full += std::to_string(l) + (q4 ? " 12 12 " : " 224 224 ") + std::to_string(offset) +
                (q4 ? " 1769472 12\n" : " 884736 224\n");
        offset += q4 ? 452984832 : 226492416;
    }
    require(parse(full, 40) && layout.total == 13589544960ull &&
            layout.blob_offset(39, 255) == layout.total - 884736, "40-layer mixed layout");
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

void check_d275_policy() {
    using namespace basalt::kernels;
    using basalt::prefill::is_d275_layout;
    cpu::ExpertLayout layout;
    layout.version = 8;
    layout.native = true;
    layout.n_layers = 40;
    layout.n_expert = 256;
    layout.fmt.resize(40);
    for (auto& f : layout.fmt) {
        f.n_embd = hidden;
        f.n_ff = ff;
        f.gu_type = f.up_type = f.d_type = kTrellisH64;
    }
    for (int l = 0; l < 40; ++l) {
        layout.expert_off.emplace_back(256);
        layout.expert_bytes.emplace_back(256);
        layout.expert_gu_type.emplace_back(256);
        layout.expert_up_type.emplace_back(256);
        layout.expert_d_type.emplace_back(256);
        uint64_t offset = 0;
        for (int e = 0; e < 256; ++e) {
            const int rank = (37 * e + l) % 256;
            const int gu = rank < 32 ? kH64DownQ4 : kTrellisH64;
            const int d = rank < 128 ? kH64DownQ4 : kTrellisH64;
            layout.expert_off[l][e] = offset;
            layout.expert_gu_type[l][e] = layout.expert_up_type[l][e] = gu;
            layout.expert_d_type[l][e] = d;
            layout.expert_bytes[l][e] = h64_v8_blob_bytes(gu, d, gu);
            offset += layout.expert_bytes[l][e];
        }
    }
    require(is_d275_layout(layout), "D275 policy with non-contiguous Q4 experts");
    auto reject = [&](auto mutate) {
        auto other = layout;
        mutate(other);
        require(!is_d275_layout(other), "unexpected compact D275 policy");
    };
    reject([](auto& v) { v.native = false; });
    reject([](auto& v) { v.version = 7; });
    reject([](auto& v) { v.n_layers--; });
    reject([](auto& v) { v.fmt.back().n_ff++; });
    reject([](auto& v) { v.expert_d_type.back().pop_back(); });
    reject([](auto& v) { v.expert_gu_type.clear(); });
    reject([](auto& v) { v.expert_bytes[1][2]++; });
    reject([](auto& v) { v.expert_up_type[0][0] = kTrellisH64; });
    reject([](auto& v) {
        v.expert_gu_type[0][0] = v.expert_up_type[0][0] = kTrellisH64;
        v.expert_bytes[0][0] = kH64MixedBlobBytes;
    });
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

int main(int argc, char** argv) {
    const bool bench = (argc == 2 || argc == 3) && std::string(argv[1]) == "--bench-avx2";
    if (argc != 1 && !bench) {
        require(argc == 3 && std::string(argv[1]) == "--verify-mixed",
                "usage: trellis_h64_cpu [--verify-mixed MODEL.basalt | --bench-avx2 [expert.bin]]");
        basalt::core::ModelFile model;
        std::string error;
        std::vector<uint8_t> text;
        if (!model.open(argv[2], error) || !model.read("experts.layout", text, error) ||
            !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 40, 256, error, hidden, ff))
            require(false, error);
        const auto& layout = cpu::expert_layout();
        if (layout.version == 8) {
            if (!basalt::core::validate_h64_experts(model.range("experts"), layout, error))
                require(false, error);
            int promoted = 0;
            for (const auto& layer : layout.expert_d_type)
                promoted += int(std::count(layer.begin(), layer.end(), basalt::kernels::kH64DownQ4));
            int full = 0;
            for (const auto& layer : layout.expert_gu_type)
                full += int(std::count(layer.begin(), layer.end(), basalt::kernels::kH64DownQ4));
            std::printf("Verified mixed v8 pack: %d H64, %d Q4 down only, %d full Q4, %llu expert bytes\n",
                        40 * 256 - promoted, promoted - full, full, (unsigned long long) layout.total);
            return 0;
        }
        const auto promoted = std::count_if(layout.fmt.begin(), layout.fmt.end(),
                                            [](const auto& layer) { return layer.gu_type == 12; });
        require(promoted > 0 && promoted < 40 && layout.n_expert == 256, "expected mixed H64/Q4_K layers");
        if (!basalt::core::validate_h64_experts(model.range("experts"), layout, error))
            require(false, error);
        std::printf("Verified mixed pack: %d Q4_K layers, %d H64 layers, %llu expert bytes\n",
                    int(promoted), 40 - int(promoted), (unsigned long long) layout.total);
        return 0;
    }
    check_q4_cpu_rows();
    check_mixed_cpu_reuse();
    check_d275_policy();
    check_mixed_down();
    check_mixed_layout();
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
    if (bench && argc == 3) {
        std::ifstream input(argv[2], std::ios::binary);
        input.read(reinterpret_cast<char*>(blob.data()), blob.size());
        require(input && input.peek() == std::ifstream::traits_type::eof() && !input.bad(),
                "expected exactly one 884736-byte circular H64 expert");
        for (size_t i = 0; i < blob.size(); i += 18) {
            const unsigned scale = blob[i] | (blob[i + 1] << 8);
            require(scale > 0 && scale <= 0x68d5, "invalid expert scale");
        }
        std::puts("Benchmark input: supplied H64 expert, synthetic activations");
    } else if (bench) {
        std::puts("Benchmark input: synthetic H64 expert and activations");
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

    auto check_row = []<int Width>(const uint8_t* src, float (&row)[Width]) {
        reference_row(src, Width, row);
#if defined(H64_TRIAL_AVX2)
        if (cpu::cpu_avx2_ok()) {
            float decoded[Width];
            h64_trial::decode(src, decoded);
            require(!std::memcmp(row, decoded, sizeof(row)), "AVX2 weights differ from dense Walsh reference");
        }
#endif
    };
    Errors gu, down;
    float g[hidden], u[hidden], d[ff];
    std::vector<double> expected(tokens * ff);
    for (int r = 0; r < ff; ++r) {
        check_row(blob.data() + r * 576, g);
        check_row(blob.data() + packed + r * 576, u);
        for (int t = 0; t < tokens; ++t) {
            const double gate = dot(g, &x[t * hidden], hidden), up = dot(u, &x[t * hidden], hidden);
            expected[t * ff + r] = gate * up / (1. + std::exp(-gate));
            gu.add(mid[t][r], expected[t * ff + r]);
        }
    }
    for (int r = 0; r < hidden; ++r) {
        check_row(blob.data() + 2 * packed + r * 144, d);
        for (int t = 0; t < tokens; ++t) {
            double sum = 0.;
            for (int j = 0; j < ff; ++j) sum += d[j] * expected[t * ff + j];
            down.add(out[t][r], sum);
        }
    }
    std::printf("H64 FP64 reference: gu max_abs=%g max_rel=%g, down max_abs=%g max_rel=%g\n",
                gu.absolute, gu.relative, down.absolute, down.relative);

#if defined(H64_TRIAL_AVX2)
    {
        const bool has_avx2 = cpu::cpu_avx2_ok();
        std::vector<float> trial_h(h.size()), trial_y(y.size());
        for (int nt : {1, tokens}) {
            auto run = [&](bool trial) {
                if (trial) {
                    h64_trial::expert(f, blob.data(), a.data(), trial_h.data(), trial_y.data(), nt);
                } else {
                    cpu::native_gu_rows(f, blob.data(), act, nt, mid, 0, ff);
                    const void* direct[tokens];
                    for (int t = 0; t < nt; ++t) direct[t] = mid[t];
                    cpu::native_down_rows(f, blob.data(), direct, nt, out, 0, hidden);
                }
            };
            // Detect missing writes even when a previous run used the same first token.
            const float poison = std::numeric_limits<float>::quiet_NaN();
            std::fill(trial_h.begin(), trial_h.end(), poison);
            std::fill(trial_y.begin(), trial_y.end(), poison);
            std::fill(h.begin(), h.end(), poison);
            std::fill(y.begin(), y.end(), poison);
            run(false);
            // Even in an opt-in build, compare native outputs to the portable
            // decoder, with the same ordered double dot and SwiGLU rounding.
            h64_trial::expert(f, blob.data(), a.data(), trial_h.data(), trial_y.data(), nt, false);
            require(!std::memcmp(h.data(), trial_h.data(), nt * ff * sizeof(float)) &&
                    !std::memcmp(y.data(), trial_y.data(), nt * hidden * sizeof(float)),
                    "native and portable H64 outputs differ");
            if (!has_avx2) continue;
            std::fill(trial_h.begin(), trial_h.end(), poison);
            std::fill(trial_y.begin(), trial_y.end(), poison);
            run(true);
            require(!std::memcmp(h.data(), trial_h.data(), nt * ff * sizeof(float)) &&
                    !std::memcmp(y.data(), trial_y.data(), nt * hidden * sizeof(float)),
                    "AVX2 and native H64 outputs differ");
            std::printf("AVX2 nt=%d gate/up and down bitwise equal, max_abs=0 max_rel=0 vs native\n", nt);
            if (!bench) continue;
            // Same resident blob and F32 input, no activation copies.
            // Alternate order and report every sample. Bytes count weights only.
            run(false);
            run(true);
            for (int round = 0; round < 4; ++round) {
                for (bool trial : {false, true, true, false}) {
                    using clock = std::chrono::steady_clock;
                    const auto start = clock::now();
                    run(trial);
                    const double us = std::chrono::duration<double, std::micro>(clock::now() - start).count();
                    require(!std::memcmp(h.data(), trial_h.data(), nt * ff * sizeof(float)) &&
                            !std::memcmp(y.data(), trial_y.data(), nt * hidden * sizeof(float)), "benchmark parity");
                    std::printf("nt=%d round=%d %s %.2f us %.4f logical GB/s\n",
                                nt, round, trial ? "avx2" : "native", us, blob.size() / (1000. * us));
                }
            }
        }
    }
    if (!cpu::cpu_avx2_ok()) {
        require(!bench, "AVX2 unavailable");
        std::puts("Skipping H64 AVX2 trial (CPU or OS support unavailable)");
    }
#else
    require(!bench, "H64 AVX2 trial requires x86-64");
#endif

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
#if defined(H64_TRIAL_AVX2)
            if (cpu::cpu_avx2_ok()) {
                if (p == 2 * packed) h64_trial::decode(blob.data() + p, d);
                else h64_trial::decode(blob.data() + p, g);
                require(std::isnan(p == 2 * packed ? d[0] : g[0]), "invalid AVX2 scale did not propagate NaN");
            }
#endif
            blob[i] = lo;
            blob[i + 1] = hi;
        }
    }
    std::printf("H64 v8 mixed-down and v7 H64/Q4_K layouts, ranges, native F32 expert, batch invariance and scale checks passed\n");
    return 0;
}
