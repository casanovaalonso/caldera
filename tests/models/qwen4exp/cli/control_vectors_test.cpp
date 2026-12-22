// tests/models/qwen4exp/cli/control_vectors_test.cpp - load_control_vectors on synthetic files (host only): a whole
// vector reaches the upload scaled, and one whose tensor runs past the end of the file is refused.
#include "models/qwen4exp/cli/control_vectors.hpp"

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr int64_t kEmbd = 4096;   // the vector is longer than a page
std::vector<float> g_uploaded;
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A control vector whose direction.1 is all 2.0 and says it starts `offset` bytes into the data.
void write_vector(const std::filesystem::path& path, uint64_t offset, size_t cut) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // n_tensors
    put<uint64_t>(b, 1);             // n_kv
    put_str(b, "general.architecture");
    put<uint32_t>(b, 8);             // string
    put_str(b, "controlvector");
    put_str(b, "direction.1");
    put<uint32_t>(b, 1);             // n_dims
    put<uint64_t>(b, (uint64_t) kEmbd);
    put<uint32_t>(b, 0);             // F32
    put<uint64_t>(b, offset);
    b.resize((b.size() + 31) / 32 * 32, 0);
    for (int64_t j = 0; j < kEmbd; ++j) put<float>(b, 2.0f);
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) (b.size() - cut));
}
}  // namespace

// The device half, replaced: keeps what the loader would upload.
bool basalt::kernels::cvec_upload(const std::vector<float>& dir, const std::vector<float>&, int, int, int, int64_t,
                                  int64_t, std::string&) {
    g_uploaded = dir;
    return true;
}

int main() {
    std::printf("control_vectors_test\n");
    const auto path = std::filesystem::temp_directory_path() / "basalt_control_vectors_test.gguf";
    basalt::core::ModelGeometry g;
    g.n_layers = 2;
    g.n_embd = kEmbd;
    basalt::models::qwen4exp::Options o;
    o.cvec_files = {{path.string(), 0.5f}};
    const auto load = [&](uint64_t offset, size_t cut, std::string& err) {
        write_vector(path, offset, cut);
        std::string summary;
        err.clear();
        return basalt::models::qwen4exp::cli::load_control_vectors(o, g, summary, err);
    };
    std::string err;
    check(load(0, 0, err) && g_uploaded.size() == (size_t) (2 * kEmbd) && g_uploaded[0] == 0.0f &&
              g_uploaded[(size_t) kEmbd] == 1.0f && g_uploaded.back() == 1.0f, "a whole vector is uploaded, scaled");
    check(!load(0, 4, err) && err.find("direction.1 lies outside") != std::string::npos, "a file cut short is refused");
    check(!load(32, 0, err) && err.find("direction.1 lies outside") != std::string::npos, "a tensor past the end is refused");
    check(!load(~uint64_t{0} - 31, 0, err) && err.find("direction.1 lies outside") != std::string::npos,
          "an offset that would wrap is refused");
    std::filesystem::remove(path);
    std::printf("%s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
