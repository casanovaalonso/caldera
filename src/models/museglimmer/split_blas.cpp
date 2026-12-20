// src/models/museglimmer/split_blas.cpp - see split_blas.hpp.
#include "models/museglimmer/split_blas.hpp"

#include "basalt/core/on_device.hpp"

#define BASALT_GPU_INCLUDE_BLAS
#include "basalt/gpu/runtime.hpp"

#include <map>
#include <mutex>
#include <tuple>

namespace basalt::models::museglimmer {
namespace {

// One product shape: its descriptions, the main card's algorithm and, per card, whether that algorithm runs there.
struct Shape {
    bool ok = false;
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
    std::map<int, bool> runs;   // device -> the algorithm checked there
};

std::mutex g_mu;
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, size_t>, Shape> g_shapes;   // (N, T, K, ldy, workspace)
hipblasLtHandle_t g_main_lt = nullptr;   // on the main card: its heuristic

Shape& shape_of(int main, int64_t N, int64_t T, int64_t K, int64_t ldy, size_t ws) {
    Shape& s = g_shapes[{N, T, K, ldy, ws}];
    if (s.op) return s;
    const core::OnDevice on(main);   // the heuristic of the card whose bits the product takes
    if (!g_main_lt && hipblasLtCreate(&g_main_lt) != HIPBLAS_STATUS_SUCCESS) g_main_lt = nullptr;
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    const hipblasLtPointerMode_t pm = HIPBLASLT_POINTER_MODE_DEVICE;
    bool ok = g_main_lt && hipblasLtMatmulDescCreate(&s.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(s.op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(s.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(s.op, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&s.a, HIP_R_16BF, (uint64_t) K, (uint64_t) N, K) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&s.b, HIP_R_16BF, (uint64_t) K, (uint64_t) T, K) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&s.c, HIP_R_32F, (uint64_t) N, (uint64_t) T, ldy) == HIPBLAS_STATUS_SUCCESS;
    hipblasLtMatmulPreference_t pref = nullptr;
    ok = ok && hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == HIPBLAS_STATUS_SUCCESS;
    hipblasLtMatmulHeuristicResult_t r{};
    int got = 0;
    ok = ok && hipblasLtMatmulAlgoGetHeuristic(g_main_lt, s.op, s.a, s.b, s.c, s.c, pref, 1, &r, &got) == HIPBLAS_STATUS_SUCCESS &&
         got > 0 && r.state == HIPBLAS_STATUS_SUCCESS;
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (ok) {
        s.algo = r.algo;
        s.ws = r.workspaceSize;
    }
    s.ok = ok;
    (void) cudaGetLastError();
    return s;
}

}  // namespace

MainCardBlas::~MainCardBlas() {
    if (lt_) (void) hipblasLtDestroy((hipblasLtHandle_t) lt_);
}

bool MainCardBlas::init(int main, std::string& err) {
    main_ = main;
    (void) cudaGetDevice(&dev_);
    hipblasLtHandle_t h = nullptr;
    if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        err = "cannot open hipBLASLt for the prompt path";
        return false;
    }
    lt_ = h;
    return true;
}

bool MainCardBlas::gemm(int64_t N, int64_t T, int64_t K, const float* alpha, const void* W, const void* X, const float* beta, float* Y,
                        int64_t ldy, void* ws, size_t ws_bytes, cudaStream_t st) {
    Shape* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        s = &shape_of(main_, N, T, K, ldy, ws_bytes);
        if (!s->ok) return false;
        auto it = s->runs.find(dev_);
        if (it == s->runs.end()) {
            const bool runs = s->ws <= ws_bytes;
            it = s->runs.emplace(dev_, runs).first;
        }
        if (!it->second) return false;
    }
    return hipblasLtMatmul((hipblasLtHandle_t) lt_, s->op, alpha, W, s->a, X, s->b, beta, Y, s->c, Y, s->c, &s->algo, ws, ws_bytes, st) ==
           HIPBLAS_STATUS_SUCCESS;
}

}  // namespace basalt::models::museglimmer
