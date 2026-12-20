#pragma once
#ifndef BASALT_GPU_INCLUDE_BLAS
#define BASALT_GPU_INCLUDE_BLAS 1
#endif
#include "basalt/gpu/runtime.hpp"
#include <hipblas/hipblas.h>

using cublasHandle_t   = hipblasHandle_t;
using cublasGemmAlgo_t = hipblasGemmAlgo_t;
using cudaDataType     = cudaDataType_t;

inline constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT           = HIPBLAS_GEMM_DEFAULT;
inline constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT_TENSOR_OP = HIPBLAS_GEMM_DEFAULT;
inline constexpr int CUBLAS_DEFAULT_MATH                        = 0;
using cublasPointerMode_t                                       = hipblasPointerMode_t;
inline constexpr cublasPointerMode_t CUBLAS_POINTER_MODE_HOST   = HIPBLAS_POINTER_MODE_HOST;
inline constexpr cublasPointerMode_t CUBLAS_POINTER_MODE_DEVICE = HIPBLAS_POINTER_MODE_DEVICE;
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, int) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
    return hipblasSetPointerMode(h, m);
}

inline cublasStatus_t cublasCreate(cublasHandle_t* h) { return hipblasCreate(h); }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { return hipblasDestroy(h); }
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t h, void* ws, size_t bytes) {
    return hipblasSetWorkspace(h, ws, bytes);
}
inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha, const float* A, int lda,
                                  const float* B, int ldb, const float* beta, float* C, int ldc) {
    return hipblasSgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType_t Atype, int lda,
                                   const void* B, cudaDataType_t Btype, int ldb,
                                   const void* beta,
                                   void* C, cudaDataType_t Ctype, int ldc,
                                   cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    return hipblasGemmEx(h, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc,
                         computeType, algo);
}
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                                 int m, int n, int k, const void* alpha,
                                                 const void* A, cudaDataType_t Atype, int lda, long long strideA,
                                                 const void* B, cudaDataType_t Btype, int ldb, long long strideB,
                                                 const void* beta,
                                                 void* C, cudaDataType_t Ctype, int ldc, long long strideC,
                                                 int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    return hipblasGemmStridedBatchedEx(h, transa, transb, m, n, k, alpha, A, Atype, lda, strideA,
                                       B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC,
                                       batchCount, computeType, algo);
}
