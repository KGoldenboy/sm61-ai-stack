// sm_61 INT8 IDP4A gate: cublasGemmEx(CUDA_R_8I, CUBLAS_COMPUTE_32I) vs cublasSgemm
// at Reverb-TTS generator shapes (W[M,K] row-major, X[N,K] row-major, TN layout).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct Shape { int m, k; const char * name; };

static float bench_int8(cublasHandle_t h, int m, int n, int k, cublasGemmAlgo_t algo, bool * ok) {
    int8_t * d_w, * d_x; int32_t * d_y;
    CK(cudaMalloc(&d_w, (size_t)m * k));
    CK(cudaMalloc(&d_x, (size_t)n * k));
    CK(cudaMalloc(&d_y, (size_t)m * n * 4));
    CK(cudaMemset(d_w, 1, (size_t)m * k));
    CK(cudaMemset(d_x, 1, (size_t)n * k));
    const int32_t one = 1, zero = 0;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
        &one, d_w, CUDA_R_8I, k, d_x, CUDA_R_8I, k, &zero, d_y, CUDA_R_32I, m,
        CUBLAS_COMPUTE_32I, algo);
    *ok = st == CUBLAS_STATUS_SUCCESS;
    if (!*ok) { cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); return -1.0F; }
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i)
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, d_w, CUDA_R_8I, k,
            d_x, CUDA_R_8I, k, &zero, d_y, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, algo);
    CK(cudaDeviceSynchronize());
    std::vector<float> times;
    for (int i = 0; i < 20; ++i) {
        CK(cudaEventRecord(a));
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, d_w, CUDA_R_8I, k,
            d_x, CUDA_R_8I, k, &zero, d_y, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, algo);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return times[times.size() / 2];
}

static float bench_f32(cublasHandle_t h, int m, int n, int k) {
    float * d_w, * d_x, * d_y;
    CK(cudaMalloc(&d_w, (size_t)m * k * 4));
    CK(cudaMalloc(&d_x, (size_t)n * k * 4));
    CK(cudaMalloc(&d_y, (size_t)m * n * 4));
    const float one = 1.0F, zero = 0.0F;
    CB_F32:;
    extern cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const float *, const float *, int, const float *, int,
        const float *, float *, int);
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i)
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, d_w, k, d_x, k, &zero, d_y, m);
    CK(cudaDeviceSynchronize());
    std::vector<float> times;
    for (int i = 0; i < 20; ++i) {
        CK(cudaEventRecord(a));
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, d_w, k, d_x, k, &zero, d_y, m);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return times[times.size() / 2];
}

int main() {
    cublasHandle_t h; cublasCreate(&h);
    const Shape shapes[] = {
        {3072, 1024, "qkv_fused"}, {4096, 1024, "gateup_fused"}, {1536, 1024, "q"},
        {768, 1024, "kv"}, {1024, 1536, "o"}, {2048, 1024, "gate_up"}, {1024, 2048, "down"},
    };
    const int ns[] = {64, 170, 376, 680, 1024};
    printf("%-12s %5s %14s %9s %8s %10s\n", "shape", "N", "i8_best", "i8_TOPS", "f32_ms", "f32_GFLOP");
    for (const auto & s : shapes) {
        for (int n : ns) {
            float best_ms = -1; int best_algo = -1;
            for (int algo = -1; algo <= 23; ++algo) {  // -1 = CUBLAS_GEMM_DEFAULT
                bool ok = false;
                const float ms = bench_int8(h, s.m, n, s.k,
                    algo < 0 ? CUBLAS_GEMM_DEFAULT : (cublasGemmAlgo_t)algo, &ok);
                if (ok && ms > 0 && (best_ms < 0 || ms < best_ms)) { best_ms = ms; best_algo = algo; }
            }
            const float f32_ms = bench_f32(h, s.m, n, s.k);
            const double tops = best_ms > 0 ? 2.0 * s.m * n * s.k / (best_ms * 1e-3) / 1e12 : -1;
            const double gflops = 2.0 * s.m * n * s.k / (f32_ms * 1e-3) / 1e9;
            printf("%-12s %5d %6.3fms a%-2d %9.2f %8.3f %10.0f\n",
                s.name, n, best_ms, best_algo, tops, f32_ms, gflops);
            fflush(stdout);
        }
    }
    cublasDestroy(h);
    return 0;
}
