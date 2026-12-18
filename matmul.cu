// matmul.cu: naive vs. shared-memory tiled vs. register-tiled SGEMM vs. cuBLAS
//
// Colab (Runtime > Change runtime type > T4 GPU):
//   !nvcc -O3 -arch=sm_75 matmul.cu -lcublas -o matmul && ./matmul
//   optional: ./matmul myresults.csv   (default: results.csv)
//
// Computes C = A * B for square N x N FP32 matrices (row-major).
// For each N: checks every kernel against cuBLAS, prints GFLOP/s, writes a CSV.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
#define CHECK_CUBLAS(x) do { cublasStatus_t st = (x); if (st != CUBLAS_STATUS_SUCCESS) { \
    printf("cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); exit(1); } } while (0)

#define TILE 32   // naive + tiled: block is TILE x TILE = 1024 threads

// Register-tiled kernel parameters
#define BM 64     // block computes a BM x BN patch of C
#define BN 64
#define BK 8      // K-slice loaded into shared memory per step
#define TM 8      // each thread computes TM outputs (a vertical strip of C)
#define RT_THREADS ((BM * BN) / TM)   // = 512 threads per block

// ---------------------------------------------------------------------------
// 1) Naive: one thread -> one C element, operands straight from global memory.
// ---------------------------------------------------------------------------
__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k)
            acc += A[row * N + k] * B[k * N + col];   // A: warp broadcast, B: coalesced
        C[row * N + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2) Shared-memory tiled: block stages TILE x TILE tiles of A and B in shared
//    memory; each global load is reused TILE times (2N^3/TILE loads total).
// ---------------------------------------------------------------------------
__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;

    int numTiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; ++t) {
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;   // coalesced
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;   // coalesced
        __syncthreads();   // tile fully loaded before anyone reads it

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];   // As: broadcast, Bs: conflict-free
        __syncthreads();   // everyone done before the next tile overwrites it
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// 3) Register-tiled (1D blocktiling): each thread computes TM = 8 outputs
//    stacked vertically in one column of C, accumulated in registers.
//    Per inner step, one Bs value is loaded once and reused for TM FMAs,
//    so shared-memory loads per FMA drop from 2 to (TM+1)/TM = 1.125.
//    Block tile is 64x64 with K-slices of 8: per slice it loads 1024 floats
//    from global and does 64*64*8 FMAs -> 16 FLOP/byte (vs 8 for tiled).
// ---------------------------------------------------------------------------
__global__ void matmul_regtile(const float* A, const float* B, float* C, int N) {
    __shared__ float As[BM][BK];   // 64 x 8  = 2 KB
    __shared__ float Bs[BK][BN];   //  8 x 64 = 2 KB

    int tid = threadIdx.x;                 // 0..511 (1D block)
    int threadCol = tid % BN;              // 0..63: this thread's column in the block tile
    int threadRow = tid / BN;              // 0..7 : owns rows threadRow*TM .. +TM-1

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    // Which element of each shared tile this thread loads (512 threads, 512 elements each).
    int aRow = tid / BK, aCol = tid % BK;  // As: 64 rows x 8 cols
    int bRow = tid / BN, bCol = tid % BN;  // Bs: 8 rows x 64 cols (warp reads 32 consecutive floats)

    float acc[TM] = {0.0f};                // TM accumulators, kept in registers

    for (int t = 0; t < N; t += BK) {
        int gaR = blockRow + aRow, gaC = t + aCol;
        int gbR = t + bRow,        gbC = blockCol + bCol;
        As[aRow][aCol] = (gaR < N && gaC < N) ? A[gaR * N + gaC] : 0.0f;
        Bs[bRow][bCol] = (gbR < N && gbC < N) ? B[gbR * N + gbC] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float b = Bs[k][threadCol];        // load once into a register...
            #pragma unroll
            for (int i = 0; i < TM; ++i)       // ...reuse it for TM FMAs
                acc[i] += As[threadRow * TM + i][k] * b;   // As: broadcast across the warp
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = blockRow + threadRow * TM + i;
        int c = blockCol + threadCol;
        if (r < N && c < N) C[r * N + c] = acc[i];
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
typedef void (*Kernel)(const float*, const float*, float*, int);

// Times `iters` launches with CUDA events (after one warm-up), returns avg ms.
float time_kernel(Kernel k, dim3 grid, dim3 block,
                  const float* dA, const float* dB, float* dC, int N, int iters) {
    k<<<grid, block>>>(dA, dB, dC, N);              // warm-up
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) k<<<grid, block>>>(dA, dB, dC, N);
    cudaEventRecord(e); cudaEventSynchronize(e);
    CHECK_CUDA(cudaGetLastError());
    float ms; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / iters;
}

// cuBLAS is column-major. Row-major C = A*B has the same memory layout as
// column-major C^T = B^T * A^T, so we pass B first and A second.
float time_cublas(cublasHandle_t h, const float* dA, const float* dB, float* dC, int N, int iters) {
    const float alpha = 1.0f, beta = 0.0f;
    auto run = [&]() {
        CHECK_CUBLAS(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N));
    };
    run();
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) run();
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / iters;
}

float max_abs_diff(const std::vector<float>& x, const std::vector<float>& y) {
    float m = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) m = fmaxf(m, fabsf(x[i] - y[i]));
    return m;
}

// Runs one kernel, returns avg ms and fills err (max abs diff vs. cuBLAS reference).
float run_and_check(Kernel k, dim3 grid, dim3 block, const float* dA, const float* dB, float* dC,
                    int N, int iters, size_t bytes, std::vector<float>& hOut,
                    const std::vector<float>& hRef, float& err) {
    CHECK_CUDA(cudaMemset(dC, 0, bytes));
    float t = time_kernel(k, grid, block, dA, dB, dC, N, iters);
    CHECK_CUDA(cudaMemcpy(hOut.data(), dC, bytes, cudaMemcpyDeviceToHost));
    err = max_abs_diff(hOut, hRef);
    return t;
}

int main(int argc, char** argv) {
    const char* csv_name = argc > 1 ? argv[1] : "results.csv";

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cublasHandle_t handle; CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));  // no TF32: fair FP32 baseline on Ampere+

    FILE* csv = fopen(csv_name, "w");
    fprintf(csv, "N,naive_gflops,tiled_gflops,regtile_gflops,cublas_gflops,naive_err,tiled_err,regtile_err\n");

    int sizes[] = {256, 512, 1024, 2048, 4096};
    printf("%6s %11s %11s %11s %11s %11s %11s %11s\n", "N",
           "naive GF/s", "tiled GF/s", "regt GF/s", "cuBLAS GF/s", "naive err", "tiled err", "regt err");

    srand(42);
    for (int N : sizes) {
        size_t bytes = (size_t)N * N * sizeof(float);
        std::vector<float> hA((size_t)N * N), hB((size_t)N * N), hRef((size_t)N * N), hOut((size_t)N * N);
        for (auto& v : hA) v = (float)rand() / RAND_MAX - 0.5f;
        for (auto& v : hB) v = (float)rand() / RAND_MAX - 0.5f;

        float *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, bytes)); CHECK_CUDA(cudaMalloc(&dB, bytes)); CHECK_CUDA(cudaMalloc(&dC, bytes));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        int iters = N <= 1024 ? 50 : 20;
        double flops = 2.0 * N * N * (double)N;

        float t_blas = time_cublas(handle, dA, dB, dC, N, iters);
        CHECK_CUDA(cudaMemcpy(hRef.data(), dC, bytes, cudaMemcpyDeviceToHost));

        dim3 sqBlock(TILE, TILE);
        dim3 sqGrid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        dim3 rtBlock(RT_THREADS);
        dim3 rtGrid((N + BN - 1) / BN, (N + BM - 1) / BM);

        float e_naive, e_tiled, e_rt;
        float t_naive = run_and_check(matmul_naive,   sqGrid, sqBlock, dA, dB, dC, N, iters, bytes, hOut, hRef, e_naive);
        float t_tiled = run_and_check(matmul_tiled,   sqGrid, sqBlock, dA, dB, dC, N, iters, bytes, hOut, hRef, e_tiled);
        float t_rt    = run_and_check(matmul_regtile, rtGrid, rtBlock, dA, dB, dC, N, iters, bytes, hOut, hRef, e_rt);

        double g_naive = flops / (t_naive * 1e6), g_tiled = flops / (t_tiled * 1e6);
        double g_rt = flops / (t_rt * 1e6),       g_blas  = flops / (t_blas * 1e6);
        printf("%6d %11.1f %11.1f %11.1f %11.1f %11.2e %11.2e %11.2e\n",
               N, g_naive, g_tiled, g_rt, g_blas, e_naive, e_tiled, e_rt);
        fprintf(csv, "%d,%.1f,%.1f,%.1f,%.1f,%.2e,%.2e,%.2e\n",
                N, g_naive, g_tiled, g_rt, g_blas, e_naive, e_tiled, e_rt);

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    fclose(csv);
    CHECK_CUBLAS(cublasDestroy(handle));
    printf("\nWrote %s\n", csv_name);
    return 0;
}
