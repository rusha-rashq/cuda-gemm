# cuda-gemm

Three hand-written FP32 matrix-multiply (SGEMM) kernels in CUDA — naive, shared-memory tiled, and register-tiled — benchmarked against cuBLAS on an NVIDIA Tesla T4 for N = 256 to 4096.

The point of the project is the *why*: each kernel fixes the bottleneck of the previous one, and the measurements are explained with a simple traffic / roofline model, including where that model breaks.

![GFLOP/s vs. matrix size](gflops_vs_size.png)

## Results

Tesla T4 (sm_75, 40 SMs, 70 W cap), CUDA via Google Colab, `nvcc -O3 -arch=sm_75`. Square row-major `C = A·B`, FP32. Each number is the median of 3 runs; each run averages 50 launches (N ≤ 1024) or 20 launches (N ≥ 2048) after a warm-up, timed with CUDA events.

| N | naive | tiled | register-tiled | cuBLAS | regtile / naive | regtile % of cuBLAS |
|---|---|---|---|---|---|---|
| 256 | 680 | 833 | 1019 | 1721 | 1.50x | 59% |
| 512 | 810 | 938 | 1790 | 5412 | 2.21x | 33% |
| 1024 | 581 | 887 | 1996 | 6280 | 3.44x | 32% |
| 2048 | 580 | 877 | 1940 | 5213 | 3.34x | 37% |
| 4096 | 574 | 865 | 1818 | 3817 | 3.17x | 48% |

All values in GFLOP/s (2N³ FLOPs per GEMM). Every kernel is checked against cuBLAS: max absolute error ≤ 4.1e-5 at all sizes (FP32 rounding only). The three custom kernels produce bit-identical output because each accumulates over k in the same order.

**Headline (N = 4096):** register-tiled reaches **1.82 TFLOP/s**, **3.2x** the naive kernel, **2.1x** the shared-memory tiled kernel, and **48%** of cuBLAS.

## The kernels

### 1. Naive: one thread per output
Each thread computes one `C[row][col]` by reading a full row of A and column of B from global memory: 2N loads per thread, **2N³ loads total**. Within a warp, the B loads are coalesced (consecutive columns) and the A loads are a broadcast (same address).

### 2. Shared-memory tiled (32×32)
Each 32×32 block walks the K dimension in 32-wide steps. Per step, the block cooperatively loads one 32×32 tile of A and one of B into shared memory (one element per thread, coalesced), `__syncthreads()`, does 32 FMAs per thread from shared memory, `__syncthreads()` again.

- Each global load is reused 32 times, so global loads drop to **2N³/32 (32x fewer)**.
- First barrier: no thread reads the tile before it is fully written. Second barrier: no thread overwrites the tile while others still read it.
- Out-of-range elements are zero-padded, and no thread returns early, so every thread reaches every barrier.
- Shared-memory reads are conflict-free: `As[ty][k]` is a broadcast, `Bs[k][tx]` hits 32 distinct banks.

### 3. Register-tiled (1D blocktiling, 8 outputs per thread)
Block tile 64×64, K-slice 8, 512 threads; each thread accumulates a vertical strip of **8 outputs in registers**. In the inner loop, one `Bs` value is loaded into a register and reused for 8 FMAs:

```cuda
float b = Bs[k][threadCol];
for (int i = 0; i < 8; ++i) acc[i] += As[threadRow * 8 + i][k] * b;
```

- Shared-memory loads per FMA: **2 → 1.125**.
- Global arithmetic intensity: 64×64×8 FMAs per 1024 floats loaded = **16 FLOP/byte** (tiled: 8).
- `#pragma unroll` keeps every `acc[i]` index compile-time constant, so the array stays in registers. ptxas: 64 registers/thread, **0 bytes spilled**, so 2 blocks (1024 threads) fit per SM.

## Analysis

### Roofline (T4: ~8.1 TFLOP/s FP32 peak, 320 GB/s → ridge ≈ 25 FLOP/byte)

| kernel | FLOP/byte (global loads issued) | DRAM-bandwidth ceiling | measured (N=4096) |
|---|---|---|---|
| naive | 0.25 | 80 GFLOP/s | 574 |
| tiled | 8 | 2.56 TFLOP/s | 865 |
| register-tiled | 16 | 5.1 TFLOP/s | 1818 |

- **Naive beats its "ceiling" by 7x.** The model counts load *requests*. The L1/L2 caches (4 MB L2 on the T4) catch much of the reuse, so actual DRAM traffic is far lower. In effect the hardware does rough tiling for free, which is why the explicit 32x cut in loads gives only 1.5x. At N = 512, A and B (1 MB each) fit in L2, and naive peaks at 810 GFLOP/s; it drops to ~580 once matrices outgrow L2.
- **Tiled sits well below its ceiling.** It is no longer DRAM-bound; it is limited by instruction issue (2 shared loads per FMA) and barrier stalls with only one 1024-thread block per SM.
- **Register tiling** attacks exactly that ratio, which is why it gives the largest single jump (2.1x over tiled).

### Ablation: smaller tiles are worse
Changing `TILE` from 32 to 16 (4x more blocks per SM, better latency hiding in theory) *reduced* tiled throughput by ~29% at N = 4096 (907 → 648 GFLOP/s, medians of back-to-back runs, cuBLAS unchanged at ~4.0 TFLOP/s). Halving the tile halves the reuse of every global load and doubles barriers per FMA. Here reuse mattered more than occupancy.

### Why cuBLAS is still ~2x faster
Typical production SGEMM kernels add techniques this project doesn't:
- **2D register tiling** (e.g. 8×8 outputs per thread as outer products), which pushes shared loads per FMA much lower
- **Vectorized 128-bit loads** (`float4`) from global and shared memory
- **Double buffering / prefetching**, which loads the next tile while computing on the current one, so memory latency overlaps compute
- **Tile sizes and kernels selected per problem shape**, tuned at the instruction level

### Measurement notes
- **Power cap.** The T4 is capped at 70 W. Long, compute-heavy runs (cuBLAS at N = 4096, ~0.7 s sustained) lower the clocks, which is why cuBLAS measures *lower* at 4096 than at 1024–2048, and why throughput drifts down across consecutive runs.
- **Timing window.** An early version timed only 5 launches at N = 2048 and reported 7.4 TFLOP/s for cuBLAS (~90% of nominal peak). That was an artifact of a window too short for the power limiter to react. Timing more iterations and taking medians fixed it.
- **Small sizes** (N = 256: 64 blocks over 40 SMs) underfill the GPU, are dominated by launch overhead, and are the noisiest (first-run values ~2x lower while clocks ramp up).
- **Not measured.** I didn't measure real DRAM bytes (would need Nsight Compute, which Colab doesn't reliably allow) or TF32/tensor-core paths. The T4 has FP16 tensor cores; this project is strictly FP32 SIMT.

## Run it

Colab: Runtime → Change runtime type → **T4 GPU**, then:

```bash
!nvcc -O3 -arch=sm_75 matmul.cu -lcublas -o matmul
!./matmul results_final.csv && ./matmul results_final2.csv && ./matmul results_final3.csv
!python plot_results.py results_final.csv results_final2.csv results_final3.csv
```

For other GPUs, change `-arch` (A100 `sm_80`, L4 `sm_89`). cuBLAS is called with `CUBLAS_DEFAULT_MATH`, so on Ampere and newer it stays in FP32 and doesn't use TF32.

## Files

| file | contents |
|---|---|
| `matmul.cu` | three kernels, cuBLAS baseline, CUDA-event timing, correctness checks, CSV output |
| `plot_results.py` | median across runs, Markdown table, plot |
| `results_final*.csv` | raw results from 3 runs |
| `results_median.csv` | medians used above |
| `gflops_vs_size.png` | the plot |

## Possible next steps
2D register tiling (8×8 per thread), `float4` vectorized loads, double-buffered shared memory, and a Nsight Compute profile to replace the load-count model with measured DRAM traffic.
