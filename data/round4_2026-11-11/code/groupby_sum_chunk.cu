// P10 (round 4, 2026-11-11) -- hand-written CUDA C++ device kernel for an out-of-core
// GROUP BY+SUM mechanism. Compiled via NVRTC directly (nvrtc_compile.py), loaded and
// launched via the raw CUDA Driver API (cuda_driver.py) -- no CuPy involved in either
// compilation or execution. This file is the reference source (also embedded as a
// string in bench_p10_ooc_groupby.py, which is what NVRTC actually compiles at
// runtime; kept here identically so the kernel logic can be read/reviewed as a normal
// .cu file).
//
// Algorithm: scatter-add (the same algorithmic idea as cupy.bincount's weighted
// histogram, used throughout this file's GROUP BY+SUM work -- but here written by hand
// as a raw CUDA kernel, called ONCE PER CHUNK against a dataset whose TOTAL size
// exceeds this GPU's 6GB VRAM. The output buffer `sums` is allocated ONCE and persists
// device-resident across all chunk launches, so partial sums correctly accumulate.
extern "C" __global__
void groupby_sum_chunk(const long long* keys, const double* values, int n, double* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long k = keys[i];
    atomicAdd(&sums[k], values[i]);
}
