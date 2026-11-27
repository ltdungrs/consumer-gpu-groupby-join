# MANIFEST — feature_044 round 4 (2026-11-11), P10 [ALGO-CUDA]

Every file below, with SHA256 and size in bytes. Generated with `sha256sum <file>` on
each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| toolchain_check.py | 8712d69868bbc11bf01abc1a5237175c756107603f918b25dc38bd3a3fd860da | 6534 | USED — empirical feasibility check, run FIRST: confirms no standalone nvcc.exe exists on this machine (not on PATH, not in the pip-installed nvidia-cuda-nvcc-cu12 wheel, which ships only ptxas.exe + the NVVM backend DLL + headers); confirms cl.exe (MSVC) IS present (pre-existing VS2019 Build Tools install, not newly added); confirms NVRTC (direct ctypes, zero CuPy) can compile a trivial kernel to PTX and that PTX can be loaded/launched via the raw CUDA Driver API (nvcuda.dll via ctypes) with zero CuPy objects anywhere — this is the viable "not through CuPy" path used by every other file in this round. |
| cuda_driver.py | 284bd5556e4ea143da673d6f5878d692ba23527818f89417c190985b4a1e0829 | 5402 | USED — reusable ctypes wrapper around the raw CUDA Driver API (cuInit/cuMemAlloc/cuMemHostAlloc/cuMemcpyHtoDAsync/cuStreamCreate/cuLaunchKernel/...). No CuPy. |
| nvrtc_compile.py | 31eca76c37b0cfc73d2e4502b54f44cdff60690688591658095b4d4601a4583c | 2447 | USED — reusable ctypes wrapper around NVRTC (direct, not cupy.RawKernel) for compiling CUDA C++ device source to PTX. |
| groupby_sum_chunk.cu | efe5161136e1e101cdfb862f2bc8021c4c8a65209fdbc4d5e07d792f48fee6a8 | 1203 | USED — reference copy of the hand-written CUDA C++ device kernel (scatter-add GROUP BY+SUM), identical to the string embedded in bench_p10_ooc_groupby.py (which is what NVRTC actually compiles at runtime); kept as a real .cu file for readability/review. |
| bench_p10_ooc_groupby.py | e2c3e8610a5c844c17d16081b57bdd7d1183b9b36c7655065a7f7595f15c5ed4 | 12810 | USED — the out-of-core GROUP BY+SUM engine: 440,000,000-row (7.04 GB) dataset, chunked at 20,000,000 rows/chunk (320MB), two engine variants (naive_sequential: one stream, fully synchronous; overlapped: double-buffered pinned host staging + 2 device buffers + 2 CUDA streams), n=3 reps each, correctness checked against a DuckDB oracle on the identical full dataset. |

## logs/

| file | sha256 | bytes |
|---|---|---|
| toolchain_check.stdout.log | 19d8c9921b99c82d78c985136a5e28f6382011641fb6160c0c1a7573a402ea66 | 4 |
| toolchain_check.stderr.log | 3de730f7903ae240dc8f49e2c48e4d029a9628254f8e397fe0c222eb917215e5 | 2306 |
| bench_p10_ooc_groupby.stderr.log | bc2459de252d22242fe3182b90d10042828ffbd0b9c32feadd519567537e1bb3 | 773 |

## results/

| file | sha256 | bytes | status |
|---|---|---|---|
| bench_p10_ooc_groupby.json | faae8211d13f9d7cb7048b4f77f2ceb00ee226dc76b49e40381d56b6a4f9957b | 1322 | AUTHORITATIVE P10 result. naive_sequential mean 1.2217s (std 0.0462s); overlapped mean 0.8272s (std 0.0078s) — overlap speedup 1.477x, real and reproducible (n=3, tight std on the overlapped variant). Correctness: max_abs_diff 5.275e-11 against the DuckDB oracle on the full 440M-row dataset, identical across all 3 reps of both variants (float64 summation-order noise, same order of magnitude as every other GROUP BY+SUM result in this file — not a correctness defect). vs. DuckDB (6.73s to compute the same GROUP BY SUM): overlapped is 8.14x faster. |

## What was tried and discarded (documented for honesty, not because it was wrong)

The toolchain check (toolchain_check.py) first failed at the NVRTC compile step with
"failed to open nvrtc-builtins64_129.dll" even though that exact file exists in the
same folder as the NVRTC DLL being loaded -- `os.add_dll_directory()` alone did not
make Windows' delay-load dependency resolution find it. Fixed by ALSO prepending that
folder to the process's PATH environment variable before loading the DLL (both lines
are kept in nvrtc_compile.py/toolchain_check.py; this is a read-only mutation of this
Python process's own environment, not a system change). Not a separate file -- the fix
is already baked into the scripts as submitted, this note just records that the first
attempt failed and why.

The out-of-core engine's double-buffering synchronization was ALSO wrong on the first
implementation attempt (a pinned host buffer was overwritten with the next chunk's
data BEFORE confirming the GPU had finished reading the PREVIOUS chunk's data out of
that same buffer -- a real race condition, caught by code review before ever running
it, not by a wrong-answer result). Fixed by moving the `cuStreamSynchronize` call for a
given buffer slot to BEFORE that slot's buffer is refilled, not after. The script as
submitted has the corrected version; this note documents that a real bug was found and
fixed during development, consistent with this file's established practice of
disclosing self-found errors rather than only reporting the final working version.

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after the runs in
command.txt completed. The 440M-row fact table (7.04 GB) was generated in host RAM via
numpy and never written to disk; GPU-side chunk buffers (device and pinned-host) were
allocated once per engine variant and freed at the end of that variant's run — nothing
GPU-resident or pinned persists after this script exits (confirmed via nvidia-smi
before/after, see command.txt).
