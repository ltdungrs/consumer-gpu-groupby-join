# MANIFEST — feature_044 round 5 (2026-11-11), P10b [OOC-JOIN]

Every file below, with SHA256 and size in bytes. Generated with `sha256sum <file>` on
each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| cuda_driver.py | 284bd5556e4ea143da673d6f5878d692ba23527818f89417c190985b4a1e0829 | 5402 | REUSED unchanged from round4_2026-11-11/code/ (same ctypes wrapper around the raw CUDA Driver API). |
| nvrtc_compile.py | 31eca76c37b0cfc73d2e4502b54f44cdff60690688591658095b4d4601a4583c | 2447 | REUSED unchanged from round4_2026-11-11/code/ (same ctypes wrapper around NVRTC). |
| hashjoin_build_probe.cu | 1cfe7db96c94ea5f1bb42c952d3bdb6805e82e8fa4a078c3ad9baa9cf420a991 | 2685 | USED — the two hash-join kernels (build_hash_table, probe_hash_table), the SAME CUDA C++ source already validated in round 1's join_point_worker.py (there launched via cupy.RawKernel), now compiled via NVRTC-direct-ctypes and launched via the raw CUDA Driver API instead. |
| bench_p10b_ooc_join.py | 5acfb36f5ddcbf21a6e2330e3c24749563e4ca66d1b1ca6b38072724ab25b912 | 17174 | USED — the out-of-core JOIN engine: dimension table hashed ONCE (GPU-resident for the whole run), fact table (900,000,000 keys, 7.2GB) streamed through the probe kernel in 45 chunks of 20,000,000 rows (160MB/chunk); naive_sequential vs overlapped (double-buffered, 2 streams) variants, n=3 reps each; correctness checked per-chunk against an independent dense-array oracle, plus a separate sparse-key not-matched-rows check (same convention as P08b). |

## logs/

| file | sha256 | bytes |
|---|---|---|
| bench_p10b_ooc_join.stderr.log | b6b349c654a1570ea8965e873054e39a147a69e33ad8dc4abf857b6194aef713 | 961 |

## results/

| file | sha256 | bytes | status |
|---|---|---|---|
| bench_p10b_ooc_join.json | 1991f06dd96f05a9f6c0284c17ff2bf5be67bafa045b54016f1484bfb5269ac3 | 1509 | AUTHORITATIVE P10b result (final, clean run — see "What was tried and discarded" below for two earlier attempts on this same file path). naive_sequential mean 7.9545s (std 0.1469s); overlapped mean 6.1661s (std 0.0808s) — overlap_speedup_x = 1.290, real and reproducible (n=3, both variants produce 0 mismatches against the dense-array oracle in every rep). DuckDB row-level JOIN (fair comparison — same full per-row materialization task, done inside DuckDB's own storage): 7.161s — overlapped is 1.161x faster. DuckDB aggregate-only JOIN (count+sum, NOT a fair comparison — materializes only one output row instead of 900M, kept only as a clearly-labeled secondary reference): 5.994s — overlapped is 0.972x of this (i.e. very slightly slower than the easier, non-comparable task). Sparse-key correctness check: 44,933/50,000 correctly unmatched (same seed=44 convention as P08b, same count), 0 mismatches. |

## What was tried and discarded (documented for honesty)

FIRST attempt at the full-scale run crashed with `numpy._core._exceptions._ArrayMemoryError:
Unable to allocate 6.71 GiB` inside `duckdb_join_time`'s original implementation, which
used a plain row-level `SELECT ... .fetchnumpy()` (the same pattern already used in the
smaller round-2/3 JOIN sweeps) -- that pattern materializes the FULL per-row result as a
Python/numpy array, which at 900,000,000 rows needs ~6.7GB on top of the 7.2GB
`fact_keys` array already resident in host RAM, and the allocation failed. Fixed in two
steps, both kept in the final script: (1) switched the primary DuckDB timing to a
row-level `CREATE TEMP TABLE ... AS SELECT` that materializes the full result INSIDE
DuckDB's own storage (not fetched into Python) -- this is the fair, apples-to-apples
comparison kept as the headline DuckDB number; (2) also kept a cheap aggregate-only
(count+sum) query as a secondary reference, explicitly labeled as NOT a fair comparison
in both the code comments and the output JSON's key name
(`speedup_vs_duckdb_aggregate_only_overlapped_x_NOT_FAIR`).

A SECOND full-scale run (after fix 1 above, before fix 2's row-level addition) completed
successfully with the aggregate-only DuckDB number as the ONLY comparison point
(5.887s vs. GPU overlapped 6.228s, i.e. GPU "losing" 0.945x) -- discarded in favor of the
THIRD (final, kept) run, after realizing the aggregate-only comparison understates the
GPU side's real workload (the GPU pipeline must write AND transfer back a full per-row
result; the aggregate-only DuckDB query does not), and adding the fair row-level
DuckDB timing instead. The second run's raw numbers are not fabricated or wrong per se
(the code at that point genuinely produced them) but are superseded here because the
comparison they supported was not apples-to-apples; not deleted from this record for
transparency about the path taken.

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after the final
run in command.txt completed. The 900M fact-key array (7.2GB) was generated in host RAM
via numpy and never written to disk; GPU-side chunk buffers (device and pinned-host)
were allocated once per engine variant and freed at the end of that variant's run --
confirmed via nvidia-smi before/after (see command.txt), no leftover GPU-resident or
pinned-host allocation after the script exits.
