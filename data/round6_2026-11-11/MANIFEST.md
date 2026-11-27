# MANIFEST — feature_044 round 6 (2026-11-11), n>=3 fix for the P10b vs-DuckDB JOIN ratio

Every file below, with SHA256 and size in bytes. Generated with `sha256sum <file>` on
each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| cuda_driver.py | 284bd5556e4ea143da673d6f5878d692ba23527818f89417c190985b4a1e0829 | 5402 | REUSED unchanged from round5_2026-11-11/code/ (byte-identical, same hash as round4/round5). |
| nvrtc_compile.py | 31eca76c37b0cfc73d2e4502b54f44cdff60690688591658095b4d4601a4583c | 2447 | REUSED unchanged from round5_2026-11-11/code/ (byte-identical, same hash as round4/round5). |
| hashjoin_build_probe.cu | 1cfe7db96c94ea5f1bb42c952d3bdb6805e82e8fa4a078c3ad9baa9cf420a991 | 2685 | REUSED unchanged from round5_2026-11-11/code/. |
| bench_p10b_ooc_join.py | b701d733a47b5baf4846a6f55343f564604fb4e82c06a9cde0045dd23fbdc92c | 19277 | MODIFIED from round5's version — the only change: `duckdb_join_time()` now repeats BOTH the row-level and aggregate-only DuckDB queries n=3 times (plus one untimed warm-up of each) within one connection, returning lists + the caller computes mean/std, instead of calling each query exactly once. GPU-side timing (naive_sequential/overlapped) is unchanged from round 5 (already n=3). |

## logs/

| file | sha256 | bytes |
|---|---|---|
| bench_p10b_ooc_join.stderr.log | 91348b8dc8b6b79d06b68668b6a96c5d7019df65c3d10e9d2c9e45bd7e68fb05 | 1175 |

## results/

| file | sha256 | bytes | status |
|---|---|---|---|
| bench_p10b_ooc_join.json | 1682fd493fa40aba5a922f1014e1c8b14272fea59704c6f75a39c385e905d9ef | 1878 | AUTHORITATIVE, supersedes round5's single-shot vs-DuckDB numbers. DuckDB row-level JOIN (fair comparison), n=3: 6.6855s / 7.0448s / 7.4034s -> mean 7.0446s, std 0.2931s (~4.2% relative — real run-to-run variance, this is exactly the variance research-producer's single extra sample had landed at the low end of). GPU overlapped, n=3 (unchanged methodology from round 5): 6.2400s / 6.2580s / 6.2544s -> mean 6.2508s, std 0.0078s (~0.12% relative — very stable). **speedup_vs_duckdb_rowlevel_overlapped_x = 1.127** (GPU wins) — notably, the GPU's SLOWEST rep (6.258s) is still faster than DuckDB's FASTEST rep (6.686s): the win holds rep-for-rep, not just on the mean. This supersedes round 5's single-shot 1.161x and is consistent with (between) the two single-shot extremes already observed: round 5's worker run (1.161x, DuckDB row-level=7.161s) and research-producer's own single-shot re-run (1.002x, DuckDB row-level=6.535s implied) both fall within/near this round's n=3 range [6.686, 7.403]s for DuckDB — i.e. BOTH prior single-shot numbers were real, unlucky/lucky draws from genuine variance, not errors, and n=3 repetition is what resolves which was closer to the truth (closer to the worker's original: GPU does win, by a more moderate and better-supported margin than the original 1.161x). DuckDB aggregate-only (NOT fair, secondary), n=3: 5.389s/5.545s/5.583s -> mean 5.506s, std 0.084s; overlapped is 0.881x of this (still correctly labeled `_NOT_FAIR`, not a headline number). Correctness: 0 mismatches everywhere, sparse-key check 44,933/50,000 identical to every prior round. |

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after the run in
command.txt completed. This round made exactly one code change (repeating the DuckDB
timing); the GPU-side engine, kernels, and oracle are unchanged and byte-identical to
round 5's validated versions. No raw data file beyond what is listed here was
generated; the 900M fact-key array (7.2GB) was generated in host RAM and never written
to disk.
