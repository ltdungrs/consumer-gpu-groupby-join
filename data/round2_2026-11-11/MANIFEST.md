# MANIFEST — feature_044 round 2 (2026-11-11), fixes 1-6 from research-producer review

Every file below, with SHA256 and size in bytes. Generated with `sha256sum <file>` on
each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| bench_dot11_reproduction_driver.py | 3e00c904226be25584c7060b38c44dd3b2a07d4b62d8891b24f624872081a665 | 4479 | USED for GROUP BY (fix 4) -- JOIN side of this run is SUPERSEDED, see results/dot11_reproduction.json note below |
| groupby_point_worker.py | 1470ac8b48509c5a5eeef21ac5dc4d95684ca697b47c636098a5e770ff38d252 | 4732 | USED (copy of round-1 worker, unchanged, no bug affects GROUP BY) |
| join_point_worker.py | ad65149a797757dc5ffebc5ee8df6921d03a732d5d936dd5f1f3f4c6ec5c2c0b | 17365 | USED -- round-2 FIXED version (removes the unnecessary ORDER BY from the timed DuckDB query, DINH CHINH THU MUOI; also fixes a masked-array/.data-vs-memoryview bug in the correctness fallback path). Supersedes round-1's join_point_worker.py for DuckDB-comparison numbers. |
| bench_join_hashjoin_driver_v2.py | 4026a6c72ba8d5883b8b7e6193bbbf84b4266b37c43b73deba7db99c573cb11c | 2697 | USED -- re-run of P08 JOIN sweep with the fixed worker above; also serves as fix 4's JOIN reproduction (same KEY_SPACE/dim_size convention as DOT 11's P03b) |
| investigate_orderby_overhead.py | 14a90a4f0830cf1966a9d06f7dfbd681f41eb64518e2a759bdfef81aaa3e835d | 2061 | USED -- direct measurement of the ORDER BY overhead bug (DINH CHINH THU MUOI) at 100M rows |
| bench_tpch_q1.py | 57fc865ed4d481c6dec915507ee0ff6aac8816b1590723fe5d28b070a91094b4 | 9867 | USED (copy of round-1 script, unchanged) -- imported by bench_tpch_q1_fused.py for load_lineitem/duckdb_q1/SHIPDATE_CUTOFF |
| bench_tpch_q1_fused.py | 1dd6d89be0507f5d5167743b0e949980530724e5b2969a281205959ba76f3bbe | 8624 | USED -- fix 5b: single-pass fused multi-aggregate RawKernel for TPC-H Q1, run at SF=1 and SF=10 |
| cupti_privilege_check.py | 581a2624647674416a7184e257443d0e5e56aba6cff314895e8911b7e682d73f | 4891 | USED -- fix 5e empirical read-only attempt (see logs/fix5e_cupti_privilege_check.stderr.log; inconclusive, see spec for why) |
| fix5e_registry_readonly_check.ps1 | 0433305738b6ff37f178fb0bc0455fdc87845e7e2282d51d35f9fd328d5295ca | 1722 | USED -- fix 5e read-only registry inspection (no write, no admin) |

## logs/

| file | sha256 | bytes |
|---|---|---|
| dot11_reproduction.stderr.log | 8205f9d67bbc9e32cd22498c8089b3a846516c9abb56527381cac404402a4b8c | 1484 |
| P08_join_hashjoin_v2_noOrderBy.stderr.log | d717f8ca331663eed8cce319c2dda7bdc763133db509b32a4f2775e5c976608c | 1093 |
| P11c_tpch_q1_fused_sf1.stderr.log | da32a15273bd07e6917d5c3d691691060e379cdbf6f8364c5d259f58f2c644f5 | 282 |
| P11c_tpch_q1_fused_sf10.stderr.log | 3f67150ff5a385dfc04d770a12a9cb597a49f121037c439287beabc42b6ef12c | 285 |
| P11c_tpch_q1_fused_sf10_CONTAMINATED_discard.stderr.log | d9ef74310a549bfeb7427758ed712e20693c2ab2ff013c27be031f9be681564e | 284 |
| investigate_orderby_overhead.stdout.log | b5efbb09fd0495dc5c16cf50d0236f4415ee29492f7c09e84591ee3a405d4add | 422 |
| investigate_orderby_overhead.stderr.log | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | 0 |
| fix5e_registry_readonly_check.stdout.log | 4ca6b7a82c55a243e45af4c2e17162adde6fb4176fff7ee3b44cd030e2a440aa | 480 |
| fix5e_cupti_privilege_check.stdout.log | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | 0 |
| fix5e_cupti_privilege_check.stderr.log | 302a85bb6df98dde159e20ae7abceea019093c14d5887c581b78a5e725b8825c | 439 |

## results/

| file | sha256 | bytes | status |
|---|---|---|---|
| dot11_reproduction.json | 312c8b513f410745bdf465102880a387af3ba09471ae1d639bf3ff041598ffd1 | 22307 | GROUP BY section ("groupby_dot11_repro") USED for fix 4 headline. JOIN section ("join_dot11_repro") SUPERSEDED -- it ran with the round-1 (pre-fix) join_point_worker.py, which still had the unnecessary ORDER BY; use results/P08_join_hashjoin_v2_noOrderBy.json for the authoritative JOIN-vs-DuckDB numbers instead. Kept in full for transparency (shows the bug's effect in a real sweep), not deleted. |
| P08_join_hashjoin_v2_noOrderBy.json | 8f44034f7a76a677db9914116357da7db8d82ec5a4d3a90335d196549a4cf44b | 13605 | AUTHORITATIVE -- supersedes round-1's results/P08_join_hashjoin.json for every "speedup vs DuckDB" number (hash-join-vs-DuckDB AND sort-merge-vs-DuckDB); the hash-join-vs-sort-merge (GPU-vs-GPU) comparison from round 1 is unaffected by this bug and still stands |
| P11c_tpch_q1_fused_sf1.json | 99d1cedab6fef073afb28c9454760a991f19cf41adac2ce665158829b09a018b | 1950 | USED -- fix 5b, SF=1 |
| P11c_tpch_q1_fused_sf10.json | 24f6e7f5a04184a880fbe070b8b2c298ea9f0312308706f50137cebbae5c3f45 | 1891 | USED -- fix 5b, SF=10, CLEAN re-run (GPU confirmed idle before and after) |
| P11c_tpch_q1_fused_sf10_CONTAMINATED_discard.json | 383c6fcf2e4248af845595aa3524f6daf3d0e37e67259579c7223a78afd1dc85 | 1890 | DISCARDED -- this run overlapped in wall-clock time with a second GPU process (bench_join_hashjoin_driver_v2.py started while this was still running, both showing as concurrent compute-apps PIDs in nvidia-smi); kept for transparency, NOT used for any reported number. Re-run cleanly as P11c_tpch_q1_fused_sf10.json above. |

## Lesson this round added to the artifact-hygiene process

Discovered mid-round: launching a second GPU benchmark in `run_in_background` while an
earlier one from THIS round was still finishing silently produces two concurrent CUDA
processes contending for the same GPU (confirmed via `nvidia-smi --query-compute-apps`
showing two python.exe PIDs at once) -- this corrupts BOTH runs' timings, not just the
newer one. Fixed process: always confirm `nvidia-smi --query-compute-apps` shows no
python process (and memory.used is back near the ~400 MiB idle baseline) before
starting the next GPU-using command, even across different scripts within the same
round.

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after all runs in
`command.txt` completed. No raw data file beyond what is listed here was generated for
this round; all synthetic/TPC-H tables lived only in RAM/VRAM/DuckDB's in-process memory
for the duration of one benchmark point and were never written to disk as separate data
files (see each script's module docstring).
