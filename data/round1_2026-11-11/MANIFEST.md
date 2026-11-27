# MANIFEST — feature_044 round 1 (2026-11-11), P07/P08/P11/P12

Every file below, with SHA256 and size in bytes. Generated with:
`sha256sum <file>` on each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| bench_groupby_cardinality.py | 1220677c19416a7d91d4715f16e9abf67edc470e8898d26253ed8166f5b298c8 | 6928 | SUPERSEDED early draft (single-process loop) — kept for provenance, NOT the source of any reported number. Superseded because it showed ~6.4x cross-point timing contamination (see bench_groupby_cardinality_driver.py docstring); replaced by the fresh-subprocess-per-point driver below. |
| bench_groupby_cardinality_driver.py | 3559da2b9c799f0c4c93543bc0d2d9853ca064cc6a2a7cb59c2a5a7e957ae573 | 3218 | USED — P07a/P07b driver (randomized order, fresh subprocess per point) |
| groupby_point_worker.py | 1470ac8b48509c5a5eeef21ac5dc4d95684ca697b47c636098a5e770ff38d252 | 4732 | USED — single-point worker invoked by the driver above |
| bench_join_hashjoin_driver.py | 48a666480f5161744230bf4da4531397398910aa0353179df9ae53d062d349f1 | 2346 | USED — P08 driver (randomized order, fresh subprocess per point) |
| join_point_worker.py | 5067c482bc7f4841003ec840aa7cc25f100395e28cf65eceac251fcf17fa89fb | 15364 | USED — P08 single-point worker: DuckDB join + GPU hash-join (RawKernel build+probe) + GPU sort-merge, all three on the identical dataset |
| investigate_100m_join_noise.py | aba2574ec5ea2dee3756d776aa6a92fd792d642ba0822027403a9c30171a32ee | 3545 | USED — P08 noise investigation part 1 (15 back-to-back reps, no idle gap, per-rep clock) |
| investigate_100m_join_noise_v2.py | c1bbdd5b740b46071e5b81b50fd3f31717199878081a975b1008e9183f409663 | 3834 | USED — P08 noise investigation part 2 (idle-sleep-before-kernel hypothesis test) |
| workload_point_worker.py | 9166e4f14bf1ac6e390a2267b34c2c7794c7b93740721d1086d55bdaddea6ada | 8473 | USED — P11 multi-key GROUP BY + Zipf-skew GROUP BY single-point worker |
| bench_workload_driver.py | 66baa46dbc5573c753e644e80980c3a45369a79e8d2facaebcc6f6b288370dcc | 2097 | USED — P11 driver (randomized order, fresh subprocess per point) |
| bench_tpch_q1.py | 57fc865ed4d481c6dec915507ee0ff6aac8816b1590723fe5d28b070a91094b4 | 9867 | USED — P11 TPC-H Q1 (real `dbgen` data via DuckDB's own `tpch` extension), run twice (SF=1, SF=10) |
| profiling_proxy.py | 8d03346c870a6af4cae23082cf1a822c4845fcf5548726172fc888778467cf2f | 7430 | USED — P12 nvidia-smi dmon proxy profiling (Nsight Compute/Systems confirmed infeasible without admin — see P12 result discussion in the spec) |
| env_inventory.py | ab23afcb20af1e35fa3759e96cc78350284f4534e351931e5aad1beff9a981b5 | 1747 | USED — environment snapshot |

## logs/ (stderr of each run; stdout of each run is the matching results/*.json — EXCEPT env_inventory.json,
## whose stdout was redirected to logs/ instead of results/, see the corrected row below — fixed round 2,
## the hash was always correct, only this table's location/heading was wrong)

| file | sha256 | bytes |
|---|---|---|
| env_inventory.json | f0afad48dd33579203c96f3d19cae9930efc21c14d58da0d01ab19983c10dea2 | 672 |
| env_inventory.stderr.log | 39ac6f17b2d02a2b268472370b04aed79ca6959ae02dd09ac2b400da70395e7f | 222 |
| P07_groupby_cardinality.stderr.log | 6f9e9fecfb813b7752846e110db4588c599a5e45e942c45362e949453e1b1c45 | 1808 |
| P08_join_hashjoin.stderr.log | 94f4bd58fa041e05a3afec8874a303b0bdc49d4453942a360d164bcfb8b94c80 | 1022 |
| P08_100M_noise_investigation.stderr.log | 15f7673bc3aa673496cbcadb7ba4bcc899d9c9db81fa7f073f133a74c587a8cd | 2280 |
| P08_100M_noise_investigation_v2.stderr.log | 8fdacbf858fbd77e5e81b020cf840f64ece179782ae6def628d8b2ecb00d79b5 | 985 |
| P11_workload.stderr.log | 60b2468d37975a8bee44a2376ec53aba0a4554e1307d3705415ed6b5f896f734 | 680 |
| P11_tpch_q1_sf1.stderr.log | 014ee36c0a34e59058998532dc58043c3c940d12ad8fb647135e20daee64ccbf | 282 |
| P11_tpch_q1_sf10.stderr.log | 13e8b677424177f0eb3e7cea6f5ec7825c969e4112d928fa4c6de1772c91b9c5 | 284 |
| P12_profiling_proxy.stderr.log | 15d02a52e2d6a4b353756a3150c829815b41a765e928c4871246a371088adaac | 446 |

## results/

| file | sha256 | bytes |
|---|---|---|
| P07_groupby_cardinality.json | 4db47c13fae57286cdcd8e7fa73d10636af3552813f63c1a75fc369838567427 | 15058 |
| P08_join_hashjoin.json | b527d43d74fd4b069320576df9ac6158bb1d13979539c382c707c3c7f078cdec | 13502 |
| P08_100M_noise_investigation.json | dccec97ce5e8d5a76426aa0454327db670a9bb94c56aeb700adb69c3323bc263 | 5742 |
| P08_100M_noise_investigation_v2.json | 7be69aeef31a07eb304905f0eba28bb94912b3b5e53d828cd45a1eff5f7017b3 | 1996 |
| P11_workload.json | 801a1eb0258a3236b70cef2b4660532a35938710c6975f4569e95b85a1ca08a8 | 9777 |
| P11_tpch_q1_sf1.json | 0901df1caddfb62d1251ce75da0ed8065bbd1ec4f849c02e04916d69f5d95d4c | 3606 |
| P11_tpch_q1_sf10.json | 6beaea4a2ca7b6cb13c1366c11f0ad30783917b1d3ea8a1c8db29fab835b8b38 | 3567 |
| P12_profiling_proxy.json | 5360891d6233ad4462b17cda66a94455590faf51f23855b69ca83e890ed6fa33 | 5090 |

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after all runs in
`command.txt` completed. No raw data file beyond what is listed here was generated for
this round — all synthetic fact/dimension tables lived only in RAM/VRAM for the duration
of one benchmark point and were never written to disk (see each script's module
docstring).
