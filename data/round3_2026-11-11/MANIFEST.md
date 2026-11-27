# MANIFEST — feature_044 round 3 (2026-11-11), fixes 1-4 from research-producer round-2 review

Every file below, with SHA256 and size in bytes. Generated with `sha256sum <file>` on
each file under this directory (git bash / coreutils).

## code/

| file | sha256 | bytes | status |
|---|---|---|---|
| investigate_20m_hashjoin_anomaly.py | 903a750f30a589cbeedbcfbfbca712388d142259703a489e833c938e59837b40 | 8973 | USED -- fix 2: investigates the 20M-row hash-join-vs-DuckDB anomaly (5.57x vs. 11.59x/18.98x/24.97x/27.71x at the other scales) found by research-producer in round 2's results/P08_join_hashjoin_v2_noOrderBy.json. Part A: 15 back-to-back isolated hash-join reps (no DuckDB interleaved). Part B: 15 reps with one DuckDB JOIN call before each (mimics the real join_point_worker.py loop order). |

## logs/

| file | sha256 | bytes |
|---|---|---|
| investigate_20m_hashjoin_anomaly.stderr.log | 426038b1bec7eecb3a7e962a0d2e3a5230c36a3ccc647b8e4cb052895a745daf | 2644 |

## results/

| file | sha256 | bytes | status |
|---|---|---|---|
| investigate_20m_hashjoin_anomaly.json | 42038a75dd1c05c8705ef1c29b466a34e65a20150f04b1eb6b10de839889970a | 6275 | USED -- conclusive: Part A (isolated) is completely stable (0.0082-0.0083s across 15 reps, SM clock pinned at 1455MHz throughout). Part B (interleaved with DuckDB) is stable for the first 6 reps (SM clock stays 1455MHz) then the SM clock drops to 375MHz at rep 6 and never recovers to 1455MHz again within the 15 reps (settles in a 375-705MHz range with erratic timing, 0.058-0.190s) -- same clock-recovery mechanism already established in round 1's P08c investigation of the 100M-row sort-merge noise, now confirmed to generalize across scales/algorithms, not specific to hash-join or to 20M rows. |

## No new GROUP BY/JOIN headline re-runs this round

Round 3's only required experimental work (per research-producer's fix 2) was the 20M
hash-join investigation above. Fixes 1, 3, and 4 (annotations, P10 queue confirmation,
PVLDB Volume 20 confirmation) are documentation-only changes to
specs_learning/feature_044_gpu_analytical_operators_group_by_join.md -- no new
run/result files for those (fix 4's Volume 20 check was a WebFetch read, not a local
script run; no artifact beyond the spec's own citation of the confirmed URL and facts).

## Not fabricated / recomputed later

Checksums above were computed via `sha256sum` against the files as they exist on disk
in this directory at the time this MANIFEST was written (2026-11-11), after the run in
command.txt completed. No raw data file beyond what is listed here was generated for
this round; the synthetic fact/dimension tables used lived only in RAM/VRAM for the
duration of the investigation and were never written to disk (see the script's module
docstring).
