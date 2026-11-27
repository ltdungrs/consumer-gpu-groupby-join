| Operator | Input | DuckDB | 1 stream | 2 streams | Overlap | vs DuckDB |
|---|---|---|---|---|---|---|
| GROUP BY+SUM | 440M, 7.04 GB | 6.73* | 1.22 (0.046) | 0.83 (0.008) | 1.48 | 8.14 |
| Hash JOIN | 900M, 7.2 GB | 7.04 (0.293) | 8.40 (0.171) | 6.25 (0.008) | 1.34 | 1.13 |
