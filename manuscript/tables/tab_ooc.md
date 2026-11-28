| Operator | Input | DuckDB | 1 stream | 2 streams | Overlap | vs DuckDB |
|---|---|---|---|---|---|---|
| GROUP BY+SUM | 440M, 7.04 GB | 6.81 (0.156) | 1.65 (0.133) | 0.92 (0.003) | 1.80 | 7.41 |
| Hash JOIN | 900M, 7.2 GB | 7.04 (0.293) | 8.40 (0.171) | 6.25 (0.008) | 1.34 | 1.13 |
