| Operator | Input | DuckDB | 1 stream | 2 streams | Overlap | vs DuckDB |
|---|---|---|---|---|---|---|
| GROUP BY+SUM | 440M, 7.04 GB | 7.74 (0.190) | 2.42 (0.280) | 1.41 (0.088) | 1.72 | 5.51 |
| Hash JOIN | 900M, 7.2 GB | 7.04 (0.293) | 8.40 (0.171) | 6.25 (0.008) | 1.34 | 1.13 |
