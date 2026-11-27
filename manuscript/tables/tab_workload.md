| Workload | Rows (M) | DuckDB | GPU kernel | e2e | kernel |
|---|---|---|---|---|---|
| Two keys, 50,000 combined groups | 1 | 39.65 | 0.46 | 11.7 | 85.4 |
| Two keys, 50,000 combined groups | 20 | 411.22 | 5.05 | 8.2 | 81.5 |
| Two keys, 50,000 combined groups | 100 | 1939.88 | 21.83 | 6.5 | 88.9 |
| Zipf s=1.2, 50,000 groups | 1 | 13.67 | 1.12 | 3.2 | 12.2 |
| Zipf s=1.2, 50,000 groups | 20 | 105.23 | 16.95 | 1.7 | 6.2 |
| Zipf s=1.2, 50,000 groups | 100 | 444.36 | 84.78 | 1.4 | 5.2 |
| TPC-H Q1 SF1, five bincount calls | 6.0 | 53.65 | 61.08 | 0.54 | 0.88 |
| TPC-H Q1 SF1, fused one-pass kernel | 6.0 | 57.73 | 61.49 | 0.94 | 0.94 |
| TPC-H Q1 SF10, five bincount calls | 60.0 | 529.56 | 946.52 | 0.43 | 0.56 |
| TPC-H Q1 SF10, fused one-pass kernel | 60.0 | 652.03 | 455.18 | 1.23 | 1.43 |
