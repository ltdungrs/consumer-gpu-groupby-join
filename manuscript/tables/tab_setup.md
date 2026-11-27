| Component | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 Ti (Turing), 6144 MiB GDDR6, driver 591.86 |
| Host link | PCIe 3.0 x16 |
| CPU / RAM | Intel Core i7-9750H, 6 cores / 12 threads; 32 GB DDR4 |
| OS | Windows 11 (native, no WSL or container) |
| Software | Python 3.11.9, CuPy 14.2.0, NumPy 2.2.6, DuckDB 2.0.0 (12 threads) |
| Out-of-core path | NVRTC (ctypes) + CUDA Driver API (nvcuda.dll), no CuPy objects |
