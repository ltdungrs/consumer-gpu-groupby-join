// P10b (round 5, 2026-11-11) -- hand-written CUDA C++ device kernels for out-of-core
// hash-JOIN build+probe. Compiled via NVRTC directly (nvrtc_compile.py), loaded and
// launched via the raw CUDA Driver API (cuda_driver.py) -- no CuPy involved, same
// "not through CuPy" infrastructure already validated for P10a (round 4).
//
// These are the SAME two kernels already validated in round 1's join_point_worker.py
// (there launched via cupy.RawKernel) -- reused here VERBATIM as CUDA C++ source,
// now compiled/launched through the standalone toolchain instead. The algorithm
// (open-addressing hash table, atomicCAS insert, linear-probe lookup) is unchanged;
// what is new for P10b is the OUT-OF-CORE driver around it (bench_p10b_ooc_join.py):
// the dimension-table hash table is built ONCE and stays GPU-resident for the whole
// run, while the (much larger, VRAM-exceeding) fact table is streamed through the
// PROBE kernel in chunks with double-buffered stream overlap.

extern "C" __global__
void build_hash_table(const long long* dim_keys, const long long* dim_vals, int n_dim,
                       unsigned long long* table_keys, long long* table_vals, int table_size) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_dim) return;
    unsigned long long key = (unsigned long long)dim_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    while (true) {
        unsigned long long old = atomicCAS(&table_keys[slot], EMPTY, key);
        if (old == EMPTY || old == key) {
            table_vals[slot] = dim_vals[i];
            return;
        }
        slot = (slot + 1) & mask;
    }
}

extern "C" __global__
void probe_hash_table(const long long* fact_keys, int n_fact,
                       const unsigned long long* table_keys, const long long* table_vals,
                       int table_size, long long* out_vals) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_fact) return;
    unsigned long long key = (unsigned long long)fact_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    for (int steps = 0; steps < table_size; steps++) {
        unsigned long long cur = table_keys[slot];
        if (cur == EMPTY) { out_vals[i] = -1; return; }
        if (cur == key) { out_vals[i] = table_vals[slot]; return; }
        slot = (slot + 1) & mask;
    }
    out_vals[i] = -1;
}
