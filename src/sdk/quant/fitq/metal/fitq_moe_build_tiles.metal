// MLX fast Metal kernel body: build sorted-expert batch tiles on GPU (zero host sync!).
// Inputs: rhs_idx (u32[N_OUT], sorted ascending in 0..E-1)
// Output: out (u32[MAX_TILES, 3]) where each row is { eid, p_start, count } (count == 0 for unused tail tiles).
// Templates: E, N_OUT, TILE_M, MAX_TILES
// Grid: (256, 1, 1), Threadgroup: (256, 1, 1) (supports E <= 1024)
threadgroup uint exp_start[1025];
threadgroup uint exp_tiles[1024];
threadgroup uint exp_toff[1025];

uint tid = thread_position_in_threadgroup.x;

// Parallel binary search lower_bound for each expert boundary 0..E
for (uint e = tid; e <= uint(E); e += 256u) {
    uint lo = 0u, hi = uint(N_OUT);
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (rhs_idx[mid] < e) lo = mid + 1u;
        else hi = mid;
    }
    exp_start[e] = lo;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint e = tid; e < uint(E); e += 256u) {
    uint cnt = exp_start[e + 1u] - exp_start[e];
    exp_tiles[e] = (cnt + uint(TILE_M) - 1u) / uint(TILE_M);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Exclusive prefix sum over E <= 1024 on thread 0 (~1024 adds in L1 tg mem = <0.5 us)
if (tid == 0u) {
    uint run = 0u;
    for (uint e = 0u; e < uint(E); ++e) {
        exp_toff[e] = run;
        run += exp_tiles[e];
    }
    exp_toff[uint(E)] = run;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint total_tiles = exp_toff[uint(E)];

// Parallel write active tile descriptors
for (uint e = tid; e < uint(E); e += 256u) {
    uint nt_e = exp_tiles[e];
    if (nt_e == 0u) continue;
    uint base_t = exp_toff[e];
    uint p0 = exp_start[e];
    uint cnt = exp_start[e + 1u] - p0;
    for (uint k = 0u; k < nt_e; ++k) {
        uint t = base_t + k;
        if (t < uint(MAX_TILES)) {
            uint rem = cnt - k * uint(TILE_M);
            uint c = (rem < uint(TILE_M)) ? rem : uint(TILE_M);
            out[t * 3u + 0u] = e;
            out[t * 3u + 1u] = p0 + k * uint(TILE_M);
            out[t * 3u + 2u] = c;
        }
    }
}

// Parallel zero-fill unused tail tiles
for (uint t = total_tiles + tid; t < uint(MAX_TILES); t += 256u) {
    out[t * 3u + 0u] = 0u;
    out[t * 3u + 1u] = 0u;
    out[t * 3u + 2u] = 0u;
}
