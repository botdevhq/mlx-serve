// NemoChonk BG4v3 universal M1-M5+ zero-sort 2-tier w1 matvec kernel.
// Computes y[r * TOPK + k, n] = T(dot(W1_bg4[slot, n, :], x_rot[r, :]) * scale * unit).
// TG = (128, 1, 1) -> 4 simdgroups, 1, 8 or 16 output rows per simdgroup, 0 B TG memory.

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint pair = threadgroup_position_in_grid.y;

const uint r = pair / uint(TOPK);
const uint eid = uint(inds[pair]);
const int slot = (eid < uint(E)) ? bg4_map[eid] : -1;
#ifdef NC_BG4_RAGGED
if (slot < 0 || uint(slot) >= uint(E)) return;
if (threadgroup_position_in_grid.x * uint(ROWS_PER_TG) >= widths[2u * uint(slot)]) return;
#endif
const device T* x_row = x_rot + size_t(r) * uint(K);

if (ROWS_PER_TG != 4) {
    constexpr uint Lanes = nc_bg4_sub_lanes<RATE_HI, uint(K)>();
    const uint thr = lane % Lanes;
    const uint n0 = threadgroup_position_in_grid.x * uint(ROWS_PER_TG) + sg * (64u / Lanes) + (lane / Lanes) * 2u;
    if (n0 >= uint(N)) return;
    float2 v = float2(0.0f);
    if (slot >= 0 && uint(slot) < uint(N_HI)) {
        v = nc_bg4_dot2_wpl_sub<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, NC_BG4_EXPERT(uint(slot), uint(slot), true), n0, thr, lane - thr, x_row);
    } else if (slot >= 0 && uint(slot) < uint(N_HI + N_LO)) {
        v = nc_bg4_dot2_wpl_sub<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, NC_BG4_EXPERT(uint(slot) - uint(N_HI), uint(slot), true), n0, thr, lane - thr, x_row);
    }
    if (thr == 0u) {
        y[size_t(pair) * uint(N) + n0] = T(v.x);
        y[size_t(pair) * uint(N) + n0 + 1u] = T(v.y);
    }
    return;
}

const uint n = threadgroup_position_in_grid.x * 4u + sg;
if (n >= uint(N)) return;
float val = 0.0f;
if (slot >= 0 && uint(slot) < uint(N_HI)) {
    val = nc_bg4_dot1<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, NC_BG4_EXPERT(uint(slot), uint(slot), true), n, lane, x_row);
} else if (slot >= 0 && uint(slot) < uint(N_HI + N_LO)) {
    val = nc_bg4_dot1<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, NC_BG4_EXPERT(uint(slot) - uint(N_HI), uint(slot), true), n, lane, x_row);
}
if (lane == 0u) {
    y[size_t(pair) * uint(N) + n] = T(val);
}
