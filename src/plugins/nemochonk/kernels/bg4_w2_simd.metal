// NemoChonk BG4v3 universal M1-M5+ zero-sort 2-tier w2 matvec + fused FP32 score-weighted sum.
// Split-E across E_SGS simdgroups (<= 5, TG <= 160), W2_ROWS output rows per TG (<= 4), <= 80 B TG mem.
// Shares act_rot across paired output rows via nc_bg4_dot2 (2x fewer act_rot reads + 2x weight MLP).

threadgroup float tg_partial[W2_ROWS * E_SGS];

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n_base = threadgroup_position_in_grid.x * uint(W2_ROWS);
const uint r = threadgroup_position_in_grid.y;

float acc[W2_ROWS];
#pragma clang loop unroll(full)
for (uint ri = 0u; ri < uint(W2_ROWS); ++ri) acc[ri] = 0.0f;

for (uint k = sg; k < uint(TOPK); k += uint(E_SGS)) {
    const uint pair = r * uint(TOPK) + k;
    const uint eid = uint(inds[pair]);
    const int slot = (eid < uint(E)) ? bg4_map[eid] : -1;
    const float wt = scores[pair];
    const device T* x_row = act_rot + size_t(pair) * uint(K);
    if (slot >= 0 && uint(slot) < uint(N_HI)) {
        const auto le = NC_BG4_EXPERT(uint(slot), uint(slot), false);
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < uint(W2_ROWS); ri += 2u) {
            const uint n = n_base + ri;
            if (ri + 1u < uint(W2_ROWS) && n + 1u < uint(N)) {
                const float2 vv = nc_bg4_dot2<RATE_HI, uint(K), uint(N), T, (uint(K) <= 4096u)>(hi_s, hi_sc, le, n, lane, x_row);
                acc[ri]      = fma(wt, float(T(vv.x)), acc[ri]);
                acc[ri + 1u] = fma(wt, float(T(vv.y)), acc[ri + 1u]);
            } else if (n < uint(N)) {
                const float v = nc_bg4_dot1<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n, lane, x_row);
                acc[ri] = fma(wt, float(T(v)), acc[ri]);
            }
        }
    } else if (N_LO > 0 && slot >= 0 && uint(slot) < uint(N_HI + N_LO)) {
        const auto le = NC_BG4_EXPERT(uint(slot) - uint(N_HI), uint(slot), false);
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < uint(W2_ROWS); ri += 2u) {
            const uint n = n_base + ri;
            if (ri + 1u < uint(W2_ROWS) && n + 1u < uint(N)) {
                const float2 vv = nc_bg4_dot2<RATE_LO, uint(K), uint(N), T, (uint(K) <= 4096u)>(lo_s, lo_sc, le, n, lane, x_row);
                acc[ri]      = fma(wt, float(T(vv.x)), acc[ri]);
                acc[ri + 1u] = fma(wt, float(T(vv.y)), acc[ri + 1u]);
            } else if (n < uint(N)) {
                const float v = nc_bg4_dot1<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n, lane, x_row);
                acc[ri] = fma(wt, float(T(v)), acc[ri]);
            }
        }
    }
}

if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < uint(W2_ROWS); ++ri) {
        tg_partial[ri * uint(E_SGS) + sg] = acc[ri];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u && lane < uint(W2_ROWS)) {
    const uint n = n_base + lane;
    if (n < uint(N)) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < uint(E_SGS); ++s) {
            sum += tg_partial[lane * uint(E_SGS) + s];
        }
        y[size_t(r) * uint(N) + n] = T(sum);
    }
}
