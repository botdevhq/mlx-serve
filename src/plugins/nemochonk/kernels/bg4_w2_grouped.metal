// NemoChonk BG4v3 2-tier grouped w2 matvec for R = 2..32 (MTP verify + batched decode).
// Zero-spill scalar-register implementation with BM <= 4 pairing 2 output rows per SG.
// Reads each shared expert's w2 weights ONCE across live <= BM tokens routed to that expert.
// Grid: (((N + 7) / 8) * 128, pairs, 1), Threadgroup: (128, 1, 1) (4 SGs), 0 B TG mem. Universal M1-M5+ safe.

// Small group tables are in the constant address space.
const uint gb = threadgroup_position_in_grid.y * uint(BM + 2);
const uint live = groups[gb + 1u];
if (live == 0u) return;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n0 = (threadgroup_position_in_grid.x * 4u + sg) * 2u;
if (n0 >= uint(N)) return;

const int slot = int(groups[gb]);
const bool is_hi = (slot >= 0 && uint(slot) < uint(N_HI));
const bool is_lo = (slot >= 0 && !is_hi && uint(slot) < uint(N_HI + N_LO));
const bool has_n1 = (n0 + 1u < uint(N));

if (!is_hi && !is_lo) {
    if (lane == 0u) {
        for (uint j = 0u; j < live; ++j) {
            const size_t base = size_t(groups[gb + 2u + j]) * uint(N) + n0;
            y[base] = T(0);
            if (has_n1) y[base + 1u] = T(0);
        }
    }
    return;
}

const uint local_slot = is_hi ? uint(slot) : (uint(slot) - uint(N_HI));
const auto le = NC_BG4_EXPERT(local_slot, uint(slot), false);
const uint p0 = groups[gb + 2u];

if (live == 1u) {
    const device T* xb0 = act_rot + size_t(p0) * uint(K);
    if (has_n1) {
        float2 vals;
        if (N_LO == 0 || is_hi) {
            vals = nc_bg4_dot2<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, lane, xb0);
        } else {
            vals = nc_bg4_dot2<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, lane, xb0);
        }
        if (lane == 0u) {
            y[size_t(p0) * uint(N) + n0] = T(vals.x);
            y[size_t(p0) * uint(N) + n0 + 1u] = T(vals.y);
        }
    } else {
        float val;
        if (N_LO == 0 || is_hi) {
            val = nc_bg4_dot1<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, lane, xb0);
        } else {
            val = nc_bg4_dot1<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, lane, xb0);
        }
        if (lane == 0u) y[size_t(p0) * uint(N) + n0] = T(val);
    }
    return;
}

const uint p1 = groups[gb + 3u];
const uint p2 = (live > 2u) ? groups[gb + 4u] : p0;
const uint p3 = (live > 3u) ? groups[gb + 5u] : p0;
const device T* xb0 = act_rot + size_t(p0) * uint(K);
const device T* xb1 = act_rot + size_t(p1) * uint(K);
const device T* xb2 = act_rot + size_t(p2) * uint(K);
const device T* xb3 = act_rot + size_t(p3) * uint(K);

if (has_n1) {
    float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
    float o20 = 0.0f, o21 = 0.0f, o30 = 0.0f, o31 = 0.0f;
    if (live == 2u) {
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 2u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 2u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, o20, o21, o30, o31);
        }
        if (lane == 0u) {
            y[size_t(p0) * uint(N) + n0] = T(o00); y[size_t(p0) * uint(N) + n0 + 1u] = T(o01);
            y[size_t(p1) * uint(N) + n0] = T(o10); y[size_t(p1) * uint(N) + n0 + 1u] = T(o11);
        }
    } else if (live == 3u) {
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 3u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 3u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, o30, o31);
        }
        if (lane == 0u) {
            y[size_t(p0) * uint(N) + n0] = T(o00); y[size_t(p0) * uint(N) + n0 + 1u] = T(o01);
            y[size_t(p1) * uint(N) + n0] = T(o10); y[size_t(p1) * uint(N) + n0 + 1u] = T(o11);
            y[size_t(p2) * uint(N) + n0] = T(o20); y[size_t(p2) * uint(N) + n0 + 1u] = T(o21);
        }
    } else {
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 4u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 4u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        }
        if (lane == 0u) {
            y[size_t(p0) * uint(N) + n0] = T(o00); y[size_t(p0) * uint(N) + n0 + 1u] = T(o01);
            y[size_t(p1) * uint(N) + n0] = T(o10); y[size_t(p1) * uint(N) + n0 + 1u] = T(o11);
            y[size_t(p2) * uint(N) + n0] = T(o20); y[size_t(p2) * uint(N) + n0 + 1u] = T(o21);
            y[size_t(p3) * uint(N) + n0] = T(o30); y[size_t(p3) * uint(N) + n0 + 1u] = T(o31);
        }
    }
} else {
    for (uint j = 0u; j < live; ++j) {
        const uint p = groups[gb + 2u + j];
        const device T* xbj = act_rot + size_t(p) * uint(K);
        float val;
        if (N_LO == 0 || is_hi) {
            val = nc_bg4_dot1<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, lane, xbj);
        } else {
            val = nc_bg4_dot1<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, lane, xbj);
        }
        if (lane == 0u) y[size_t(p) * uint(N) + n0] = T(val);
    }
}
