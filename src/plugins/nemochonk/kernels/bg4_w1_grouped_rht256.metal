// NemoChonk BG4v3 fused 2-tier grouped w1 matvec + exact clamped_relu2(round_mid=1) + sign_w2 + RHT-256.
// Zero-spill scalar-register implementation with BM <= 4 (TG mem <= 4 KiB, TG = 256 -> 8 SGs).
// Reads each shared expert's w1 weights ONCE across live <= BM tokens while pairing 2 output rows/step.
// Universal M1-M5+ safe (zero NAX / zero if-constexpr). Requires K % 128 == 0, N % 256 == 0, rot_w2 == 256.

threadgroup float tg_h[BM][256];

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint blk = threadgroup_position_in_grid.x;
const uint gy = threadgroup_position_in_grid.y;
const uint n_blk = blk * 256u;

uint live = 1u;
int slot = -1;
uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;

if (USE_GROUPS != 0) {
    const device uint* group = groups + gy * uint(BM + 2);
    live = group[1];
    if (live == 0u) return;
    slot = int(group[0]);
    p0 = group[2];
    p1 = (live > 1u) ? group[3] : p0;
    p2 = (live > 2u) ? group[4] : p0;
    p3 = (live > 3u) ? group[5] : p0;
} else {
    const uint eid = inds[gy];
    slot = (eid < uint(E)) ? bg4_map[eid] : -1;
    p0 = gy;
    p1 = gy; p2 = gy; p3 = gy;
}

const bool is_hi = (slot >= 0 && uint(slot) < uint(N_HI));
const bool is_lo = (slot >= 0 && !is_hi && uint(slot) < uint(N_HI + N_LO));
const float clamp_scale = params[0];
const float inv_clamp = params[1];

if (!is_hi && !is_lo) {
    if (sg < live) {
        const uint p_sg = (sg == 0u) ? p0 : ((sg == 1u) ? p1 : ((sg == 2u) ? p2 : p3));
        const size_t dst = size_t(p_sg) * uint(N) + n_blk + (lane << 3u);
        *(device vec<T, 4>*)(act_rot + dst) = vec<T, 4>(T(0));
        *(device vec<T, 4>*)(act_rot + dst + 4u) = vec<T, 4>(T(0));
    }
    return;
}

const uint le = is_hi ? uint(slot) : (uint(slot) - uint(N_HI));
const device T* xb0 = x_rot + size_t(p0 / uint(TOPK)) * uint(K);
const device T* xb1 = x_rot + size_t(p1 / uint(TOPK)) * uint(K);
const device T* xb2 = x_rot + size_t(p2 / uint(TOPK)) * uint(K);
const device T* xb3 = x_rot + size_t(p3 / uint(TOPK)) * uint(K);

if (live == 1u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float2 vals;
        if (is_hi) {
            vals = nc_bg4_dot2<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, lane, xb0);
        } else {
            vals = nc_bg4_dot2<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, lane, xb0);
        }
        if (lane == 0u) {
            tg_h[0][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(vals.x, clamp_scale, inv_clamp, signs_w2[n0]);
            tg_h[0][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(vals.y, clamp_scale, inv_clamp, signs_w2[n0 + 1u]);
        }
    }
} else if (live == 2u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
        if (is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 2u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 2u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
        }
        if (lane == 0u) {
            const float s0 = signs_w2[n0], s1 = signs_w2[n0 + 1u];
            tg_h[0][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o00, clamp_scale, inv_clamp, s0);
            tg_h[0][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o01, clamp_scale, inv_clamp, s1);
            tg_h[1][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o10, clamp_scale, inv_clamp, s0);
            tg_h[1][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o11, clamp_scale, inv_clamp, s1);
        }
    }
} else if (live == 3u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
        if (is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 3u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 3u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
        }
        if (lane == 0u) {
            const float s0 = signs_w2[n0], s1 = signs_w2[n0 + 1u];
            tg_h[0][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o00, clamp_scale, inv_clamp, s0);
            tg_h[0][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o01, clamp_scale, inv_clamp, s1);
            tg_h[1][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o10, clamp_scale, inv_clamp, s0);
            tg_h[1][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o11, clamp_scale, inv_clamp, s1);
            tg_h[2][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o20, clamp_scale, inv_clamp, s0);
            tg_h[2][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o21, clamp_scale, inv_clamp, s1);
        }
    }
} else {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, o30 = 0.0f, o31 = 0.0f;
        if (is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 4u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 4u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        }
        if (lane == 0u) {
            const float s0 = signs_w2[n0], s1 = signs_w2[n0 + 1u];
            tg_h[0][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o00, clamp_scale, inv_clamp, s0);
            tg_h[0][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o01, clamp_scale, inv_clamp, s1);
            tg_h[1][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o10, clamp_scale, inv_clamp, s0);
            tg_h[1][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o11, clamp_scale, inv_clamp, s1);
            tg_h[2][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o20, clamp_scale, inv_clamp, s0);
            tg_h[2][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o21, clamp_scale, inv_clamp, s1);
            tg_h[3][n_loc0]      = nc_bg4_clamped_relu2_sign<T>(o30, clamp_scale, inv_clamp, s0);
            tg_h[3][n_loc0 + 1u] = nc_bg4_clamped_relu2_sign<T>(o31, clamp_scale, inv_clamp, s1);
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg < live) {
    float v[8];
    const uint off = lane * 8u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) v[i] = tg_h[sg][off + i];
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 8u; h <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            if ((i & h) == 0u) {
                const float a = v[i];
                const float bb = v[i + h];
                v[i] = a + bb;
                v[i + h] = a - bb;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const float sgn = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = fma(sgn, v[i], simd_shuffle_xor(v[i], h));
        }
    }
    const uint p_sg = (sg == 0u) ? p0 : ((sg == 1u) ? p1 : ((sg == 2u) ? p2 : p3));
    const size_t dst = size_t(p_sg) * uint(N) + n_blk + off;
    *(device vec<T, 4>*)(act_rot + dst) = vec<T, 4>(
        T(v[0] * (1.0f / 16.0f)), T(v[1] * (1.0f / 16.0f)),
        T(v[2] * (1.0f / 16.0f)), T(v[3] * (1.0f / 16.0f)));
    *(device vec<T, 4>*)(act_rot + dst + 4u) = vec<T, 4>(
        T(v[4] * (1.0f / 16.0f)), T(v[5] * (1.0f / 16.0f)),
        T(v[6] * (1.0f / 16.0f)), T(v[7] * (1.0f / 16.0f)));
}
