// NemoChonk BG4v3 fused 2-tier grouped w1 matvec + exact clamped_relu2(round_mid=1) + sign_w2 + RHT-256.
// Zero-spill scalar-register implementation with BM <= 4 (TG mem <= 4 KiB, TG = 256 -> 8 SGs).
// Uses 4 or 8 lanes per paired output for aligned K,
// and executes clamped_relu2 + sign in parallel across all 32 lanes of each RHT simdgroup.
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
    // Index, not a device pointer: an input under 8 elements arrives in the constant address space.
    const uint gb = gy * uint(BM + 2);
    live = groups[gb + 1u];
    if (live == 0u) return;
    slot = int(groups[gb]);
    p0 = groups[gb + 2u];
    p1 = (live > 1u) ? groups[gb + 3u] : p0;
    p2 = (live > 2u) ? groups[gb + 4u] : p0;
    p3 = (live > 3u) ? groups[gb + 5u] : p0;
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

const uint local_slot = is_hi ? uint(slot) : (uint(slot) - uint(N_HI));
const auto le = NC_BG4_EXPERT(local_slot, uint(slot), true);
#ifdef NC_BG4_RAGGED
if (n_blk >= le.width) return;
#endif
const device T* xb0 = x_rot + size_t(p0 / uint(TOPK)) * uint(K);
const device T* xb1 = x_rot + size_t(p1 / uint(TOPK)) * uint(K);
const device T* xb2 = x_rot + size_t(p2 / uint(TOPK)) * uint(K);
const device T* xb3 = x_rot + size_t(p3 / uint(TOPK)) * uint(K);

const bool six = (N_LO == 0 || is_hi) ? nc_bg4_ksc<RATE_HI>() == 6u : nc_bg4_ksc<RATE_LO>() == 6u;
const bool use_wpl = (uint(K) & 255u) == 0u &&
    (six ? bool(NC_BG4_FAST6) : (uint(K) <= 1024u || USE_GROUPS != 0));
const uint lanes = (N_LO == 0 || is_hi) ? nc_bg4_sub_lanes<RATE_HI, uint(K)>() : nc_bg4_sub_lanes<RATE_LO, uint(K)>();
const uint thrM = lane / lanes;
const uint thrN = lane % lanes;
const uint lane_base = thrM * lanes;

if (use_wpl) {
    if (USE_GROUPS == 0 || BM <= 1 || live == 1u) {
        for (uint ri = 0u; ri < 32u; ri += 64u / lanes) {
            const uint n_loc0 = sg * 32u + ri + thrM * 2u;
            const uint n0 = n_blk + n_loc0;
            float2 vals;
            if (N_LO == 0 || is_hi) {
                vals = nc_bg4_dot2_wpl_sub<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, thrN, lane_base, xb0);
            } else {
                vals = nc_bg4_dot2_wpl_sub<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, thrN, lane_base, xb0);
            }
            if (thrN == 0u) {
                tg_h[0][n_loc0]      = vals.x;
                tg_h[0][n_loc0 + 1u] = vals.y;
            }
        }
    } else if (BM >= 2 && live == 2u) {
        for (uint ri = 0u; ri < 32u; ri += 64u / lanes) {
            const uint n_loc0 = sg * 32u + ri + thrM * 2u;
            const uint n0 = n_blk + n_loc0;
            float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
            if (N_LO == 0 || is_hi) {
                nc_bg4_dot2_m_wpl_sub<RATE_HI, uint(K), uint(N), 2u, T>(hi_s, hi_sc, le, n0, thrN, lane_base, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
            } else {
                nc_bg4_dot2_m_wpl_sub<RATE_LO, uint(K), uint(N), 2u, T>(lo_s, lo_sc, le, n0, thrN, lane_base, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
            }
            if (thrN == 0u) {
                tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
                tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
            }
        }
    } else if (BM >= 3 && live == 3u) {
        for (uint ri = 0u; ri < 32u; ri += 64u / lanes) {
            const uint n_loc0 = sg * 32u + ri + thrM * 2u;
            const uint n0 = n_blk + n_loc0;
            float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
            float o20 = 0.0f, o21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
            if (N_LO == 0 || is_hi) {
                nc_bg4_dot2_m_wpl_sub<RATE_HI, uint(K), uint(N), 3u, T>(hi_s, hi_sc, le, n0, thrN, lane_base, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
            } else {
                nc_bg4_dot2_m_wpl_sub<RATE_LO, uint(K), uint(N), 3u, T>(lo_s, lo_sc, le, n0, thrN, lane_base, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
            }
            if (thrN == 0u) {
                tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
                tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
                tg_h[2][n_loc0] = o20; tg_h[2][n_loc0 + 1u] = o21;
            }
        }
    } else if (BM >= 4) {
        for (uint ri = 0u; ri < 32u; ri += 64u / lanes) {
            const uint n_loc0 = sg * 32u + ri + thrM * 2u;
            const uint n0 = n_blk + n_loc0;
            float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
            float o20 = 0.0f, o21 = 0.0f, o30 = 0.0f, o31 = 0.0f;
            if (N_LO == 0 || is_hi) {
                nc_bg4_dot2_m_wpl_sub<RATE_HI, uint(K), uint(N), 4u, T>(hi_s, hi_sc, le, n0, thrN, lane_base, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
            } else {
                nc_bg4_dot2_m_wpl_sub<RATE_LO, uint(K), uint(N), 4u, T>(lo_s, lo_sc, le, n0, thrN, lane_base, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
            }
            if (thrN == 0u) {
                tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
                tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
                tg_h[2][n_loc0] = o20; tg_h[2][n_loc0 + 1u] = o21;
                tg_h[3][n_loc0] = o30; tg_h[3][n_loc0 + 1u] = o31;
            }
        }
    }
} else if (USE_GROUPS == 0 || BM <= 1 || live == 1u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float2 vals;
        if (N_LO == 0 || is_hi) {
            vals = nc_bg4_dot2<RATE_HI, uint(K), uint(N), T>(hi_s, hi_sc, le, n0, lane, xb0);
        } else {
            vals = nc_bg4_dot2<RATE_LO, uint(K), uint(N), T>(lo_s, lo_sc, le, n0, lane, xb0);
        }
        if (lane == 0u) {
            tg_h[0][n_loc0]      = vals.x;
            tg_h[0][n_loc0 + 1u] = vals.y;
        }
    }
} else if (BM >= 2 && live == 2u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 2u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 2u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb0, xb0, o00, o01, o10, o11, d20, d21, d30, d31);
        }
        if (lane == 0u) {
            tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
            tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
        }
    }
} else if (BM >= 3 && live == 3u) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 3u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 3u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb0, o00, o01, o10, o11, o20, o21, d30, d31);
        }
        if (lane == 0u) {
            tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
            tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
            tg_h[2][n_loc0] = o20; tg_h[2][n_loc0 + 1u] = o21;
        }
    }
} else if (BM >= 4) {
    for (uint ri = 0u; ri < 32u; ri += 2u) {
        const uint n_loc0 = sg * 32u + ri;
        const uint n0 = n_blk + n_loc0;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, o30 = 0.0f, o31 = 0.0f;
        if (N_LO == 0 || is_hi) {
            nc_bg4_dot2_m<RATE_HI, uint(K), uint(N), 4u, T>(hi_s, hi_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            nc_bg4_dot2_m<RATE_LO, uint(K), uint(N), 4u, T>(lo_s, lo_sc, le, n0, lane, xb0, xb1, xb2, xb3, o00, o01, o10, o11, o20, o21, o30, o31);
        }
        if (lane == 0u) {
            tg_h[0][n_loc0] = o00; tg_h[0][n_loc0 + 1u] = o01;
            tg_h[1][n_loc0] = o10; tg_h[1][n_loc0 + 1u] = o11;
            tg_h[2][n_loc0] = o20; tg_h[2][n_loc0 + 1u] = o21;
            tg_h[3][n_loc0] = o30; tg_h[3][n_loc0 + 1u] = o31;
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg < live) {
    float v[8];
    const uint off = lane * 8u;
    const float4 s0 = float4(signs_w2[n_blk + off], signs_w2[n_blk + off + 1u], signs_w2[n_blk + off + 2u], signs_w2[n_blk + off + 3u]);
    const float4 s1 = float4(signs_w2[n_blk + off + 4u], signs_w2[n_blk + off + 5u], signs_w2[n_blk + off + 6u], signs_w2[n_blk + off + 7u]);
    v[0] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 0u], clamp_scale, inv_clamp, s0.x);
    v[1] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 1u], clamp_scale, inv_clamp, s0.y);
    v[2] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 2u], clamp_scale, inv_clamp, s0.z);
    v[3] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 3u], clamp_scale, inv_clamp, s0.w);
    v[4] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 4u], clamp_scale, inv_clamp, s1.x);
    v[5] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 5u], clamp_scale, inv_clamp, s1.y);
    v[6] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 6u], clamp_scale, inv_clamp, s1.z);
    v[7] = nc_bg4_clamped_relu2_sign<T>(tg_h[sg][off + 7u], clamp_scale, inv_clamp, s1.w);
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
