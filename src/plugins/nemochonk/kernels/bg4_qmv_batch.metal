// NemoChonk BG4v3 batched expert-grouped matvec (prefill tails & universal fallback).
// Paired rows use 4 or 8 lanes per dot. The general path uses one full SIMD group per row.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint grp = threadgroup_position_in_grid.y;
const uint gbase = grp * (uint(BM) + 2u);
const uint local_slot = groups[gbase];
const uint live = groups[gbase + 1u];
if (live == 0u) return;
const auto pair = groups + gbase + 2u;

// Let the normal invalid-slot branches zero every live pair without reading widths.
#ifdef NC_BG4_RAGGED
const auto expert = local_slot < uint(NBANK)
    ? NC_BG4_EXPERT(local_slot, uint(SLOT_BASE) + local_slot, UP != 0)
    : nc_bg4_expert{};
if (expert.up && threadgroup_position_in_grid.x * uint(ROWS_PER_TG) >= expert.width) return;
#else
const auto expert = local_slot;
#endif

if (ROWS_PER_TG != 4) {
    constexpr uint Lanes = nc_bg4_sub_lanes<RATE, uint(K)>();
    const uint sub = lane / Lanes;
    const uint thrN = lane % Lanes;
    const uint lane_base = sub * Lanes;
    const uint n0 = threadgroup_position_in_grid.x * uint(ROWS_PER_TG) + sg * (64u / Lanes) + sub * 2u;
    if (n0 >= uint(N)) return;
    if (local_slot >= uint(NBANK)) {
        if (thrN == 0u) {
            for (uint j = 0u; j < live; ++j) {
                y[size_t(pair[j]) * uint(N) + n0] = T(0);
                if (n0 + 1u < uint(N)) y[size_t(pair[j]) * uint(N) + n0 + 1u] = T(0);
            }
        }
        return;
    }
    for (uint jb = 0u; jb < live; jb += 4u) {
        const uint rem = live - jb;
        const uint p0 = pair[jb];
        const uint p1 = (rem > 1u) ? pair[jb + 1u] : p0;
        const uint p2 = (rem > 2u) ? pair[jb + 2u] : p0;
        const uint p3 = (rem > 3u) ? pair[jb + 3u] : p0;
        const auto x0 = x + size_t((USE_SRC != 0) ? src_rows[p0] : p0) * uint(K);
        const auto x1 = x + size_t((USE_SRC != 0) ? src_rows[p1] : p1) * uint(K);
        const auto x2 = x + size_t((USE_SRC != 0) ? src_rows[p2] : p2) * uint(K);
        const auto x3 = x + size_t((USE_SRC != 0) ? src_rows[p3] : p3) * uint(K);
        float o00, o01, o10, o11, o20, o21, o30, o31;
        if (rem >= 4u) {
            nc_bg4_dot2_m_wpl_sub<RATE, uint(K), uint(N), 4u, T>(stream, srow, expert, n0, thrN, lane_base, x0, x1, x2, x3, o00, o01, o10, o11, o20, o21, o30, o31);
        } else if (rem == 3u) {
            nc_bg4_dot2_m_wpl_sub<RATE, uint(K), uint(N), 3u, T>(stream, srow, expert, n0, thrN, lane_base, x0, x1, x2, x0, o00, o01, o10, o11, o20, o21, o30, o31);
        } else if (rem == 2u) {
            nc_bg4_dot2_m_wpl_sub<RATE, uint(K), uint(N), 2u, T>(stream, srow, expert, n0, thrN, lane_base, x0, x1, x0, x0, o00, o01, o10, o11, o20, o21, o30, o31);
        } else {
            const float2 r = nc_bg4_dot2_wpl_sub<RATE, uint(K), uint(N), T>(stream, srow, expert, n0, thrN, lane_base, x0);
            o00 = r.x; o01 = r.y; o10 = 0.0f; o11 = 0.0f; o20 = 0.0f; o21 = 0.0f; o30 = 0.0f; o31 = 0.0f;
        }
        if (thrN == 0u) {
            y[size_t(p0) * uint(N) + n0] = T(o00);
            if (n0 + 1u < uint(N)) y[size_t(p0) * uint(N) + n0 + 1u] = T(o01);
            if (rem > 1u) { y[size_t(p1) * uint(N) + n0] = T(o10); if (n0 + 1u < uint(N)) y[size_t(p1) * uint(N) + n0 + 1u] = T(o11); }
            if (rem > 2u) { y[size_t(p2) * uint(N) + n0] = T(o20); if (n0 + 1u < uint(N)) y[size_t(p2) * uint(N) + n0 + 1u] = T(o21); }
            if (rem > 3u) { y[size_t(p3) * uint(N) + n0] = T(o30); if (n0 + 1u < uint(N)) y[size_t(p3) * uint(N) + n0 + 1u] = T(o31); }
        }
    }
    return;
}

const uint n = threadgroup_position_in_grid.x * 4u + sg;
if (n >= uint(N)) return;
if (local_slot >= uint(NBANK)) {
    if (lane == 0u) {
        for (uint j = 0u; j < live; ++j) y[size_t(pair[j]) * uint(N) + n] = T(0);
    }
    return;
}
constexpr uint KSC = nc_bg4_ksc<RATE>();
constexpr uint FB  = nc_bg4_fbits<RATE>();
constexpr uint W   = 8u + KSC;
const nc_bg4_matrix mat = nc_bg4_matrix_for<RATE, uint(K), uint(N)>(expert);
const uint SW = nc_bg4_sw_words<RATE>(mat.k);
const uint RW = nc_bg4_rw_words<RATE>(mat.k);

const size_t row = mat.scales + n;
const device uint* r0 = stream + mat.words + size_t(n) * RW;
const device uint* f0 = r0 + SW;
const device vec<T, 4>* xr = (const device vec<T, 4>*)x;

uint pj[BM];
const device vec<T, 4>* xp[BM];
float acc[BM];
#pragma clang loop unroll(full)
for (uint j = 0u; j < uint(BM); ++j) {
    const uint p = pair[(j < live) ? j : 0u];
    pj[j] = p;
    const uint sr = (USE_SRC != 0) ? src_rows[p] : p;
    xp[j] = xr + size_t(sr) * (uint(K) >> 2u) + lane;
    acc[j] = 0.0f;
}

constexpr bool Shuffle6 = NC_BG4_FAST6 && KSC == 6u;
if ((uint(K) & 127u) == 0u || Shuffle6) {
    const uint end_l    = (lane + 1u) * KSC;
    const uint wi_l     = (end_l - 1u) >> 5u;
    const uint rshift_l = (0u - end_l) & 31u;
    const uint lshift_l = 32u - rshift_l;
    const bool need_prev = (rshift_l > 32u - W);
    const uint c0_l = NC_BG4_C0[lane & 3u];
    const uint c1_l = NC_BG4_C1[lane & 3u];
    const uint fword_l  = (FB == 1u) ? (lane >> 3u) : (lane >> 2u);
    const uint fshift_l = (FB == 1u) ? (lane & 7u)  : ((lane & 3u) << 1u);

    if (KSC == 4u || Shuffle6) {
        // First lane holding word w is floor(32*w/KSC). Word zero uses the prior stripe.
        const uint prev_lane = (KSC == 4u) ? ((lane - 8u) & 31u) : ((wi_l == 0u) ? 0u : ((wi_l - 1u) * 32u / 6u));
        const bool hi_lanes = (wi_l != 0u);
        uint prev_carry = 0u;
        #pragma clang loop unroll_count(2)
        for (uint g = 0u; g < mat.k / 128u; ++g) {
            const uint cw = r0[g * KSC + wi_l];
            const uint sh_prev = simd_shuffle(cw, prev_lane);
            const uint p0 = hi_lanes ? sh_prev : prev_carry;
            prev_carry = simd_shuffle(cw, (KSC == 4u) ? 24u : 31u);
            const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
            const float4 z = float4(as_type<char4>(nc_bg4_decode_hot<RATE>(cw, p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
            const uint xoff = g * 32u;
            acc[0] += dot(z, float4(xp[0][xoff]));
            if (live > 1u) {
                #pragma clang loop unroll(full)
                for (uint j = 1u; j < uint(BM); ++j) {
                    if (j < live) acc[j] += dot(z, float4(xp[j][xoff]));
                }
            }
        }
        if (Shuffle6 && (uint(K) & 127u) != 0u && lane < 16u) {
            const uint off = (mat.k / 128u) * 32u;
            const float4 z = float4(as_type<char4>(nc_bg4_decode_at<RATE>(r0, SW, off + lane)));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < uint(BM); ++j) {
                if (j < live) acc[j] += dot(z, float4(xp[j][off]));
            }
        }
    } else {
        {
            const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
            const uint fw = (FB == 0u) ? 0u : f0[fword_l];
            const float4 z = float4(as_type<char4>(nc_bg4_decode_hot<RATE>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
            acc[0] += dot(z, float4(xp[0][0]));
            if (live > 1u) {
                #pragma clang loop unroll(full)
                for (uint j = 1u; j < uint(BM); ++j) {
                    if (j < live) acc[j] += dot(z, float4(xp[j][0]));
                }
            }
        }
        #pragma clang loop unroll_count(2)
        for (uint g = 1u; g < mat.k / 128u; ++g) {
            const uint cidx = g * KSC + wi_l;
            const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
            const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
            const float4 z = float4(as_type<char4>(nc_bg4_decode_hot<RATE>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
            const uint xoff = g * 32u;
            acc[0] += dot(z, float4(xp[0][xoff]));
            if (live > 1u) {
                #pragma clang loop unroll(full)
                for (uint j = 1u; j < uint(BM); ++j) {
                    if (j < live) acc[j] += dot(z, float4(xp[j][xoff]));
                }
            }
        }
    }
} else {
    if (lane < (uint(K) >> 2u)) {
        const float4 z = float4(as_type<char4>(nc_bg4_decode_at<RATE>(r0, SW, lane)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(BM); ++j) {
            if (j < live) acc[j] += dot(z, float4(xp[j][0]));
        }
    }
}

const float scale = float(srow[row]) * nc_bg4_unit<RATE>();
#pragma clang loop unroll(full)
for (uint j = 0u; j < uint(BM); ++j) {
    if (j < live) {
        const float total = simd_sum(acc[j]);
        if (lane == 0u) {
            y[size_t(pj[j]) * uint(N) + n] = T(total * scale);
        }
    }
}
