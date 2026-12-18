// NemoChonk BG4v3 universal M1-M5+ batched single-bank matvec for prefill and NAX tail groups.
// Reads each expert's weights once across up to BM (<= 32) rows routed to that expert.
// TG = (128, 1, 1) -> 4 simdgroups, 1 output row per simdgroup, 0 B TG memory.

const auto group = groups + threadgroup_position_in_grid.y * uint(BM + 2);
const uint live = group[1];
if (live == 0u) return;
const uint expert = group[0];
const auto pair = group + 2;

const uint lane = thread_index_in_simdgroup;
const uint n = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (n >= uint(N)) return;

if (expert >= uint(NBANK)) {
    if (lane == 0u) {
        for (uint j = 0u; j < live; ++j) {
            y[size_t(pair[j]) * uint(N) + n] = T(0);
        }
    }
    return;
}

constexpr uint KSC = nc_bg4_ksc<RATE>();
constexpr uint FB  = nc_bg4_fbits<RATE>();
constexpr uint W   = 8u + KSC;
constexpr uint SW  = nc_bg4_sw_words<RATE>(uint(K));
constexpr uint RW  = nc_bg4_rw_words<RATE>(uint(K));

const size_t row = size_t(expert) * uint(N) + n;
const device uint* r0 = stream + row * RW;
const device uint* f0 = r0 + SW;
const device vec<T, 4>* xr = (const device vec<T, 4>*)x;

float acc[BM];
#pragma clang loop unroll(full)
for (uint j = 0u; j < uint(BM); ++j) acc[j] = 0.0f;

if ((uint(K) & 127u) == 0u) {
    const uint end_l    = (lane + 1u) * KSC;
    const uint wi_l     = (end_l - 1u) >> 5u;
    const uint rshift_l = (0u - end_l) & 31u;
    const uint lshift_l = 32u - rshift_l;
    const bool need_prev = (rshift_l > 32u - W);
    const uint c0_l = NC_BG4_C0[lane & 3u];
    const uint c1_l = NC_BG4_C1[lane & 3u];
    const uint fword_l  = (FB == 1u) ? (lane >> 3u) : (lane >> 2u);
    const uint fshift_l = (FB == 1u) ? (lane & 7u)  : ((lane & 3u) << 1u);

    const uint src0 = (USE_SRC != 0) ? src_rows[pair[0]] : pair[0];
    const device vec<T, 4>* first_x = xr + size_t(src0) * (uint(K) >> 2u) + lane;
    {
        const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
        const uint fw = (FB == 0u) ? 0u : f0[fword_l];
        const float4 z = float4(as_type<char4>(nc_bg4_decode_hot<RATE>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
        acc[0] += dot(z, float4(first_x[0]));
        if (live > 1u) {
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < uint(BM); ++j) {
                if (j < live) {
                    const uint sr = (USE_SRC != 0) ? src_rows[pair[j]] : pair[j];
                    acc[j] += dot(z, float4(xr[size_t(sr) * (uint(K) >> 2u) + lane]));
                }
            }
        }
    }
    #pragma clang loop unroll_count(2)
    for (uint g = 1u; g < uint(K) / 128u; ++g) {
        const uint cidx = g * KSC + wi_l;
        const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
        const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
        const float4 z = float4(as_type<char4>(nc_bg4_decode_hot<RATE>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
        acc[0] += dot(z, float4(first_x[g * 32u]));
        if (live > 1u) {
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < uint(BM); ++j) {
                if (j < live) {
                    const uint sr = (USE_SRC != 0) ? src_rows[pair[j]] : pair[j];
                    acc[j] += dot(z, float4(xr[size_t(sr) * (uint(K) >> 2u) + g * 32u + lane]));
                }
            }
        }
    }
} else {
    if (lane < (uint(K) >> 2u)) {
        const float4 z = float4(as_type<char4>(nc_bg4_decode_at<RATE>(r0, SW, lane)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(BM); ++j) {
            if (j < live) {
                const uint sr = (USE_SRC != 0) ? src_rows[pair[j]] : pair[j];
                acc[j] += dot(z, float4(xr[size_t(sr) * (uint(K) >> 2u) + lane]));
            }
        }
    }
}

const float scale = float(srow[row]) * nc_bg4_unit<RATE>();
#pragma clang loop unroll(full)
for (uint j = 0u; j < uint(BM); ++j) {
    if (j < live) {
        const float total = simd_sum(acc[j]);
        if (lane == 0u) {
            y[size_t(pair[j]) * uint(N) + n] = T(total * scale);
        }
    }
}
