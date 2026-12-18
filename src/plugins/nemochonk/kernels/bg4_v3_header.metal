// NemoChonk BG4v3 universal M1-M5+ codebook and row-dot helpers (no MPP / no if-constexpr).
constant uint NC_BG4_C0[4] = { 2256053735u, 2307823053u, 757290639u, 202243275u };
constant uint NC_BG4_C1[4] = { 3975542247u, 4239313087u, 1619884813u, 2437584051u };
constant uint NC_BG4_ADD1 = 0x5B93A71Du;
constant uint NC_BG4_FOLD = 0x2A55u;

template <int Rate> constexpr uint nc_bg4_ksc() {
    return (Rate == 15 || Rate == 25 || Rate == 35) ? 6u : 4u;
}
template <int Rate> constexpr uint nc_bg4_fbits() {
    return (Rate == 15) ? 0u : ((Rate >= 30) ? 2u : 1u);
}
template <int Rate> constexpr uint nc_bg4_delta() {
    return (Rate == 15) ? 0u : ((Rate == 20) ? 32u : ((Rate == 25) ? 24u : ((Rate == 30) ? 18u : 12u)));
}
template <int Rate> constexpr uint nc_bg4_bias() {
    return (118u + ((1u << nc_bg4_fbits<Rate>()) - 1u) * nc_bg4_delta<Rate>()) >> 1u;
}
template <int Rate> constexpr float nc_bg4_unit() {
    return (Rate == 15) ? 0.054f : ((Rate == 20 || Rate == 30) ? 0.042f : 0.048f);
}
template <int Rate> constexpr uint nc_bg4_sw_words(uint K) {
    return (K * nc_bg4_ksc<Rate>()) >> 7u;
}
template <int Rate> constexpr uint nc_bg4_pw_words(uint K) {
    return (K * nc_bg4_fbits<Rate>()) >> 5u;
}
template <int Rate> constexpr uint nc_bg4_rw_words(uint K) {
    return nc_bg4_sw_words<Rate>(K) + nc_bg4_pw_words<Rate>(K);
}

template <int Rate, typename RowPtr>
inline uint nc_bg4_decode_at(RowPtr row, uint sw_w, uint g) {
    constexpr uint KSC   = nc_bg4_ksc<Rate>();
    constexpr uint FB    = nc_bg4_fbits<Rate>();
    constexpr uint W     = 8u + KSC;
    constexpr uint EMASK = (1u << W) - 1u;
    constexpr uint DELTA = nc_bg4_delta<Rate>();
    constexpr uint OFF   = (128u - nc_bg4_bias<Rate>()) * 0x01010101u;
    const uint end    = (g + 1u) * KSC;
    const uint wi     = (end - 1u) >> 5u;
    const uint rshift = (0u - end) & 31u;
    const bool need_prev = (rshift > 32u - W);
    const uint prev   = (need_prev && wi != 0u) ? row[wi - 1u] : 0u;
    uint w = row[wi] >> rshift;
    if (need_prev) w |= prev << (32u - rshift);
    const uint edge = w & EMASK;
    const uint x  = (edge ^ (edge >> 7u)) ^ NC_BG4_FOLD;
    const uint u0 = x * NC_BG4_C0[g & 3u];
    const uint u1 = x * NC_BG4_C1[g & 3u] + NC_BG4_ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if (FB == 0u) return (c + OFF) ^ 0x80808080u;
    const uint fw = (FB == 1u) ? row[sw_w + (g >> 3u)] : row[sw_w + (g >> 2u)];
    const uint fs = (FB == 1u) ? (g & 7u) : ((g & 3u) << 1u);
    const uint fm = (FB == 1u) ? 0x01010101u : 0x03030303u;
    const uint f = (fw >> fs) & fm;
    return (c + DELTA * f + OFF) ^ 0x80808080u;
}

template <int Rate>
inline uint nc_bg4_decode_hot(uint word, uint prev, uint rshift, uint lshift, bool need_prev,
                              uint fine_word, uint fine_shift, uint c0, uint c1) {
    constexpr uint KSC   = nc_bg4_ksc<Rate>();
    constexpr uint FB    = nc_bg4_fbits<Rate>();
    constexpr uint W     = 8u + KSC;
    constexpr uint EMASK = (1u << W) - 1u;
    constexpr uint DELTA = nc_bg4_delta<Rate>();
    constexpr uint OFF   = (128u - nc_bg4_bias<Rate>()) * 0x01010101u;
    uint w = word >> rshift;
    if (need_prev) w |= prev << lshift;
    const uint edge = w & EMASK;
    const uint x  = (edge ^ (edge >> 7u)) ^ NC_BG4_FOLD;
    const uint u0 = x * c0;
    const uint u1 = x * c1 + NC_BG4_ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    const uint fmask = (FB == 1u) ? 0x01010101u : ((FB == 2u) ? 0x03030303u : 0u);
    const uint f = (fine_word >> fine_shift) & fmask;
    return (c + DELTA * f + OFF) ^ 0x80808080u;
}

template <int Rate, uint K, uint N, typename T, typename StreamPtr, typename ScalePtr>
inline float nc_bg4_dot1(StreamPtr stream, ScalePtr srow,
                         uint expert, uint n, uint lane, const device T* x_row) {
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    constexpr uint SW  = nc_bg4_sw_words<Rate>(K);
    constexpr uint RW  = nc_bg4_rw_words<Rate>(K);
    const size_t row = size_t(expert) * N + n;
    const auto r0 = stream + row * RW;
    const auto f0 = r0 + SW;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)x_row + lane;

    float acc = 0.0f;
    if ((K & 127u) == 0u) {
        const uint end_l    = (lane + 1u) * KSC;
        const uint wi_l     = (end_l - 1u) >> 5u;
        const uint rshift_l = (0u - end_l) & 31u;
        const uint lshift_l = 32u - rshift_l;
        const bool need_prev = (rshift_l > 32u - W);
        const uint c0_l = NC_BG4_C0[lane & 3u];
        const uint c1_l = NC_BG4_C1[lane & 3u];
        const uint fword_l  = (FB == 1u) ? (lane >> 3u) : (lane >> 2u);
        const uint fshift_l = (FB == 1u) ? (lane & 7u)  : ((lane & 3u) << 1u);
        {
            const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
            const uint fw = (FB == 0u) ? 0u : f0[fword_l];
            const uint q0 = nc_bg4_decode_hot<Rate>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
            acc += dot(float4(as_type<char4>(q0)), float4(xv[0]));
        }
        #pragma clang loop unroll_count(2)
        for (uint g = 1u; g < K / 128u; ++g) {
            const uint cidx = g * KSC + wi_l;
            const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
            const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
            const uint q0 = nc_bg4_decode_hot<Rate>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
            acc += dot(float4(as_type<char4>(q0)), float4(xv[g * 32u]));
        }
    } else {
        if (lane < (K >> 2u)) {
            const uint q0 = nc_bg4_decode_at<Rate>(r0, SW, lane);
            acc += dot(float4(as_type<char4>(q0)), float4(xv[0]));
        }
    }
    return simd_sum(acc) * (float(srow[row]) * nc_bg4_unit<Rate>());
}
