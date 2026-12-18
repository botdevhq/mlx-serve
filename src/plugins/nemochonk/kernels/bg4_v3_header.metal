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

template <int Rate>
inline uint nc_bg4_decode_edge_u32(uint edge, uint fine_bits, uint c0, uint c1) {
    constexpr uint FB    = nc_bg4_fbits<Rate>();
    constexpr uint DELTA = nc_bg4_delta<Rate>();
    constexpr uint OFF   = (128u - nc_bg4_bias<Rate>()) * 0x01010101u;
    const uint x  = (edge ^ (edge >> 7u)) ^ NC_BG4_FOLD;
    const uint u0 = x * c0;
    const uint u1 = x * c1 + NC_BG4_ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if (FB == 0u) return (c + OFF) ^ 0x80808080u;
    return (c + DELTA * fine_bits + OFF) ^ 0x80808080u;
}

// Decode 16 weights (4 groups of 4 at phase kq in 0..3) for 64-weight sub-block s into half4 slots.
// Carries prev_w across sub-blocks s = 0..(K/64 - 1); bit-exact with nc_bg4_decode_at for all 5 rates.
template <int Rate, uint K, typename RowPtr, typename Half4DstPtr>
inline void nc_bg4_decode_half64_sub(RowPtr rp, thread uint& prev_w, uint s, uint kq, uint c0, uint c1,
                                     Half4DstPtr dst) {
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint SW  = nc_bg4_sw_words<Rate>(K);
    uint4 fw = uint4(0u);
    if (FB == 1u) {
        const uint2 f2 = ((const device uint2*)(rp + SW))[s];
        fw = uint4(f2.x, f2.y, 0u, 0u);
    } else if (FB == 2u) {
        if (KSC == 4u) {
            fw = ((const device uint4*)(rp + SW))[s];
        } else {
            const device uint2* fp = (const device uint2*)(rp + SW + s * 4u);
            const uint2 a = fp[0], b = fp[1];
            fw = uint4(a.x, a.y, b.x, b.y);
        }
    }
    const uint sh_e = (FB == 1u) ? kq : (kq << 1u);
    const uint sh_o = kq + 4u;
    if (KSC == 4u) {
        const uint2 cw = ((const device uint2*)rp)[s];
        const uint re = 28u - (kq << 2u);
        const uint le = 4u + (kq << 2u);
        const uint ro = 12u - (kq << 2u);
        const uint q0 = nc_bg4_decode_edge_u32<Rate>(((cw.x >> re) | (prev_w << le)) & 0xFFFu,
            (FB == 1u) ? ((fw.x >> sh_e) & 0x01010101u) : ((fw.x >> sh_e) & 0x03030303u), c0, c1);
        const uint q1 = nc_bg4_decode_edge_u32<Rate>((cw.x >> ro) & 0xFFFu,
            (FB == 1u) ? ((fw.x >> sh_o) & 0x01010101u) : ((fw.y >> sh_e) & 0x03030303u), c0, c1);
        const uint q2 = nc_bg4_decode_edge_u32<Rate>(((cw.y >> re) | (cw.x << le)) & 0xFFFu,
            (FB == 1u) ? ((fw.y >> sh_e) & 0x01010101u) : ((fw.z >> sh_e) & 0x03030303u), c0, c1);
        const uint q3 = nc_bg4_decode_edge_u32<Rate>((cw.y >> ro) & 0xFFFu,
            (FB == 1u) ? ((fw.y >> sh_o) & 0x01010101u) : ((fw.w >> sh_e) & 0x03030303u), c0, c1);
        dst[0]  = half4(as_type<char4>(q0));
        dst[4]  = half4(as_type<char4>(q1));
        dst[8]  = half4(as_type<char4>(q2));
        dst[12] = half4(as_type<char4>(q3));
        prev_w = cw.y;
    } else {
        const uint cbase = s * 3u;
        const uint w0 = rp[cbase];
        const uint w1 = rp[cbase + 1u];
        const uint w2 = rp[cbase + 2u];
        const uint s0 = 26u - 6u * kq;
        const uint l0 = 6u + 6u * kq;
        const uint s3 = 18u - 6u * kq;
        const bool kq0 = (kq == 0u);
        const bool kq01 = (kq < 2u);
        const uint r1 = kq0 ? 2u : (34u - 6u * kq);
        const uint l1 = kq0 ? 0u : (6u * kq - 2u);
        const uint r2 = kq01 ? (10u - 6u * kq) : (42u - 6u * kq);
        const uint l2 = kq01 ? 0u : (6u * kq - 10u);
        const uint q0 = nc_bg4_decode_edge_u32<Rate>(((w0 >> s0) | (prev_w << l0)) & 0x3FFFu,
            (FB == 0u) ? 0u : ((FB == 1u) ? ((fw.x >> sh_e) & 0x01010101u) : ((fw.x >> sh_e) & 0x03030303u)), c0, c1);
        const uint q1 = nc_bg4_decode_edge_u32<Rate>((kq0 ? (w0 >> r1) : ((w1 >> r1) | (w0 << l1))) & 0x3FFFu,
            (FB == 0u) ? 0u : ((FB == 1u) ? ((fw.x >> sh_o) & 0x01010101u) : ((fw.y >> sh_e) & 0x03030303u)), c0, c1);
        const uint q2 = nc_bg4_decode_edge_u32<Rate>((kq01 ? (w1 >> r2) : ((w2 >> r2) | (w1 << l2))) & 0x3FFFu,
            (FB == 0u) ? 0u : ((FB == 1u) ? ((fw.y >> sh_e) & 0x01010101u) : ((fw.z >> sh_e) & 0x03030303u)), c0, c1);
        const uint q3 = nc_bg4_decode_edge_u32<Rate>((w2 >> s3) & 0x3FFFu,
            (FB == 0u) ? 0u : ((FB == 1u) ? ((fw.y >> sh_o) & 0x01010101u) : ((fw.w >> sh_e) & 0x03030303u)), c0, c1);
        dst[0]  = half4(as_type<char4>(q0));
        dst[4]  = half4(as_type<char4>(q1));
        dst[8]  = half4(as_type<char4>(q2));
        dst[12] = half4(as_type<char4>(q3));
        prev_w = w2;
    }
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
        if (KSC == 4u) {
            const uint prev_lane = (lane - 8u) & 31u;
            const bool hi_lanes = (lane >= 8u);
            uint prev_carry = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < K / 128u; ++g) {
                const uint cw = r0[g * 4u + wi_l];
                const uint sh_prev = simd_shuffle(cw, prev_lane);
                const uint p0 = hi_lanes ? sh_prev : prev_carry;
                prev_carry = simd_shuffle(cw, 24u);
                const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
                const uint q0 = nc_bg4_decode_hot<Rate>(cw, p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
                acc += dot(float4(as_type<char4>(q0)), float4(xv[g * 32u]));
            }
        } else {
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
        }
    } else {
        if (lane < (K >> 2u)) {
            const uint q0 = nc_bg4_decode_at<Rate>(r0, SW, lane);
            acc += dot(float4(as_type<char4>(q0)), float4(xv[0]));
        }
    }
    return simd_sum(acc) * (float(srow[row]) * nc_bg4_unit<Rate>());
}

// Paired 2-row dot product sharing x_row across adjacent output rows n and n + 1.
template <int Rate, uint K, uint N, typename T, typename StreamPtr, typename ScalePtr>
inline float2 nc_bg4_dot2(StreamPtr stream, ScalePtr srow,
                          uint expert, uint n, uint lane, const device T* x_row) {
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    constexpr uint SW  = nc_bg4_sw_words<Rate>(K);
    constexpr uint RW  = nc_bg4_rw_words<Rate>(K);
    const size_t row0 = size_t(expert) * N + n;
    const auto r0 = stream + row0 * RW;
    const auto f0 = r0 + SW;
    const auto r1 = r0 + RW;
    const auto f1 = r1 + SW;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)x_row + lane;

    float acc0 = 0.0f, acc1 = 0.0f;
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
        if (KSC == 4u) {
            const uint prev_lane = (lane - 8u) & 31u;
            const bool hi_lanes = (lane >= 8u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < K / 128u; ++g) {
                const uint cidx = g * 4u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const float4 x_val = float4(xv[g * 32u]);
                const uint p0 = hi_lanes ? simd_shuffle(cw0, prev_lane) : carry0;
                const uint p1 = hi_lanes ? simd_shuffle(cw1, prev_lane) : carry1;
                carry0 = simd_shuffle(cw0, 24u);
                carry1 = simd_shuffle(cw1, 24u);
                const uint q0 = nc_bg4_decode_hot<Rate>(cw0, p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l);
                const uint q1 = nc_bg4_decode_hot<Rate>(cw1, p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l);
                acc0 += dot(float4(as_type<char4>(q0)), x_val);
                acc1 += dot(float4(as_type<char4>(q1)), x_val);
            }
        } else {
            {
                const float4 x_val = float4(xv[0]);
                const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
                const uint p1 = (need_prev && wi_l != 0u) ? r1[wi_l - 1u] : 0u;
                const uint fw0 = (FB == 0u) ? 0u : f0[fword_l];
                const uint fw1 = (FB == 0u) ? 0u : f1[fword_l];
                const uint q0 = nc_bg4_decode_hot<Rate>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l);
                const uint q1 = nc_bg4_decode_hot<Rate>(r1[wi_l], p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l);
                acc0 += dot(float4(as_type<char4>(q0)), x_val);
                acc1 += dot(float4(as_type<char4>(q1)), x_val);
            }
            #pragma clang loop unroll_count(2)
            for (uint g = 1u; g < K / 128u; ++g) {
                const uint cidx = g * KSC + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const float4 x_val = float4(xv[g * 32u]);
                const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
                const uint p1 = need_prev ? r1[cidx - 1u] : 0u;
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const uint q0 = nc_bg4_decode_hot<Rate>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l);
                const uint q1 = nc_bg4_decode_hot<Rate>(r1[cidx], p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l);
                acc0 += dot(float4(as_type<char4>(q0)), x_val);
                acc1 += dot(float4(as_type<char4>(q1)), x_val);
            }
        }
    } else {
        if (lane < (K >> 2u)) {
            const float4 x_val = float4(xv[0]);
            const uint q0 = nc_bg4_decode_at<Rate>(r0, SW, lane);
            const uint q1 = nc_bg4_decode_at<Rate>(r1, SW, lane);
            acc0 += dot(float4(as_type<char4>(q0)), x_val);
            acc1 += dot(float4(as_type<char4>(q1)), x_val);
        }
    }
    return float2(
        simd_sum(acc0) * (float(srow[row0]) * nc_bg4_unit<Rate>()),
        simd_sum(acc1) * (float(srow[row0 + 1u]) * nc_bg4_unit<Rate>()));
}

// Zero-spill paired 2-row dot product across M in {2, 3, 4} tokens sharing the same expert.
// Uses explicit scalar registers (zero thread-local array spills, zero branches inside K loop).
template <int Rate, uint K, uint N, uint M, typename T, typename StreamPtr, typename ScalePtr>
inline void nc_bg4_dot2_m(StreamPtr stream, ScalePtr srow,
                          uint expert, uint n0, uint lane,
                          const device T* x_base0,
                          const device T* x_base1,
                          const device T* x_base2,
                          const device T* x_base3,
                          thread float& o00, thread float& o01,
                          thread float& o10, thread float& o11,
                          thread float& o20, thread float& o21,
                          thread float& o30, thread float& o31) {
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    constexpr uint SW  = nc_bg4_sw_words<Rate>(K);
    constexpr uint RW  = nc_bg4_rw_words<Rate>(K);
    const size_t row0 = size_t(expert) * N + n0;
    const auto r0 = stream + row0 * RW;
    const auto f0 = r0 + SW;
    const auto r1 = r0 + RW;
    const auto f1 = r1 + SW;

    const device vec<T, 4>* xv0 = (const device vec<T, 4>*)x_base0 + lane;
    const device vec<T, 4>* xv1 = (const device vec<T, 4>*)x_base1 + lane;
    const device vec<T, 4>* xv2 = (const device vec<T, 4>*)x_base2 + lane;
    const device vec<T, 4>* xv3 = (const device vec<T, 4>*)x_base3 + lane;

    float a00 = 0.0f, a01 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f;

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
        if (KSC == 4u) {
            const uint prev_lane = (lane - 8u) & 31u;
            const bool hi_lanes = (lane >= 8u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < K / 128u; ++g) {
                const uint cidx = g * 4u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const uint p0 = hi_lanes ? simd_shuffle(cw0, prev_lane) : carry0;
                const uint p1 = hi_lanes ? simd_shuffle(cw1, prev_lane) : carry1;
                carry0 = simd_shuffle(cw0, 24u);
                carry1 = simd_shuffle(cw1, 24u);
                const float4 z0 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(cw0, p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l)));
                const float4 z1 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(cw1, p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l)));
                const uint xoff = g * 32u;
                const float4 vx0 = float4(xv0[xoff]);
                const float4 vx1 = float4(xv1[xoff]);
                a00 += dot(z0, vx0); a01 += dot(z1, vx0);
                a10 += dot(z0, vx1); a11 += dot(z1, vx1);
                if (M >= 3u) {
                    const float4 vx2 = float4(xv2[xoff]);
                    a20 += dot(z0, vx2); a21 += dot(z1, vx2);
                }
                if (M >= 4u) {
                    const float4 vx3 = float4(xv3[xoff]);
                    a30 += dot(z0, vx3); a31 += dot(z1, vx3);
                }
            }
        } else {
            {
                const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
                const uint p1 = (need_prev && wi_l != 0u) ? r1[wi_l - 1u] : 0u;
                const uint fw0 = (FB == 0u) ? 0u : f0[fword_l];
                const uint fw1 = (FB == 0u) ? 0u : f1[fword_l];
                const float4 z0 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l)));
                const float4 z1 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(r1[wi_l], p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l)));
                const float4 vx0 = float4(xv0[0]);
                const float4 vx1 = float4(xv1[0]);
                a00 += dot(z0, vx0); a01 += dot(z1, vx0);
                a10 += dot(z0, vx1); a11 += dot(z1, vx1);
                if (M >= 3u) {
                    const float4 vx2 = float4(xv2[0]);
                    a20 += dot(z0, vx2); a21 += dot(z1, vx2);
                }
                if (M >= 4u) {
                    const float4 vx3 = float4(xv3[0]);
                    a30 += dot(z0, vx3); a31 += dot(z1, vx3);
                }
            }
            #pragma clang loop unroll_count(2)
            for (uint g = 1u; g < K / 128u; ++g) {
                const uint cidx = g * KSC + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
                const uint p1 = need_prev ? r1[cidx - 1u] : 0u;
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const float4 z0 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l)));
                const float4 z1 = float4(as_type<char4>(nc_bg4_decode_hot<Rate>(r1[cidx], p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l)));
                const uint xoff = g * 32u;
                const float4 vx0 = float4(xv0[xoff]);
                const float4 vx1 = float4(xv1[xoff]);
                a00 += dot(z0, vx0); a01 += dot(z1, vx0);
                a10 += dot(z0, vx1); a11 += dot(z1, vx1);
                if (M >= 3u) {
                    const float4 vx2 = float4(xv2[xoff]);
                    a20 += dot(z0, vx2); a21 += dot(z1, vx2);
                }
                if (M >= 4u) {
                    const float4 vx3 = float4(xv3[xoff]);
                    a30 += dot(z0, vx3); a31 += dot(z1, vx3);
                }
            }
        }
    } else {
        if (lane < (K >> 2u)) {
            const float4 z0 = float4(as_type<char4>(nc_bg4_decode_at<Rate>(r0, SW, lane)));
            const float4 z1 = float4(as_type<char4>(nc_bg4_decode_at<Rate>(r1, SW, lane)));
            const float4 vx0 = float4(xv0[0]);
            const float4 vx1 = float4(xv1[0]);
            a00 += dot(z0, vx0); a01 += dot(z1, vx0);
            a10 += dot(z0, vx1); a11 += dot(z1, vx1);
            if (M >= 3u) {
                const float4 vx2 = float4(xv2[0]);
                a20 += dot(z0, vx2); a21 += dot(z1, vx2);
            }
            if (M >= 4u) {
                const float4 vx3 = float4(xv3[0]);
                a30 += dot(z0, vx3); a31 += dot(z1, vx3);
            }
        }
    }
    const float sc0 = float(srow[row0]) * nc_bg4_unit<Rate>();
    const float sc1 = float(srow[row0 + 1u]) * nc_bg4_unit<Rate>();
    o00 = simd_sum(a00) * sc0; o01 = simd_sum(a01) * sc1;
    o10 = simd_sum(a10) * sc0; o11 = simd_sum(a11) * sc1;
    if (M >= 3u) { o20 = simd_sum(a20) * sc0; o21 = simd_sum(a21) * sc1; }
    if (M >= 4u) { o30 = simd_sum(a30) * sc0; o31 = simd_sum(a31) * sc1; }
}

template <typename T>
inline float nc_bg4_clamped_relu2_sign(float val, float clamp_scale, float inv_clamp, float sgn) {
    const float vq = float(T(val));
    const float z = vq * inv_clamp;
    const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
    const float c = float(T(clamp_scale * th));
    const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
    return float(T(r * r)) * sgn;
}
