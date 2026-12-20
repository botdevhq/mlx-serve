template <typename T>
inline float4 nc_bg4_ld4(const device T* p) { return float4(*(const device vec<T, 4>*)p); }
template <typename T>
inline float4 nc_bg4_ld4(const constant T* p) { return float4(*(const constant vec<T, 4>*)p); }
inline uint2 nc_bg4_ld_u2(const device uint* p, uint idx) { return ((const device uint2*)p)[idx]; }
inline uint2 nc_bg4_ld_u2(const constant uint* p, uint idx) { return ((const constant uint2*)p)[idx]; }
inline uint4 nc_bg4_ld_u4(const device uint* p, uint idx) { return ((const device uint4*)p)[idx]; }
inline uint4 nc_bg4_ld_u4(const constant uint* p, uint idx) { return ((const constant uint4*)p)[idx]; }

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

// K and N remain activation strides. A ragged slot has a separate
// reduction length, stream word offset and scale element offset.
struct nc_bg4_matrix {
    uint k;
    size_t words, scales;
};

#ifdef NC_BG4_RAGGED
struct nc_bg4_expert {
    uint width, prefix, local_slot;
    bool up;
};
#define NC_BG4_EXPERT(LE, SLOT, UPWARD) nc_bg4_expert{widths[2u * (SLOT)], widths[2u * (SLOT) + 1u], LE, UPWARD}
#else
typedef uint nc_bg4_expert;
#define NC_BG4_EXPERT(LE, SLOT, UPWARD) (LE)
#endif

template <int Rate, uint K, uint N>
inline nc_bg4_matrix nc_bg4_matrix_for(nc_bg4_expert e) {
#ifdef NC_BG4_RAGGED
    const size_t words = size_t(e.prefix) * nc_bg4_rw_words<Rate>(e.up ? K : N);
    return {e.up ? K : e.width, words, e.up ? size_t(e.prefix) : size_t(e.local_slot) * N};
#else
    return {K, size_t(e) * N * nc_bg4_rw_words<Rate>(K), size_t(e) * N};
#endif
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
                                     Half4DstPtr dst, uint k = K) {
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    const uint SW = nc_bg4_sw_words<Rate>(k);
    uint4 fw = uint4(0u);
    if (FB == 1u) {
        const uint2 f2 = nc_bg4_ld_u2(rp + SW, s);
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
        const uint2 cw = nc_bg4_ld_u2(rp, s);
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


// Compile-time phase exact signed codebook decode (eliminates constant-table indexing & runtime shifts).
template <int Rate, uint Phase>
inline uint nc_bg4_dec4_c(uint edge, uint fine_bits) {
    constexpr uint FB    = nc_bg4_fbits<Rate>();
    constexpr uint DELTA = nc_bg4_delta<Rate>();
    constexpr uint OFF   = (128u - nc_bg4_bias<Rate>()) * 0x01010101u;
    constexpr uint C0    = (Phase == 0u) ? 2256053735u : ((Phase == 1u) ? 2307823053u : ((Phase == 2u) ? 757290639u : 202243275u));
    constexpr uint C1    = (Phase == 0u) ? 3975542247u : ((Phase == 1u) ? 4239313087u : ((Phase == 2u) ? 1619884813u : 2437584051u));
    const uint x  = (edge ^ (edge >> 7u)) ^ NC_BG4_FOLD;
    const uint u0 = x * C0;
    const uint u1 = x * C1 + NC_BG4_ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if (FB == 0u) return (c + OFF) ^ 0x80808080u;
    return (c + DELTA * fine_bits + OFF) ^ 0x80808080u;
}

#ifndef NC_BG4_FAST6
#define NC_BG4_FAST6 0
#endif

// Four lanes cover 256 weights. Use eight when the longer step divides K.
template <int Rate, uint K>
constexpr uint nc_bg4_sub_lanes() {
    return (nc_bg4_ksc<Rate>() == 6u && (K & 511u) != 0u) ? 4u : 8u;
}

struct nc_bg4_block6 {
    uint4 coarse; // preceding word, then 96 bits in stream order
    uint4 fine;
};

template <uint G>
inline uint nc_bg4_edge6(uint4 words) {
    constexpr uint End = (G + 1u) * 6u;
    constexpr uint Wi = (End - 1u) >> 5u;
    constexpr uint R = (0u - End) & 31u;
    const uint hi = R > 18u ? (words[Wi] << (End & 31u)) : 0u;
    return ((words[Wi + 1u] >> R) | hi) & 0x3FFFu;
}

template <int Rate, uint G>
inline uint nc_bg4_dec6(nc_bg4_block6 b) {
    constexpr uint FB = nc_bg4_fbits<Rate>();
    constexpr uint Mask = ((1u << FB) - 1u) * 0x01010101u;
    const uint fine = (b.fine[(G * FB) >> 3u] >> ((G * FB) & 7u)) & Mask;
    return nc_bg4_dec4_c<Rate, G & 3u>(nc_bg4_edge6<G>(b.coarse), fine);
}

template <int Rate, uint K, uint Lanes, typename RowPtr>
inline nc_bg4_block6 nc_bg4_load6(RowPtr row, uint s, uint thr, uint base, thread uint& carry, uint k = K) {
    constexpr uint FB = nc_bg4_fbits<Rate>();
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const bool active = (k % (64u * Lanes) == 0u) || s < k / 64u;
    // Odd blocks start four bytes off an eight-byte boundary.
    const uint w2 = active ? row[3u * s + 2u] : 0u;
    const uint up = simd_shuffle_up(w2, 1u);
    const uint prev = thr == 0u ? carry : up;
    carry = simd_shuffle(w2, base + Lanes - 1u);
    nc_bg4_block6 b = { uint4(0u), uint4(0u) };
    if (active) {
        b.coarse = uint4(prev, row[3u * s], row[3u * s + 1u], w2);
        if (FB == 1u) {
            const uint2 f = nc_bg4_ld_u2(row + SW, s);
            b.fine = uint4(f.x, f.y, 0u, 0u);
        } else if (FB == 2u) {
            b.fine = nc_bg4_ld_u4(row + SW, s);
        }
    }
    return b;
}

// Each QMM thread writes eight groups. Rebase the upper 48 bits and their
// preceding byte so both halves share the same eight compile-time shifts.
template <int Rate, uint K, typename RowPtr>
inline nc_bg4_block6 nc_bg4_half6(RowPtr row, uint prev, uint s, uint hi, uint k = K) {
    constexpr uint FB = nc_bg4_fbits<Rate>();
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint w0 = row[3u * s], w1 = row[3u * s + 1u], w2 = row[3u * s + 2u];
    nc_bg4_block6 b;
    b.coarse = hi ? uint4(w1 >> 16u, (w1 << 16u) | (w2 >> 16u), w2 << 16u, 0u)
                  : uint4(prev, w0, w1, 0u);
    b.fine = uint4(0u);
    if (FB == 1u) {
        b.fine.x = row[SW + 2u * s + hi];
    } else if (FB == 2u) {
        const uint2 f = nc_bg4_ld_u2(row + SW, 2u * s + hi);
        b.fine = uint4(f.x, f.y, 0u, 0u);
    }
    return b;
}

struct nc_bg4_acc6 {
    float2 a, b, c, d;
};

template <uint Lanes>
inline float nc_bg4_sum6(float x) {
    if (Lanes == 32u) return simd_sum(x);
    if (Lanes == 8u) x += simd_shuffle_down(x, 4u);
    x += simd_shuffle_down(x, 2u);
    return x + simd_shuffle_down(x, 1u);
}

template <uint Lanes>
inline float2 nc_bg4_finish6(float2 v, float2 scale) {
    return float2(nc_bg4_sum6<Lanes>(v.x), nc_bg4_sum6<Lanes>(v.y)) * scale;
}

template <int Rate, uint K, uint N, uint M, uint Lanes, bool Pair,
          typename StreamPtr, typename ScalePtr, typename XPtr>
inline nc_bg4_acc6 nc_bg4_dot6(StreamPtr stream, ScalePtr srow, nc_bg4_expert expert, uint n,
                               uint thr, uint base, XPtr x0, XPtr x1, XPtr x2, XPtr x3) {
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row = mat.scales + n;
    const auto r0 = stream + mat.words + size_t(n) * RW;
    uint carry0 = 0u, carry1 = 0u;
    nc_bg4_acc6 out = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    #pragma clang loop unroll(disable)
    for (uint step = 0u; step < k / 64u; step += Lanes) {
        const uint s = step + thr;
        const nc_bg4_block6 a = nc_bg4_load6<Rate, K, Lanes>(r0, s, thr, base, carry0, k);
        nc_bg4_block6 b = a;
        if (Pair) b = nc_bg4_load6<Rate, K, Lanes>(r0 + RW, s, thr, base, carry1, k);
        if (k % (64u * Lanes) != 0u && s >= k / 64u) continue;
        // Consume each decoded pair immediately, sharing it across up to four tokens.
        #define NC_BG4_MAC6(X, A) { \
            const float4 v = nc_bg4_ld4(X + off); \
            A.x += dot(z0, v); \
            if (Pair) A.y += dot(z1, v); \
        }
        #define NC_BG4_GROUP6(G) { \
            const uint off = 64u * s + 4u * G; \
            const float4 z0 = float4(as_type<char4>(nc_bg4_dec6<Rate, G>(a))); \
            const float4 z1 = float4(as_type<char4>(nc_bg4_dec6<Rate, G>(b))); \
            NC_BG4_MAC6(x0, out.a) \
            if (M >= 2u) NC_BG4_MAC6(x1, out.b) \
            if (M >= 3u) NC_BG4_MAC6(x2, out.c) \
            if (M >= 4u) NC_BG4_MAC6(x3, out.d) \
        }
        NC_BG4_GROUP6(0u)  NC_BG4_GROUP6(1u)  NC_BG4_GROUP6(2u)  NC_BG4_GROUP6(3u)
        NC_BG4_GROUP6(4u)  NC_BG4_GROUP6(5u)  NC_BG4_GROUP6(6u)  NC_BG4_GROUP6(7u)
        NC_BG4_GROUP6(8u)  NC_BG4_GROUP6(9u)  NC_BG4_GROUP6(10u) NC_BG4_GROUP6(11u)
        NC_BG4_GROUP6(12u) NC_BG4_GROUP6(13u) NC_BG4_GROUP6(14u) NC_BG4_GROUP6(15u)
        #undef NC_BG4_GROUP6
        #undef NC_BG4_MAC6
    }
    const float2 scale = float2(float(srow[row]), Pair ? float(srow[row + 1u]) : 0.0f) * nc_bg4_unit<Rate>();
    out.a = nc_bg4_finish6<Lanes>(out.a, scale);
    if (M >= 2u) out.b = nc_bg4_finish6<Lanes>(out.b, scale);
    if (M >= 3u) out.c = nc_bg4_finish6<Lanes>(out.c, scale);
    if (M >= 4u) out.d = nc_bg4_finish6<Lanes>(out.d, scale);
    return out;
}

// Decode 32 contiguous weights (1 row per thread, 2 threads per row: hi_half in {0, 1}) for KSC=4
// sub-block s into 8 contiguous half4 slots using compile-time phase constants.
template <int Rate, uint K, typename RowPtr, typename Half4DstPtr>
inline void nc_bg4_decode_half32_sub(RowPtr rp, thread uint& prev_w, uint s, uint hi_half, Half4DstPtr dst, uint k = K) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u) {
        const nc_bg4_block6 b = nc_bg4_half6<Rate, K>(rp, prev_w, s, hi_half, k);
        prev_w = rp[3u * s + 2u];
        #define NC_BG4_HALF6(G) dst[G] = half4(as_type<char4>(nc_bg4_dec6<Rate, G>(b)));
        NC_BG4_HALF6(0u) NC_BG4_HALF6(1u) NC_BG4_HALF6(2u) NC_BG4_HALF6(3u)
        NC_BG4_HALF6(4u) NC_BG4_HALF6(5u) NC_BG4_HALF6(6u) NC_BG4_HALF6(7u)
        #undef NC_BG4_HALF6
        return;
    }
    constexpr uint FB = nc_bg4_fbits<Rate>();
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint2 cw = nc_bg4_ld_u2(rp, s);
    const uint cur_w = hi_half ? cw.y : cw.x;
    const uint prv_w = hi_half ? cw.x : prev_w;
    prev_w = cw.y;
    uint fwa = 0u, fwb = 0u;
    if (FB == 1u) {
        const uint2 f2 = nc_bg4_ld_u2(rp + SW, s);
        fwa = hi_half ? f2.y : f2.x;
    } else if (FB == 2u) {
        const uint4 f4 = nc_bg4_ld_u4(rp + SW, s);
        fwa = hi_half ? f4.z : f4.x;
        fwb = hi_half ? f4.w : f4.y;
    }
    const uint q0 = nc_bg4_dec4_c<Rate, 0u>(((cur_w >> 28u) | (prv_w <<  4u)) & 0xFFFu, (FB == 1u) ? ( fwa         & 0x01010101u) : ( fwa         & 0x03030303u));
    const uint q1 = nc_bg4_dec4_c<Rate, 1u>(((cur_w >> 24u) | (prv_w <<  8u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 1u)  & 0x01010101u) : ((fwa >> 2u)  & 0x03030303u));
    const uint q2 = nc_bg4_dec4_c<Rate, 2u>(((cur_w >> 20u) | (prv_w << 12u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 2u)  & 0x01010101u) : ((fwa >> 4u)  & 0x03030303u));
    const uint q3 = nc_bg4_dec4_c<Rate, 3u>(((cur_w >> 16u) | (prv_w << 16u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 3u)  & 0x01010101u) : ((fwa >> 6u)  & 0x03030303u));
    const uint q4 = nc_bg4_dec4_c<Rate, 0u>( (cur_w >> 12u)                   & 0xFFFu, (FB == 1u) ? ((fwa >> 4u)  & 0x01010101u) : ( fwb         & 0x03030303u));
    const uint q5 = nc_bg4_dec4_c<Rate, 1u>( (cur_w >>  8u)                   & 0xFFFu, (FB == 1u) ? ((fwa >> 5u)  & 0x01010101u) : ((fwb >> 2u)  & 0x03030303u));
    const uint q6 = nc_bg4_dec4_c<Rate, 2u>( (cur_w >>  4u)                   & 0xFFFu, (FB == 1u) ? ((fwa >> 6u)  & 0x01010101u) : ((fwb >> 4u)  & 0x03030303u));
    const uint q7 = nc_bg4_dec4_c<Rate, 3u>(  cur_w                           & 0xFFFu, (FB == 1u) ? ((fwa >> 7u)  & 0x01010101u) : ((fwb >> 6u)  & 0x03030303u));
    dst[0] = half4(as_type<char4>(q0));
    dst[1] = half4(as_type<char4>(q1));
    dst[2] = half4(as_type<char4>(q2));
    dst[3] = half4(as_type<char4>(q3));
    dst[4] = half4(as_type<char4>(q4));
    dst[5] = half4(as_type<char4>(q5));
    dst[6] = half4(as_type<char4>(q6));
    dst[7] = half4(as_type<char4>(q7));
}

template <int Rate, typename XPtr>
inline float2 nc_bg4_wpl_word8_r2(uint cw0, uint prev0, uint fw0a, uint fw0b,
                                   uint cw1, uint prev1, uint fw1a, uint fw1b,
                                   XPtr x_ptr) {
    constexpr uint FB = nc_bg4_fbits<Rate>();
    float a0 = 0.0f, a1 = 0.0f;
    #define NC_WPL_G2(IDX, PH, E0, E1, F0, F1) {         const float4 xf = nc_bg4_ld4(x_ptr + (IDX) * 4u);         a0 += dot(float4(as_type<char4>(nc_bg4_dec4_c<Rate, PH>(E0, F0))), xf);         a1 += dot(float4(as_type<char4>(nc_bg4_dec4_c<Rate, PH>(E1, F1))), xf);     }
    NC_WPL_G2(0, 0u, ((cw0>>28u)|(prev0<<4u))&0xFFFu, ((cw1>>28u)|(prev1<<4u))&0xFFFu, (FB==1u)?(fw0a&0x01010101u):(fw0a&0x03030303u), (FB==1u)?(fw1a&0x01010101u):(fw1a&0x03030303u))
    NC_WPL_G2(1, 1u, ((cw0>>24u)|(prev0<<8u))&0xFFFu, ((cw1>>24u)|(prev1<<8u))&0xFFFu, (FB==1u)?((fw0a>>1u)&0x01010101u):((fw0a>>2u)&0x03030303u), (FB==1u)?((fw1a>>1u)&0x01010101u):((fw1a>>2u)&0x03030303u))
    NC_WPL_G2(2, 2u, (cw0>>20u)&0xFFFu, (cw1>>20u)&0xFFFu, (FB==1u)?((fw0a>>2u)&0x01010101u):((fw0a>>4u)&0x03030303u), (FB==1u)?((fw1a>>2u)&0x01010101u):((fw1a>>4u)&0x03030303u))
    NC_WPL_G2(3, 3u, (cw0>>16u)&0xFFFu, (cw1>>16u)&0xFFFu, (FB==1u)?((fw0a>>3u)&0x01010101u):((fw0a>>6u)&0x03030303u), (FB==1u)?((fw1a>>3u)&0x01010101u):((fw1a>>6u)&0x03030303u))
    NC_WPL_G2(4, 0u, (cw0>>12u)&0xFFFu, (cw1>>12u)&0xFFFu, (FB==1u)?((fw0a>>4u)&0x01010101u):(fw0b&0x03030303u), (FB==1u)?((fw1a>>4u)&0x01010101u):(fw1b&0x03030303u))
    NC_WPL_G2(5, 1u, (cw0>>8u)&0xFFFu, (cw1>>8u)&0xFFFu, (FB==1u)?((fw0a>>5u)&0x01010101u):((fw0b>>2u)&0x03030303u), (FB==1u)?((fw1a>>5u)&0x01010101u):((fw1b>>2u)&0x03030303u))
    NC_WPL_G2(6, 2u, (cw0>>4u)&0xFFFu, (cw1>>4u)&0xFFFu, (FB==1u)?((fw0a>>6u)&0x01010101u):((fw0b>>4u)&0x03030303u), (FB==1u)?((fw1a>>6u)&0x01010101u):((fw1b>>4u)&0x03030303u))
    NC_WPL_G2(7, 3u, cw0&0xFFFu, cw1&0xFFFu, (FB==1u)?((fw0a>>7u)&0x01010101u):((fw0b>>6u)&0x03030303u), (FB==1u)?((fw1a>>7u)&0x01010101u):((fw1b>>6u)&0x03030303u))
    #undef NC_WPL_G2
    return float2(a0, a1);
}

template <int Rate, uint M, typename XPtr>
inline void nc_bg4_wpl_word8_m(uint cw0, uint prev0, uint fw0a, uint fw0b,
                                uint cw1, uint prev1, uint fw1a, uint fw1b,
                                XPtr xv0, XPtr xv1,
                                XPtr xv2, XPtr xv3,
                                thread float& a00, thread float& a01,
                                thread float& a10, thread float& a11,
                                thread float& a20, thread float& a21,
                                thread float& a30, thread float& a31) {
    constexpr uint FB = nc_bg4_fbits<Rate>();
    #define NC_WPL_GM(IDX, PH, E0, E1, F0, F1) {         const float4 z0 = float4(as_type<char4>(nc_bg4_dec4_c<Rate, PH>(E0, F0)));         const float4 z1 = float4(as_type<char4>(nc_bg4_dec4_c<Rate, PH>(E1, F1)));         const float4 vx0 = nc_bg4_ld4(xv0 + (IDX) * 4u);         const float4 vx1 = nc_bg4_ld4(xv1 + (IDX) * 4u);         a00 += dot(z0, vx0); a01 += dot(z1, vx0);         a10 += dot(z0, vx1); a11 += dot(z1, vx1);         if (M >= 3u) { const float4 vx2 = nc_bg4_ld4(xv2 + (IDX) * 4u); a20 += dot(z0, vx2); a21 += dot(z1, vx2); }         if (M >= 4u) { const float4 vx3 = nc_bg4_ld4(xv3 + (IDX) * 4u); a30 += dot(z0, vx3); a31 += dot(z1, vx3); }     }
    NC_WPL_GM(0, 0u, ((cw0>>28u)|(prev0<<4u))&0xFFFu, ((cw1>>28u)|(prev1<<4u))&0xFFFu, (FB==1u)?(fw0a&0x01010101u):(fw0a&0x03030303u), (FB==1u)?(fw1a&0x01010101u):(fw1a&0x03030303u))
    NC_WPL_GM(1, 1u, ((cw0>>24u)|(prev0<<8u))&0xFFFu, ((cw1>>24u)|(prev1<<8u))&0xFFFu, (FB==1u)?((fw0a>>1u)&0x01010101u):((fw0a>>2u)&0x03030303u), (FB==1u)?((fw1a>>1u)&0x01010101u):((fw1a>>2u)&0x03030303u))
    NC_WPL_GM(2, 2u, (cw0>>20u)&0xFFFu, (cw1>>20u)&0xFFFu, (FB==1u)?((fw0a>>2u)&0x01010101u):((fw0a>>4u)&0x03030303u), (FB==1u)?((fw1a>>2u)&0x01010101u):((fw1a>>4u)&0x03030303u))
    NC_WPL_GM(3, 3u, (cw0>>16u)&0xFFFu, (cw1>>16u)&0xFFFu, (FB==1u)?((fw0a>>3u)&0x01010101u):((fw0a>>6u)&0x03030303u), (FB==1u)?((fw1a>>3u)&0x01010101u):((fw1a>>6u)&0x03030303u))
    NC_WPL_GM(4, 0u, (cw0>>12u)&0xFFFu, (cw1>>12u)&0xFFFu, (FB==1u)?((fw0a>>4u)&0x01010101u):(fw0b&0x03030303u), (FB==1u)?((fw1a>>4u)&0x01010101u):(fw1b&0x03030303u))
    NC_WPL_GM(5, 1u, (cw0>>8u)&0xFFFu, (cw1>>8u)&0xFFFu, (FB==1u)?((fw0a>>5u)&0x01010101u):((fw0b>>2u)&0x03030303u), (FB==1u)?((fw1a>>5u)&0x01010101u):((fw1b>>2u)&0x03030303u))
    NC_WPL_GM(6, 2u, (cw0>>4u)&0xFFFu, (cw1>>4u)&0xFFFu, (FB==1u)?((fw0a>>6u)&0x01010101u):((fw0b>>4u)&0x03030303u), (FB==1u)?((fw1a>>6u)&0x01010101u):((fw1b>>4u)&0x03030303u))
    NC_WPL_GM(7, 3u, cw0&0xFFFu, cw1&0xFFFu, (FB==1u)?((fw0a>>7u)&0x01010101u):((fw0b>>6u)&0x03030303u), (FB==1u)?((fw1a>>7u)&0x01010101u):((fw1b>>6u)&0x03030303u))
    #undef NC_WPL_GM
}

// Subgroup width is nc_bg4_sub_lanes<Rate, K>() for both single and shared experts.
template <int Rate, uint K, uint N, typename T, typename StreamPtr, typename ScalePtr, typename XPtr>
inline float2 nc_bg4_dot2_wpl_sub(StreamPtr stream, ScalePtr srow, nc_bg4_expert expert, uint n,
                                  uint thrN, uint lane_base, XPtr x_row) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u && (K & 255u) == 0u) {
        return nc_bg4_dot6<Rate, K, N, 1u, nc_bg4_sub_lanes<Rate, K>(), true>(
            stream, srow, expert, n, thrN, lane_base, x_row, x_row, x_row, x_row).a;
    }
    constexpr uint FB = nc_bg4_fbits<Rate>();
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row0 = mat.scales + n;
    const auto r0 = stream + mat.words + size_t(n) * RW;
    const auto f0 = r0 + SW;
    const auto r1 = r0 + RW;
    const auto f1 = r1 + SW;
    float a0 = 0.0f, a1 = 0.0f;
    uint carry0 = 0u, carry1 = 0u;
    for (uint s = 0u; s < SW; s += 8u) {
        const uint wi = s + thrN;
        const uint cw0 = r0[wi];
        const uint cw1 = r1[wi];
        const uint sh0 = simd_shuffle_up(cw0, 1u);
        const uint sh1 = simd_shuffle_up(cw1, 1u);
        const uint prev0 = (thrN == 0u) ? carry0 : sh0;
        const uint prev1 = (thrN == 0u) ? carry1 : sh1;
        carry0 = simd_shuffle(cw0, lane_base + 7u);
        carry1 = simd_shuffle(cw1, lane_base + 7u);
        uint fw0a = 0u, fw0b = 0u, fw1a = 0u, fw1b = 0u;
        if (FB == 1u) {
            fw0a = f0[wi]; fw1a = f1[wi];
        } else if (FB == 2u) {
            const uint2 f20 = nc_bg4_ld_u2(f0, wi);
            const uint2 f21 = nc_bg4_ld_u2(f1, wi);
            fw0a = f20.x; fw0b = f20.y;
            fw1a = f21.x; fw1b = f21.y;
        }
        const float2 d = nc_bg4_wpl_word8_r2<Rate>(cw0, prev0, fw0a, fw0b, cw1, prev1, fw1a, fw1b, x_row + wi * 32u);
        a0 += d.x; a1 += d.y;
    }
    a0 += simd_shuffle_down(a0, 4u); a0 += simd_shuffle_down(a0, 2u); a0 += simd_shuffle_down(a0, 1u);
    a1 += simd_shuffle_down(a1, 4u); a1 += simd_shuffle_down(a1, 2u); a1 += simd_shuffle_down(a1, 1u);
    return float2(
        a0 * (float(srow[row0]) * nc_bg4_unit<Rate>()),
        a1 * (float(srow[row0 + 1u]) * nc_bg4_unit<Rate>()));
}

template <int Rate, uint K, uint N, uint M, typename T, typename StreamPtr, typename ScalePtr, typename XPtr>
inline void nc_bg4_dot2_m_wpl_sub(StreamPtr stream, ScalePtr srow, nc_bg4_expert expert, uint n0,
                                  uint thrN, uint lane_base,
                                  XPtr x_base0, XPtr x_base1,
                                  XPtr x_base2, XPtr x_base3,
                                  thread float& o00, thread float& o01,
                                  thread float& o10, thread float& o11,
                                  thread float& o20, thread float& o21,
                                  thread float& o30, thread float& o31) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u && (K & 255u) == 0u) {
        const nc_bg4_acc6 v = nc_bg4_dot6<Rate, K, N, M, nc_bg4_sub_lanes<Rate, K>(), true>(
            stream, srow, expert, n0, thrN, lane_base, x_base0, x_base1, x_base2, x_base3);
        o00 = v.a.x; o01 = v.a.y; o10 = v.b.x; o11 = v.b.y;
        o20 = v.c.x; o21 = v.c.y; o30 = v.d.x; o31 = v.d.y;
        return;
    }
    constexpr uint FB = nc_bg4_fbits<Rate>();
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row0 = mat.scales + n0;
    const auto r0 = stream + mat.words + size_t(n0) * RW;
    const auto f0 = r0 + SW;
    const auto r1 = r0 + RW;
    const auto f1 = r1 + SW;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
    uint carry0 = 0u, carry1 = 0u;
    for (uint s = 0u; s < SW; s += 8u) {
        const uint wi = s + thrN;
        const uint cw0 = r0[wi];
        const uint cw1 = r1[wi];
        const uint sh0 = simd_shuffle_up(cw0, 1u);
        const uint sh1 = simd_shuffle_up(cw1, 1u);
        const uint prev0 = (thrN == 0u) ? carry0 : sh0;
        const uint prev1 = (thrN == 0u) ? carry1 : sh1;
        carry0 = simd_shuffle(cw0, lane_base + 7u);
        carry1 = simd_shuffle(cw1, lane_base + 7u);
        uint fw0a = 0u, fw0b = 0u, fw1a = 0u, fw1b = 0u;
        if (FB == 1u) {
            fw0a = f0[wi]; fw1a = f1[wi];
        } else if (FB == 2u) {
            const uint2 f20 = nc_bg4_ld_u2(f0, wi);
            const uint2 f21 = nc_bg4_ld_u2(f1, wi);
            fw0a = f20.x; fw0b = f20.y;
            fw1a = f21.x; fw1b = f21.y;
        }
        const uint off = wi * 32u;
        nc_bg4_wpl_word8_m<Rate, M>(cw0, prev0, fw0a, fw0b, cw1, prev1, fw1a, fw1b,
            x_base0 + off, x_base1 + off, x_base2 + off, x_base3 + off, a00, a01, a10, a11, a20, a21, a30, a31);
    }
    const float sc0 = float(srow[row0]) * nc_bg4_unit<Rate>();
    const float sc1 = float(srow[row0 + 1u]) * nc_bg4_unit<Rate>();
    #define NC_RED8(V) { V += simd_shuffle_down(V, 4u); V += simd_shuffle_down(V, 2u); V += simd_shuffle_down(V, 1u); }
    NC_RED8(a00); NC_RED8(a01); NC_RED8(a10); NC_RED8(a11);
    o00 = a00 * sc0; o01 = a01 * sc1; o10 = a10 * sc0; o11 = a11 * sc1;
    if (M >= 3u) { NC_RED8(a20); NC_RED8(a21); o20 = a20 * sc0; o21 = a21 * sc1; }
    if (M >= 4u) { NC_RED8(a30); NC_RED8(a31); o30 = a30 * sc0; o31 = a31 * sc1; }
    #undef NC_RED8
}

template <int Rate, uint K, uint N, typename T, typename StreamPtr, typename ScalePtr>
inline float nc_bg4_dot1(StreamPtr stream, ScalePtr srow,
                         nc_bg4_expert expert, uint n, uint lane, const device T* x_row) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u && (K & 255u) == 0u) {
        return nc_bg4_dot6<Rate, K, N, 1u, 32u, false>(
            stream, srow, expert, n, lane, 0u, x_row, x_row, x_row, x_row).a.x;
    }
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row = mat.scales + n;
    const auto r0 = stream + mat.words + size_t(n) * RW;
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
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cw = r0[g * 4u + wi_l];
                const uint sh_prev = simd_shuffle(cw, prev_lane);
                const uint p0 = hi_lanes ? sh_prev : prev_carry;
                prev_carry = simd_shuffle(cw, 24u);
                const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
                const uint q0 = nc_bg4_decode_hot<Rate>(cw, p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
                acc += dot(float4(as_type<char4>(q0)), float4(xv[g * 32u]));
            }
        } else {
            // KSC == 6 (rates 15/25/35): 6 coarse words/group held by lanes 0..4, 5..9, 10..15, 16..20, 21..25, 26..31.
            const uint prev_lane = (wi_l == 1u) ? 0u : ((wi_l == 2u) ? 5u : ((wi_l == 3u) ? 10u : ((wi_l == 4u) ? 16u : 21u)));
            const bool hi_lanes = (wi_l != 0u);
            uint prev_carry = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cw = r0[g * 6u + wi_l];
                const uint sh_prev = simd_shuffle(cw, prev_lane);
                const uint p0 = hi_lanes ? sh_prev : prev_carry;
                prev_carry = simd_shuffle(cw, 31u);
                const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
                const uint q0 = nc_bg4_decode_hot<Rate>(cw, p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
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
template <int Rate, uint K, uint N, typename T, bool UseWpl4 = true, typename StreamPtr, typename ScalePtr>
inline float2 nc_bg4_dot2(StreamPtr stream, ScalePtr srow,
                          nc_bg4_expert expert, uint n, uint lane, const device T* x_row) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u && (K & 255u) == 0u) {
        return nc_bg4_dot6<Rate, K, N, 1u, 32u, true>(
            stream, srow, expert, n, lane, 0u, x_row, x_row, x_row, x_row).a;
    }
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row0 = mat.scales + n;
    const auto r0 = stream + mat.words + size_t(n) * RW;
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
        if (UseWpl4 && KSC == 4u && (k & 1023u) == 0u) {
            uint carry0 = 0u, carry1 = 0u;
            for (uint s = 0u; s < SW; s += 32u) {
                const uint wi = s + lane;
                const uint cw0 = r0[wi];
                const uint cw1 = r1[wi];
                const uint sh0 = simd_shuffle_up(cw0, 1u);
                const uint sh1 = simd_shuffle_up(cw1, 1u);
                const uint p0 = (lane == 0u) ? carry0 : sh0;
                const uint p1 = (lane == 0u) ? carry1 : sh1;
                carry0 = simd_shuffle(cw0, 31u);
                carry1 = simd_shuffle(cw1, 31u);
                uint fw0a = 0u, fw0b = 0u, fw1a = 0u, fw1b = 0u;
                if (FB == 1u) {
                    fw0a = f0[wi]; fw1a = f1[wi];
                } else if (FB == 2u) {
                    const uint2 f20 = nc_bg4_ld_u2(f0, wi);
                    const uint2 f21 = nc_bg4_ld_u2(f1, wi);
                    fw0a = f20.x; fw0b = f20.y;
                    fw1a = f21.x; fw1b = f21.y;
                }
                const float2 d = nc_bg4_wpl_word8_r2<Rate>(cw0, p0, fw0a, fw0b, cw1, p1, fw1a, fw1b, x_row + wi * 32u);
                acc0 += d.x; acc1 += d.y;
            }
        } else if (KSC == 4u) {
            const uint prev_lane = (lane - 8u) & 31u;
            const bool hi_lanes = (lane >= 8u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cidx = g * 4u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const float4 x_val = float4(xv[g * 32u]);
                const uint sh0 = simd_shuffle(cw0, prev_lane);
                const uint sh1 = simd_shuffle(cw1, prev_lane);
                const uint p0 = hi_lanes ? sh0 : carry0;
                const uint p1 = hi_lanes ? sh1 : carry1;
                carry0 = simd_shuffle(cw0, 24u);
                carry1 = simd_shuffle(cw1, 24u);
                const uint q0 = nc_bg4_decode_hot<Rate>(cw0, p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l);
                const uint q1 = nc_bg4_decode_hot<Rate>(cw1, p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l);
                acc0 += dot(float4(as_type<char4>(q0)), x_val);
                acc1 += dot(float4(as_type<char4>(q1)), x_val);
            }
        } else {
            const uint prev_lane = (wi_l == 1u) ? 0u : ((wi_l == 2u) ? 5u : ((wi_l == 3u) ? 10u : ((wi_l == 4u) ? 16u : 21u)));
            const bool hi_lanes = (wi_l != 0u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cidx = g * 6u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const float4 x_val = float4(xv[g * 32u]);
                const uint sh0 = simd_shuffle(cw0, prev_lane);
                const uint sh1 = simd_shuffle(cw1, prev_lane);
                const uint p0 = hi_lanes ? sh0 : carry0;
                const uint p1 = hi_lanes ? sh1 : carry1;
                carry0 = simd_shuffle(cw0, 31u);
                carry1 = simd_shuffle(cw1, 31u);
                const uint q0 = nc_bg4_decode_hot<Rate>(cw0, p0, rshift_l, lshift_l, need_prev, fw0, fshift_l, c0_l, c1_l);
                const uint q1 = nc_bg4_decode_hot<Rate>(cw1, p1, rshift_l, lshift_l, need_prev, fw1, fshift_l, c0_l, c1_l);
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
                          nc_bg4_expert expert, uint n0, uint lane,
                          const device T* x_base0,
                          const device T* x_base1,
                          const device T* x_base2,
                          const device T* x_base3,
                          thread float& o00, thread float& o01,
                          thread float& o10, thread float& o11,
                          thread float& o20, thread float& o21,
                          thread float& o30, thread float& o31) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u && (K & 255u) == 0u) {
        const nc_bg4_acc6 v = nc_bg4_dot6<Rate, K, N, M, 32u, true>(
            stream, srow, expert, n0, lane, 0u, x_base0, x_base1, x_base2, x_base3);
        o00 = v.a.x; o01 = v.a.y; o10 = v.b.x; o11 = v.b.y;
        o20 = v.c.x; o21 = v.c.y; o30 = v.d.x; o31 = v.d.y;
        return;
    }
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    const nc_bg4_matrix mat = nc_bg4_matrix_for<Rate, K, N>(expert);
    const uint k = mat.k;
    const uint SW = nc_bg4_sw_words<Rate>(k);
    const uint RW = nc_bg4_rw_words<Rate>(k);
    const size_t row0 = mat.scales + n0;
    const auto r0 = stream + mat.words + size_t(n0) * RW;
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
        if (KSC == 4u && (k & 1023u) == 0u) {
            uint carry0 = 0u, carry1 = 0u;
            for (uint s = 0u; s < SW; s += 32u) {
                const uint wi = s + lane;
                const uint cw0 = r0[wi];
                const uint cw1 = r1[wi];
                const uint sh0 = simd_shuffle_up(cw0, 1u);
                const uint sh1 = simd_shuffle_up(cw1, 1u);
                const uint p0 = (lane == 0u) ? carry0 : sh0;
                const uint p1 = (lane == 0u) ? carry1 : sh1;
                carry0 = simd_shuffle(cw0, 31u);
                carry1 = simd_shuffle(cw1, 31u);
                uint fw0a = 0u, fw0b = 0u, fw1a = 0u, fw1b = 0u;
                if (FB == 1u) {
                    fw0a = f0[wi]; fw1a = f1[wi];
                } else if (FB == 2u) {
                    const uint2 f20 = nc_bg4_ld_u2(f0, wi);
                    const uint2 f21 = nc_bg4_ld_u2(f1, wi);
                    fw0a = f20.x; fw0b = f20.y;
                    fw1a = f21.x; fw1b = f21.y;
                }
                const uint off = wi * 32u;
                nc_bg4_wpl_word8_m<Rate, M>(cw0, p0, fw0a, fw0b, cw1, p1, fw1a, fw1b,
                    x_base0 + off, x_base1 + off, x_base2 + off, x_base3 + off, a00, a01, a10, a11, a20, a21, a30, a31);
            }
        } else if (KSC == 4u) {
            const uint prev_lane = (lane - 8u) & 31u;
            const bool hi_lanes = (lane >= 8u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cidx = g * 4u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const uint sh0 = simd_shuffle(cw0, prev_lane);
                const uint sh1 = simd_shuffle(cw1, prev_lane);
                const uint p0 = hi_lanes ? sh0 : carry0;
                const uint p1 = hi_lanes ? sh1 : carry1;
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
            const uint prev_lane = (wi_l == 1u) ? 0u : ((wi_l == 2u) ? 5u : ((wi_l == 3u) ? 10u : ((wi_l == 4u) ? 16u : 21u)));
            const bool hi_lanes = (wi_l != 0u);
            uint carry0 = 0u, carry1 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < k / 128u; ++g) {
                const uint cidx = g * 6u + wi_l;
                const uint fidx = g * (4u * FB) + fword_l;
                const uint cw0 = r0[cidx];
                const uint cw1 = r1[cidx];
                const uint fw0 = (FB == 0u) ? 0u : f0[fidx];
                const uint fw1 = (FB == 0u) ? 0u : f1[fidx];
                const uint sh0 = simd_shuffle(cw0, prev_lane);
                const uint sh1 = simd_shuffle(cw1, prev_lane);
                const uint p0 = hi_lanes ? sh0 : carry0;
                const uint p1 = hi_lanes ? sh1 : carry1;
                carry0 = simd_shuffle(cw0, 31u);
                carry1 = simd_shuffle(cw1, 31u);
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
    if (vq <= 0.0f) return 0.0f;
    const float z = vq * inv_clamp;
    const float th = (z > 20.0f) ? 1.0f : metal::precise::tanh(z);
    const float c = float(T(clamp_scale * th));
    const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
    return float(T(r * r)) * sgn;
}
