// Bot.dev BG4v3 Trellis Quantization Inference Kernels for DeepSeek-V4.1
// New BG4v3 codebook & format: PCG64(20261216) odd multipliers, 256-state MSB-first
// shift-register state machine, 5/3-bit byte-split algebraic unpack, single contiguous
// [coarse | lane-strided fine] row layout, and 2-tier cold bank dispatch.
// Built on earlier Bot.dev mlx-serve deepseek_v41 runtime kernel scaffolding (h256,
// route/groups, fused shared MXFP8 + HC epilogue, MPP cooperative-tensor tile loop).
// Prior-art note: draws conceptually on QTIP trellis quantization and
// coarse-plus-refinement trellises (e.g. Morrowmake FITQ Q3).
//
// MLX fast.metal_kernel source bundle split by section markers.
// RATE in {15, 20, 25, 30, 35}. All strides are elements. K % 128 == 0.
// @section common
#include <metal_stdlib>
using namespace metal;
namespace bg4v3 {
constant uint C0[4] = {2256053735u, 2307823053u,  757290639u,  202243275u};
constant uint C1[4] = {3975542247u, 4239313087u, 1619884813u, 2437584051u};
constant uint ADD1  = 0x5B93A71Du;
constant uint FOLD  = 0x2A55u;

template <int Rate> constexpr uint ksc() {
    return (Rate == 15 || Rate == 25 || Rate == 35) ? 6u : 4u;
}
template <int Rate> constexpr uint fbits() {
    return (Rate == 15) ? 0u : ((Rate >= 30) ? 2u : 1u);
}
template <int Rate> constexpr uint delta() {
    return (Rate == 15) ? 0u : ((Rate == 20) ? 32u : ((Rate == 25) ? 24u : ((Rate == 30) ? 18u : 12u)));
}
template <int Rate> constexpr uint bias() {
    return (118u + ((1u << fbits<Rate>()) - 1u) * delta<Rate>()) >> 1u;
}
template <int Rate> constexpr float unit() {
    return (Rate == 15) ? 0.054f : ((Rate == 20 || Rate == 30) ? 0.042f : 0.048f);
}
template <int Rate> constexpr uint sw_words(uint K) { return (K >> 7u) * ksc<Rate>(); }
template <int Rate> constexpr uint pw_words(uint K) { return (K >> 5u) * fbits<Rate>(); }
template <int Rate> constexpr uint rw_words(uint K) { return sw_words<Rate>(K) + pw_words<Rate>(K); }
template <typename Dst> inline void store_f32(device Dst* dst, size_t idx, float v) { dst[idx] = Dst(v); }
inline int8_t fp4_nib_to_i8(uint nib, uint d) {
    const int mag = int((0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu);
    const int v = (mag << 3) >> d;
    return int8_t((nib & 8u) ? -v : v);
}
inline uint2 fp4_u32_to_i8x8(uint w, uint d) {
    const char4 c0 = char4(fp4_nib_to_i8(w & 0xFu, d), fp4_nib_to_i8((w >> 4u) & 0xFu, d),
                           fp4_nib_to_i8((w >> 8u) & 0xFu, d), fp4_nib_to_i8((w >> 12u) & 0xFu, d));
    const char4 c1 = char4(fp4_nib_to_i8((w >> 16u) & 0xFu, d), fp4_nib_to_i8((w >> 20u) & 0xFu, d),
                           fp4_nib_to_i8((w >> 24u) & 0xFu, d), fp4_nib_to_i8((w >> 28u) & 0xFu, d));
    return uint2(as_type<uint>(c0), as_type<uint>(c1));
}
inline float4 e4m3x4_to_f4(uint w) {
    const uint nan_m = ((w & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
    w &= ~(nan_m - (nan_m >> 7u));
    const uint lo = ((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u);
    const uint hi = ((w >> 1) & 0x3F803F80u) | (w & 0x80008000u);
    const half2 a = as_type<half2>(lo), c = as_type<half2>(hi);
    return float4(a.x, c.x, a.y, c.y);
}
inline float rht256_sign(uint idx) {
    uint h = (idx + 1u) * 0x9E3779B1u;
    h ^= h >> 15u;
    h *= 0x85EBCA77u;
    h ^= h >> 13u;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Decode 4 exact signed int8 weights (packed as char4 in uint) at group g.
// Single contiguous row buffer: [sw coarse words | pw lane-strided fine words].
template <int Rate, typename RowPtr>
inline uint decode_i8_at(RowPtr row, uint sw_w, uint g) {
    constexpr uint KSC   = ksc<Rate>();
    constexpr uint FB    = fbits<Rate>();
    constexpr uint W     = 8u + KSC;
    constexpr uint EMASK = (1u << W) - 1u;
    constexpr uint DELTA = delta<Rate>();
    constexpr uint OFF   = (128u - bias<Rate>()) * 0x01010101u;
    const uint end    = (g + 1u) * KSC;
    const uint wi     = (end - 1u) >> 5u;
    const uint rshift = (0u - end) & 31u;
    const uint prev   = (rshift > 32u - W && wi != 0u) ? row[wi - 1u] : 0u;
    uint w = row[wi] >> rshift;
    if (rshift > 32u - W) w |= prev << (32u - rshift);
    const uint edge = w & EMASK;
    const uint x  = (edge ^ (edge >> 7u)) ^ FOLD;
    const uint u0 = x * C0[g & 3u];
    const uint u1 = x * C1[g & 3u] + ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if constexpr (FB == 0u) {
        return (c + OFF) ^ 0x80808080u;
    } else if constexpr (FB == 1u) {
        const uint f = (row[sw_w + (g >> 3u)] >> (g & 7u)) & 0x01010101u;
        return (c + DELTA * f + OFF) ^ 0x80808080u;
    } else {
        const uint f = (row[sw_w + (g >> 2u)] >> ((g & 3u) << 1u)) & 0x03030303u;
        return (c + DELTA * f + OFF) ^ 0x80808080u;
    }
}

// Loop-invariant hoisted decode for SIMD matvec (exact signed char4 packed in uint).
template <int Rate>
inline uint decode_i8_hot(uint word, uint prev, uint rshift, uint lshift, bool need_prev,
                          uint fine_word, uint fine_shift, uint c0, uint c1) {
    constexpr uint KSC   = ksc<Rate>();
    constexpr uint FB    = fbits<Rate>();
    constexpr uint W     = 8u + KSC;
    constexpr uint EMASK = (1u << W) - 1u;
    constexpr uint DELTA = delta<Rate>();
    constexpr uint OFF   = (128u - bias<Rate>()) * 0x01010101u;
    uint w = word >> rshift;
    if (need_prev) w |= prev << lshift;
    const uint edge = w & EMASK;
    const uint x  = (edge ^ (edge >> 7u)) ^ FOLD;
    const uint u0 = x * c0;
    const uint u1 = x * c1 + ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if constexpr (FB == 0u) {
        return (c + OFF) ^ 0x80808080u;
    } else if constexpr (FB == 1u) {
        const uint f = (fine_word >> fine_shift) & 0x01010101u;
        return (c + DELTA * f + OFF) ^ 0x80808080u;
    } else {
        const uint f = (fine_word >> fine_shift) & 0x03030303u;
        return (c + DELTA * f + OFF) ^ 0x80808080u;
    }
}

// Fast algebraic unpack from pre-extracted coarse edge + pre-shifted fine bits.
template <int Rate>
inline uint decode_edge_fast(uint edge, uint fine_bits, uint c0, uint c1) {
    constexpr uint FB    = fbits<Rate>();
    constexpr uint DELTA = delta<Rate>();
    constexpr uint OFF   = (128u - bias<Rate>()) * 0x01010101u;
    const uint x  = (edge ^ (edge >> 7u)) ^ FOLD;
    const uint u0 = x * c0;
    const uint u1 = x * c1 + ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if constexpr (FB == 0u) {
        return (c + OFF) ^ 0x80808080u;
    } else {
        return (c + DELTA * fine_bits + OFF) ^ 0x80808080u;
    }
}

// Pure 32-bit vectorized, branchless 8-group (32-weight) decode for NAX block g at fixed phase kq in 0..3.
// Carries prev_w in register: zero redundant loads, zero 64-bit shifts, bit-exact with decode_i8_at.
template <int Rate, uint K, typename RowPtr, typename DstPtr>
inline void decode_block_g(RowPtr rp, thread uint& prev_w, uint g, uint kq, uint c0, uint c1,
                           DstPtr dst) {
    constexpr uint KSC = ksc<Rate>();
    constexpr uint FB  = fbits<Rate>();
    constexpr uint SW  = sw_words<Rate>(K);
    uint4 fw0 = uint4(0u), fw1 = uint4(0u);
    if constexpr (FB == 1u) {
        if constexpr (KSC == 4u || (((K / 128u) & 1u) == 0u)) {
            fw0 = ((const device uint4*)(rp + SW))[g];
        } else {
            const device uint2* fp = (const device uint2*)(rp + SW + g * 4u);
            const uint2 f0 = fp[0], f1 = fp[1];
            fw0 = uint4(f0.x, f0.y, f1.x, f1.y);
        }
    } else if constexpr (FB == 2u) {
        if constexpr (KSC == 4u || (((K / 128u) & 1u) == 0u)) {
            const device uint4* fp = (const device uint4*)(rp + SW);
            fw0 = fp[2u * g];
            fw1 = fp[2u * g + 1u];
        } else {
            const device uint2* fp = (const device uint2*)(rp + SW + g * 8u);
            const uint2 a = fp[0], b = fp[1], c = fp[2], d = fp[3];
            fw0 = uint4(a.x, a.y, b.x, b.y);
            fw1 = uint4(c.x, c.y, d.x, d.y);
        }
    }
    const uint sh_e = (FB == 1u) ? kq : (kq << 1u);
    const uint sh_o = kq + 4u;
    if constexpr (KSC == 4u) {
        const uint4 cw = ((const device uint4*)rp)[g];
        const uint re = 28u - (kq << 2u);
        const uint le = 4u + (kq << 2u);
        const uint ro = 12u - (kq << 2u);
        dst[0]  = decode_edge_fast<Rate>(((cw.x >> re) | (prev_w << le)) & 0xFFFu, FB == 1u ? ((fw0.x >> sh_e) & 0x01010101u) : ((fw0.x >> sh_e) & 0x03030303u), c0, c1);
        dst[4]  = decode_edge_fast<Rate>((cw.x >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.x >> sh_o) & 0x01010101u) : ((fw0.y >> sh_e) & 0x03030303u), c0, c1);
        dst[8]  = decode_edge_fast<Rate>(((cw.y >> re) | (cw.x << le)) & 0xFFFu,   FB == 1u ? ((fw0.y >> sh_e) & 0x01010101u) : ((fw0.z >> sh_e) & 0x03030303u), c0, c1);
        dst[12] = decode_edge_fast<Rate>((cw.y >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.y >> sh_o) & 0x01010101u) : ((fw0.w >> sh_e) & 0x03030303u), c0, c1);
        dst[16] = decode_edge_fast<Rate>(((cw.z >> re) | (cw.y << le)) & 0xFFFu,   FB == 1u ? ((fw0.z >> sh_e) & 0x01010101u) : ((fw1.x >> sh_e) & 0x03030303u), c0, c1);
        dst[20] = decode_edge_fast<Rate>((cw.z >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.z >> sh_o) & 0x01010101u) : ((fw1.y >> sh_e) & 0x03030303u), c0, c1);
        dst[24] = decode_edge_fast<Rate>(((cw.w >> re) | (cw.z << le)) & 0xFFFu,   FB == 1u ? ((fw0.w >> sh_e) & 0x01010101u) : ((fw1.z >> sh_e) & 0x03030303u), c0, c1);
        dst[28] = decode_edge_fast<Rate>((cw.w >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.w >> sh_o) & 0x01010101u) : ((fw1.w >> sh_e) & 0x03030303u), c0, c1);
        prev_w = cw.w;
    } else {
        const device uint2* cp = (const device uint2*)(rp + g * 6u);
        const uint2 p0 = cp[0], p1 = cp[1], p2 = cp[2];
        const uint w0 = p0.x, w1 = p0.y, w2 = p1.x, w3 = p1.y, w4 = p2.x, w5 = p2.y;
        const uint s0 = 26u - 6u * kq, l0 = 6u + 6u * kq, s3 = 18u - 6u * kq;
        const bool kq0 = (kq == 0u), kq01 = (kq < 2u);
        const uint r1 = kq0 ? 2u : (34u - 6u * kq), l1 = kq0 ? 0u : (6u * kq - 2u);
        const uint r2 = kq01 ? (10u - 6u * kq) : (42u - 6u * kq), l2 = kq01 ? 0u : (6u * kq - 10u);
        dst[0]  = decode_edge_fast<Rate>(((w0 >> s0) | (prev_w << l0)) & 0x3FFFu,                 FB == 0u ? 0u : (FB == 1u ? ((fw0.x >> sh_e) & 0x01010101u) : ((fw0.x >> sh_e) & 0x03030303u)), c0, c1);
        dst[4]  = decode_edge_fast<Rate>((kq0 ? (w0 >> r1) : ((w1 >> r1) | (w0 << l1))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.x >> sh_o) & 0x01010101u) : ((fw0.y >> sh_e) & 0x03030303u)), c0, c1);
        dst[8]  = decode_edge_fast<Rate>((kq01 ? (w1 >> r2) : ((w2 >> r2) | (w1 << l2))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.y >> sh_e) & 0x01010101u) : ((fw0.z >> sh_e) & 0x03030303u)), c0, c1);
        dst[12] = decode_edge_fast<Rate>((w2 >> s3) & 0x3FFFu,                                    FB == 0u ? 0u : (FB == 1u ? ((fw0.y >> sh_o) & 0x01010101u) : ((fw0.w >> sh_e) & 0x03030303u)), c0, c1);
        dst[16] = decode_edge_fast<Rate>(((w3 >> s0) | (w2 << l0)) & 0x3FFFu,                     FB == 0u ? 0u : (FB == 1u ? ((fw0.z >> sh_e) & 0x01010101u) : ((fw1.x >> sh_e) & 0x03030303u)), c0, c1);
        dst[20] = decode_edge_fast<Rate>((kq0 ? (w3 >> r1) : ((w4 >> r1) | (w3 << l1))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.z >> sh_o) & 0x01010101u) : ((fw1.y >> sh_e) & 0x03030303u)), c0, c1);
        dst[24] = decode_edge_fast<Rate>((kq01 ? (w4 >> r2) : ((w5 >> r2) | (w4 << l2))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.w >> sh_e) & 0x01010101u) : ((fw1.z >> sh_e) & 0x03030303u)), c0, c1);
        dst[28] = decode_edge_fast<Rate>((w5 >> s3) & 0x3FFFu,                                    FB == 0u ? 0u : (FB == 1u ? ((fw0.w >> sh_o) & 0x01010101u) : ((fw1.w >> sh_e) & 0x03030303u)), c0, c1);
        prev_w = w5;
    }
}

inline float swiglu(float gate, float up, float wt) {
    const float g = metal::min(gate, 10.0f);
    const float u = metal::clamp(up, -10.0f, 10.0f);
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    return g * (g < 0.0f ? s : 1.0f - s) * u * wt;
}

template <typename Y> inline void store_val(device Y* dst, size_t idx, float v) {
    dst[idx] = Y(v);
}

// Single-row dot product for short_down / short_down_hc (M=1..2).
template <int Rate, uint K, uint N, typename T, typename StreamPtr, typename ScalePtr>
inline float mv_dot1(StreamPtr stream, ScalePtr srow,
                     uint expert, uint n, uint lane, const device T* x_row) {
    constexpr uint KSC = ksc<Rate>();
    constexpr uint FB  = fbits<Rate>();
    constexpr uint W   = 8u + KSC;
    constexpr uint SW  = sw_words<Rate>(K);
    constexpr uint RW  = rw_words<Rate>(K);
    const size_t row = size_t(expert) * N + n;
    const auto r0 = stream + row * RW;
    const auto f0 = r0 + SW;
    const uint end_l    = (lane + 1u) * KSC;
    const uint wi_l     = (end_l - 1u) >> 5u;
    const uint rshift_l = (0u - end_l) & 31u;
    const uint lshift_l = 32u - rshift_l;
    const bool need_prev = (rshift_l > 32u - W);
    const uint c0_l = C0[lane & 3u];
    const uint c1_l = C1[lane & 3u];
    const uint fword_l  = (FB == 1u) ? (lane >> 3u) : (lane >> 2u);
    const uint fshift_l = (FB == 1u) ? (lane & 7u)  : ((lane & 3u) << 1u);
    const device vec<T, 4>* xv = (const device vec<T, 4>*)x_row + lane;

    float acc = 0.0f;
    {
        const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
        const uint fw = (FB == 0u) ? 0u : f0[fword_l];
        const uint q0 = decode_i8_hot<Rate>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
        acc += dot(float4(as_type<char4>(q0)), float4(xv[0]));
    }
    #pragma clang loop unroll_count(2)
    for (uint g = 1u; g < K / 128u; ++g) {
        const uint cidx = g * KSC + wi_l;
        const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
        const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
        const uint q0 = decode_i8_hot<Rate>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l);
        acc += dot(float4(as_type<char4>(q0)), float4(xv[g * 32u]));
    }
    return float(T(simd_sum(acc) * (float(srow[row]) * unit<Rate>())));
}

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

template <int Rate, uint K, uint N, uint FAN, bool GU, uint PASS, typename T,
          typename SPtr, typename ScPtr, typename PairPtr, typename WtsPtr, typename YPtr>
inline void cold_mv_2col_16l(SPtr st, ScPtr sc, uint local_e, uint n_col, uint sub, uint live,
                             PairPtr pair, const device T* x, WtsPtr wts, YPtr y) {
    constexpr uint KSC = ksc<Rate>(), FB = fbits<Rate>(), W = 8u + KSC;
    constexpr uint SW = sw_words<Rate>(K), RW = rw_words<Rate>(K);
    constexpr uint WI_OFF = KSC >> 1u;
    constexpr uint FW_OFF = FB << 1u;
    const size_t row = size_t(local_e) * (GU ? 2u * N : N) + n_col;
    const auto r0 = st + row * RW, f0 = r0 + SW;
    const auto r1 = GU ? (st + (row + N) * RW) : r0, f1 = r1 + SW;
    const uint end_l = (sub + 1u) * KSC, wi_l = (end_l - 1u) >> 5u;
    const uint rshift_l = (0u - end_l) & 31u, lshift_l = 32u - rshift_l;
    const bool need_prev = (rshift_l > 32u - W);
    const uint fword_l = (FB == 1u) ? (sub >> 3u) : (sub >> 2u);
    const uint fshift_l = (FB == 1u) ? (sub & 7u) : ((sub & 3u) << 1u);
    const uint c0_l = C0[sub & 3u], c1_l = C1[sub & 3u];
    const float sc0 = float(sc[row]) * unit<Rate>();
    const float sc1 = GU ? (float(sc[row + N]) * unit<Rate>()) : 0.0f;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)x;

    if (PASS == 1u || live == 1u) {
        const uint pj = pair[0];
        const device vec<T, 4>* xp0 = xv + size_t(pj / FAN) * (K / 4u) + sub;
        float a0 = 0.0f, b0 = 0.0f;
        {
            const uint p0a = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
            const uint fw0a = (FB == 0u) ? 0u : f0[fword_l];
            const float4 z0a = float4(as_type<char4>(decode_i8_hot<Rate>(r0[wi_l], p0a, rshift_l, lshift_l, need_prev, fw0a, fshift_l, c0_l, c1_l)));
            const uint wi1 = wi_l + WI_OFF;
            const uint p0b = need_prev ? r0[wi1 - 1u] : 0u;
            const uint fw0b = (FB == 0u) ? 0u : f0[fword_l + FW_OFF];
            const float4 z0b = float4(as_type<char4>(decode_i8_hot<Rate>(r0[wi1], p0b, rshift_l, lshift_l, need_prev, fw0b, fshift_l, c0_l, c1_l)));
            const float4 xa = float4(xp0[0]), xb = float4(xp0[16]);
            a0 += dot(z0a, xa) + dot(z0b, xb);
            if constexpr (GU) {
                const uint p1a = (need_prev && wi_l != 0u) ? r1[wi_l - 1u] : 0u;
                const uint fw1a = (FB == 0u) ? 0u : f1[fword_l];
                const float4 z1a = float4(as_type<char4>(decode_i8_hot<Rate>(r1[wi_l], p1a, rshift_l, lshift_l, need_prev, fw1a, fshift_l, c0_l, c1_l)));
                const uint p1b = need_prev ? r1[wi1 - 1u] : 0u;
                const uint fw1b = (FB == 0u) ? 0u : f1[fword_l + FW_OFF];
                const float4 z1b = float4(as_type<char4>(decode_i8_hot<Rate>(r1[wi1], p1b, rshift_l, lshift_l, need_prev, fw1b, fshift_l, c0_l, c1_l)));
                b0 += dot(z1a, xa) + dot(z1b, xb);
            }
        }
        #pragma clang loop unroll_count(2)
        for (uint g = 1u; g < K / 128u; ++g) {
            const uint c0i = g * KSC + wi_l, c1i = c0i + WI_OFF;
            const uint f0i = g * (4u * FB) + fword_l, f1i = f0i + FW_OFF;
            const float4 z0a = float4(as_type<char4>(decode_i8_hot<Rate>(r0[c0i], need_prev ? r0[c0i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f0[f0i], fshift_l, c0_l, c1_l)));
            const float4 z0b = float4(as_type<char4>(decode_i8_hot<Rate>(r0[c1i], need_prev ? r0[c1i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f0[f1i], fshift_l, c0_l, c1_l)));
            const uint xoff = g * 32u;
            const float4 xa = float4(xp0[xoff]), xb = float4(xp0[xoff + 16u]);
            a0 += dot(z0a, xa) + dot(z0b, xb);
            if constexpr (GU) {
                const float4 z1a = float4(as_type<char4>(decode_i8_hot<Rate>(r1[c0i], need_prev ? r1[c0i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f1[f0i], fshift_l, c0_l, c1_l)));
                const float4 z1b = float4(as_type<char4>(decode_i8_hot<Rate>(r1[c1i], need_prev ? r1[c1i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f1[f1i], fshift_l, c0_l, c1_l)));
                b0 += dot(z1a, xa) + dot(z1b, xb);
            }
        }
        const T gate = T(simd16_sum(a0) * sc0);
        if constexpr (GU) {
            const T up = T(simd16_sum(b0) * sc1);
            if (!sub) store_val(y, size_t(pj) * N + n_col, swiglu(float(gate), float(up), wts[pj]));
        } else if (!sub) {
            store_val(y, size_t(pj) * N + n_col, float(gate));
        }
        return;
    }

    if constexpr (PASS > 1u) {
        for (uint b0 = 0u; b0 < live; b0 += PASS) {
            const uint cnt = min(PASS, live - b0);
            const device vec<T, 4>* xp[PASS];
            #pragma unroll
            for (uint j = 0u; j < PASS; ++j) {
                const uint pj = pair[b0 + (j < cnt ? j : 0u)];
                xp[j] = xv + size_t(pj / FAN) * (K / 4u) + sub;
            }
            float a[PASS] = {};
            {
                const uint p0a = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
                const uint fw0a = (FB == 0u) ? 0u : f0[fword_l];
                const float4 z0a = float4(as_type<char4>(decode_i8_hot<Rate>(r0[wi_l], p0a, rshift_l, lshift_l, need_prev, fw0a, fshift_l, c0_l, c1_l)));
                const uint wi1 = wi_l + WI_OFF;
                const uint p0b = need_prev ? r0[wi1 - 1u] : 0u;
                const uint fw0b = (FB == 0u) ? 0u : f0[fword_l + FW_OFF];
                const float4 z0b = float4(as_type<char4>(decode_i8_hot<Rate>(r0[wi1], p0b, rshift_l, lshift_l, need_prev, fw0b, fshift_l, c0_l, c1_l)));
                #pragma unroll
                for (uint j = 0u; j < PASS; ++j) if (j < cnt)
                    a[j] += dot(z0a, float4(xp[j][0])) + dot(z0b, float4(xp[j][16]));
            }
            #pragma clang loop unroll_count(2)
            for (uint g = 1u; g < K / 128u; ++g) {
                const uint c0i = g * KSC + wi_l, c1i = c0i + WI_OFF;
                const uint f0i = g * (4u * FB) + fword_l, f1i = f0i + FW_OFF;
                const float4 z0a = float4(as_type<char4>(decode_i8_hot<Rate>(r0[c0i], need_prev ? r0[c0i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f0[f0i], fshift_l, c0_l, c1_l)));
                const float4 z0b = float4(as_type<char4>(decode_i8_hot<Rate>(r0[c1i], need_prev ? r0[c1i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f0[f1i], fshift_l, c0_l, c1_l)));
                const uint xoff = g * 32u;
                #pragma unroll
                for (uint j = 0u; j < PASS; ++j) if (j < cnt)
                    a[j] += dot(z0a, float4(xp[j][xoff])) + dot(z0b, float4(xp[j][xoff + 16u]));
            }
            if constexpr (GU) {
                T gate_v[PASS];
                #pragma unroll
                for (uint j = 0u; j < PASS; ++j) if (j < cnt) gate_v[j] = T(simd16_sum(a[j]) * sc0);
                float b[PASS] = {};
                {
                    const uint p1a = (need_prev && wi_l != 0u) ? r1[wi_l - 1u] : 0u;
                    const uint fw1a = (FB == 0u) ? 0u : f1[fword_l];
                    const float4 z1a = float4(as_type<char4>(decode_i8_hot<Rate>(r1[wi_l], p1a, rshift_l, lshift_l, need_prev, fw1a, fshift_l, c0_l, c1_l)));
                    const uint wi1 = wi_l + WI_OFF;
                    const uint p1b = need_prev ? r1[wi1 - 1u] : 0u;
                    const uint fw1b = (FB == 0u) ? 0u : f1[fword_l + FW_OFF];
                    const float4 z1b = float4(as_type<char4>(decode_i8_hot<Rate>(r1[wi1], p1b, rshift_l, lshift_l, need_prev, fw1b, fshift_l, c0_l, c1_l)));
                    #pragma unroll
                    for (uint j = 0u; j < PASS; ++j) if (j < cnt)
                        b[j] += dot(z1a, float4(xp[j][0])) + dot(z1b, float4(xp[j][16]));
                }
                #pragma clang loop unroll_count(2)
                for (uint g = 1u; g < K / 128u; ++g) {
                    const uint c0i = g * KSC + wi_l, c1i = c0i + WI_OFF;
                    const uint f0i = g * (4u * FB) + fword_l, f1i = f0i + FW_OFF;
                    const float4 z1a = float4(as_type<char4>(decode_i8_hot<Rate>(r1[c0i], need_prev ? r1[c0i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f1[f0i], fshift_l, c0_l, c1_l)));
                    const float4 z1b = float4(as_type<char4>(decode_i8_hot<Rate>(r1[c1i], need_prev ? r1[c1i - 1u] : 0u, rshift_l, lshift_l, need_prev, FB == 0u ? 0u : f1[f1i], fshift_l, c0_l, c1_l)));
                    const uint xoff = g * 32u;
                    #pragma unroll
                    for (uint j = 0u; j < PASS; ++j) if (j < cnt)
                        b[j] += dot(z1a, float4(xp[j][xoff])) + dot(z1b, float4(xp[j][xoff + 16u]));
                }
                #pragma unroll
                for (uint j = 0u; j < PASS; ++j) if (j < cnt) {
                    const uint pj = pair[b0 + j];
                    const T up = T(simd16_sum(b[j]) * sc1);
                    if (!sub) store_val(y, size_t(pj) * N + n_col, swiglu(float(gate_v[j]), float(up), wts[pj]));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < PASS; ++j) if (j < cnt) {
                    const uint pj = pair[b0 + j];
                    const T gate = T(simd16_sum(a[j]) * sc0);
                    if (!sub) store_val(y, size_t(pj) * N + n_col, float(gate));
                }
            }
        }
    }
}

// 2-tier Cold MV: lean 2col/SG (16-lane) dispatch with SPLIT_W + compile-time PASS (1/4/6).
template <int RateHi, int RateLo, uint K, uint N, uint FAN, bool GU, uint PASS, typename T,
          typename HiSPtr, typename HiScPtr, typename LoSPtr, typename LoScPtr,
          typename PairPtr, typename WtsPtr, typename YPtr>
inline void mv_project_2tier_nc(bool is_hi,
                                HiSPtr hi_s, HiScPtr hi_sc,
                                LoSPtr lo_s, LoScPtr lo_sc,
                                uint local_e, uint n_sg_base, uint lane, uint live,
                                PairPtr pair, const device T* x, WtsPtr wts, YPtr y) {
    const uint sub = lane & 15u;
    const uint half_id = lane >> 4u;
    constexpr uint NPASS = GU ? 1u : 2u;
    #pragma unroll
    for (uint cp = 0u; cp < NPASS; ++cp) {
        const uint n_col = n_sg_base + cp * 2u + half_id;
        if (n_col >= N) continue;
        if (is_hi) {
            cold_mv_2col_16l<RateHi, K, N, FAN, GU, PASS, T>(hi_s, hi_sc, local_e, n_col, sub, live, pair, x, wts, y);
        } else {
            cold_mv_2col_16l<RateLo, K, N, FAN, GU, PASS, T>(lo_s, lo_sc, local_e, n_col, sub, live, pair, x, wts, y);
        }
    }
}
} // namespace bg4v3
// @section fwht
namespace bg4v3 {
// Lane i owns contiguous octet [8*i, 8*i+8). Sylvester order.
inline void h256(thread float* v, uint lane) {
    #pragma clang loop unroll(full)
    for (int h = 1; h < 8; h <<= 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) if ((i & h) == 0) {
            const float a = v[i], b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 1; h < 32; h <<= 1) {
        const float sign = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i)
            v[i] = fma(sign, v[i], simd_shuffle_xor(v[i], h));
    }
}
} // namespace bg4v3
// @section bg4_rht1024
threadgroup float tg[1024];
const uint lane = thread_index_in_simdgroup;
const uint tid  = thread_position_in_threadgroup.x;
const uint col  = threadgroup_position_in_grid.x * 1024u;
const size_t base = size_t(threadgroup_position_in_grid.y) * x_shape[1] + col;
float v[8];
#pragma clang loop unroll(full)
for (uint i = 0; i < 8; ++i)
    v[i] = float(x[base + 8u * tid + i]) * signs[col + 8u * tid + i];
bg4v3::h256(v, lane);
#pragma clang loop unroll(full)
for (uint i = 0; i < 8; ++i) tg[8u * tid + i] = v[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < 256u; i += 128u) {
    const float a = tg[i] + tg[i + 256], b = tg[i] - tg[i + 256];
    const float c = tg[i + 512] + tg[i + 768], d = tg[i + 512] - tg[i + 768];
    y[base + i]       = T((a + c) * (1.0f / 32.0f));
    y[base + i + 256] = T((b + d) * (1.0f / 32.0f));
    y[base + i + 512] = T((a - c) * (1.0f / 32.0f));
    y[base + i + 768] = T((b - d) * (1.0f / 32.0f));
}
// @section qmv_batch
const auto group = groups + threadgroup_position_in_grid.y * (BM + 2u);
const uint live  = group[1];
if (!live) return;
const uint expert = group[0];
const auto pair   = group + 2;
// @section qmv_core
const uint lane = thread_index_in_simdgroup;
const uint n    = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (n >= N) return;
if (expert >= uint(NBANK)) {
    if (lane == 0u)
        for (uint j = 0; j < live; ++j) y[size_t(pair[j]) * N + n] = T(0);
    return;
}
constexpr uint KSC = bg4v3::ksc<RATE>();
constexpr uint FB  = bg4v3::fbits<RATE>();
constexpr uint W   = 8u + KSC;
constexpr uint SW  = bg4v3::sw_words<RATE>(K);
constexpr uint RW  = bg4v3::rw_words<RATE>(K);
const size_t row = size_t(expert) * N + n;
const device uint* r0 = stream + row * RW;
const device uint* f0 = r0 + SW;
const uint end_l    = (lane + 1u) * KSC;
const uint wi_l     = (end_l - 1u) >> 5u;
const uint rshift_l = (0u - end_l) & 31u;
const uint lshift_l = 32u - rshift_l;
const bool need_prev = (rshift_l > 32u - W);
const uint c0_l = bg4v3::C0[lane & 3u];
const uint c1_l = bg4v3::C1[lane & 3u];
const uint fword_l  = (FB == 1u) ? (lane >> 3u) : (lane >> 2u);
const uint fshift_l = (FB == 1u) ? (lane & 7u)  : ((lane & 3u) << 1u);
const device vec<T, 4>* xr = (const device vec<T, 4>*)x;
const device vec<T, 4>* first_x = xr + size_t(pair[0] / FAN) * (K / 4u) + lane;
float acc[BM] = {};
{
    const uint p0 = (need_prev && wi_l != 0u) ? r0[wi_l - 1u] : 0u;
    const uint fw = (FB == 0u) ? 0u : f0[fword_l];
    const float4 z = float4(as_type<char4>(bg4v3::decode_i8_hot<RATE>(r0[wi_l], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
    acc[0] += dot(z, float4(first_x[0]));
    if (live > 1u) {
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < BM; ++j) if (j < live) {
            const size_t t = size_t(pair[j] / FAN) * (K / 4u) + lane;
            acc[j] += dot(z, float4(xr[t]));
        }
    }
}
#pragma clang loop unroll_count(2)
for (uint g = 1u; g < K / 128u; ++g) {
    const uint cidx = g * KSC + wi_l;
    const uint p0 = need_prev ? r0[cidx - 1u] : 0u;
    const uint fw = (FB == 0u) ? 0u : f0[g * (4u * FB) + fword_l];
    const float4 z = float4(as_type<char4>(bg4v3::decode_i8_hot<RATE>(r0[cidx], p0, rshift_l, lshift_l, need_prev, fw, fshift_l, c0_l, c1_l)));
    acc[0] += dot(z, float4(first_x[g * 32u]));
    if (live > 1u) {
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < BM; ++j) if (j < live) {
            const size_t t = size_t(pair[j] / FAN) * (K / 4u) + g * 32u + lane;
            acc[j] += dot(z, float4(xr[t]));
        }
    }
}
const float scale = float(srow[row]) * bg4v3::unit<RATE>();
#pragma clang loop unroll(full)
for (uint j = 0; j < BM; ++j) if (j < live) {
    const float total = simd_sum(acc[j]);
    if (lane == 0u) y[size_t(pair[j]) * N + n] = T(total * scale);
}
// @section qmm_mv
// Non-NAX BG4v3 cold prefill: grouped GEMM on 8x8 simdgroup matrix ops (FP32 accumulate).
// One threadgroup owns 32 output columns of one expert group; 4 simdgroups x 8 tokens
// share the decoded weight tile and the activation tile through threadgroup memory.
// Same schedule layout as qmv_batch: group = {expert, live, pair[0..live)}.
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint ns = threadgroup_position_in_grid.x * 32u;
if (ns >= uint(N)) return;
const device uint* group = groups + size_t(threadgroup_position_in_grid.y) * size_t(BM + 2);
const uint live = group[1];
if (live == 0u) return;
const uint expert = group[0];
if (expert >= uint(NBANK)) {
    if (tid < 32u) {
        const uint col = ns + tid;
        if (col < uint(N)) {
            for (uint m = 0; m < live; ++m) y[size_t(group[2u + m]) * uint(N) + col] = T(0);
        }
    }
    return;
}
constexpr uint SW = bg4v3::sw_words<RATE>(uint(K));
constexpr uint RW = bg4v3::rw_words<RATE>(uint(K));
threadgroup T tg_W[64][32];
threadgroup T tg_X[32][64];
threadgroup float tg_scale[32];
threadgroup uint tg_pair[32];
const uint lane_w = tid & 15u;
const uint row_g = tid >> 4u;
if (tid < 32u) {
    const uint col = ns + tid;
    tg_scale[tid] = (col < uint(N)) ? float(srow[size_t(expert) * uint(N) + col]) * bg4v3::unit<RATE>() : 0.0f;
}
const uint n_row_blocks = (live + 31u) / 32u;
for (uint rb = 0u; rb < n_row_blocks; ++rb) {
    const uint m0 = rb * 32u;
    const uint valid = min(32u, live - m0);
    if (tid < 32u) tg_pair[tid] = (tid < valid) ? group[2u + m0 + tid] : group[2u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load the 32-token x 64-K activation tile once per row block and K-tile.
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb < uint(K) / 64u; ++kb) {
        const uint row_m = tid >> 2u;
        const uint q4 = tid & 3u;
        const bool row_valid = row_m < valid;
        const uint xrow = tg_pair[row_m];
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + size_t(xrow) * uint(K));
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const uint k0 = q4 * 16u + u * 4u;
            const vec<T, 4> v = row_valid ? xp[(kb * 64u + k0) >> 2u] : vec<T, 4>(T(0.0f));
            *(threadgroup vec<T, 4>*)(&tg_X[row_m][k0]) = v;
        }
        // Decode 32 output rows x 64 K into tg_W[k][row]: 16 weight chunks x 8 row lanes.
        // The row scale is applied once to the MMA result (it is constant along K).
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint row_l = row_g + rr * 8u;
            const uint col = ns + row_l;
            if (col < uint(N)) {
                const size_t wrow = size_t(expert) * uint(N) + col;
                const uint packed = bg4v3::decode_i8_at<RATE>(stream + wrow * RW, SW, kb * 16u + lane_w);
                const char4 wv = as_type<char4>(packed);
                tg_W[lane_w * 4u + 0u][row_l] = T(float(wv.x));
                tg_W[lane_w * 4u + 1u][row_l] = T(float(wv.y));
                tg_W[lane_w * 4u + 2u][row_l] = T(float(wv.z));
                tg_W[lane_w * 4u + 3u][row_l] = T(float(wv.w));
            } else {
                tg_W[lane_w * 4u + 0u][row_l] = T(0.0f);
                tg_W[lane_w * 4u + 1u][row_l] = T(0.0f);
                tg_W[lane_w * 4u + 2u][row_l] = T(0.0f);
                tg_W[lane_w * 4u + 3u][row_l] = T(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<T, 8, 8> a_mat, b0, b1, b2, b3;
            simdgroup_load(a_mat, &tg_X[sg * 8u][kk], 64);
            simdgroup_load(b0, &tg_W[kk][0],  32);
            simdgroup_load(b1, &tg_W[kk][8],  32);
            simdgroup_load(b2, &tg_W[kk][16], 32);
            simdgroup_load(b3, &tg_W[kk][24], 32);
            simdgroup_multiply_accumulate(acc0, a_mat, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b1, acc1);
            simdgroup_multiply_accumulate(acc2, a_mat, b2, acc2);
            simdgroup_multiply_accumulate(acc3, a_mat, b3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* tg_C = (threadgroup float*)&tg_X[0][0];
    simdgroup_store(acc0, tg_C + (sg * 8u) * 32u +  0u, 32);
    simdgroup_store(acc1, tg_C + (sg * 8u) * 32u +  8u, 32);
    simdgroup_store(acc2, tg_C + (sg * 8u) * 32u + 16u, 32);
    simdgroup_store(acc3, tg_C + (sg * 8u) * 32u + 24u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < valid * 32u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint c = idx & 31u;
        const uint col = ns + c;
        if (col < uint(N)) y[size_t(tg_pair[m]) * uint(N) + col] = T(tg_C[m * 32u + c] * tg_scale[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// @section swiglu_rht256_fused
const uint lane = thread_index_in_simdgroup;
const uint p    = threadgroup_position_in_grid.y;
const uint col  = threadgroup_position_in_grid.x * 256u + lane * 8u;
const uint width = uint(gu_shape[1]) / 2u;
const size_t off = size_t(p) * 2u * width + col;
float v[8];
#pragma clang loop unroll(full)
for (uint j = 0; j < 8u; ++j)
    v[j] = bg4v3::swiglu(float(gu[off + j]), float(gu[off + j + width]), wts[p]) * signs[col + j];
bg4v3::h256(v, lane);
#pragma clang loop unroll(full)
for (uint j = 0; j < 8u; ++j)
    y[size_t(p) * width + col + j] = T(v[j] * (1.0f / 16.0f));
// @section transforms
namespace bg4v3 {
template<typename T, typename SrcPtr, typename SignPtr>
inline void h1024(SrcPtr src, SignPtr sign, uint tid, threadgroup float* tmp, thread float* v) {
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) v[j] = float(src[8u * tid + j]) * sign[8u * tid + j];
    h256(v, tid & 31u);
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) tmp[8u * tid + j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint quad = tid >> 5u;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        const uint i = 8u * (tid & 31u) + j;
        const float a = tmp[i] + ((quad & 1u) ? -tmp[i + 256] : tmp[i + 256]);
        const float b = tmp[i + 512] + ((quad & 1u) ? -tmp[i + 768] : tmp[i + 768]);
        v[j] = float(T((a + ((quad & 2u) ? -b : b)) * (1.0f / 32.0f)));
    }
}
inline void quant8(thread const float* v, device int8_t* dst, device float* scale, uint tid) {
    float peak = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) peak = max(peak, abs(v[j]));
    #pragma unroll
    for (uint d = 1u; d < 16u; d *= 2u) peak = max(peak, simd_shuffle_xor(peak, d));
    const float s = max(peak / 127.0f, 1.0e-20f);
    if ((tid & 15u) == 0u) scale[tid / 16u] = s;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) dst[8u * tid + j] = int8_t(clamp(rint(v[j] / s), -127.0f, 127.0f));
}
} // namespace bg4v3
// @section bg4_rht1024_quant_a8
threadgroup float tmp[1024];
const uint p   = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x * 1024u;
const uint tid = thread_position_in_threadgroup.x;
const uint k   = uint(x_shape[1]);
float v[8] = {};
if (p < uint(rows_shape[0]))
    bg4v3::h1024<T>(x + size_t(rows[p]) * k + col, signs + col, tid, tmp, v);
const size_t off = size_t(p) * k + col;
bg4v3::quant8(v, xq + off, ascale + off / 128u, tid);
// @section bg4_rht1024_quant_tok_a8
// Token-level RHT-1024 + per-row INT8 quantization (128T/row, 5x1024 in regs, 4 KB TG) for pure INT32 Cold MoE.
threadgroup float tmp[1024];
threadgroup float tg_max[4];
const uint p    = threadgroup_position_in_grid.y;
const uint tid  = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
constexpr uint K = 5120u;
const size_t row_off = size_t(p) * K;
float buf[5][8];
float lmax = 0.0f;
#pragma clang loop unroll(full)
for (uint b = 0u; b < 5u; ++b) {
    const uint col = b * 1024u;
    bg4v3::h1024<T>(x + row_off + col, signs + col, tid, tmp, buf[b]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[b][j]));
}
const float smax = simd_max(lmax);
if (lane == 0u) tg_max[sg] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float rmax = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
const float inv_s = 1.0f / s;
if (tid == 0u) ascale[p] = s;
#pragma clang loop unroll(full)
for (uint b = 0u; b < 5u; ++b) {
    const uint k0 = b * 1024u + 8u * tid;
    const char4 c0 = char4(
        int8_t(clamp(rint(buf[b][0] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][1] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][2] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][3] * inv_s), -127.0f, 127.0f)));
    const char4 c1 = char4(
        int8_t(clamp(rint(buf[b][4] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][5] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][6] * inv_s), -127.0f, 127.0f)),
        int8_t(clamp(rint(buf[b][7] * inv_s), -127.0f, 127.0f)));
    *(device uint2*)(xq + row_off + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
}
// @section bg4_hot_quant_tok_a8
// Token-level unrotated per-128 INT8 quantization for Hot MXFP4 (5 parallel 128-thread TGs/token, 0 B TG).
const uint p   = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x * 1024u;
const uint tid = thread_position_in_threadgroup.x;
constexpr uint K = 5120u;
const size_t off = size_t(p) * K + col;
float v[8];
#pragma unroll
for (uint j = 0u; j < 8u; ++j) v[j] = float(x[off + 8u * tid + j]);
bg4v3::quant8(v, xq + off, ascale + off / 128u, tid);
// @section bg4_gather_q_a8
// Gather-copy per-128 INT8 tokens + 40 scales into sorted pair order with +127 zero-pad rows.
const uint p   = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
constexpr uint K4 = 5120u / 16u;
device uint4* dst = (device uint4*)(xq + size_t(p) * 5120u);
if (p < uint(rows_shape[0])) {
    const uint sr = rows[p];
    if (tid < 40u) ascale[size_t(p) * 40u + tid] = as_tok[size_t(sr) * 40u + tid];
    const device uint4* src = (const device uint4*)(xq_tok + size_t(sr) * 5120u);
    for (uint c = tid; c < K4; c += 128u) dst[c] = src[c];
} else {
    if (tid < 40u) ascale[size_t(p) * 40u + tid] = 0.0f;
    for (uint c = tid; c < K4; c += 128u) dst[c] = uint4(0u);
}
// @section bg4_gather_q_row
// Gather-copy per-row INT8 tokens + 1 float scale into sorted pair order with zero-pad rows (for Cold HI/LO).
const uint p   = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
constexpr uint K4 = 5120u / 16u;
device uint4* dst = (device uint4*)(xq + size_t(p) * 5120u);
if (p < uint(rows_shape[0])) {
    const uint sr = rows[p];
    if (tid == 0u) ascale[p] = as_tok[sr];
    const device uint4* src = (const device uint4*)(xq_tok + size_t(sr) * 5120u);
    for (uint c = tid; c < K4; c += 128u) dst[c] = src[c];
} else {
    if (tid == 0u) ascale[p] = 0.0f;
    for (uint c = tid; c < K4; c += 128u) dst[c] = uint4(0u);
}
// @section bg4_hot_swiglu_quant_a8
// Hot MXFP4 fused clamped SwiGLU * route weight + per-128 INT8 quantization (+127 zero-pad rows, 0 B TG).
const uint p    = threadgroup_position_in_grid.y;
const uint col  = threadgroup_position_in_grid.x * 256u;
const uint lane = thread_index_in_simdgroup;
constexpr uint K = 2304u;
const size_t off = size_t(p) * K + col;
float v[8] = {};
if (p < uint(gu_shape[0])) {
    const float wt = wts[p];
    const size_t r0 = size_t(p) * (2u * K) + col + 8u * lane;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j)
        v[j] = float(T(bg4v3::swiglu(float(gu[r0 + j]), float(gu[r0 + K + j]), wt)));
}
bg4v3::quant8(v, xq + off, ascale + off / 128u, lane);
// @section bg4_rht256_quant_a8
// Cold DN fused SwiGLU * route weight + RHT-256 + per-row INT8 quantization (128T/pair, 16 B TG).
threadgroup float tg_max[4];
const uint p    = threadgroup_position_in_grid.y;
const uint tid  = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint K    = uint(gu_shape[1]) >> 1u;
const uint NB   = K >> 8u;
if (p >= uint(gu_shape[0])) {
    device uint2* dst = (device uint2*)(xq + size_t(p) * K);
    for (uint i = tid; i < (K >> 3u); i += 128u) dst[i] = uint2(0u);
    if (tid == 0u) ascale[p] = 0.0f;
    return;
}
const float wt = wts[p];
const size_t gu_row = size_t(p) * (2u * K);
float buf[3][8];
float lmax = 0.0f;
#pragma clang loop unroll(full)
for (uint t = 0u; t < 3u; ++t) {
    const uint b = sg + t * 4u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = k0 + j;
            buf[t][j] = bg4v3::swiglu(float(gu[gu_row + i]), float(gu[gu_row + K + i]), wt) * signs[i];
        }
        bg4v3::h256(buf[t], lane);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[t][j]));
    }
}
const float smax = simd_max(lmax);
if (lane == 0u) tg_max[sg] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float rmax = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
const float inv_s = 1.0f / s;
if (tid == 0u) ascale[p] = s * (1.0f / 16.0f);
#pragma clang loop unroll(full)
for (uint t = 0u; t < 3u; ++t) {
    const uint b = sg + t * 4u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const char4 c0 = char4(
            int8_t(clamp(rint(buf[t][0] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][1] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][2] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][3] * inv_s), -127.0f, 127.0f)));
        const char4 c1 = char4(
            int8_t(clamp(rint(buf[t][4] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][5] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][6] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][7] * inv_s), -127.0f, 127.0f)));
        *(device uint2*)(xq + size_t(p) * K + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    }
}
// @section route_header
namespace bg4v3 {
template<typename MapPtr>
inline int map_slot(MapPtr map, uint map_len, uint gid) {
    return (gid < map_len) ? map[gid] : (-2147483647 - 1);
}
template<int BM, typename MapPtr, typename IdxPtr>
inline void route(MapPtr map, uint map_len, IdxPtr idx, uint count, uint p, device uint* g) {
    const int e = map_slot(map, map_len, idx[p]);
    g[0] = uint(e);
    uint first = 0u, rank = 0u, hits = 0u;
    const bool valid = (e != (-2147483647 - 1));
    if (valid) {
        for (uint i = 0; i < count; ++i) {
            const int other = map_slot(map, map_len, idx[i]);
            if (e >= 0) first += uint(other < e);
            if (other == e) {
                rank += uint(i < p);
                ++hits;
            }
        }
    }
    const uint begin = rank - rank % BM;
    g[1] = valid ? min(uint(BM), hits - begin) : 1u;
    g[2] = first + rank;
    g[3] = valid ? (rank % BM) : 0u;
    if (!valid) {
        g[4] = p;
    } else if (g[3] == 0u) {
        uint live = 0u;
        for (uint i = p; i < count && live < g[1]; ++i)
            if (map_slot(map, map_len, idx[i]) == e) g[4 + live++] = i;
    }
}
} // namespace bg4v3
// @section decode_prepare
const uint p       = threadgroup_position_in_grid.y;
const uint block   = threadgroup_position_in_grid.x;
const uint tid     = thread_position_in_threadgroup.x;
const uint count   = uint(idx_shape[0]);
const uint map_len = uint(bank_shape[0]);
if (block == 0u) {
    const uint pick = p * 6u + tid;
    if (tid < 6u && pick < count)
        bg4v3::route<BM>(bank, map_len, idx, count, pick, groups + pick * (BM + 4u));
    return;
}
const uint col = (block - 1u) * 1024u;
constexpr uint K = 5120u;
threadgroup float tmp[1024];
float v[8] = {};
// @section decode_pad
if (p >= count / 6u) {
    bool cold = false;
    for (uint i = tid & 31u; i < count; i += 32u) cold |= bg4v3::map_slot(bank, map_len, idx[i]) >= 0;
    if (!simd_any(cold)) return;
    const size_t dst = size_t(count + p - count / 6u) * K + col;
    bg4v3::quant8(v, xq + dst, ascale + dst / 128u, tid);
    return;
}
// @section decode_rotate
bool cold = false;
#pragma unroll
for (uint i = 0; i < 6u; ++i) cold |= bg4v3::map_slot(bank, map_len, idx[p * 6u + i]) >= 0;
if (!cold) return;
const size_t off = size_t(p) * K + col;
bg4v3::h1024<T>(x + off, signs + col, tid, tmp, v);
// @section decode_rotate_a8
bool need_mv = false;
bool q_ready = false;
uint2 q_packed = uint2(0u);
float q_scale = 0.0f;
for (uint j = 0; j < 6u; ++j) {
    const uint pick = p * 6u + j;
    const int e = bg4v3::map_slot(bank, map_len, idx[pick]);
    if (e < 0) continue;
    uint before = 0u, hits = 0u, rank = 0u;
    for (uint i = tid & 31u; i < count; i += 32u) {
        const int other = bg4v3::map_slot(bank, map_len, idx[i]);
        before += uint(other < e || (other == e && i < pick));
        hits   += uint(other == e);
        rank   += uint(other == e && i < pick);
    }
    const uint pos   = simd_sum(before);
    const uint prior = simd_sum(rank);
    const uint live  = min(uint(BM), simd_sum(hits) - (prior - prior % BM));
    const size_t dst = size_t(pos) * K + col;
    if (live >= CUT) {
        if (!q_ready) {
            float peak = 0.0f;
            #pragma unroll
            for (uint qi = 0; qi < 8u; ++qi) peak = max(peak, abs(v[qi]));
            #pragma unroll
            for (uint d = 1u; d < 16u; d *= 2u) peak = max(peak, simd_shuffle_xor(peak, d));
            q_scale = max(peak / 127.0f, 1.0e-20f);
            char4 qlo = char4(
                int8_t(clamp(rint(v[0] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[1] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[2] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[3] / q_scale), -127.0f, 127.0f)));
            char4 qhi = char4(
                int8_t(clamp(rint(v[4] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[5] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[6] / q_scale), -127.0f, 127.0f)),
                int8_t(clamp(rint(v[7] / q_scale), -127.0f, 127.0f)));
            q_packed = uint2(as_type<uint>(qlo), as_type<uint>(qhi));
            q_ready = true;
        }
        *(device uint2*)(xq + dst + 8u * tid) = q_packed;
        if ((tid & 15u) == 0u) ascale[dst / 128u + tid / 16u] = q_scale;
    } else {
        need_mv = true;
        *(device uint2*)(xq + dst + 8u * tid) = uint2(0u);
        if ((tid & 15u) == 0u) ascale[dst / 128u + tid / 16u] = 0.0f;
    }
}
if (!need_mv) return;
// @section decode_save
#pragma unroll
for (uint j = 0; j < 8u; ++j) xr[off + tid * 8u + j] = T(v[j]);
// @section mpp
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace bg4v3 {
template <int RateHi, int RateLo, int K, int N, bool GU, typename T,
          typename HiSPtr, typename HiScPtr, typename LoSPtr, typename LoScPtr,
          typename AscalePtr, typename PairPtr, typename YPtr>
inline void nax_decode_tiles_2tier(bool is_hi,
                                   HiSPtr hi_s, HiScPtr hi_sc,
                                   LoSPtr lo_s, LoScPtr lo_sc,
                                   uint local_e, const device int8_t* xq, int xq_rows,
                                   AscalePtr ascale, uint group_first, uint live,
                                   PairPtr pair, uint groups_rows, YPtr y,
                                   uint sg, uint lane, uint tg_x) {
    constexpr int cols = GU ? 2 * N : N;
    const int ns = int(tg_x) * 128 + 32 * int(sg);
    if (ns >= cols) return;
    constexpr int Kg = K / 128;
    constexpr uint SW_HI = sw_words<RateHi>(uint(K)), RW_HI = rw_words<RateHi>(uint(K));
    constexpr uint SW_LO = sw_words<RateLo>(uint(K)), RW_LO = rw_words<RateLo>(uint(K));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
        (device int8_t*)xq, dextents<int, 2>(K, xq_rows));
    auto bT = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    thread uint32_t* bw = (thread uint32_t*)&bT;
    const int fm = int(((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
    const uint kq = (lane & 1u) + 2u * ((lane >> 3) & 1u);
    const int nb = ns + int(kq) * 4;
    const size_t first = size_t(local_e) * cols;
    const uint c0 = C0[kq], c1 = C1[kq];
    float sv0[4], sv1[4];
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
        const size_t i0 = first + min(nb + c, cols - 1);
        const size_t i1 = first + min(nb + 16 + c, cols - 1);
        sv0[c] = is_hi ? (float(hi_sc[i0]) * unit<RateHi>()) : (float(lo_sc[i0]) * unit<RateLo>());
        sv1[c] = is_hi ? (float(hi_sc[i1]) * unit<RateHi>()) : (float(lo_sc[i1]) * unit<RateLo>());
    }

    for (int tile_off = 0; tile_off < int(live); tile_off += 32) {
        const int ms = int(group_first) + tile_off;
        const int tile_live = min(32, int(live) - tile_off);
        auto tA0 = A.template slice<128, 32>(0, ms);
        auto cT = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>, metal::remove_addrspace_t<decltype(bT)>, int32_t>();
        float acc[32];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
        uint prev_w[4] = {0u, 0u, 0u, 0u};
        for (int g = 0; g < Kg; ++g) {
            if (is_hi) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const size_t r = first + min(ns + fm + 8 * c, cols - 1);
                    decode_block_g<RateHi, uint(K)>(hi_s + r * RW_HI, prev_w[c], uint(g), kq, c0, c1, bw + c);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const size_t r = first + min(ns + fm + 8 * c, cols - 1);
                    decode_block_g<RateLo, uint(K)>(lo_s + r * RW_LO, prev_w[c], uint(g), kq, c0, c1, bw + c);
                }
            }
            auto tA = A.template slice<128, 32>(g * 128, ms);
            op.run(tA, bT, cT);
            float av[4];
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) av[j] = ascale[size_t(ms + fm + 8 * j) * Kg + g];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) {
                const int mh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
                acc[i] = fma(av[mh], float(cT[i]), acc[i]);
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; i += 4) {
            const int nh = (i >> 3) & 1;
            const int nn = nb + 16 * nh;
            const int mr = fm + 8 * ((i >> 2) & 1) + 16 * ((i >> 4) & 1);
            if (mr < tile_live) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) if (nn + c < cols) {
                    const float s = nh ? sv1[c] : sv0[c];
                    const size_t addr = size_t(pair[tile_off + mr]) * N + uint(nn + c) % N;
                    const size_t plane = (GU && uint(nn + c) >= uint(N)) ? size_t(groups_rows) * N : 0u;
                    store_val(y, plane + addr, float(T(acc[i + c] * s)));
                }
            }
        }
    }
}
} // namespace bg4v3
// @section decode_project
const uint p = threadgroup_position_in_grid.y - uint(POFF);
const auto group = groups + p * (BM + 4u);
const uint expert = group[0];
const uint live = group[1];
const auto pair = group + 4;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n_hi = dims[0];
const uint n_lo = dims[1];
const uint n_hot = dims[2];
constexpr uint NC = GU ? 2u : 4u;
const uint c_in_sg = lane & (NC - 1u);
const uint u_lane = lane >> (GU ? 1u : 2u);
const uint n_sg_base = threadgroup_position_in_grid.x * (4u * NC) + sg * NC;
const uint n = n_sg_base + c_in_sg;
if (int(expert) < 0) {
    if (group[3]) return;
    if constexpr (HOT) {
        const uint slot = ~expert;
        if (slot >= n_hot) {
            if (u_lane == 0u && n < uint(N))
                for (uint j = 0; j < live; ++j) bg4v3::store_val(y, size_t(pair[j]) * N + n, 0.0f);
            return;
        }
        if (n >= uint(N)) return;
        if constexpr (GU) {
            constexpr uint NU = K / 32u;
            const size_t r0 = size_t(slot) * 2u * N + n;
            const device uint4* w0 = (const device uint4*)(hw + r0 * (K / 8u));
            const device uint4* w1 = (const device uint4*)(hw + (r0 + N) * (K / 8u));
            const device uint8_t* s0 = (const device uint8_t*)hs + r0 * NU;
            const device uint8_t* s1 = (const device uint8_t*)hs + (r0 + N) * NU;
            if (HOT_PASS == 1u || live == 1u) {
                const uint pj = pair[0];
                const device uint4* xp0 = (const device uint4*)(src + size_t(pj / 6u) * K);
                float a0 = 0.0f, a1 = 0.0f;
                for (uint u = u_lane; u < NU; u += 16u) {
                    const uint4 q0 = w0[u], q1 = w1[u];
                    const float f0 = dec_fp4_scale(uint(s0[u])), f1 = dec_fp4_scale(uint(s1[u]));
                    const uint qw0[4] = {q0.x, q0.y, q0.z, q0.w};
                    const uint qw1[4] = {q1.x, q1.y, q1.z, q1.w};
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint4 xq = xp0[u * 4u + c];
                        const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                        const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                        const float2 p0a = dec_fp4_pair(qw0[c] & 0xFFu), p0b = dec_fp4_pair((qw0[c] >> 8u) & 0xFFu);
                        const float2 p0c = dec_fp4_pair((qw0[c] >> 16u) & 0xFFu), p0d = dec_fp4_pair((qw0[c] >> 24u) & 0xFFu);
                        d0 += dot(x0, float4(p0a.x, p0a.y, p0b.x, p0b.y)) + dot(x1, float4(p0c.x, p0c.y, p0d.x, p0d.y));
                        const float2 p1a = dec_fp4_pair(qw1[c] & 0xFFu), p1b = dec_fp4_pair((qw1[c] >> 8u) & 0xFFu);
                        const float2 p1c = dec_fp4_pair((qw1[c] >> 16u) & 0xFFu), p1d = dec_fp4_pair((qw1[c] >> 24u) & 0xFFu);
                        d1 += dot(x0, float4(p1a.x, p1a.y, p1b.x, p1b.y)) + dot(x1, float4(p1c.x, p1c.y, p1d.x, p1d.y));
                    }
                    a0 = fma(f0, d0, a0);
                    a1 = fma(f1, d1, a1);
                }
                a0 += simd_shuffle_xor(a0, 16u); a0 += simd_shuffle_xor(a0, 8u); a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u);
                a1 += simd_shuffle_xor(a1, 16u); a1 += simd_shuffle_xor(a1, 8u); a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u);
                if (u_lane == 0u) bg4v3::store_val(y, size_t(pj) * N + n, float(dec_up_act<T>(a0, a1, 10.0f, wts[pj])));
                return;
            }
            if constexpr (HOT_PASS > 1u) {
                for (uint b0 = 0u; b0 < live; b0 += uint(HOT_PASS)) {
                    const uint cnt = min(uint(HOT_PASS), live - b0);
                    const device uint4* xp[HOT_PASS];
                    #pragma unroll
                    for (uint j = 0u; j < uint(HOT_PASS); ++j) {
                        const uint pj = pair[b0 + (j < cnt ? j : 0u)];
                        xp[j] = (const device uint4*)(src + size_t(pj / 6u) * K);
                    }
                    float a0[HOT_PASS] = {};
                    for (uint u = u_lane; u < NU; u += 16u) {
                        const uint4 q0 = w0[u];
                        const float f0 = dec_fp4_scale(uint(s0[u]));
                        const uint qw0[4] = {q0.x, q0.y, q0.z, q0.w};
                        float d0[HOT_PASS] = {};
                        #pragma unroll
                        for (uint c = 0u; c < 4u; ++c) {
                            const float2 p0a = dec_fp4_pair(qw0[c] & 0xFFu), p0b = dec_fp4_pair((qw0[c] >> 8u) & 0xFFu);
                            const float2 p0c = dec_fp4_pair((qw0[c] >> 16u) & 0xFFu), p0d = dec_fp4_pair((qw0[c] >> 24u) & 0xFFu);
                            const float4 w0l = float4(p0a.x, p0a.y, p0b.x, p0b.y);
                            const float4 w0h = float4(p0c.x, p0c.y, p0d.x, p0d.y);
                            const uint xoff = u * 4u + c;
                            #pragma unroll
                            for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                                const uint4 xq = xp[j][xoff];
                                const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                                const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                                d0[j] += dot(x0, w0l) + dot(x1, w0h);
                            }
                        }
                        #pragma unroll
                        for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) a0[j] = fma(f0, d0[j], a0[j]);
                    }
                    #pragma unroll
                    for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                        a0[j] += simd_shuffle_xor(a0[j], 16u); a0[j] += simd_shuffle_xor(a0[j], 8u);
                        a0[j] += simd_shuffle_xor(a0[j], 4u);  a0[j] += simd_shuffle_xor(a0[j], 2u);
                    }
                    float a1[HOT_PASS] = {};
                    for (uint u = u_lane; u < NU; u += 16u) {
                        const uint4 q1 = w1[u];
                        const float f1 = dec_fp4_scale(uint(s1[u]));
                        const uint qw1[4] = {q1.x, q1.y, q1.z, q1.w};
                        float d1[HOT_PASS] = {};
                        #pragma unroll
                        for (uint c = 0u; c < 4u; ++c) {
                            const float2 p1a = dec_fp4_pair(qw1[c] & 0xFFu), p1b = dec_fp4_pair((qw1[c] >> 8u) & 0xFFu);
                            const float2 p1c = dec_fp4_pair((qw1[c] >> 16u) & 0xFFu), p1d = dec_fp4_pair((qw1[c] >> 24u) & 0xFFu);
                            const float4 w1l = float4(p1a.x, p1a.y, p1b.x, p1b.y);
                            const float4 w1h = float4(p1c.x, p1c.y, p1d.x, p1d.y);
                            const uint xoff = u * 4u + c;
                            #pragma unroll
                            for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                                const uint4 xq = xp[j][xoff];
                                const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                                const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                                d1[j] += dot(x0, w1l) + dot(x1, w1h);
                            }
                        }
                        #pragma unroll
                        for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) a1[j] = fma(f1, d1[j], a1[j]);
                    }
                    #pragma unroll
                    for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                        float s_1 = a1[j];
                        s_1 += simd_shuffle_xor(s_1, 16u); s_1 += simd_shuffle_xor(s_1, 8u);
                        s_1 += simd_shuffle_xor(s_1, 4u);  s_1 += simd_shuffle_xor(s_1, 2u);
                        const uint pj = pair[b0 + j];
                        if (u_lane == 0u) bg4v3::store_val(y, size_t(pj) * N + n, float(dec_up_act<T>(a0[j], s_1, 10.0f, wts[pj])));
                    }
                }
            }
        } else {
            constexpr uint NU = K / 32u;
            const size_t r0 = size_t(slot) * N + n;
            const device uint4* wp = (const device uint4*)(hw + r0 * (K / 8u));
            const device uint8_t* sp = (const device uint8_t*)hs + r0 * NU;
            if (HOT_PASS == 1u || live == 1u) {
                const uint pj = pair[0];
                const device uint4* xp0 = (const device uint4*)(src + size_t(pj) * K);
                float acc_h = 0.0f;
                for (uint u = u_lane; u < NU; u += 8u) {
                    const uint4 q = wp[u];
                    const float sc = dec_fp4_scale(uint(sp[u]));
                    const uint qw[4] = {q.x, q.y, q.z, q.w};
                    float d = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint4 xq = xp0[u * 4u + c];
                        const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                        const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                        const float2 pa = dec_fp4_pair(qw[c] & 0xFFu), pb = dec_fp4_pair((qw[c] >> 8u) & 0xFFu);
                        const float2 pc = dec_fp4_pair((qw[c] >> 16u) & 0xFFu), pd = dec_fp4_pair((qw[c] >> 24u) & 0xFFu);
                        d += dot(x0, float4(pa.x, pa.y, pb.x, pb.y)) + dot(x1, float4(pc.x, pc.y, pd.x, pd.y));
                    }
                    acc_h = fma(sc, d, acc_h);
                }
                acc_h += simd_shuffle_xor(acc_h, 16u); acc_h += simd_shuffle_xor(acc_h, 8u); acc_h += simd_shuffle_xor(acc_h, 4u);
                if (u_lane == 0u) bg4v3::store_val(y, size_t(pj) * N + n, float(T(acc_h)));
                return;
            }
            if constexpr (HOT_PASS > 1u) {
                for (uint b0 = 0u; b0 < live; b0 += uint(HOT_PASS)) {
                    const uint cnt = min(uint(HOT_PASS), live - b0);
                    const device uint4* xp[HOT_PASS];
                    #pragma unroll
                    for (uint j = 0u; j < uint(HOT_PASS); ++j) {
                        const uint pj = pair[b0 + (j < cnt ? j : 0u)];
                        xp[j] = (const device uint4*)(src + size_t(pj) * K);
                    }
                    float acc_h[HOT_PASS] = {};
                    for (uint u = u_lane; u < NU; u += 8u) {
                        const uint4 q = wp[u];
                        const float sc = dec_fp4_scale(uint(sp[u]));
                        const uint qw[4] = {q.x, q.y, q.z, q.w};
                        float d[HOT_PASS] = {};
                        #pragma unroll
                        for (uint c = 0u; c < 4u; ++c) {
                            const float2 pa = dec_fp4_pair(qw[c] & 0xFFu), pb = dec_fp4_pair((qw[c] >> 8u) & 0xFFu);
                            const float2 pc = dec_fp4_pair((qw[c] >> 16u) & 0xFFu), pd = dec_fp4_pair((qw[c] >> 24u) & 0xFFu);
                            const float4 wl = float4(pa.x, pa.y, pb.x, pb.y);
                            const float4 wh = float4(pc.x, pc.y, pd.x, pd.y);
                            const uint xoff = u * 4u + c;
                            #pragma unroll
                            for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                                const uint4 xq = xp[j][xoff];
                                const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                                const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                                d[j] += dot(x0, wl) + dot(x1, wh);
                            }
                        }
                        #pragma unroll
                        for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) acc_h[j] = fma(sc, d[j], acc_h[j]);
                    }
                    #pragma unroll
                    for (uint j = 0u; j < uint(HOT_PASS); ++j) if (j < cnt) {
                        float s_h = acc_h[j];
                        s_h += simd_shuffle_xor(s_h, 16u); s_h += simd_shuffle_xor(s_h, 8u); s_h += simd_shuffle_xor(s_h, 4u);
                        if (u_lane == 0u) bg4v3::store_val(y, size_t(pair[b0 + j]) * N + n, float(T(s_h)));
                    }
                }
            }
        }
    } else {
        if (u_lane == 0u && n < uint(N))
            for (uint j = 0; j < live; ++j) bg4v3::store_val(y, size_t(pair[j]) * N + n, 0.0f);
    }
    return;
}
if (group[3]) return;
// @section decode_mm
if (live >= CUT) {
    constexpr int cols = GU ? 2 * N : N;
    if (threadgroup_position_in_grid.x >= uint(cols / 128)) return;
    if (expert < n_hi + n_lo) {
        const bool is_hi = (expert < n_hi);
        const uint local_e = is_hi ? expert : (expert - n_hi);
        bg4v3::nax_decode_tiles_2tier<RATE_HI, RATE_LO, K, N, GU, T>(is_hi, hi_s, hi_sc, lo_s, lo_sc, local_e, xq, xq_shape[0], ascale, group[2], live, pair, uint(groups_shape[0]), y, sg, lane, threadgroup_position_in_grid.x);
    } else {
        const uint col_idx = threadgroup_position_in_grid.x * 128u + sg * 32u + lane;
        if (col_idx < uint(cols)) {
            const size_t plane = (GU && col_idx >= uint(N)) ? size_t(groups_shape[0]) * N : 0u;
            for (uint j = 0; j < live; ++j)
                bg4v3::store_val(y, plane + size_t(pair[j]) * N + (col_idx % uint(N)), 0.0f);
        }
    }
    return;
}
// @section decode_mv_2tier
if (expert < n_hi + n_lo) {
    const bool is_hi = (expert < n_hi);
    const uint local_e = is_hi ? expert : (expert - n_hi);
    bg4v3::mv_project_2tier_nc<RATE_HI, RATE_LO, K, N, FAN, GU, PASS, T>(is_hi, hi_s, hi_sc, lo_s, lo_sc, local_e, n_sg_base, lane, live, pair, x, wts, y);
} else if (u_lane == 0u && n < uint(N)) {
    for (uint j = 0; j < live; ++j) bg4v3::store_val(y, size_t(pair[j]) * N + n, 0.0f);
}
// @section short_down
const uint n    = threadgroup_position_in_grid.x;
const uint sg   = simdgroup_index_in_threadgroup;
const uint p    = threadgroup_position_in_grid.y * 6u + sg;
const uint expert = groups[p * (BM + 4u)];
const uint lane = thread_index_in_simdgroup;
const uint n_hi = dims[0];
const uint n_lo = dims[1];
const uint n_hot = dims[2];
threadgroup float part[6];
float value = 0.0f;
if (int(expert) < 0) {
    if constexpr (HOT) {
        const uint slot = ~expert;
        if (slot < n_hot)
            value = float(T(simd_sum(dec_fp4_down_routed<K, T>(hw, (const device uint8_t*)hs,
                size_t(slot) * N + n, x + size_t(p) * K, lane, 32))));
    }
} else if (expert < n_hi) {
    value = bg4v3::mv_dot1<RATE_HI, K, N, T>(hi_s, hi_sc, expert, n, lane, x + size_t(p) * K);
} else if (expert - n_hi < n_lo) {
    value = bg4v3::mv_dot1<RATE_LO, K, N, T>(lo_s, lo_sc, expert - n_hi, n, lane, x + size_t(p) * K);
}
if (!lane) part[sg] = value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg && !lane) {
    float s = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 6u; ++j) s += part[j];
    y[size_t(threadgroup_position_in_grid.y) * N + n] = s;
}
// @section short_down_hc
const uint n     = threadgroup_position_in_grid.x;
const uint row_i = threadgroup_position_in_grid.y;
const uint sg    = simdgroup_index_in_threadgroup;
const uint lane  = thread_index_in_simdgroup;
const uint n_hi  = dims[0];
const uint n_lo  = dims[1];
const uint n_hot = dims[2];
threadgroup float part[8];
float value = 0.0f;
if (sg >= 6u) {
    constexpr uint HALF_U = (K / 32u) / 2u;
    const uint u_start = (sg == 6u ? 0u : HALF_U) + lane;
    const uint u_end   = (sg == 6u ? HALF_U : (K / 32u));
    const device uint4* wp = (const device uint4*)(sw + size_t(n) * (K / 4u));
    const device uint8_t* sp = (const device uint8_t*)ss + size_t(n) * (K / 32u);
    const device uint4* xp = (const device uint4*)(sact + size_t(row_i) * K);
    float acc_s = 0.0f;
    for (uint u = u_start; u < u_end; u += 32u) {
        const uint4 q0 = wp[2u * u], q1 = wp[2u * u + 1u];
        const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float d = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 xq = xp[u * 4u + uint(c)];
            const float xf[8] = {dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
            const float4 a_ = dec_up_e4m3x4(qs[2 * c]), b_ = dec_up_e4m3x4(qs[2 * c + 1]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d = fma(xf[i], a_[i], d);
                d = fma(xf[4 + i], b_[i], d);
            }
        }
        const uint e = uint(sp[u]);
        acc_s = fma(as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f, d, acc_s);
    }
    value = simd_sum(acc_s);
} else {
    const uint p = row_i * 6u + sg;
    const uint expert = groups[p * (BM + 4u)];
    if (int(expert) < 0) {
        if constexpr (HOT) {
            const uint slot = ~expert;
            if (slot < n_hot)
                value = float(T(simd_sum(dec_fp4_down_routed<K, T>(hw, (const device uint8_t*)hs,
                    size_t(slot) * N + n, x + size_t(p) * K, lane, 32))));
        }
    } else if (expert < n_hi) {
        value = bg4v3::mv_dot1<RATE_HI, K, N, T>(hi_s, hi_sc, expert, n, lane, x + size_t(p) * K);
    } else if (expert - n_hi < n_lo) {
        value = bg4v3::mv_dot1<RATE_LO, K, N, T>(lo_s, lo_sc, expert - n_hi, n, lane, x + size_t(p) * K);
    }
}
if (!lane) part[sg] = value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg && lane < uint(HC)) {
    const uint h = lane;
    float s = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 6u; ++j) s += part[j];
    s += float(T(part[6] + part[7]));
    const float yv = float(T(s));
    float acc_hc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < uint(HC); ++j)
        acc_hc = metal::fma(comb[(row_i * uint(HC) + j) * uint(HC) + h], float(res[(row_i * uint(HC) + j) * N + n]), acc_hc);
    y[(row_i * uint(HC) + h) * N + n] = T(metal::fma(post[row_i * uint(HC) + h], yv, acc_hc));
}
// @section decode_act
const uint p    = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint col  = threadgroup_position_in_grid.x * 256u;
constexpr uint K = 2304u;
const size_t base = size_t(p) * K + col + lane * 8u;
float v[8] = {};
uint pos = p;
if (p < uint(groups_shape[0])) {
    const auto g = groups + p * (BM + 4u);
    if (int(g[0]) < 0) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) y[base + j] = T(gu[base + j]);
        return;
    }
    pos = g[2];
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        const float val = (CUT && g[1] >= CUT) ?
            bg4v3::swiglu(gu[base + j], gu[base + j + size_t(groups_shape[0]) * K], wts[p]) : gu[base + j];
        v[j] = val * signs[col + lane * 8u + j];
    }
    bg4v3::h256(v, lane);
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) v[j] = float(T(v[j] * (1.0f / 16.0f)));
    if (!CUT || g[1] < CUT) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) y[base + j] = T(v[j]);
        if (!CUT) return;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
    }
}
// @section decode_quant
if (p >= uint(groups_shape[0])) {
    bool cold = false;
    for (uint i = lane; i < uint(groups_shape[0]); i += 32u)
        cold |= int(groups[i * (BM + 4u)]) >= 0;
    if (!simd_any(cold)) return;
}
const size_t off = size_t(pos) * K + col;
bg4v3::quant8(v, xq + off, ascale + off / 128u, lane);
// @section decode_sum
const uint n = thread_position_in_grid.x;
const size_t base = size_t(thread_position_in_grid.y) * 5120u;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j) s += float(dn[base * 6u + j * 5120u + n]);
y[base + n] = s;
// @section decode_sum_hc
const uint n     = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j) s += float(dn[(size_t(row_i) * 6u + j) * 5120u + n]);
s += float(sdn[size_t(row_i) * 5120u + n]);
const float yv = float(T(s));
#pragma unroll
for (uint h = 0; h < uint(HC); ++h) {
    float acc_hc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < uint(HC); ++j)
        acc_hc = metal::fma(comb[(row_i * uint(HC) + j) * uint(HC) + h], float(res[(row_i * uint(HC) + j) * 5120u + n]), acc_hc);
    y[(row_i * uint(HC) + h) * 5120u + n] = T(metal::fma(post[row_i * uint(HC) + h], yv, acc_hc));
}
// @section qmm
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint ti   = threadgroup_position_in_grid.y * 3u;
const uint expert    = tiles[ti];
const int  ms        = int(tiles[ti + 1]);
const int  tile_live = int(tiles[ti + 2]);
constexpr int cols = N;
// @section qmm_wide_core
// Cold BG4v3 TGSG (execution_simdgroup 32x32x128 reading double-buffered tg_w[2][64][128]) with pure INT32 multiply_accumulate.
// PAIRED==0: 128T 64x64; PAIRED==1: 256T 128x64; PAIRED==2: 64T 32x64; PAIRED==3: 256T 256x64 (2x tg_w reuse!).
threadgroup int8_t tg_w[2][64][128];
const int ns_tg = int(threadgroup_position_in_grid.x) * 64;
if (ns_tg >= cols) return;
const uint tid = thread_position_in_threadgroup.x;
if (expert >= nbank[0]) {
    if (tid < 64u) {
        const int col_idx = ns_tg + int(tid);
        if (col_idx < cols) {
            for (int r = 0; r < tile_live; ++r) y[size_t(ms + r) * N + col_idx] = T(0);
        }
    }
    return;
}
constexpr int  Kg = K / 128;
constexpr uint RW = bg4v3::rw_words<RATE>(uint(K));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(K, xq_shape[0]));
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;
const int ns_sg = ns_tg + int(sg_n) * 32;
const int fm = int(((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
const uint kq_c = (lane & 1u) + 2u * ((lane >> 3) & 1u);
const int nb = ns_sg + int(kq_c) * 4;
const size_t first = size_t(expert) * cols;
const device uint* base_s = stream + first * RW;
const uint kq_u = tid & 3u;
const uint r_base = tid >> 2u;
const uint c0_u = bg4v3::C0[kq_u], c1_u = bg4v3::C1[kq_u];
const int ms0 = ms + int(sg_m) * 32;
const int ms1 = ms + 128 + int(sg_m) * 32;
const bool act0 = (ms0 < ms + tile_live);
const bool act1 = (PAIRED == 3) && (ms1 < ms + tile_live);
tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B0(&tg_w[0][0][0], dextents<int, 2>(128, 64));
auto tB_init = B0.template slice<128, 32>(0, int(sg_n) * 32);
auto tA_init = A.template slice<128, 32>(0, ms0);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA_init)>, metal::remove_addrspace_t<decltype(tB_init)>, int32_t>();
auto cT1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA_init)>, metal::remove_addrspace_t<decltype(tB_init)>, int32_t>();
#pragma clang loop unroll(full)
for (int i = 0; i < cT.get_capacity(); ++i) {
    cT[i] = 0;
    if constexpr (PAIRED == 3) cT1[i] = 0;
}

if constexpr (PAIRED == 0) {
    const size_t rc0 = size_t(min(ns_tg + int(r_base), cols - 1));
    const size_t rc1 = size_t(min(ns_tg + int(r_base + 32u), cols - 1));
    const device uint* rp0 = base_s + rc0 * RW;
    const device uint* rp1 = base_s + rc1 * RW;
    uint prev0 = 0u, prev1 = 0u;
    bg4v3::decode_block_g<RATE, uint(K)>(rp0, prev0, 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base][0]) + kq_u);
    bg4v3::decode_block_g<RATE, uint(K)>(rp1, prev1, 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base + 32u][0]) + kq_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < Kg) {
            bg4v3::decode_block_g<RATE, uint(K)>(rp0, prev0, uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base][0]) + kq_u);
            bg4v3::decode_block_g<RATE, uint(K)>(rp1, prev1, uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base + 32u][0]) + kq_u);
        }
        if (act0) {
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tA = A.template slice<128, 32>(g * 128, ms0);
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else if constexpr (PAIRED == 1 || PAIRED == 3) {
    const size_t rc0 = size_t(min(ns_tg + int(r_base), cols - 1));
    const device uint* rp0 = base_s + rc0 * RW;
    uint prev0 = 0u;
    bg4v3::decode_block_g<RATE, uint(K)>(rp0, prev0, 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base][0]) + kq_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < Kg) {
            bg4v3::decode_block_g<RATE, uint(K)>(rp0, prev0, uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base][0]) + kq_u);
        }
        if (act0 || act1) {
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            if (act0) {
                auto tA = A.template slice<128, 32>(g * 128, ms0);
                op.run(tA, tB, cT);
            }
            if constexpr (PAIRED == 3) {
                if (act1) {
                    auto tA1 = A.template slice<128, 32>(g * 128, ms1);
                    op.run(tA1, tB, cT1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else {
    const device uint* rp[4] = {
        base_s + size_t(min(ns_tg + int(r_base + 0u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 16u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 32u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 48u), cols - 1)) * RW,
    };
    uint prev[4] = { 0u, 0u, 0u, 0u };
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; ++u) {
        bg4v3::decode_block_g<RATE, uint(K)>(rp[u], prev[u], 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base + u * 16u][0]) + kq_u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < Kg) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 4u; ++u) {
                bg4v3::decode_block_g<RATE, uint(K)>(rp[u], prev[u], uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base + u * 16u][0]) + kq_u);
            }
        }
        if (act0) {
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tA = A.template slice<128, 32>(g * 128, ms0);
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if ((act0 || act1) && ns_sg < cols) {
    float4 sv0, sv1;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
        sv0[c] = float(srow[first + min(nb + c, cols - 1)]) * bg4v3::unit<RATE>();
        sv1[c] = float(srow[first + min(nb + 16 + c, cols - 1)]) * bg4v3::unit<RATE>();
    }
    if (act0) {
        const float av[4] = {
            ascale[size_t(ms0 + fm)],
            ascale[size_t(ms0 + fm + 8)],
            ascale[size_t(ms0 + fm + 16)],
            ascale[size_t(ms0 + fm + 24)],
        };
        const int live0 = tile_live - int(sg_m) * 32;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int i = k * 4;
            const int nh = (k >> 1) & 1;
            const int mh = (k & 1) + ((k >> 1) & 2);
            const int nn = nb + 16 * nh;
            const int mr = fm + 8 * mh;
            if (mr < live0) {
                const float4 r0 = (av[mh] * (nh ? sv1 : sv0)) * float4(cT[i], cT[i + 1], cT[i + 2], cT[i + 3]);
                if (nn + 4 <= cols) {
                    *(device vec<T, 4>*)(y + size_t(ms0 + mr) * N + nn) = vec<T, 4>(T(r0.x), T(r0.y), T(r0.z), T(r0.w));
                } else {
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) if (nn + c < cols)
                        y[size_t(ms0 + mr) * N + nn + c] = T(r0[c]);
                }
            }
        }
    }
    if constexpr (PAIRED == 3) {
        if (act1) {
            const float av1[4] = {
                ascale[size_t(ms1 + fm)],
                ascale[size_t(ms1 + fm + 8)],
                ascale[size_t(ms1 + fm + 16)],
                ascale[size_t(ms1 + fm + 24)],
            };
            const int live1 = tile_live - (128 + int(sg_m) * 32);
            #pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int i = k * 4;
                const int nh = (k >> 1) & 1;
                const int mh = (k & 1) + ((k >> 1) & 2);
                const int nn = nb + 16 * nh;
                const int mr = fm + 8 * mh;
                if (mr < live1) {
                    const float4 r1 = (av1[mh] * (nh ? sv1 : sv0)) * float4(cT1[i], cT1[i + 1], cT1[i + 2], cT1[i + 3]);
                    if (nn + 4 <= cols) {
                        *(device vec<T, 4>*)(y + size_t(ms1 + mr) * N + nn) = vec<T, 4>(T(r1.x), T(r1.y), T(r1.z), T(r1.w));
                    } else {
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 4; ++c) if (nn + c < cols)
                            y[size_t(ms1 + mr) * N + nn + c] = T(r1[c]);
                    }
                }
            }
        }
    }
}
// @section hot_qmm_i8
// Hot MXFP4 INT8xINT8 TGSG DB full-FP32 (pure-ALU 0xC8643210u unpack, zero spill, exact FP32 accumulation).
// PAIRED==0: 128T (2x2 SG) 64x64; PAIRED==1: 256T (4x2 SG) 128x64; PAIRED==2: 256T (4x2 SG) 256x64 (2x tg_w reuse).
threadgroup int8_t tg_w[2][64][128];
threadgroup float  tg_ws[2][64];
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint tid  = thread_position_in_threadgroup.x;
const uint ti   = threadgroup_position_in_grid.y * 3u;
const uint expert    = tiles[ti];
const int  ms        = int(tiles[ti + 1]);
const int  tile_live = int(tiles[ti + 2]);
constexpr int cols = N;
const int ns_tg = int(threadgroup_position_in_grid.x) * 64;
if (ns_tg >= cols) return;
if (expert >= nbank[0]) {
    if (tid < 64u) {
        const int col_idx = ns_tg + int(tid);
        if (col_idx < cols) {
            for (int r = 0; r < tile_live; ++r) y[size_t(ms + r) * N + col_idx] = T(0);
        }
    }
    return;
}
constexpr int Kg = K / 128;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(K, xq_shape[0]));
const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;
const int ns_sg = ns_tg + int(sg_n) * 32;
const int fm = int(((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
const uint kq_c = (lane & 1u) + 2u * ((lane >> 3) & 1u);
const int nb = ns_sg + int(kq_c) * 4;
const int nb_loc = int(sg_n) * 32 + int(kq_c) * 4;
const size_t first = size_t(expert) * cols;
const int ms0 = ms + int(sg_m) * 32;
const int ms1 = ms + 128 + int(sg_m) * 32;
const bool act0 = (ms0 < ms + tile_live);
const bool act1 = (PAIRED == 2) && (ms1 < ms + tile_live);
float4 acc[8] = {};
float4 acc1[8] = {};

if constexpr (PAIRED == 0) {
    const uint r_loc = tid >> 1u;
    const uint h_loc = tid & 1u;
    const size_t row_idx = first + size_t(min(ns_tg + int(r_loc), cols - 1));
    const device uint4* wp = (const device uint4*)(hw + row_idx * (K / 8u));
    const device uchar4* sp = (const device uchar4*)((const device uint8_t*)hs + row_idx * (K / 32u));
    {
        const uchar4 e4 = sp[0];
        const uint e0 = e4.x, e1 = e4.y, e2 = e4.z, e3 = e4.w;
        const uint emax = max(max(e0, e1), max(e2, e3));
        if (h_loc == 0u) tg_ws[0][r_loc] = as_type<float>(emax == 0u ? 0x400000u : (emax << 23)) * 0.0625f;
        const uint4 qa = wp[2u * h_loc], qb = wp[2u * h_loc + 1u];
        const uint da = min(emax - (h_loc ? e2 : e0), 7u);
        const uint db = min(emax - (h_loc ? e3 : e1), 7u);
        threadgroup uint2* tg_dst = (threadgroup uint2*)(&tg_w[0][r_loc][h_loc * 64u]);
        tg_dst[0] = bg4v3::fp4_u32_to_i8x8(qa.x, da); tg_dst[1] = bg4v3::fp4_u32_to_i8x8(qa.y, da);
        tg_dst[2] = bg4v3::fp4_u32_to_i8x8(qa.z, da); tg_dst[3] = bg4v3::fp4_u32_to_i8x8(qa.w, da);
        tg_dst[4] = bg4v3::fp4_u32_to_i8x8(qb.x, db); tg_dst[5] = bg4v3::fp4_u32_to_i8x8(qb.y, db);
        tg_dst[6] = bg4v3::fp4_u32_to_i8x8(qb.z, db); tg_dst[7] = bg4v3::fp4_u32_to_i8x8(qb.w, db);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < Kg) {
            const uchar4 e4 = sp[g + 1];
            const uint e0 = e4.x, e1 = e4.y, e2 = e4.z, e3 = e4.w;
            const uint emax = max(max(e0, e1), max(e2, e3));
            if (h_loc == 0u) tg_ws[nxt][r_loc] = as_type<float>(emax == 0u ? 0x400000u : (emax << 23)) * 0.0625f;
            const uint4 qa = wp[4u * uint(g + 1) + 2u * h_loc];
            const uint4 qb = wp[4u * uint(g + 1) + 2u * h_loc + 1u];
            const uint da = min(emax - (h_loc ? e2 : e0), 7u);
            const uint db = min(emax - (h_loc ? e3 : e1), 7u);
            threadgroup uint2* tg_dst = (threadgroup uint2*)(&tg_w[nxt][r_loc][h_loc * 64u]);
            tg_dst[0] = bg4v3::fp4_u32_to_i8x8(qa.x, da); tg_dst[1] = bg4v3::fp4_u32_to_i8x8(qa.y, da);
            tg_dst[2] = bg4v3::fp4_u32_to_i8x8(qa.z, da); tg_dst[3] = bg4v3::fp4_u32_to_i8x8(qa.w, da);
            tg_dst[4] = bg4v3::fp4_u32_to_i8x8(qb.x, db); tg_dst[5] = bg4v3::fp4_u32_to_i8x8(qb.y, db);
            tg_dst[6] = bg4v3::fp4_u32_to_i8x8(qb.z, db); tg_dst[7] = bg4v3::fp4_u32_to_i8x8(qb.w, db);
        }
        if (act0) {
            const float4 ws0 = float4(tg_ws[cur][nb_loc], tg_ws[cur][nb_loc + 1], tg_ws[cur][nb_loc + 2], tg_ws[cur][nb_loc + 3]);
            const float4 ws1 = float4(tg_ws[cur][nb_loc + 16], tg_ws[cur][nb_loc + 17], tg_ws[cur][nb_loc + 18], tg_ws[cur][nb_loc + 19]);
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tA = A.template slice<128, 32>(g * 128, ms0);
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            auto cT = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, int32_t>();
            op.run(tA, tB, cT);
            const float av[4] = {
                ascale[size_t(ms0 + fm)      * Kg + g],
                ascale[size_t(ms0 + fm + 8)  * Kg + g],
                ascale[size_t(ms0 + fm + 16) * Kg + g],
                ascale[size_t(ms0 + fm + 24) * Kg + g],
            };
            #pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int i = k * 4, nh = (k >> 1) & 1, mh = (k & 1) + ((k >> 1) & 2);
                acc[k] = fma(av[mh] * (nh ? ws1 : ws0), float4(cT[i], cT[i + 1], cT[i + 2], cT[i + 3]), acc[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else {
    const uint r_loc = tid >> 2u;
    const uint b_loc = tid & 3u;
    const size_t row_idx = first + size_t(min(ns_tg + int(r_loc), cols - 1));
    const device uint4* wp = (const device uint4*)(hw + row_idx * (K / 8u));
    const device uchar4* sp = (const device uchar4*)((const device uint8_t*)hs + row_idx * (K / 32u));
    {
        const uchar4 e4 = sp[0];
        const uint emax = max(max(uint(e4.x), uint(e4.y)), max(uint(e4.z), uint(e4.w)));
        if (b_loc == 0u) tg_ws[0][r_loc] = as_type<float>(emax == 0u ? 0x400000u : (emax << 23)) * 0.0625f;
        const uint eb = (b_loc == 0u) ? e4.x : ((b_loc == 1u) ? e4.y : ((b_loc == 2u) ? e4.z : e4.w));
        const uint d = min(emax - eb, 7u);
        const uint4 q = wp[b_loc];
        threadgroup uint2* tg_dst = (threadgroup uint2*)(&tg_w[0][r_loc][b_loc * 32u]);
        tg_dst[0] = bg4v3::fp4_u32_to_i8x8(q.x, d); tg_dst[1] = bg4v3::fp4_u32_to_i8x8(q.y, d);
        tg_dst[2] = bg4v3::fp4_u32_to_i8x8(q.z, d); tg_dst[3] = bg4v3::fp4_u32_to_i8x8(q.w, d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < Kg) {
            const uchar4 e4 = sp[g + 1];
            const uint emax = max(max(uint(e4.x), uint(e4.y)), max(uint(e4.z), uint(e4.w)));
            if (b_loc == 0u) tg_ws[nxt][r_loc] = as_type<float>(emax == 0u ? 0x400000u : (emax << 23)) * 0.0625f;
            const uint eb = (b_loc == 0u) ? e4.x : ((b_loc == 1u) ? e4.y : ((b_loc == 2u) ? e4.z : e4.w));
            const uint d = min(emax - eb, 7u);
            const uint4 q = wp[4u * uint(g + 1) + b_loc];
            threadgroup uint2* tg_dst = (threadgroup uint2*)(&tg_w[nxt][r_loc][b_loc * 32u]);
            tg_dst[0] = bg4v3::fp4_u32_to_i8x8(q.x, d); tg_dst[1] = bg4v3::fp4_u32_to_i8x8(q.y, d);
            tg_dst[2] = bg4v3::fp4_u32_to_i8x8(q.z, d); tg_dst[3] = bg4v3::fp4_u32_to_i8x8(q.w, d);
        }
        if (act0 || act1) {
            const float4 ws0 = float4(tg_ws[cur][nb_loc], tg_ws[cur][nb_loc + 1], tg_ws[cur][nb_loc + 2], tg_ws[cur][nb_loc + 3]);
            const float4 ws1 = float4(tg_ws[cur][nb_loc + 16], tg_ws[cur][nb_loc + 17], tg_ws[cur][nb_loc + 18], tg_ws[cur][nb_loc + 19]);
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            if (act0) {
                auto tA = A.template slice<128, 32>(g * 128, ms0);
                auto cT = op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, int32_t>();
                op.run(tA, tB, cT);
                const float av[4] = {
                    ascale[size_t(ms0 + fm)      * Kg + g],
                    ascale[size_t(ms0 + fm + 8)  * Kg + g],
                    ascale[size_t(ms0 + fm + 16) * Kg + g],
                    ascale[size_t(ms0 + fm + 24) * Kg + g],
                };
                #pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    const int i = k * 4, nh = (k >> 1) & 1, mh = (k & 1) + ((k >> 1) & 2);
                    acc[k] = fma(av[mh] * (nh ? ws1 : ws0), float4(cT[i], cT[i + 1], cT[i + 2], cT[i + 3]), acc[k]);
                }
            }
            if constexpr (PAIRED == 2) {
                if (act1) {
                    auto tA1 = A.template slice<128, 32>(g * 128, ms1);
                    auto cT1 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(tA1)>, metal::remove_addrspace_t<decltype(tB)>, int32_t>();
                    op.run(tA1, tB, cT1);
                    const float av1[4] = {
                        ascale[size_t(ms1 + fm)      * Kg + g],
                        ascale[size_t(ms1 + fm + 8)  * Kg + g],
                        ascale[size_t(ms1 + fm + 16) * Kg + g],
                        ascale[size_t(ms1 + fm + 24) * Kg + g],
                    };
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < 8; ++k) {
                        const int i = k * 4, nh = (k >> 1) & 1, mh = (k & 1) + ((k >> 1) & 2);
                        acc1[k] = fma(av1[mh] * (nh ? ws1 : ws0), float4(cT1[i], cT1[i + 1], cT1[i + 2], cT1[i + 3]), acc1[k]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (act0 && ns_sg < cols) {
    const int live0 = tile_live - int(sg_m) * 32;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int nh = (k >> 1) & 1;
        const int mh = (k & 1) + ((k >> 1) & 2);
        const int nn = nb + 16 * nh;
        const int mr = fm + 8 * mh;
        if (mr < live0) {
            if (nn + 4 <= cols) {
                *(device vec<T, 4>*)(y + size_t(ms0 + mr) * N + nn) = vec<T, 4>(T(acc[k].x), T(acc[k].y), T(acc[k].z), T(acc[k].w));
            } else {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) if (nn + c < cols)
                    y[size_t(ms0 + mr) * N + nn + c] = T(acc[k][c]);
            }
        }
    }
}
if constexpr (PAIRED == 2) {
    if (act1 && ns_sg < cols) {
        const int live1 = tile_live - (128 + int(sg_m) * 32);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int nh = (k >> 1) & 1;
            const int mh = (k & 1) + ((k >> 1) & 2);
            const int nn = nb + 16 * nh;
            const int mr = fm + 8 * mh;
            if (mr < live1) {
                if (nn + 4 <= cols) {
                    *(device vec<T, 4>*)(y + size_t(ms1 + mr) * N + nn) = vec<T, 4>(T(acc1[k].x), T(acc1[k].y), T(acc1[k].z), T(acc1[k].w));
                } else {
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) if (nn + c < cols)
                        y[size_t(ms1 + mr) * N + nn + c] = T(acc1[k][c]);
                }
            }
        }
    }
}
// @section wide_reduce
const uint col   = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
const size_t base = size_t(row_i) * 6u;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j)
    s += float(joined[size_t(inv[base + j]) * 5120u + col]);
y[size_t(row_i) * 5120u + col] = s;
// @section wide_reduce_3
// Direct 3-bank (Hot / HI / LO) inverse-permuted 6-expert reduction (+ optional shared add) without sc.concat.
const uint col   = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
const uint e0    = bounds[0];
const uint e1    = bounds[1];
const size_t base = size_t(row_i) * 6u;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j) {
    const uint idx = inv[base + j];
    if (idx < e0) {
        s += float(p0[size_t(idx) * 5120u + col]);
    } else if (idx < e1) {
        s += float(p1[size_t(idx - e0) * 5120u + col]);
    } else {
        s += float(p2[size_t(idx - e1) * 5120u + col]);
    }
}
if constexpr (HAS_SH != 0) {
    s += float(sh[size_t(row_i) * 5120u + col]);
}
bg4v3::store_f32(y, size_t(row_i) * 5120u + col, s);
// @section wide_reduce_3_hc
// Fused vectorized (vec4) 3-bank MoE combine + shared add + HC expand (eliminates y intermediate & scalar hcExpand).
const uint col4  = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
constexpr uint D4 = 5120u / 4u;
const uint e0    = bounds[0];
const uint e1    = bounds[1];
const size_t base = size_t(row_i) * 6u;
const device vec<T, 4>* p0v = (const device vec<T, 4>*)p0;
const device vec<T, 4>* p1v = (const device vec<T, 4>*)p1;
const device vec<T, 4>* p2v = (const device vec<T, 4>*)p2;
const device vec<T, 4>* shv = (const device vec<T, 4>*)sh;
const device vec<T, 4>* rsv = (const device vec<T, 4>*)res;
device vec<T, 4>* yv_out    = (device vec<T, 4>*)y;
float4 s = float4(0.0f);
#pragma unroll
for (uint j = 0u; j < 6u; ++j) {
    const uint idx = inv[base + j];
    if (idx < e0) {
        s += float4(p0v[size_t(idx) * D4 + col4]);
    } else if (idx < e1) {
        s += float4(p1v[size_t(idx - e0) * D4 + col4]);
    } else {
        s += float4(p2v[size_t(idx - e1) * D4 + col4]);
    }
}
s += float4(shv[size_t(row_i) * D4 + col4]);
const float4 y_f = float4(vec<T, 4>(T(s.x), T(s.y), T(s.z), T(s.w)));
float4 sv[HC];
#pragma unroll
for (uint j = 0u; j < uint(HC); ++j) {
    sv[j] = float4(rsv[(size_t(row_i) * uint(HC) + j) * D4 + col4]);
}
#pragma unroll
for (uint h = 0u; h < uint(HC); ++h) {
    float4 acc_hc = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < uint(HC); ++j) {
        acc_hc = fma(comb[(size_t(row_i) * uint(HC) + j) * uint(HC) + h], sv[j], acc_hc);
    }
    const float4 o = fma(post[size_t(row_i) * uint(HC) + h], y_f, acc_hc);
    yv_out[(size_t(row_i) * uint(HC) + h) * D4 + col4] = vec<T, 4>(T(o.x), T(o.y), T(o.z), T(o.w));
}
// @section wide_reduce_1_hc
// Fused vectorized (vec4) 1-bank (Layer 0 native MXFP4) MoE combine + shared add + HC expand.
const uint col4  = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
constexpr uint D4 = 5120u / 4u;
const size_t base = size_t(row_i) * 6u;
const device vec<T, 4>* p0v = (const device vec<T, 4>*)p0;
const device vec<T, 4>* shv = (const device vec<T, 4>*)sh;
const device vec<T, 4>* rsv = (const device vec<T, 4>*)res;
device vec<T, 4>* yv_out    = (device vec<T, 4>*)y;
float4 s = float4(0.0f);
#pragma unroll
for (uint j = 0u; j < 6u; ++j) {
    s += float4(p0v[size_t(inv[base + j]) * D4 + col4]);
}
s += float4(shv[size_t(row_i) * D4 + col4]);
const float4 y_f = float4(vec<T, 4>(T(s.x), T(s.y), T(s.z), T(s.w)));
float4 sv[HC];
#pragma unroll
for (uint j = 0u; j < uint(HC); ++j) {
    sv[j] = float4(rsv[(size_t(row_i) * uint(HC) + j) * D4 + col4]);
}
#pragma unroll
for (uint h = 0u; h < uint(HC); ++h) {
    float4 acc_hc = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < uint(HC); ++j) {
        acc_hc = fma(comb[(size_t(row_i) * uint(HC) + j) * uint(HC) + h], sv[j], acc_hc);
    }
    const float4 o = fma(post[size_t(row_i) * uint(HC) + h], y_f, acc_hc);
    yv_out[(size_t(row_i) * uint(HC) + h) * D4 + col4] = vec<T, 4>(T(o.x), T(o.y), T(o.z), T(o.w));
}
// @section bg4_hc_ss_norm
// Single-pass stream RMS + HC mix scaling (from NAX matmul dots) + collapse & RMSNorm (1 read of x, 0 re-read of h_out).
const uint l    = threadgroup_position_in_grid.y;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
constexpr uint D = 5120u;
constexpr uint HC_N = 4u;
constexpr uint MIX_N = 24u;
constexpr uint TG_N = 512u;
constexpr uint NREG = D / TG_N; // 10
float cp[HC_N];
#pragma unroll
for (uint j = 0u; j < HC_N; ++j) cp[j] = cpre[size_t(l) * HC_N + j];
float hb_reg[NREG];
float ss_x = 0.0f, ss_h = 0.0f;
#pragma unroll
for (uint k = 0u; k < NREG; ++k) {
    const uint d = tid + k * TG_N;
    float h = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < HC_N; ++j) {
        const float xv = float(x[(size_t(l) * HC_N + j) * D + d]);
        ss_x = fma(xv, xv, ss_x);
        h = fma(cp[j], xv, h);
    }
    const T hb = T(h);
    const float hf = float(hb);
    hb_reg[k] = hf;
    ss_h = fma(hf, hf, ss_h);
}
threadgroup float ts_x[TG_N / 32u], ts_h[TG_N / 32u];
const float sx = simd_sum(ss_x);
const float sh = simd_sum(ss_h);
if (lane == 0u) { ts_x[sg] = sx; ts_h[sg] = sh; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_x = 0.0f, tot_h = 0.0f;
#pragma unroll
for (uint g = 0u; g < TG_N / 32u; ++g) { tot_x += ts_x[g]; tot_h += ts_h[g]; }
const float inv_x = metal::precise::rsqrt(tot_x / float(HC_N * D) + eps[0]);
const float inv_h = metal::precise::rsqrt(tot_h / float(D) + eps[0]);
if (tid < MIX_N) {
    z[size_t(l) * MIX_N + tid] = float(dots[size_t(l) * MIX_N + tid]) * inv_x * scale[tid] + base[tid];
}
#pragma unroll
for (uint k = 0u; k < NREG; ++k) {
    const uint d = tid + k * TG_N;
    h_out[size_t(l) * D + d] = w[d] * T(hb_reg[k] * inv_h);
}
// @section bg4_hc_expand_norm_ss
// Fused HC expand + collapse & RMSNorm + exact inv_rms(x1) for zero-read NAX hc_mix.
const uint l    = threadgroup_position_in_grid.y;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
constexpr uint D = 5120u;
constexpr uint HC_N = 4u;
constexpr uint TG_N = 512u;
constexpr uint NREG = D / TG_N; // 10
const auto pr = post + size_t(l) * HC_N;
const auto cb = comb + size_t(l) * HC_N * HC_N;
float cp[HC_N];
#pragma unroll
for (uint j = 0u; j < HC_N; ++j) cp[j] = cpre[size_t(l) * HC_N + j];
float hb_reg[NREG];
float ss_x1 = 0.0f, ss_h = 0.0f;
#pragma unroll
for (uint k = 0u; k < NREG; ++k) {
    const uint d = tid + k * TG_N;
    const float xv = float(y[size_t(l) * D + d]);
    float sv[HC_N];
    #pragma unroll
    for (uint j = 0u; j < HC_N; ++j) sv[j] = float(res[(size_t(l) * HC_N + j) * D + d]);
    float h = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_N; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < HC_N; ++j) acc = fma(cb[j * HC_N + i], sv[j], acc);
        const T o = T(fma(pr[i], xv, acc));
        x1[(size_t(l) * HC_N + i) * D + d] = o;
        const float of = float(o);
        ss_x1 = fma(of, of, ss_x1);
        h = fma(cp[i], of, h);
    }
    const T hb = T(h);
    const float hf = float(hb);
    hb_reg[k] = hf;
    ss_h = fma(hf, hf, ss_h);
}
threadgroup float ts_x1[TG_N / 32u], ts_h[TG_N / 32u];
const float sx1 = simd_sum(ss_x1);
const float sh = simd_sum(ss_h);
if (lane == 0u) { ts_x1[sg] = sx1; ts_h[sg] = sh; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot_x1 = 0.0f, tot_h = 0.0f;
#pragma unroll
for (uint g = 0u; g < TG_N / 32u; ++g) { tot_x1 += ts_x1[g]; tot_h += ts_h[g]; }
const float inv_x1_val = metal::precise::rsqrt(tot_x1 / float(HC_N * D) + eps[0]);
const float inv_h = metal::precise::rsqrt(tot_h / float(D) + eps[0]);
if (tid == 0u) inv_x1[l] = inv_x1_val;
#pragma unroll
for (uint k = 0u; k < NREG; ++k) {
    const uint d = tid + k * TG_N;
    h_out[size_t(l) * D + d] = w[d] * T(hb_reg[k] * inv_h);
}
// @section bg4_hc_mix_scale
// Tiny epilogue: z[l, m] = float(dots[l, m]) * inv_x1[l] * scale[m] + base[m] (32T, 1 row/TG).
const uint l    = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
if (lane < 24u) {
    z[size_t(l) * 24u + lane] = float(dots[size_t(l) * 24u + lane]) * inv_x1[l] * scale[lane] + base[lane];
}
// @section ffn_shared_proj
if (threadgroup_position_in_grid.y < uint(POFF)) {
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    constexpr uint NC = GU ? 2u : 4u;
    const uint c_in_sg = lane & (NC - 1u);
    const uint u_lane  = lane >> (GU ? 1u : 2u);
    const uint n = threadgroup_position_in_grid.x * (4u * NC) + sg * NC + c_in_sg;
    if (n >= uint(N)) return;
    const uint r0 = threadgroup_position_in_grid.y * uint(SH_PASS);
    if constexpr (GU) {
        constexpr uint NU = K / 32u;
        const device uint4* w0p = (const device uint4*)(sw + size_t(n) * (K / 4u));
        const device uint4* w1p = (const device uint4*)(sw + size_t(n + N) * (K / 4u));
        const device uint8_t* s0p = (const device uint8_t*)ss + size_t(n) * NU;
        const device uint8_t* s1p = (const device uint8_t*)ss + size_t(n + N) * NU;
        const uint n_rows = uint(src_shape[0]);
        if (r0 >= n_rows) return;
        if constexpr (SH_PASS == 1u) {
            const device uint4* xp0 = (const device uint4*)src;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint u = u_lane; u < NU; u += 16u) {
                const uint4 q0a = w0p[2u * u], q0b = w0p[2u * u + 1u];
                const uint4 q1a = w1p[2u * u], q1b = w1p[2u * u + 1u];
                const uint e0 = uint(s0p[u]), e1 = uint(s1p[u]);
                const float f0 = as_type<float>(e0 == 0u ? 0x400000u : (e0 << 23)) * 256.0f;
                const float f1 = as_type<float>(e1 == 0u ? 0x400000u : (e1 << 23)) * 256.0f;
                const uint qs0[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
                const uint qs1[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const uint4 xq = xp0[u * 4u + c];
                    const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                    const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                    d0 += dot(x0, dec_up_e4m3x4(qs0[2u * c])) + dot(x1, dec_up_e4m3x4(qs0[2u * c + 1u]));
                    d1 += dot(x0, dec_up_e4m3x4(qs1[2u * c])) + dot(x1, dec_up_e4m3x4(qs1[2u * c + 1u]));
                }
                acc0 = fma(f0, d0, acc0);
                acc1 = fma(f1, d1, acc1);
            }
            acc0 += simd_shuffle_xor(acc0, 16u); acc0 += simd_shuffle_xor(acc0, 8u); acc0 += simd_shuffle_xor(acc0, 4u); acc0 += simd_shuffle_xor(acc0, 2u);
            acc1 += simd_shuffle_xor(acc1, 16u); acc1 += simd_shuffle_xor(acc1, 8u); acc1 += simd_shuffle_xor(acc1, 4u); acc1 += simd_shuffle_xor(acc1, 2u);
            if (u_lane == 0u) s_out[n] = dec_up_act<T>(acc0, acc1, 10.0f, 1.0f);
            return;
        }
        if constexpr (SH_PASS > 1u) {
            const uint cnt = min(uint(SH_PASS), n_rows - r0);
            const device uint4* xp[SH_PASS];
            #pragma unroll
            for (uint ri = 0u; ri < uint(SH_PASS); ++ri) xp[ri] = (const device uint4*)(src + size_t(r0 + (ri < cnt ? ri : 0u)) * K);
            float acc0[SH_PASS] = {};
            for (uint u = u_lane; u < NU; u += 16u) {
                const uint4 q0a = w0p[2u * u], q0b = w0p[2u * u + 1u];
                const uint e0 = uint(s0p[u]);
                const float f0 = as_type<float>(e0 == 0u ? 0x400000u : (e0 << 23)) * 256.0f;
                const uint qs0[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
                float d0[SH_PASS] = {};
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const float4 w0l = dec_up_e4m3x4(qs0[2u * c]), w0h = dec_up_e4m3x4(qs0[2u * c + 1u]);
                    const uint xoff = u * 4u + c;
                    #pragma unroll
                    for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
                        const uint4 xq = xp[ri][xoff];
                        const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                        const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                        d0[ri] += dot(x0, w0l) + dot(x1, w0h);
                    }
                }
                #pragma unroll
                for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) acc0[ri] = fma(f0, d0[ri], acc0[ri]);
            }
            #pragma unroll
            for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
                acc0[ri] += simd_shuffle_xor(acc0[ri], 16u); acc0[ri] += simd_shuffle_xor(acc0[ri], 8u);
                acc0[ri] += simd_shuffle_xor(acc0[ri], 4u);  acc0[ri] += simd_shuffle_xor(acc0[ri], 2u);
            }
            float acc1[SH_PASS] = {};
            for (uint u = u_lane; u < NU; u += 16u) {
                const uint4 q1a = w1p[2u * u], q1b = w1p[2u * u + 1u];
                const uint e1 = uint(s1p[u]);
                const float f1 = as_type<float>(e1 == 0u ? 0x400000u : (e1 << 23)) * 256.0f;
                const uint qs1[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};
                float d1[SH_PASS] = {};
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    const float4 w1l = dec_up_e4m3x4(qs1[2u * c]), w1h = dec_up_e4m3x4(qs1[2u * c + 1u]);
                    const uint xoff = u * 4u + c;
                    #pragma unroll
                    for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
                        const uint4 xq = xp[ri][xoff];
                        const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                        const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                        d1[ri] += dot(x0, w1l) + dot(x1, w1h);
                    }
                }
                #pragma unroll
                for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) acc1[ri] = fma(f1, d1[ri], acc1[ri]);
            }
            #pragma unroll
            for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
                float u_ = acc1[ri];
                u_ += simd_shuffle_xor(u_, 16u); u_ += simd_shuffle_xor(u_, 8u);
                u_ += simd_shuffle_xor(u_, 4u);  u_ += simd_shuffle_xor(u_, 2u);
                if (u_lane == 0u) s_out[size_t(r0 + ri) * N + n] = dec_up_act<T>(acc0[ri], u_, 10.0f, 1.0f);
            }
        }
    } else {
        constexpr uint NU = K / 32u;
        const device uint4* wp = (const device uint4*)(sw + size_t(n) * (K / 4u));
        const device uint8_t* sp = (const device uint8_t*)ss + size_t(n) * NU;
        const uint n_rows = uint(s_in_shape[0]);
        if (r0 >= n_rows) return;
        const uint cnt = min(uint(SH_PASS), n_rows - r0);
        const device uint4* xp[SH_PASS];
        #pragma unroll
        for (uint ri = 0u; ri < uint(SH_PASS); ++ri) xp[ri] = (const device uint4*)(s_in + size_t(r0 + (ri < cnt ? ri : 0u)) * K);
        float acc[SH_PASS] = {};
        for (uint u = u_lane; u < NU; u += 8u) {
            const uint4 q0 = wp[2u * u], q1 = wp[2u * u + 1u];
            const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const uint e = uint(sp[u]);
            const float f = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
            float d[SH_PASS] = {};
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float4 wa = dec_up_e4m3x4(qs[2u * c]), wb = dec_up_e4m3x4(qs[2u * c + 1u]);
                const uint xoff = u * 4u + c;
                #pragma unroll
                for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
                    const uint4 xq = xp[ri][xoff];
                    const float4 x0 = float4(as_type<vec<T, 4>>(uint2(xq.x, xq.y)));
                    const float4 x1 = float4(as_type<vec<T, 4>>(uint2(xq.z, xq.w)));
                    d[ri] += dot(x0, wa) + dot(x1, wb);
                }
            }
            #pragma unroll
            for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) acc[ri] = fma(f, d[ri], acc[ri]);
        }
        #pragma unroll
        for (uint ri = 0u; ri < uint(SH_PASS); ++ri) if (ri < cnt) {
            float s_ = acc[ri];
            s_ += simd_shuffle_xor(s_, 16u); s_ += simd_shuffle_xor(s_, 8u); s_ += simd_shuffle_xor(s_, 4u);
            if (u_lane == 0u) s_out[size_t(r0 + ri) * N + n] = T(s_);
        }
    }
    return;
}
// @section bg4_dense_quant_x_a8
// Dense spine RHT-256 + per-row INT8 quantization (256T/row, K<=8192 in regs, 32 B TG, +M_pad zero rows).
threadgroup float tg_max[8];
const uint row  = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint M    = uint(x_shape[0]);
const uint K    = uint(x_shape[1]);
const uint NB   = K >> 8u;
if (row >= M) {
    const uint tid = thread_position_in_threadgroup.x;
    device uint2* dst = (device uint2*)(xq + size_t(row) * K);
    for (uint i = tid; i < (K >> 3u); i += 256u) dst[i] = uint2(0u);
    if (tid == 0u) ascale[row] = 0.0f;
    return;
}
float buf[4][8];
float lmax = 0.0f;
#pragma clang loop unroll(full)
for (uint t = 0u; t < 4u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + size_t(row) * K + k0);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        buf[t][0] = x0.x * bg4v3::rht256_sign(k0 + 0u); buf[t][1] = x0.y * bg4v3::rht256_sign(k0 + 1u);
        buf[t][2] = x0.z * bg4v3::rht256_sign(k0 + 2u); buf[t][3] = x0.w * bg4v3::rht256_sign(k0 + 3u);
        buf[t][4] = x1.x * bg4v3::rht256_sign(k0 + 4u); buf[t][5] = x1.y * bg4v3::rht256_sign(k0 + 5u);
        buf[t][6] = x1.z * bg4v3::rht256_sign(k0 + 6u); buf[t][7] = x1.w * bg4v3::rht256_sign(k0 + 7u);
        bg4v3::h256(buf[t], lane);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[t][j]));
    }
}
const float smax = simd_max(lmax);
if (lane == 0u) tg_max[sg] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = tg_max[0];
#pragma unroll
for (uint g = 1u; g < 8u; ++g) rmax = max(rmax, tg_max[g]);
const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
const float inv_s = 1.0f / s;
if (sg == 0u && lane == 0u) ascale[row] = s * (1.0f / 16.0f);
#pragma clang loop unroll(full)
for (uint t = 0u; t < 4u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const char4 c0 = char4(
            int8_t(clamp(rint(buf[t][0] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][1] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][2] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][3] * inv_s), -127.0f, 127.0f)));
        const char4 c1 = char4(
            int8_t(clamp(rint(buf[t][4] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][5] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][6] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][7] * inv_s), -127.0f, 127.0f)));
        *(device uint2*)(xq + size_t(row) * K + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    }
}
// @section bg4_mxfp8_pack_i8
// One-shot MXFP8 -> RHT-256 + per-row INT8 packer (256T/row, K<=8192 in regs, 32 B TG, +N_pad zero rows).
threadgroup float tg_max[8];
const uint row  = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint N    = uint(w_shape[0]);
const uint kw   = uint(w_shape[1]);
const uint K    = kw << 2u;
const uint ks   = uint(s_shape[1]);
const uint NB   = K >> 8u;
if (row >= N) {
    const uint tid = thread_position_in_threadgroup.x;
    device uint2* dst = (device uint2*)(wq + size_t(row) * K);
    for (uint i = tid; i < (K >> 3u); i += 256u) dst[i] = uint2(0u);
    if (tid == 0u) wsc[row] = 0.0f;
    return;
}
float buf[4][8];
float lmax = 0.0f;
const device uint2* wp = (const device uint2*)(w + size_t(row) * kw);
const device uint8_t* sp = (const device uint8_t*)(s + size_t(row) * ks);
#pragma clang loop unroll(full)
for (uint t = 0u; t < 4u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const uint e = uint(sp[(b << 3u) + (lane >> 2u)]);
        const float sf = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
        const uint2 ww = wp[(b << 5u) + lane];
        const float4 w0 = bg4v3::e4m3x4_to_f4(ww.x) * sf;
        const float4 w1 = bg4v3::e4m3x4_to_f4(ww.y) * sf;
        buf[t][0] = w0.x * bg4v3::rht256_sign(k0 + 0u); buf[t][1] = w0.y * bg4v3::rht256_sign(k0 + 1u);
        buf[t][2] = w0.z * bg4v3::rht256_sign(k0 + 2u); buf[t][3] = w0.w * bg4v3::rht256_sign(k0 + 3u);
        buf[t][4] = w1.x * bg4v3::rht256_sign(k0 + 4u); buf[t][5] = w1.y * bg4v3::rht256_sign(k0 + 5u);
        buf[t][6] = w1.z * bg4v3::rht256_sign(k0 + 6u); buf[t][7] = w1.w * bg4v3::rht256_sign(k0 + 7u);
        bg4v3::h256(buf[t], lane);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[t][j]));
    }
}
const float smax = simd_max(lmax);
if (lane == 0u) tg_max[sg] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = tg_max[0];
#pragma unroll
for (uint g = 1u; g < 8u; ++g) rmax = max(rmax, tg_max[g]);
const float sc = max(rmax * (1.0f / 127.0f), 1.0e-20f);
const float inv_s = 1.0f / sc;
if (sg == 0u && lane == 0u) wsc[row] = sc * (1.0f / 16.0f);
#pragma clang loop unroll(full)
for (uint t = 0u; t < 4u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const char4 c0 = char4(
            int8_t(clamp(rint(buf[t][0] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][1] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][2] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][3] * inv_s), -127.0f, 127.0f)));
        const char4 c1 = char4(
            int8_t(clamp(rint(buf[t][4] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][5] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][6] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][7] * inv_s), -127.0f, 127.0f)));
        *(device uint2*)(wq + size_t(row) * K + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    }
}
// @section bg4_dense_qmm_i8
// Dense spine execution_simdgroups<8> 128x128 dynamic_extent INT8xINT8->INT32 NAX GEMM + cOut.store (172-231 TOP/s!).
const int m0 = int(threadgroup_position_in_grid.y) * 128;
const int n0 = int(threadgroup_position_in_grid.x) * 128;
const int M  = int(meta[0]);
const int N  = int(meta[1]);
const int K  = int(xq_shape[1]);
const int M_pad = int(xq_shape[0]);
const int N_pad = int(wq_shape[0]);
if (m0 >= M || n0 >= N) return;
threadgroup float tg_a[128];
threadgroup float tg_w[128];
const uint tid = thread_position_in_threadgroup.x;
if (tid < 128u) {
    tg_a[tid] = (m0 + int(tid) < M) ? ascale[m0 + int(tid)] : 0.0f;
} else {
    const uint j = tid - 128u;
    tg_w[j] = (n0 + int(j) < N) ? wsc[n0 + int(j)] : 0.0f;
}
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    128, 128, dynamic_extent,
    false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A((device int8_t*)xq, dextents<int, 2>(K, M_pad));
tensor<device int8_t, dextents<int, 2>, tensor_inline> B((device int8_t*)wq, dextents<int, 2>(K, N_pad));
auto tA = A.template slice<dynamic_extent, 128>(0, m0);
auto tB = B.template slice<dynamic_extent, 128>(0, n0);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, int32_t>();
op.run(tA, tB, cT);
threadgroup_barrier(mem_flags::mem_threadgroup);
auto cOut = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, T>();
#pragma clang loop unroll(full)
for (int i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        cOut[i] = T(float(cT[i]) * tg_a[int(idx[1])] * tg_w[int(idx[0])]);
    }
}
if (m0 + 128 <= M && n0 + 128 <= N) {
    tensor<device T, dextents<int, 2>, tensor_inline> C((device T*)y, dextents<int, 2>(N, M));
    auto tC = C.template slice<128, 128>(n0, m0);
    cOut.store(tC);
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            const int gm = m0 + int(idx[1]);
            const int gn = n0 + int(idx[0]);
            if (gm < M && gn < N) y[size_t(gm) * N + gn] = cOut[i];
        }
    }
}
// @section bg4_woa_rht256_qx
// Grouped wo_a RHT-256 + per-row INT8 quantization: x [G, M, K] -> xq [G, M_pad, K] i8, ascale [G, M_pad] f32.
threadgroup float tg_max[8];
const uint row   = threadgroup_position_in_grid.y;
const uint g     = threadgroup_position_in_grid.z;
const uint lane  = thread_index_in_simdgroup;
const uint sg    = simdgroup_index_in_threadgroup;
const uint M     = uint(x_shape[1]);
const uint K     = uint(x_shape[2]);
const uint M_pad = uint(meta[0]);
const uint NB    = K >> 8u;
const size_t out_row = size_t(g) * M_pad + row;
if (row >= M) {
    const uint tid = thread_position_in_threadgroup.x;
    device uint2* dst = (device uint2*)(xq + out_row * K);
    for (uint i = tid; i < (K >> 3u); i += 256u) dst[i] = uint2(0u);
    if (tid == 0u) ascale[out_row] = 0.0f;
    return;
}
float buf[2][8];
float lmax = 0.0f;
const size_t in_row = size_t(g) * M + row;
#pragma clang loop unroll(full)
for (uint t = 0u; t < 2u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + in_row * K + k0);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        buf[t][0] = x0.x * bg4v3::rht256_sign(k0 + 0u); buf[t][1] = x0.y * bg4v3::rht256_sign(k0 + 1u);
        buf[t][2] = x0.z * bg4v3::rht256_sign(k0 + 2u); buf[t][3] = x0.w * bg4v3::rht256_sign(k0 + 3u);
        buf[t][4] = x1.x * bg4v3::rht256_sign(k0 + 4u); buf[t][5] = x1.y * bg4v3::rht256_sign(k0 + 5u);
        buf[t][6] = x1.z * bg4v3::rht256_sign(k0 + 6u); buf[t][7] = x1.w * bg4v3::rht256_sign(k0 + 7u);
        bg4v3::h256(buf[t], lane);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[t][j]));
    }
}
const float smax = simd_max(lmax);
if (lane == 0u) tg_max[sg] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = tg_max[0];
#pragma unroll
for (uint i = 1u; i < 8u; ++i) rmax = max(rmax, tg_max[i]);
const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
const float inv_s = 1.0f / s;
if (sg == 0u && lane == 0u) ascale[out_row] = s * (1.0f / 16.0f);
#pragma clang loop unroll(full)
for (uint t = 0u; t < 2u; ++t) {
    const uint b = sg + t * 8u;
    if (b < NB) {
        const uint k0 = (b << 8u) + (lane << 3u);
        const char4 c0 = char4(
            int8_t(clamp(rint(buf[t][0] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][1] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][2] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][3] * inv_s), -127.0f, 127.0f)));
        const char4 c1 = char4(
            int8_t(clamp(rint(buf[t][4] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][5] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][6] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[t][7] * inv_s), -127.0f, 127.0f)));
        *(device uint2*)(xq + out_row * K + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    }
}
// @section bg4_woa_qmm_i8
// Grouped wo_a execution_simdgroups<8> 128x128 dynK GEMM with fused [G,M,N]->[M,G*N] cOut.store (zero transpose!).
const int g  = int(threadgroup_position_in_grid.z);
const int m0 = int(threadgroup_position_in_grid.y) * 128;
const int n0 = int(threadgroup_position_in_grid.x) * 128;
const int M  = int(meta[0]);
const int N  = int(meta[1]);
const int G  = int(meta[2]);
const int K  = int(xq_shape[2]);
const int M_pad = int(xq_shape[1]);
if (m0 >= M || n0 >= N) return;
threadgroup float tg_a[128];
threadgroup float tg_w[128];
const uint tid = thread_position_in_threadgroup.x;
const size_t a_off = size_t(g) * M_pad;
const size_t w_off = size_t(g) * N;
if (tid < 128u) {
    tg_a[tid] = (m0 + int(tid) < M) ? ascale[a_off + m0 + int(tid)] : 0.0f;
} else {
    const uint j = tid - 128u;
    tg_w[j] = (n0 + int(j) < N) ? wsc[w_off + n0 + int(j)] : 0.0f;
}
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    128, 128, dynamic_extent,
    false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A((device int8_t*)(xq + a_off * K), dextents<int, 2>(K, M_pad));
tensor<device int8_t, dextents<int, 2>, tensor_inline> B((device int8_t*)(wq + w_off * K), dextents<int, 2>(K, N));
auto tA = A.template slice<dynamic_extent, 128>(0, m0);
auto tB = B.template slice<dynamic_extent, 128>(0, n0);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, int32_t>();
op.run(tA, tB, cT);
threadgroup_barrier(mem_flags::mem_threadgroup);
auto cOut = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA)>, metal::remove_addrspace_t<decltype(tB)>, T>();
#pragma clang loop unroll(full)
for (int i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        cOut[i] = T(float(cT[i]) * tg_a[int(idx[1])] * tg_w[int(idx[0])]);
    }
}
const int GN = G * N;
if (m0 + 128 <= M && n0 + 128 <= N) {
    tensor<device T, dextents<int, 2>, tensor_inline> C((device T*)y, dextents<int, 2>(GN, M));
    auto tC = C.template slice<128, 128>(g * N + n0, m0);
    cOut.store(tC);
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            const int gm = m0 + int(idx[1]);
            const int gn = g * N + n0 + int(idx[0]);
            if (gm < M) y[size_t(gm) * GN + gn] = cOut[i];
        }
    }
}
// @section bg4_dspark_attn
// Fused BF16->FP32 online-softmax FlashAttention for DSpark stages (replaces 12 FP32 MLX ops + concat/stage).
threadgroup float tg_s[4];
const uint tid   = thread_position_in_threadgroup.x;
const uint lane  = thread_index_in_simdgroup;
const uint sg    = simdgroup_index_in_threadgroup;
const uint h     = threadgroup_position_in_grid.y;
const uint b     = threadgroup_position_in_grid.z;
const uint W     = uint(main_keys_shape[0]);
const uint B     = uint(kv_roped_shape[0]);
const uint T_tot = W + B;
const float scale = 1.0f / sqrt(512.0f);
const device vec<T, 4>* qv_p = (const device vec<T, 4>*)(q + (size_t(b) * 64u + h) * 512u);
const float4 qv = float4(qv_p[tid]) * scale;
const device vec<T, 4>* mk_p = (const device vec<T, 4>*)main_keys;
const device vec<T, 4>* kv_p = (const device vec<T, 4>*)kv_roped;
float m = -INFINITY;
float l = 0.0f;
float4 ov = float4(0.0f);
for (uint t = 0u; t < T_tot; ++t) {
    const float4 kv = float4((t < W) ? mk_p[size_t(t) * 128u + tid] : kv_p[size_t(t - W) * 128u + tid]);
    const float d = simd_sum(dot(qv, kv));
    if (lane == 0u) tg_s[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float logit = tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_new = max(m, logit);
    const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
    const float p = exp(logit - m_new);
    l = l * alpha + p;
    ov = ov * alpha + p * kv;
    m = m_new;
}
const float sk = sink[h];
const float m_fin = max(m, sk);
const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_fin);
const float l_fin = l * alpha + exp(sk - m_fin);
const float4 out_f = ov * (alpha / l_fin);
((device vec<T, 4>*)(o + (size_t(b) * 64u + h) * 512u))[tid] = vec<T, 4>(T(out_f.x), T(out_f.y), T(out_f.z), T(out_f.w));
// @section end
