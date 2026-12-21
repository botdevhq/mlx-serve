// @section common
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

namespace q4bg {
constant uint ADD1 = 0x5B93A71Du;
constant uint FOLD = 0x2A55u;

template<int R> inline constexpr uint bg4_ksc() { return (R % 10 == 5) ? 6u : 4u; }
template<int R> inline constexpr uint bg4_fbits() { return (R == 15) ? 0u : ((R < 30) ? 1u : 2u); }
template<int R> inline constexpr uint bg4_delta() {
    return (R == 15) ? 0u : ((R == 20) ? 32u : ((R == 25) ? 24u : ((R == 30) ? 18u : 12u)));
}
template<int R> inline constexpr uint bg4_bias() {
    return 59u + (((1u << bg4_fbits<R>()) - 1u) * bg4_delta<R>()) / 2u;
}
template<int R> inline constexpr float unit() {
    return (R == 15) ? 0.054f : ((R == 20 || R == 30) ? 0.042f : 0.048f);
}
template<int R> inline constexpr uint bg4_sw(uint K) { return (K >> 7u) * bg4_ksc<R>(); }
template<int R> inline constexpr uint bg4_stride(uint K) { return (K >> 7u) * (uint(R / 5) * 2u); }

// Compile-time phase exact signed BG4v3 codebook decode (zero table lookup, zero if-constexpr).
template<int R, uint Phase>
inline uint dec4_c(uint edge, uint fine_bits) {
    constexpr uint FB    = bg4_fbits<R>();
    constexpr uint DELTA = bg4_delta<R>();
    constexpr uint OFF   = (128u - bg4_bias<R>()) * 0x01010101u;
    constexpr uint KC0   = (Phase == 0u) ? 2256053735u : ((Phase == 1u) ? 2307823053u : ((Phase == 2u) ? 757290639u : 202243275u));
    constexpr uint KC1   = (Phase == 0u) ? 3975542247u : ((Phase == 1u) ? 4239313087u : ((Phase == 2u) ? 1619884813u : 2437584051u));
    const uint x  = (edge ^ (edge >> 7u)) ^ FOLD;
    const uint u0 = x * KC0;
    const uint u1 = x * KC1 + ADD1;
    uint c = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
           + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if (FB != 0u) c += DELTA * fine_bits;
    return (c + OFF) ^ 0x80808080u;
}

template<uint G>
inline uint edge6(uint4 words) {
    constexpr uint End = (G + 1u) * 6u;
    constexpr uint Wi  = (End - 1u) >> 5u;
    constexpr uint Rsh = (0u - End) & 31u;
    const uint hi = (Rsh > 18u) ? (words[Wi] << (End & 31u)) : 0u;
    return ((words[Wi + 1u] >> Rsh) | hi) & 0x3FFFu;
}

template<int R, uint G>
inline uint dec6_c(uint4 coarse, uint4 fine) {
    constexpr uint FB = bg4_fbits<R>();
    constexpr uint Mask = ((1u << FB) - 1u) * 0x01010101u;
    const uint fw = (FB == 0u) ? 0u : ((fine[(G * FB) >> 3u] >> ((G * FB) & 7u)) & Mask);
    return dec4_c<R, G & 3u>(edge6<G>(coarse), fw);
}

// The router normally guarantees this range. Keep even malformed signed
// indices inside the validated permutation before indexing either bank.
template<int Experts, typename Ids, typename Map>
inline uint slot_of(Ids ids, Map remap, size_t pair) {
    return uint(remap[min(uint(ids[pair]), uint(Experts - 1))]);
}

#ifdef __METAL_VERSION__
inline float4 load4(const device float* x, size_t g) { return ((const device float4*)x)[g]; }
inline float4 load4(device float* x, size_t g) { return ((const device float4*)x)[g]; }
inline float4 load4(const threadgroup float* x, size_t g) { return ((const threadgroup float4*)x)[g]; }
inline float4 load4(threadgroup float* x, size_t g) { return ((const threadgroup float4*)x)[g]; }
inline uint2 load_u2(const device uint* p, size_t idx) { return ((const device uint2*)p)[idx]; }
#endif
template<typename X>
inline float4 load4(X x, size_t g) {
    const size_t j = g * 4u;
    return float4(float(x[j]), float(x[j + 1u]), float(x[j + 2u]), float(x[j + 3u]));
}
#ifndef __METAL_VERSION__
template<typename P>
inline uint2 load_u2(P p, size_t idx) { return uint2(p[2u * idx], p[2u * idx + 1u]); }
#endif

inline float swiglu(float gate, float up) {
    return (gate / (1.0f + exp(-gate))) * up;
}

inline float4 unpack_q6_quartet(uint v) {
    return float4(float(v & 63u), float((v >> 6u) & 63u),
                  float((v >> 12u) & 63u), float((v >> 18u) & 63u));
}

// MLX affine g64 reference helper (used for unit checks and fallback paths).
template<int Bits, int K, typename Words, typename Scales>
inline float4 affine4(Words words, Scales scales, Scales biases, size_t row, uint g) {
    const size_t sb = row * (uint(K) / 64u) + (g >> 4u);
    float4 q;
    if (Bits == 6) {
        const size_t wi = row * (uint(K) / 16u * 3u) + (g / 4u) * 3u + (((g & 3u) * 24u) >> 5u);
        const uint sh = (g * 24u) & 31u;
        uint v = words[wi] >> sh;
        if (sh > 8u) v |= words[wi + 1u] << (32u - sh);
        q = unpack_q6_quartet(v);
    } else {
        q = float4(as_type<uchar4>(words[row * (uint(K) / 4u) + g]));
    }
    return q * float(scales[sb]) + float(biases[sb]);
}

template<int R, int K, typename Words, typename Scales>
inline float4 weight4(Words words, Scales scales, Scales biases, size_t row, uint g) {
    if (R == 6 || R == 8) {
        return affine4<R, K>(words, scales, biases, row, g);
    }
    constexpr uint bits = bg4_ksc<R>();
    constexpr uint fine = bg4_fbits<R>();
    constexpr uint sw = bg4_sw<R>(uint(K));
    constexpr uint stride = bg4_stride<R>(uint(K));
    const auto rp = words + row * stride;
    const uint end = (g + 1u) * bits;
    const uint wi = (end - 1u) >> 5u;
    const uint shift = (0u - end) & 31u;
    const uint prev = rp[wi - min(wi, 1u)] & (0u - uint(wi != 0u));
    const uint word = (rp[wi] >> shift) | ((prev << 1u) << (31u - shift));
    const uint edge = word & ((256u << bits) - 1u);
    uint f = 0u;
    if (fine == 1u) f = (rp[sw + (g >> 3u)] >> (g & 7u)) & 0x01010101u;
    else if (fine == 2u) f = (rp[sw + (g >> 2u)] >> (2u * (g & 3u))) & 0x03030303u;
    const uint ph = g & 3u;
    const uint q = (ph == 0u) ? dec4_c<R, 0u>(edge, f)
                 : ((ph == 1u) ? dec4_c<R, 1u>(edge, f)
                 : ((ph == 2u) ? dec4_c<R, 2u>(edge, f) : dec4_c<R, 3u>(edge, f)));
    return float4(as_type<char4>(q));
}

// 8-lane sub-simdgroup coalesced word-per-lane (WPL) single-row dot product.
// All 8 lanes in [base .. base+7] compute one row with zero table lookups and
// zero redundant previous-word device loads. Result is valid on thr == 0.
template<int R, int K, typename Words, typename Scales, typename X>
inline void dot1_sub8(Words words, Scales scales, Scales biases, size_t row, X x,
                      uint thr, uint base, thread float& out) {
    float acc = 0.0f;
    if (R == 8) {
        const size_t wbase = row * (uint(K) / 4u);
        const size_t sbase = row * (uint(K) / 64u);
        for (uint sb = 0u; sb < uint(K) / 64u; ++sb) {
            const float sc = float(scales[sbase + sb]);
            const float bi = float(biases[sbase + sb]);
            const uint g0 = sb * 16u + thr * 2u;
            const float4 q0 = float4(as_type<uchar4>(words[wbase + g0])) * sc + bi;
            const float4 q1 = float4(as_type<uchar4>(words[wbase + g0 + 1u])) * sc + bi;
            acc += dot(load4(x, g0), q0);
            acc += dot(load4(x, g0 + 1u), q1);
        }
    } else if (R == 6) {
        const size_t wbase = row * (uint(K) / 16u * 3u);
        const size_t sbase = row * (uint(K) / 64u);
        const uint q4 = thr >> 1u;
        const bool hi_pair = (thr & 1u) != 0u;
        for (uint sb = 0u; sb < uint(K) / 64u; ++sb) {
            const float sc = float(scales[sbase + sb]);
            const float bi = float(biases[sbase + sb]);
            const size_t wp = wbase + sb * 12u + q4 * 3u;
            const uint w0 = words[wp];
            const uint w1 = words[wp + 1u];
            const uint w2 = words[wp + 2u];
            const uint v0 = hi_pair ? ((w1 >> 16u) | (w2 << 16u)) : w0;
            const uint v1 = hi_pair ? (w2 >> 8u) : ((w0 >> 24u) | (w1 << 8u));
            const uint g0 = sb * 16u + thr * 2u;
            acc += dot(load4(x, g0), unpack_q6_quartet(v0) * sc + bi);
            acc += dot(load4(x, g0 + 1u), unpack_q6_quartet(v1) * sc + bi);
        }
    } else {
        constexpr uint KSC = bg4_ksc<R>();
        constexpr uint FB  = bg4_fbits<R>();
        constexpr uint SW  = bg4_sw<R>(uint(K));
        constexpr uint RW  = bg4_stride<R>(uint(K));
        const auto rp = words + row * RW;
        const auto fp = rp + SW;
        uint carry = 0u;

        if (KSC == 4u) {
            // K is a multiple of 256 -> SW = K / 32 is always a multiple of 8.
            for (uint s = 0u; s < SW; s += 8u) {
                const uint wi = s + thr;
                const uint cw = rp[wi];
                const uint sh = simd_shuffle_up(cw, 1u);
                const uint prev = (thr == 0u) ? carry : sh;
                carry = simd_shuffle(cw, base + 7u);
                uint fwa = 0u, fwb = 0u;
                if (FB == 1u) {
                    fwa = fp[wi];
                } else if (FB == 2u) {
                    const uint2 f2 = load_u2(fp, wi);
                    fwa = f2.x;
                    fwb = f2.y;
                }
                const uint gbase = wi * 8u;
                #define Q4_WPL4(IDX, PH, EDGE, FBITS) \
                    acc += dot(float4(as_type<char4>(dec4_c<R, PH>(EDGE, FBITS))), load4(x, gbase + IDX));
                Q4_WPL4(0u, 0u, ((cw >> 28u) | (prev <<  4u)) & 0xFFFu, (FB == 1u) ? ( fwa         & 0x01010101u) : ( fwa         & 0x03030303u))
                Q4_WPL4(1u, 1u, ((cw >> 24u) | (prev <<  8u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 1u)  & 0x01010101u) : ((fwa >> 2u)  & 0x03030303u))
                Q4_WPL4(2u, 2u, ( cw >> 20u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 2u)  & 0x01010101u) : ((fwa >> 4u)  & 0x03030303u))
                Q4_WPL4(3u, 3u, ( cw >> 16u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 3u)  & 0x01010101u) : ((fwa >> 6u)  & 0x03030303u))
                Q4_WPL4(4u, 0u, ( cw >> 12u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 4u)  & 0x01010101u) : ( fwb         & 0x03030303u))
                Q4_WPL4(5u, 1u, ( cw >>  8u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 5u)  & 0x01010101u) : ((fwb >> 2u)  & 0x03030303u))
                Q4_WPL4(6u, 2u, ( cw >>  4u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 6u)  & 0x01010101u) : ((fwb >> 4u)  & 0x03030303u))
                Q4_WPL4(7u, 3u,   cw                          & 0xFFFu, (FB == 1u) ? ((fwa >> 7u)  & 0x01010101u) : ((fwb >> 6u)  & 0x03030303u))
                #undef Q4_WPL4
            }
        } else {
            // KSC == 6 (rates 15, 25, 35): 64 weights = 3 coarse words per block.
            constexpr uint NBLK = uint(K) / 64u;
            for (uint step = 0u; step < NBLK; step += 8u) {
                const uint b = step + thr;
                const bool active = ((uint(K) & 511u) == 0u) || (b < NBLK);
                const uint w2 = active ? rp[3u * b + 2u] : 0u;
                const uint sh = simd_shuffle_up(w2, 1u);
                const uint prev = (thr == 0u) ? carry : sh;
                carry = simd_shuffle(w2, base + 7u);
                if (!active) continue;
                const uint4 coarse(prev, rp[3u * b], rp[3u * b + 1u], w2);
                uint4 fine(0u);
                if (FB == 1u) {
                    const uint2 f2 = load_u2(fp, b);
                    fine = uint4(f2.x, f2.y, 0u, 0u);
                } else if (FB == 2u) {
                    const uint2 fa = load_u2(fp, 2u * b);
                    const uint2 fb = load_u2(fp, 2u * b + 1u);
                    fine = uint4(fa.x, fa.y, fb.x, fb.y);
                }
                const uint gbase = b * 16u;
                #define Q4_WPL6(G) acc += dot(float4(as_type<char4>(dec6_c<R, G>(coarse, fine))), load4(x, gbase + G));
                Q4_WPL6(0u)  Q4_WPL6(1u)  Q4_WPL6(2u)  Q4_WPL6(3u)
                Q4_WPL6(4u)  Q4_WPL6(5u)  Q4_WPL6(6u)  Q4_WPL6(7u)
                Q4_WPL6(8u)  Q4_WPL6(9u)  Q4_WPL6(10u) Q4_WPL6(11u)
                Q4_WPL6(12u) Q4_WPL6(13u) Q4_WPL6(14u) Q4_WPL6(15u)
                #undef Q4_WPL6
            }
        }
    }
    const float sc = (R == 6 || R == 8) ? 1.0f : (float(scales[row]) * unit<R>());
    acc += simd_shuffle_down(acc, 4u);
    acc += simd_shuffle_down(acc, 2u);
    out = (acc + simd_shuffle_down(acc, 1u)) * sc;
}

// 8-lane sub-simdgroup coalesced WPL dot product sharing one decoded weight row
// across 1..B live tokens (zero barriers, zero TG scratch, zero dead-slot work).
template<int R, int K, int B, typename Words, typename Scales, typename X>
inline void dot1_m_sub8(Words words, Scales scales, Scales biases, size_t row, X x,
                        const thread size_t* srcs, uint live, uint thr, uint base,
                        thread float* out) {
    float acc[B];
    for (uint t = 0u; t < uint(B); ++t) acc[t] = 0.0f;
    const size_t s0 = srcs[0];
    const size_t s1 = (B >= 2) ? srcs[1] : 0u;
    const size_t s2 = (B >= 3) ? srcs[2] : 0u;
    const size_t s3 = (B >= 4) ? srcs[3] : 0u;

    #define Q4_ACC_M(Z, GIDX) { \
        const float4 z_ = (Z); \
        const uint gi_ = (GIDX); \
        acc[0] += dot(z_, load4(x, s0 + gi_)); \
        if (live >= 2u) acc[1] += dot(z_, load4(x, s1 + gi_)); \
        if (live >= 3u) acc[2] += dot(z_, load4(x, s2 + gi_)); \
        if (live >= 4u) acc[3] += dot(z_, load4(x, s3 + gi_)); \
        if (live > 4u) { \
            for (uint t_ = 4u; t_ < live; ++t_) acc[t_] += dot(z_, load4(x, srcs[t_] + gi_)); \
        } \
    }

    if (R == 8) {
        const size_t wbase = row * (uint(K) / 4u);
        const size_t sbase = row * (uint(K) / 64u);
        for (uint sb = 0u; sb < uint(K) / 64u; ++sb) {
            const float sc = float(scales[sbase + sb]);
            const float bi = float(biases[sbase + sb]);
            const uint g0 = sb * 16u + thr * 2u;
            Q4_ACC_M(float4(as_type<uchar4>(words[wbase + g0])) * sc + bi, g0)
            Q4_ACC_M(float4(as_type<uchar4>(words[wbase + g0 + 1u])) * sc + bi, g0 + 1u)
        }
    } else if (R == 6) {
        const size_t wbase = row * (uint(K) / 16u * 3u);
        const size_t sbase = row * (uint(K) / 64u);
        const uint q4 = thr >> 1u;
        const bool hi_pair = (thr & 1u) != 0u;
        for (uint sb = 0u; sb < uint(K) / 64u; ++sb) {
            const float sc = float(scales[sbase + sb]);
            const float bi = float(biases[sbase + sb]);
            const size_t wp = wbase + sb * 12u + q4 * 3u;
            const uint w0 = words[wp];
            const uint w1 = words[wp + 1u];
            const uint w2 = words[wp + 2u];
            const uint v0 = hi_pair ? ((w1 >> 16u) | (w2 << 16u)) : w0;
            const uint v1 = hi_pair ? (w2 >> 8u) : ((w0 >> 24u) | (w1 << 8u));
            const uint g0 = sb * 16u + thr * 2u;
            Q4_ACC_M(unpack_q6_quartet(v0) * sc + bi, g0)
            Q4_ACC_M(unpack_q6_quartet(v1) * sc + bi, g0 + 1u)
        }
    } else {
        constexpr uint KSC = bg4_ksc<R>();
        constexpr uint FB  = bg4_fbits<R>();
        constexpr uint SW  = bg4_sw<R>(uint(K));
        constexpr uint RW  = bg4_stride<R>(uint(K));
        const auto rp = words + row * RW;
        const auto fp = rp + SW;
        uint carry = 0u;

        if (KSC == 4u) {
            for (uint s = 0u; s < SW; s += 8u) {
                const uint wi = s + thr;
                const uint cw = rp[wi];
                const uint sh = simd_shuffle_up(cw, 1u);
                const uint prev = (thr == 0u) ? carry : sh;
                carry = simd_shuffle(cw, base + 7u);
                uint fwa = 0u, fwb = 0u;
                if (FB == 1u) {
                    fwa = fp[wi];
                } else if (FB == 2u) {
                    const uint2 f2 = load_u2(fp, wi);
                    fwa = f2.x;
                    fwb = f2.y;
                }
                const uint gbase = wi * 8u;
                #define Q4_WPL4M(IDX, PH, EDGE, FBITS) \
                    Q4_ACC_M(float4(as_type<char4>(dec4_c<R, PH>(EDGE, FBITS))), gbase + IDX)
                Q4_WPL4M(0u, 0u, ((cw >> 28u) | (prev <<  4u)) & 0xFFFu, (FB == 1u) ? ( fwa         & 0x01010101u) : ( fwa         & 0x03030303u))
                Q4_WPL4M(1u, 1u, ((cw >> 24u) | (prev <<  8u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 1u)  & 0x01010101u) : ((fwa >> 2u)  & 0x03030303u))
                Q4_WPL4M(2u, 2u, ( cw >> 20u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 2u)  & 0x01010101u) : ((fwa >> 4u)  & 0x03030303u))
                Q4_WPL4M(3u, 3u, ( cw >> 16u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 3u)  & 0x01010101u) : ((fwa >> 6u)  & 0x03030303u))
                Q4_WPL4M(4u, 0u, ( cw >> 12u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 4u)  & 0x01010101u) : ( fwb         & 0x03030303u))
                Q4_WPL4M(5u, 1u, ( cw >>  8u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 5u)  & 0x01010101u) : ((fwb >> 2u)  & 0x03030303u))
                Q4_WPL4M(6u, 2u, ( cw >>  4u)                  & 0xFFFu, (FB == 1u) ? ((fwa >> 6u)  & 0x01010101u) : ((fwb >> 4u)  & 0x03030303u))
                Q4_WPL4M(7u, 3u,   cw                          & 0xFFFu, (FB == 1u) ? ((fwa >> 7u)  & 0x01010101u) : ((fwb >> 6u)  & 0x03030303u))
                #undef Q4_WPL4M
            }
        } else {
            constexpr uint NBLK = uint(K) / 64u;
            for (uint step = 0u; step < NBLK; step += 8u) {
                const uint b = step + thr;
                const bool active = ((uint(K) & 511u) == 0u) || (b < NBLK);
                const uint w2 = active ? rp[3u * b + 2u] : 0u;
                const uint sh = simd_shuffle_up(w2, 1u);
                const uint prev = (thr == 0u) ? carry : sh;
                carry = simd_shuffle(w2, base + 7u);
                if (!active) continue;
                const uint4 coarse(prev, rp[3u * b], rp[3u * b + 1u], w2);
                uint4 fine(0u);
                if (FB == 1u) {
                    const uint2 f2 = load_u2(fp, b);
                    fine = uint4(f2.x, f2.y, 0u, 0u);
                } else if (FB == 2u) {
                    const uint2 fa = load_u2(fp, 2u * b);
                    const uint2 fb = load_u2(fp, 2u * b + 1u);
                    fine = uint4(fa.x, fa.y, fb.x, fb.y);
                }
                const uint gbase = b * 16u;
                #define Q4_WPL6M(G) Q4_ACC_M(float4(as_type<char4>(dec6_c<R, G>(coarse, fine))), gbase + G)
                Q4_WPL6M(0u)  Q4_WPL6M(1u)  Q4_WPL6M(2u)  Q4_WPL6M(3u)
                Q4_WPL6M(4u)  Q4_WPL6M(5u)  Q4_WPL6M(6u)  Q4_WPL6M(7u)
                Q4_WPL6M(8u)  Q4_WPL6M(9u)  Q4_WPL6M(10u) Q4_WPL6M(11u)
                Q4_WPL6M(12u) Q4_WPL6M(13u) Q4_WPL6M(14u) Q4_WPL6M(15u)
                #undef Q4_WPL6M
            }
        }
    }
    #undef Q4_ACC_M

    const float sc = (R == 6 || R == 8) ? 1.0f : (float(scales[row]) * unit<R>());
    for (uint t = 0u; t < live; ++t) {
        float v = acc[t];
        v += simd_shuffle_down(v, 4u);
        v += simd_shuffle_down(v, 2u);
        out[t] = (v + simd_shuffle_down(v, 1u)) * sc;
    }
}

// Grouped small-batch / MTP-verify tile (BM=8).
// GU: 8 SGs x 2 output cols = 16 cols/TG (4 sub-SGs/SG: gate0, up0, gate1, up1).
// DN: 8 SGs x 4 output cols = 32 cols/TG (4 sub-SGs/SG: col0..col3).
template<int R, int K, int N, int Top, int B, bool GU,
         typename Words, typename Scales, typename X, typename Indices, typename Out>
inline void scalar_tile(Words words, Scales scales, Scales biases, size_t row, uint col, X x, Indices pairs,
                        Out result, uint tid) {
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint sub = lane >> 3u;
    const uint thr = lane & 7u;
    const uint base = lane & ~7u;

    size_t srcs[B];
    uint live = 0u;
    for (uint t = 0u; t < uint(B); ++t) {
        const uint p = pairs[t];
        if (p != 0xffffffffu) {
            srcs[t] = size_t(GU ? (p / uint(Top)) : p) * (uint(K) / 4u);
            ++live;
        } else {
            srcs[t] = 0u;
        }
    }

    const uint c_off = GU ? (sg * 2u + (sub >> 1u)) : (sg * 4u + sub);
    const size_t w_row = row + c_off + ((GU && ((sub & 1u) != 0u)) ? uint(N) : 0u);
    float vals[B];
    dot1_m_sub8<R, K, B>(words, scales, biases, w_row, x, srcs, live, thr, base, vals);

    for (uint t = 0u; t < live; ++t) {
        if (GU) {
            const float up_v = simd_shuffle(vals[t], (sub | 1u) * 8u);
            if (lane == 0u || lane == 16u) {
                result[size_t(pairs[t]) * uint(N) + col + c_off] = swiglu(vals[t], up_v);
            }
        } else {
            if (thr == 0u) {
                result[size_t(pairs[t]) * uint(N) + col + c_off] = vals[t];
            }
        }
    }
}

// Store 4 decoded weights as half4 into threadgroup staging buffer.
inline void store_half4_char4(threadgroup half* dst, uint q) {
    const char4 b = as_type<char4>(q);
#ifdef __METAL_VERSION__
    *(threadgroup half4*)dst = half4(b);
#else
    dst[0] = half(b[0]); dst[1] = half(b[1]); dst[2] = half(b[2]); dst[3] = half(b[3]);
#endif
}

inline void store_half4_f4(threadgroup half* dst, float4 v) {
#ifdef __METAL_VERSION__
    *(threadgroup half4*)dst = half4(v);
#else
    dst[0] = half(v.x); dst[1] = half(v.y); dst[2] = half(v.z); dst[3] = half(v.w);
#endif
}

// Decode 32 contiguous weights (half hi in {0, 1} of 64-weight sub-block s) into dst[0..31].
template<int R, int K, typename Words, typename Scales>
inline void decode_half32(Words words, Scales scales, Scales biases, size_t row, uint s, uint hi,
                          thread uint& prev_w, threadgroup half* dst) {
    if (R == 8) {
        const size_t sb = row * (uint(K) / 64u) + s;
        const float sc = float(scales[sb]);
        const float bi = float(biases[sb]);
        const size_t wbase = row * (uint(K) / 4u) + s * 16u + hi * 8u;
        for (uint q = 0u; q < 8u; ++q) {
            store_half4_f4(dst + q * 4u, float4(as_type<uchar4>(words[wbase + q])) * sc + bi);
        }
        return;
    }
    if (R == 6) {
        const size_t sb = row * (uint(K) / 64u) + s;
        const float sc = float(scales[sb]);
        const float bi = float(biases[sb]);
        const size_t wbase = row * (uint(K) / 16u * 3u) + s * 12u + hi * 6u;
        for (uint tr = 0u; tr < 2u; ++tr) {
            const uint w0 = words[wbase + tr * 3u];
            const uint w1 = words[wbase + tr * 3u + 1u];
            const uint w2 = words[wbase + tr * 3u + 2u];
            store_half4_f4(dst + tr * 16u +  0u, unpack_q6_quartet(w0) * sc + bi);
            store_half4_f4(dst + tr * 16u +  4u, unpack_q6_quartet((w0 >> 24u) | (w1 << 8u)) * sc + bi);
            store_half4_f4(dst + tr * 16u +  8u, unpack_q6_quartet((w1 >> 16u) | (w2 << 16u)) * sc + bi);
            store_half4_f4(dst + tr * 16u + 12u, unpack_q6_quartet(w2 >> 8u) * sc + bi);
        }
        return;
    }

    constexpr uint KSC = bg4_ksc<R>();
    constexpr uint FB  = bg4_fbits<R>();
    constexpr uint SW  = bg4_sw<R>(uint(K));
    constexpr uint RW  = bg4_stride<R>(uint(K));
    const auto rp = words + row * RW;
    const auto fp = rp + SW;

    uint fwa = 0u, fwb = 0u;
    if (FB == 1u) {
        fwa = fp[2u * s + hi];
    } else if (FB == 2u) {
        const uint2 f2 = load_u2(fp, 2u * s + hi);
        fwa = f2.x;
        fwb = f2.y;
    }

    if (KSC == 4u) {
        const uint2 cw2 = load_u2(rp, s);
        const uint w0 = cw2.x;
        const uint w1 = cw2.y;
        const uint cw = hi ? w1 : w0;
        const uint pw = hi ? w0 : prev_w;
        prev_w = w1;
        store_half4_char4(dst +  0u, dec4_c<R, 0u>(((cw >> 28u) | (pw <<  4u)) & 0xFFFu, (FB == 1u) ? ( fwa         & 0x01010101u) : ( fwa         & 0x03030303u)));
        store_half4_char4(dst +  4u, dec4_c<R, 1u>(((cw >> 24u) | (pw <<  8u)) & 0xFFFu, (FB == 1u) ? ((fwa >> 1u)  & 0x01010101u) : ((fwa >> 2u)  & 0x03030303u)));
        store_half4_char4(dst +  8u, dec4_c<R, 2u>( (cw >> 20u)                & 0xFFFu, (FB == 1u) ? ((fwa >> 2u)  & 0x01010101u) : ((fwa >> 4u)  & 0x03030303u)));
        store_half4_char4(dst + 12u, dec4_c<R, 3u>( (cw >> 16u)                & 0xFFFu, (FB == 1u) ? ((fwa >> 3u)  & 0x01010101u) : ((fwa >> 6u)  & 0x03030303u)));
        store_half4_char4(dst + 16u, dec4_c<R, 0u>( (cw >> 12u)                & 0xFFFu, (FB == 1u) ? ((fwa >> 4u)  & 0x01010101u) : ( fwb         & 0x03030303u)));
        store_half4_char4(dst + 20u, dec4_c<R, 1u>( (cw >>  8u)                & 0xFFFu, (FB == 1u) ? ((fwa >> 5u)  & 0x01010101u) : ((fwb >> 2u)  & 0x03030303u)));
        store_half4_char4(dst + 24u, dec4_c<R, 2u>( (cw >>  4u)                & 0xFFFu, (FB == 1u) ? ((fwa >> 6u)  & 0x01010101u) : ((fwb >> 4u)  & 0x03030303u)));
        store_half4_char4(dst + 28u, dec4_c<R, 3u>(  cw                        & 0xFFFu, (FB == 1u) ? ((fwa >> 7u)  & 0x01010101u) : ((fwb >> 6u)  & 0x03030303u)));
    } else {
        const uint w0 = rp[3u * s];
        const uint w1 = rp[3u * s + 1u];
        const uint w2 = rp[3u * s + 2u];
        const uint4 coarse = hi ? uint4(w1 >> 16u, (w1 << 16u) | (w2 >> 16u), w2 << 16u, 0u)
                                : uint4(prev_w, w0, w1, 0u);
        prev_w = w2;
        const uint4 fine(fwa, fwb, 0u, 0u);
        store_half4_char4(dst +  0u, dec6_c<R, 0u>(coarse, fine));
        store_half4_char4(dst +  4u, dec6_c<R, 1u>(coarse, fine));
        store_half4_char4(dst +  8u, dec6_c<R, 2u>(coarse, fine));
        store_half4_char4(dst + 12u, dec6_c<R, 3u>(coarse, fine));
        store_half4_char4(dst + 16u, dec6_c<R, 4u>(coarse, fine));
        store_half4_char4(dst + 20u, dec6_c<R, 5u>(coarse, fine));
        store_half4_char4(dst + 24u, dec6_c<R, 6u>(coarse, fine));
        store_half4_char4(dst + 28u, dec6_c<R, 7u>(coarse, fine));
    }
}

// Universal M1-M5+ prefill tiled GEMM: BM=32, W_ROWS=64 (GU: 32 gate + 32 up; DN: 64 cols), BK=64.
// Padded TG stride = 72 halves (144 B) eliminates 8-way bank conflicts on transposed simdgroup_load.
// Threads 0..127 decode 64 weight rows x 64 K in parallel with threads 128..255 loading A[32][64].
// Reuses the 13.5 KiB TG staging buffer for epilogue sums so 2 TGs/core fit in 32 KiB TG SRAM.
template<int R, int K, int N, int Top, bool GU,
         typename Words, typename Scales, typename X, typename Indices, typename Out>
inline void matrix_tile(Words words, Scales scales, Scales biases, size_t row, uint col,
                        X x, Indices pairs, Out result, threadgroup half* tg_ab,
                        threadgroup float* sums, uint tid) {
    constexpr uint TG_STRIDE = 72u;
    threadgroup half* tg_a = tg_ab;
    threadgroup half* tg_w = tg_ab + 32u * TG_STRIDE;

    const uint sg = tid >> 5u;
    const uint sg_m = sg >> 2u;         // 0..1 (16 rows/SG)
    const uint sg_n = sg & 3u;          // 0..3 (16 cols/SG; GU: 0..1 gate, 2..3 up)
    const uint m0 = sg_m * 16u;
    const uint n0 = sg_n * 16u;
    const bool sg_act = (pairs[m0] != 0xffffffffu);

    // Precompute weight row address for threads 0..127 and activation row address for threads 128..255.
    const uint fd_row = tid >> 1u;      // 0..63 when tid < 128
    const uint fd_hi  = tid & 1u;
    const size_t w_row = GU
        ? (row + (fd_row & 31u) + ((fd_row >= 32u) ? uint(N) : 0u))
        : (row + fd_row);
    uint prev_w = 0u;

    const uint lt = tid - 128u;
    const uint ra = lt >> 2u;           // 0..31 when tid >= 128
    const uint ca = (lt & 3u) * 16u;    // 0, 16, 32, 48
    const uint pair_a = (tid >= 128u) ? pairs[ra] : 0xffffffffu;
    const bool a_valid = (pair_a != 0xffffffffu);
    const size_t a_src = a_valid ? size_t(GU ? (pair_a / uint(Top)) : pair_a) * (uint(K) / 4u) : 0u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint s = 0u; s < uint(K) / 64u; ++s) {
        if (tid < 128u) {
            decode_half32<R, K>(words, scales, biases, w_row, s, fd_hi, prev_w,
                                tg_w + fd_row * TG_STRIDE + fd_hi * 32u);
        } else {
            threadgroup half* adst = tg_a + ra * TG_STRIDE + ca;
            if (a_valid) {
                const size_t gbase = a_src + s * 16u + (lt & 3u) * 4u;
                store_half4_f4(adst +  0u, load4(x, gbase + 0u));
                store_half4_f4(adst +  4u, load4(x, gbase + 1u));
                store_half4_f4(adst +  8u, load4(x, gbase + 2u));
                store_half4_f4(adst + 12u, load4(x, gbase + 3u));
            } else {
                const float4 z(0.0f);
                store_half4_f4(adst +  0u, z);
                store_half4_f4(adst +  4u, z);
                store_half4_f4(adst +  8u, z);
                store_half4_f4(adst + 12u, z);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_act) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, tg_a + (m0 + 0u) * TG_STRIDE + kk, ulong(TG_STRIDE));
                simdgroup_load(ma1, tg_a + (m0 + 8u) * TG_STRIDE + kk, ulong(TG_STRIDE));
                simdgroup_load(mb0, tg_w + (n0 + 0u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                simdgroup_load(mb1, tg_w + (n0 + 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_act) {
        simdgroup_store(acc00, sums + (m0 + 0u) * 64u + (n0 + 0u), 64ul);
        simdgroup_store(acc01, sums + (m0 + 0u) * 64u + (n0 + 8u), 64ul);
        simdgroup_store(acc10, sums + (m0 + 8u) * 64u + (n0 + 0u), 64ul);
        simdgroup_store(acc11, sums + (m0 + 8u) * 64u + (n0 + 8u), 64ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (GU) {
        const uint c = tid & 31u;
        float sa = 1.0f, sb = 1.0f;
        if (R != 6 && R != 8) {
            sa = float(scales[row + c]) * unit<R>();
            sb = float(scales[row + uint(N) + c]) * unit<R>();
        }
        for (uint r = tid >> 5u; r < 32u; r += 8u) {
            const uint dst = pairs[r];
            if (dst == 0xffffffffu) break;
            const float g_val = sums[r * 64u + c] * sa;
            const float u_val = sums[r * 64u + 32u + c] * sb;
            result[size_t(dst) * uint(N) + col + c] = swiglu(g_val, u_val);
        }
    } else {
        const uint c = tid & 63u;
        const float sa = (R != 6 && R != 8) ? (float(scales[row + c]) * unit<R>()) : 1.0f;
        for (uint r = tid >> 6u; r < 32u; r += 4u) {
            const uint dst = pairs[r];
            if (dst == 0xffffffffu) break;
            result[size_t(dst) * uint(N) + col + c] = sums[r * 64u + c] * sa;
        }
    }
}

template<int R, int K, int N, int Top, int B, bool GU>
struct TileRun {
    template<typename Words, typename Scales, typename X, typename Indices, typename Out>
    static inline void run(Words words, Scales scales, Scales biases, size_t row, uint col, X x, Indices pairs,
                           Out result, threadgroup half* tg_ab, threadgroup float* sums, uint tid) {
        (void)tg_ab;
        (void)sums;
        scalar_tile<R, K, N, Top, B, GU>(words, scales, biases, row, col, x, pairs, result, tid);
    }
};

template<int R, int K, int N, int Top, bool GU>
struct TileRun<R, K, N, Top, 32, GU> {
    template<typename Words, typename Scales, typename X, typename Indices, typename Out>
    static inline void run(Words words, Scales scales, Scales biases, size_t row, uint col, X x, Indices pairs,
                           Out result, threadgroup half* tg_ab, threadgroup float* sums, uint tid) {
        matrix_tile<R, K, N, Top, GU>(words, scales, biases, row, col, x, pairs, result, tg_ab, sums, tid);
    }
};

template<int R, int K, int N, int Top, int B, bool GU,
         typename Words, typename Scales, typename X, typename Indices, typename Out>
inline void tile(Words words, Scales scales, Scales biases, size_t row, uint col, X x, Indices pairs,
                 Out result, threadgroup half* tg_ab, threadgroup float* sums, uint tid) {
    TileRun<R, K, N, Top, B, GU>::run(words, scales, biases, row, col, x, pairs, result, tg_ab, sums, tid);
}

// Register-shuffle FWHT for Rot in {256, 512, 1024} on 256 threads (2 barriers total, zero bank conflicts).
template<int Rot, typename Src, typename Signs, typename Dst>
inline void fwht_fast(Src src, Signs signs, Dst result, size_t base, uint block, threadgroup float* buf, uint tid) {
    constexpr uint E = uint(Rot) / 256u;
    constexpr uint BSTRIDE = uint(Rot) / 8u + 4u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    float v[4];
    for (uint e = 0u; e < E; ++e) {
        const uint idx = tid * E + e;
        v[e] = float(src[base + idx]) * signs[block + idx];
    }
    if (E >= 2u) {
        const float a = v[0] + v[1], b = v[0] - v[1];
        v[0] = a; v[1] = b;
    }
    if (E == 4u) {
        const float a = v[2] + v[3], b = v[2] - v[3];
        v[2] = a; v[3] = b;
        const float c0 = v[0] + v[2], c2 = v[0] - v[2];
        const float c1 = v[1] + v[3], c3 = v[1] - v[3];
        v[0] = c0; v[1] = c1; v[2] = c2; v[3] = c3;
    }
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const bool lo = (lane & h) == 0u;
        for (uint e = 0u; e < E; ++e) {
            const float o = simd_shuffle_xor(v[e], h);
            v[e] = lo ? (v[e] + o) : (o - v[e]);
        }
    }
    for (uint e = 0u; e < E; ++e) {
        buf[sg * BSTRIDE + lane * E + e] = v[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk = tid & 7u;
    const uint c = tid >> 3u;
    const float inv = rsqrt(float(Rot));
    for (uint e = 0u; e < E; ++e) {
        float u = buf[blk * BSTRIDE + e * 32u + c];
        for (uint h = 1u; h < 8u; h <<= 1u) {
            const float o = simd_shuffle_xor(u, h);
            u = ((blk & h) == 0u) ? (u + o) : (o - u);
        }
        buf[blk * BSTRIDE + e * 32u + c] = u * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0u; e < E; ++e) {
        result[base + tid * E + e] = buf[sg * BSTRIDE + lane * E + e];
    }
}
} // namespace q4bg

// @section fwht_sign_rows
const uint tid = thread_position_in_threadgroup.x;
const uint block = threadgroup_position_in_grid.x * uint(ROT);
const size_t base = size_t(threadgroup_position_in_grid.z) * uint(WIDTH) + block;
threadgroup float buf[8 * (ROT / 8 + 4)];
q4bg::fwht_fast<ROT>(src, signs, result, base, block, buf, tid);

// @section bg4_gu_swiglu
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid & 31u;
const uint sub = lane >> 3u;
const uint thr = lane & 7u;
const uint base = lane & ~7u;
const uint first = threadgroup_position_in_grid.x * uint(GU_ROWS) + (tid >> 5u) * 2u;
const size_t token = threadgroup_position_in_grid.z;
const size_t pair = token * uint(TOP) + threadgroup_position_in_grid.y;
const uint slot = q4bg::slot_of<EXPERTS>(ids, remap, pair);
const auto x = xr + token * uint(WIDTH);
threadgroup float cache[WIDTH <= 4096 ? WIDTH : 1];
if (WIDTH <= 4096) {
#ifdef __METAL_VERSION__
    for (uint j = tid; j < uint(WIDTH) / 4u; j += 256u) ((threadgroup float4*)cache)[j] = q4bg::load4(x, j);
#else
    for (uint j = tid; j < uint(WIDTH); j += 256u) cache[j] = float(x[j]);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint row_off = (sub >> 1u) + (((sub & 1u) != 0u) ? uint(MID) : 0u);
for (uint offset = 0u; offset < uint(GU_ROWS); offset += 16u) {
    const uint j = first + offset;
    float val = 0.0f;
    if (NHOT > 0 && slot < uint(NHOT)) {
        const size_t row = size_t(slot) * (2u * uint(MID)) + j + row_off;
        if (WIDTH <= 4096)
            q4bg::dot1_sub8<HOT_BITS, WIDTH>(hot_words, hot_scales, hot_biases, row, cache, thr, base, val);
        else
            q4bg::dot1_sub8<HOT_BITS, WIDTH>(hot_words, hot_scales, hot_biases, row, x, thr, base, val);
    } else {
        const uint cold = slot - uint(NHOT);
        const bool low = cold >= uint(NHI);
        const size_t row = size_t(low ? cold - uint(NHI) : cold) * (2u * uint(MID)) + j + row_off;
        if (low) {
            if (WIDTH <= 4096)
                q4bg::dot1_sub8<RLO, WIDTH>(lo_words, lo_scale, lo_scale, row, cache, thr, base, val);
            else
                q4bg::dot1_sub8<RLO, WIDTH>(lo_words, lo_scale, lo_scale, row, x, thr, base, val);
        } else {
            if (WIDTH <= 4096)
                q4bg::dot1_sub8<RHI, WIDTH>(hi_words, hi_scale, hi_scale, row, cache, thr, base, val);
            else
                q4bg::dot1_sub8<RHI, WIDTH>(hi_words, hi_scale, hi_scale, row, x, thr, base, val);
        }
    }
    const float up_val = simd_shuffle(val, (sub | 1u) * 8u);
    if (lane == 0u) result[pair * uint(MID) + j] = q4bg::swiglu(val, up_val);
    if (lane == 16u) result[pair * uint(MID) + j + 1u] = q4bg::swiglu(val, up_val);
}

// @section fwht_dn_rows
const uint tid = thread_position_in_threadgroup.x;
const uint block = threadgroup_position_in_grid.x * uint(ROT);
const size_t pair = size_t(threadgroup_position_in_grid.z) * uint(TOP) + threadgroup_position_in_grid.y;
const size_t base = pair * uint(MID) + block;
threadgroup float buf[8 * (ROT / 8 + 4)];
q4bg::fwht_fast<ROT>(src, signs, result, base, block, buf, tid);

// @section bg4_dn_accum
// 16 output columns/TG split into 2 SG-halves (SGs 0..3 even experts, SGs 4..7 odd experts).
// Inside each SG, all 32 lanes process the same expert (zero SIMD divergence) while 4 8-lane
// sub-SGs compute 4 adjacent output columns in parallel using coalesced WPL loads.
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid >> 5u;
const uint lane = tid & 31u;
const uint sub = lane >> 3u;
const uint thr = lane & 7u;
const uint base = lane & ~7u;
const uint sg_half = sg >> 2u;
const uint col_local = (sg & 3u) * 4u + sub;
const uint col = threadgroup_position_in_grid.x * 16u + col_local;
const size_t token = threadgroup_position_in_grid.z;
constexpr bool cached = TOP <= 4096 / MID;
constexpr uint count = cached ? uint(TOP) * uint(MID) : 1u;
threadgroup float cache[count];
threadgroup float tg_part[16];
if (cached) {
#ifdef __METAL_VERSION__
    for (uint j = tid; j < count / 4u; j += 256u) ((threadgroup float4*)cache)[j] = q4bg::load4(act + token * count, j);
#else
    for (uint j = tid; j < count; j += 256u) cache[j] = act[token * count + j];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float acc = 0.0f;
for (uint k = sg_half; k < uint(TOP); k += 2u) {
    const size_t pair = token * uint(TOP) + k;
    const uint slot = q4bg::slot_of<EXPERTS>(ids, remap, pair);
    float v = 0.0f;
    if (NHOT > 0 && slot < uint(NHOT)) {
        const size_t row = size_t(slot) * uint(WIDTH) + col;
        if (cached)
            q4bg::dot1_sub8<HOT_BITS, MID>(hot_words, hot_scales, hot_biases, row, cache + k * uint(MID), thr, base, v);
        else
            q4bg::dot1_sub8<HOT_BITS, MID>(hot_words, hot_scales, hot_biases, row, act + pair * uint(MID), thr, base, v);
    } else {
        const uint cold = slot - uint(NHOT);
        const bool low = cold >= uint(NHI);
        const size_t row = size_t(low ? cold - uint(NHI) : cold) * uint(WIDTH) + col;
        if (low) {
            if (cached)
                q4bg::dot1_sub8<RLO, MID>(lo_words, lo_scale, lo_scale, row, cache + k * uint(MID), thr, base, v);
            else
                q4bg::dot1_sub8<RLO, MID>(lo_words, lo_scale, lo_scale, row, act + pair * uint(MID), thr, base, v);
        } else {
            if (cached)
                q4bg::dot1_sub8<RHI, MID>(hi_words, hi_scale, hi_scale, row, cache + k * uint(MID), thr, base, v);
            else
                q4bg::dot1_sub8<RHI, MID>(hi_words, hi_scale, hi_scale, row, act + pair * uint(MID), thr, base, v);
        }
    }
    acc += float(scores[pair]) * v;
}
if (sg_half == 1u && thr == 0u) tg_part[col_local] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg_half == 0u && thr == 0u) {
    result[token * uint(WIDTH) + col] = T(acc + tg_part[col_local]);
}

// @section bg4_group_routes
// A single threadgroup reserves disjoint multiples of BM in the output.
// The order of pairs within each slot is immaterial. Padding is never read
// as an index. Recycle the histogram for models with more than 256 slots.
const uint tid = thread_position_in_threadgroup.x;
threadgroup atomic_uint cursor[256];
threadgroup atomic_uint next_base;
if (tid == 0u) atomic_store_explicit(&next_base, 0u, memory_order_relaxed);
for (uint p = tid; p < uint(CAPACITY); p += 256u) result[p] = 0xffffffffu;
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
for (uint first = 0u; first < uint(EXPERTS); first += 256u) {
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < uint(PAIRS); p += 256u) {
        const uint e = q4bg::slot_of<EXPERTS>(ids, remap, p) - first;
        if (e < 256u) atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = atomic_load_explicit(&cursor[tid], memory_order_relaxed);
    if (n != 0u) {
        const uint padded = ((n + uint(BM) - 1u) / uint(BM)) * uint(BM);
        const uint start = atomic_fetch_add_explicit(&next_base, padded, memory_order_relaxed);
        atomic_store_explicit(&cursor[tid], start, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < uint(PAIRS); p += 256u) {
        const uint e = q4bg::slot_of<EXPERTS>(ids, remap, p) - first;
        if (e < 256u) {
            const uint dst = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            result[dst] = p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// @section bg4_gu_tile
const uint tid = thread_position_in_threadgroup.x;
const auto pairs = order + threadgroup_position_in_grid.y * uint(BM);
if (pairs[0] == 0xffffffffu) return;
const uint slot = q4bg::slot_of<EXPERTS>(ids, remap, pairs[0]);
const uint col = threadgroup_position_in_grid.x * (BM == 32 ? 32u : 16u);
union TgMem {
    half ab[BM == 32 ? 6912 : 2];
    float sums[BM == 32 ? 2048 : 1];
};
threadgroup TgMem tg_mem;
if (NHOT > 0 && slot < uint(NHOT)) {
    const size_t row = size_t(slot) * (2u * uint(MID)) + col;
    q4bg::tile<HOT_BITS, WIDTH, MID, TOP, BM, true>(hot_words, hot_scales, hot_biases, row, col, xr, pairs, result, tg_mem.ab, tg_mem.sums, tid);
    return;
}
const uint cold = slot - uint(NHOT);
const bool low = cold >= uint(NHI);
const size_t row = size_t(low ? cold - uint(NHI) : cold) * (2u * uint(MID)) + col;
if (low)
    q4bg::tile<RLO, WIDTH, MID, TOP, BM, true>(lo_words, lo_scale, lo_scale, row, col, xr, pairs, result, tg_mem.ab, tg_mem.sums, tid);
else
    q4bg::tile<RHI, WIDTH, MID, TOP, BM, true>(hi_words, hi_scale, hi_scale, row, col, xr, pairs, result, tg_mem.ab, tg_mem.sums, tid);

// @section bg4_dn_tile
const uint tid = thread_position_in_threadgroup.x;
const auto pairs = order + threadgroup_position_in_grid.y * uint(BM);
if (pairs[0] == 0xffffffffu) return;
const uint slot = q4bg::slot_of<EXPERTS>(ids, remap, pairs[0]);
const uint col = threadgroup_position_in_grid.x * (BM == 32 ? 64u : 32u);
union TgMem {
    half ab[BM == 32 ? 6912 : 2];
    float sums[BM == 32 ? 2048 : 1];
};
threadgroup TgMem tg_mem;
if (NHOT > 0 && slot < uint(NHOT)) {
    const size_t row = size_t(slot) * uint(WIDTH) + col;
    q4bg::tile<HOT_BITS, MID, WIDTH, TOP, BM, false>(hot_words, hot_scales, hot_biases, row, col, act, pairs, result, tg_mem.ab, tg_mem.sums, tid);
    return;
}
const uint cold = slot - uint(NHOT);
const bool low = cold >= uint(NHI);
const size_t row = size_t(low ? cold - uint(NHI) : cold) * uint(WIDTH) + col;
if (low)
    q4bg::tile<RLO, MID, WIDTH, TOP, BM, false>(lo_words, lo_scale, lo_scale, row, col, act, pairs, result, tg_mem.ab, tg_mem.sums, tid);
else
    q4bg::tile<RHI, MID, WIDTH, TOP, BM, false>(hi_words, hi_scale, hi_scale, row, col, act, pairs, result, tg_mem.ab, tg_mem.sums, tid);

// @section bg4_reduce
// Tile stores scatter to original pair indices. Sum in router order so
// execution order cannot change rounding, even for repeated expert IDs.
const uint col = thread_position_in_grid.x;
const size_t token = thread_position_in_grid.z;
float acc = 0.0f;
for (uint k = 0u; k < uint(TOP); ++k) {
    const size_t pair = token * uint(TOP) + k;
    acc += float(scores[pair]) * partials[pair * uint(WIDTH) + col];
}
result[token * uint(WIDTH) + col] = T(acc);
// @section end
