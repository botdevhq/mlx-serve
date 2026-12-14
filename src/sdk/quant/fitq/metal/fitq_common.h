// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 normative trellis decoders (generic + zero-divergence row-16 const-shift CTG)
// and SIMD-register Walsh-Hadamard helpers for mlx-serve.
#include <metal_stdlib>
using namespace metal;

#define FITQ_UNROLL _Pragma("clang loop unroll(full)")

constant uint FITQ_SYA_K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
constant uint FITQ_K0[4]    = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint FITQ_K1[4]    = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

struct FitqCodeSpec {
    uint L, kS, W, kS_c, f_bits, is_q2, sc, delta;
    float centre;
};

inline FitqCodeSpec fitq_get_spec(uint code_id) {
    switch (code_id) {
        case 0u: return { 32u,  8u, 16u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; // t2
        case 1u: return { 32u, 10u, 20u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; // t2p5
        case 2u: return { 32u, 12u, 24u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; // t3
        case 3u: return { 24u, 14u, 28u, 6u, 2u, 1u, 1u, 4u,  5376.0f / 256.0f }; // t3p5
        case 4u: return { 32u, 16u, 32u, 8u, 2u, 0u, 1u, 4u,  7296.0f / 256.0f }; // t4
        case 5u: return { 32u, 20u, 40u, 8u, 3u, 0u, 4u, 7u, 29312.0f / 256.0f }; // t5
        default: return { 32u, 24u, 48u, 8u, 4u, 0u, 4u, 3u, 28800.0f / 256.0f }; // t6
    }
}

inline float fitq_centre_m128(uint code_id) {
    return fitq_get_spec(code_id).centre - 128.0f;
}

// Generic ring window extractor (handles arbitrary nvals including non-word-aligned B in spec vectors).
template <typename P>
inline uint fitq_extract_window_dev(P words, uint nw, uint B, uint k_step, uint L, uint t) {
    int raw = int((t + 1u) * k_step) - int(L);
    int rem = raw % int(B);
    uint s0 = uint(rem < 0 ? rem + int(B) : rem);
    if (B == 32u * nw) {
        uint j = s0 >> 5u;
        uint off = s0 & 31u;
        ulong w0 = ulong(words[j]);
        ulong w1 = ulong(words[(j + 1u < nw) ? (j + 1u) : 0u]);
        ulong comb = (w0 << 32u) | w1;
        uint sh = 64u - off - L;
        ulong mask = (L == 32u) ? 0xFFFFFFFFul : ((1ul << L) - 1ul);
        return uint((comb >> sh) & mask);
    }
    uint acc = 0u;
    for (uint k = 0u; k < L; ++k) {
        uint p = s0 + k;
        if (p >= B) p -= B;
        uint bit = (words[p >> 5u] >> (31u - (p & 31u))) & 1u;
        acc = (acc << 1u) | bit;
    }
    return acc;
}

template <typename P>
inline uint fitq_extract_fine_dev(P wf, uint f_bits, uint t) {
    if (f_bits == 2u) {
        uint sh = 2u * (t & 3u);
        return (wf[t >> 2u] >> sh) & 0x03030303u;
    }
    if (f_bits == 4u) {
        uint sh = 4u * (t & 1u);
        return (wf[t >> 1u] >> sh) & 0x0F0F0F0Fu;
    }
    uint g = t >> 3u;
    switch (t & 7u) {
        case 0u: return  wf[3u * g] & 0x07070707u;
        case 1u: return (wf[3u * g] >> 3u) & 0x07070707u;
        case 2u: return  wf[3u * g + 1u] & 0x07070707u;
        case 3u: return (wf[3u * g + 1u] >> 3u) & 0x07070707u;
        case 4u: return  wf[3u * g + 2u] & 0x07070707u;
        case 5u: return (wf[3u * g + 2u] >> 3u) & 0x07070707u;
        case 6u: return ((wf[3u * g] >> 6u) & 0x03030303u) | ((wf[3u * g + 1u] >> 4u) & 0x04040404u);
        default: return ((wf[3u * g + 1u] >> 7u) & 0x01010101u) | ((wf[3u * g + 2u] >> 5u) & 0x06060606u);
    }
}

template <typename P>
inline uint fitq_decode_step_generic(P words, uint nw, uint ns, uint code_id, uint t) {
    FitqCodeSpec sp = fitq_get_spec(code_id);
    if (sp.f_bits != 0u) {
        uint B_c = ns * sp.kS_c;
        uint W_c = (B_c + 31u) >> 5u;
        uint state = fitq_extract_window_dev(words, W_c, B_c, sp.kS_c, sp.L, t);
        uint f = fitq_extract_fine_dev(words + W_c, sp.f_bits, t);
        uint A = state * FITQ_K0[t & 3u];
        uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
        if (sp.is_q2 == 0u) {
            uint B_ = state * FITQ_K1[t & 3u];
            c = c + (B_ & 0x0F0F0F0Fu);
        }
        return sp.sc * c + sp.delta * f;
    } else {
        uint B = ns * sp.kS;
        uint state = fitq_extract_window_dev(words, nw, B, sp.kS, sp.L, t);
        uint r1 = state * FITQ_SYA_K[t & 3u];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
}

// ============================================================================
// Zero-Divergence Row-16 Compile-Time-Constant Direct-to-INT8 Decoders
// Each call decodes ALL 16 signed int8 weights (q - 128) for one row `lr in 0..15`
// of a 16x16 FITQ tile -> uint4(r0, r1, r2, r3), directly from device L1!
// Zero threadgroup memory, zero barriers, 0% SIMD branch divergence!
// ============================================================================

// t2 (CID=0, W=16): ALL lr have off==8! 1 load + 1-cycle simd_shuffle!
inline uint4 fitq_row16_t2_shuf(const device uint* tp, uint lr, ushort prev_lane) {
    uint w1 = tp[lr];
    uint w0 = simd_shuffle(w1, prev_lane);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = w1  * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t2(const device uint* tp, uint j0, uint j1) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = w1  * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t2p5 (CID=1, W=20): phase = lr & 3 (uniform per simdgroup)
inline uint4 fitq_row16_t2p5(const device uint* tp, uint j0, uint j1, uint j2, uint phase) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint st0, st1, st2, st3;
    if (phase == 0u) {
        uint w2 = tp[j2];
        st0 = (w0 << 10u) | (w1 >> 22u);
        st1 = (w0 << 20u) | (w1 >> 12u);
        st2 = (w0 << 30u) | (w1 >> 2u);
        st3 = (w1 << 8u)  | (w2 >> 24u);
    } else if (phase == 1u) {
        uint w2 = tp[j2];
        st0 = (w0 << 18u) | (w1 >> 14u);
        st1 = (w0 << 28u) | (w1 >> 4u);
        st2 = (w1 << 6u)  | (w2 >> 26u);
        st3 = (w1 << 16u) | (w2 >> 16u);
    } else if (phase == 2u) {
        uint w2 = tp[j2];
        st0 = (w0 << 26u) | (w1 >> 6u);
        st1 = (w1 << 4u)  | (w2 >> 28u);
        st2 = (w1 << 14u) | (w2 >> 18u);
        st3 = (w1 << 24u) | (w2 >> 8u);
    } else {
        st0 = (w0 << 2u)  | (w1 >> 30u);
        st1 = (w0 << 12u) | (w1 >> 20u);
        st2 = (w0 << 22u) | (w1 >> 10u);
        st3 = w1;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t3 (CID=2, W=24): sub = lr & 1 (0=even, 1=odd, uniform per simdgroup)
inline uint4 fitq_row16_t3(const device uint* tp, uint j0, uint j1, uint j2, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
    uint st0, st1, st2, st3;
    if (!is_odd) {
        st0 = (w0 << 12u) | (w1 >> 20u);
        st1 = (w0 << 24u) | (w1 >> 8u);
        st2 = (w1 << 4u)  | (w2 >> 28u);
        st3 = (w1 << 16u) | (w2 >> 16u);
    } else {
        st0 = (w0 << 28u) | (w1 >> 4u);
        st1 = (w1 << 8u)  | (w2 >> 24u);
        st2 = (w1 << 20u) | (w2 >> 12u);
        st3 = w2;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t3p5 (CID=3, W=28): phase = lr & 3 (uniform per simdgroup)
inline uint4 fitq_row16_t3p5(const device uint* tp, uint j0, uint j1, uint j2, uint fidx, uint phase) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0, st1, st2, st3;
    if (phase == 0u) {
        st0 = ((w0 << 6u)  | (w1 >> 26u)) & 0xFFFFFFu;
        st1 = ((w0 << 12u) | (w1 >> 20u)) & 0xFFFFFFu;
        st2 = ((w0 << 18u) | (w1 >> 14u)) & 0xFFFFFFu;
        st3 = (w1 >> 8u) & 0xFFFFFFu;
    } else if (phase == 1u) {
        st0 = (w0 >> 2u) & 0xFFFFFFu;
        st1 = ((w0 << 4u)  | (w1 >> 28u)) & 0xFFFFFFu;
        st2 = ((w0 << 10u) | (w1 >> 22u)) & 0xFFFFFFu;
        st3 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFFu;
    } else if (phase == 2u) {
        uint w2 = tp[j2];
        st0 = ((w0 << 22u) | (w1 >> 10u)) & 0xFFFFFFu;
        st1 = (w1 >> 4u) & 0xFFFFFFu;
        st2 = ((w1 << 2u)  | (w2 >> 30u)) & 0xFFFFFFu;
        st3 = ((w1 << 8u)  | (w2 >> 24u)) & 0xFFFFFFu;
    } else {
        st0 = ((w0 << 14u) | (w1 >> 18u)) & 0xFFFFFFu;
        st1 = ((w0 << 20u) | (w1 >> 12u)) & 0xFFFFFFu;
        st2 = (w1 >> 6u) & 0xFFFFFFu;
        st3 = w1 & 0xFFFFFFu;
    }
    uint a0 = st0 * 0xA4B0A0D3u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a1 = st1 * 0x56A38BFBu;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a2 = st2 * 0x67BC822Du;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = st3 * 0xED744423u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t4 (CID=4, W=32): ALL lr have off==8! 1 coarse load + 1-cycle simd_shuffle!
inline uint4 fitq_row16_t4_shuf(const device uint* tp, uint lr, ushort prev_lane) {
    uint w1 = tp[lr], fn = tp[16u + lr];
    uint w0 = simd_shuffle(w1, prev_lane);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t4(const device uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t5 (CID=5, W=40): coarse off==8, fine split by is_odd (uniform per simdgroup)
inline uint4 fitq_row16_t5(const device uint* tp, uint j0, uint j1, uint wf_off, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1];
    const device uint* wf = tp + wf_off;
    uint f0, f1, f2, f3;
    if (!is_odd) {
        uint u0 = wf[0], u1 = wf[1];
        f0 = u0 & 0x07070707u;
        f1 = (u0 >> 3u) & 0x07070707u;
        f2 = u1 & 0x07070707u;
        f3 = (u1 >> 3u) & 0x07070707u;
    } else {
        uint u0 = wf[0], u1 = wf[1], u2 = wf[2];
        f0 = u2 & 0x07070707u;
        f1 = (u2 >> 3u) & 0x07070707u;
        f2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        f3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    }
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint r0 = ((c0 << 2u) + (f0 << 3u) - f0) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint r1 = ((c1 << 2u) + (f1 << 3u) - f1) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint r2 = ((c2 << 2u) + (f2 << 3u) - f2) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint r3 = ((c3 << 2u) + (f3 << 3u) - f3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// t6 (CID=6, W=48): ALL lr have off==8, uint2 fine load + 1-cycle simd_shuffle!
inline uint4 fitq_row16_t6_shuf(const device uint* tp, uint lr, ushort prev_lane) {
    uint w1 = tp[lr];
    uint2 fn = *(const device uint2*)(tp + 16u + (lr << 1u));
    uint w0 = simd_shuffle(w1, prev_lane);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t6(const device uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint2 fn = *(const device uint2*)(tp + fidx);
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fn.x & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fn.x >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fn.y & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fn.y >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// ============================================================================
// Contiguous Single-tr Multi-Tile SIMDgroup Mapping (4 SGs = 128 threads/TG)
//   t2/t4/t6: 4 tr/TG (64 rows/TG), STEP_TC = 2, 1-cycle simd_shuffle coarse!
//   t3/t5:    2 tr/TG (32 rows/TG), STEP_TC = 4, 0% divergence!
//   t2p5/t3p5:1 tr/TG (16 rows/TG), STEP_TC = 8, 0% divergence!
// ============================================================================
template <uint CID>
struct FitqCtgMap {
    uint tr;
    uint lr;
    uint dt;
    uint j0, j1, j2, fidx, phase;
    enum : uint {
        W_tot   = (CID == 0u) ? 16u : (CID == 1u) ? 20u : (CID == 2u) ? 24u :
                  (CID == 3u) ? 28u : (CID == 4u) ? 32u : (CID == 5u) ? 40u : 48u,
        TR_PER_TG = (CID == 1u || CID == 3u) ? 1u : (CID == 2u || CID == 5u) ? 2u : 4u,
        STEP_TC   = (CID == 1u || CID == 3u) ? 8u : (CID == 2u || CID == 5u) ? 4u : 2u
    };
};

template <uint CID>
inline FitqCtgMap<CID> fitq_ctg_map(uint gid_x, uint sg, uint lane) {
    FitqCtgMap<CID> m;
    if constexpr (CID == 2u || CID == 5u) {
        m.tr    = gid_x * 2u + (sg >> 1u);
        m.phase = sg & 1u;
        m.lr    = ((lane & 7u) << 1u) | m.phase;
        m.dt    = lane >> 3u; // 0..3
    } else if constexpr (CID == 1u || CID == 3u) {
        m.tr    = gid_x;
        m.phase = sg;
        m.lr    = ((lane & 3u) << 2u) | m.phase;
        m.dt    = lane >> 2u; // 0..7
    } else {
        m.tr    = gid_x * 4u + sg;
        m.phase = 0u;
        m.lr    = lane & 15u;
        m.dt    = lane >> 4u; // 0..1
    }
    if constexpr (CID == 0u || CID == 4u || CID == 6u) {
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u;
        m.fidx = (CID == 4u) ? (16u + m.lr) : (CID == 6u) ? (16u + (m.lr << 1u)) : 0u;
    } else if constexpr (CID == 1u) {
        int raw = int(40u * m.lr) - 22;
        uint s0 = uint(raw < 0 ? raw + 640 : raw);
        m.j0 = s0 >> 5u;
        m.j1 = (m.j0 + 1u < 20u) ? (m.j0 + 1u) : 0u;
        m.j2 = (m.j1 + 1u < 20u) ? (m.j1 + 1u) : 0u;
        m.fidx = 0u;
    } else if constexpr (CID == 2u) {
        int raw = int(48u * m.lr) - 20;
        uint s0 = uint(raw < 0 ? raw + 768 : raw);
        m.j0 = s0 >> 5u;
        m.j1 = (m.j0 + 1u < 24u) ? (m.j0 + 1u) : 0u;
        m.j2 = (m.j1 + 1u < 24u) ? (m.j1 + 1u) : 0u;
        m.fidx = 0u;
    } else if constexpr (CID == 3u) {
        int raw = int(24u * m.lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        m.j0 = s0 >> 5u;
        m.j1 = (m.j0 + 1u < 12u) ? (m.j0 + 1u) : 0u;
        m.j2 = (m.j1 + 1u < 12u) ? (m.j1 + 1u) : 0u;
        m.fidx = 12u + m.lr;
    } else { // CID == 5u
        m.j0 = (m.lr + 15u) & 15u; m.j1 = m.lr; m.j2 = 0u;
        m.fidx = 16u + 3u * (m.lr >> 1u);
    }
    return m;
}

template <uint CID>
inline uint4 fitq_decode_ctg(const device uint* tp, thread const FitqCtgMap<CID>& m, uint lane) {
    if constexpr (CID == 0u) {
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        return fitq_row16_t2_shuf(tp, m.lr, prev_l);
    } else if constexpr (CID == 1u) {
        return fitq_row16_t2p5(tp, m.j0, m.j1, m.j2, m.phase);
    } else if constexpr (CID == 2u) {
        return fitq_row16_t3(tp, m.j0, m.j1, m.j2, m.phase != 0u);
    } else if constexpr (CID == 3u) {
        return fitq_row16_t3p5(tp, m.j0, m.j1, m.j2, m.fidx, m.phase);
    } else if constexpr (CID == 4u) {
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        return fitq_row16_t4_shuf(tp, m.lr, prev_l);
    } else if constexpr (CID == 5u) {
        return fitq_row16_t5(tp, m.j0, m.j1, m.fidx, m.phase != 0u);
    } else {
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        return fitq_row16_t6_shuf(tp, m.lr, prev_l);
    }
}

template <uint CID>
inline float fitq_ctg_reduce(float acc) {
    if constexpr (CID == 1u || CID == 3u) {
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
    } else if constexpr (CID == 2u || CID == 5u) {
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 16u);
    } else {
        acc += simd_shuffle_xor(acc, 16u);
    }
    return acc;
}

// Sign bitmask helper: LSB-first bit i -> +1.0f if 0, -1.0f if 1.
inline float fitq_sign_bit(const device uint* signs, uint idx) {
    return ((signs[idx >> 5u] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}
inline float fitq_sign_bit(const constant uint* signs, uint idx) {
    return ((signs[idx >> 5u] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

// Fast 128-element unscaled FWHT in registers across ONE simdgroup (32 lanes x float4, 0 barriers!)
// Layout: lane `ln` holds indices [ln, ln+32, ln+64, ln+96].
inline void fitq_fwht128_unscaled(thread float4& v, uint ln) {
    // Stages 1, 2, 4, 8, 16 via simd_shuffle_xor (within each 32-element stride)
    FITQ_UNROLL for (uint m = 1u; m < 32u; m <<= 1u) {
        float4 o = simd_shuffle_xor(v, ushort(m));
        bool hi = (ln & m) != 0u;
        v = hi ? (o - v) : (v + o);
    }
    // Stage 32 (between x/y and z/w)
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    // Stage 64
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}

// Fast 8-element in-register FWHT
inline void fitq_fwht8_regs(thread float a[8]) {
    float t0 = a[0] + a[1], t1 = a[0] - a[1];
    float t2 = a[2] + a[3], t3 = a[2] - a[3];
    float t4 = a[4] + a[5], t5 = a[4] - a[5];
    float t6 = a[6] + a[7], t7 = a[6] - a[7];
    float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
    float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
    a[0] = u0 + u4; a[1] = u1 + u5; a[2] = u2 + u6; a[3] = u3 + u7;
    a[4] = u0 - u4; a[5] = u1 - u5; a[6] = u2 - u6; a[7] = u3 - u7;
}

// ============================================================================
// Threadgroup-staged Row-16 Decoders (fed by 100%-coalesced 128-bit uint4 multi-tile bursts!)
// ============================================================================
inline uint4 fitq_row16_t2_tg(const threadgroup uint* tp, uint j0, uint j1) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = w1  * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t2p5_tg(const threadgroup uint* tp, uint j0, uint j1, uint j2, uint phase) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint st0, st1, st2, st3;
    if (phase == 0u) {
        uint w2 = tp[j2];
        st0 = (w0 << 10u) | (w1 >> 22u); st1 = (w0 << 20u) | (w1 >> 12u);
        st2 = (w0 << 30u) | (w1 >> 2u);  st3 = (w1 << 8u)  | (w2 >> 24u);
    } else if (phase == 1u) {
        uint w2 = tp[j2];
        st0 = (w0 << 18u) | (w1 >> 14u); st1 = (w0 << 28u) | (w1 >> 4u);
        st2 = (w1 << 6u)  | (w2 >> 26u); st3 = (w1 << 16u) | (w2 >> 16u);
    } else if (phase == 2u) {
        uint w2 = tp[j2];
        st0 = (w0 << 26u) | (w1 >> 6u);  st1 = (w1 << 4u)  | (w2 >> 28u);
        st2 = (w1 << 14u) | (w2 >> 18u); st3 = (w1 << 24u) | (w2 >> 8u);
    } else {
        st0 = (w0 << 2u)  | (w1 >> 30u); st1 = (w0 << 12u) | (w1 >> 20u);
        st2 = (w0 << 22u) | (w1 >> 10u); st3 = w1;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t3_tg(const threadgroup uint* tp, uint j0, uint j1, uint j2, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
    uint st0, st1, st2, st3;
    if (!is_odd) {
        st0 = (w0 << 12u) | (w1 >> 20u); st1 = (w0 << 24u) | (w1 >> 8u);
        st2 = (w1 << 4u)  | (w2 >> 28u); st3 = (w1 << 16u) | (w2 >> 16u);
    } else {
        st0 = (w0 << 28u) | (w1 >> 4u);  st1 = (w1 << 8u)  | (w2 >> 24u);
        st2 = (w1 << 20u) | (w2 >> 12u); st3 = w2;
    }
    uint r0 = st0 * 0x229C08B7u; uint t0 = r0 & 0x87878787u; r0 = ((t0 << 4u) + t0 + r0) ^ 0x80808080u;
    uint r1 = st1 * 0x1721C301u; uint t1 = r1 & 0x87878787u; r1 = ((t1 << 4u) + t1 + r1) ^ 0x80808080u;
    uint r2 = st2 * 0x1CBE79B1u; uint t2 = r2 & 0x87878787u; r2 = ((t2 << 4u) + t2 + r2) ^ 0x80808080u;
    uint r3 = st3 * 0xEF93FDEDu; uint t3 = r3 & 0x87878787u; r3 = ((t3 << 4u) + t3 + r3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t3p5_tg(const threadgroup uint* tp, uint j0, uint j1, uint j2, uint fidx, uint phase) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0, st1, st2, st3;
    if (phase == 0u) {
        st0 = ((w0 << 6u)  | (w1 >> 26u)) & 0xFFFFFFu;
        st1 = ((w0 << 12u) | (w1 >> 20u)) & 0xFFFFFFu;
        st2 = ((w0 << 18u) | (w1 >> 14u)) & 0xFFFFFFu;
        st3 = (w1 >> 8u) & 0xFFFFFFu;
    } else if (phase == 1u) {
        st0 = (w0 >> 2u) & 0xFFFFFFu;
        st1 = ((w0 << 4u)  | (w1 >> 28u)) & 0xFFFFFFu;
        st2 = ((w0 << 10u) | (w1 >> 22u)) & 0xFFFFFFu;
        st3 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFFu;
    } else if (phase == 2u) {
        uint w2 = tp[j2];
        st0 = ((w0 << 22u) | (w1 >> 10u)) & 0xFFFFFFu;
        st1 = (w1 >> 4u) & 0xFFFFFFu;
        st2 = ((w1 << 2u)  | (w2 >> 30u)) & 0xFFFFFFu;
        st3 = ((w1 << 8u)  | (w2 >> 24u)) & 0xFFFFFFu;
    } else {
        st0 = ((w0 << 14u) | (w1 >> 18u)) & 0xFFFFFFu;
        st1 = ((w0 << 20u) | (w1 >> 12u)) & 0xFFFFFFu;
        st2 = (w1 >> 6u) & 0xFFFFFFu;
        st3 = w1 & 0xFFFFFFu;
    }
    uint a0 = st0 * 0xA4B0A0D3u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a1 = st1 * 0x56A38BFBu;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a2 = st2 * 0x67BC822Du;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = st3 * 0xED744423u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t4_tg(const threadgroup uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1], fn = tp[fidx];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint r0 = ((a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu) + ((fn & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint r1 = ((a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu) + (((fn >> 2u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint r2 = ((a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu) + (((fn >> 4u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint r3 = ((a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu) + (((fn >> 6u) & 0x03030303u) << 2u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t5_tg(const threadgroup uint* tp, uint j0, uint j1, uint wf_off, bool is_odd) {
    uint w0 = tp[j0], w1 = tp[j1];
    const threadgroup uint* wf = tp + wf_off;
    uint f0, f1, f2, f3;
    if (!is_odd) {
        uint u0 = wf[0], u1 = wf[1];
        f0 = u0 & 0x07070707u; f1 = (u0 >> 3u) & 0x07070707u;
        f2 = u1 & 0x07070707u; f3 = (u1 >> 3u) & 0x07070707u;
    } else {
        uint u0 = wf[0], u1 = wf[1], u2 = wf[2];
        f0 = u2 & 0x07070707u; f1 = (u2 >> 3u) & 0x07070707u;
        f2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        f3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    }
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint r0 = ((c0 << 2u) + (f0 << 3u) - f0) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint r1 = ((c1 << 2u) + (f1 << 3u) - f1) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint r2 = ((c2 << 2u) + (f2 << 3u) - f2) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint r3 = ((c3 << 2u) + (f3 << 3u) - f3) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

inline uint4 fitq_row16_t6_tg(const threadgroup uint* tp, uint j0, uint j1, uint fidx) {
    uint w0 = tp[j0], w1 = tp[j1];
    uint fx = tp[fidx], fy = tp[fidx + 1u];
    uint st0 = (w0 << 8u)  | (w1 >> 24u);
    uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint f0 = fx & 0x0F0F0F0Fu;
    uint r0 = ((c0 << 2u) + f0 + (f0 << 1u)) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u);
    uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint f1 = (fx >> 4u) & 0x0F0F0F0Fu;
    uint r1 = ((c1 << 2u) + f1 + (f1 << 1u)) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);
    uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint f2 = fy & 0x0F0F0F0Fu;
    uint r2 = ((c2 << 2u) + f2 + (f2 << 1u)) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint f3 = (fy >> 4u) & 0x0F0F0F0Fu;
    uint r3 = ((c3 << 2u) + f3 + (f3 << 1u)) ^ 0x80808080u;
    return uint4(r0, r1, r2, r3);
}

// ── Zero-barrier 32-lane simd_shuffle 2-tile-at-a-time decode for t2p5/t3/t3p5 ──
// All 32 lanes participate uniformly: ln 0..15 decode tile 0 (row lr=ln), ln 16..31 decode tile 1 (row lr=ln-16).
// Zero threadgroup memory, zero threadgroup_barrier, 100% coalesced contiguous loads!
