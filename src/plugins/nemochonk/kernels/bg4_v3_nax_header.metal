// NemoChonk BG4v3 M5/M6 NAX MPP header (compiled lazily ONLY when device.naxAvailable() is true).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <int Rate>
inline uint nc_bg4_decode_edge_fast(uint edge, uint fine_bits, uint c0, uint c1) {
    constexpr uint FB    = nc_bg4_fbits<Rate>();
    constexpr uint DELTA = nc_bg4_delta<Rate>();
    constexpr uint OFF   = (128u - nc_bg4_bias<Rate>()) * 0x01010101u;
    const uint x  = (edge ^ (edge >> 7u)) ^ NC_BG4_FOLD;
    const uint u0 = x * c0;
    const uint u1 = x * c1 + NC_BG4_ADD1;
    const uint c  = ((u0 >> 3u) & 0x1F1F1F1Fu) + ((u1 >> 3u) & 0x1F1F1F1Fu)
                  + (((u0 & 0x07070707u) + (u1 & 0x07070707u)) << 2u);
    if constexpr (FB == 0u) {
        return (c + OFF) ^ 0x80808080u;
    } else {
        return (c + DELTA * fine_bits + OFF) ^ 0x80808080u;
    }
}

template <int Rate, uint K, typename RowPtr, typename DstPtr>
inline void nc_bg4_decode_block_g(RowPtr rp, thread uint& prev_w, uint g, uint kq, uint c0, uint c1,
                                  DstPtr dst, uint k = K) {
    if (NC_BG4_FAST6 && nc_bg4_ksc<Rate>() == 6u) {
        const uint s = 2u * g + (kq >> 1u);
        const uint prev = kq < 2u ? prev_w : rp[6u * g + 2u];
        const nc_bg4_block6 b = nc_bg4_half6<Rate, K>(rp, prev, s, kq & 1u, k);
        prev_w = rp[6u * g + 5u];
        // The caller already offset dst by kq. Each thread now writes eight consecutive groups.
        dst += 7u * kq;
        #define NC_BG4_I8_6(G) dst[G] = nc_bg4_dec6<Rate, G>(b);
        NC_BG4_I8_6(0u) NC_BG4_I8_6(1u) NC_BG4_I8_6(2u) NC_BG4_I8_6(3u)
        NC_BG4_I8_6(4u) NC_BG4_I8_6(5u) NC_BG4_I8_6(6u) NC_BG4_I8_6(7u)
        #undef NC_BG4_I8_6
        return;
    }
    constexpr uint KSC = nc_bg4_ksc<Rate>();
    constexpr uint FB  = nc_bg4_fbits<Rate>();
    const uint SW = nc_bg4_sw_words<Rate>(k);
    // The loader requires u % 256 == 0 for every ragged expert and L % 256 == 0.
    // Thus K (L or max u) and runtime k have the same even /128 parity for both fine planes.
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
        dst[0]  = nc_bg4_decode_edge_fast<Rate>(((cw.x >> re) | (prev_w << le)) & 0xFFFu, FB == 1u ? ((fw0.x >> sh_e) & 0x01010101u) : ((fw0.x >> sh_e) & 0x03030303u), c0, c1);
        dst[4]  = nc_bg4_decode_edge_fast<Rate>((cw.x >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.x >> sh_o) & 0x01010101u) : ((fw0.y >> sh_e) & 0x03030303u), c0, c1);
        dst[8]  = nc_bg4_decode_edge_fast<Rate>(((cw.y >> re) | (cw.x << le)) & 0xFFFu,   FB == 1u ? ((fw0.y >> sh_e) & 0x01010101u) : ((fw0.z >> sh_e) & 0x03030303u), c0, c1);
        dst[12] = nc_bg4_decode_edge_fast<Rate>((cw.y >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.y >> sh_o) & 0x01010101u) : ((fw0.w >> sh_e) & 0x03030303u), c0, c1);
        dst[16] = nc_bg4_decode_edge_fast<Rate>(((cw.z >> re) | (cw.y << le)) & 0xFFFu,   FB == 1u ? ((fw0.z >> sh_e) & 0x01010101u) : ((fw1.x >> sh_e) & 0x03030303u), c0, c1);
        dst[20] = nc_bg4_decode_edge_fast<Rate>((cw.z >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.z >> sh_o) & 0x01010101u) : ((fw1.y >> sh_e) & 0x03030303u), c0, c1);
        dst[24] = nc_bg4_decode_edge_fast<Rate>(((cw.w >> re) | (cw.z << le)) & 0xFFFu,   FB == 1u ? ((fw0.w >> sh_e) & 0x01010101u) : ((fw1.z >> sh_e) & 0x03030303u), c0, c1);
        dst[28] = nc_bg4_decode_edge_fast<Rate>((cw.w >> ro) & 0xFFFu,                    FB == 1u ? ((fw0.w >> sh_o) & 0x01010101u) : ((fw1.w >> sh_e) & 0x03030303u), c0, c1);
        prev_w = cw.w;
    } else {
        const device uint2* cp = (const device uint2*)(rp + g * 6u);
        const uint2 p0 = cp[0], p1 = cp[1], p2 = cp[2];
        const uint w0 = p0.x, w1 = p0.y, w2 = p1.x, w3 = p1.y, w4 = p2.x, w5 = p2.y;
        const uint s0 = 26u - 6u * kq, l0 = 6u + 6u * kq, s3 = 18u - 6u * kq;
        const bool kq0 = (kq == 0u), kq01 = (kq < 2u);
        const uint r1 = kq0 ? 2u : (34u - 6u * kq), l1 = kq0 ? 0u : (6u * kq - 2u);
        const uint r2 = kq01 ? (10u - 6u * kq) : (42u - 6u * kq), l2 = kq01 ? 0u : (6u * kq - 10u);
        dst[0]  = nc_bg4_decode_edge_fast<Rate>(((w0 >> s0) | (prev_w << l0)) & 0x3FFFu,                 FB == 0u ? 0u : (FB == 1u ? ((fw0.x >> sh_e) & 0x01010101u) : ((fw0.x >> sh_e) & 0x03030303u)), c0, c1);
        dst[4]  = nc_bg4_decode_edge_fast<Rate>((kq0 ? (w0 >> r1) : ((w1 >> r1) | (w0 << l1))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.x >> sh_o) & 0x01010101u) : ((fw0.y >> sh_e) & 0x03030303u)), c0, c1);
        dst[8]  = nc_bg4_decode_edge_fast<Rate>((kq01 ? (w1 >> r2) : ((w2 >> r2) | (w1 << l2))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.y >> sh_e) & 0x01010101u) : ((fw0.z >> sh_e) & 0x03030303u)), c0, c1);
        dst[12] = nc_bg4_decode_edge_fast<Rate>((w2 >> s3) & 0x3FFFu,                                    FB == 0u ? 0u : (FB == 1u ? ((fw0.y >> sh_o) & 0x01010101u) : ((fw0.w >> sh_e) & 0x03030303u)), c0, c1);
        dst[16] = nc_bg4_decode_edge_fast<Rate>(((w3 >> s0) | (w2 << l0)) & 0x3FFFu,                     FB == 0u ? 0u : (FB == 1u ? ((fw0.z >> sh_e) & 0x01010101u) : ((fw1.x >> sh_e) & 0x03030303u)), c0, c1);
        dst[20] = nc_bg4_decode_edge_fast<Rate>((kq0 ? (w3 >> r1) : ((w4 >> r1) | (w3 << l1))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.z >> sh_o) & 0x01010101u) : ((fw1.y >> sh_e) & 0x03030303u)), c0, c1);
        dst[24] = nc_bg4_decode_edge_fast<Rate>((kq01 ? (w4 >> r2) : ((w5 >> r2) | (w4 << l2))) & 0x3FFFu, FB == 0u ? 0u : (FB == 1u ? ((fw0.w >> sh_e) & 0x01010101u) : ((fw1.z >> sh_e) & 0x03030303u)), c0, c1);
        dst[28] = nc_bg4_decode_edge_fast<Rate>((w5 >> s3) & 0x3FFFu,                                    FB == 0u ? 0u : (FB == 1u ? ((fw0.w >> sh_o) & 0x01010101u) : ((fw1.w >> sh_e) & 0x03030303u)), c0, c1);
        prev_w = w5;
    }
}
