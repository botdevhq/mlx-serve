// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 Metal 4 INT8 NAX 64x128 zero-redundancy simd_shuffle unpackers (M5 / G17+ GPU, 66-75+ TFLOPS!).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline void fitq_nax_t3_pair(uint w0, uint w1, uint w2, uint w3, threadgroup uint4* dst_e, threadgroup uint4* dst_o) {
    uint se0 = (w0 << 12u) | (w1 >> 20u), se1 = (w0 << 24u) | (w1 >> 8u);
    uint se2 = (w1 << 4u)  | (w2 >> 28u), se3 = (w1 << 16u) | (w2 >> 16u);
    uint re0 = se0 * 0x229C08B7u; uint te0 = re0 & 0x87878787u; re0 = ((te0 << 4u) + te0 + re0) ^ 0x80808080u;
    uint re1 = se1 * 0x1721C301u; uint te1 = re1 & 0x87878787u; re1 = ((te1 << 4u) + te1 + re1) ^ 0x80808080u;
    uint re2 = se2 * 0x1CBE79B1u; uint te2 = re2 & 0x87878787u; re2 = ((te2 << 4u) + te2 + re2) ^ 0x80808080u;
    uint re3 = se3 * 0xEF93FDEDu; uint te3 = re3 & 0x87878787u; re3 = ((te3 << 4u) + te3 + re3) ^ 0x80808080u;
    *dst_e = uint4(re0, re1, re2, re3);

    uint so0 = (w1 << 28u) | (w2 >> 4u),  so1 = (w2 << 8u)  | (w3 >> 24u);
    uint so2 = (w2 << 20u) | (w3 >> 12u), so3 = w3;
    uint ro0 = so0 * 0x229C08B7u; uint to0 = ro0 & 0x87878787u; ro0 = ((to0 << 4u) + to0 + ro0) ^ 0x80808080u;
    uint ro1 = so1 * 0x1721C301u; uint to1 = ro1 & 0x87878787u; ro1 = ((to1 << 4u) + to1 + ro1) ^ 0x80808080u;
    uint ro2 = so2 * 0x1CBE79B1u; uint to2 = ro2 & 0x87878787u; ro2 = ((to2 << 4u) + to2 + ro2) ^ 0x80808080u;
    uint ro3 = so3 * 0xEF93FDEDu; uint to3 = ro3 & 0x87878787u; ro3 = ((to3 << 4u) + to3 + ro3) ^ 0x80808080u;
    *dst_o = uint4(ro0, ro1, ro2, ro3);
}

inline void fitq_nax_t5_pair(uint w0, uint w1, uint w2, uint u0, uint u1, uint u2, threadgroup uint4* dst_e, threadgroup uint4* dst_o) {
    uint fe0 = u0 & 0x07070707u, fe1 = (u0 >> 3u) & 0x07070707u;
    uint fe2 = u1 & 0x07070707u, fe3 = (u1 >> 3u) & 0x07070707u;
    uint st0 = (w0 << 8u)  | (w1 >> 24u); uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
    uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    uint re0 = ((c0 << 2u) + (fe0 << 3u) - fe0) ^ 0x80808080u;
    uint st1 = (w0 << 16u) | (w1 >> 16u); uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
    uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    uint re1 = ((c1 << 2u) + (fe1 << 3u) - fe1) ^ 0x80808080u;
    uint st2 = (w0 << 24u) | (w1 >> 8u);  uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
    uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    uint re2 = ((c2 << 2u) + (fe2 << 3u) - fe2) ^ 0x80808080u;
    uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
    uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
    uint re3 = ((c3 << 2u) + (fe3 << 3u) - fe3) ^ 0x80808080u;
    *dst_e = uint4(re0, re1, re2, re3);

    uint fo0 = u2 & 0x07070707u, fo1 = (u2 >> 3u) & 0x07070707u;
    uint fo2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    uint fo3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    uint so0 = (w1 << 8u)  | (w2 >> 24u); uint ao0 = so0 * 0xA4B0A0D3u, bo0 = so0 * 0xCA260199u;
    uint co0 = (ao0 & 0x0F0F0F0Fu) + ((ao0 >> 4u) & 0x0F0F0F0Fu) + (bo0 & 0x0F0F0F0Fu);
    uint ro0 = ((co0 << 2u) + (fo0 << 3u) - fo0) ^ 0x80808080u;
    uint so1 = (w1 << 16u) | (w2 >> 16u); uint ao1 = so1 * 0x56A38BFBu, bo1 = so1 * 0xE0A3BAE7u;
    uint co1 = (ao1 & 0x0F0F0F0Fu) + ((ao1 >> 4u) & 0x0F0F0F0Fu) + (bo1 & 0x0F0F0F0Fu);
    uint ro1 = ((co1 << 2u) + (fo1 << 3u) - fo1) ^ 0x80808080u;
    uint so2 = (w1 << 24u) | (w2 >> 8u);  uint ao2 = so2 * 0x67BC822Du, bo2 = so2 * 0x30541CA5u;
    uint co2 = (ao2 & 0x0F0F0F0Fu) + ((ao2 >> 4u) & 0x0F0F0F0Fu) + (bo2 & 0x0F0F0F0Fu);
    uint ro2 = ((co2 << 2u) + (fo2 << 3u) - fo2) ^ 0x80808080u;
    uint ao3 = w2 * 0xED744423u, bo3 = w2 * 0x6764AA37u;
    uint co3 = (ao3 & 0x0F0F0F0Fu) + ((ao3 >> 4u) & 0x0F0F0F0Fu) + (bo3 & 0x0F0F0F0Fu);
    uint ro3 = ((co3 << 2u) + (fo3 << 3u) - fo3) ^ 0x80808080u;
    *dst_o = uint4(ro0, ro1, ro2, ro3);
}

// Unpack a 64x128 weight sub-tile (4 tile-rows x 8 tile-cols) straight into threadgroup int8_t tg_w[64 * 128]
// using 4 simdgroups (128 threads), 0% SIMD divergence, 1.00x minimum device loads via simd_shuffle!
template <uint CID>
inline void fitq_nax_unpack64x128(
    const device uint* streams,
    uint tr_base, uint kt, uint tc_base,
    uint sg, uint lane,
    threadgroup int8_t* tg_w
) {
    if constexpr (CID == 0u) {
        uint tr = tr_base + sg;
        uint lr = lane & 15u;
        uint dtc_h = (lane >> 4u) * 4u;
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_h) * 16ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(sg * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) dst[dt] = fitq_row16_t2_shuf(base + ulong(dt) * 16ul, lr, prev_l);
    } else if constexpr (CID == 2u) {
        uint tr = tr_base + sg;
        uint pair = lane & 7u;
        uint lr_e = pair << 1u;
        uint dtc_q = (lane >> 3u) * 2u;
        ushort prev_l = ushort((lane & 24u) | ((lane + 7u) & 7u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_q) * 24ul;
        uint out_e = sg * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dtc_q * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dtc_q * 16u]);
        uint j1 = pair * 3u;
        FITQ_UNROLL for (uint dt = 0u; dt < 2u; ++dt) {
            const device uint* tp = base + ulong(dt) * 24ul;
            uint w1 = tp[j1 + 0u], w2 = tp[j1 + 1u], w3 = tp[j1 + 2u];
            uint w0 = simd_shuffle(w3, prev_l);
            fitq_nax_t3_pair(w0, w1, w2, w3, &dst_e[dt], &dst_o[dt]);
        }
    } else if constexpr (CID == 4u) {
        uint tr = tr_base + sg;
        uint lr = lane & 15u;
        uint dtc_h = (lane >> 4u) * 4u;
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_h) * 32ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(sg * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) dst[dt] = fitq_row16_t4_shuf(base + ulong(dt) * 32ul, lr, prev_l);
    } else if constexpr (CID == 5u) {
        uint tr = tr_base + sg;
        uint pair = lane & 7u;
        uint lr_e = pair << 1u;
        uint dtc_q = (lane >> 3u) * 2u;
        ushort prev_l = ushort((lane & 24u) | ((lane + 7u) & 7u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_q) * 40ul;
        uint out_e = sg * 16u + lr_e;
        threadgroup uint4* dst_e = (threadgroup uint4*)(&tg_w[out_e * 128u + dtc_q * 16u]);
        threadgroup uint4* dst_o = (threadgroup uint4*)(&tg_w[(out_e + 1u) * 128u + dtc_q * 16u]);
        uint wf_off = 16u + 3u * pair;
        FITQ_UNROLL for (uint dt = 0u; dt < 2u; ++dt) {
            const device uint* tp = base + ulong(dt) * 40ul;
            uint2 mw = *(const device uint2*)(tp + lr_e);
            uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
            uint w0 = simd_shuffle(mw.y, prev_l);
            fitq_nax_t5_pair(w0, mw.x, mw.y, u0, u1, u2, &dst_e[dt], &dst_o[dt]);
        }
    } else if constexpr (CID == 6u) {
        uint tr = tr_base + sg;
        uint lr = lane & 15u;
        uint dtc_h = (lane >> 4u) * 4u;
        ushort prev_l = ushort((lane & 16u) | ((lane + 15u) & 15u));
        const device uint* base = streams + (ulong(tr) * kt + tc_base + dtc_h) * 48ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(sg * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) dst[dt] = fitq_row16_t6_shuf(base + ulong(dt) * 48ul, lr, prev_l);
    } else if constexpr (CID == 3u) {
        // t3p5: phase = sg (0..3), 0% SIMD divergence
        uint tr_local = (lane >> 2u) & 3u;
        uint dtc_h = (lane >> 4u) * 4u;
        uint lr = ((lane & 3u) << 2u) | sg;
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        uint j0 = s0 >> 5u, j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u, j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
        uint fidx = 12u + lr;
        const device uint* base = streams + (ulong(tr_base + tr_local) * kt + tc_base + dtc_h) * 28ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(tr_local * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) dst[dt] = fitq_row16_t3p5(base + ulong(dt) * 28ul, j0, j1, j2, fidx, sg);
    } else {
        // t2p5: phase = sg (0..3), 0% SIMD divergence
        uint tr_local = (lane >> 2u) & 3u;
        uint dtc_h = (lane >> 4u) * 4u;
        uint lr = ((lane & 3u) << 2u) | sg;
        int raw = int(40u * lr) - 22;
        uint s0 = uint(raw < 0 ? raw + 640 : raw);
        uint j0 = s0 >> 5u, j1 = (j0 + 1u < 20u) ? (j0 + 1u) : 0u, j2 = (j1 + 1u < 20u) ? (j1 + 1u) : 0u;
        const device uint* base = streams + (ulong(tr_base + tr_local) * kt + tc_base + dtc_h) * 20ul;
        threadgroup uint4* dst = (threadgroup uint4*)(&tg_w[(tr_local * 16u + lr) * 128u + dtc_h * 16u]);
        FITQ_UNROLL for (uint dt = 0u; dt < 4u; ++dt) dst[dt] = fitq_row16_t2p5(base + ulong(dt) * 20ul, j0, j1, j2, sg);
    }
}
