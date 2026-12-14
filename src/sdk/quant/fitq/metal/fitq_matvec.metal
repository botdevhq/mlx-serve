// MLX fast Metal kernel body: Roofline FITQ packed decode matvec (M = 1..8) with FUSED rhtOut(128) epilogue!
// - t2/t4/t6: Direct L1 + 1-cycle simd_shuffle coarse sharing (0 barriers in K-loop!)
// - t3/t5: Direct L1 + 1-cycle simd_shuffle pair decoder (0 barriers in K-loop, 2 rows share x4!)
// - FUSE_RHT==1 (M==1, SPLIT_K==1, ROT_OUT==128): 8 SGs (256 threads) = 128 rows/TG -> in-register FWHT128 + out_signs (0 extra launches!)
// - t2p5/t3p5: 100%-coalesced 128-bit uint4 16-tile burst staging into tg_w (1 tr/TG = 16 rows/TG)
// Inputs: x (f32[M, K]), blk_sums (f32[M, NBLK]), streams (u32[nt*kt*W]), s_row (f16[N]), unit_arr (f32[1]), out_signs (u32[...])
// Output: out (OUT_T[M, N]) when SPLIT_K==1, else (f32[SPLIT_K, M, N])
// Templates: OUT_T, CODE_ID, N, K, M, SPLIT_K, NBLK, GROUPS, FUSE_RHT
constexpr uint CID = uint(CODE_ID);
constexpr uint W = FitqCtgMap<CID>::W_tot;

uint tid = thread_position_in_threadgroup.x;
uint sg  = tid >> 5u;
uint ln  = tid & 31u;
uint blk = threadgroup_position_in_grid.x;
uint sk  = threadgroup_position_in_grid.y;
uint g   = threadgroup_position_in_grid.z;
uint nt_g = uint(N) >> 4u;

uint kt = uint(K) >> 4u;
uint k4 = uint(K) >> 2u;
uint tc_per = (kt + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
uint tc_start = sk * tc_per;
uint tc_end = min(kt, tc_start + tc_per);
const device float4* x4_base = (const device float4*)x;

#define FITQ_MV_TILE(rv, xb) do {     FITQ_UNROLL for (int r = 0; r < M; ++r) {         const device float4* xr = x4_base + ulong(uint(r) * uint(GROUPS) + g) * ulong(k4);         acc[r] += dot(float4(as_type<char4>((rv).x)), xr[(xb) + 0u])                 + dot(float4(as_type<char4>((rv).y)), xr[(xb) + 1u])                 + dot(float4(as_type<char4>((rv).z)), xr[(xb) + 2u])                 + dot(float4(as_type<char4>((rv).w)), xr[(xb) + 3u]);     } } while (0)

if constexpr (CID == 2u || CID == 5u) {
    // 4 tr/TG (FUSE_RHT==0, 128 th) or 8 tr/TG (FUSE_RHT==1, 256 th): 0 barriers in K-loop, 2 rows share x4!
    threadgroup float tg_rht[FUSE_RHT ? 128 : 1];
    constexpr uint TR_TG = FUSE_RHT ? 8u : 4u;
    uint tr = blk * TR_TG + sg;
    uint pair = ln & 7u;
    uint lr_e = pair << 1u;
    uint row_e = (tr << 4u) + lr_e;
    if (row_e < uint(N)) {
        uint dt = ln >> 3u; // 0..3
        ushort prev_l = ushort((ln & 24u) | ((ln + 7u) & 7u));
        const device uint* rb = streams + (ulong(g) * ulong(nt_g) + ulong(tr)) * ulong(kt) * ulong(W);
        float acc_e[M], acc_o[M];
        FITQ_UNROLL for (int r = 0; r < M; ++r) { acc_e[r] = 0.0f; acc_o[r] = 0.0f; }

        for (uint tc = tc_start + dt; tc < tc_end; tc += 4u) {
            const device uint* tp = rb + ulong(tc) * ulong(W);
            uint re0, re1, re2, re3, ro0, ro1, ro2, ro3;
            if constexpr (CID == 2u) {
                uint j1 = pair * 3u;
                uint w1 = tp[j1 + 0u], w2 = tp[j1 + 1u], w3 = tp[j1 + 2u];
                uint w0 = simd_shuffle(w3, prev_l);
                uint se0 = (w0 << 12u) | (w1 >> 20u), se1 = (w0 << 24u) | (w1 >> 8u);
                uint se2 = (w1 << 4u)  | (w2 >> 28u), se3 = (w1 << 16u) | (w2 >> 16u);
                re0 = se0 * 0x229C08B7u; uint te0 = re0 & 0x87878787u; re0 = ((te0 << 4u) + te0 + re0) ^ 0x80808080u;
                re1 = se1 * 0x1721C301u; uint te1 = re1 & 0x87878787u; re1 = ((te1 << 4u) + te1 + re1) ^ 0x80808080u;
                re2 = se2 * 0x1CBE79B1u; uint te2 = re2 & 0x87878787u; re2 = ((te2 << 4u) + te2 + re2) ^ 0x80808080u;
                re3 = se3 * 0xEF93FDEDu; uint te3 = re3 & 0x87878787u; re3 = ((te3 << 4u) + te3 + re3) ^ 0x80808080u;

                uint so0 = (w1 << 28u) | (w2 >> 4u),  so1 = (w2 << 8u)  | (w3 >> 24u);
                uint so2 = (w2 << 20u) | (w3 >> 12u), so3 = w3;
                ro0 = so0 * 0x229C08B7u; uint to0 = ro0 & 0x87878787u; ro0 = ((to0 << 4u) + to0 + ro0) ^ 0x80808080u;
                ro1 = so1 * 0x1721C301u; uint to1 = ro1 & 0x87878787u; ro1 = ((to1 << 4u) + to1 + ro1) ^ 0x80808080u;
                ro2 = so2 * 0x1CBE79B1u; uint to2 = ro2 & 0x87878787u; ro2 = ((to2 << 4u) + to2 + ro2) ^ 0x80808080u;
                ro3 = so3 * 0xEF93FDEDu; uint to3 = ro3 & 0x87878787u; ro3 = ((to3 << 4u) + to3 + ro3) ^ 0x80808080u;
            } else {
                uint wf_off = 16u + 3u * pair;
                uint2 mw = *(const device uint2*)(tp + lr_e);
                uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
                uint w0 = simd_shuffle(mw.y, prev_l);
                uint w1 = mw.x, w2 = mw.y;
                uint fe0 = u0 & 0x07070707u, fe1 = (u0 >> 3u) & 0x07070707u;
                uint fe2 = u1 & 0x07070707u, fe3 = (u1 >> 3u) & 0x07070707u;
                uint st0 = (w0 << 8u)  | (w1 >> 24u); uint a0 = st0 * 0xA4B0A0D3u, b0 = st0 * 0xCA260199u;
                uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
                re0 = ((c0 << 2u) + (fe0 << 3u) - fe0) ^ 0x80808080u;
                uint st1 = (w0 << 16u) | (w1 >> 16u); uint a1 = st1 * 0x56A38BFBu, b1 = st1 * 0xE0A3BAE7u;
                uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
                re1 = ((c1 << 2u) + (fe1 << 3u) - fe1) ^ 0x80808080u;
                uint st2 = (w0 << 24u) | (w1 >> 8u);  uint a2 = st2 * 0x67BC822Du, b2 = st2 * 0x30541CA5u;
                uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
                re2 = ((c2 << 2u) + (fe2 << 3u) - fe2) ^ 0x80808080u;
                uint a3 = w1 * 0xED744423u, b3 = w1 * 0x6764AA37u;
                uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
                re3 = ((c3 << 2u) + (fe3 << 3u) - fe3) ^ 0x80808080u;

                uint fo0 = u2 & 0x07070707u, fo1 = (u2 >> 3u) & 0x07070707u;
                uint fo2 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
                uint fo3 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
                uint so0 = (w1 << 8u)  | (w2 >> 24u); uint ao0 = so0 * 0xA4B0A0D3u, bo0 = so0 * 0xCA260199u;
                uint co0 = (ao0 & 0x0F0F0F0Fu) + ((ao0 >> 4u) & 0x0F0F0F0Fu) + (bo0 & 0x0F0F0F0Fu);
                ro0 = ((co0 << 2u) + (fo0 << 3u) - fo0) ^ 0x80808080u;
                uint so1 = (w1 << 16u) | (w2 >> 16u); uint ao1 = so1 * 0x56A38BFBu, bo1 = so1 * 0xE0A3BAE7u;
                uint co1 = (ao1 & 0x0F0F0F0Fu) + ((ao1 >> 4u) & 0x0F0F0F0Fu) + (bo1 & 0x0F0F0F0Fu);
                ro1 = ((co1 << 2u) + (fo1 << 3u) - fo1) ^ 0x80808080u;
                uint so2 = (w1 << 24u) | (w2 >> 8u);  uint ao2 = so2 * 0x67BC822Du, bo2 = so2 * 0x30541CA5u;
                uint co2 = (ao2 & 0x0F0F0F0Fu) + ((ao2 >> 4u) & 0x0F0F0F0Fu) + (bo2 & 0x0F0F0F0Fu);
                ro2 = ((co2 << 2u) + (fo2 << 3u) - fo2) ^ 0x80808080u;
                uint ao3 = w2 * 0xED744423u, bo3 = w2 * 0x6764AA37u;
                uint co3 = (ao3 & 0x0F0F0F0Fu) + ((ao3 >> 4u) & 0x0F0F0F0Fu) + (bo3 & 0x0F0F0F0Fu);
                ro3 = ((co3 << 2u) + (fo3 << 3u) - fo3) ^ 0x80808080u;
            }
            float4 we0 = float4(as_type<char4>(re0)), we1 = float4(as_type<char4>(re1));
            float4 we2 = float4(as_type<char4>(re2)), we3 = float4(as_type<char4>(re3));
            float4 wo0 = float4(as_type<char4>(ro0)), wo1 = float4(as_type<char4>(ro1));
            float4 wo2 = float4(as_type<char4>(ro2)), wo3 = float4(as_type<char4>(ro3));
            uint xb = tc << 2u;
            FITQ_UNROLL for (int r = 0; r < M; ++r) {
                const device float4* xr = x4_base + ulong(uint(r) * uint(GROUPS) + g) * ulong(k4);
                float4 x0 = xr[xb + 0u], x1 = xr[xb + 1u], x2 = xr[xb + 2u], x3 = xr[xb + 3u];
                acc_e[r] += dot(we0, x0) + dot(we1, x1) + dot(we2, x2) + dot(we3, x3);
                acc_o[r] += dot(wo0, x0) + dot(wo1, x1) + dot(wo2, x2) + dot(wo3, x3);
            }
        }
        float cm = fitq_centre_m128(CID);
        float uval = unit_arr[0];
        float sc_e = float(s_row[ulong(g) * uint(N) + row_e]) * uval;
        float sc_o = float(s_row[ulong(g) * uint(N) + row_e + 1u]) * uval;
        FITQ_UNROLL for (int r = 0; r < M; ++r) {
            float ae = acc_e[r]; ae += simd_shuffle_xor(ae, 8u); ae += simd_shuffle_xor(ae, 16u);
            float ao = acc_o[r]; ao += simd_shuffle_xor(ao, 8u); ao += simd_shuffle_xor(ao, 16u);
            if (dt == 0u) {
                float ve, vo;
                if (sk == 0u) {
                    float xs = 0.0f;
                    FITQ_UNROLL for (uint b = 0u; b < uint(NBLK); ++b) xs += blk_sums[(uint(r) * uint(GROUPS) + g) * uint(NBLK) + b];
                    ve = (ae - cm * xs) * sc_e;
                    vo = (ao - cm * xs) * sc_o;
                } else {
                    ve = ae * sc_e;
                    vo = ao * sc_o;
                }
                if constexpr (FUSE_RHT != 0) {
                    tg_rht[(sg << 4u) + lr_e]      = ve;
                    tg_rht[(sg << 4u) + lr_e + 1u] = vo;
                } else if constexpr (SPLIT_K > 1) {
                    ulong base_o = ((ulong(sk) * uint(M) + uint(r)) * uint(GROUPS) + g) * uint(N) + row_e;
                    out[base_o] = OUT_T(ve);
                    out[base_o + 1u] = OUT_T(vo);
                } else {
                    ulong base_o = (ulong(r) * uint(GROUPS) + g) * uint(N) + row_e;
                    out[base_o] = OUT_T(ve);
                    out[base_o + 1u] = OUT_T(vo);
                }
            }
        }
    }
    if constexpr (FUSE_RHT != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint base_c = blk * 128u;
            if (base_c < uint(N)) {
                float4 v = float4(tg_rht[ln + 0u], tg_rht[ln + 32u], tg_rht[ln + 64u], tg_rht[ln + 96u]);
                fitq_fwht128_unscaled(v, ln);
                v *= 0.08838834764831845f;
                ulong g_off = ulong(g) * uint(N) + base_c;
                v.x *= fitq_sign_bit(out_signs, uint(g_off) + ln +  0u);
                v.y *= fitq_sign_bit(out_signs, uint(g_off) + ln + 32u);
                v.z *= fitq_sign_bit(out_signs, uint(g_off) + ln + 64u);
                v.w *= fitq_sign_bit(out_signs, uint(g_off) + ln + 96u);
                out[g_off + ln +  0u] = OUT_T(v.x);
                out[g_off + ln + 32u] = OUT_T(v.y);
                out[g_off + ln + 64u] = OUT_T(v.z);
                out[g_off + ln + 96u] = OUT_T(v.w);
            }
        }
    }
} else if constexpr (CID == 0u || CID == 4u || CID == 6u) {
    // 4 tr/TG (FUSE_RHT==0, 128 th) or 8 tr/TG (FUSE_RHT==1, 256 th): 0 barriers in K-loop!
    threadgroup float tg_rht[FUSE_RHT ? 128 : 1];
    FitqCtgMap<CID> m = fitq_ctg_map<CID>(blk, sg, ln);
    if constexpr (FUSE_RHT != 0) m.tr = blk * 8u + sg;
    uint row = (m.tr << 4u) + m.lr;
    if (row < uint(N)) {
        const device uint* rb = streams + (ulong(g) * ulong(nt_g) + ulong(m.tr)) * ulong(kt) * ulong(W);
        float acc[M];
        FITQ_UNROLL for (int r = 0; r < M; ++r) acc[r] = 0.0f;
        constexpr uint STEP = FitqCtgMap<CID>::STEP_TC;
        uint tc = tc_start + m.dt;
        for (; tc + STEP < tc_end; tc += STEP * 2u) {
            uint4 rv0 = fitq_decode_ctg<CID>(rb + ulong(tc) * W, m, ln);
            uint4 rv1 = fitq_decode_ctg<CID>(rb + ulong(tc + STEP) * W, m, ln);
            FITQ_MV_TILE(rv0, tc << 2u);
            FITQ_MV_TILE(rv1, (tc + STEP) << 2u);
        }
        if (tc < tc_end) {
            uint4 rv0 = fitq_decode_ctg<CID>(rb + ulong(tc) * W, m, ln);
            FITQ_MV_TILE(rv0, tc << 2u);
        }
        float cm = fitq_centre_m128(CID);
        float scale = float(s_row[ulong(g) * uint(N) + row]) * unit_arr[0];
        FITQ_UNROLL for (int r = 0; r < M; ++r) {
            float a = fitq_ctg_reduce<CID>(acc[r]);
            if (m.dt == 0u) {
                float val;
                if (sk == 0u) {
                    float xs = 0.0f;
                    FITQ_UNROLL for (uint b = 0u; b < uint(NBLK); ++b) xs += blk_sums[(uint(r) * uint(GROUPS) + g) * uint(NBLK) + b];
                    val = (a - cm * xs) * scale;
                } else {
                    val = a * scale;
                }
                if constexpr (FUSE_RHT != 0) tg_rht[(sg << 4u) + m.lr] = val;
                else if constexpr (SPLIT_K > 1) out[((ulong(sk) * uint(M) + uint(r)) * uint(GROUPS) + g) * uint(N) + row] = OUT_T(val);
                else out[(ulong(r) * uint(GROUPS) + g) * uint(N) + row] = OUT_T(val);
            }
        }
    }
    if constexpr (FUSE_RHT != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint base_c = blk * 128u;
            if (base_c < uint(N)) {
                float4 v = float4(tg_rht[ln + 0u], tg_rht[ln + 32u], tg_rht[ln + 64u], tg_rht[ln + 96u]);
                fitq_fwht128_unscaled(v, ln);
                v *= 0.08838834764831845f;
                ulong g_off = ulong(g) * uint(N) + base_c;
                v.x *= fitq_sign_bit(out_signs, uint(g_off) + ln +  0u);
                v.y *= fitq_sign_bit(out_signs, uint(g_off) + ln + 32u);
                v.z *= fitq_sign_bit(out_signs, uint(g_off) + ln + 64u);
                v.w *= fitq_sign_bit(out_signs, uint(g_off) + ln + 96u);
                out[g_off + ln +  0u] = OUT_T(v.x);
                out[g_off + ln + 32u] = OUT_T(v.y);
                out[g_off + ln + 64u] = OUT_T(v.z);
                out[g_off + ln + 96u] = OUT_T(v.w);
            }
        }
    }
} else {
    // 1 tr/TG = 16 rows/TG, 100%-coalesced 128-bit uint4 multi-tile burst into tg_w (t2p5/t3p5)!
    constexpr uint BURST = 16u;
    constexpr uint U4_PER_BURST = (BURST * W) >> 2u;
    threadgroup uint tg_w[BURST * W];
    threadgroup float red[2][16];

    uint tr = blk;
    if ((tr << 4u) >= uint(N)) return;
    const device uint* rb = streams + (ulong(g) * ulong(nt_g) + ulong(tr)) * ulong(kt) * ulong(W);

    uint phase = sg; // 0..3
    uint lr = ((ln & 3u) << 2u) | phase;
    uint dt = ln >> 2u; // 0..7
    uint j0, j1, j2, fidx;
    if constexpr (CID == 1u) {
        int raw = int(40u * lr) - 22;
        uint s0 = uint(raw < 0 ? raw + 640 : raw);
        j0 = s0 >> 5u; j1 = (j0 + 1u < 20u) ? (j0 + 1u) : 0u; j2 = (j1 + 1u < 20u) ? (j1 + 1u) : 0u; fidx = 0u;
    } else {
        int raw = int(24u * lr) - 18;
        uint s0 = uint(raw < 0 ? raw + 384 : raw);
        j0 = s0 >> 5u; j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u; j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u; fidx = 12u + lr;
    }

    float acc[M];
    FITQ_UNROLL for (int r = 0; r < M; ++r) acc[r] = 0.0f;

    uint tc = tc_start;
    for (; tc + BURST <= tc_end; tc += BURST) {
        if (tid < U4_PER_BURST) ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb + ulong(tc) * W))[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (CID == 1u) {
            uint4 rv0 = fitq_row16_t2p5_tg(tg_w + dt * 20u, j0, j1, j2, phase);
            uint4 rv1 = fitq_row16_t2p5_tg(tg_w + (dt + 8u) * 20u, j0, j1, j2, phase);
            FITQ_MV_TILE(rv0, (tc + dt) << 2u);
            FITQ_MV_TILE(rv1, (tc + dt + 8u) << 2u);
        } else {
            uint4 rv0 = fitq_row16_t3p5_tg(tg_w + dt * 28u, j0, j1, j2, fidx, phase);
            uint4 rv1 = fitq_row16_t3p5_tg(tg_w + (dt + 8u) * 28u, j0, j1, j2, fidx, phase);
            FITQ_MV_TILE(rv0, (tc + dt) << 2u);
            FITQ_MV_TILE(rv1, (tc + dt + 8u) << 2u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint rem = tc_end - tc;
    if (rem > 0u) {
        uint u4_rem = (rem * W) >> 2u;
        if (tid < u4_rem) ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb + ulong(tc) * W))[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = dt; d < rem; d += 8u) {
            uint4 rv = (CID == 1u) ? fitq_row16_t2p5_tg(tg_w + d * 20u, j0, j1, j2, phase)
                                   : fitq_row16_t3p5_tg(tg_w + d * 28u, j0, j1, j2, fidx, phase);
            FITQ_MV_TILE(rv, (tc + d) << 2u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float cm = fitq_centre_m128(CID);
    FITQ_UNROLL for (int r = 0; r < M; ++r) {
        float a = acc[r];
        a += simd_shuffle_xor(a, 4u);
        a += simd_shuffle_xor(a, 8u);
        a += simd_shuffle_xor(a, 16u);
        if (dt == 0u) {
            uint row = (tr << 4u) + lr;
            float scale = float(s_row[ulong(g) * uint(N) + row]) * unit_arr[0];
            float val;
            if (sk == 0u) {
                float xs = 0.0f;
                FITQ_UNROLL for (uint b = 0u; b < uint(NBLK); ++b) xs += blk_sums[(uint(r) * uint(GROUPS) + g) * uint(NBLK) + b];
                val = (a - cm * xs) * scale;
            } else {
                val = a * scale;
            }
            if constexpr (SPLIT_K > 1) out[((ulong(sk) * uint(M) + uint(r)) * uint(GROUPS) + g) * uint(N) + row] = OUT_T(val);
            else out[(ulong(r) * uint(GROUPS) + g) * uint(N) + row] = OUT_T(val);
        }
    }
    (void)red;
    (void)out_signs;
}
#undef FITQ_MV_TILE
