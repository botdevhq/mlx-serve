// MLX fast Metal kernel body: Zero-barrier direct-L1 + simd_shuffle mixed-width FITQ MoE gather!
// - Zero tg_w staging (0.25 KiB shared mem -> max hardware occupancy on M5 Ultra!)
// - Zero K-loop threadgroup barriers across ALL 7 codes!
// - t3 (CID=2) & t5 (CID=5): 1.00x minimum loads via simd_shuffle pair decoder, 2 rows share every x4 load!
// Inputs: x (f32[X_ROWS, K]), blk_sums (f32[X_ROWS, NBLK]), streams (u32[...]), s_row (f16[E, N_FULL]),
//         exp_meta (u32[E, 6]), rhs_idx (u32[N_OUT])
// Output: out (T[N_OUT, N])
// Templates: T, N, N_FULL, ROW_OFF, K, N_OUT, XDIV, NBLK
// Grid: ((N/16) * 128, N_OUT, 1), Threadgroup: (128, 1, 1)
threadgroup float red_a[4][16]; // 256 bytes only!

uint tid = thread_position_in_threadgroup.x;
uint sg  = tid >> 5u;
uint ln  = tid & 31u;
uint tr_local = threadgroup_position_in_grid.x;
uint p   = threadgroup_position_in_grid.y;
if ((tr_local << 4u) >= uint(N)) return;
uint tr = (uint(ROW_OFF) >> 4u) + tr_local;

uint eid = rhs_idx[p];
uint x_row = (USE_LHS != 0) ? lhs_idx[p] : (p / uint(XDIV));
ulong base_word = ulong(exp_meta[eid * 6u + 0u]) | (ulong(exp_meta[eid * 6u + 1u]) << 32ul);
uint cid        = exp_meta[eid * 6u + 2u];
float unit_val  = as_type<float>(exp_meta[eid * 6u + 4u]);

uint kt = uint(K) >> 4u;
const device float4* x4 = (const device float4*)(x + ulong(x_row) * ulong(K));

float xs_row = 0.0f;
FITQ_UNROLL for (uint _b = 0u; _b < uint(NBLK); ++_b) xs_row += blk_sums[ulong(x_row) * uint(NBLK) + _b];

#define FITQ_MOE_DOT(rv, xb)     (dot(float4(as_type<char4>((rv).x)), x4[(xb) + 0u]) +      dot(float4(as_type<char4>((rv).y)), x4[(xb) + 1u]) +      dot(float4(as_type<char4>((rv).z)), x4[(xb) + 2u]) +      dot(float4(as_type<char4>((rv).w)), x4[(xb) + 3u]))

#define FITQ_MOE_EMIT(row_v, a_val, cm_val) do {     float _sc = float(s_row[ulong(eid) * uint(N_FULL) + (row_v)]) * unit_val;     out[ulong(p) * uint(N) + ((row_v) - uint(ROW_OFF))] = T(((a_val) - (cm_val) * xs_row) * _sc); } while (0)

if (cid == 2u) {
    // t3 (W=24): 0-barrier direct-L1 simd_shuffle pair decoder! 16 K-tiles in flight/step, 2 rows share x4!
    uint pair = ln & 7u;
    uint lr_e = pair << 1u;
    uint dt   = sg * 4u + (ln >> 3u); // 0..15
    ushort prev_l = ushort((ln & 24u) | ((ln + 7u) & 7u));
    uint j1 = pair * 3u;
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 24ul;
    float acc_e = 0.0f, acc_o = 0.0f;
    for (uint tc = dt; tc < kt; tc += 16u) {
        const device uint* tp = rb + ulong(tc) * 24ul;
        uint w1 = tp[j1 + 0u], w2 = tp[j1 + 1u], w3 = tp[j1 + 2u];
        uint w0 = simd_shuffle(w3, prev_l);
        uint xb = tc << 2u;
        float4 x0 = x4[xb + 0u], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];

        uint se0 = (w0 << 12u) | (w1 >> 20u), se1 = (w0 << 24u) | (w1 >> 8u);
        uint se2 = (w1 << 4u)  | (w2 >> 28u), se3 = (w1 << 16u) | (w2 >> 16u);
        uint re0 = se0 * 0x229C08B7u; uint te0 = re0 & 0x87878787u; re0 = ((te0 << 4u) + te0 + re0) ^ 0x80808080u;
        uint re1 = se1 * 0x1721C301u; uint te1 = re1 & 0x87878787u; re1 = ((te1 << 4u) + te1 + re1) ^ 0x80808080u;
        uint re2 = se2 * 0x1CBE79B1u; uint te2 = re2 & 0x87878787u; re2 = ((te2 << 4u) + te2 + re2) ^ 0x80808080u;
        uint re3 = se3 * 0xEF93FDEDu; uint te3 = re3 & 0x87878787u; re3 = ((te3 << 4u) + te3 + re3) ^ 0x80808080u;
        acc_e += dot(float4(as_type<char4>(re0)), x0) + dot(float4(as_type<char4>(re1)), x1)
               + dot(float4(as_type<char4>(re2)), x2) + dot(float4(as_type<char4>(re3)), x3);

        uint so0 = (w1 << 28u) | (w2 >> 4u),  so1 = (w2 << 8u)  | (w3 >> 24u);
        uint so2 = (w2 << 20u) | (w3 >> 12u), so3 = w3;
        uint ro0 = so0 * 0x229C08B7u; uint to0 = ro0 & 0x87878787u; ro0 = ((to0 << 4u) + to0 + ro0) ^ 0x80808080u;
        uint ro1 = so1 * 0x1721C301u; uint to1 = ro1 & 0x87878787u; ro1 = ((to1 << 4u) + to1 + ro1) ^ 0x80808080u;
        uint ro2 = so2 * 0x1CBE79B1u; uint to2 = ro2 & 0x87878787u; ro2 = ((to2 << 4u) + to2 + ro2) ^ 0x80808080u;
        uint ro3 = so3 * 0xEF93FDEDu; uint to3 = ro3 & 0x87878787u; ro3 = ((to3 << 4u) + to3 + ro3) ^ 0x80808080u;
        acc_o += dot(float4(as_type<char4>(ro0)), x0) + dot(float4(as_type<char4>(ro1)), x1)
               + dot(float4(as_type<char4>(ro2)), x2) + dot(float4(as_type<char4>(ro3)), x3);
    }
    acc_e += simd_shuffle_xor(acc_e, 8u);  acc_e += simd_shuffle_xor(acc_e, 16u);
    acc_o += simd_shuffle_xor(acc_o, 8u);  acc_o += simd_shuffle_xor(acc_o, 16u);
    if ((ln >> 3u) == 0u) {
        red_a[sg][lr_e]      = acc_e;
        red_a[sg][lr_e + 1u] = acc_o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) FITQ_MOE_EMIT((tr << 4u) + tid, (red_a[0][tid] + red_a[1][tid]) + (red_a[2][tid] + red_a[3][tid]), (32347.0f / 256.0f - 128.0f));
} else if (cid == 3u) {
    // t3p5 (W=28): 0-barrier direct-L1!
    uint phase = sg;
    uint lr = ((ln & 3u) << 2u) | phase;
    uint dt = ln >> 2u;
    int raw = int(24u * lr) - 18;
    uint s0 = uint(raw < 0 ? raw + 384 : raw);
    uint j0 = s0 >> 5u;
    uint j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u;
    uint j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
    uint fidx = 12u + lr;
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 28ul;
    float acc = 0.0f;
    uint tc = dt;
    for (; tc + 8u < kt; tc += 16u) {
        uint4 rv0 = fitq_row16_t3p5(rb + ulong(tc) * 28ul, j0, j1, j2, fidx, phase);
        uint4 rv1 = fitq_row16_t3p5(rb + ulong(tc + 8u) * 28ul, j0, j1, j2, fidx, phase);
        acc += FITQ_MOE_DOT(rv0, tc << 2u) + FITQ_MOE_DOT(rv1, (tc + 8u) << 2u);
    }
    if (tc < kt) acc += FITQ_MOE_DOT(fitq_row16_t3p5(rb + ulong(tc) * 28ul, j0, j1, j2, fidx, phase), tc << 2u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    if (dt == 0u) FITQ_MOE_EMIT((tr << 4u) + lr, acc, (5376.0f / 256.0f - 128.0f));
} else if (cid == 4u) {
    // t4 (W=32): 0-barrier direct-L1 + 1-cycle simd_shuffle!
    uint lr = ln & 15u;
    uint dt = sg * 2u + (ln >> 4u);
    ushort prev_l = ushort((ln & 16u) | ((ln + 15u) & 15u));
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 32ul;
    float acc = 0.0f;
    uint tc = dt;
    for (; tc + 8u < kt; tc += 16u) {
        uint4 rv0 = fitq_row16_t4_shuf(rb + ulong(tc) * 32ul, lr, prev_l);
        uint4 rv1 = fitq_row16_t4_shuf(rb + ulong(tc + 8u) * 32ul, lr, prev_l);
        acc += FITQ_MOE_DOT(rv0, tc << 2u) + FITQ_MOE_DOT(rv1, (tc + 8u) << 2u);
    }
    if (tc < kt) acc += FITQ_MOE_DOT(fitq_row16_t4_shuf(rb + ulong(tc) * 32ul, lr, prev_l), tc << 2u);
    acc += simd_shuffle_xor(acc, 16u);
    if ((ln >> 4u) == 0u) red_a[sg][lr] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) FITQ_MOE_EMIT((tr << 4u) + tid, (red_a[0][tid] + red_a[1][tid]) + (red_a[2][tid] + red_a[3][tid]), (7296.0f / 256.0f - 128.0f));
} else if (cid == 5u) {
    // t5 (W=40): 0-barrier direct-L1 simd_shuffle pair decoder! 16 K-tiles in flight/step, 2 rows share x4!
    uint pair = ln & 7u;
    uint lr_e = pair << 1u;
    uint dt   = sg * 4u + (ln >> 3u);
    ushort prev_l = ushort((ln & 24u) | ((ln + 7u) & 7u));
    uint wf_off = 16u + 3u * pair;
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 40ul;
    float acc_e = 0.0f, acc_o = 0.0f;
    for (uint tc = dt; tc < kt; tc += 16u) {
        const device uint* tp = rb + ulong(tc) * 40ul;
        uint2 mw = *(const device uint2*)(tp + lr_e);
        uint u0 = tp[wf_off + 0u], u1 = tp[wf_off + 1u], u2 = tp[wf_off + 2u];
        uint w0 = simd_shuffle(mw.y, prev_l);
        uint w1 = mw.x, w2 = mw.y;
        uint xb = tc << 2u;
        float4 x0 = x4[xb + 0u], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];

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
        acc_e += dot(float4(as_type<char4>(re0)), x0) + dot(float4(as_type<char4>(re1)), x1)
               + dot(float4(as_type<char4>(re2)), x2) + dot(float4(as_type<char4>(re3)), x3);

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
        acc_o += dot(float4(as_type<char4>(ro0)), x0) + dot(float4(as_type<char4>(ro1)), x1)
               + dot(float4(as_type<char4>(ro2)), x2) + dot(float4(as_type<char4>(ro3)), x3);
    }
    acc_e += simd_shuffle_xor(acc_e, 8u);  acc_e += simd_shuffle_xor(acc_e, 16u);
    acc_o += simd_shuffle_xor(acc_o, 8u);  acc_o += simd_shuffle_xor(acc_o, 16u);
    if ((ln >> 3u) == 0u) {
        red_a[sg][lr_e]      = acc_e;
        red_a[sg][lr_e + 1u] = acc_o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) FITQ_MOE_EMIT((tr << 4u) + tid, (red_a[0][tid] + red_a[1][tid]) + (red_a[2][tid] + red_a[3][tid]), (29312.0f / 256.0f - 128.0f));
} else if (cid == 6u) {
    // t6 (W=48): 0-barrier direct-L1 + 1-cycle simd_shuffle!
    uint lr = ln & 15u;
    uint dt = sg * 2u + (ln >> 4u);
    ushort prev_l = ushort((ln & 16u) | ((ln + 15u) & 15u));
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 48ul;
    float acc = 0.0f;
    uint tc = dt;
    for (; tc + 8u < kt; tc += 16u) {
        uint4 rv0 = fitq_row16_t6_shuf(rb + ulong(tc) * 48ul, lr, prev_l);
        uint4 rv1 = fitq_row16_t6_shuf(rb + ulong(tc + 8u) * 48ul, lr, prev_l);
        acc += FITQ_MOE_DOT(rv0, tc << 2u) + FITQ_MOE_DOT(rv1, (tc + 8u) << 2u);
    }
    if (tc < kt) acc += FITQ_MOE_DOT(fitq_row16_t6_shuf(rb + ulong(tc) * 48ul, lr, prev_l), tc << 2u);
    acc += simd_shuffle_xor(acc, 16u);
    if ((ln >> 4u) == 0u) red_a[sg][lr] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) FITQ_MOE_EMIT((tr << 4u) + tid, (red_a[0][tid] + red_a[1][tid]) + (red_a[2][tid] + red_a[3][tid]), (28800.0f / 256.0f - 128.0f));
} else if (cid == 0u) {
    // t2 (W=16): 0-barrier direct-L1 + 1-cycle simd_shuffle!
    uint lr = ln & 15u;
    uint dt = sg * 2u + (ln >> 4u);
    ushort prev_l = ushort((ln & 16u) | ((ln + 15u) & 15u));
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 16ul;
    float acc = 0.0f;
    uint tc = dt;
    for (; tc + 8u < kt; tc += 16u) {
        uint4 rv0 = fitq_row16_t2_shuf(rb + ulong(tc) * 16ul, lr, prev_l);
        uint4 rv1 = fitq_row16_t2_shuf(rb + ulong(tc + 8u) * 16ul, lr, prev_l);
        acc += FITQ_MOE_DOT(rv0, tc << 2u) + FITQ_MOE_DOT(rv1, (tc + 8u) << 2u);
    }
    if (tc < kt) acc += FITQ_MOE_DOT(fitq_row16_t2_shuf(rb + ulong(tc) * 16ul, lr, prev_l), tc << 2u);
    acc += simd_shuffle_xor(acc, 16u);
    if ((ln >> 4u) == 0u) red_a[sg][lr] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) FITQ_MOE_EMIT((tr << 4u) + tid, (red_a[0][tid] + red_a[1][tid]) + (red_a[2][tid] + red_a[3][tid]), (32347.0f / 256.0f - 128.0f));
} else {
    // t2p5 (W=20): 0-barrier direct-L1!
    uint phase = sg;
    uint lr = ((ln & 3u) << 2u) | phase;
    uint dt = ln >> 2u;
    int raw = int(40u * lr) - 22;
    uint s0 = uint(raw < 0 ? raw + 640 : raw);
    uint j0 = s0 >> 5u;
    uint j1 = (j0 + 1u < 20u) ? (j0 + 1u) : 0u;
    uint j2 = (j1 + 1u < 20u) ? (j1 + 1u) : 0u;
    const device uint* rb = streams + base_word + ulong(tr) * ulong(kt) * 20ul;
    float acc = 0.0f;
    uint tc = dt;
    for (; tc + 8u < kt; tc += 16u) {
        uint4 rv0 = fitq_row16_t2p5(rb + ulong(tc) * 20ul, j0, j1, j2, phase);
        uint4 rv1 = fitq_row16_t2p5(rb + ulong(tc + 8u) * 20ul, j0, j1, j2, phase);
        acc += FITQ_MOE_DOT(rv0, tc << 2u) + FITQ_MOE_DOT(rv1, (tc + 8u) << 2u);
    }
    if (tc < kt) acc += FITQ_MOE_DOT(fitq_row16_t2p5(rb + ulong(tc) * 20ul, j0, j1, j2, phase), tc << 2u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    if (dt == 0u) FITQ_MOE_EMIT((tr << 4u) + lr, acc, (32347.0f / 256.0f - 128.0f));
}
#undef FITQ_MOE_DOT
#undef FITQ_MOE_EMIT
