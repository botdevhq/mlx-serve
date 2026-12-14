// MLX fast Metal kernel body: 32x32x64 simdgroup_float8x8 mixed-width FITQ MoE prefill (Metal 3.2)!
// Reads each expert packed tile ONCE across up to 32 tokens and 32 output rows; FP32 exact accumulation.
// Inputs: x (f32[X_ROWS, K]), blk_sums (f32[X_ROWS, NBLK]), streams (u32[...]), s_row (f16[E, N_FULL]),
//         exp_meta (u32[E, 6]), tile_desc (u32[MAX_TILES, 3])
// Output: out (T[N_OUT, N])
// Templates: T, N, N_FULL, ROW_OFF, K, N_OUT, XDIV, NBLK, MAX_TILES
// Grid: (nt32 * 128, MAX_TILES, 1), Threadgroup: (128, 1, 1)
threadgroup uint  tg_w[8 * 24];       // 768 B: 2 row-tiles x 4 K-tiles burst buffer for t3
threadgroup float tg_W[64][32];       // 8 KiB: decoded W[k_local][row_local] (64 cols x 32 rows)
threadgroup float tg_X[32][64];       // 8 KiB: staged X[m_local][k_local] (32 tokens x 64 cols)
threadgroup uint  tg_xrow[32];        // 128 B: token x_row indices

uint tid = thread_position_in_threadgroup.x;
uint sg  = tid >> 5u;
uint ln  = tid & 31u;
uint tr_pair  = threadgroup_position_in_grid.x;
uint tile_i   = threadgroup_position_in_grid.y;
uint nt_local = uint(N) >> 4u;
uint tr0_l    = tr_pair << 1u;
if (tr0_l >= nt_local || tile_i >= uint(MAX_TILES)) return;
bool has_r1 = (tr0_l + 1u < nt_local);

uint cnt = tile_desc[tile_i * 3u + 2u];
if (cnt == 0u) return;
uint eid = tile_desc[tile_i * 3u + 0u];
uint p0  = tile_desc[tile_i * 3u + 1u];

if (tid < 32u) {
    uint pr = p0 + ((tid < cnt) ? tid : 0u);
    tg_xrow[tid] = pr / uint(XDIV);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint tr0 = (uint(ROW_OFF) >> 4u) + tr0_l;
ulong base_word = ulong(exp_meta[eid * 6u + 0u]) | (ulong(exp_meta[eid * 6u + 1u]) << 32ul);
uint cid        = exp_meta[eid * 6u + 2u];
float unit_val  = as_type<float>(exp_meta[eid * 6u + 4u]);

uint kt = uint(K) >> 4u;
uint k4 = uint(K) >> 2u;
const device float4* x4_all = (const device float4*)x;

// 4 simdgroups each own 8 tokens x 32 output rows (4 x simdgroup_float8x8 accumulators)
simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#define FITQ_SM_STORE_W(rv, kbase, row_l) do { \
    float4 _w0 = float4(as_type<char4>((rv).x)); \
    float4 _w1 = float4(as_type<char4>((rv).y)); \
    float4 _w2 = float4(as_type<char4>((rv).z)); \
    float4 _w3 = float4(as_type<char4>((rv).w)); \
    uint _kb = (kbase); \
    uint _rl = (row_l); \
    tg_W[_kb +  0u][_rl] = _w0.x; tg_W[_kb +  1u][_rl] = _w0.y; tg_W[_kb +  2u][_rl] = _w0.z; tg_W[_kb +  3u][_rl] = _w0.w; \
    tg_W[_kb +  4u][_rl] = _w1.x; tg_W[_kb +  5u][_rl] = _w1.y; tg_W[_kb +  6u][_rl] = _w1.z; tg_W[_kb +  7u][_rl] = _w1.w; \
    tg_W[_kb +  8u][_rl] = _w2.x; tg_W[_kb +  9u][_rl] = _w2.y; tg_W[_kb + 10u][_rl] = _w2.z; tg_W[_kb + 11u][_rl] = _w2.w; \
    tg_W[_kb + 12u][_rl] = _w3.x; tg_W[_kb + 13u][_rl] = _w3.y; tg_W[_kb + 14u][_rl] = _w3.z; tg_W[_kb + 15u][_rl] = _w3.w; \
} while (0)

#define FITQ_SM_ZERO_W(kbase, row_l) do { \
    uint _kb = (kbase); uint _rl = (row_l); \
    FITQ_UNROLL for (uint _i = 0u; _i < 16u; ++_i) tg_W[_kb + _i][_rl] = 0.0f; \
} while (0)

// Map 128 threads -> (dt = 0..7) x (lr = 0..15), split dt into row-tile rt = dt>>2 (0..1) and dk = dt&3 (0..3)
uint lr = 0u, dt = 0u, j0 = 0u, j1 = 0u, j2 = 0u, fidx = 0u, phase = 0u, W = 0u;
ushort prev_l = 0;
if (cid == 2u) {
    phase = sg & 1u; lr = ((ln & 7u) << 1u) | phase; dt = (sg >> 1u) * 4u + (ln >> 3u);
    int raw = int(48u * lr) - 20; uint s0 = uint(raw < 0 ? raw + 768 : raw);
    j0 = s0 >> 5u; j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u; j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
    W = 24u;
} else if (cid == 5u) {
    phase = sg & 1u; lr = ((ln & 7u) << 1u) | phase; dt = (sg >> 1u) * 4u + (ln >> 3u);
    j0 = (lr + 15u) & 15u; j1 = lr; fidx = 16u + 3u * (lr >> 1u);
    W = 40u;
} else if (cid == 4u || cid == 6u || cid == 0u) {
    lr = ln & 15u; dt = sg * 2u + (ln >> 4u);
    prev_l = ushort((ln & 16u) | ((ln + 15u) & 15u));
    W = (cid == 0u) ? 16u : (cid == 4u) ? 32u : 48u;
} else if (cid == 3u) {
    phase = sg; lr = ((ln & 3u) << 2u) | phase; dt = ln >> 2u;
    int raw = int(24u * lr) - 18; uint s0 = uint(raw < 0 ? raw + 384 : raw);
    j0 = s0 >> 5u; j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u; j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
    fidx = 12u + lr;
    W = 28u;
} else {
    phase = sg; lr = ((ln & 3u) << 2u) | phase; dt = ln >> 2u;
    int raw = int(40u * lr) - 22; uint s0 = uint(raw < 0 ? raw + 640 : raw);
    j0 = s0 >> 5u; j1 = (j0 + 1u < 20u) ? (j0 + 1u) : 0u; j2 = (j1 + 1u < 20u) ? (j1 + 1u) : 0u;
    W = 20u;
}

uint rt    = dt >> 2u;          // 0 or 1
uint dk    = dt & 3u;           // 0..3
uint row_l = (rt << 4u) + lr;   // 0..31
bool r_ok  = (rt == 0u) || has_r1;
const device uint* rb0 = streams + base_word + ulong(tr0) * ulong(kt) * ulong(W);
const device uint* rb1 = rb0 + (has_r1 ? ulong(kt) * ulong(W) : 0ul);
const device uint* rb  = (rt == 0u) ? rb0 : rb1;

// Cooperative X loader: 128 threads load 32 x 64 floats = 512 float4s (4 float4s per thread!)
uint xm0 = tid >> 4u;           // 0..7
uint xk4 = tid & 15u;           // 0..15

for (uint tc = 0u; tc < kt; tc += 4u) {
    uint valid_t = (tc + 4u <= kt) ? 4u : (kt - tc);
    uint k4_g    = tc << 2u;

    // 1. Load 32 x 64 X into tg_X (coalesced float4 loads)
    bool inb = (k4_g + xk4 < k4);
    FITQ_UNROLL for (uint m4 = 0u; m4 < 4u; ++m4) {
        uint m = xm0 + (m4 << 3u);
        float4 vx = inb ? x4_all[ulong(tg_xrow[m]) * ulong(k4) + k4_g + xk4] : float4(0.0f);
        ((threadgroup float4*)&tg_X[m][0])[xk4] = vx;
    }

    // 2. Decode 2 row-tiles x 4 K-tiles (64 cols x 32 rows) into tg_W[64][32]
    if (cid == 2u) {
        uint u4_one = valid_t * 6u;
        if (tid < u4_one) {
            ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb0 + ulong(tc) * 24ul))[tid];
        } else if (has_r1 && tid >= 24u && tid < 24u + u4_one) {
            ((threadgroup uint4*)tg_w)[tid] = ((const device uint4*)(rb1 + ulong(tc) * 24ul))[tid - 24u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r_ok && dk < valid_t) {
            uint4 rv = fitq_row16_t3_tg(tg_w + dt * 24u, j0, j1, j2, phase != 0u);
            FITQ_SM_STORE_W(rv, dk << 4u, row_l);
        } else {
            FITQ_SM_ZERO_W(dk << 4u, row_l);
        }
    } else if (r_ok && dk < valid_t) {
        const device uint* tp = rb + ulong(tc + dk) * ulong(W);
        uint4 rv;
        if (cid == 5u)      rv = fitq_row16_t5(tp, j0, j1, fidx, phase != 0u);
        else if (cid == 4u) rv = fitq_row16_t4_shuf(tp, lr, prev_l);
        else if (cid == 6u) rv = fitq_row16_t6_shuf(tp, lr, prev_l);
        else if (cid == 0u) rv = fitq_row16_t2_shuf(tp, lr, prev_l);
        else if (cid == 3u) rv = fitq_row16_t3p5(tp, j0, j1, j2, fidx, phase);
        else                rv = fitq_row16_t2p5(tp, j0, j1, j2, phase);
        FITQ_SM_STORE_W(rv, dk << 4u, row_l);
    } else {
        FITQ_SM_ZERO_W(dk << 4u, row_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware 8x8x8 FP32 matrix multiply-accumulate (8 k-steps x 4 n-tiles = 32 MMAs/simdgroup!)
    FITQ_UNROLL for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_float8x8 a_mat, b0, b1, b2, b3;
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

// Reuse tg_X[32][64] (8 KiB) to stage 32 x 32 output tile (4 KiB)
threadgroup float* tg_C = &tg_X[0][0];
simdgroup_store(acc0, tg_C + (sg * 8u) * 32u +  0u, 32);
simdgroup_store(acc1, tg_C + (sg * 8u) * 32u +  8u, 32);
simdgroup_store(acc2, tg_C + (sg * 8u) * 32u + 16u, 32);
simdgroup_store(acc3, tg_C + (sg * 8u) * 32u + 24u, 32);
threadgroup_barrier(mem_flags::mem_threadgroup);

float cm = fitq_centre_m128(cid);
uint n_rows_tile = has_r1 ? 32u : 16u;
for (uint idx = tid; idx < cnt * 32u; idx += 128u) {
    uint r  = idx >> 5u;
    uint ri = idx & 31u;
    if (ri < n_rows_tile) {
        uint row_v = (tr0 << 4u) + ri;
        uint xrow = tg_xrow[r];
        float xs = 0.0f;
        FITQ_UNROLL for (uint b = 0u; b < uint(NBLK); ++b) xs += blk_sums[ulong(xrow) * uint(NBLK) + b];
        float sc = float(s_row[ulong(eid) * uint(N_FULL) + row_v]) * unit_val;
        out[ulong(p0 + r) * uint(N) + (row_v - uint(ROW_OFF))] = T((tg_C[r * 32u + ri] - cm * xs) * sc);
    }
}
#undef FITQ_SM_STORE_W
#undef FITQ_SM_ZERO_W
