// MLX fast Metal kernel body: vectorized 128-bit plain8 decode matvec with 4-row x reuse + SPLIT_K!
// Inputs: x (T[M*GROUPS, K]), u8_w (u8[GROUPS*N, K]), s_row (f16[GROUPS*N])
// Output: out (OUT_T[SPLIT_K, M, GROUPS*N])
// Templates: T, OUT_T, N, K, M, SG_COUNT, GROUPS, SPLIT_K
// Grid: (ceil(N / (SG_COUNT * 4)) * (SG_COUNT * 32), SPLIT_K, GROUPS), Threadgroup: (SG_COUNT * 32, 1, 1)
uint tid = thread_position_in_threadgroup.x;
uint sg  = tid >> 5u;
uint ln  = tid & 31u;
uint blk = threadgroup_position_in_grid.x;
uint sk  = threadgroup_position_in_grid.y;
uint g   = threadgroup_position_in_grid.z;

uint row_base = (blk * uint(SG_COUNT) + sg) * 4u;
if (row_base >= uint(N)) return;
uint k16 = uint(K) >> 4u;
uint k4  = uint(K) >> 2u;
uint c_beg = (k16 * sk) / uint(SPLIT_K);
uint c_end = (k16 * (sk + 1u)) / uint(SPLIT_K);

const device vec<T, 4>* x4_base = (const device vec<T, 4>*)x;
ulong g_row_off = ulong(g) * uint(N);
ulong n_tot = ulong(uint(GROUPS)) * ulong(uint(N));
uint n_live = min(4u, uint(N) - row_base);

const device uint4* w16_0 = (const device uint4*)(u8_w + (g_row_off + row_base + 0u) * uint(K));
const device uint4* w16_1 = (const device uint4*)(u8_w + (g_row_off + row_base + (n_live > 1u ? 1u : 0u)) * uint(K));
const device uint4* w16_2 = (const device uint4*)(u8_w + (g_row_off + row_base + (n_live > 2u ? 2u : 0u)) * uint(K));
const device uint4* w16_3 = (const device uint4*)(u8_w + (g_row_off + row_base + (n_live > 3u ? 3u : 0u)) * uint(K));

float acc[M][4];
FITQ_UNROLL for (int r = 0; r < M; ++r) {
    acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f;
}

for (uint c = c_beg + ln; c < c_end; c += 32u) {
    uint4 wv0 = w16_0[c] ^ uint4(0x80808080u);
    uint4 wv1 = w16_1[c] ^ uint4(0x80808080u);
    uint4 wv2 = w16_2[c] ^ uint4(0x80808080u);
    uint4 wv3 = w16_3[c] ^ uint4(0x80808080u);
    uint x0 = c << 2u;
    FITQ_UNROLL for (int r = 0; r < M; ++r) {
        const device vec<T, 4>* xr = x4_base + ulong(uint(r) * uint(GROUPS) + g) * ulong(k4);
        float4 xv0 = float4(xr[x0 + 0u]), xv1 = float4(xr[x0 + 1u]), xv2 = float4(xr[x0 + 2u]), xv3 = float4(xr[x0 + 3u]);
        acc[r][0] += dot(float4(as_type<char4>(wv0.x)), xv0) + dot(float4(as_type<char4>(wv0.y)), xv1)
                   + dot(float4(as_type<char4>(wv0.z)), xv2) + dot(float4(as_type<char4>(wv0.w)), xv3);
        acc[r][1] += dot(float4(as_type<char4>(wv1.x)), xv0) + dot(float4(as_type<char4>(wv1.y)), xv1)
                   + dot(float4(as_type<char4>(wv1.z)), xv2) + dot(float4(as_type<char4>(wv1.w)), xv3);
        acc[r][2] += dot(float4(as_type<char4>(wv2.x)), xv0) + dot(float4(as_type<char4>(wv2.y)), xv1)
                   + dot(float4(as_type<char4>(wv2.z)), xv2) + dot(float4(as_type<char4>(wv2.w)), xv3);
        acc[r][3] += dot(float4(as_type<char4>(wv3.x)), xv0) + dot(float4(as_type<char4>(wv3.y)), xv1)
                   + dot(float4(as_type<char4>(wv3.z)), xv2) + dot(float4(as_type<char4>(wv3.w)), xv3);
    }
}

FITQ_UNROLL for (uint dr = 0u; dr < 4u; ++dr) {
    if (dr < n_live) {
        uint row = row_base + dr;
        float sr = float(s_row[g_row_off + row]);
        FITQ_UNROLL for (int r = 0; r < M; ++r) {
            float s = simd_sum(acc[r][dr]);
            if (ln == 0u) out[(ulong(sk) * uint(M) + uint(r)) * n_tot + ulong(g) * uint(N) + row] = OUT_T(s * sr);
        }
    }
}
