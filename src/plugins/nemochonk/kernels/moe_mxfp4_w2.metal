// Fused MXFP4 routed expert w2 + score-weighted sum across TOPK experts for 1..16 decode/verify rows.
// Splits TOPK experts across E_SGS simdgroups per threadgroup for full occupancy at R=1, using uint4 scale groups.
// Grid: (32, (H / ROWS) * E_SGS, R), Threadgroup: (32, E_SGS, 1).
// Template args: T (bf16/f16), ROWS, H (latent), I (inter, multiple of 32), TOPK, GS (32), E_SGS (1..5).
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_threadgroup.y;
const int row0 = int(threadgroup_position_in_grid.y) * ROWS;
const int tok = int(threadgroup_position_in_grid.z);
constexpr int KW4 = I / 32;
constexpr int KG = I / GS;

float acc[ROWS] = {0.0f};
for (int ei = int(sg); ei < TOPK; ei += E_SGS) {
    const int e = tok * TOPK + ei;
    const size_t row = size_t(inds[e]) * H + row0;
    const device uint4* w2 = (const device uint4*)w2_q + row * KW4;
    const device T* act_e = act + size_t(e) * I;
    const float sc = float(scores[e]);
    for (int g = int(lane); g < KW4; g += 32) {
        const int kk = g * 32;
        float xr0[16];
        float xr1[16];
        for (int c = 0; c < 4; ++c) {
            const float4 v0 = float4(*((const device vec<T, 4>*)(act_e + kk + c * 4)));
            xr0[c * 4 + 0] = v0.x;
            xr0[c * 4 + 1] = v0.y;
            xr0[c * 4 + 2] = v0.z;
            xr0[c * 4 + 3] = v0.w;
            const float4 v1 = float4(*((const device vec<T, 4>*)(act_e + kk + 16 + c * 4)));
            xr1[c * 4 + 0] = v1.x;
            xr1[c * 4 + 1] = v1.y;
            xr1[c * 4 + 2] = v1.z;
            xr1[c * 4 + 3] = v1.w;
        }
        for (int r = 0; r < ROWS; ++r) {
            const uint4 wv = w2[(size_t)r * KW4 + g];
            const float d = (mlxserve_fp4_dot16(uint2(wv.x, wv.y), xr0) +
                             mlxserve_fp4_dot16(uint2(wv.z, wv.w), xr1)) * 16384.0f;
            acc[r] += sc * d * mlxserve_fp4_scale_of<GS>(uint(w2_scales[(row + r) * KG + g]));
        }
    }
}

threadgroup float red[E_SGS][ROWS];
for (int r = 0; r < ROWS; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) red[sg][r] = v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
    for (int r = 0; r < ROWS; ++r) {
        float total = 0.0f;
        for (int s_i = 0; s_i < E_SGS; ++s_i) total += red[s_i][r];
        y[size_t(tok) * H + row0 + r] = T(total);
    }
}
