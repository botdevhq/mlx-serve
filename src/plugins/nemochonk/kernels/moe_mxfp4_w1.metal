// Fused MXFP4 non-gated routed expert w1 + tanh-clamped squared ReLU for 1..16 decode/verify rows.
// Reuses fp4_scale.metal + moe_fp4_dot16.metal; each lane loads one 32-weight uint4 scale group per step.
// Grid: (32, N / ROWS, R * TOPK), Threadgroup: (32, SGS, 1).
// Template args: T (bf16/f16), ROWS, N (inter), K (latent, multiple of 32), TOPK, GS (32).
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint e = thread_position_in_grid.z;
const device T* xt = x + size_t(e / TOPK) * K;
constexpr int KW4 = K / 32;
constexpr int KG = K / GS;
const size_t row = size_t(inds[e]) * N + row0;
const device uint4* w1 = (const device uint4*)w1_q + row * KW4;
const float c_scale = params[0];
const float inv_c_scale = params[1];

float a[ROWS] = {0.0f};
for (int g = int(lane); g < KW4; g += 32) {
    const int kk = g * 32;
    float xr0[16];
    float xr1[16];
    for (int c = 0; c < 4; ++c) {
        const float4 v0 = float4(*((const device vec<T, 4>*)(xt + kk + c * 4)));
        xr0[c * 4 + 0] = v0.x;
        xr0[c * 4 + 1] = v0.y;
        xr0[c * 4 + 2] = v0.z;
        xr0[c * 4 + 3] = v0.w;
        const float4 v1 = float4(*((const device vec<T, 4>*)(xt + kk + 16 + c * 4)));
        xr1[c * 4 + 0] = v1.x;
        xr1[c * 4 + 1] = v1.y;
        xr1[c * 4 + 2] = v1.z;
        xr1[c * 4 + 3] = v1.w;
    }
    for (int r = 0; r < ROWS; ++r) {
        const uint4 wv = w1[(size_t)r * KW4 + g];
        const float d = (mlxserve_fp4_dot16(uint2(wv.x, wv.y), xr0) +
                         mlxserve_fp4_dot16(uint2(wv.z, wv.w), xr1)) * 16384.0f;
        a[r] += d * mlxserve_fp4_scale_of<GS>(uint(w1_scales[(row + r) * KG + g]));
    }
}
for (int r = 0; r < ROWS; ++r) {
    const float v = simd_sum(a[r]);
    if (lane == 0u) {
        float z = v * inv_c_scale;
        float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
        float clamped = float(T(c_scale * th));
        float relu = (clamped > 0.0f || clamped != clamped) ? clamped : 0.0f;
        y[size_t(e) * N + row0 + r] = T(relu * relu);
    }
}
