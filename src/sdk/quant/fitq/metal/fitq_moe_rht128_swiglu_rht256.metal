// MLX fast Metal kernel body: Fused FITQ MoE gate_up rot_out(128) + clampedSwiGLU*wts + down rot_in(256) + blk_sums!
// 1 block of 256 per TG (64 threads = 2 SGs) -> 36 TGs at L=1, 288 TGs at L=8 (saturates 80-core M5 Ultra!).
// Inputs: raw_gu (T[N_OUT, 2*INTER]), gu_out_signs (u32[E, 2*INTER/32]), dn_in_signs (u32[E, INTER/32]),
//         rhs_idx (u32[N_OUT]), wts (WT_T[N_OUT]), lim (f32[1])
// Outputs: out (OUT_T[N_OUT, INTER]), blk_sums (f32[N_OUT, INTER/256])
// Templates: T, WT_T, OUT_T, INTER
// Grid: ((INTER/256) * 64, N_OUT, 1), Threadgroup: (64, 1, 1)
threadgroup float tg[2][128];
threadgroup float sg_red[2];

uint tid = thread_position_in_threadgroup.x;
uint sub = tid >> 5u; // 0..1
uint ln  = tid & 31u;
uint blk = threadgroup_position_in_grid.x;
uint nblk = uint(INTER) >> 8u;
uint row = threadgroup_position_in_grid.y;
if (blk >= nblk) return;

uint eid = rhs_idx[row];
uint base_d = blk * 256u;
uint i0 = sub * 128u + ln;
uint col0 = base_d + i0;
ulong gu_row = ulong(row) * ulong(uint(INTER) * 2u);
auto gu_es = gu_out_signs + ulong(eid) * ulong((uint(INTER) * 2u) >> 5u);
auto dn_es = dn_in_signs + ulong(eid) * ulong(uint(INTER) >> 5u);

// 1. gate rot_out(128) in registers (0 barriers!)
float4 g = float4(
    float(raw_gu[gu_row + col0 +  0u]),
    float(raw_gu[gu_row + col0 + 32u]),
    float(raw_gu[gu_row + col0 + 64u]),
    float(raw_gu[gu_row + col0 + 96u])
);
fitq_fwht128_unscaled(g, ln);
g *= 0.08838834764831845f;
g.x *= fitq_sign_bit(gu_es, col0 +  0u);
g.y *= fitq_sign_bit(gu_es, col0 + 32u);
g.z *= fitq_sign_bit(gu_es, col0 + 64u);
g.w *= fitq_sign_bit(gu_es, col0 + 96u);

// 2. up rot_out(128) in registers (0 barriers!)
uint ucol0 = uint(INTER) + col0;
float4 u = float4(
    float(raw_gu[gu_row + ucol0 +  0u]),
    float(raw_gu[gu_row + ucol0 + 32u]),
    float(raw_gu[gu_row + ucol0 + 64u]),
    float(raw_gu[gu_row + ucol0 + 96u])
);
fitq_fwht128_unscaled(u, ln);
u *= 0.08838834764831845f;
u.x *= fitq_sign_bit(gu_es, ucol0 +  0u);
u.y *= fitq_sign_bit(gu_es, ucol0 + 32u);
u.z *= fitq_sign_bit(gu_es, ucol0 + 64u);
u.w *= fitq_sign_bit(gu_es, ucol0 + 96u);

// 3. clampedSwiGLU * routing weight + down sign_in_per_expert (all in registers!)
float lv = lim[0];
float wv = float(wts[row]);
if (lv > 0.0f) {
    g = metal::min(g, float4(lv));
    u = metal::clamp(u, float4(-lv), float4(lv));
}
float4 s = float4(1.0f) / (float4(1.0f) + metal::exp(metal::abs(g)));
float4 a = float4(
    g.x * (g.x < 0.0f ? s.x : 1.0f - s.x) * u.x * wv * fitq_sign_bit(dn_es, col0 +  0u),
    g.y * (g.y < 0.0f ? s.y : 1.0f - s.y) * u.y * wv * fitq_sign_bit(dn_es, col0 + 32u),
    g.z * (g.z < 0.0f ? s.z : 1.0f - s.z) * u.z * wv * fitq_sign_bit(dn_es, col0 + 64u),
    g.w * (g.w < 0.0f ? s.w : 1.0f - s.w) * u.w * wv * fitq_sign_bit(dn_es, col0 + 96u)
);

// 4. First 128-point half of down rot_in(256)
fitq_fwht128_unscaled(a, ln);
tg[sub][ln +  0u] = a.x;
tg[sub][ln + 32u] = a.y;
tg[sub][ln + 64u] = a.z;
tg[sub][ln + 96u] = a.w;
threadgroup_barrier(mem_flags::mem_threadgroup);

ulong out_off = ulong(row) * uint(INTER) + base_d + i0;
float4 ta = float4(tg[0][ln + 0u], tg[0][ln + 32u], tg[0][ln + 64u], tg[0][ln + 96u]);
float4 tb = float4(tg[1][ln + 0u], tg[1][ln + 32u], tg[1][ln + 64u], tg[1][ln + 96u]);
float4 v = (sub == 0u ? (ta + tb) : (ta - tb)) * 0.0625f;
OUT_T o0 = OUT_T(v.x), o1 = OUT_T(v.y), o2 = OUT_T(v.z), o3 = OUT_T(v.w);
out[out_off +  0u] = o0;
out[out_off + 32u] = o1;
out[out_off + 64u] = o2;
out[out_off + 96u] = o3;
float half_s = simd_sum((float(o0) + float(o1)) + (float(o2) + float(o3)));
if (ln == 0u) sg_red[sub] = half_s;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) blk_sums[ulong(row) * nblk + blk] = sg_red[0] + sg_red[1];
