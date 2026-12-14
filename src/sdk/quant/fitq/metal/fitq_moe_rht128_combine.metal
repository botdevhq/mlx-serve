// MLX fast Metal kernel body: Zero-barrier fused FITQ MoE down rot_out(128) + top-K expert combine + shared add!
// 1 block of 128 per TG (32 threads = 1 SG, 0 barriers!) -> 40 TGs at L=1, 320 TGs at L=8 (4x occupancy on M5 Ultra!).
// Inputs: raw_dn (T[N_OUT, D]), dn_out_signs (u32[E, D/32]), rhs_idx (u32[N_OUT]),
//         inv (u32[L*K] or dummy u32[1] when USE_INV==0), sh (T[L, D])
// Output: out (T[L, D])
// Templates: T, D, K, USE_INV
// Grid: ((D/128) * 32, L, 1), Threadgroup: (32, 1, 1)
uint ln  = thread_position_in_threadgroup.x;
uint blk = threadgroup_position_in_grid.x;
uint nblk = uint(D) >> 7u;
if (blk >= nblk) return;

uint tok = threadgroup_position_in_grid.y;
uint base_d = blk * 128u;
uint col0 = base_d + ln;
uint s_stride = uint(D) >> 5u;

float4 acc = float4(0.0f);
for (uint j = 0u; j < uint(K); ++j) {
    uint p = (USE_INV != 0) ? inv[ulong(tok) * uint(K) + j] : (tok * uint(K) + j);
    uint eid = rhs_idx[p];
    auto esigns = dn_out_signs + ulong(eid) * ulong(s_stride);
    ulong roff = ulong(p) * uint(D) + col0;
    float4 v = float4(
        float(raw_dn[roff +  0u]),
        float(raw_dn[roff + 32u]),
        float(raw_dn[roff + 64u]),
        float(raw_dn[roff + 96u])
    );
    fitq_fwht128_unscaled(v, ln);
    v *= 0.08838834764831845f;
    acc.x += v.x * fitq_sign_bit(esigns, col0 +  0u);
    acc.y += v.y * fitq_sign_bit(esigns, col0 + 32u);
    acc.z += v.z * fitq_sign_bit(esigns, col0 + 64u);
    acc.w += v.w * fitq_sign_bit(esigns, col0 + 96u);
}

ulong out_off = ulong(tok) * uint(D) + col0;
out[out_off +  0u] = T(acc.x + float(sh[out_off +  0u]));
out[out_off + 32u] = T(acc.y + float(sh[out_off + 32u]));
out[out_off + 64u] = T(acc.z + float(sh[out_off + 64u]));
out[out_off + 96u] = T(acc.w + float(sh[out_off + 96u]));
