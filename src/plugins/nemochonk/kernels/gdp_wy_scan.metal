// Shared-TG hardware simdgroup_float8x8 MMA chunk-scan for Rank-NH Householder GDP prefill.
// NSG simdgroups (up to 8 = 64 v-rows = entire head in one TG) cooperatively stage half W/K_dec/Q_dec
// into a 4 KB float threadgroup slab once per strip, cutting global DRAM traffic by 8x (16x with half).
// Grid: (NSG * 32, DV / (NSG * 8), B * H), Threadgroup: (NSG * 32, 1, 1).
// Template args: T (bf16/f16/f32), H, DK (mult of 8, <=128), DV (mult of 8), C (8), M (mult of 8, <=24),
//                NSG (1..8, divides DV/8). SEQ is read from seq_arr[0] and NC from W_in_shape[1].
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint v_tile = threadgroup_position_in_grid.y;
const uint bh = threadgroup_position_in_grid.z;
const uint b = bh / uint(H);
const uint h = bh % uint(H);
const uint v0 = (v_tile * uint(NSG) + sg) * 8u;
const int SEQ = seq_arr[0];
const int NC = W_in_shape[1];

constexpr int NK = DK / 8;
constexpr int NM = M / 8;
constexpr uint TG = uint(NSG) * 32u;
constexpr uint STRIP_ELEMS = 8u * uint(DK);

// Load this simdgroup's [8, DK] float32 state slice into simdgroup_float8x8 registers once.
const uint64_t state_row_base = (uint64_t(bh) * uint64_t(DV) + uint64_t(v0)) * uint64_t(DK);
metal::simdgroup_float8x8 S[NK];
#pragma clang loop unroll(full)
for (int kk = 0; kk < NK; ++kk) {
    metal::simdgroup_load(S[kk], state_in + state_row_base + uint64_t(kk * 8), uint64_t(DK));
}

// 4 KB shared strip slab (8 x DK float) + per-simdgroup 256 B scratch (<= 6 KB total, Gate 5 safe).
threadgroup float tg_strip[8 * DK];
threadgroup float tg_p[C * M];
threadgroup float tg_buf[NSG][64];

const uint r0_l = (lane * 2u) / 8u;
const uint c0_l = (lane * 2u) % 8u;
const uint r1_l = (lane * 2u + 1u) / 8u;
const uint c1_l = (lane * 2u + 1u) % 8u;

for (int c_idx = 0; c_idx < NC; ++c_idx) {
    const uint64_t ch_idx = uint64_t(bh) * uint64_t(NC) + uint64_t(c_idx);
    const device half* W_ch = W_in + ch_idx * uint64_t(M * DK);
    const device float* U_ch = U_in + ch_idx * uint64_t(M * DV);
    const device half* Kd_ch = K_dec_in + ch_idx * uint64_t(M * DK);
    const device half* Qd_ch = Q_dec_in + ch_idx * uint64_t(C * DK);
    const device half* P_ch = P_in + ch_idx * uint64_t(C * M);
    const float dec = metal::precise::exp(g_end_in[ch_idx]);

    // 1. U_new[8, M] = U^T[8, M] - S[8, DK] * W^T[DK, M], staging each 8xDK strip of W once across NSG sgs.
    metal::simdgroup_float8x8 U_new[NM];
    #pragma clang loop unroll(full)
    for (int mm = 0; mm < NM; ++mm) {
        const device half* w_strip = W_ch + uint64_t(mm * 8 * DK);
        for (uint idx = tid * 4u; idx < STRIP_ELEMS; idx += TG * 4u) {
            const float4 v4 = float4(*((const device half4*)(w_strip + idx)));
            *((threadgroup float4*)(tg_strip + idx)) = v4;
        }
        if (mm == 0) {
            for (uint idx = tid; idx < uint(C * M); idx += TG) {
                tg_p[idx] = float(P_ch[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::simdgroup_float8x8 sw = metal::simdgroup_float8x8(0.0f);
        for (int kk = 0; kk < NK; ++kk) {
            metal::simdgroup_float8x8 wf;
            metal::simdgroup_load(wf, tg_strip + uint(kk * 8), uint64_t(DK), ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(sw, S[kk], wf, sw);
        }
        metal::simdgroup_store(sw, &tg_buf[sg][0], 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_buf[sg][r0_l * 8u + c0_l] = U_ch[uint64_t(mm * 8 + int(c0_l)) * uint64_t(DV) + uint64_t(v0 + r0_l)] - tg_buf[sg][r0_l * 8u + c0_l];
        tg_buf[sg][r1_l * 8u + c1_l] = U_ch[uint64_t(mm * 8 + int(c1_l)) * uint64_t(DV) + uint64_t(v0 + r1_l)] - tg_buf[sg][r1_l * 8u + c1_l];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        metal::simdgroup_load(U_new[mm], &tg_buf[sg][0], 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Stage Q_dec[8, DK] once and compute O[8, 8] = S * Q_dec^T + U_new * P^T.
    for (uint idx = tid * 4u; idx < STRIP_ELEMS; idx += TG * 4u) {
        const float4 v4 = float4(*((const device half4*)(Qd_ch + idx)));
        *((threadgroup float4*)(tg_strip + idx)) = v4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    metal::simdgroup_float8x8 O_tile = metal::simdgroup_float8x8(0.0f);
    for (int kk = 0; kk < NK; ++kk) {
        metal::simdgroup_float8x8 qf;
        metal::simdgroup_load(qf, tg_strip + uint(kk * 8), uint64_t(DK), ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(O_tile, S[kk], qf, O_tile);
    }
    #pragma clang loop unroll(full)
    for (int mm = 0; mm < NM; ++mm) {
        metal::simdgroup_float8x8 pf;
        metal::simdgroup_load(pf, tg_p + uint(mm * 8), uint64_t(M), ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(O_tile, U_new[mm], pf, O_tile);
    }
    metal::simdgroup_store(O_tile, &tg_buf[sg][0], 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int t0 = c_idx * C + int(c0_l);
        if (t0 < SEQ) {
            const uint64_t o0 = ((uint64_t(b) * uint64_t(SEQ) + uint64_t(t0)) * uint64_t(H) + uint64_t(h)) * uint64_t(DV) + uint64_t(v0 + r0_l);
            o_out[o0] = T(tg_buf[sg][r0_l * 8u + c0_l]);
        }
        const int t1 = c_idx * C + int(c1_l);
        if (t1 < SEQ) {
            const uint64_t o1 = ((uint64_t(b) * uint64_t(SEQ) + uint64_t(t1)) * uint64_t(H) + uint64_t(h)) * uint64_t(DV) + uint64_t(v0 + r1_l);
            o_out[o1] = T(tg_buf[sg][r1_l * 8u + c1_l]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Decay S and accumulate U_new[8, M] * K_dec[M, DK], staging each 8xDK strip of K_dec once.
    tg_buf[sg][r0_l * 8u + c0_l] = (r0_l == c0_l) ? dec : 0.0f;
    tg_buf[sg][r1_l * 8u + c1_l] = (r1_l == c1_l) ? dec : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    metal::simdgroup_float8x8 D_g;
    metal::simdgroup_load(D_g, &tg_buf[sg][0], 8ul);
    for (int kk = 0; kk < NK; ++kk) {
        metal::simdgroup_multiply(S[kk], D_g, S[kk]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int mm = 0; mm < NM; ++mm) {
        const device half* kd_strip = Kd_ch + uint64_t(mm * 8 * DK);
        for (uint idx = tid * 4u; idx < STRIP_ELEMS; idx += TG * 4u) {
            const float4 v4 = float4(*((const device half4*)(kd_strip + idx)));
            *((threadgroup float4*)(tg_strip + idx)) = v4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < NK; ++kk) {
            metal::simdgroup_float8x8 kf;
            metal::simdgroup_load(kf, tg_strip + uint(kk * 8), uint64_t(DK), ulong2(0, 0), false);
            metal::simdgroup_multiply_accumulate(S[kk], U_new[mm], kf, S[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#pragma clang loop unroll(full)
for (int kk = 0; kk < NK; ++kk) {
    metal::simdgroup_store(S[kk], state_out + state_row_base + uint64_t(kk * 8), uint64_t(DK));
}
