// Chunked WY parallel prep for Rank-NH Householder GDP linear attention prefill.
// Stages V[M, DV] once into threadgroup memory and computes K*K^T, W=A_bg*K, U=A_beta*V, and P=Q*K^T
// via hardware simdgroup_float8x8 MMA. Universal M1-M5+ (TG=128, TG mem <= 30.5 KiB for M<=24, DK<=128, DV<=128).
// Grid: (128, NC, B * H), Threadgroup: (128, 1, 1) (4 simdgroups).
// Template args: T (bf16/f16/f32), H, DK (mult of 32, <=128), DV (mult of 8, <=128), NH (1..3), C (8), M (C*NH <=24),
//                HAS_LB (0/1). SEQ and NC are read at runtime from q_in_shape[1].
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint c_idx = threadgroup_position_in_grid.y;
const uint bh = threadgroup_position_in_grid.z;
const uint b = bh / uint(H);
const uint h = bh % uint(H);
const int SEQ = q_in_shape[1];
const int NC = (SEQ + C - 1) / C;

constexpr int K_PER_LANE = DK / 32;
constexpr int NK = DK / 8;
constexpr int NM = M / 8;
constexpr int NV = DV / 8;
constexpr int VQ_ELEMS = (M * DV > C * DK) ? (M * DV) : (C * DK);

const float a_exp = metal::precise::exp(float(a_log[h]));
const float dt_b = float(dt_bias[h]);
const float q_scale = metal::rsqrt(float(DK));
const float lb = lb_arr[0];

threadgroup float tg_K[M][DK];
threadgroup float tg_VQ[VQ_ELEMS];
threadgroup float tg_A[M][M];
threadgroup float tg_B[M][M];
threadgroup float tg_G[M];
threadgroup float tg_beta[M];
threadgroup float tg_bg[M];
threadgroup float tg_out[4][64];

if (sg == 0u && lane < uint(C)) {
    const int t = int(c_idx) * C + int(lane);
    const int base_m = int(lane) * NH;
    if (t < SEQ) {
        const uint64_t bth = (uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h);
        float x = float(decay[bth]) + dt_b;
        float sp = (x <= 20.0f) ? ((x < -80.0f) ? 0.0f : metal::precise::log(1.0f + metal::precise::exp(x))) : x;
        float g = -a_exp * sp;
        if (HAS_LB && g < lb) g = lb;
        tg_G[base_m] = g;
        for (int m = 1; m < NH; ++m) tg_G[base_m + m] = 0.0f;
        for (int m = 0; m < NH; ++m) {
            float bl = float(beta_logits[bth * uint64_t(NH) + uint64_t(m)]);
            tg_beta[base_m + m] = (bl < -80.0f) ? 0.0f : ((bl > 80.0f) ? 1.0f : 1.0f / (1.0f + metal::precise::exp(-bl)));
        }
    } else {
        for (int m = 0; m < NH; ++m) {
            tg_G[base_m + m] = 0.0f;
            tg_beta[base_m + m] = 0.0f;
        }
    }
}

for (int idx = int(sg); idx < M; idx += 4) {
    const int t_loc = idx / NH;
    const int m = idx % NH;
    const int t = int(c_idx) * C + t_loc;
    if (t < SEQ) {
        const uint64_t k_base = (((uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h)) * uint64_t(NH) + uint64_t(m)) * uint64_t(DK);
        float kv[K_PER_LANE];
        float sq = 0.0f;
        for (int l = 0; l < K_PER_LANE; ++l) {
            const float v = float(k_in[k_base + uint64_t(lane + uint(l) * 32u)]);
            kv[l] = v;
            sq = metal::fma(v, v, sq);
        }
        const float inv = metal::rsqrt(simd_sum(sq) + 1e-6f);
        for (int l = 0; l < K_PER_LANE; ++l) {
            tg_K[idx][lane + uint(l) * 32u] = kv[l] * inv;
        }
        const uint64_t v_base = (((uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h)) * uint64_t(NH) + uint64_t(m)) * uint64_t(DV);
        for (uint d = lane; d < uint(DV); d += 32u) {
            tg_VQ[uint(idx) * uint(DV) + d] = float(v_in[v_base + d]);
        }
    } else {
        for (int l = 0; l < K_PER_LANE; ++l) tg_K[idx][lane + uint(l) * 32u] = 0.0f;
        for (uint d = lane; d < uint(DV); d += 32u) tg_VQ[uint(idx) * uint(DV) + d] = 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint64_t ch_idx = uint64_t(bh) * uint64_t(NC) + uint64_t(c_idx);
if (tid == 0u) {
    float run = 0.0f;
    for (int i = 0; i < M; ++i) {
        run += tg_G[i];
        tg_G[i] = run;
        tg_bg[i] = tg_beta[i] * metal::precise::exp(run);
    }
    g_end_out[ch_idx] = run;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float g_end = tg_G[M - 1];
for (int i = int(sg); i < M; i += 4) {
    const float sc = metal::precise::exp(g_end - tg_G[i]);
    const uint64_t kd_row = (ch_idx * uint64_t(M) + uint64_t(i)) * uint64_t(DK);
    for (uint d4 = lane * 4u; d4 < uint(DK); d4 += 128u) {
        const float4 kv = *((const threadgroup float4*)(&tg_K[i][d4])) * sc;
        *((device half4*)(K_dec_out + kd_row + d4)) = half4(kv);
    }
}

{
    constexpr int N_TILES = NM * (NM + 1) / 2;
    for (int tile = int(sg); tile < N_TILES; tile += 4) {
        int ti = 0;
        int rem = tile;
        while (rem > ti) { rem -= (ti + 1); ++ti; }
        const int tj = rem;
        metal::simdgroup_float8x8 acc = metal::simdgroup_float8x8(0.0f);
        for (int kk = 0; kk < NK; ++kk) {
            metal::simdgroup_float8x8 a, bt;
            metal::simdgroup_load(a, &tg_K[ti * 8][kk * 8], uint64_t(DK), ulong2(0, 0), false);
            metal::simdgroup_load(bt, &tg_K[tj * 8][kk * 8], uint64_t(DK), ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(acc, a, bt, acc);
        }
        metal::simdgroup_store(acc, &tg_A[ti * 8][tj * 8], uint64_t(M));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint idx = tid; idx < uint(M * M); idx += 128u) {
    const int i = int(idx) / M;
    const int j = int(idx) % M;
    if (j < i) {
        tg_A[i][j] = tg_beta[i] * metal::precise::exp(tg_G[i] - tg_G[j]) * tg_A[i][j];
    } else {
        tg_A[i][j] = (i == j) ? 1.0f : 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int i = 1; i < M; ++i) {
    float val = 0.0f;
    if (sg == 0u && int(lane) < i) {
        val = tg_A[i][lane];
        for (int k = int(lane) + 1; k < i; ++k) {
            val = metal::fma(tg_A[i][k], tg_A[k][lane], val);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && int(lane) < i) tg_A[i][lane] = -val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint idx = tid; idx < uint(M * M); idx += 128u) {
    const int i = int(idx) / M;
    const int j = int(idx) % M;
    tg_B[i][j] = (j <= i) ? (tg_A[i][j] * tg_bg[j]) : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr int W_ITERS = (NM * NK + 3) / 4;
for (int it = 0; it < W_ITERS; ++it) {
    const int tile = it * 4 + int(sg);
    const bool active = (tile < NM * NK);
    const int ti = tile / NK;
    const int tk = tile % NK;
    if (active) {
        metal::simdgroup_float8x8 acc = metal::simdgroup_float8x8(0.0f);
        for (int mm = 0; mm <= ti; ++mm) {
            metal::simdgroup_float8x8 a, bmat;
            metal::simdgroup_load(a, &tg_B[ti * 8][mm * 8], uint64_t(M), ulong2(0, 0), false);
            metal::simdgroup_load(bmat, &tg_K[mm * 8][tk * 8], uint64_t(DK), ulong2(0, 0), false);
            metal::simdgroup_multiply_accumulate(acc, a, bmat, acc);
        }
        metal::simdgroup_store(acc, &tg_out[sg][0], 8ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && lane < 16u) {
        const uint r = lane >> 1u;
        const uint c4 = (lane & 1u) * 4u;
        const uint64_t w_row = (ch_idx * uint64_t(M) + uint64_t(ti * 8 + int(r))) * uint64_t(DK) + uint64_t(tk * 8) + c4;
        *((device half4*)(W_out + w_row)) = half4(*((const threadgroup float4*)(&tg_out[sg][r * 8u + c4])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint idx = tid; idx < uint(M * M); idx += 128u) {
    const int i = int(idx) / M;
    const int j = int(idx) % M;
    tg_B[i][j] = (j <= i) ? (tg_A[i][j] * tg_beta[j]) : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int tile = int(sg); tile < NM * NV; tile += 4) {
    const int ti = tile / NV;
    const int tv = tile % NV;
    metal::simdgroup_float8x8 acc = metal::simdgroup_float8x8(0.0f);
    for (int mm = 0; mm <= ti; ++mm) {
        metal::simdgroup_float8x8 a, bmat;
        metal::simdgroup_load(a, &tg_B[ti * 8][mm * 8], uint64_t(M), ulong2(0, 0), false);
        metal::simdgroup_load(bmat, &tg_VQ[uint(mm * 8) * uint(DV) + uint(tv * 8)], uint64_t(DV), ulong2(0, 0), false);
        metal::simdgroup_multiply_accumulate(acc, a, bmat, acc);
    }
    metal::simdgroup_store(acc, U_out + (ch_idx * uint64_t(M) + uint64_t(ti * 8)) * uint64_t(DV) + uint64_t(tv * 8), uint64_t(DV));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int t_loc = int(sg); t_loc < C; t_loc += 4) {
    const int t = int(c_idx) * C + t_loc;
    const int s_t = t_loc * NH + (NH - 1);
    float qv[K_PER_LANE];
    if (t < SEQ) {
        const uint64_t q_base = ((uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h)) * uint64_t(DK);
        float q_sq = 0.0f;
        for (int l = 0; l < K_PER_LANE; ++l) {
            float v = float(q_in[q_base + uint64_t(lane + uint(l) * 32u)]);
            qv[l] = v;
            q_sq = metal::fma(v, v, q_sq);
        }
        float inv = metal::rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        for (int l = 0; l < K_PER_LANE; ++l) qv[l] *= inv;
    } else {
        for (int l = 0; l < K_PER_LANE; ++l) qv[l] = 0.0f;
    }
    const float q_dec_sc = metal::precise::exp(tg_G[s_t]);
    const uint64_t qd_row = (ch_idx * uint64_t(C) + uint64_t(t_loc)) * uint64_t(DK);
    for (int l = 0; l < K_PER_LANE; ++l) {
        const uint d = lane + uint(l) * 32u;
        tg_VQ[uint(t_loc) * uint(DK) + d] = qv[l];
        Q_dec_out[qd_row + d] = half(qv[l] * q_dec_sc);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (int(sg) < NM) {
    const int tj = int(sg);
    metal::simdgroup_float8x8 acc = metal::simdgroup_float8x8(0.0f);
    for (int kk = 0; kk < NK; ++kk) {
        metal::simdgroup_float8x8 qm, kt;
        metal::simdgroup_load(qm, tg_VQ + uint(kk * 8), uint64_t(DK), ulong2(0, 0), false);
        metal::simdgroup_load(kt, &tg_K[tj * 8][kk * 8], uint64_t(DK), ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc, qm, kt, acc);
    }
    metal::simdgroup_store(acc, &tg_out[sg][0], 8ul);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(sg) < NM) {
    const int tj = int(sg);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        const int t_loc = int(idx >> 3u);
        const int j = tj * 8 + int(idx & 7u);
        const int t = int(c_idx) * C + t_loc;
        const int s_t = t_loc * NH + (NH - 1);
        const uint64_t p_off = (ch_idx * uint64_t(C) + uint64_t(t_loc)) * uint64_t(M) + uint64_t(j);
        if (j <= s_t && t < SEQ) {
            P_out[p_off] = half(tg_out[sg][idx] * metal::precise::exp(tg_G[s_t] - tg_G[j]));
        } else {
            P_out[p_off] = half(0.0h);
        }
    }
}
