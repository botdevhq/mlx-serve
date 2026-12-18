// Chunked WY parallel prep for Rank-NH Householder GDP linear attention prefill.
// Writes unit-bounded WY matrices W, K_dec, Q_dec, P in half (2x less bandwidth, 8x finer than BF16)
// and U in float32 (exact for arbitrary V scale). All exp(G_hi - G_lo) arguments are <= 0.
// Grid: (128, NC, B * H), Threadgroup: (128, 1, 1) (4 simdgroups).
// Template args: T (bf16/f16/f32), H, DK (<=128, mult of 32), DV, NH (1..3), C (8), M (C * NH <= 24),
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
const float a_exp = metal::precise::exp(float(a_log[h]));
const float dt_b = float(dt_bias[h]);
const float q_scale = metal::rsqrt(float(DK));
const float lb = lb_arr[0];

threadgroup float tg_K[M][DK];
threadgroup float tg_A[M][M];
threadgroup float tg_G[M];
threadgroup float tg_beta[M];
threadgroup float tg_bg[M];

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
    const int t = int(c_idx) * C + (idx / NH);
    const int m = idx % NH;
    if (t < SEQ) {
        const uint64_t k_base = (((uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h)) * uint64_t(NH) + uint64_t(m)) * uint64_t(DK);
        float kv[K_PER_LANE];
        float k_sq = 0.0f;
        for (int l = 0; l < K_PER_LANE; ++l) {
            float v = float(k_in[k_base + uint64_t(lane + uint(l) * 32u)]);
            kv[l] = v;
            k_sq = metal::fma(v, v, k_sq);
        }
        float inv = metal::rsqrt(simd_sum(k_sq) + 1e-6f);
        for (int l = 0; l < K_PER_LANE; ++l) {
            tg_K[idx][lane + uint(l) * 32u] = kv[l] * inv;
        }
    } else {
        for (int l = 0; l < K_PER_LANE; ++l) {
            tg_K[idx][lane + uint(l) * 32u] = 0.0f;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float acc = 0.0f;
    for (int i = 0; i < M; ++i) {
        acc += tg_G[i];
        tg_G[i] = acc;
        tg_bg[i] = tg_beta[i] * metal::precise::exp(acc);
    }
    g_end_out[uint64_t(bh) * uint64_t(NC) + uint64_t(c_idx)] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float g_end = tg_G[M - 1];
const uint64_t ch_idx = uint64_t(bh) * uint64_t(NC) + uint64_t(c_idx);

for (int i = int(sg); i < M; i += 4) {
    const float sc = metal::precise::exp(g_end - tg_G[i]);
    const uint64_t kd_row = (ch_idx * uint64_t(M) + uint64_t(i)) * uint64_t(DK);
    for (int l = 0; l < K_PER_LANE; ++l) {
        const uint d = lane + uint(l) * 32u;
        K_dec_out[kd_row + d] = half(tg_K[i][d] * sc);
    }
    const float bi = tg_beta[i];
    const float gi = tg_G[i];
    for (int j = 0; j < M; ++j) {
        if (j < i) {
            float dot = 0.0f;
            for (int l = 0; l < K_PER_LANE; ++l) {
                const uint d = lane + uint(l) * 32u;
                dot = metal::fma(tg_K[i][d], tg_K[j][d], dot);
            }
            float s = simd_sum(dot);
            if (lane == 0u) tg_A[i][j] = bi * metal::precise::exp(gi - tg_G[j]) * s;
        } else if (lane == 0u) {
            tg_A[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    for (int i = 1; i < M; ++i) {
        float val = 0.0f;
        if (int(lane) < i) {
            val = tg_A[i][lane];
            for (int k = int(lane) + 1; k < i; ++k) {
                val = metal::fma(tg_A[i][k], tg_A[k][lane], val);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lane) < i) tg_A[i][lane] = -val;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int i = int(sg); i < M; i += 4) {
    float wv[K_PER_LANE];
    for (int l = 0; l < K_PER_LANE; ++l) wv[l] = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float coef = tg_A[i][j] * tg_bg[j];
        for (int l = 0; l < K_PER_LANE; ++l) {
            wv[l] = metal::fma(coef, tg_K[j][lane + uint(l) * 32u], wv[l]);
        }
    }
    const uint64_t w_row = (ch_idx * uint64_t(M) + uint64_t(i)) * uint64_t(DK);
    for (int l = 0; l < K_PER_LANE; ++l) {
        W_out[w_row + uint64_t(lane + uint(l) * 32u)] = half(wv[l]);
    }

    const uint64_t u_row = (ch_idx * uint64_t(M) + uint64_t(i)) * uint64_t(DV);
    for (uint d = lane; d < uint(DV); d += 32u) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const int t = int(c_idx) * C + (j / NH);
            if (t < SEQ) {
                const int m = j % NH;
                const uint64_t v_off = (((uint64_t(b) * uint64_t(SEQ) + uint64_t(t)) * uint64_t(H) + uint64_t(h)) * uint64_t(NH) + uint64_t(m)) * uint64_t(DV) + d;
                acc = metal::fma(tg_A[i][j] * tg_beta[j], float(v_in[v_off]), acc);
            }
        }
        U_out[u_row + d] = acc;
    }
}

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
        Q_dec_out[qd_row + uint64_t(lane + uint(l) * 32u)] = half(qv[l] * q_dec_sc);
    }
    const uint64_t p_row = (ch_idx * uint64_t(C) + uint64_t(t_loc)) * uint64_t(M);
    for (int j = 0; j < M; ++j) {
        if (j <= s_t && t < SEQ) {
            float dot = 0.0f;
            for (int l = 0; l < K_PER_LANE; ++l) {
                dot = metal::fma(qv[l], tg_K[j][lane + uint(l) * 32u], dot);
            }
            float s = simd_sum(dot);
            if (lane == 0u) P_out[p_row + uint64_t(j)] = half(s * metal::precise::exp(tg_G[s_t] - tg_G[j]));
        } else if (lane == 0u) {
            P_out[p_row + uint64_t(j)] = half(0.0h);
        }
    }
}
