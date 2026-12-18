// Fused single-pass Rank-NH Householder Gated DeltaProduct (GDP) recurrence.
// Keeps the [BV, DK] slice of float32 state in registers across all SEQ tokens: reads state ONCE and writes ONCE.
// Grid: (128, DV / BV, B * H), Threadgroup: (128, 1, 1) (4 simdgroups, each owns BV / 4 v-rows; 32 lanes split DK).
// Template args: T (bf16/f16/f32), H, DK (multiple of 32, <=128), DV (multiple of BV), NH, BV (multiple of 4, <=16),
//                CAPTURE (0/1), HAS_LB (0/1). SEQ is read at runtime from q_in_shape[1].
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint v_tile = threadgroup_position_in_grid.y;
const uint bh = threadgroup_position_in_grid.z;
const uint b = bh / uint(H);
const uint h = bh % uint(H);

constexpr int K_PER_LANE = DK / 32;
constexpr int ROWS_PER_SG = BV / 4;

const uint v_base = v_tile * uint(BV) + sg * uint(ROWS_PER_SG);
const uint64_t state_bh_base = uint64_t(bh) * uint64_t(DV) * uint64_t(DK);

// Load this thread's slice of float32 state [ROWS_PER_SG, K_PER_LANE] once into registers.
float S[ROWS_PER_SG][K_PER_LANE];
for (int r = 0; r < ROWS_PER_SG; ++r) {
    const uint64_t row_off = state_bh_base + uint64_t(v_base + uint(r)) * uint64_t(DK);
    for (int j = 0; j < K_PER_LANE; ++j) {
        S[r][j] = state_in[row_off + uint64_t(lane + uint(j) * 32u)];
    }
}

threadgroup float vec_sh[DK];
threadgroup float scalar_sh[2]; // [0] = decay factor, [1] = beta_m

const float a_exp = metal::precise::exp(float(a_log[h]));
const float dt_b = float(dt_bias[h]);
const float q_scale = metal::rsqrt(float(DK));
const float lb = lb_arr[0];

const int SEQ = q_in_shape[1];
for (int t = 0; t < SEQ; ++t) {
    const uint64_t bt = uint64_t(b) * uint64_t(SEQ) + uint64_t(t);
    const uint64_t bth = bt * uint64_t(H) + uint64_t(h);

    // 1. Bounded log decay (in f32) computed by lane 0 of sg 0, broadcast via scalar_sh[0].
    if (sg == 0 && lane == 0) {
        float x = float(decay[bth]) + dt_b;
        float sp = (x <= 20.0f) ? ((x < -80.0f) ? 0.0f : metal::precise::log(1.0f + metal::precise::exp(x))) : x;
        float g = -a_exp * sp;
        if (HAS_LB && g < lb) g = lb;
        scalar_sh[0] = metal::precise::exp(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float dec = scalar_sh[0];

    // Apply decay once before all NH Householder updates.
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        for (int j = 0; j < K_PER_LANE; ++j) {
            S[r][j] *= dec;
        }
    }

    // 2. Apply NH sequential Householder delta-rule updates in registers.
    for (int m = 0; m < NH; ++m) {
        const uint64_t bthm = bth * uint64_t(NH) + uint64_t(m);
        if (sg == 0) {
            float kv[K_PER_LANE];
            float k_sq = 0.0f;
            const uint64_t k_base = bthm * uint64_t(DK);
            for (int j = 0; j < K_PER_LANE; ++j) {
                float val = float(k_in[k_base + uint64_t(lane + uint(j) * 32u)]);
                kv[j] = val;
                k_sq += val * val;
            }
            float k_norm_inv = metal::rsqrt(simd_sum(k_sq) + 1e-6f);
            for (int j = 0; j < K_PER_LANE; ++j) {
                vec_sh[lane + uint(j) * 32u] = kv[j] * k_norm_inv;
            }
            if (lane == 0) {
                float bl = float(beta_logits[bthm]);
                scalar_sh[1] = (bl < -80.0f) ? 0.0f : ((bl > 80.0f) ? 1.0f : 1.0f / (1.0f + metal::precise::exp(-bl)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kh[K_PER_LANE];
        for (int j = 0; j < K_PER_LANE; ++j) {
            kh[j] = vec_sh[lane + uint(j) * 32u];
        }
        const float beta_m = scalar_sh[1];
        const uint64_t v_off_base = bthm * uint64_t(DV);

        for (int r = 0; r < ROWS_PER_SG; ++r) {
            float dot = 0.0f;
            for (int j = 0; j < K_PER_LANE; ++j) {
                dot += S[r][j] * kh[j];
            }
            float v_pred = simd_sum(dot);
            float v_tgt = float(v_in[v_off_base + uint64_t(v_base + uint(r))]);
            float delta = (v_tgt - v_pred) * beta_m;
            for (int j = 0; j < K_PER_LANE; ++j) {
                S[r][j] += delta * kh[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Read output with L2-normalized scaled q after all NH updates.
    if (sg == 0) {
        float qv[K_PER_LANE];
        float q_sq = 0.0f;
        const uint64_t q_base = bth * uint64_t(DK);
        for (int j = 0; j < K_PER_LANE; ++j) {
            float val = float(q_in[q_base + uint64_t(lane + uint(j) * 32u)]);
            qv[j] = val;
            q_sq += val * val;
        }
        float q_norm_inv = metal::rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        for (int j = 0; j < K_PER_LANE; ++j) {
            vec_sh[lane + uint(j) * 32u] = qv[j] * q_norm_inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qh[K_PER_LANE];
    for (int j = 0; j < K_PER_LANE; ++j) {
        qh[j] = vec_sh[lane + uint(j) * 32u];
    }
    const uint64_t o_base = bth * uint64_t(DV);
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        float dot = 0.0f;
        for (int j = 0; j < K_PER_LANE; ++j) {
            dot += S[r][j] * qh[j];
        }
        float o_val = simd_sum(dot);
        if (lane == 0) {
            o_out[o_base + uint64_t(v_base + uint(r))] = T(o_val);
        }
    }

    if (CAPTURE) {
        const uint64_t cap_base = (bt * uint64_t(H) + uint64_t(h)) * uint64_t(DV) * uint64_t(DK);
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const uint64_t row_off = cap_base + uint64_t(v_base + uint(r)) * uint64_t(DK);
            for (int j = 0; j < K_PER_LANE; ++j) {
                state_seq[row_off + uint64_t(lane + uint(j) * 32u)] = S[r][j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Write final float32 state once.
for (int r = 0; r < ROWS_PER_SG; ++r) {
    const uint64_t row_off = state_bh_base + uint64_t(v_base + uint(r)) * uint64_t(DK);
    for (int j = 0; j < K_PER_LANE; ++j) {
        state_out[row_off + uint64_t(lane + uint(j) * 32u)] = S[r][j];
    }
}
