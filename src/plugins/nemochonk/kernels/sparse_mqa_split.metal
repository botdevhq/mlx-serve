// Split-K shared-KV Sparse MQA attention for small-S long-context decode (S <= 8, TOPK >= 256).
// Splits TOPK across SPLITS threadgroups per query, sharing K/V across all H heads within each split.
// Outputs partial unnormalized accumulators out_part [S, SPLITS, H, HD] (f32), m_part [S, SPLITS, H] (f32),
// and l_part [S, SPLITS, H] (f32) for exact FlashDecoding log-sum-exp merge.
// Grid: (NSG * 32, SPLITS, S), Threadgroup: (NSG * 32, 1, 1).
// Template args: T (bf16/f16/f32), H, HD (multiple of 32, <=256), K_STRIDE, TOPK, SPLITS, NSG, H_PER_SG.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint sp = threadgroup_position_in_grid.y;
const uint s = threadgroup_position_in_grid.z;
constexpr int D_PER_LANE = HD / 32;
constexpr uint D4 = uint(HD) / 4u;
const float scale = scale_arr[0];

const int chunk = (TOPK + SPLITS - 1) / SPLITS;
const int k_start = int(sp) * chunk;
const int k_end = metal::min(TOPK, k_start + chunk);

float q_reg[H_PER_SG][D_PER_LANE];
float acc[H_PER_SG][D_PER_LANE];
float m_i[H_PER_SG];
float l_i[H_PER_SG];

#pragma clang loop unroll(full)
for (int hi = 0; hi < H_PER_SG; ++hi) {
    const uint h = sg + uint(hi) * uint(NSG);
    m_i[hi] = -INFINITY;
    l_i[hi] = 0.0f;
    if (h < uint(H)) {
        const uint64_t q_base = (uint64_t(s) * uint64_t(H) + uint64_t(h)) * uint64_t(HD);
        for (int j = 0; j < D_PER_LANE; ++j) {
            q_reg[hi][j] = float(q[q_base + uint64_t(lane + uint(j) * 32u)]) * scale;
            acc[hi][j] = 0.0f;
        }
    } else {
        for (int j = 0; j < D_PER_LANE; ++j) {
            q_reg[hi][j] = 0.0f;
            acc[hi][j] = 0.0f;
        }
    }
}

threadgroup T K_sh[4][HD];
threadgroup T V_sh[4][HD];
threadgroup int idx_sh[4];

const uint64_t idx_base = uint64_t(s) * uint64_t(TOPK);
const bool vec_k = (uint(K_STRIDE) & 3u) == 0u;

for (int k0 = k_start; k0 < k_end; k0 += 4) {
    if (sg == 0u && lane < 4u) {
        idx_sh[lane] = (k0 + int(lane) < k_end) ? indices[idx_base + uint64_t(k0 + int(lane))] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (NSG >= 8) {
        if (sg < 8u) {
            const uint b_id = sg & 3u;
            const int pos = idx_sh[b_id];
            if (pos >= 0) {
                if (sg < 4u) {
                    const uint64_t k_off = uint64_t(pos) * uint64_t(K_STRIDE);
                    if (vec_k) {
                        for (uint d4 = lane; d4 < D4; d4 += 32u) {
                            *((threadgroup vec<T, 4>*)(&K_sh[b_id][d4 * 4u])) = *((const device vec<T, 4>*)(k_cache + k_off + d4 * 4u));
                        }
                    } else {
                        for (int j = 0; j < D_PER_LANE; ++j) {
                            const uint d = lane + uint(j) * 32u;
                            K_sh[b_id][d] = k_cache[k_off + d];
                        }
                    }
                } else {
                    const uint64_t v_off = uint64_t(pos) * uint64_t(HD);
                    for (uint d4 = lane; d4 < D4; d4 += 32u) {
                        *((threadgroup vec<T, 4>*)(&V_sh[b_id][d4 * 4u])) = *((const device vec<T, 4>*)(v_cache + v_off + d4 * 4u));
                    }
                }
            }
        }
    } else {
        const int pos = idx_sh[sg];
        if (pos >= 0) {
            const uint64_t k_off = uint64_t(pos) * uint64_t(K_STRIDE);
            const uint64_t v_off = uint64_t(pos) * uint64_t(HD);
            if (vec_k) {
                for (uint d4 = lane; d4 < D4; d4 += 32u) {
                    *((threadgroup vec<T, 4>*)(&K_sh[sg][d4 * 4u])) = *((const device vec<T, 4>*)(k_cache + k_off + d4 * 4u));
                }
            } else {
                for (int j = 0; j < D_PER_LANE; ++j) {
                    const uint d = lane + uint(j) * 32u;
                    K_sh[sg][d] = k_cache[k_off + d];
                }
            }
            for (uint d4 = lane; d4 < D4; d4 += 32u) {
                *((threadgroup vec<T, 4>*)(&V_sh[sg][d4 * 4u])) = *((const device vec<T, 4>*)(v_cache + v_off + d4 * 4u));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = 0; b < 4; ++b) {
        if (idx_sh[b] < 0) continue;
        float k_reg[D_PER_LANE];
        float v_reg[D_PER_LANE];
        for (int j = 0; j < D_PER_LANE; ++j) {
            const uint d = lane + uint(j) * 32u;
            k_reg[j] = float(K_sh[b][d]);
            v_reg[j] = float(V_sh[b][d]);
        }
        #pragma clang loop unroll(full)
        for (int hi = 0; hi < H_PER_SG; ++hi) {
            float dot = 0.0f;
            for (int j = 0; j < D_PER_LANE; ++j) {
                dot = metal::fma(q_reg[hi][j], k_reg[j], dot);
            }
            float score = simd_sum(dot);
            float m_cur = m_i[hi];
            float m_new = (score > m_cur || score != score) ? score : m_cur;
            float alpha = (m_cur == -INFINITY) ? 0.0f : ((m_cur == m_new) ? 1.0f : metal::precise::exp(m_cur - m_new));
            float p = (m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : metal::precise::exp(score - m_new));
            l_i[hi] = l_i[hi] * alpha + p;
            m_i[hi] = m_new;
            for (int j = 0; j < D_PER_LANE; ++j) {
                acc[hi][j] = metal::fma(acc[hi][j], alpha, p * v_reg[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma clang loop unroll(full)
for (int hi = 0; hi < H_PER_SG; ++hi) {
    const uint h = sg + uint(hi) * uint(NSG);
    if (h < uint(H)) {
        const uint64_t mh_off = (uint64_t(s) * uint64_t(SPLITS) + uint64_t(sp)) * uint64_t(H) + uint64_t(h);
        if (lane == 0u) {
            m_part[mh_off] = m_i[hi];
            l_part[mh_off] = l_i[hi];
        }
        const uint64_t o_base = mh_off * uint64_t(HD);
        for (int j = 0; j < D_PER_LANE; ++j) {
            out_part[o_base + uint64_t(lane + uint(j) * 32u)] = acc[hi][j];
        }
    }
}
