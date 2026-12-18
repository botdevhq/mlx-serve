// Fused shared-KV block-online-softmax Sparse MQA attention over per-query top-k indices.
// Loads BK (8 for bf16/f16, 4 for f32) K/V rows ONCE into threadgroup memory for all H heads
// and rescales accumulators once per BK-block instead of every key.
// Inputs: q [S, H, HD], k_cache [T, K_STRIDE], v_cache [T, HD], indices [S, TOPK] (int32, -1 = masked), scale_arr [1].
// Output: out [S, H, HD].
// Grid: (NSG * 32, 1, S), Threadgroup: (NSG * 32, 1, 1).
// Template args: T (bf16/f16/f32), H, HD (multiple of 32, <=256), K_STRIDE, TOPK, NSG (4 or 8), H_PER_SG, BK (4 or 8).
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint s = threadgroup_position_in_grid.z;
constexpr int D_PER_LANE = HD / 32;
constexpr uint D4 = uint(HD) / 4u;
const float scale = scale_arr[0];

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

threadgroup T K_sh[BK][HD];
threadgroup T V_sh[BK][HD];
threadgroup int idx_sh[BK];

const uint64_t idx_base = uint64_t(s) * uint64_t(TOPK);
const bool vec_k = (uint(K_STRIDE) & 3u) == 0u;

for (int k0 = 0; k0 < TOPK; k0 += BK) {
    if (sg == 0u && lane < uint(BK)) {
        idx_sh[lane] = (k0 + int(lane) < TOPK) ? indices[idx_base + uint64_t(k0 + int(lane))] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < uint(BK); b += uint(NSG)) {
        const int pos = idx_sh[b];
        if (pos >= 0) {
            const uint64_t k_off = uint64_t(pos) * uint64_t(K_STRIDE);
            const uint64_t v_off = uint64_t(pos) * uint64_t(HD);
            if (vec_k) {
                for (uint d4 = lane; d4 < D4; d4 += 32u) {
                    *((threadgroup vec<T, 4>*)(&K_sh[b][d4 * 4u])) = *((const device vec<T, 4>*)(k_cache + k_off + d4 * 4u));
                }
            } else {
                for (int j = 0; j < D_PER_LANE; ++j) {
                    const uint d = lane + uint(j) * 32u;
                    K_sh[b][d] = k_cache[k_off + d];
                }
            }
            for (uint d4 = lane; d4 < D4; d4 += 32u) {
                *((threadgroup vec<T, 4>*)(&V_sh[b][d4 * 4u])) = *((const device vec<T, 4>*)(v_cache + v_off + d4 * 4u));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Score all BK keys and find block max per head.
    float sc[H_PER_SG][BK];
    float m_blk[H_PER_SG];
    #pragma clang loop unroll(full)
    for (int hi = 0; hi < H_PER_SG; ++hi) m_blk[hi] = m_i[hi];

    for (int b = 0; b < BK; ++b) {
        if (idx_sh[b] < 0) {
            #pragma clang loop unroll(full)
            for (int hi = 0; hi < H_PER_SG; ++hi) sc[hi][b] = -INFINITY;
            continue;
        }
        float k_reg[D_PER_LANE];
        for (int j = 0; j < D_PER_LANE; ++j) k_reg[j] = float(K_sh[b][lane + uint(j) * 32u]);
        #pragma clang loop unroll(full)
        for (int hi = 0; hi < H_PER_SG; ++hi) {
            float dot = 0.0f;
            for (int j = 0; j < D_PER_LANE; ++j) dot = metal::fma(q_reg[hi][j], k_reg[j], dot);
            float score = simd_sum(dot);
            sc[hi][b] = score;
            if (score > m_blk[hi] || score != score) m_blk[hi] = score;
        }
    }

    // 2. Rescale running accumulators ONCE per BK block.
    #pragma clang loop unroll(full)
    for (int hi = 0; hi < H_PER_SG; ++hi) {
        float m_cur = m_i[hi];
        float m_new = m_blk[hi];
        if (m_new != m_cur) {
            float alpha = (m_cur == -INFINITY) ? 0.0f : metal::exp(m_cur - m_new);
            l_i[hi] *= alpha;
            for (int j = 0; j < D_PER_LANE; ++j) acc[hi][j] *= alpha;
            m_i[hi] = m_new;
        }
    }

    // 3. Accumulate exp(score - m_new) * V across the BK block.
    for (int b = 0; b < BK; ++b) {
        if (idx_sh[b] < 0) continue;
        float v_reg[D_PER_LANE];
        for (int j = 0; j < D_PER_LANE; ++j) v_reg[j] = float(V_sh[b][lane + uint(j) * 32u]);
        #pragma clang loop unroll(full)
        for (int hi = 0; hi < H_PER_SG; ++hi) {
            float m_new = m_i[hi];
            float score = sc[hi][b];
            float p = (m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : metal::exp(score - m_new));
            l_i[hi] += p;
            for (int j = 0; j < D_PER_LANE; ++j) acc[hi][j] = metal::fma(p, v_reg[j], acc[hi][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma clang loop unroll(full)
for (int hi = 0; hi < H_PER_SG; ++hi) {
    const uint h = sg + uint(hi) * uint(NSG);
    if (h < uint(H)) {
        const float inv_l = (l_i[hi] > 0.0f) ? (1.0f / l_i[hi]) : 0.0f;
        const uint64_t q_base = (uint64_t(s) * uint64_t(H) + uint64_t(h)) * uint64_t(HD);
        for (int j = 0; j < D_PER_LANE; ++j) {
            out[q_base + uint64_t(lane + uint(j) * 32u)] = T(acc[hi][j] * inv_l);
        }
    }
}
