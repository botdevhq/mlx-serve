// Fused shared-KV block-online-softmax Sparse MQA attention over per-query top-k indices.
// Loads BK (8 for bf16/f16, 4 for f32) K/V rows ONCE into threadgroup memory for all H heads
// and rescales accumulators once per BK-block instead of every key.
// Uses contiguous vec<T, 4> lane loads/stores when HD % 128 == 0 and K_STRIDE % 4 == 0.
// Inputs: q [S, H, HD], k_cache [T, K_STRIDE], v_cache [T, HD], indices [S, TOPK] (int32, -1 = masked), scale_arr [1].
// Output: out [S, H, HD].
// Grid: (NSG * 32, 1, S), Threadgroup: (NSG * 32, 1, 1).
// Template args: T (bf16/f16/f32), H, HD (multiple of 32, <=256), K_STRIDE, TOPK, NSG (4 or 8), H_PER_SG, BK (4 or 8).
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint s = threadgroup_position_in_grid.z;
constexpr int D_PER_LANE = HD / 32;
constexpr uint D4 = uint(HD) / 4u;
constexpr bool USE_V4 = ((uint(HD) & 127u) == 0u) && ((uint(K_STRIDE) & 3u) == 0u);
constexpr uint V4_PER_LANE = USE_V4 ? (uint(HD) / 128u) : 1u;
const float scale = scale_arr[0];

threadgroup T K_sh[BK][HD];
threadgroup T V_sh[BK][HD];
threadgroup int idx_sh[BK];
const uint64_t idx_base = uint64_t(s) * uint64_t(TOPK);

if (USE_V4) {
    float4 q_reg[H_PER_SG][V4_PER_LANE];
    float4 acc[H_PER_SG][V4_PER_LANE];
    float m_i[H_PER_SG];
    float l_i[H_PER_SG];

    #pragma clang loop unroll(full)
    for (int hi = 0; hi < H_PER_SG; ++hi) {
        const uint h = sg + uint(hi) * uint(NSG);
        m_i[hi] = -INFINITY;
        l_i[hi] = 0.0f;
        if (h < uint(H)) {
            const uint64_t q_base = (uint64_t(s) * uint64_t(H) + uint64_t(h)) * uint64_t(HD);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < V4_PER_LANE; ++j) {
                const uint64_t q0 = q_base + uint64_t((lane * V4_PER_LANE + j) * 4u);
                q_reg[hi][j] = float4(float(q[q0]), float(q[q0 + 1u]), float(q[q0 + 2u]), float(q[q0 + 3u])) * scale;
                acc[hi][j] = float4(0.0f);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < V4_PER_LANE; ++j) {
                q_reg[hi][j] = float4(0.0f);
                acc[hi][j] = float4(0.0f);
            }
        }
    }

    for (int k0 = 0; k0 < TOPK; k0 += BK) {
        if (sg == 0u && lane < uint(BK)) {
            idx_sh[lane] = (k0 + int(lane) < TOPK) ? indices[idx_base + uint64_t(k0 + int(lane))] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = sg; b < uint(BK); b += uint(NSG)) {
            const int pos = idx_sh[b];
            if (pos >= 0) {
                const device vec<T, 4>* kp = (const device vec<T, 4>*)(k_cache + uint64_t(pos) * uint64_t(K_STRIDE));
                const device vec<T, 4>* vp = (const device vec<T, 4>*)(v_cache + uint64_t(pos) * uint64_t(HD));
                threadgroup vec<T, 4>* kd = (threadgroup vec<T, 4>*)(&K_sh[b][0]);
                threadgroup vec<T, 4>* vd = (threadgroup vec<T, 4>*)(&V_sh[b][0]);
                for (uint d4 = lane; d4 < D4; d4 += 32u) {
                    kd[d4] = kp[d4];
                    vd[d4] = vp[d4];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            const threadgroup vec<T, 4>* kp = (const threadgroup vec<T, 4>*)(&K_sh[b][0]);
            float4 k_v[V4_PER_LANE];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < V4_PER_LANE; ++j) k_v[j] = float4(kp[lane * V4_PER_LANE + j]);
            #pragma clang loop unroll(full)
            for (int hi = 0; hi < H_PER_SG; ++hi) {
                float d = dot(q_reg[hi][0], k_v[0]);
                #pragma clang loop unroll(full)
                for (uint j = 1u; j < V4_PER_LANE; ++j) d += dot(q_reg[hi][j], k_v[j]);
                float score = simd_sum(d);
                sc[hi][b] = score;
                if (score > m_blk[hi] || score != score) m_blk[hi] = score;
            }
        }

        #pragma clang loop unroll(full)
        for (int hi = 0; hi < H_PER_SG; ++hi) {
            float m_cur = m_i[hi];
            float m_new = m_blk[hi];
            if (m_new != m_cur) {
                float alpha = (m_cur == -INFINITY) ? 0.0f : metal::exp(m_cur - m_new);
                l_i[hi] *= alpha;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < V4_PER_LANE; ++j) acc[hi][j] *= alpha;
                m_i[hi] = m_new;
            }
        }

        for (int b = 0; b < BK; ++b) {
            if (idx_sh[b] < 0) continue;
            const threadgroup vec<T, 4>* vp = (const threadgroup vec<T, 4>*)(&V_sh[b][0]);
            float4 v_v[V4_PER_LANE];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < V4_PER_LANE; ++j) v_v[j] = float4(vp[lane * V4_PER_LANE + j]);
            #pragma clang loop unroll(full)
            for (int hi = 0; hi < H_PER_SG; ++hi) {
                float m_new = m_i[hi];
                float score = sc[hi][b];
                float p = (m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : metal::exp(score - m_new));
                l_i[hi] += p;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < V4_PER_LANE; ++j) acc[hi][j] = metal::fma(p, v_v[j], acc[hi][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int hi = 0; hi < H_PER_SG; ++hi) {
        const uint h = sg + uint(hi) * uint(NSG);
        if (h < uint(H)) {
            const float inv_l = (l_i[hi] > 0.0f) ? (1.0f / l_i[hi]) : 0.0f;
            device vec<T, 4>* op = (device vec<T, 4>*)(out + (uint64_t(s) * uint64_t(H) + uint64_t(h)) * uint64_t(HD));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < V4_PER_LANE; ++j) {
                const float4 v = acc[hi][j] * inv_l;
                op[lane * V4_PER_LANE + j] = vec<T, 4>(T(v.x), T(v.y), T(v.z), T(v.w));
            }
        }
    }
    return;
}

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
