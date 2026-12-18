// Fused causal-skipping DSA sparse indexer scoring with simdgroup_float8x8 MMA.
// Computes neg_scores[q, k] = (k > past + q) ? +inf : -sum_{h=0..IH-1} max(0, dot(iq[q, h], k_cache[k, HD..])) * iw[q, h].
// Stages K_sh[32][IHD] ONCE across all IH heads when IHD <= 128 and (IHD % 8 == 0), cutting IH-way redundant k_cache reads.
// Grid: (((T_KV + 31) / 32) * 128, (Q + 31) / 32, 1), Threadgroup: (128, 1, 1) (4 simdgroups, 32x32 tile).
// Template args: T (bf16/f16/f32), IH, IHD (mult of 8), HD, K_STRIDE. Q is read from iq_shape[0].
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint k0 = threadgroup_position_in_grid.x * 32u;
const uint q0 = threadgroup_position_in_grid.y * 32u;
const int past = params[0];
const uint t_kv = uint(params[1]);
const int Q = iq_shape[0];

const uint r_load = tid >> 2u;
const uint c_load = (tid & 3u) * 8u;

if (int(k0) > past + int(q0) + 31) {
    const uint q = q0 + r_load;
    if (q < uint(Q)) {
        const uint64_t out_base = uint64_t(q) * uint64_t(t_kv);
        for (uint j = 0u; j < 8u; ++j) {
            const uint kv = k0 + c_load + j;
            if (kv < t_kv) neg_scores[out_base + uint64_t(kv)] = INFINITY;
        }
    }
    return;
}

constexpr bool HOIST_K = (IHD <= 128) && ((IHD & 7) == 0);
constexpr int K_SH_COLS = HOIST_K ? IHD : 32;
threadgroup float Q_sh[32][32];
threadgroup float K_sh[32][K_SH_COLS];
threadgroup float sum_sh[32][32];

for (uint j = 0u; j < 8u; ++j) sum_sh[r_load][c_load + j] = 0.0f;

const uint q_ld = q0 + r_load;
const uint k_ld = k0 + r_load;
if (HOIST_K) {
    if (k_ld < t_kv) {
        const uint64_t k_off = uint64_t(k_ld) * uint64_t(K_STRIDE) + uint64_t(HD);
        for (int d = int(c_load); d < IHD; d += 32) {
            const uint64_t kd = k_off + uint64_t(d);
            *((threadgroup float4*)(&K_sh[r_load][d]))     = float4(float(k_cache[kd]), float(k_cache[kd + 1u]), float(k_cache[kd + 2u]), float(k_cache[kd + 3u]));
            *((threadgroup float4*)(&K_sh[r_load][d + 4])) = float4(float(k_cache[kd + 4u]), float(k_cache[kd + 5u]), float(k_cache[kd + 6u]), float(k_cache[kd + 7u]));
        }
    } else {
        for (int d = int(c_load); d < IHD; d += 32) {
            *((threadgroup float4*)(&K_sh[r_load][d]))     = float4(0.0f);
            *((threadgroup float4*)(&K_sh[r_load][d + 4])) = float4(0.0f);
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int ih = 0; ih < IH; ++ih) {
    metal::simdgroup_float8x8 acc[4];
    #pragma clang loop unroll(full)
    for (int bk = 0; bk < 4; ++bk) acc[bk] = metal::simdgroup_float8x8(0.0f);

    for (int d0 = 0; d0 < IHD; d0 += 32) {
        const int d_lim = metal::min(32, IHD - d0);
        if (HOIST_K && d_lim == 32) {
            if (q_ld < uint(Q)) {
                const uint64_t qo = (uint64_t(q_ld) * uint64_t(IH) + uint64_t(ih)) * uint64_t(IHD) + uint64_t(d0) + c_load;
                *((threadgroup float4*)(&Q_sh[r_load][c_load]))     = float4(float(iq[qo]), float(iq[qo + 1u]), float(iq[qo + 2u]), float(iq[qo + 3u]));
                *((threadgroup float4*)(&Q_sh[r_load][c_load + 4])) = float4(float(iq[qo + 4u]), float(iq[qo + 5u]), float(iq[qo + 6u]), float(iq[qo + 7u]));
            } else {
                *((threadgroup float4*)(&Q_sh[r_load][c_load]))     = float4(0.0f);
                *((threadgroup float4*)(&Q_sh[r_load][c_load + 4])) = float4(0.0f);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                const int d = d0 + int(c_load + j);
                Q_sh[r_load][c_load + j] = (q_ld < uint(Q) && d < IHD)
                    ? float(iq[(uint64_t(q_ld) * uint64_t(IH) + uint64_t(ih)) * uint64_t(IHD) + uint64_t(d)])
                    : 0.0f;
                if (!HOIST_K) {
                    K_sh[r_load][c_load + j] = (k_ld < t_kv && d < IHD)
                        ? float(k_cache[uint64_t(k_ld) * uint64_t(K_STRIDE) + uint64_t(HD + d)])
                        : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int dk = 0; dk < d_lim; dk += 8) {
            metal::simdgroup_float8x8 qf;
            metal::simdgroup_load(qf, &Q_sh[sg * 8u][dk], 32ul, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (int bk = 0; bk < 4; ++bk) {
                metal::simdgroup_float8x8 kf;
                const int k_col = HOIST_K ? (d0 + dk) : dk;
                metal::simdgroup_load(kf, &K_sh[bk * 8][k_col], uint64_t(K_SH_COLS), ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[bk], qf, kf, acc[bk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int bk = 0; bk < 4; ++bk) {
        metal::simdgroup_store(acc[bk], &Q_sh[sg * 8u][bk * 8], 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float w_val = (q_ld < uint(Q)) ? iw[uint64_t(q_ld) * uint64_t(IH) + uint64_t(ih)] : 0.0f;
    for (uint j = 0u; j < 8u; ++j) {
        const float d = Q_sh[r_load][c_load + j];
        const float rel = (d > 0.0f || d != d) ? d : 0.0f;
        sum_sh[r_load][c_load + j] = metal::fma(rel, w_val, sum_sh[r_load][c_load + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (q_ld < uint(Q)) {
    const uint64_t out_base = uint64_t(q_ld) * uint64_t(t_kv);
    const int max_kv = past + int(q_ld);
    for (uint j = 0u; j < 8u; ++j) {
        const uint kv = k0 + c_load + j;
        if (kv < t_kv) {
            neg_scores[out_base + uint64_t(kv)] = (int(kv) > max_kv) ? INFINITY : -sum_sh[r_load][c_load + j];
        }
    }
}
