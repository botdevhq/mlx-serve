// NemoChonk fused MoE router sigmoid + bias + exact top-k selection + renormalization.
// Replaces 10 MLX ops (sigmoid, add, neg, argsort, slice, take_along_axis, sum, div, mul, contiguous)
// with a single deterministic kernel. TG = (128, 1, 1), 48 B TG memory. Universal M1-M5+ safe.

threadgroup float tg_val[4];
threadgroup uint tg_idx[4];
threadgroup float tg_sc[4];

const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

constexpr uint EP = (uint(E) + 127u) >> 7u;
const size_t row_off = size_t(row) * uint(E);

float my_key[EP];
float my_sc[EP];
#pragma clang loop unroll(full)
for (uint i = 0u; i < EP; ++i) {
    const uint e = tid + i * 128u;
    if (e < uint(E)) {
        const float lg = logits[row_off + e];
        const float sc = 1.0f / (1.0f + metal::precise::exp(-lg));
        my_sc[i] = sc;
        const float base = (LOGIT_SPACE != 0) ? lg : sc;
        my_key[i] = (HAS_BIAS != 0) ? (base + biases[e]) : base;
    } else {
        my_sc[i] = 0.0f;
        my_key[i] = -INFINITY;
    }
}

uint out_e[TOPK];
float out_s[TOPK];

for (uint k = 0u; k < uint(TOPK); ++k) {
    float best_v = -INFINITY;
    uint best_e = 0xFFFFFFFFu;
    float best_sc = 0.0f;
    uint best_i = 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < EP; ++i) {
        const float v = my_key[i];
        const uint e = tid + i * 128u;
        if (v > best_v || (v == best_v && e < best_e)) {
            best_v = v;
            best_e = e;
            best_sc = my_sc[i];
            best_i = i;
        }
    }

    const float sg_v = simd_max(best_v);
    const uint cand_e = (best_v == sg_v) ? best_e : 0xFFFFFFFFu;
    const uint sg_e = simd_min(cand_e);
    const float sg_sc = simd_sum((best_e == sg_e) ? best_sc : 0.0f);
    if (lane == 0u) {
        tg_val[sg] = sg_v;
        tg_idx[sg] = sg_e;
        tg_sc[sg] = sg_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = tg_val[0];
    uint win_e = tg_idx[0];
    float win_sc = tg_sc[0];
    #pragma clang loop unroll(full)
    for (uint s = 1u; s < 4u; ++s) {
        const float v = tg_val[s];
        const uint e = tg_idx[s];
        if (v > win_v || (v == win_v && e < win_e)) {
            win_v = v;
            win_e = e;
            win_sc = tg_sc[s];
        }
    }

    if (tid == 0u) {
        out_e[k] = win_e;
        out_s[k] = win_sc;
    }
    if (best_e == win_e) {
        my_key[best_i] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) {
    float denom = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) denom += out_s[k];
    const float routed_scale = params[0];
    const size_t out_off = size_t(row) * uint(TOPK);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) {
        inds[out_off + k] = out_e[k];
        weights[out_off + k] = (out_s[k] / denom) * routed_scale;
    }
}
