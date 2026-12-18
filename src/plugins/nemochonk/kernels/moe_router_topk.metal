// NemoChonk fused MoE router sigmoid + bias + exact top-k selection + renormalization.
// Replaces 10 MLX ops (sigmoid, add, neg, argsort, slice, take_along_axis, sum, div, mul, contiguous)
// with a single deterministic kernel. TG = (128, 1, 1), 48 B TG memory. Universal M1-M5+ safe.
// Sanitizes non-finite logits/keys and guarantees every emitted expert id is distinct and < E with finite weights.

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
bool my_avail[EP];
#pragma clang loop unroll(full)
for (uint i = 0u; i < EP; ++i) {
    const uint e = tid + i * 128u;
    if (e < uint(E)) {
        const float lg = logits[row_off + e];
        const bool lg_fin = ((as_type<uint>(lg) & 0x7F800000u) != 0x7F800000u) && !isnan(lg) && !isinf(lg);
        const float raw_sc = lg_fin ? (1.0f / (1.0f + metal::precise::exp(-lg))) : ((lg > 0.0f) ? 1.0f : 0.0f);
        const float sc = (((as_type<uint>(raw_sc) & 0x7F800000u) != 0x7F800000u) && !isnan(raw_sc) && !isinf(raw_sc)) ? raw_sc : 0.0f;
        my_sc[i] = sc;
        const float base = (LOGIT_SPACE != 0) ? lg : sc;
        float v = (HAS_BIAS != 0) ? (base + biases[e]) : base;
        if (isnan(v) || isinf(v) || ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u)) {
            v = -3.4028234e38f;
        }
        my_key[i] = v;
        my_avail[i] = true;
    } else {
        my_sc[i] = 0.0f;
        my_key[i] = -INFINITY;
        my_avail[i] = false;
    }
}

uint out_e[TOPK];
float out_s[TOPK];

for (uint k = 0u; k < uint(TOPK); ++k) {
    float best_v = -INFINITY;
    uint best_e = 0xFFFFFFFFu;
    float best_sc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < EP; ++i) {
        if (my_avail[i]) {
            const float v = my_key[i];
            const uint e = tid + i * 128u;
            if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
                best_sc = my_sc[i];
            }
        }
    }

    const float sg_v = simd_max(best_v);
    const uint cand_e = (best_e != 0xFFFFFFFFu && best_v == sg_v) ? best_e : 0xFFFFFFFFu;
    const uint sg_e = simd_min(cand_e);
    const float sg_sc = simd_sum((best_e == sg_e) ? best_sc : 0.0f);
    if (lane == 0u) {
        tg_val[sg] = sg_v;
        tg_idx[sg] = sg_e;
        tg_sc[sg] = sg_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = -INFINITY;
    uint win_e = 0xFFFFFFFFu;
    float win_sc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        const uint e = tg_idx[s];
        if (e < uint(E)) {
            const float v = tg_val[s];
            if (win_e == 0xFFFFFFFFu || v > win_v || (v == win_v && e < win_e)) {
                win_v = v;
                win_e = e;
                win_sc = tg_sc[s];
            }
        }
    }

    // Never allow 0xFFFFFFFFu or out-of-range expert id to escape: fall back to smallest unselected 0..E-1.
    if (win_e >= uint(E)) {
        uint fb_e = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < EP; ++i) {
            if (my_avail[i]) {
                const uint e = tid + i * 128u;
                if (e < fb_e) fb_e = e;
            }
        }
        const uint sg_fb = simd_min(fb_e);
        if (lane == 0u) tg_idx[sg] = sg_fb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fb = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) fb = min(fb, tg_idx[s]);
        win_e = (fb < uint(E)) ? fb : (k % uint(E));
        win_sc = 0.0f;
    }

    if (tid == 0u) {
        out_e[k] = win_e;
        out_s[k] = win_sc;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < EP; ++i) {
        if (tid + i * 128u == win_e) {
            my_avail[i] = false;
            my_key[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) {
    float denom = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) denom += out_s[k];
    denom = (denom > 0.0f && isfinite(denom) && ((as_type<uint>(denom) & 0x7F800000u) != 0x7F800000u)) ? denom : 1.0f;
    const float routed_scale = params[0];
    const size_t out_off = size_t(row) * uint(TOPK);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) {
        inds[out_off + k] = out_e[k];
        const float w = (out_s[k] / denom) * routed_scale;
        weights[out_off + k] = (isfinite(w) && ((as_type<uint>(w) & 0x7F800000u) != 0x7F800000u)) ? w : 0.0f;
    }
}
