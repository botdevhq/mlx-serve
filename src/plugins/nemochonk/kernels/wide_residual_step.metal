// Fused wide-residual step: optional write (with optional extra_update) + 1 or 2 read+RMSNorm outputs.
// Grid: (256, R, 1), Threadgroup: (256, 1, 1).
// Template args: T (bf16/f16/f32), C (streams, <=8), D (hidden_size), WRITE (0/1), EXTRA (0/1), READ2 (0/1).
const uint tid = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint simd_lane = thread_index_in_simdgroup;
const uint simd_id = simdgroup_index_in_threadgroup;

const float max_forget = params[0];
const float eps1 = params[1];
const float eps2 = params[2];

float r1[C];
float r2[C];
float wg[C];
float ret[C];
for (int c = 0; c < C; ++c) {
    float l1 = float(read_logit1[c]);
    r1[c] = float(T(1.0f / (1.0f + metal::exp(-l1))));
    if (READ2) {
        float l2 = float(read_logit2[c]);
        r2[c] = float(T(1.0f / (1.0f + metal::exp(-l2))));
    }
    if (WRITE) {
        float wl = float(write_logit[c]);
        float rl = float(ret_logit[c]);
        wg[c] = 2.0f / (1.0f + metal::exp(-wl));
        ret[c] = 1.0f - max_forget / (1.0f + metal::exp(rl));
    }
}

const uint64_t row_stream_base = uint64_t(row) * uint64_t(C) * uint64_t(D);
const uint64_t row_base = uint64_t(row) * uint64_t(D);

float ss1 = 0.0f;
float ss2 = 0.0f;

// Pass 1: optional stream write + accumulate read mixtures' sum-of-squares.
for (uint d = tid; d < uint(D); d += 256) {
    float u = 0.0f;
    if (WRITE) {
        u = float(update[row_base + d]);
        if (EXTRA) {
            u += float(extra_update[row_base + d]);
        }
    }
    float mix1 = 0.0f;
    float mix2 = 0.0f;
    for (int c = 0; c < C; ++c) {
        const uint64_t idx = row_stream_base + uint64_t(c) * uint64_t(D) + d;
        float x = float(streams[idx]);
        if (WRITE) {
            T xn = T(x * ret[c] + u * wg[c]);
            new_streams[idx] = xn;
            x = float(xn);
        }
        mix1 += r1[c] * x;
        if (READ2) {
            mix2 += r2[c] * x;
        }
    }
    float m1 = float(T(mix1));
    ss1 += m1 * m1;
    if (READ2) {
        float m2 = float(T(mix2));
        ss2 += m2 * m2;
    }
}

threadgroup float tg_ss1[8];
threadgroup float tg_ss2[8];
ss1 = simd_sum(ss1);
if (READ2) ss2 = simd_sum(ss2);
if (simd_lane == 0) {
    tg_ss1[simd_id] = ss1;
    if (READ2) tg_ss2[simd_id] = ss2;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv1 = 0.0f;
float inv2 = 0.0f;
if (simd_id == 0) {
    float v1 = simd_lane < 8 ? tg_ss1[simd_lane] : 0.0f;
    v1 = simd_sum(v1);
    if (simd_lane == 0) tg_ss1[0] = metal::rsqrt(v1 / float(D) + eps1);
    if (READ2) {
        float v2 = simd_lane < 8 ? tg_ss2[simd_lane] : 0.0f;
        v2 = simd_sum(v2);
        if (simd_lane == 0) tg_ss2[0] = metal::rsqrt(v2 / float(D) + eps2);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
inv1 = tg_ss1[0];
if (READ2) inv2 = tg_ss2[0];

// Pass 2: compute final normed outputs from updated streams (already in L1 cache).
for (uint d = tid; d < uint(D); d += 256) {
    float mix1 = 0.0f;
    float mix2 = 0.0f;
    for (int c = 0; c < C; ++c) {
        const uint64_t idx = row_stream_base + uint64_t(c) * uint64_t(D) + d;
        float x = WRITE ? float(new_streams[idx]) : float(streams[idx]);
        mix1 += r1[c] * x;
        if (READ2) mix2 += r2[c] * x;
    }
    float m1 = float(T(mix1));
    out1[row_base + d] = T(m1 * inv1 * float(norm_w1[d]));
    if (READ2) {
        float m2 = float(T(mix2));
        out2[row_base + d] = T(m2 * inv2 * float(norm_w2[d]));
    }
}
