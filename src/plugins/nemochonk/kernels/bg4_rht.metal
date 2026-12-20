// NemoChonk BG4v3 signed Walsh-Hadamard transform (RHT-64/128/256/1024) with optional fused
// clamped squared ReLU activation (round_mid=1) for routed MoE experts.
// Universal M1-M5+ Metal kernel (TG=32 for ROT<=256 with 4 B TG mem; TG=128 for ROT=1024 with 4 KB TG mem).

threadgroup float tg_rht[ROT == 1024 ? 1024 : 1];

const uint row = threadgroup_position_in_grid.y;
const uint blk = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint col = blk * uint(ROT);
#ifdef NC_BG4_RAGGED
if (col >= widths[row]) return;
#endif
const size_t base = size_t(row) * uint(K) + col;
const float clamp_scale = params[0];
const float inv_clamp = params[1];

if (ROT == 256) {
    float v[8];
    const uint off = lane * 8u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        float val = float(x[base + off + i]);
        if (ACT != 0) {
            const float z = val * inv_clamp;
            const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
            const float c = float(T(clamp_scale * th));
            const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
            val = float(T(r * r));
        }
        v[i] = val * signs[col + off + i];
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 8u; h <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            if ((i & h) == 0u) {
                const float a = v[i];
                const float b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const float sgn = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = fma(sgn, v[i], simd_shuffle_xor(v[i], h));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        y[base + off + i] = T(v[i] * (1.0f / 16.0f));
    }
} else if (ROT == 1024) {
    float v[8];
    const uint off = tid * 8u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        float val = float(x[base + off + i]);
        if (ACT != 0) {
            const float z = val * inv_clamp;
            const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
            const float c = float(T(clamp_scale * th));
            const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
            val = float(T(r * r));
        }
        v[i] = val * signs[col + off + i];
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 8u; h <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            if ((i & h) == 0u) {
                const float a = v[i];
                const float b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const float sgn = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = fma(sgn, v[i], simd_shuffle_xor(v[i], h));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        tg_rht[off + i] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256u; i += 128u) {
        const float a = tg_rht[i] + tg_rht[i + 256u];
        const float b = tg_rht[i] - tg_rht[i + 256u];
        const float c = tg_rht[i + 512u] + tg_rht[i + 768u];
        const float d = tg_rht[i + 512u] - tg_rht[i + 768u];
        y[base + i]        = T((a + c) * (1.0f / 32.0f));
        y[base + i + 256u] = T((b + d) * (1.0f / 32.0f));
        y[base + i + 512u] = T((a - c) * (1.0f / 32.0f));
        y[base + i + 768u] = T((b - d) * (1.0f / 32.0f));
    }
} else if (ROT == 128) {
    float v[4];
    const uint off = lane * 4u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        float val = float(x[base + off + i]);
        if (ACT != 0) {
            const float z = val * inv_clamp;
            const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
            const float c = float(T(clamp_scale * th));
            const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
            val = float(T(r * r));
        }
        v[i] = val * signs[col + off + i];
    }
    {
        const float a0 = v[0] + v[1], b0 = v[0] - v[1];
        const float a1 = v[2] + v[3], b1 = v[2] - v[3];
        v[0] = a0 + a1; v[2] = a0 - a1;
        v[1] = b0 + b1; v[3] = b0 - b1;
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const float sgn = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = fma(sgn, v[i], simd_shuffle_xor(v[i], h));
        }
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        y[base + off + i] = T(v[i] * inv_sqrt128);
    }
} else {
    // ROT == 64: 2 elements per lane
    float v0 = float(x[base + lane * 2u]);
    float v1 = float(x[base + lane * 2u + 1u]);
    if (ACT != 0) {
        float z0 = v0 * inv_clamp;
        float th0 = (z0 > 20.0f) ? 1.0f : ((z0 < -20.0f) ? -1.0f : metal::precise::tanh(z0));
        float c0 = float(T(clamp_scale * th0));
        float r0 = (c0 > 0.0f || isnan(c0)) ? c0 : 0.0f;
        v0 = float(T(r0 * r0));

        float z1 = v1 * inv_clamp;
        float th1 = (z1 > 20.0f) ? 1.0f : ((z1 < -20.0f) ? -1.0f : metal::precise::tanh(z1));
        float c1 = float(T(clamp_scale * th1));
        float r1 = (c1 > 0.0f || isnan(c1)) ? c1 : 0.0f;
        v1 = float(T(r1 * r1));
    }
    v0 *= signs[col + lane * 2u];
    v1 *= signs[col + lane * 2u + 1u];
    {
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
    #pragma clang loop unroll(full)
    for (uint h = 1u; h < 32u; h <<= 1u) {
        const float sgn = (lane & h) ? -1.0f : 1.0f;
        v0 = fma(sgn, v0, simd_shuffle_xor(v0, h));
        v1 = fma(sgn, v1, simd_shuffle_xor(v1, h));
    }
    y[base + lane * 2u]      = T(v0 * (1.0f / 8.0f));
    y[base + lane * 2u + 1u] = T(v1 * (1.0f / 8.0f));
}
