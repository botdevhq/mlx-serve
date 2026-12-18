// NemoChonk BG4v3 fused [optional clamped_relu2(round_mid=1)] + sign + RHT-256/1024 + per-row INT8
// quantization with zero-padded tail rows for NAX INT8xINT8->INT32 GEMM.
// Universal M1-M5+ Metal kernel (TG = 128, 16 B TG mem for ROT=256, 4112 B TG mem for ROT=1024).

threadgroup float tg_max[4];
threadgroup float tg_tmp[ROT == 1024 ? 1024 : 1];

const uint p = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint m_live = uint(meta[0]);

if (p >= m_live) {
    device uint2* dst = (device uint2*)(xq + size_t(p) * uint(K));
    for (uint i = tid; i < (uint(K) >> 3u); i += 128u) dst[i] = uint2(0u);
    if (tid == 0u) ascale[p] = 0.0f;
    return;
}

const uint sr = (USE_SRC != 0) ? src_rows[p] : p;
const size_t in_row = size_t(sr) * uint(K);
const float clamp_scale = params[0];
const float inv_clamp = params[1];

if (ROT == 256) {
    constexpr uint NB = uint(K) >> 8u;
    constexpr uint NT = (NB + 3u) >> 2u;
    float buf[NT][8];
    float lmax = 0.0f;

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const uint b = sg + t * 4u;
        if (b < NB) {
            const uint k0 = (b << 8u) + (lane << 3u);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float val = float(x[in_row + k0 + j]);
                if (ACT != 0) {
                    const float z = val * inv_clamp;
                    const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
                    const float c = float(T(clamp_scale * th));
                    const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
                    val = float(T(r * r));
                }
                buf[t][j] = val * signs[k0 + j];
            }
            #pragma clang loop unroll(full)
            for (uint h = 1u; h < 8u; h <<= 1u) {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    if ((i & h) == 0u) {
                        const float a = buf[t][i];
                        const float bb = buf[t][i + h];
                        buf[t][i] = a + bb;
                        buf[t][i + h] = a - bb;
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint h = 1u; h < 32u; h <<= 1u) {
                const float sgn = (lane & h) ? -1.0f : 1.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    buf[t][i] = fma(sgn, buf[t][i], simd_shuffle_xor(buf[t][i], h));
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) lmax = max(lmax, abs(buf[t][j]));
        }
    }

    const float smax = simd_max(lmax);
    if (lane == 0u) tg_max[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
    const float inv_s = 1.0f / s;
    if (tid == 0u) ascale[p] = s * (1.0f / 16.0f);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const uint b = sg + t * 4u;
        if (b < NB) {
            const uint k0 = (b << 8u) + (lane << 3u);
            const char4 c0 = char4(
                int8_t(clamp(rint(buf[t][0] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][1] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][2] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][3] * inv_s), -127.0f, 127.0f)));
            const char4 c1 = char4(
                int8_t(clamp(rint(buf[t][4] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][5] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][6] * inv_s), -127.0f, 127.0f)),
                int8_t(clamp(rint(buf[t][7] * inv_s), -127.0f, 127.0f)));
            *(device uint2*)(xq + size_t(p) * uint(K) + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
        }
    }
} else {
    // ROT == 1024
    constexpr uint NB = uint(K) >> 10u;
    float buf[NB > 0u ? NB : 1u][8];
    float lmax = 0.0f;
    const uint quad = tid >> 5u;

    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const uint col = b << 10u;
        float v[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = col + 8u * tid + j;
            float val = float(x[in_row + i]);
            if (ACT != 0) {
                const float z = val * inv_clamp;
                const float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
                const float c = float(T(clamp_scale * th));
                const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
                val = float(T(r * r));
            }
            v[j] = val * signs[i];
        }
        #pragma clang loop unroll(full)
        for (uint h = 1u; h < 8u; h <<= 1u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                if ((i & h) == 0u) {
                    const float a = v[i];
                    const float bb = v[i + h];
                    v[i] = a + bb;
                    v[i + h] = a - bb;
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
        for (uint j = 0u; j < 8u; ++j) tg_tmp[8u * tid + j] = v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = 8u * (tid & 31u) + j;
            const float a = tg_tmp[i] + ((quad & 1u) ? -tg_tmp[i + 256u] : tg_tmp[i + 256u]);
            const float bb = tg_tmp[i + 512u] + ((quad & 1u) ? -tg_tmp[i + 768u] : tg_tmp[i + 768u]);
            const float r = a + ((quad & 2u) ? -bb : bb);
            buf[b][j] = r;
            lmax = max(lmax, abs(r));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float smax = simd_max(lmax);
    if (lane == 0u) tg_max[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
    const float inv_s = 1.0f / s;
    if (tid == 0u) ascale[p] = s * (1.0f / 32.0f);

    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const uint k0 = (b << 10u) + 8u * tid;
        const char4 c0 = char4(
            int8_t(clamp(rint(buf[b][0] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][1] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][2] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][3] * inv_s), -127.0f, 127.0f)));
        const char4 c1 = char4(
            int8_t(clamp(rint(buf[b][4] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][5] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][6] * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(buf[b][7] * inv_s), -127.0f, 127.0f)));
        *(device uint2*)(xq + size_t(p) * uint(K) + k0) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    }
}
