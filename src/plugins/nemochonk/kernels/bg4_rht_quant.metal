// NemoChonk BG4v3 fused [optional clamped_relu2(round_mid=1)] + sign + RHT-256/1024 + per-row INT8
// quantization with zero-padded tail rows for NAX INT8xINT8->INT32 GEMM.
// Universal M1-M5+ Metal kernel (TG = NSG * 32 with NSG in {4, 8}; max TG mem 32 B for ROT=256, 4128 B for ROT=1024).

threadgroup float tg_max[NSG];
threadgroup float tg_tmp[ROT == 1024 ? 1024 : 1];

const uint p = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint m_live = uint(meta[0]);
constexpr uint TG = uint(NSG) * 32u;

if (p >= m_live) {
    device uint2* dst = (device uint2*)(xq + size_t(p) * uint(K));
    for (uint i = tid; i < (uint(K) >> 3u); i += TG) dst[i] = uint2(0u);
    if (tid == 0u) ascale[p] = 0.0f;
    return;
}

const uint sr = (USE_SRC != 0) ? src_rows[p] : p;
const size_t in_row = size_t(sr) * uint(K);
const float clamp_scale = params[0];
const float inv_clamp = params[1];

if (ROT == 256) {
    constexpr uint NB = uint(K) >> 8u;
    constexpr uint NT = (NB + uint(NSG) - 1u) / uint(NSG);
    float buf[NT][8];
#ifdef NC_BG4_RAGGED
    // Inactive M lanes of the preceding tile can fetch this row at a larger K.
    const uint live_blocks = widths[p] >> 8u;
    for (uint b = live_blocks + sg; b < NB; b += uint(NSG)) {
        *(device uint2*)(xq + size_t(p) * uint(K) + b * 256u + lane * 8u) = uint2(0u);
    }
#else
    constexpr uint live_blocks = NB;
#endif
    float lmax = 0.0f;

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const uint b = sg + t * uint(NSG);
        if (b < live_blocks) {
            const uint k0 = (b << 8u) + (lane << 3u);
            const float4 x0 = float4(float(x[in_row + k0]), float(x[in_row + k0 + 1u]), float(x[in_row + k0 + 2u]), float(x[in_row + k0 + 3u]));
            const float4 x1 = float4(float(x[in_row + k0 + 4u]), float(x[in_row + k0 + 5u]), float(x[in_row + k0 + 6u]), float(x[in_row + k0 + 7u]));
            const float4 s0 = float4(signs[k0], signs[k0 + 1u], signs[k0 + 2u], signs[k0 + 3u]);
            const float4 s1 = float4(signs[k0 + 4u], signs[k0 + 5u], signs[k0 + 6u], signs[k0 + 7u]);
            float raw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
            float sgv[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float val = raw[j];
                if (ACT != 0) {
                    if (val <= 0.0f) {
                        val = 0.0f;
                    } else {
                        const float z = val * inv_clamp;
                        const float th = (z > 20.0f) ? 1.0f : metal::precise::tanh(z);
                        const float c = float(T(clamp_scale * th));
                        const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
                        val = float(T(r * r));
                    }
                }
                buf[t][j] = val * sgv[j];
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
    float rmax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < uint(NSG); ++i) rmax = max(rmax, tg_max[i]);
    const float s = max(rmax * (1.0f / 127.0f), 1.0e-20f);
    const float inv_s = 1.0f / s;
    if (tid == 0u) ascale[p] = s * (1.0f / 16.0f);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const uint b = sg + t * uint(NSG);
        if (b < live_blocks) {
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
    // ROT == 1024 (launched with NSG == 4, TG == 128)
    constexpr uint NB = uint(K) >> 10u;
    float buf[NB > 0u ? NB : 1u][8];
    float lmax = 0.0f;
    const uint quad = tid >> 5u;

    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const uint col = b << 10u;
        const uint k0 = col + 8u * tid;
        const float4 x0 = float4(float(x[in_row + k0]), float(x[in_row + k0 + 1u]), float(x[in_row + k0 + 2u]), float(x[in_row + k0 + 3u]));
        const float4 x1 = float4(float(x[in_row + k0 + 4u]), float(x[in_row + k0 + 5u]), float(x[in_row + k0 + 6u]), float(x[in_row + k0 + 7u]));
        const float4 s0 = float4(signs[k0], signs[k0 + 1u], signs[k0 + 2u], signs[k0 + 3u]);
        const float4 s1 = float4(signs[k0 + 4u], signs[k0 + 5u], signs[k0 + 6u], signs[k0 + 7u]);
        float raw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
        float sgv[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
        float v[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float val = raw[j];
            if (ACT != 0) {
                if (val <= 0.0f) {
                    val = 0.0f;
                } else {
                    const float z = val * inv_clamp;
                    const float th = (z > 20.0f) ? 1.0f : metal::precise::tanh(z);
                    const float c = float(T(clamp_scale * th));
                    const float r = (c > 0.0f || isnan(c)) ? c : 0.0f;
                    val = float(T(r * r));
                }
            }
            v[j] = val * sgv[j];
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
    float rmax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < uint(NSG); ++i) rmax = max(rmax, tg_max[i]);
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
