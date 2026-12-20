// NemoChonk BG4v3 fused [optional clamped_relu2(round_mid=1)] + sign + RHT-256/1024 + per-row dynamic
// power-of-2 FP16 scaling with optional zero-padded tail rows for double-buffered simd_qmm.
// TG = (NSG * 32, 1, 1) with NSG in {4, 8}. Max TG mem: 32 B for ROT=256, 4128 B for ROT=1024. Zero NAX / zero if-constexpr.

threadgroup float tg_max[NSG];
threadgroup float tg_tmp[ROT == 1024 ? 1024 : 1];

const uint p = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint m_live = meta[0];
constexpr uint TG = uint(NSG) * 32u;

if (p >= m_live) {
    device uint4* dst = (device uint4*)(xh + size_t(p) * uint(K));
    for (uint i = tid; i < (uint(K) >> 3u); i += TG) dst[i] = uint4(0u);
    if (tid == 0u) ascale[p] = 0.0f;
    return;
}

const size_t row_off = size_t(p) * uint(K);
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
        *(device uint4*)(xh + size_t(p) * uint(K) + b * 256u + lane * 8u) = uint4(0u);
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
            const float4 x0 = float4(float(x[row_off + k0]), float(x[row_off + k0 + 1u]), float(x[row_off + k0 + 2u]), float(x[row_off + k0 + 3u]));
            const float4 x1 = float4(float(x[row_off + k0 + 4u]), float(x[row_off + k0 + 5u]), float(x[row_off + k0 + 6u]), float(x[row_off + k0 + 7u]));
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
    const float scaled_max = max(rmax * (1.0f / 16.0f), 1.0e-30f);
    const int raw_exp = int((as_type<uint>(scaled_max) >> 23u) & 0xFFu) - 127;
    const int s_exp = max(raw_exp - 8, -118);
    const float s = as_type<float>(uint(s_exp + 127) << 23u);
    const float inv_s = as_type<float>(uint(127 - s_exp) << 23u);
    if (tid == 0u) ascale[p] = s;

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const uint b = sg + t * uint(NSG);
        if (b < live_blocks) {
            const uint k0 = (b << 8u) + (lane << 3u);
            const half4 h0 = half4(
                half(float(T(buf[t][0] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][1] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][2] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][3] * (1.0f / 16.0f))) * inv_s));
            const half4 h1 = half4(
                half(float(T(buf[t][4] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][5] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][6] * (1.0f / 16.0f))) * inv_s),
                half(float(T(buf[t][7] * (1.0f / 16.0f))) * inv_s));
            *(device half4*)(xh + row_off + k0) = h0;
            *(device half4*)(xh + row_off + k0 + 4u) = h1;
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
        const float4 x0 = float4(float(x[row_off + k0]), float(x[row_off + k0 + 1u]), float(x[row_off + k0 + 2u]), float(x[row_off + k0 + 3u]));
        const float4 x1 = float4(float(x[row_off + k0 + 4u]), float(x[row_off + k0 + 5u]), float(x[row_off + k0 + 6u]), float(x[row_off + k0 + 7u]));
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
    const float scaled_max = max(rmax * (1.0f / 32.0f), 1.0e-30f);
    const int raw_exp = int((as_type<uint>(scaled_max) >> 23u) & 0xFFu) - 127;
    const int s_exp = max(raw_exp - 8, -118);
    const float s = as_type<float>(uint(s_exp + 127) << 23u);
    const float inv_s = as_type<float>(uint(127 - s_exp) << 23u);
    if (tid == 0u) ascale[p] = s;

    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const uint k0 = (b << 10u) + 8u * tid;
        const half4 h0 = half4(
            half(float(T(buf[b][0] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][1] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][2] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][3] * (1.0f / 32.0f))) * inv_s));
        const half4 h1 = half4(
            half(float(T(buf[b][4] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][5] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][6] * (1.0f / 32.0f))) * inv_s),
            half(float(T(buf[b][7] * (1.0f / 32.0f))) * inv_s));
        *(device half4*)(xh + row_off + k0) = h0;
        *(device half4*)(xh + row_off + k0 + 4u) = h1;
    }
}
