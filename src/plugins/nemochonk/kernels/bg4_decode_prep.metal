// NemoChonk BG4v3 fused GPU-side zero-sync expert grouping + signed RHT-256/1024 on latent[R, K].
// Grid: (128, R + 1, 1), Threadgroup: (128, 1, 1). TG mem <= 5640 B (ROT=1024) or 1544 B (ROT=256).
// TG y=0 builds compacted expert groups [pairs * (BM + 2)] with live=0 on trailing slots.
// TG y=1..R runs RHT on latent[y - 1] in parallel with zero CPU-GPU sync. Universal M1-M5+ safe.

threadgroup int tg_slot[384];
threadgroup atomic_uint tg_cnt;
threadgroup float tg_rht[ROT == 1024 ? 1024 : 1];

const uint gy = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

if (gy == 0u) {
    const uint pairs = uint(inds_shape[0]);
    const uint stride = uint(BM + 2);
    if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    for (uint p = tid; p < pairs; p += 128u) {
        const uint eid = inds[p];
        tg_slot[p] = (eid < uint(E)) ? bg4_map[eid] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < pairs; p += 128u) {
        const int s = tg_slot[p];
        uint rank = 0u;
        for (uint i = 0u; i < p; ++i) {
            rank += uint(tg_slot[i] == s);
        }
        if ((rank % uint(BM)) == 0u) {
            const uint out_g = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
            device uint* dst = groups + out_g * stride;
            dst[0] = uint(s);
            uint live = 0u;
            for (uint i = p; i < pairs && live < uint(BM); ++i) {
                if (tg_slot[i] == s) dst[2u + live++] = i;
            }
            dst[1] = live;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_g = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
    for (uint g = total_g + tid; g < pairs; g += 128u) {
        groups[g * stride + 1u] = 0u;
    }
    return;
}

const uint r = gy - 1u;
const size_t row_off = size_t(r) * uint(K);

if (ROT == 256) {
    constexpr uint NB = uint(K) >> 8u;
    for (uint b = sg; b < NB; b += 4u) {
        const uint col = b << 8u;
        const uint k0 = col + (lane << 3u);
        const float4 x0 = float4(*(const device vec<T, 4>*)(x + row_off + k0));
        const float4 x1 = float4(*(const device vec<T, 4>*)(x + row_off + k0 + 4u));
        const float4 s0 = *(const device float4*)(signs + k0);
        const float4 s1 = *(const device float4*)(signs + k0 + 4u);
        float v[8] = {
            x0.x * s0.x, x0.y * s0.y, x0.z * s0.z, x0.w * s0.w,
            x1.x * s1.x, x1.y * s1.y, x1.z * s1.z, x1.w * s1.w
        };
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
        *(device vec<T, 4>*)(x_rot + row_off + k0) = vec<T, 4>(
            T(v[0] * (1.0f / 16.0f)), T(v[1] * (1.0f / 16.0f)),
            T(v[2] * (1.0f / 16.0f)), T(v[3] * (1.0f / 16.0f)));
        *(device vec<T, 4>*)(x_rot + row_off + k0 + 4u) = vec<T, 4>(
            T(v[4] * (1.0f / 16.0f)), T(v[5] * (1.0f / 16.0f)),
            T(v[6] * (1.0f / 16.0f)), T(v[7] * (1.0f / 16.0f)));
    }
} else {
    // ROT == 1024
    constexpr uint NB = uint(K) >> 10u;
    for (uint b = 0u; b < NB; ++b) {
        const uint col = b << 10u;
        const uint k0 = col + (tid << 3u);
        const float4 x0 = float4(*(const device vec<T, 4>*)(x + row_off + k0));
        const float4 x1 = float4(*(const device vec<T, 4>*)(x + row_off + k0 + 4u));
        const float4 s0 = *(const device float4*)(signs + k0);
        const float4 s1 = *(const device float4*)(signs + k0 + 4u);
        float v[8] = {
            x0.x * s0.x, x0.y * s0.y, x0.z * s0.z, x0.w * s0.w,
            x1.x * s1.x, x1.y * s1.y, x1.z * s1.z, x1.w * s1.w
        };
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
        for (uint i = 0u; i < 8u; ++i) tg_rht[(tid << 3u) + i] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const float a = tg_rht[i] + tg_rht[i + 256u];
            const float bb = tg_rht[i] - tg_rht[i + 256u];
            const float c = tg_rht[i + 512u] + tg_rht[i + 768u];
            const float d = tg_rht[i + 512u] - tg_rht[i + 768u];
            x_rot[row_off + col + i]        = T((a + c) * (1.0f / 32.0f));
            x_rot[row_off + col + i + 256u] = T((bb + d) * (1.0f / 32.0f));
            x_rot[row_off + col + i + 512u] = T((a - c) * (1.0f / 32.0f));
            x_rot[row_off + col + i + 768u] = T((bb - d) * (1.0f / 32.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
