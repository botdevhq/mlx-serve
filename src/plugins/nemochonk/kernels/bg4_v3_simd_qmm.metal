// NemoChonk BG4v3 universal M1-M5+ simdgroup_half8x8 -> simdgroup_float8x8 tiled prefill GEMM.
// Zero <metal_tensor> / zero NAX / zero if-constexpr; TG = (128, 1, 1), TG mem <= 18 KiB.
// Uses 72-half (144 B) padded TG row stride to eliminate 8-way bank conflicts on transposed loads.
// BM=32 USE_SRC=0 uses 9.0 KiB single-buffered tg_w0 for 3 TGs/core occupancy on 32 KiB TG SRAM;
// BM=32 USE_SRC!=0 uses 13.5 KiB (2 TGs/core); BM=64 USE_SRC=0 double-buffers tg_w[2] (18 KiB).

constexpr uint TG_STRIDE = 72u; // 72 halves = 144 bytes (16-byte aligned, +4 banks/row -> conflict-free)
threadgroup float4 tg_buf_v4[(BM == 64) ? 1152 : ((USE_SRC == 0) ? 576 : 864)];

const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint ti = threadgroup_position_in_grid.y * 3u;
const uint expert = tiles[ti];
const uint ms = tiles[ti + 1u];
const uint tile_live = tiles[ti + 2u];
const uint ns_tg = threadgroup_position_in_grid.x * 64u;
if (ns_tg >= uint(N) || tile_live == 0u) return;

if (expert >= nbank[0]) {
    if (tid < 64u) {
        const uint col = ns_tg + tid;
        if (col < uint(N)) {
            for (uint r = 0u; r < tile_live; ++r) {
                y[size_t(ms + r) * uint(N) + col] = T(0);
            }
        }
    }
    return;
}

threadgroup float* tg_buf = (threadgroup float*)tg_buf_v4;
threadgroup half* tg_w0 = (threadgroup half*)tg_buf_v4; // [64][72] (9216 B = 576 float4)
threadgroup half* tg_s1 = (threadgroup half*)(tg_buf_v4 + ((USE_SRC == 0 && BM == 32) ? 0 : 576));

const auto le = NC_BG4_EXPERT(expert, uint(SLOT_BASE) + expert, UP != 0);
#ifdef NC_BG4_RAGGED
if (le.up && uint(ns_tg) >= le.width) return;
#endif
const nc_bg4_matrix mat = nc_bg4_matrix_for<RATE, uint(K), uint(N)>(le);
const uint RW = nc_bg4_rw_words<RATE>(mat.k);
const uint K_SUBS = mat.k >> 6u;
constexpr bool USE_FAST32 = NC_BG4_FAST6 || nc_bg4_ksc<RATE>() == 4u;

const size_t first = mat.scales;
const device uint* base_s = stream + mat.words;

// Constant-phase decode: 2 threads/row (1 row/thread, 32 contiguous weights, compile-time phase).
const uint fd_row = tid >> 1u;
const uint fd_hi = tid & 1u;
const device uint* fd_rp = base_s + size_t(min(ns_tg + fd_row, uint(N) - 1u)) * RW;
uint fd_prev = 0u;
threadgroup half4* fd_wdst_a = ((threadgroup half4*)(tg_w0 + fd_row * TG_STRIDE)) + (fd_hi * 8u);
threadgroup half4* fd_wdst_b = ((threadgroup half4*)(tg_s1 + fd_row * TG_STRIDE)) + (fd_hi * 8u);

// General decode: 4 threads/row (2 rows/thread, 16 weights/row).
const uint kq_u = tid & 3u;
const uint r_base = tid >> 2u;
const uint c0_u = NC_BG4_C0[kq_u];
const uint c1_u = NC_BG4_C1[kq_u];
const device uint* rp0 = base_s + size_t(min(ns_tg + r_base, uint(N) - 1u)) * RW;
const device uint* rp1 = base_s + size_t(min(ns_tg + r_base + 32u, uint(N) - 1u)) * RW;
uint prev0 = 0u, prev1 = 0u;

const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;

if (USE_SRC == 0) {
    threadgroup half4* wdst0_a = ((threadgroup half4*)(tg_w0 + r_base * TG_STRIDE)) + kq_u;
    threadgroup half4* wdst1_a = ((threadgroup half4*)(tg_w0 + (r_base + 32u) * TG_STRIDE)) + kq_u;
    threadgroup half4* wdst0_b = ((threadgroup half4*)(tg_s1 + r_base * TG_STRIDE)) + kq_u;
    threadgroup half4* wdst1_b = ((threadgroup half4*)(tg_s1 + (r_base + 32u) * TG_STRIDE)) + kq_u;

    if (BM == 64) {
        if (USE_FAST32) {
            nc_bg4_decode_half32_sub<RATE, uint(K)>(fd_rp, fd_prev, 0u, fd_hi, fd_wdst_a, mat.k);
        } else {
            nc_bg4_decode_half64_sub<RATE, uint(K)>(rp0, prev0, 0u, kq_u, c0_u, c1_u, wdst0_a, mat.k);
            nc_bg4_decode_half64_sub<RATE, uint(K)>(rp1, prev1, 0u, kq_u, c0_u, c1_u, wdst1_a, mat.k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_act = (sg_m * 32u < tile_live);
        const bool sg_hi_m = (sg_m * 32u + 16u < tile_live);
        const device half* xa_base = xh + size_t(ms + sg_m * 32u) * uint(K);
        metal::simdgroup_float8x8 acc[4][4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi)
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni] = metal::simdgroup_float8x8(0.0f);

        for (uint s = 0u; s < K_SUBS; ++s) {
            const uint cur = s & 1u;
            threadgroup half* cur_w = (cur == 0u) ? tg_w0 : tg_s1;
            if (s + 1u < K_SUBS) {
                if (USE_FAST32) {
                    nc_bg4_decode_half32_sub<RATE, uint(K)>(fd_rp, fd_prev, s + 1u, fd_hi, (cur == 0u) ? fd_wdst_b : fd_wdst_a, mat.k);
                } else {
                    threadgroup half4* nw0 = (cur == 0u) ? wdst0_b : wdst0_a;
                    threadgroup half4* nw1 = (cur == 0u) ? wdst1_b : wdst1_a;
                    nc_bg4_decode_half64_sub<RATE, uint(K)>(rp0, prev0, s + 1u, kq_u, c0_u, c1_u, nw0, mat.k);
                    nc_bg4_decode_half64_sub<RATE, uint(K)>(rp1, prev1, s + 1u, kq_u, c0_u, c1_u, nw1, mat.k);
                }
            }
            if (sg_act) {
                const uint k_base = s * 64u;
                #pragma clang loop unroll_count(2)
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    metal::simdgroup_half8x8 af[4];
                    metal::simdgroup_half8x8 bf[4];
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_load(bf[ni], cur_w + (sg_n * 32u + ni * 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                    metal::simdgroup_load(af[0], xa_base + 0u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                    metal::simdgroup_load(af[1], xa_base + 8u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        metal::simdgroup_multiply_accumulate(acc[0][ni], af[0], bf[ni], acc[0][ni]);
                        metal::simdgroup_multiply_accumulate(acc[1][ni], af[1], bf[ni], acc[1][ni]);
                    }
                    if (sg_hi_m) {
                        metal::simdgroup_load(af[2], xa_base + 16u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                        metal::simdgroup_load(af[3], xa_base + 24u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                        #pragma clang loop unroll(full)
                        for (uint ni = 0u; ni < 4u; ++ni) {
                            metal::simdgroup_multiply_accumulate(acc[2][ni], af[2], bf[ni], acc[2][ni]);
                            metal::simdgroup_multiply_accumulate(acc[3][ni], af[3], bf[ni], acc[3][ni]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma clang loop unroll(full)
                for (uint ni = 0u; ni < 4u; ++ni)
                    metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 32u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
            if (sg_hi_m) {
                #pragma clang loop unroll(full)
                for (uint mi = 2u; mi < 4u; ++mi)
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 32u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
            }
        }
    } else {
        // BM == 32, USE_SRC == 0: 9.0 KiB single-buffered tg_w0 for 3 TGs/core occupancy.
        const bool sg_act = (sg_m * 16u < tile_live);
        const device half* xa_base = xh + size_t(ms + sg_m * 16u) * uint(K);
        metal::simdgroup_float8x8 acc[2][4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 2; ++mi)
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni] = metal::simdgroup_float8x8(0.0f);

        for (uint s = 0u; s < K_SUBS; ++s) {
            if (USE_FAST32) {
                nc_bg4_decode_half32_sub<RATE, uint(K)>(fd_rp, fd_prev, s, fd_hi, fd_wdst_a, mat.k);
            } else {
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp0, prev0, s, kq_u, c0_u, c1_u, wdst0_a, mat.k);
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp1, prev1, s, kq_u, c0_u, c1_u, wdst1_a, mat.k);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_act) {
                const uint k_base = s * 64u;
                #pragma clang loop unroll_count(2)
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    metal::simdgroup_half8x8 af[2];
                    metal::simdgroup_half8x8 bf[4];
                    metal::simdgroup_load(af[0], xa_base + 0u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                    metal::simdgroup_load(af[1], xa_base + 8u * uint(K) + k_base + kk, ulong(K), ulong2(0, 0), false);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_load(bf[ni], tg_w0 + (sg_n * 32u + ni * 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        metal::simdgroup_multiply_accumulate(acc[0][ni], af[0], bf[ni], acc[0][ni]);
                        metal::simdgroup_multiply_accumulate(acc[1][ni], af[1], bf[ni], acc[1][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma clang loop unroll(full)
                for (uint ni = 0u; ni < 4u; ++ni)
                    metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 16u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
        }
    }
} else {
    // USE_SRC != 0 (w1): gather xh[src_rows[ms + ra]] into tg_a without extra global gather buffer.
    threadgroup half* tg_a = tg_s1;
    threadgroup half4* wdst0 = ((threadgroup half4*)(tg_w0 + r_base * TG_STRIDE)) + kq_u;
    threadgroup half4* wdst1 = ((threadgroup half4*)(tg_w0 + (r_base + 32u) * TG_STRIDE)) + kq_u;

    const uint ra = (BM == 64) ? (tid >> 1u) : (tid >> 2u);
    const uint ca = (BM == 64) ? ((tid & 1u) * 32u) : ((tid & 3u) * 16u);
    const bool ra_valid = (ra < tile_live);
    const uint sr_a = ra_valid ? src_rows[ms + ra] : 0u;
    const device half* x_row_base = xh + size_t(sr_a) * uint(K) + ca;
    threadgroup uint4* adst = (threadgroup uint4*)(tg_a + ra * TG_STRIDE + ca);

    if (BM == 64) {
        const bool sg_act = (sg_m * 32u < tile_live);
        const bool sg_hi_m = (sg_m * 32u + 16u < tile_live);
        metal::simdgroup_float8x8 acc[4][4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 4; ++mi)
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni] = metal::simdgroup_float8x8(0.0f);

        for (uint s = 0u; s < K_SUBS; ++s) {
            if (USE_FAST32) {
                nc_bg4_decode_half32_sub<RATE, uint(K)>(fd_rp, fd_prev, s, fd_hi, fd_wdst_a, mat.k);
            } else {
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp0, prev0, s, kq_u, c0_u, c1_u, wdst0, mat.k);
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp1, prev1, s, kq_u, c0_u, c1_u, wdst1, mat.k);
            }
            if (ra_valid) {
                const device uint4* xsrc = (const device uint4*)(x_row_base + s * 64u);
                adst[0] = xsrc[0]; adst[1] = xsrc[1]; adst[2] = xsrc[2]; adst[3] = xsrc[3];
            } else {
                adst[0] = uint4(0u); adst[1] = uint4(0u); adst[2] = uint4(0u); adst[3] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_act) {
                #pragma clang loop unroll_count(2)
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    metal::simdgroup_half8x8 af[4];
                    metal::simdgroup_half8x8 bf[4];
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_load(bf[ni], tg_w0 + (sg_n * 32u + ni * 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                    metal::simdgroup_load(af[0], tg_a + (sg_m * 32u + 0u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                    metal::simdgroup_load(af[1], tg_a + (sg_m * 32u + 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        metal::simdgroup_multiply_accumulate(acc[0][ni], af[0], bf[ni], acc[0][ni]);
                        metal::simdgroup_multiply_accumulate(acc[1][ni], af[1], bf[ni], acc[1][ni]);
                    }
                    if (sg_hi_m) {
                        metal::simdgroup_load(af[2], tg_a + (sg_m * 32u + 16u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                        metal::simdgroup_load(af[3], tg_a + (sg_m * 32u + 24u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                        #pragma clang loop unroll(full)
                        for (uint ni = 0u; ni < 4u; ++ni) {
                            metal::simdgroup_multiply_accumulate(acc[2][ni], af[2], bf[ni], acc[2][ni]);
                            metal::simdgroup_multiply_accumulate(acc[3][ni], af[3], bf[ni], acc[3][ni]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma clang loop unroll(full)
                for (uint ni = 0u; ni < 4u; ++ni)
                    metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 32u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
            if (sg_hi_m) {
                #pragma clang loop unroll(full)
                for (uint mi = 2u; mi < 4u; ++mi)
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 32u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
            }
        }
    } else {
        // BM == 32, USE_SRC != 0: 13.5 KiB (2 TGs/core).
        const bool sg_act = (sg_m * 16u < tile_live);
        metal::simdgroup_float8x8 acc[2][4];
        #pragma clang loop unroll(full)
        for (int mi = 0; mi < 2; ++mi)
            #pragma clang loop unroll(full)
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni] = metal::simdgroup_float8x8(0.0f);

        for (uint s = 0u; s < K_SUBS; ++s) {
            if (USE_FAST32) {
                nc_bg4_decode_half32_sub<RATE, uint(K)>(fd_rp, fd_prev, s, fd_hi, fd_wdst_a, mat.k);
            } else {
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp0, prev0, s, kq_u, c0_u, c1_u, wdst0, mat.k);
                nc_bg4_decode_half64_sub<RATE, uint(K)>(rp1, prev1, s, kq_u, c0_u, c1_u, wdst1, mat.k);
            }
            if (ra_valid) {
                const device uint4* xsrc = (const device uint4*)(x_row_base + s * 64u);
                adst[0] = xsrc[0]; adst[1] = xsrc[1];
            } else {
                adst[0] = uint4(0u); adst[1] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_act) {
                #pragma clang loop unroll_count(2)
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    metal::simdgroup_half8x8 af[2];
                    metal::simdgroup_half8x8 bf[4];
                    metal::simdgroup_load(af[0], tg_a + (sg_m * 16u + 0u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                    metal::simdgroup_load(af[1], tg_a + (sg_m * 16u + 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), false);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni)
                        metal::simdgroup_load(bf[ni], tg_w0 + (sg_n * 32u + ni * 8u) * TG_STRIDE + kk, ulong(TG_STRIDE), ulong2(0, 0), true);
                    #pragma clang loop unroll(full)
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        metal::simdgroup_multiply_accumulate(acc[0][ni], af[0], bf[ni], acc[0][ni]);
                        metal::simdgroup_multiply_accumulate(acc[1][ni], af[1], bf[ni], acc[1][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < 2u; ++mi)
                #pragma clang loop unroll(full)
                for (uint ni = 0u; ni < 4u; ++ni)
                    metal::simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 16u + mi * 8u) * 64u + sg_n * 32u + ni * 8u, 64ul);
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

// Vectorized coalesced epilogue: 16 vec4 columns x 8 rows in parallel across 128 threads.
const uint c4 = (tid & 15u) * 4u;
const uint n0 = ns_tg + c4;
if (n0 < uint(N)) {
    float4 sv;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        sv[c] = float(srow[first + min(n0 + c, uint(N) - 1u)]) * nc_bg4_unit<RATE>();
    }
    const bool full_vec = (n0 + 4u <= uint(N));
    for (uint r = (tid >> 4u); r < tile_live; r += 8u) {
        const uint sr = (USE_SRC != 0) ? src_rows[ms + r] : (ms + r);
        const float av = ascale[sr];
        const float4 raw = *(const threadgroup float4*)(tg_buf + r * 64u + c4);
        const float4 scaled = (av * sv) * raw;
        if (full_vec) {
            *(device vec<T, 4>*)(y + size_t(ms + r) * uint(N) + n0) =
                vec<T, 4>(T(scaled.x), T(scaled.y), T(scaled.z), T(scaled.w));
        } else {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                if (n0 + c < uint(N)) y[size_t(ms + r) * uint(N) + n0 + c] = T(scaled[c]);
            }
        }
    }
}
