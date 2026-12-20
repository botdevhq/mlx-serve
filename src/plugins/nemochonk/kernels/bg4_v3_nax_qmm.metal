// NemoChonk BG4v3 M5/M6 NAX INT8xINT8->INT32 double-buffered GEMM (compiled lazily ONLY when naxAvailable()).
// Uses 32x32x128 mpp::tensor_ops::matmul2d with pure INT32 multiply_accumulate and 16 KB tg_w[2][64][128].
// PAIRED==0: 128T 64x64 tile; PAIRED==2: 64T 32x64 tile. K % 128 == 0.

threadgroup int8_t tg_w[2][64][128];

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint ti = threadgroup_position_in_grid.y * 3u;
const uint expert = tiles[ti];
const int ms = int(tiles[ti + 1u]);
const int tile_live = int(tiles[ti + 2u]);
constexpr int cols = N;
const int ns_tg = int(threadgroup_position_in_grid.x) * 64;
if (ns_tg >= cols) return;

if (expert >= nbank[0]) {
    if (tid < 64u) {
        const int col_idx = ns_tg + int(tid);
        if (col_idx < cols) {
            for (int r = 0; r < tile_live; ++r) y[size_t(ms + r) * uint(N) + uint(col_idx)] = T(0);
        }
    }
    return;
}

const auto le = NC_BG4_EXPERT(expert, uint(SLOT_BASE) + expert, UP != 0);
#ifdef NC_BG4_RAGGED
if (le.up && uint(ns_tg) >= le.width) return;
#endif
const nc_bg4_matrix mat = nc_bg4_matrix_for<RATE, uint(K), uint(N)>(le);
const uint RW = nc_bg4_rw_words<RATE>(mat.k);
const int Kg = int(mat.k / 128u);
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(K, xq_shape[0]));

const uint sg_m = sg >> 1u;
const uint sg_n = sg & 1u;
const int ns_sg = ns_tg + int(sg_n) * 32;
const int fm = int(((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
const uint kq_c = (lane & 1u) + 2u * ((lane >> 3) & 1u);
const int nb = ns_sg + int(kq_c) * 4;
const size_t first = mat.scales;
const device uint* base_s = stream + mat.words;
const uint kq_u = tid & 3u;
const uint r_base = tid >> 2u;
const uint c0_u = NC_BG4_C0[kq_u];
const uint c1_u = NC_BG4_C1[kq_u];
const int ms0 = ms + int(sg_m) * 32;
const bool act0 = (ms0 < ms + tile_live);
const int ms0_safe = act0 ? ms0 : ms;

tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B0(&tg_w[0][0][0], dextents<int, 2>(128, 64));
auto tB_init = B0.template slice<128, 32>(0, int(sg_n) * 32);
auto tA_init = A.template slice<128, 32>(0, ms0_safe);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA_init)>, metal::remove_addrspace_t<decltype(tB_init)>, int32_t>();
#pragma clang loop unroll(full)
for (int i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;

if constexpr (PAIRED == 0) {
    const size_t rc0 = size_t(min(ns_tg + int(r_base), cols - 1));
    const size_t rc1 = size_t(min(ns_tg + int(r_base + 32u), cols - 1));
    const device uint* rp0 = base_s + rc0 * RW;
    const device uint* rp1 = base_s + rc1 * RW;
    uint prev0 = 0u, prev1 = 0u;
    nc_bg4_decode_block_g<RATE, uint(K)>(rp0, prev0, 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base][0]) + kq_u, mat.k);
    nc_bg4_decode_block_g<RATE, uint(K)>(rp1, prev1, 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base + 32u][0]) + kq_u, mat.k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 1 < Kg) {
            nc_bg4_decode_block_g<RATE, uint(K)>(rp0, prev0, uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base][0]) + kq_u, mat.k);
            nc_bg4_decode_block_g<RATE, uint(K)>(rp1, prev1, uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base + 32u][0]) + kq_u, mat.k);
        }
        if (act0) {
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tA = A.template slice<128, 32>(g * 128, ms0);
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else {
    const device uint* rp[4] = {
        base_s + size_t(min(ns_tg + int(r_base + 0u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 16u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 32u), cols - 1)) * RW,
        base_s + size_t(min(ns_tg + int(r_base + 48u), cols - 1)) * RW,
    };
    uint prev[4] = { 0u, 0u, 0u, 0u };
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; ++u) {
        nc_bg4_decode_block_g<RATE, uint(K)>(rp[u], prev[u], 0u, kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[0][r_base + u * 16u][0]) + kq_u, mat.k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < Kg; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 1 < Kg) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 4u; ++u) {
                nc_bg4_decode_block_g<RATE, uint(K)>(rp[u], prev[u], uint(g + 1), kq_u, c0_u, c1_u, ((threadgroup uint32_t*)&tg_w[nxt][r_base + u * 16u][0]) + kq_u, mat.k);
            }
        }
        if (act0) {
            tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> B(&tg_w[cur][0][0], dextents<int, 2>(128, 64));
            auto tA = A.template slice<128, 32>(g * 128, ms0);
            auto tB = B.template slice<128, 32>(0, int(sg_n) * 32);
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

if (act0 && ns_sg < cols) {
    float4 sv0, sv1;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
        sv0[c] = float(srow[first + uint(min(nb + c, cols - 1))]) * nc_bg4_unit<RATE>();
        sv1[c] = float(srow[first + uint(min(nb + 16 + c, cols - 1))]) * nc_bg4_unit<RATE>();
    }
    const float av[4] = {
        ascale[size_t(ms0 + fm)],
        ascale[size_t(ms0 + fm + 8)],
        ascale[size_t(ms0 + fm + 16)],
        ascale[size_t(ms0 + fm + 24)],
    };
    const int live0 = tile_live - int(sg_m) * 32;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int i = k * 4;
        const int nh = (k >> 1) & 1;
        const int mh = (k & 1) + ((k >> 1) & 2);
        const int nn = nb + 16 * nh;
        const int mr = fm + 8 * mh;
        if (mr < live0) {
            const float4 r0 = (av[mh] * (nh ? sv1 : sv0)) * float4(cT[i], cT[i + 1], cT[i + 2], cT[i + 3]);
            if (nn + 4 <= cols) {
                *(device vec<T, 4>*)(y + size_t(ms0 + mr) * uint(N) + uint(nn)) = vec<T, 4>(T(r0.x), T(r0.y), T(r0.z), T(r0.w));
            } else {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    if (nn + c < cols) y[size_t(ms0 + mr) * uint(N) + uint(nn + c)] = T(r0[c]);
                }
            }
        }
    }
}
