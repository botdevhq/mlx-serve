// MLX fast Metal 4 INT8 NAX kernel body for FITQ plain8 + SPLIT_K!
// Inputs: x (bfloat[GROUPS*M, K]), u8_w (u8[GROUPS*N, K]), s_row (f16[GROUPS*N])
// Output: out (OUT_T[SPLIT_K, M, GROUPS*N])
// Templates: N, K, M, BM_TILE, BM_PARTS, GROUPS, SPLIT_K; dtype OUT_T
// Grid: ((N / 64) * 128, ceil(M / (BM_TILE * BM_PARTS)), GROUPS * SPLIT_K), Threadgroup: (128, 1, 1) (4 SGs)
constexpr uint BM = uint(BM_TILE * BM_PARTS);

uint tid = thread_position_in_threadgroup.x;
uint n0 = threadgroup_position_in_grid.x * 64u;
uint row0 = threadgroup_position_in_grid.y * BM;
uint gz = threadgroup_position_in_grid.z;
uint g  = gz / uint(SPLIT_K);
uint sk = gz % uint(SPLIT_K);
if (n0 >= uint(N) || row0 >= uint(M)) return;

uint kt = uint(K) >> 4u;
uint n_k128 = kt >> 3u;
uint k_beg = (n_k128 * sk) / uint(SPLIT_K);
uint k_end = (n_k128 * (sk + 1u)) / uint(SPLIT_K);

const device uint8_t* g_u8 = u8_w + ulong(g) * ulong(N) * ulong(K);
const device bfloat* g_x = x + ulong(g) * ulong(M) * ulong(K);
const device half* g_sr = s_row + ulong(g) * ulong(N);
ulong n_tot = ulong(uint(GROUPS)) * ulong(uint(N));
device OUT_T* out_sk_g = out + ulong(sk) * ulong(M) * n_tot + ulong(g) * uint(N);

uint rem0 = min(uint(BM_TILE), uint(M) - row0);
bool has1 = (BM_PARTS > 1) && (row0 + uint(BM_TILE) < uint(M));
uint rem1 = has1 ? min(uint(BM_TILE), uint(M) - (row0 + uint(BM_TILE))) : 1u;

threadgroup int8_t tg_w[64 * 128];
constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx0(
    (device bfloat*)(g_x + ulong(row0) * uint(K)), dextents<int32_t, 2>(K, int(rem0)));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx1(
    (device bfloat*)(g_x + ulong(has1 ? (row0 + uint(BM_TILE)) : row0) * uint(K)), dextents<int32_t, 2>(K, int(rem1)));
tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0, 0))>, remove_addrspace_t<decltype(tw.slice(0, 0))>, float>();
auto C1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx0.slice(0, 0))>, remove_addrspace_t<decltype(tw.slice(0, 0))>, float>();
FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
    C0[i] = 0.0f;
    if constexpr (BM_PARTS > 1) C1[i] = 0.0f;
}

uint r_sub = tid >> 3u;
uint c_u4  = tid & 7u;
threadgroup uint4* tg_u4 = (threadgroup uint4*)tg_w;

for (uint tc0 = k_beg * 8u; tc0 < k_end * 8u; tc0 += 8u) {
    FITQ_UNROLL for (uint dr = 0u; dr < 4u; ++dr) {
        uint lr = dr * 16u + r_sub;
        const device uint4* src = (const device uint4*)(g_u8 + ulong(n0 + lr) * ulong(K));
        tg_u4[lr * 8u + c_u4] = src[tc0 + c_u4] ^ uint4(0x80808080u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k0 = int(tc0 << 4u);
    auto bk = tw.slice(0, 0);
    auto ak0 = tx0.slice(k0, 0);
    op.run(ak0, bk, C0);
    if constexpr (BM_PARTS > 1) {
        if (has1) {
            auto ak1 = tx1.slice(k0, 0);
            op.run(ak1, bk, C1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
    if (C0.is_valid_element(i)) {
        auto idx = C0.get_multidimensional_index(i);
        uint lr = uint(idx[1]), lc = uint(idx[0]);
        uint gn = n0 + lc;
        if (lr < rem0 && gn < uint(N)) {
            out_sk_g[ulong(row0 + lr) * n_tot + gn] = OUT_T(C0[i] * float(g_sr[gn]));
        }
    }
}
if constexpr (BM_PARTS > 1) {
    if (has1) {
        FITQ_UNROLL for (ushort i = 0; i < C1.get_capacity(); ++i) {
            if (C1.is_valid_element(i)) {
                auto idx = C1.get_multidimensional_index(i);
                uint lr = uint(idx[1]), lc = uint(idx[0]);
                uint gn = n0 + lc;
                if (lr < rem1 && gn < uint(N)) {
                    out_sk_g[ulong(row0 + uint(BM_TILE) + lr) * n_tot + gn] = OUT_T(C1[i] * float(g_sr[gn]));
                }
            }
        }
    }
}
