// MLX fast Metal 4 INT8 NAX kernel body: 64-token sorted mixed-width FITQ MoE prefill (M5 / G17+ GPU)!
// Unpacks each active expert 64x128 tile ONCE into threadgroup int8_t -> hardware NAX matmul2d across up to 64 tokens!
// Inputs: x (bfloat[N_OUT, K]), blk_sums (f32[N_OUT, NBLK]), streams (u32[...]), s_row (f16[E, N_FULL]),
//         exp_meta (u32[E, 6]), tile_desc (u32[MAX_TILES, 3])
// Output: out (bfloat[N_OUT, N])
// Templates: N, N_FULL, ROW_OFF, K, N_OUT, NBLK, MAX_TILES, BM_TILE
// Grid: ((N / 64) * 128, MAX_TILES, 1), Threadgroup: (128, 1, 1)
uint tid = thread_position_in_threadgroup.x;
uint sg  = tid >> 5u;
uint ln  = tid & 31u;
uint tile_i = threadgroup_position_in_grid.y;
uint n0_local = threadgroup_position_in_grid.x * 64u;
if (n0_local >= uint(N) || tile_i >= uint(MAX_TILES)) return;

uint cnt = tile_desc[tile_i * 3u + 2u];
if (cnt == 0u) return;
uint eid = tile_desc[tile_i * 3u + 0u];
uint p0  = tile_desc[tile_i * 3u + 1u];

uint tr_base = (uint(ROW_OFF) >> 4u) + threadgroup_position_in_grid.x * 4u;
uint n0_full = uint(ROW_OFF) + n0_local;
ulong base_word = ulong(exp_meta[eid * 6u + 0u]) | (ulong(exp_meta[eid * 6u + 1u]) << 32ul);
uint cid        = exp_meta[eid * 6u + 2u];
float unit_val  = as_type<float>(exp_meta[eid * 6u + 4u]);
uint kt = uint(K) >> 4u;
const device uint* estreams = streams + base_word;

threadgroup int8_t tg_w[64 * 128];
constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
    (device bfloat*)(x + ulong(p0) * uint(K)), dextents<int32_t, 2>(K, int(cnt)));
tensor<threadgroup int8_t, extents<int32_t, 128, 64>, tensor_inline> tw(tg_w, extents<int32_t, 128, 64>());

auto C0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tx.slice(0, 0))>, remove_addrspace_t<decltype(tw.slice(0, 0))>, float>();
FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) C0[i] = 0.0f;

for (uint tc0 = 0u; tc0 < kt; tc0 += 8u) {
    if (cid == 2u)      fitq_nax_unpack64x128<2u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else if (cid == 4u) fitq_nax_unpack64x128<4u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else if (cid == 5u) fitq_nax_unpack64x128<5u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else if (cid == 3u) fitq_nax_unpack64x128<3u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else if (cid == 6u) fitq_nax_unpack64x128<6u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else if (cid == 0u) fitq_nax_unpack64x128<0u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    else                fitq_nax_unpack64x128<1u>(estreams, tr_base, kt, tc0, sg, ln, tg_w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto bk = tw.slice(0, 0);
    auto ak = tx.slice(int(tc0 << 4u), 0);
    op.run(ak, bk, C0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

float bias_c = -fitq_centre_m128(cid);
threadgroup float row_bias[BM_TILE];
if (tid < uint(BM_TILE)) {
    float sx = 0.0f;
    if (tid < cnt) {
        const device float* bs = blk_sums + ulong(p0 + tid) * uint(NBLK);
        for (uint b = 0u; b < uint(NBLK); ++b) sx += bs[b];
    }
    row_bias[tid] = bias_c * sx;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

FITQ_UNROLL for (ushort i = 0; i < C0.get_capacity(); ++i) {
    if (C0.is_valid_element(i)) {
        auto idx = C0.get_multidimensional_index(i);
        uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < cnt && (n0_local + lc) < uint(N)) {
            float sc = float(s_row[ulong(eid) * uint(N_FULL) + (n0_full + lc)]) * unit_val;
            out[ulong(p0 + lr) * uint(N) + (n0_local + lc)] = bfloat((C0[i] + row_bias[lr]) * sc);
        }
    }
}
