// dec_hyb_up: a hybrid layer's routed gate and up (each pick from its bank: `bank[e]` 0 the hot mxfp4 bank, 1 the
// first cold ggml bank, 2 the second (its own type, DEQ_AT2), at row `rowof[e]` of that bank) and the shared expert's (mxfp8), clamped SwiGLU times the routing weight. One
// simdgroup per (output column, slot), slots as dec_moe_fp4_up's (TOPK * R picks, then the shared expert); the cold
// type's grid was staged for the whole threadgroup above (unless DEC_HYB_HOT_ONLY). A hot pick is dec_moe_fp4_up's sums, a cold pick
// dsv41_moe_gu_gguf's, bit for bit.
// DEDUP = 1 (`--dec-hyb-dedup`, R = 2..8): 64-bit ballot deduplicates colliding hot physical rows across picks,
// reading and decoding each colliding hot expert once per leader group (bit-identical); non-leaders exit immediately.
const uint lane = thread_index_in_simdgroup;
const uint sgid = thread_position_in_grid.x / 32;
const uint u = sgid % uint(TOPK * R + 1);
const uint n_col = sgid / uint(TOPK * R + 1);
if (n_col >= uint(N)) return;
if (u == uint(TOPK * R)) {
  float acc[R][2];
  if constexpr (DEDUP != 0) dec_hyb_up_shared_slim<R, K, N, T>(sw, sscales, n_col, x, lane, acc);
  else dec_up_shared<R, K, N, T>(sw, sscales, n_col, x, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) out[(r * (TOPK + 1) + TOPK) * N + n_col] = dec_up_act<T>(acc[r][0], acc[r][1], lim[0], 1.0f);
  }
  return;
}
const uint r = u / TOPK;
const uint e = inds[u];
const size_t row = size_t(rowof[e]);
const size_t row_g = (GU_FUSED != 0 ? (row * 2u) : row) * N + n_col;
const size_t row_u = (GU_FUSED != 0 ? (row * 2u + 1u) : row) * N + n_col;
#ifdef DEC_HYB_HOT_ONLY
const bool is_hot = true;
#else
const bool is_hot = (bank[e] == 0u);
#endif
if constexpr (DEDUP != 0) {
  if (is_hot) {
    constexpr int MAX_G = R < 8 ? R : 8;
    uint picks[MAX_G];
#ifdef DEC_HYB_HOT_ONLY
    const uint count = dec_hyb_ballot_hot<TOPK * R, MAX_G>(inds, rowof, u, uint(row), lane, picks);
#else
    const uint count = dec_hyb_ballot_mixed<TOPK * R, MAX_G>(inds, bank, rowof, u, uint(row), lane, picks);
#endif
    if (count == 0u) return;
    if (count == 1u) {
      const device T* xr = x + size_t(r) * K;
      float acc[2];
      dec_hyb_fp4_up_bw<K, T>(wg, sg, wu, su, row_g, row_u, xr, lane, acc);
      if (lane == 0) out[(r * (TOPK + 1) + u % TOPK) * N + n_col] = dec_up_act<T>(acc[0], acc[1], lim[0], wts[u]);
      return;
    }
    dec_hyb_dedup_up_dispatch<K, N, TOPK, MAX_G, T>(wg, sg, wu, su, row_g, row_u, x, picks, count, n_col, lane, wts, lim[0], out);
    return;
  }
}
const device T* xr = x + size_t(r) * K;
float g, v;
#ifdef DEC_HYB_HOT_ONLY
{
  float acc[2];
  if constexpr (BW != 0) dec_hyb_fp4_up_bw<K, T>(wg, sg, wu, su, row_g, row_u, xr, lane, acc);
  else dec_hyb_fp4_up<K, T>(wg, sg, wu, su, row_g, row_u, xr, lane, acc);
  g = acc[0];
  v = acc[1];
}
#else
if (is_hot) {
  float acc[2];
  if constexpr (BW != 0) dec_hyb_fp4_up_bw<K, T>(wg, sg, wu, su, row_g, row_u, xr, lane, acc);
  else dec_hyb_fp4_up<K, T>(wg, sg, wu, su, row_g, row_u, xr, lane, acc);
  g = acc[0];
  v = acc[1];
} else if (bank[e] == 1u) {
  const size_t eb = row * N * ROWB;
  g = 0.0f;
  v = 0.0f;
  for (uint uu = lane; uu < K / UNIT; uu += 32) {
    GgDotR o;
    for (uint i = 0; i < UNIT / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xr + uu * UNIT + 4 * i));
    o.acc = 0.0f;
    DEQ_AT(cg + eb, n_col, uu / UPB, uu % UPB, o);
    g += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
    o.acc = 0.0f;
    DEQ_AT(cu + eb, n_col, uu / UPB, uu % UPB, o);
    v += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
  }
  g = metal::simd_sum(g);
  v = metal::simd_sum(v);
} else {
  // the second cold bank, of its own type (DEQ_AT2)
  const size_t eb = row * N * ROWB2;
  g = 0.0f;
  v = 0.0f;
  for (uint uu = lane; uu < K / UNIT2; uu += 32) {
    GgDotR o;
    for (uint i = 0; i < UNIT2 / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xr + uu * UNIT2 + 4 * i));
    o.acc = 0.0f;
    DEQ_AT2(cg2 + eb, n_col, uu / UPB2, uu % UPB2, o);
    g += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
    o.acc = 0.0f;
    DEQ_AT2(cu2 + eb, n_col, uu / UPB2, uu % UPB2, o);
    v += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
  }
  g = metal::simd_sum(g);
  v = metal::simd_sum(v);
}
#endif
if (lane == 0) out[(r * (TOPK + 1) + u % TOPK) * N + n_col] = dec_up_act<T>(g, v, lim[0], wts[u]);
