// glm_moe_dsa_dec_down split by expert: one threadgroup of K + 1 simdgroups per four hidden values, simdgroup j the
// four rows of routed slot j's down (slot K the shared expert's), all K + 1 streamed at once instead of one after
// another in one simdgroup. Each simdgroup's sums are header_dec_qmv4's; their f32 results meet in threadgroup memory
// and one lane a row then takes glm_moe_dsa_dec_down's weighted sum in its order (slot 0 .. K - 1, each term in T,
// products and sums rounded apart) and the shared row's add: the bits are glm_moe_dsa_dec_down's. Launch with a
// threadgroup of (K + 1) * 32 threads and H / 4 threadgroups. `out` [1, H].
const uint lane = thread_index_in_simdgroup;
const uint j = simdgroup_index_in_threadgroup;
const uint row0 = threadgroup_position_in_grid.x * 4;
threadgroup float part[(K + 1) * 4];
constexpr ulong in_w = N / 2, in_g = N / 64;
float r[4];
if (j < uint(K)) {
  const ulong e = ulong(lut[inds[j]]);
  const ulong at = e * ulong(H) + ulong(row0);
  glm_dec_qmv4<T, N>((const device uint8_t*)dw + at * in_w, ds + at * in_g, db + at * in_g, h + j * N, lane, r);
} else {
  const ulong at = ulong(row0);
  glm_dec_qmv4<T, N>((const device uint8_t*)sdw + at * in_w, sds + at * in_g, sdb + at * in_g, h + K * N, lane, r);
}
if (lane == 0) {
  for (int row = 0; row < 4; row++) part[j * 4 + row] = r[row];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (j == 0 && lane < 4) {
  float acc = 0.0f;
  for (int s = 0; s < K; s++) acc = glm_dec_weigh<T>(acc, static_cast<T>(part[s * 4 + lane]), wts[s]);
  out[row0 + lane] = glm_dec_add<T>(static_cast<T>(acc), static_cast<T>(part[K * 4 + lane]));
}
