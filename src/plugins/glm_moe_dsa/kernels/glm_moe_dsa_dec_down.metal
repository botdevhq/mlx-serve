// The routed experts' and the shared expert's down of one decode row, the routed rows' weighted sum and the shared
// row added, in one launch: one simdgroup per four hidden values. `h` [K + 1, N] (glm_moe_dsa_dec_up's rows), `wts`
// the row's K routing weights; `out` [1, H] = T(sum_j f32(down_j) * wts[j]) + down_shared, each term in T as the op
// chain rounds it.
const uint lane = thread_index_in_simdgroup;
const uint row0 = (thread_position_in_grid.x / 32) * 4;
if (row0 >= uint(H)) return;
constexpr ulong in_w = N / 2, in_g = N / 64;
float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float r[4];
for (int j = 0; j < K; j++) {
  const ulong e = ulong(lut[inds[j]]);
  const ulong at = e * ulong(H) + ulong(row0);
  glm_dec_qmv4<T, N>((const device uint8_t*)dw + at * in_w, ds + at * in_g, db + at * in_g, h + j * N, lane, r);
  const float w = wts[j];
  for (int row = 0; row < 4; row++) acc[row] = glm_dec_weigh<T>(acc[row], static_cast<T>(r[row]), w);
}
const ulong at = ulong(row0);
glm_dec_qmv4<T, N>((const device uint8_t*)sdw + at * in_w, sds + at * in_g, sdb + at * in_g, h + K * N, lane, r);
if (lane == 0) {
  for (int row = 0; row < 4; row++) out[row0 + row] = glm_dec_add<T>(static_cast<T>(acc[row]), static_cast<T>(r[row]));
}
