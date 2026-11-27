// The routed experts' and the shared expert's gate and up of one decode row, and silu(gate) * up, in one launch: one
// simdgroup per (slot, four intermediate rows); slots 0 .. K - 1 the row's routed experts in routed order (expert
// `inds[slot]` in bank row `lut[inds[slot]]`), slot K the shared expert. `out` [K + 1, N].
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
const uint slot = sg % uint(K + 1);
const uint row0 = (sg / uint(K + 1)) * 4;
if (row0 >= uint(N)) return;
constexpr ulong in_w = H / 2, in_g = H / 64;
float rg[4], ru[4];
if (slot < uint(K)) {
  const ulong e = ulong(lut[inds[slot]]);
  const ulong at = e * ulong(N) + ulong(row0);
  glm_dec_qmv4x2<T, H>((const device uint8_t*)gw + at * in_w, gs + at * in_g, gb + at * in_g, (const device uint8_t*)uw + at * in_w, us + at * in_g, ub + at * in_g, x, lane, rg, ru);
} else {
  const ulong at = ulong(row0);
  glm_dec_qmv4x2<T, H>((const device uint8_t*)sgw + at * in_w, sgs + at * in_g, sgb + at * in_g, (const device uint8_t*)suw + at * in_w, sus + at * in_g, sub + at * in_g, x, lane, rg, ru);
}
if (lane == 0) {
  for (int row = 0; row < 4; row++) out[ulong(slot) * ulong(N) + row0 + row] = glm_dec_act<T>(rg[row], ru[row]);
}
