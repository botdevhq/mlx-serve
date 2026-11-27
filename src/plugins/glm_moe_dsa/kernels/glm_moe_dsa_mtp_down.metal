// Routed-only 1-row expert-major down + weighted combine for MTP draft layer (direct expert id indexing, no shared).
// Launch: threadgroup (K * 32, 1, 1), grid (K * 32 * (H / 4), 1, 1). `out` [1, H].
const uint lane = thread_index_in_simdgroup;
const uint j = simdgroup_index_in_threadgroup;
const uint row0 = threadgroup_position_in_grid.x * 4u;
threadgroup float part[K * 4];
constexpr ulong in_w = N / 2, in_g = N / 64;
float r[4];
const ulong e = ulong(inds[j]);
const ulong at = e * ulong(H) + ulong(row0);
glm_dec_qmv4<T, N>((const device uint8_t*)dw + at * in_w, ds + at * in_g, db + at * in_g, h + ulong(j) * ulong(N), lane, r);
if (lane == 0u) {
  for (int row = 0; row < 4; row++) part[j * 4u + row] = r[row];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (j == 0u && lane < 4u) {
  float acc = 0.0f;
  for (int s = 0; s < K; s++) acc = glm_dec_weigh<T>(acc, static_cast<T>(part[s * 4 + lane]), wts[s]);
  out[row0 + lane] = static_cast<T>(acc);
}
