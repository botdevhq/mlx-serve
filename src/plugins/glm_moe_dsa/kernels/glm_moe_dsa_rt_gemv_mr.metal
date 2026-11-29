// The router's logits of R decode rows (1 <= R <= 16, R = params[0]): `out` [R, N] = `x` [R, H] @ `w` [N, H]^T in f32,
// reading `w` ONCE across all R rows with the exact MLX `gemv` reduction order per row (bit-identical to rt_gemv).
// One threadgroup of 8 simdgroups per TWO output rows (128 TGs at N=256 -> saturates all 80 M5 Ultra cores, halves
// static register footprint); H a multiple of 1024, N of 2.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint R = uint(params[0]);
threadgroup float tgp[16 * 8 * 2];
float result[16][2];
for (uint r = 0u; r < R; ++r) {
  result[r][0] = 0.0f;
  result[r][1] = 0.0f;
}
int bn = (32 * int(sg) + int(lane)) * 4;
const int out_row = int(threadgroup_position_in_grid.x) * 2;
const device T* mat = w + size_t(out_row) * size_t(H);
for (int i = 0; i < H / 1024; ++i) {
  float wv[2][4];
  for (int tm = 0; tm < 2; tm++) {
    const vec<T, 4> mw = *(const device vec<T, 4>*)(mat + size_t(tm) * size_t(H) + bn);
    for (int tn = 0; tn < 4; tn++) wv[tm][tn] = static_cast<float>(mw[tn]);
  }
  for (uint r = 0u; r < R; ++r) {
    const vec<T, 4> xv = *(const device vec<T, 4>*)(x + size_t(r) * size_t(H) + bn);
    float vc[4];
    for (int tn = 0; tn < 4; tn++) vc[tn] = static_cast<float>(xv[tn]);
    for (int tm = 0; tm < 2; tm++) {
      for (int tn = 0; tn < 4; tn++) {
        result[r][tm] += wv[tm][tn] * vc[tn];
      }
    }
  }
  bn += 1024;
}
for (uint r = 0u; r < R; ++r) {
  for (int tm = 0; tm < 2; tm++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[r][tm] += simd_shuffle_down(result[r][tm], sn);
    }
  }
  if (lane == 0u) {
    tgp[(r * 8u + sg) * 2u + 0u] = result[r][0];
    tgp[(r * 8u + sg) * 2u + 1u] = result[r][1];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  for (uint r = 0u; r < R; ++r) {
    for (uint sgn = 1u; sgn < 8u; sgn++) {
      result[r][0] += tgp[(r * 8u + sgn) * 2u + 0u];
      result[r][1] += tgp[(r * 8u + sgn) * 2u + 1u];
    }
    out[size_t(r) * size_t(N) + out_row + 0] = result[r][0];
    out[size_t(r) * size_t(N) + out_row + 1] = result[r][1];
  }
}
