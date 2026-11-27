// The router's logits of one decode row: `out` [N] = `w` [N, H] . `x` [H] in f32, as the op chain's
// `x.astype(f32) @ w.astype(f32).T` computes them (MLX's `gemv` at bm 1, bn 8, sm 1, sn 32, tm 4, tn 4, its pick for
// H >= 16 N; gemv.h GEMVKernel::run): the bf16 operands widened in registers (the f32 values the chain's copies hold),
// lane l of simdgroup g taking columns 4 (32 g + l) + 1024 i of four rows in order, the lanes' sums by MLX's
// shuffle-down tree, then simdgroups 1..7 added to simdgroup 0's in order. One threadgroup of 8 simdgroups per four
// rows; H a multiple of 1024, N of 4. No copy of `w` or `x` is written.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
threadgroup float tgp[8 * 8];
float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
int bn = (32 * int(sg) + int(lane)) * 4;
const int out_row = int(threadgroup_position_in_grid.x) * 4;
const device T* mat = w + size_t(out_row) * size_t(H);
for (int i = 0; i < H / 1024; ++i) {
  float v_coeff[4];
  for (int tn = 0; tn < 4; tn++) v_coeff[tn] = static_cast<float>(x[bn + tn]);
  int mat_offset = 0;
  for (int tm = 0; tm < 4; tm++) {
    float inter[4];
    for (int tn = 0; tn < 4; tn++) inter[tn] = static_cast<float>(mat[mat_offset + bn + tn]);
    for (int tn = 0; tn < 4; tn++) {
      result[tm] += inter[tn] * v_coeff[tn];
    }
    mat_offset += H;
  }
  bn += 1024;
}
for (int tm = 0; tm < 4; tm++) {
  for (ushort sn = 16; sn >= 1; sn >>= 1) {
    result[tm] += simd_shuffle_down(result[tm], sn);
  }
}
if (lane == 0) {
  for (int tm = 0; tm < 4; tm++) tgp[sg * 8 + tm] = result[tm];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0 && lane == 0) {
  for (int sgn = 1; sgn < 8; sgn++) {
    for (int tm = 0; tm < 4; tm++) {
      result[tm] += tgp[sgn * 8 + tm];
    }
  }
  for (int tm = 0; tm < 4; tm++) out[out_row + tm] = result[tm];
}
