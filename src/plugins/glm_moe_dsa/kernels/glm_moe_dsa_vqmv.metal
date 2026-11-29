// K rows of one 4-bit affine projection (group 64): hybrid dispatch (`TG = 256` = 8 SGs):
// - K <= 4: zero-barrier direct-L1 `glm_dec_qmv2_l1_slice_h` (0 TG SRAM used, 0 barriers -> beats MLX at R=3,4!)
// - K > 4:  TG-shared `glm_dec_qmv2_tg_h` (all 8 SGs cooperatively load x into SRAM, cutting L1/L2 traffic 8x).
// Optional fused residual add `out = res + y` (`params[2] != 0`). 0 bit diffs vs MLX `qmv_fast`.
// params[0..2]: H (mult of 512), N (mult of 8), has_res (0 or 1).
constexpr int NB = (K <= 8) ? 2 : 1;
constexpr int TG_XV_SZ = (K <= 4) ? 1 : (NB * K * 128);
constexpr int TG_XS_SZ = (K <= 4) ? 1 : (NB * K * 32);
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint row0 = (thread_position_in_grid.x / 32u) * 2u;
const int H = params[0];
const int N = params[1];
const int has_res = params[2];
const bool active = (row0 < uint(N));
const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
const ulong safe_row = active ? ulong(row0) : 0ul;
threadgroup vec<T, 4> tg_xv[TG_XV_SZ];
threadgroup float tg_xs[TG_XS_SZ];
float r[K][2];
if constexpr (K <= 4) {
  if (!active) return;
  glm_dec_qmv2_l1_slice_h<T, K>(
      (const device uint8_t*)w + safe_row * in_w,
      s + safe_row * in_g,
      b + safe_row * in_g,
      x, H, lane, 0, K, r);
} else {
  glm_dec_qmv2_tg_h<T, K>(
      (const device uint8_t*)w + safe_row * in_w,
      s + safe_row * in_g,
      b + safe_row * in_g,
      x, H, sgi, lane, active, tg_xv, tg_xs, r);
}
if (active && lane == 0u) {
  if (has_res != 0) {
    for (int i = 0; i < K; i++) {
      const ulong dst = ulong(i) * ulong(N) + ulong(row0);
      out[dst + 0] = glm_dec_add<T>(res[dst + 0], static_cast<T>(r[i][0]));
      out[dst + 1] = glm_dec_add<T>(res[dst + 1], static_cast<T>(r[i][1]));
    }
  } else {
    for (int i = 0; i < K; i++) {
      const ulong dst = ulong(i) * ulong(N) + ulong(row0);
      out[dst + 0] = static_cast<T>(r[i][0]);
      out[dst + 1] = static_cast<T>(r[i][1]);
    }
  }
}