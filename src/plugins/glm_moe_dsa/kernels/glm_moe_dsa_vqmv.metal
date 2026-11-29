// K rows of one 4-bit affine projection (group 64): 1-barrier double-buffered TG-shared x SRAM (`TG = 256` = 8 SGs),
// DRAM weight loads overlapped with x-load + barrier, bit-exact `half` unpack (`wh0`+`wh1`) + single TG read per row,
// optional fused residual add `out = res + y` (`params[2] != 0`, bit-exact T add). 0 bit diffs vs MLX `qmv_fast`.
// params[0..2]: H (mult of 512), N (mult of 8), has_res (0 or 1).
// Launch: grid (256 * ((N + 15) / 16), 1, 1), threadgroup (256, 1, 1). Output `out` [K, N] (T).
constexpr int NB = (K <= 6) ? 2 : 1;
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint row0 = (thread_position_in_grid.x / 32u) * 2u;
const int H = params[0];
const int N = params[1];
const int has_res = params[2];
const bool active = (row0 < uint(N));
const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
const ulong safe_row = active ? ulong(row0) : 0ul;
threadgroup vec<T, 4> tg_xv[NB * K * 128];
threadgroup float tg_xs[NB * K * 32];
float r[K][2];
glm_dec_qmv2_tg_h<T, K>(
    (const device uint8_t*)w + safe_row * in_w,
    s + safe_row * in_g,
    b + safe_row * in_g,
    x, H, sgi, lane, active, tg_xv, tg_xs, r);
if (active && lane == 0u) {
  if (has_res != 0) {
    for (int i = 0; i < K; i++) {
      const ulong dst = ulong(i) * ulong(N) + ulong(row0);
      out[dst] = glm_dec_add<T>(res[dst], static_cast<T>(r[i][0]));
      out[dst + 1] = glm_dec_add<T>(res[dst + 1], static_cast<T>(r[i][1]));
    }
  } else {
    for (int i = 0; i < K; i++) {
      const ulong dst = ulong(i) * ulong(N) + ulong(row0);
      out[dst] = static_cast<T>(r[i][0]);
      out[dst + 1] = static_cast<T>(r[i][1]);
    }
  }
}