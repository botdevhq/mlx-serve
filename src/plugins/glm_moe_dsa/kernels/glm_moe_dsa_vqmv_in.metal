// Fused input attention projections for K = 2..16 verify rows in ONE launch (`TG = 256` = 8 SGs):
// - K <= 4: zero-barrier direct-L1 `glm_dec_qmv2_l1_slice_h` (0 barriers, 12B TG SRAM)
// - K > 4:  TG-shared `glm_dec_qmv2_tg_h` (all 8 SGs share x in TG SRAM).
// params[0..6]: H, N_qa, N_lat, N_pe, N_wk, N_wp, has_idx (0 or 1); every N_* is even.
constexpr int NB = (K <= 8) ? 2 : 1;
constexpr int TG_XV_SZ = (K <= 4) ? 1 : (NB * K * 128);
constexpr int TG_XS_SZ = (K <= 4) ? 1 : (NB * K * 32);
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint row0 = (thread_position_in_grid.x / 32u) * 2u;
const int H = params[0];
const uint N_qa = uint(params[1]);
const uint N_lat = uint(params[2]);
const uint N_pe = uint(params[3]);
const uint N_wk = uint(params[4]);
const uint N_wp = uint(params[5]);
const int has_idx = params[6];
const uint end_qa = N_qa;
const uint end_lat = end_qa + N_lat;
const uint end_pe = end_lat + N_pe;
const uint end_wk = end_pe + (has_idx != 0 ? N_wk : 0u);
const uint end_wp = end_wk + (has_idx != 0 ? N_wp : 0u);
const bool active = (row0 < end_wp);

const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
const device uint8_t* wp_w = (const device uint8_t*)qa_w;
const device T* wp_s = qa_s;
const device T* wp_b = qa_b;
device T* dst_buf = out_qa;
uint dst_col = 0u;
uint dst_stride = N_qa;

if (active) {
  if (row0 < end_qa) {
    const ulong lr = ulong(row0);
    wp_w = (const device uint8_t*)qa_w + lr * in_w;
    wp_s = qa_s + lr * in_g;
    wp_b = qa_b + lr * in_g;
    dst_buf = out_qa;
    dst_col = row0;
    dst_stride = N_qa;
  } else if (row0 < end_pe) {
    const ulong lr = ulong(row0 - end_qa);
    wp_w = (const device uint8_t*)kva_w + lr * in_w;
    wp_s = kva_s + lr * in_g;
    wp_b = kva_b + lr * in_g;
    if (row0 < end_lat) {
      dst_buf = out_lat;
      dst_col = row0 - end_qa;
      dst_stride = N_lat;
    } else {
      dst_buf = out_pe;
      dst_col = row0 - end_lat;
      dst_stride = N_pe;
    }
  } else if (row0 < end_wk) {
    const ulong lr = ulong(row0 - end_pe);
    wp_w = (const device uint8_t*)wk_w + lr * in_w;
    wp_s = wk_s + lr * in_g;
    wp_b = wk_b + lr * in_g;
    dst_buf = out_wk;
    dst_col = row0 - end_pe;
    dst_stride = N_wk;
  } else {
    const ulong lr = ulong(row0 - end_wk);
    wp_w = (const device uint8_t*)wpr_w + lr * in_w;
    wp_s = wpr_s + lr * in_g;
    wp_b = wpr_b + lr * in_g;
    dst_buf = out_wp;
    dst_col = row0 - end_wk;
    dst_stride = N_wp;
  }
}

threadgroup vec<T, 4> tg_xv[TG_XV_SZ];
threadgroup float tg_xs[TG_XS_SZ];
float r[K][2];
if constexpr (K <= 4) {
  if (!active) return;
  glm_dec_qmv2_l1_slice_h<T, K>(wp_w, wp_s, wp_b, x, H, lane, 0, K, r);
} else {
  glm_dec_qmv2_tg_h<T, K>(wp_w, wp_s, wp_b, x, H, sgi, lane, active, tg_xv, tg_xs, r);
}
if (active && lane == 0u) {
  for (int i = 0; i < K; i++) {
    const ulong dst = ulong(i) * ulong(dst_stride) + ulong(dst_col);
    dst_buf[dst + 0] = static_cast<T>(r[i][0]);
    dst_buf[dst + 1] = static_cast<T>(r[i][1]);
  }
}