// Fused q_b (+ optional full-layer indexer wq_b) for K = 2..16 verify rows in ONE launch (`TG = 256` = 8 SGs):
// - K <= 4: zero-barrier direct-L1 `glm_dec_qmv2_l1_slice_h` (0 barriers, 12B TG SRAM)
// - K > 4:  TG-shared `glm_dec_qmv2_tg_h` (all 8 SGs share x in TG SRAM).
// params[0..6]: H, heads, nope, rope, iheads, ihd, has_idx (0 or 1); nope/rope/ihd are even.
constexpr int NB = (K <= 8) ? 2 : 1;
constexpr int TG_XV_SZ = (K <= 4) ? 1 : (NB * K * 128);
constexpr int TG_XS_SZ = (K <= 4) ? 1 : (NB * K * 32);
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint row0 = (thread_position_in_grid.x / 32u) * 2u;
const int H = params[0];
const uint heads = uint(params[1]);
const uint nope = uint(params[2]);
const uint rope = uint(params[3]);
const uint iheads = uint(params[4]);
const uint ihd = uint(params[5]);
const int has_idx = params[6];
const uint qhd = nope + rope;
const uint N_qb = heads * qhd;
const uint N_tot = N_qb + (has_idx != 0 ? iheads * ihd : 0u);
const bool active = (row0 < N_tot);

const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
const bool is_qb = (row0 < N_qb);
const ulong lr = active ? (is_qb ? ulong(row0) : ulong(row0 - N_qb)) : 0ul;
const device uint8_t* wp_w = (const device uint8_t*)((active && !is_qb) ? wqb_w : qb_w) + lr * in_w;
const device T* wp_s = ((active && !is_qb) ? wqb_s : qb_s) + lr * in_g;
const device T* wp_b = ((active && !is_qb) ? wqb_b : qb_b) + lr * in_g;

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
  if (is_qb) {
    const uint hd = row0 / qhd;
    const uint col = row0 - hd * qhd;
    if (col < nope) {
      for (int i = 0; i < K; i++) {
        const ulong dst = (ulong(i) * ulong(heads) + ulong(hd)) * ulong(nope) + ulong(col);
        out_qn[dst + 0] = static_cast<T>(r[i][0]);
        out_qn[dst + 1] = static_cast<T>(r[i][1]);
      }
    } else {
      const uint pcol = col - nope;
      for (int i = 0; i < K; i++) {
        const ulong dst = (ulong(hd) * ulong(K) + ulong(i)) * ulong(rope) + ulong(pcol);
        out_qp[dst + 0] = static_cast<T>(r[i][0]);
        out_qp[dst + 1] = static_cast<T>(r[i][1]);
      }
    }
  } else {
    const uint r_ix = row0 - N_qb;
    const uint ih = r_ix / ihd;
    const uint ic = r_ix - ih * ihd;
    for (int i = 0; i < K; i++) {
      const ulong dst = (ulong(ih) * ulong(K) + ulong(i)) * ulong(ihd) + ulong(ic);
      out_iq[dst + 0] = static_cast<T>(r[i][0]);
      out_iq[dst + 1] = static_cast<T>(r[i][1]);
    }
  }
}