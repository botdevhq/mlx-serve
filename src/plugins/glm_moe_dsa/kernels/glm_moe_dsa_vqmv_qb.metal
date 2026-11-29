// Fused q_b (+ optional full-layer indexer wq_b) for K = 2..8 verify rows in ONE launch (`TG = 256`, 1-barrier SRAM):
//   out_qn [K, heads, nope]        (row-major contiguous -> zero-copy into vqmv3d!)
//   out_qp [1, heads, K, rope]     (head-major contiguous -> zero-copy into mlx_fast_rope!)
//   out_iq [1, iheads, K, ihd]     (head-major contiguous -> zero-copy into mlx_fast_rope when has_idx != 0!)
// params[0..6]: H, heads, nope, rope, iheads, ihd, has_idx (0 or 1).
// Launch: grid (256 * ((N_tot + 15) / 16), 1, 1), threadgroup (256, 1, 1).
constexpr int NB = (K <= 6) ? 2 : 1;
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

threadgroup vec<T, 4> tg_xv[NB * K * 128];
threadgroup float tg_xs[NB * K * 32];
float r[K][2];
glm_dec_qmv2_tg_h<T, K>(wp_w, wp_s, wp_b, x, H, sgi, lane, active, tg_xv, tg_xs, r);
if (active && lane == 0u) {
  if (is_qb) {
    const uint hd = row0 / qhd;
    const uint col = row0 - hd * qhd;
    if (col < nope) {
      for (int i = 0; i < K; i++) {
        const ulong dst = (ulong(i) * ulong(heads) + ulong(hd)) * ulong(nope) + ulong(col);
        out_qn[dst] = static_cast<T>(r[i][0]);
        out_qn[dst + 1] = static_cast<T>(r[i][1]);
      }
    } else {
      const uint pcol = col - nope;
      for (int i = 0; i < K; i++) {
        const ulong dst = (ulong(hd) * ulong(K) + ulong(i)) * ulong(rope) + ulong(pcol);
        out_qp[dst] = static_cast<T>(r[i][0]);
        out_qp[dst + 1] = static_cast<T>(r[i][1]);
      }
    }
  } else {
    const uint r_ix = row0 - N_qb;
    const uint ih = r_ix / ihd;
    const uint ic = r_ix - ih * ihd;
    for (int i = 0; i < K; i++) {
      const ulong dst = (ulong(ih) * ulong(K) + ulong(i)) * ulong(ihd) + ulong(ic);
      out_iq[dst] = static_cast<T>(r[i][0]);
      out_iq[dst + 1] = static_cast<T>(r[i][1]);
    }
  }
}