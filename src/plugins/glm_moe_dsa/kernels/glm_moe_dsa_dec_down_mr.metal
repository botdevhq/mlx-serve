// Expert-major deduplicated resident fused down projection for R = 1..16 rows (R = params[0], R * K <= 128).
// ZERO barriers (`TG = 64`, 2 independent SGs, NR = 2), bit-exact `half` unpack (`wh0`+`wh1` = 16 regs) and SINGLE
// `glm_dec_load` per row `m` (2x less L1/ALU!). Writes L2-resident `part` [R * (K + 1), H] for `dec_comb`.
// Launch: grid (32 * (H / 2) * (R * K + (R + 3) / 4), 1, 1), threadgroup (64, 1, 1).
const uint lane = thread_index_in_simdgroup;
const uint sg_id = thread_position_in_grid.x / 32u;
constexpr uint per = uint(H) / 2u;
const uint slot = sg_id / per;
const uint row0 = (sg_id % per) * 2u;
const uint R = uint(params[0]);
const uint picks = R * uint(K);
const uint n_shared = (R + 3u) / 4u;
if (slot >= picks + n_shared) return;
constexpr ulong in_w = N / 2, in_g = N / 64;

uint hrows[4];
uint cnt = 0u;
const device uint8_t* wd;
const device T* sc;
const device T* bi;

if (slot < picks) {
  const uint my_e = lut[inds[slot]];
  const uint e0 = (lane < picks) ? lut[inds[lane]] : 0xFFFFFFFFu;
  const uint e1 = (lane + 32u < picks) ? lut[inds[lane + 32u]] : 0xFFFFFFFFu;
  const uint e2 = (lane + 64u < picks) ? lut[inds[lane + 64u]] : 0xFFFFFFFFu;
  const uint e3 = (lane + 96u < picks) ? lut[inds[lane + 96u]] : 0xFFFFFFFFu;
  const ulong mask_lo = ulong(static_cast<simd_vote::vote_t>(simd_ballot(e0 == my_e))) |
                        (ulong(static_cast<simd_vote::vote_t>(simd_ballot(e1 == my_e))) << 32);
  const ulong mask_hi = ulong(static_cast<simd_vote::vote_t>(simd_ballot(e2 == my_e))) |
                        (ulong(static_cast<simd_vote::vote_t>(simd_ballot(e3 == my_e))) << 32);
  const ulong prev_lo = (slot < 64u) ? (mask_lo & ((1ul << slot) - 1ul)) : mask_lo;
  const ulong prev_hi = (slot < 64u) ? 0ul : (mask_hi & ((1ul << (slot - 64u)) - 1ul));
  const uint pc = popcount(uint(prev_lo)) + popcount(uint(prev_lo >> 32)) +
                  popcount(uint(prev_hi)) + popcount(uint(prev_hi >> 32));
  if ((pc & 3u) != 0u) return;
  ulong rest_lo = mask_lo & ~prev_lo;
  ulong rest_hi = mask_hi & ~prev_hi;
  while (rest_lo != 0ul && cnt < 4u) {
    const uint b = uint(metal::ctz(rest_lo));
    hrows[cnt] = (b / uint(K)) * uint(K + 1) + (b % uint(K));
    cnt++;
    rest_lo &= rest_lo - 1ul;
  }
  while (rest_hi != 0ul && cnt < 4u) {
    const uint b = 64u + uint(metal::ctz(rest_hi));
    hrows[cnt] = (b / uint(K)) * uint(K + 1) + (b % uint(K));
    cnt++;
    rest_hi &= rest_hi - 1ul;
  }
  const ulong at = ulong(my_e) * ulong(H) + ulong(row0);
  wd = (const device uint8_t*)dw + at * in_w;
  sc = ds + at * in_g;
  bi = db + at * in_g;
} else {
  const uint r0 = (slot - picks) * 4u;
  cnt = metal::min(4u, R - r0);
  for (uint m = 0u; m < cnt; m++) hrows[m] = (r0 + m) * uint(K + 1) + uint(K);
  const ulong at = ulong(row0);
  wd = (const device uint8_t*)sdw + at * in_w;
  sc = sds + at * in_g;
  bi = sdb + at * in_g;
}

if (cnt == 1u) {
  float rr[2];
  glm_dec_qmv2<T, N>(wd, sc, bi, h + ulong(hrows[0]) * ulong(N), lane, rr);
  if (lane == 0u) {
    const ulong dst = ulong(hrows[0]) * ulong(H) + ulong(row0);
    out[dst] = static_cast<T>(rr[0]);
    out[dst + 1] = static_cast<T>(rr[1]);
  }
} else if (cnt == 2u) {
  float rr[2][2];
  glm_dec_qmv2_mr<T, N, 2>(wd, sc, bi, h, hrows, lane, rr);
  if (lane == 0u) {
    for (int m = 0; m < 2; m++) {
      const ulong dst = ulong(hrows[m]) * ulong(H) + ulong(row0);
      out[dst] = static_cast<T>(rr[m][0]);
      out[dst + 1] = static_cast<T>(rr[m][1]);
    }
  }
} else if (cnt == 3u) {
  float rr[3][2];
  glm_dec_qmv2_mr<T, N, 3>(wd, sc, bi, h, hrows, lane, rr);
  if (lane == 0u) {
    for (int m = 0; m < 3; m++) {
      const ulong dst = ulong(hrows[m]) * ulong(H) + ulong(row0);
      out[dst] = static_cast<T>(rr[m][0]);
      out[dst + 1] = static_cast<T>(rr[m][1]);
    }
  }
} else {
  float rr[4][2];
  glm_dec_qmv2_mr<T, N, 4>(wd, sc, bi, h, hrows, lane, rr);
  if (lane == 0u) {
    for (int m = 0; m < 4; m++) {
      const ulong dst = ulong(hrows[m]) * ulong(H) + ulong(row0);
      out[dst] = static_cast<T>(rr[m][0]);
      out[dst + 1] = static_cast<T>(rr[m][1]);
    }
  }
}