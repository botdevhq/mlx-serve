// Multi-row deduplicated resident fused gate + up + SwiGLU for R = 2..16 rows (R = params[0], R * K <= 128).
// ZERO-barrier-in-K-loop split-SG expert-major grid (`TG = 64`: SG 0 = gate, SG 1 = up, NR = 2, G <= 4) with
// bit-exact `half` unpack (`wh0`+`wh1` = 16 regs) and SINGLE `glm_dec_load` per row `m` (2x less L1/ALU!).
// Launch: grid (64 * (N / 2) * (R * K + (R + 3) / 4), 1, 1), threadgroup (64, 1, 1). Output `out` [R * (K + 1), N].
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint tg_id = threadgroup_position_in_grid.x;
constexpr uint per = uint(N) / 2u;
const uint slot = tg_id / per;
const uint row0 = (tg_id % per) * 2u;
const uint R = uint(params[0]);
const uint picks = R * uint(K);
const uint n_shared = (R + 3u) / 4u;
if (slot >= picks + n_shared) return;
constexpr ulong in_w = H / 2, in_g = H / 64;
threadgroup float tg_gate[8];

uint g_slots[4];
uint g_rows[4];
uint cnt = 0u;
const device uint8_t* w_ptr;
const device T* s_ptr;
const device T* b_ptr;
const bool is_shared = (slot >= picks);

if (!is_shared) {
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
    g_slots[cnt] = b;
    g_rows[cnt] = b / uint(K);
    cnt++;
    rest_lo &= rest_lo - 1ul;
  }
  while (rest_hi != 0ul && cnt < 4u) {
    const uint b = 64u + uint(metal::ctz(rest_hi));
    g_slots[cnt] = b;
    g_rows[cnt] = b / uint(K);
    cnt++;
    rest_hi &= rest_hi - 1ul;
  }
  const ulong at = ulong(my_e) * ulong(N) + ulong(row0);
  if (sgi == 0u) {
    w_ptr = (const device uint8_t*)gw + at * in_w;
    s_ptr = gs + at * in_g;
    b_ptr = gb + at * in_g;
  } else {
    w_ptr = (const device uint8_t*)uw + at * in_w;
    s_ptr = us + at * in_g;
    b_ptr = ub + at * in_g;
  }
} else {
  const uint r0 = (slot - picks) * 4u;
  cnt = metal::min(4u, R - r0);
  for (uint m = 0u; m < cnt; m++) {
    g_rows[m] = r0 + m;
    g_slots[m] = uint(K);
  }
  const ulong at = ulong(row0);
  if (sgi == 0u) {
    w_ptr = (const device uint8_t*)sgw + at * in_w;
    s_ptr = sgs + at * in_g;
    b_ptr = sgb + at * in_g;
  } else {
    w_ptr = (const device uint8_t*)suw + at * in_w;
    s_ptr = sus + at * in_g;
    b_ptr = sub + at * in_g;
  }
}

if (cnt == 1u) {
  float rr[2];
  glm_dec_qmv2<T, H>(w_ptr, s_ptr, b_ptr, x + ulong(g_rows[0]) * ulong(H), lane, rr);
  if (sgi == 0u && lane == 0u) {
    tg_gate[0] = rr[0];
    tg_gate[1] = rr[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 1u && lane == 0u) {
    const uint col_k = is_shared ? uint(K) : (g_slots[0] % uint(K));
    const ulong dst = (ulong(g_rows[0]) * ulong(K + 1) + ulong(col_k)) * ulong(N) + ulong(row0);
    out[dst] = glm_dec_act<T>(tg_gate[0], rr[0]);
    out[dst + 1] = glm_dec_act<T>(tg_gate[1], rr[1]);
  }
} else if (cnt == 2u) {
  float rr[2][2];
  glm_dec_qmv2_mr<T, H, 2>(w_ptr, s_ptr, b_ptr, x, g_rows, lane, rr);
  if (sgi == 0u && lane == 0u) {
    for (int m = 0; m < 2; m++) {
      tg_gate[m * 2] = rr[m][0];
      tg_gate[m * 2 + 1] = rr[m][1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 1u && lane == 0u) {
    for (int m = 0; m < 2; m++) {
      const uint col_k = is_shared ? uint(K) : (g_slots[m] % uint(K));
      const ulong dst = (ulong(g_rows[m]) * ulong(K + 1) + ulong(col_k)) * ulong(N) + ulong(row0);
      out[dst] = glm_dec_act<T>(tg_gate[m * 2], rr[m][0]);
      out[dst + 1] = glm_dec_act<T>(tg_gate[m * 2 + 1], rr[m][1]);
    }
  }
} else if (cnt == 3u) {
  float rr[3][2];
  glm_dec_qmv2_mr<T, H, 3>(w_ptr, s_ptr, b_ptr, x, g_rows, lane, rr);
  if (sgi == 0u && lane == 0u) {
    for (int m = 0; m < 3; m++) {
      tg_gate[m * 2] = rr[m][0];
      tg_gate[m * 2 + 1] = rr[m][1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 1u && lane == 0u) {
    for (int m = 0; m < 3; m++) {
      const uint col_k = is_shared ? uint(K) : (g_slots[m] % uint(K));
      const ulong dst = (ulong(g_rows[m]) * ulong(K + 1) + ulong(col_k)) * ulong(N) + ulong(row0);
      out[dst] = glm_dec_act<T>(tg_gate[m * 2], rr[m][0]);
      out[dst + 1] = glm_dec_act<T>(tg_gate[m * 2 + 1], rr[m][1]);
    }
  }
} else {
  float rr[4][2];
  glm_dec_qmv2_mr<T, H, 4>(w_ptr, s_ptr, b_ptr, x, g_rows, lane, rr);
  if (sgi == 0u && lane == 0u) {
    for (int m = 0; m < 4; m++) {
      tg_gate[m * 2] = rr[m][0];
      tg_gate[m * 2 + 1] = rr[m][1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 1u && lane == 0u) {
    for (int m = 0; m < 4; m++) {
      const uint col_k = is_shared ? uint(K) : (g_slots[m] % uint(K));
      const ulong dst = (ulong(g_rows[m]) * ulong(K + 1) + ulong(col_k)) * ulong(N) + ulong(row0);
      out[dst] = glm_dec_act<T>(tg_gate[m * 2], rr[m][0]);
      out[dst + 1] = glm_dec_act<T>(tg_gate[m * 2 + 1], rr[m][1]);
    }
  }
}