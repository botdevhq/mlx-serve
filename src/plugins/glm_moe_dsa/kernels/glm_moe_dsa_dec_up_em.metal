// glm_moe_dsa_dec_up in split-SG expert-major order: TG = 64 (2 simdgroups) per (slot, 4 intermediate rows).
// SG 0 streams ONLY gate (`gw/gs/gb`), SG 1 streams ONLY up (`uw/us/ub`), halving registers and eliminating
// 12-MB-apart DRAM bank alternation inside the K loop. One 16-byte threadgroup handoff + barrier at the end
// computes exact `glm_dec_act<T>(gate, up)`. Launch: grid (64 * (N / 4) * (K + 1), 1, 1), tg (64, 1, 1). `out` [K + 1, N].
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint tg_id = threadgroup_position_in_grid.x;
constexpr uint per = uint(N) / 4u;
const uint slot = tg_id / per;
const uint row0 = (tg_id % per) * 4u;
if (slot > uint(K)) return;
constexpr ulong in_w = H / 2, in_g = H / 64;
const device uint8_t* w_ptr;
const device T* s_ptr;
const device T* b_ptr;
if (slot < uint(K)) {
  const ulong e = ulong(lut[inds[slot]]);
  const ulong at = e * ulong(N) + ulong(row0);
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
float rr[4];
glm_dec_qmv4<T, H>(w_ptr, s_ptr, b_ptr, x, lane, rr);
threadgroup float tg_gate[4];
if (sgi == 0u && lane == 0u) {
  for (int row = 0; row < 4; row++) tg_gate[row] = rr[row];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi == 1u && lane == 0u) {
  const ulong dst = ulong(slot) * ulong(N) + ulong(row0);
  for (int row = 0; row < 4; row++) out[dst + row] = glm_dec_act<T>(tg_gate[row], rr[row]);
}
