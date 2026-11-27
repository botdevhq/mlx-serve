// Routed-only 1-row split-SG expert-major gate + up + SwiGLU for MTP draft layer (direct expert id indexing).
// TG = 64 (SG 0 = gate, SG 1 = up) per (slot, 4 intermediate rows). Launch: grid (64 * (N / 4) * K, 1, 1), tg (64, 1, 1).
// `out` [K, N].
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint tg_id = threadgroup_position_in_grid.x;
constexpr uint per = uint(N) / 4u;
const uint slot = tg_id / per;
const uint row0 = (tg_id % per) * 4u;
if (slot >= uint(K)) return;
constexpr ulong in_w = H / 2, in_g = H / 64;
const ulong e = ulong(inds[slot]);
const ulong at = e * ulong(N) + ulong(row0);
const device uint8_t* w_ptr = (sgi == 0u) ? ((const device uint8_t*)gw + at * in_w) : ((const device uint8_t*)uw + at * in_w);
const device T* s_ptr = (sgi == 0u) ? (gs + at * in_g) : (us + at * in_g);
const device T* b_ptr = (sgi == 0u) ? (gb + at * in_g) : (ub + at * in_g);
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
