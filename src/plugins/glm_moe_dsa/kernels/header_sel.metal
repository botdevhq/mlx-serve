// A score's order key: ascending as the scores compare, zeros of both signs equal.
inline uint glm_sel_key(float f) {
  uint u = as_type<uint>(f);
  if (f == 0.0f) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// The digit the scores still to take end in at one level, from its block counts: `counts` [257 b + d] block b's
// scores under the level's prefix whose digit is d or more, `counts` [257 T + 1] the scores to take among them.
// (digit, scores above it). Every thread of the threadgroup's 1024 calls it; `g` [257] and `st` [2] are the
// threadgroup's.
inline uint2 glm_sel_digit(const device uint* counts, uint T, uint tid, threadgroup atomic_uint* g, threadgroup uint* st) {
  if (tid < 257u) atomic_store_explicit(&g[tid], 0u, memory_order_relaxed);
  if (tid == 0u) { st[0] = 0u; st[1] = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = 0u;
  for (uint b = tid >> 8; b < T; b += 4u) c += counts[ulong(b) * 257ul + (tid & 255u)];
  if (c > 0u) atomic_fetch_add_explicit(&g[tid & 255u], c, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint need = counts[ulong(T) * 257ul + 1ul];
  if (tid < 256u) {
    const uint at = atomic_load_explicit(&g[tid], memory_order_relaxed);
    const uint over = atomic_load_explicit(&g[tid + 1u], memory_order_relaxed);
    if (at >= need && over < need) { st[0] = tid; st[1] = over; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return uint2(st[0], st[1]);
}
