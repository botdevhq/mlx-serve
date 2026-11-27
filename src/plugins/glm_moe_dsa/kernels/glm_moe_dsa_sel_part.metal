// One level of the selection's radix select over the scores' order key, 8 bits a level from the top (params[2]: 0
// to 3), across threadgroups of 1024 threads, each a block of params[1] consecutive scores (T = params[3] blocks). A
// block counts its scores under the prefix the levels above fixed (`prev`: the level above's counts and state, unread
// at level 0): `out` [257 b + d] those whose digit is d or more, `out` [257 b + 256] its scores above the prefix;
// `out` [257 T, 257 T + 2) the prefix and the scores still to take under it.
const uint n = uint(params[0]);
const uint run = uint(params[1]) / 1024u;
const uint level = uint(params[2]);
const uint T = uint(params[3]);
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint blk = threadgroup_position_in_grid.x;
threadgroup atomic_uint g[257];
threadgroup atomic_uint h[257];
threadgroup uint psum[32];
threadgroup uint st[2];
const uint shift = 24u - 8u * level;
uint prefix = 0u, mask = 0u, need = uint(K);
if (level > 0u) {
  const uint2 r = glm_sel_digit(prev, T, tid, g, st);
  prefix = prev[ulong(T) * 257ul] | (r.x << (shift + 8u));
  mask = 0xffffffffu << (shift + 8u);
  need = prev[ulong(T) * 257ul + 1ul] - r.y;
}
if (tid < 257u) atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint i0 = (blk * 1024u + tid) * run;
uint above = 0u;
for (uint j = 0u; j < run && i0 + j < n; ++j) {
  const uint kv = glm_sel_key(s[i0 + j]);
  const uint hi = kv & mask;
  if (hi > prefix) above++;
  else if (hi == prefix) atomic_fetch_add_explicit(&h[(kv >> shift) & 0xffu], 1u, memory_order_relaxed);
}
if (above > 0u) atomic_fetch_add_explicit(&h[256], above, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
// Thread t < 256 holds digit 255 - t: its inclusive sum from the top digit down.
const uint c = tid < 256u ? atomic_load_explicit(&h[255u - tid], memory_order_relaxed) : 0u;
const uint inc = simd_prefix_inclusive_sum(c);
if (lane == 31u) psum[sg] = inc;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint upto = inc;
for (uint k = 0u; k < sg; ++k) upto += psum[k];
const ulong at = ulong(blk) * 257ul;
if (tid < 256u) out[at + 255ul - tid] = upto;
if (tid == 256u) out[at + 256ul] = atomic_load_explicit(&h[256], memory_order_relaxed);
if (blk == 0u && tid < 8u) out[ulong(T) * 257ul + tid] = tid == 0u ? prefix : (tid == 1u ? need : 0u);
