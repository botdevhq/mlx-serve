// The selection's plan, one threadgroup of 1024 threads over `counts` (the last level's block counts, T = params[3]
// blocks, T <= 1024): the threshold key (the K-th largest order key) and, per block b, `out` [2 b] the output slot of
// its first kept score and `out` [2 b + 1] how many of its scores at the threshold it keeps (its last ones: ties go
// to the highest indices); `out` [2 T] the threshold key.
const uint T = uint(params[3]);
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
threadgroup atomic_uint g[257];
threadgroup uint psum[32];
threadgroup uint st[2];
const uint2 r = glm_sel_digit(counts, T, tid, g, st);
const uint digit = r.x;
const uint left = counts[ulong(T) * 257ul + 1ul] - r.y;
// Thread j holds block T - 1 - j: its scores at the threshold and above it.
uint tie = 0u, gt = 0u;
if (tid < T) {
  const ulong at = ulong(T - 1u - tid) * 257ul;
  const uint over = digit < 255u ? counts[at + digit + 1ul] : 0u;
  tie = counts[at + digit] - over;
  gt = counts[at + 256ul] + over;
}
const uint inc_t = simd_prefix_inclusive_sum(tie);
if (lane == 31u) psum[sg] = inc_t;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint after = inc_t - tie;
for (uint k = 0u; k < sg; ++k) after += psum[k];
const uint keep = after < left ? min(tie, left - after) : 0u;
const uint m = gt + keep;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint inc_m = simd_prefix_inclusive_sum(m);
if (lane == 31u) psum[sg] = inc_m;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint upto = inc_m;
for (uint k = 0u; k < sg; ++k) upto += psum[k];
if (tid < T) {
  const uint b = T - 1u - tid;
  out[2u * b] = uint(K) - upto;
  out[2u * b + 1u] = keep;
}
if (tid < 8u) out[2u * T + tid] = tid == 0u ? (counts[ulong(T) * 257ul] | digit) : 0u;
