// The selection's K kept scores, compacted: threadgroup `b` of 1024 threads writes its block's scores above the
// threshold key and its last `plan` [2 b + 1] scores at it to `out` from slot `plan` [2 b], each as (order key << 32
// | index); a thread holds params[1] / 1024 consecutive scores. Every slot of `out` [K] is written once.
const uint n = uint(params[0]);
const uint run = uint(params[1]) / 1024u;
const uint T = uint(params[3]);
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint blk = threadgroup_position_in_grid.x;
threadgroup uint psum[32];
const uint thr = plan[2u * T];
const uint keep = plan[2u * blk + 1u];
const uint i0 = (blk * 1024u + tid) * run;
uint ties = 0u, gt = 0u;
for (uint j = 0u; j < run && i0 + j < n; ++j) {
  const uint kv = glm_sel_key(s[i0 + j]);
  ties += kv == thr ? 1u : 0u;
  gt += kv > thr ? 1u : 0u;
}
const uint inc_t = simd_prefix_inclusive_sum(ties);
if (lane == 31u) psum[sg] = inc_t;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint upto = inc_t, total = 0u;
for (uint k = 0u; k < 32u; ++k) {
  if (k < sg) upto += psum[k];
  total += psum[k];
}
// The block's ties past this thread's run, then how many of the run's last ties are kept.
const uint after = total - upto;
const uint take = after < keep ? min(ties, keep - after) : 0u;
const uint m = gt + take;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint inc_m = simd_prefix_inclusive_sum(m);
if (lane == 31u) psum[sg] = inc_m;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint at = plan[2u * blk] + inc_m - m;
for (uint k = 0u; k < sg; ++k) at += psum[k];
uint skip = ties - take;
for (uint j = 0u; j < run && i0 + j < n; ++j) {
  const uint kv = glm_sel_key(s[i0 + j]);
  bool kept = kv > thr;
  if (kv == thr) {
    if (skip > 0u) skip--;
    else kept = true;
  }
  if (kept && at < uint(K)) out[at++] = (ulong(kv) << 32) | ulong(i0 + j);
}
