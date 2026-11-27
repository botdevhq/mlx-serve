// The indexer's head sum of one decode row: `out` [c] = sum over the K = 32 heads of max(s[h, c], 0) * w[h], as the op
// chain's Maximum, Multiply and column Sum round it (each lane one head, the reduce's first add of zero kept, the
// heads summed by simd_sum); one simdgroup per four keys. `s` [K, n] f32, `w` [K] f32, n = params[0].
const uint n = uint(params[0]);
const uint lane = thread_index_in_simdgroup;
const uint c0 = (thread_position_in_grid.x / 32u) * 4u;
if (c0 >= n) return;
const device float* row = s + ulong(lane) * ulong(n) + c0;
const float wh = w[lane];
for (uint i = 0u; i < 4u && c0 + i < n; ++i) {
  float x = row[i];
  x = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
  x = x * wh;
  x = x + 0.0f;
  const float t = simd_sum(x);
  if (lane == 0u) out[c0 + i] = t;
}
