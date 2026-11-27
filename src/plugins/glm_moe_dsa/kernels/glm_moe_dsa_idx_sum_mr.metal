// Multi-row bit-exact indexer head sum for R = 1..8 rows over batched `s` [K=32, R, L] (f32) and `w` [R, K=32] (f32).
// Matches `glm_moe_dsa_idx_sum` bit for bit (each lane one head, ReLU, multiply, +0.0f, simd_sum) with causal masking
// (c >= start + r + 1 -> -INFINITY). params[0..2]: L (nkeys), R (rows), start.
// Launch: grid (32 * ((L + 3) / 4), R, 1), threadgroup (1024, 1, 1). Output `out` [1, R, L] (f32).
const uint n = uint(params[0]);
const uint R = uint(params[1]);
const uint start = uint(params[2]);
const uint lane = thread_index_in_simdgroup;
const uint c0 = (thread_position_in_grid.x / 32u) * 4u;
const uint r = thread_position_in_grid.y;
if (c0 >= n || r >= R) return;
const uint seen = start + r + 1u;
const device float* row = s + (ulong(lane) * ulong(R) + ulong(r)) * ulong(n) + c0;
const float wh = w[ulong(r) * ulong(K) + ulong(lane)];
device float* dst = out + ulong(r) * ulong(n) + c0;
for (uint i = 0u; i < 4u && c0 + i < n; ++i) {
  float x = row[i];
  x = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
  x = x * wh;
  x = x + 0.0f;
  const float t = simd_sum(x);
  if (lane == 0u) dst[i] = (c0 + i < seen) ? t : -INFINITY;
}
