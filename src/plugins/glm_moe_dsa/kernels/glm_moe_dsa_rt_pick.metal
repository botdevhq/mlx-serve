// The router's choice of one or more decode rows (grid.y = R) from their logits (`logits` [R, N] f32, `bias` [N] f32,
// `scale` [1] f32), as the op chain's sigmoid, correction bias, argpartition, take, sum, divide and scale give it.
// `inds` [R, K] int32, `wts` [R, K] f32. One threadgroup of N threads per row (32 <= N <= 1024, N a multiple of 32).
const uint e = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
const device float* row_logits = logits + size_t(row) * size_t(N);
device int* row_inds = inds + size_t(row) * size_t(K);
device float* row_wts = wts + size_t(row) * size_t(K);
threadgroup float sgm[N];
threadgroup float key[N];
threadgroup uint sel[K];
{
  const float l = row_logits[e];
  const float y = 1 / (1 + metal::precise::exp(metal::abs(l)));
  const float s = (l < 0) ? y : 1 - y;
  sgm[e] = s;
  key[e] = s + bias[e];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (e < 32u) {
  constexpr uint EPL = (N + 31) / 32;
  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) mine[i] = key[lane + 32 * i];
  for (uint r = 0; r < K; ++r) {
    float best = -INFINITY;
    uint bslot = 0;
    bool have = false;
    for (uint i = 0; i < EPL; ++i) {
      const float v = mine[i];
      if (!isnan(v) && (!have || v > best)) { best = v; bslot = i; have = true; }
    }
    const float gmax = simd_max(have ? best : -INFINITY);
    const uint cand = (have && best == gmax) ? lane + 32 * bslot : 0xFFFFFFFFu;
    const uint gidx = metal::min(simd_min(cand), uint(N - 1));
    if (gidx % 32 == lane) mine[gidx / 32] = NAN;
    if (lane == 0) sel[r] = gidx;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float wv = 0.0f;
  uint myidx = 0;
  if (lane < K) {
    myidx = sel[lane];
    wv = sgm[myidx];
  }
  float tot = 0.0f;
  for (uint j = 0; j < K; ++j) tot = simd_shuffle(wv, ushort(j)) + tot;
  if (lane < K) {
    wv = wv / tot;
    wv = wv * scale[0];
    row_inds[lane] = int(myidx);
    row_wts[lane] = wv;
  }
}
