// dec_ffn_in, launch 2 split (`--fusion ffnpost3`), tail: one threadgroup of 256 threads does what the last mix and the
// last router threadgroup of dec_ffn_in_post.metal did, line for line: the slices' reduction into the Sinkhorn split, then
// each row's top TOPK of the scores. Plain loads: the main launch's stores are visible across launches.
constexpr int MIX = (2 + HC) * HC;
constexpr int PL = MIX + 1;
constexpr int T1 = R * PL;
constexpr int T2 = 2 * R * E;
constexpr int TGM = T1 > T2 ? T1 : T2;
const int tid = int(thread_index_in_threadgroup);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float4 tgm4[(TGM + 3) / 4];
threadgroup float* tgm = (threadgroup float*)tgm4;
{
  threadgroup float* zr = tgm;
  #pragma clang loop unroll(disable)
  for (int pair = sg; pair < R * PL; pair += 8) {
    const int r = pair / PL, m = pair % PL;
    float v = 0.0f;
    for (int p = int(lane); p < P; p += 32) v += parts[(r * P + p) * PL + m];
    v = metal::simd_sum(v);
    if (lane == 0) zr[pair] = v;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 4 * R) {
    const int r = int(lane) / 4, i = int(lane) % 4;
    const threadgroup float* zz = zr + r * PL;
    const float inv = metal::precise::rsqrt(zz[MIX] / float(HC * D) + eps[0]);
    const float e1 = eps[1];
    pre[r * HC + i] = 1.0f / (1.0f + metal::exp(-(zz[i] * inv * scale[i] + base[i]))) + e1;
    post[r * HC + i] = 2.0f / (1.0f + metal::exp(-(zz[HC + i] * inv * scale[HC + i] + base[HC + i])));
    float v[HC];
    float mx = -INFINITY;
    for (int j = 0; j < HC; ++j) {
      const int m = 2 * HC + i * HC + j;
      v[j] = zz[m] * inv * scale[m] + base[m];
      mx = metal::max(mx, v[j]);
    }
    float sm = 0.0f;
    for (int j = 0; j < HC; ++j) {
      v[j] = metal::exp(v[j] - mx);
      sm += v[j];
    }
    for (int j = 0; j < HC; ++j) v[j] = v[j] / sm + e1;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      if (t % 2 == 0) {
        for (int j = 0; j < HC; ++j) v[j] = v[j] / (metal::quad_sum(v[j]) + e1);
      } else {
        const float rs = v[0] + v[1] + v[2] + v[3];
        for (int j = 0; j < HC; ++j) v[j] = v[j] / (rs + e1);
      }
    }
    *(device float4*)(comb + (r * HC + i) * HC) = float4(v[0], v[1], v[2], v[3]);
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
{
  for (int i = tid; i < R * E; i += 256) {
    const float s = logits[i];
    const float b = s + bias[i % E];
    tgm[i] = s;
    tgm[R * E + i] = b == b ? b : -3.4e38f;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg < R) {
    const int r = sg;
    threadgroup float* vt = tgm + R * E + r * E;
    float sum = 0.0f, mine_s = 0.0f;
    int mine_e = 0;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < TOPK; ++t) {
      float bv = -INFINITY;
      int be = 0x7fffffff;
      for (int ex = int(lane); ex < E; ex += 32) {
        const float x = vt[ex];
        if (x > bv) { bv = x; be = ex; }
      }
      const float gv = metal::simd_max(bv);
      const int pick = metal::simd_min(bv == gv ? be : 0x7fffffff);
      const float s = tgm[r * E + pick];
      if (int(lane) == t) { mine_s = s; mine_e = pick; }
      if (lane == 0) vt[pick] = -INFINITY;
      sum += s;
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (lane < TOPK) {
      const float div = NORM ? sum + 1e-20f : 1.0f;
      idx[r * TOPK + lane] = uint(mine_e);
      wts[r * TOPK + lane] = mine_s / div * scal[0];
    }
  }
}
