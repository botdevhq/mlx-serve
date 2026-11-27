// dec_ffn_in, launch 2 split (`--fusion ffnpost3`), main: the mix slices (dec_ffn_in_post.metal's mix threadgroups, line
// for line) and the router's scores from the staged h2 (its router threadgroups' dot in the same order, h2 read from
// device memory instead of threadgroup memory). Partials and scores are plain stores: the tail launch reads them.
constexpr int MIX = (2 + HC) * HC;
constexpr int PL = MIX + 1;
constexpr int NC = D / 512;
constexpr int W = D / P;
const int tg = int(threadgroup_position_in_grid.x);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float red[16 * RG];
if (tg < P) {
  const int d = tg * W + 4 * int(lane);
  const int m0 = sg * (MIX / 8);
  float4 f[MIX / 8][HC];
  for (int a = 0; a < MIX / 8; ++a) for (int i = 0; i < HC; ++i)
    f[a][i] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
  constexpr int RM = R < 3 ? R : 3;
  #pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < R; r0 += RM) {
    float xs[RM][HC * 4];
    for (int rr = 0; rr < RM; ++rr) if (r0 + rr < R) for (int i = 0; i < HC; ++i) {
      const uint2 v = *(const device uint2*)(x1 + ((size_t)(r0 + rr) * HC + i) * D + d);
      xs[rr][4 * i + 0] = as_type<float>(v.x << 16);
      xs[rr][4 * i + 1] = as_type<float>(v.x & 0xffff0000u);
      xs[rr][4 * i + 2] = as_type<float>(v.y << 16);
      xs[rr][4 * i + 3] = as_type<float>(v.y & 0xffff0000u);
    }
    for (int rr = 0; rr < RM; ++rr) if (r0 + rr < R) {
      float dd[MIX / 8] = {0.0f, 0.0f, 0.0f};
      float s2 = 0.0f;
      for (int k = 0; k < HC * 4; ++k) {
        const float v = xs[rr][k];
        s2 = metal::fma(v, v, s2);
        for (int a = 0; a < MIX / 8; ++a) dd[a] = metal::fma(v, f[a][k / 4][k % 4], dd[a]);
      }
      for (int a = 0; a < MIX / 8; ++a) {
        const float t = metal::simd_sum(dd[a]);
        if (lane == 0) parts[((size_t)(r0 + rr) * P + tg) * PL + m0 + a] = t;
      }
      if (sg == 0) {
        const float t = metal::simd_sum(s2);
        if (lane == 0) parts[((size_t)(r0 + rr) * P + tg) * PL + MIX] = t;
      }
    }
  }
} else {
  const int rt = tg - P;
  const int gi = rt % G;
  const int r0 = (rt / G) * RG;
  const int e = gi * 4 + sg / 2;
  const int half_c = (sg & 1) * NC;
  uint4 gw[NC];
  for (int c = 0; c < NC; ++c) gw[c] = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[(half_c + c) * 32 + lane] : uint4(0u);
  float acc[RG];
  for (int rr = 0; rr < RG; ++rr) acc[rr] = 0.0f;
  for (int c = 0; c < NC; ++c) {
    const uint gv[4] = {gw[c].x, gw[c].y, gw[c].z, gw[c].w};
    for (int rr = 0; rr < RG; ++rr) {
      // a row past R reads row 0 (its sum is never stored), as the threadgroup copy's stale rows were never read
      const int row = r0 + rr < R ? r0 + rr : 0;
      const uint4 hx = ((const device uint4*)(h2 + (size_t)row * D))[(half_c + c) * 32 + lane];
      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
      for (int i = 0; i < 4; ++i) {
        acc[rr] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[rr]);
        acc[rr] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[rr]);
      }
    }
  }
  for (int rr = 0; rr < RG; ++rr) {
    const float t = metal::simd_sum(acc[rr]);
    if (lane == 0) red[8 * RG + sg * RG + rr] = t;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (lane == 0 && (sg & 1) == 0 && e < E) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    const float z = red[8 * RG + sg * RG + rr] + red[8 * RG + (sg + 1) * RG + rr];
    const float y = metal::exp(-metal::abs(z));
    const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
    logits[(size_t)(r0 + rr) * E + e] = metal::sqrt(metal::max(z, 0.0f) + lp);
  }
}
