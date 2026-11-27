// dec_ffn_in, launch 1: y = wo_b(oa) for R rows (mxfp8: e4m3 words, an e8m0 exponent per 32), then each output column's
// hc expand x1 = post * y + comb . x and the collapse hv = pre . x1. A simdgroup owns NR columns across the lanes' K slices.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tg = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int nb = tg * (NSG * NR) + int(sg) * NR;
constexpr int KW = K / 4, KG = K / 32, STEPS = K / 512;
if constexpr (STREAM == 2) {
  // --dec-attn-out-fast (wob): exact outer-i C=2 register-slim path for R=1..8 (bit-identical to STREAM 0/1).
  // Decodes 1 uint32 weight word per column at a time (8 weight regs instead of 32), eliminates wr[NR]/sr[NR],
  // acc[NR][R], and live sv[HC] across the K loop, reduces/stores each column pair immediately to ys, and
  // keeps total register pressure below the Apple GPU occupancy cliff across R=1..8 (eliminating the R=6..7 cliff).
  threadgroup float ys[R * NSG * NR];
  static_assert(sizeof(ys) <= 32768, "projection exceeds 32 KiB of threadgroup memory");
  constexpr int C = (NR >= 2 && (NR % 2) == 0) ? 2 : 1;
  for (int j = 0; j < NR; j += C) {
    const device uint4* wr0 = (const device uint4*)(w_q + (size_t)(nb + j) * KW);
    const device uchar* sr0 = scales + (size_t)(nb + j) * KG;
    const device uint4* wr1 = (C == 2) ? (const device uint4*)(w_q + (size_t)(nb + j + 1) * KW) : wr0;
    const device uchar* sr1 = (C == 2) ? (scales + (size_t)(nb + j + 1) * KG) : sr0;
    float acc0[R];
    float acc1[C == 2 ? R : 1];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      acc0[r] = 0.0f;
      if constexpr (C == 2) acc1[r] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (int s = 0; s < STEPS; ++s) {
      const uint4 q0 = wr0[s * 32 + lane];
      const uint e0 = uint(sr0[s * 16 + lane / 2]);
      const float sc0 = as_type<float>(e0 == 0u ? 0x400000u : (e0 << 23)) * 256.0f;
      uint4 q1 = uint4(0u);
      float sc1 = 0.0f;
      if constexpr (C == 2) {
        q1 = wr1[s * 32 + lane];
        const uint e1 = uint(sr1[s * 16 + lane / 2]);
        sc1 = as_type<float>(e1 == 0u ? 0x400000u : (e1 << 23)) * 256.0f;
      }
      float d0[R];
      float d1[C == 2 ? R : 1];
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        d0[r] = 0.0f;
        if constexpr (C == 2) d1[r] = 0.0f;
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 ev0 = mlxserve_e4m3x2(q0[i]), od0 = mlxserve_e4m3x2(q0[i] >> 8);
        const float4 wv0 = float4(ev0.x, od0.x, ev0.y, od0.y);
        float4 wv1 = float4(0.0f);
        if constexpr (C == 2) {
          const float2 ev1 = mlxserve_e4m3x2(q1[i]), od1 = mlxserve_e4m3x2(q1[i] >> 8);
          wv1 = float4(ev1.x, od1.x, ev1.y, od1.y);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          const device ushort4* xp = (const device ushort4*)(oa + uint(r * K + s * 512) + lane * 16);
          const float4 v = as_type<float4>(uint4(xp[i]) << 16);
          d0[r] = dsv41_wob_dot4(d0[r], v, wv0);
          if constexpr (C == 2) d1[r] = dsv41_wob_dot4(d1[r], v, wv1);
        }
      }
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        acc0[r] += d0[r] * sc0;
        if constexpr (C == 2) acc1[r] += d1[r] * sc1;
      }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = metal::simd_sum(acc0[r]);
      if (lane == 0) ys[r * (NSG * NR) + int(sg) * NR + j] = v;
    }
    if constexpr (C == 2) {
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        const float v = metal::simd_sum(acc1[r]);
        if (lane == 0) ys[r * (NSG * NR) + int(sg) * NR + j + 1] = v;
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  // The arrival counters of launch 2.
  if (tg == 0 && tid < 16) ctr[tid] = 0u;
  for (int it = tid; it < R * NSG * NR; it += NSG * 32) {
    const int r = it / (NSG * NR), c = it % (NSG * NR);
    const int n = tg * (NSG * NR) + c;
    float sv[HC];
    for (int j = 0; j < HC; ++j) sv[j] = float(x[((size_t)r * HC + j) * D + n]);
    const float yv = float(T(ys[it]));
    const auto po = spost + r * HC;
    const auto cb = scomb + r * HC * HC;
    const auto pr = spre + r * HC;
    float h = 0.0f;
    for (int i = 0; i < HC; ++i) {
      float a = 0.0f;
      for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], sv[j], a);
      const T o = T(metal::fma(po[i], yv, a));
      x1[((size_t)r * HC + i) * D + n] = o;
      h = metal::fma(pr[i], float(o), h);
    }
    hv[(size_t)r * D + n] = T(h);
  }
} else {
const device uint4* wr[NR];
const device uchar* sr[NR];
for (int j = 0; j < NR; ++j) {
  wr[j] = (const device uint4*)(w_q + (size_t)(nb + j) * KW);
  sr[j] = scales + (size_t)(nb + j) * KG;
}
// The epilogue's stream columns, loaded before the K loop.
float sv[HC];
if (tid < R * NSG * NR) {
  const int r = tid / (NSG * NR), c = tid % (NSG * NR);
  for (int j = 0; j < HC; ++j) sv[j] = float(x[((size_t)r * HC + j) * D + tg * (NSG * NR) + c]);
}
float acc[NR][R];
for (int j = 0; j < NR; ++j) for (int r = 0; r < R; ++r) acc[j][r] = 0.0f;
if constexpr (STREAM) {
  // Process one column or a pair. The pair reuses each activation load. Only
  // this slice is decoded; the following slice is in flight in packed form.
  constexpr int C = NR == 1 ? 1 : 2;
  for (int j = 0; j < NR; j += C) {
    uint4 next[C];
    uint exponent[C];
    for (int c = 0; c < C; ++c) {
      next[c] = wr[j + c][lane];
      exponent[c] = sr[j + c][lane / 2];
    }
    #pragma clang loop unroll(disable)
    for (int s = 0; s < STEPS; ++s) {
      float4 weights[C][4];
      float scale[C];
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        const uint4 q = next[c];
        const uint e = exponent[c];
        if (s + 1 < STEPS) {
          next[c] = wr[j + c][(s + 1) * 32 + lane];
          exponent[c] = sr[j + c][(s + 1) * 16 + lane / 2];
        }
        scale[c] = as_type<float>(e == 0u ? 0x400000u : e << 23) * 256.0f;
        dsv41_wob_decode(q, weights[c]);
      }
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        const device ushort4* xp = (const device ushort4*)(oa + r * K + s * 512 + lane * 16);
        float d[C] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 v = as_type<float4>(uint4(xp[i]) << 16);
          for (int c = 0; c < C; ++c) d[c] = dsv41_wob_dot4(d[c], v, weights[c][i]);
        }
        for (int c = 0; c < C; ++c) acc[j + c][r] += d[c] * scale[c];
      }
    }
  }
} else {
  for (int s0 = 0; s0 < STEPS; s0 += U) {
    uint4 q[U][NR];
    uint e[U][NR];
    for (int u = 0; u < U; ++u) for (int j = 0; j < NR; ++j) {
      q[u][j] = wr[j][(s0 + u) * 32 + lane];
      e[u][j] = uint(sr[j][(s0 + u) * 16 + lane / 2]);
    }
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      float wv[NR][16], sc[NR];
      for (int j = 0; j < NR; ++j) {
        // e8m0 as 2^(e - 127), times the 2^8 the e4m3 bit placement leaves out.
        sc[j] = as_type<float>(e[u][j] == 0u ? 0x400000u : (e[u][j] << 23)) * 256.0f;
        const uint words[4] = {q[u][j].x, q[u][j].y, q[u][j].z, q[u][j].w};
        for (int i = 0; i < 4; ++i) {
          const float2 lo = mlxserve_e4m3x2(words[i]);
          const float2 hi = mlxserve_e4m3x2(words[i] >> 8);
          wv[j][4 * i + 0] = lo.x;
          wv[j][4 * i + 1] = hi.x;
          wv[j][4 * i + 2] = lo.y;
          wv[j][4 * i + 3] = hi.y;
        }
      }
      for (int r = 0; r < R; ++r) {
        const device uint4* xp = (const device uint4*)(oa + (size_t)r * K) + s * 64 + lane * 2;
        const uint4 a = xp[0], b = xp[1];
        const uint wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float xf[16];
        for (int i = 0; i < 8; ++i) {
          xf[2 * i] = as_type<float>(wd[i] << 16);
          xf[2 * i + 1] = as_type<float>(wd[i] & 0xffff0000u);
        }
        for (int j = 0; j < NR; ++j) {
          float d = 0.0f;
          for (int i = 0; i < 16; ++i) d += xf[i] * wv[j][i];
          acc[j][r] += d * sc[j];
        }
      }
    }
  }
}
threadgroup float ys[R * NSG * NR];
static_assert(sizeof(ys) <= 32768, "projection exceeds 32 KiB of threadgroup memory");
for (int j = 0; j < NR; ++j) for (int r = 0; r < R; ++r) {
  const float v = metal::simd_sum(acc[j][r]);
  if (lane == 0) ys[r * (NSG * NR) + int(sg) * NR + j] = v;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
// The arrival counters of launch 2.
if (tg == 0 && tid < 16) ctr[tid] = 0u;
if (tid < R * NSG * NR) {
  const int r = tid / (NSG * NR), c = tid % (NSG * NR);
  const int n = tg * (NSG * NR) + c;
  const float yv = float(T(ys[tid]));
  const auto po = spost + r * HC;
  const auto cb = scomb + r * HC * HC;
  const auto pr = spre + r * HC;
  float h = 0.0f;
  for (int i = 0; i < HC; ++i) {
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], sv[j], a);
    const T o = T(metal::fma(po[i], yv, a));
    x1[((size_t)r * HC + i) * D + n] = o;
    h = metal::fma(pr[i], float(o), h);
  }
  hv[(size_t)r * D + n] = T(h);
}
}
