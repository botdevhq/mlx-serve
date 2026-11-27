// dec_ffn_in, launch 2, `--fusion ffnr1` variant (the plain step's 1 row, and 2): launch 2 (dec_ffn_in_post.metal) with a
// shorter critical path and the same bits on every output. What differs, and why each is exact:
// - A router threadgroup loads its hv words and the norm weight's once, into registers, with the gate rows, before the
//   rms; the rms and h2 use those registers (launch 2 reads hv twice and the norm weight only after the rms barrier).
//   Same values, same arithmetic in the same order.
// - The tails' constants (the bias of the scores a thread will rank, the routed scale, the mixes' scale / base / eps)
//   are loaded before the device fence by every threadgroup, not after it by the last one. Same values.
// - The router tail's top K runs on every simdgroup: with SPR = 8 / R simdgroups a row, each takes a contiguous chunk of
//   the row's experts straight from the score atomics into registers (no threadgroup copy, no barrier before it) and
//   picks its chunk's top K in launch 2's rounds (largest biased value, the lowest index among equals); one simdgroup
//   a row then picks the row's top K from the SPR x K candidates by the same rule. The top K of a row under that total
//   order is inside the union of the chunks' top K, so the picks, their order, and the sum of their scores (added in
//   pick order from 0) are launch 2's. One exception, outside what the layer can produce: launch 2 reads out of bounds
//   when a row has fewer than K biased values above -inf (a -inf bias); this kernel then gives other garbage.
// - At SPR = 1 (R >= 4) the top K is launch 2's code.
// The mixes, their tail, the dots, the fence and the counters are launch 2's.
// V (bits) picks the parts for the ubench: 1 hv / norm weight once, 2 the tails' constants early, 4 the parallel top K.
// V & 8 is `--fusion ffnfast`, NOT bit-identical (rounding-level; the KL harness judges it): the score, the rms, the
// sigmoids, the softmax, the Sinkhorn split and the weights' division with metal::fast math (MLX compiles custom kernels in
// safe mode, where a division, exp, log, sqrt and rsqrt are several instructions each; the Sinkhorn split is 39 dependent
// rounds: ~8.6 of the mix half's ~23.6 us at 1 row on the M4 Pro, ~3 with fast math). V & 16 (ubench only; slower on the
// M4 from 3 rows) also sums the router's rms and dots in independent chains (2 and 4) combined at the end.
#define FX ((V & 8) != 0)
#define FC ((V & 16) != 0)
#define FDIV(a, b) (FX ? metal::fast::divide((a), (b)) : ((a) / (b)))
#define FEXP(a) (FX ? metal::fast::exp(a) : metal::exp(a))
constexpr int MIX = (2 + HC) * HC;
constexpr int PL = MIX + 1;
constexpr int NCH = D / 8;
constexpr int NC = D / 512;
constexpr int W = D / P;
constexpr int NRT = G * ((R + RG - 1) / RG);
constexpr int TH = RG * NCH * 4;
constexpr int T0 = TH + 16 * RG;
constexpr int T1 = R * PL;
constexpr int T2 = 2 * R * E;
constexpr int TGM = (T0 > T1 ? (T0 > T2 ? T0 : T2) : (T1 > T2 ? T1 : T2));
// The router tail: simdgroups a row, the experts a simdgroup ranks (a chunk), their words a lane, the candidates a row.
constexpr int SPR = (V & 4) != 0 && R <= 8 ? 8 / R : 1;
constexpr int CH = (E + SPR - 1) / SPR;
constexpr int NE = (CH + 31) / 32;
constexpr int NCAND = SPR * TOPK;
constexpr int NCL = (NCAND + 31) / 32;
// Launch 2's tail: the scores a thread copies.
constexpr int NB1 = (R * E + 255) / 256;
const int tg = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float4 tgm4[(TGM + 3) / 4];
threadgroup float* tgm = (threadgroup float*)tgm4;
threadgroup bool last;
device atomic_float* partsa = (device atomic_float*)parts;
device atomic_float* scorea = (device atomic_float*)logits;
const bool is_mix = tg < P;
// the tails' constants, loaded before the fence
float mc[3 * HC + 2];
float bb[SPR > 1 ? NE : NB1];
float scal0 = 0.0f;

if (is_mix) {
  const int d = tg * W + 4 * int(lane);
  const int m0 = sg * (MIX / 8);
  float4 f[MIX / 8][HC];
  for (int a = 0; a < MIX / 8; ++a) for (int i = 0; i < HC; ++i)
    f[a][i] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
  if ((V & 2) != 0 && sg == 0 && lane < 4 * R) {
    const int i = int(lane) % 4;
    mc[0] = scale[i];
    mc[1] = base[i];
    mc[2] = scale[HC + i];
    mc[3] = base[HC + i];
    for (int j = 0; j < HC; ++j) {
      mc[4 + 2 * j] = scale[2 * HC + i * HC + j];
      mc[5 + 2 * j] = base[2 * HC + i * HC + j];
    }
    mc[3 * HC] = eps[0];
    mc[3 * HC + 1] = eps[1];
  }
  // Up to three rows at once: their stream loads are all in flight before the first dot.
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
        if (lane == 0) atomic_store_explicit(partsa + ((size_t)(r0 + rr) * P + tg) * PL + m0 + a, t, metal::memory_order_relaxed);
      }
      if (sg == 0) {
        const float t = metal::simd_sum(s2);
        if (lane == 0) atomic_store_explicit(partsa + ((size_t)(r0 + rr) * P + tg) * PL + MIX, t, metal::memory_order_relaxed);
      }
    }
  }
} else {
  threadgroup uint4* h2s = (threadgroup uint4*)tgm4;
  // The sums of squares of each simdgroup's rows, then the two halves of each expert's dots.
  threadgroup float* red = tgm + TH;
  const int rt = tg - P;
  const int gi = rt % G;
  const int r0 = (rt / G) * RG;
  const int e = gi * 4 + sg / 2;
  const int half_c = (sg & 1) * NC;
  uint4 gw[NC];
  for (int c = 0; c < NC; ++c) gw[c] = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[(half_c + c) * 32 + lane] : uint4(0u);
  // hv and the norm weight's words of this thread, once
  uint4 hr[RG][3];
  uint4 wr[3];
  if ((V & 1) != 0) for (int j = 0; j < 3; ++j) {
    const int q = tid + 256 * j;
    if (q < NCH) {
      wr[j] = ((const device uint4*)w)[q];
      for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) hr[rr][j] = ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
    }
  }
  const float eps0 = eps[0];
  float ss[RG], sb[RG];
  for (int rr = 0; rr < RG; ++rr) ss[rr] = sb[rr] = 0.0f;
  for (int j = 0; j < 3; ++j) {
    const int q = tid + 256 * j;
    if (q < NCH) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
      const uint4 h = (V & 1) != 0 ? hr[rr][j] : ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
      const uint wd[4] = {h.x, h.y, h.z, h.w};
      for (int i = 0; i < 4; ++i) {
        const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
        ss[rr] = metal::fma(a, a, ss[rr]);
        if (FC) sb[rr] = metal::fma(b, b, sb[rr]);
        else ss[rr] = metal::fma(b, b, ss[rr]);
      }
    }
  }
  for (int rr = 0; rr < RG; ++rr) {
    const float t = metal::simd_sum(FC ? ss[rr] + sb[rr] : ss[rr]);
    if (lane == 0) red[sg * RG + rr] = t;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float inv[RG];
  for (int rr = 0; rr < RG; ++rr) {
    float tot = 0.0f;
    for (int g = 0; g < 8; ++g) tot += red[g * RG + rr];
    inv[rr] = FX ? metal::fast::rsqrt(tot / float(D) + eps0) : metal::precise::rsqrt(tot / float(D) + eps0);
  }
  for (int j = 0; j < 3; ++j) {
    const int q = tid + 256 * j;
    if (q < NCH) {
      const uint4 wq = (V & 1) != 0 ? wr[j] : ((const device uint4*)w)[q];
      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
      for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
        const uint4 h = (V & 1) != 0 ? hr[rr][j] : ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
        const uint wd[4] = {h.x, h.y, h.z, h.w};
        uint o[4];
        for (int i = 0; i < 4; ++i) {
          const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
          const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
          const T ha = T(wa * float(T(a * inv[rr]))), hb = T(wb * float(T(b * inv[rr])));
          o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
        }
        const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
        h2s[rr * NCH + q] = ov;
        if (q % G == gi) ((device uint4*)(h2 + (size_t)(r0 + rr) * D))[q] = ov;
      }
    }
  }
  // the router tail's constants (a thread's chunk words, or launch 2's copy loop's)
  if ((V & 2) != 0) scal0 = scal[0];
  if ((V & 2) == 0) {
  } else if (SPR > 1) {
    const int part = sg % SPR;
    for (int k = 0; k < NE; ++k) {
      const int ex = part * CH + int(lane) + 32 * k;
      bb[k] = (ex < (part + 1) * CH && ex < E) ? bias[ex] : 0.0f;
    }
  } else {
    for (int k = 0; k < NB1; ++k) {
      const int i = tid + 256 * k;
      bb[k] = i < R * E ? bias[i % E] : 0.0f;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float acc[RG], aq[RG][3];
  for (int rr = 0; rr < RG; ++rr) acc[rr] = aq[rr][0] = aq[rr][1] = aq[rr][2] = 0.0f;
  for (int c = 0; c < NC; ++c) {
    const uint gv[4] = {gw[c].x, gw[c].y, gw[c].z, gw[c].w};
    for (int rr = 0; rr < RG; ++rr) {
      const uint4 hx = h2s[rr * NCH + (half_c + c) * 32 + lane];
      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
      for (int i = 0; i < 4; ++i) {
        if (FC) {
          // four chains: low / high halves, even / odd chunks
          thread float& lo = (c & 1) ? aq[rr][1] : acc[rr];
          thread float& hi = (c & 1) ? aq[rr][2] : aq[rr][0];
          lo = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), lo);
          hi = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), hi);
        } else {
          acc[rr] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[rr]);
          acc[rr] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[rr]);
        }
      }
    }
  }
  for (int rr = 0; rr < RG; ++rr) {
    const float t = metal::simd_sum(FC ? (acc[rr] + aq[rr][0]) + (aq[rr][1] + aq[rr][2]) : acc[rr]);
    if (lane == 0) red[8 * RG + sg * RG + rr] = t;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (lane == 0 && (sg & 1) == 0 && e < E) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    // The sqrt-softplus score of the logit.
    const float z = red[8 * RG + sg * RG + rr] + red[8 * RG + (sg + 1) * RG + rr];
    const float y = FEXP(-metal::abs(z));
    const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - FDIV(y, 3.0f))) : (FX ? metal::fast::log(1.0f + y) : metal::log(1.0f + y));
    const float sc = FX ? metal::fast::sqrt(metal::max(z, 0.0f) + lp) : metal::sqrt(metal::max(z, 0.0f) + lp);
    atomic_store_explicit(scorea + (size_t)(r0 + rr) * E + e, sc, metal::memory_order_relaxed);
  }
}
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(metal::mem_flags::mem_device);
if (tid == 0) {
  const uint nt = is_mix ? uint(P) : uint(NRT);
  const uint old = atomic_fetch_add_explicit((device atomic_uint*)ctr + (is_mix ? 0 : 1), 1u, metal::memory_order_relaxed);
  last = ((old + 1u) % nt) == 0u;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!last) return;
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);

if (is_mix) {
  threadgroup float* zr = tgm;
  // A simdgroup reduces whole (row, mix) columns over the slices: lanes stride them, then a tree.
  #pragma clang loop unroll(disable)
  for (int pair = sg; pair < R * PL; pair += 8) {
    const int r = pair / PL, m = pair % PL;
    float v = 0.0f;
    for (int p = int(lane); p < P; p += 32) v += atomic_load_explicit(partsa + (r * P + p) * PL + m, metal::memory_order_relaxed);
    v = metal::simd_sum(v);
    if (lane == 0) zr[pair] = v;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  // The Sinkhorn split, a quad a row: lane i holds row i of the 4x4, so a row sum is in-lane and a column sum a quad_sum.
  if (sg == 0 && lane < 4 * R) {
    const int r = int(lane) / 4, i = int(lane) % 4;
    const threadgroup float* zz = zr + r * PL;
    if ((V & 2) == 0) {
      mc[0] = scale[i];
      mc[1] = base[i];
      mc[2] = scale[HC + i];
      mc[3] = base[HC + i];
      for (int j = 0; j < HC; ++j) {
        mc[4 + 2 * j] = scale[2 * HC + i * HC + j];
        mc[5 + 2 * j] = base[2 * HC + i * HC + j];
      }
      mc[3 * HC] = eps[0];
      mc[3 * HC + 1] = eps[1];
    }
    const float inv = FX ? metal::fast::rsqrt(zz[MIX] / float(HC * D) + mc[3 * HC]) : metal::precise::rsqrt(zz[MIX] / float(HC * D) + mc[3 * HC]);
    const float e1 = mc[3 * HC + 1];
    pre[r * HC + i] = FDIV(1.0f, 1.0f + FEXP(-(zz[i] * inv * mc[0] + mc[1]))) + e1;
    post[r * HC + i] = FDIV(2.0f, 1.0f + FEXP(-(zz[HC + i] * inv * mc[2] + mc[3])));
    float v[HC];
    float mx = -INFINITY;
    for (int j = 0; j < HC; ++j) {
      const int m = 2 * HC + i * HC + j;
      v[j] = zz[m] * inv * mc[4 + 2 * j] + mc[5 + 2 * j];
      mx = metal::max(mx, v[j]);
    }
    float sm = 0.0f;
    for (int j = 0; j < HC; ++j) {
      v[j] = FEXP(v[j] - mx);
      sm += v[j];
    }
    for (int j = 0; j < HC; ++j) v[j] = FDIV(v[j], sm) + e1;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      if (t % 2 == 0) {
        for (int j = 0; j < HC; ++j) v[j] = FDIV(v[j], metal::quad_sum(v[j]) + e1);
      } else {
        const float rs = v[0] + v[1] + v[2] + v[3];
        for (int j = 0; j < HC; ++j) v[j] = FDIV(v[j], rs + e1);
      }
    }
    *(device float4*)(comb + (r * HC + i) * HC) = float4(v[0], v[1], v[2], v[3]);
  }
} else if (SPR > 1) {
  // Each simdgroup's chunk: a row's experts [part * CH, (part + 1) * CH), lane-strided, straight from the atomics.
  threadgroup float* cv = tgm;
  threadgroup int* ce = (threadgroup int*)(tgm + R * NCAND);
  threadgroup float* cs = tgm + 2 * R * NCAND;
  const int r = sg / SPR, part = sg % SPR;
  if (r < R) {
    const int c0 = part * CH, c1 = metal::min((part + 1) * CH, E);
    float vs[NE], sv[NE];
    for (int k = 0; k < NE; ++k) {
      const int ex = c0 + int(lane) + 32 * k;
      if (ex < c1) {
        const float s = atomic_load_explicit(scorea + (size_t)r * E + ex, metal::memory_order_relaxed);
        const float b = s + ((V & 2) != 0 ? bb[k] : bias[ex]);
        sv[k] = s;
        vs[k] = b == b ? b : -3.4e38f;
      } else {
        sv[k] = 0.0f;
        vs[k] = -INFINITY;
      }
    }
    // the chunk's top K, launch 2's rounds over registers
    for (int t = 0; t < TOPK; ++t) {
      float bv = -INFINITY;
      int be = 0x7fffffff;
      for (int k = 0; k < NE; ++k) {
        const float x = vs[k];
        if (x > bv) { bv = x; be = c0 + int(lane) + 32 * k; }
      }
      const float gv = metal::simd_max(bv);
      const int pick = metal::simd_min(bv == gv ? be : 0x7fffffff);
      const int slot = r * NCAND + part * TOPK + t;
      for (int k = 0; k < NE; ++k) if (c0 + int(lane) + 32 * k == pick) {
        cv[slot] = vs[k];
        ce[slot] = pick;
        cs[slot] = sv[k];
        vs[k] = -INFINITY;
      }
      if (pick == 0x7fffffff && lane == 0) {
        cv[slot] = -INFINITY;
        ce[slot] = 0x7fffffff;
        cs[slot] = 0.0f;
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (r < R && part == 0) {
    float qv[NCL], qs[NCL];
    int qe[NCL];
    for (int k = 0; k < NCL; ++k) {
      const int c = int(lane) + 32 * k;
      qv[k] = c < NCAND ? cv[r * NCAND + c] : -INFINITY;
      qe[k] = c < NCAND ? ce[r * NCAND + c] : 0x7fffffff;
      qs[k] = c < NCAND ? cs[r * NCAND + c] : 0.0f;
    }
    float sum = 0.0f, mine_s = 0.0f;
    int mine_e = 0;
    for (int t = 0; t < TOPK; ++t) {
      // largest value, the lowest expert index among equals (launch 2's pick over the whole row)
      float bv = -INFINITY;
      int be = 0x7fffffff;
      for (int k = 0; k < NCL; ++k) {
        const float x = qv[k];
        if (x > bv || (x == bv && bv > -INFINITY && qe[k] < be)) { bv = x; be = qe[k]; }
      }
      const float gv = metal::simd_max(bv);
      const int pick = metal::simd_min(bv == gv ? be : 0x7fffffff);
      float s = 0.0f;
      bool own = false;
      for (int k = 0; k < NCL; ++k) if (qe[k] == pick && qv[k] > -INFINITY) { s = qs[k]; own = true; qv[k] = -INFINITY; }
      const uint owner = metal::simd_min(own ? lane : 32u);
      s = metal::simd_shuffle(s, ushort(owner < 32u ? owner : 0u));
      if (int(lane) == t) { mine_s = s; mine_e = pick; }
      sum += s;
    }
    if (lane < TOPK) {
      const float div = NORM ? sum + 1e-20f : 1.0f;
      idx[r * TOPK + lane] = uint(mine_e);
      wts[r * TOPK + lane] = FDIV(mine_s, div) * ((V & 2) != 0 ? scal0 : scal[0]);
    }
  }
} else {
  // Scores and their biased values in threadgroup memory; a NaN is the lowest pick (lowest index first) and weighs NaN.
  for (int k = 0; k < NB1; ++k) {
    const int i = tid + 256 * k;
    if (i < R * E) {
      const float s = atomic_load_explicit(scorea + i, metal::memory_order_relaxed);
      const float b = s + ((V & 2) != 0 ? bb[k] : bias[i % E]);
      tgm[i] = s;
      tgm[R * E + i] = b == b ? b : -3.4e38f;
    }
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
      wts[r * TOPK + lane] = FDIV(mine_s, div) * ((V & 2) != 0 ? scal0 : scal[0]);
    }
  }
}
