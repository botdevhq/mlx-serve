// dec_hyb: the decode MoE of a hybrid layer (every routed expert resident in a hot mxfp4 bank or a cold ggml bank),
// on top of dec_moe_fp4_header.metal and the cold type's GGUF decoders. Each pick runs its own bank's dot; the
// branch is uniform in a simdgroup (one simdgroup a pick).

// The gate (acc[0]) and up (acc[1]) sums of row `row` of the hot bank against `x`: `dec_fp4_up_routed` with the up
// rows in their own array (the hybrid's hot bank keeps gate and up apart), so the same operations in the same order.
template <int K, typename T>
inline void dec_hyb_fp4_up(const device uint32_t* wg, const device uint8_t* sg, const device uint32_t* wu, const device uint8_t* su, size_t row_g, size_t row_u, const device T* x, uint lane, thread float (&acc)[2]) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* w0 = (const device uint4*)(wg + row_g * KW) + lane;
  const device uint4* w1 = (const device uint4*)(wu + row_u * KW) + lane;
  const device uint8_t* s0 = sg + row_g * KG + lane;
  const device uint8_t* s1 = su + row_u * KG + lane;
  acc[0] = acc[1] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
    const float f0 = dec_fp4_scale(uint(s0[32 * k])), f1 = dec_fp4_scale(uint(s1[32 * k]));
    const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
    acc[0] = fma(f0, dec_fp4_dot(q0, xu), acc[0]);
    acc[1] = fma(f1, dec_fp4_dot(q1, xu), acc[1]);
  }
  acc[0] = simd_sum(acc[0]);
  acc[1] = simd_sum(acc[1]);
}

// The dots of NR rows' unit codes `q[i]` (32 codes each) against one unit of activations at `x` (bf16), the
// activations decoded once for all NR rows: `dec_fp4_dot` per row, same order.
template <int NR>
inline void dec_hyb_fp4_dots(thread const uint4* q, const device uint4* x, thread float* d) {
#pragma unroll
  for (int i = 0; i < NR; ++i) d[i] = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 xq = x[c];
    const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      float wv[8];
      dec_hyb_fp4_word(q[i][c], wv);
#pragma unroll
      for (int e = 0; e < 8; ++e) d[i] = fma(xf[e], wv[e], d[i]);
    }
  }
}

// `dec_hyb_fp4_up` with gate and up read against one decode of the unit's activations.
template <int K, typename T>
inline void dec_hyb_fp4_up_bw(const device uint32_t* wg, const device uint8_t* sg, const device uint32_t* wu, const device uint8_t* su, size_t row_g, size_t row_u, const device T* x, uint lane, thread float (&acc)[2]) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* w0 = (const device uint4*)(wg + row_g * KW) + lane;
  const device uint4* w1 = (const device uint4*)(wu + row_u * KW) + lane;
  const device uint8_t* s0 = sg + row_g * KG + lane;
  const device uint8_t* s1 = su + row_u * KG + lane;
  acc[0] = acc[1] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    const uint4 q[2] = {w0[32 * k], w1[32 * k]};
    const float f0 = dec_fp4_scale(uint(s0[32 * k])), f1 = dec_fp4_scale(uint(s1[32 * k]));
    float d[2];
    dec_hyb_fp4_dots<2>(q, (const device uint4*)x + (32 * k + lane) * 4, d);
    acc[0] = fma(f0, d[0], acc[0]);
    acc[1] = fma(f1, d[1], acc[1]);
  }
  acc[0] = simd_sum(acc[0]);
  acc[1] = simd_sum(acc[1]);
}

// `dec_fp4_down_routed` over the word decode.
template <int K, typename T>
inline float dec_hyb_fp4_down_bw(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, uint first, uint step) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(w + row * (K / 8));
  const device uint8_t* sp = sc + row * (K / 32);
  float acc = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q[1] = {wp[u]};
    float d[1];
    dec_hyb_fp4_dots<1>(q, (const device uint4*)x + u * 4, d);
    acc = fma(dec_fp4_scale(uint(sp[u])), d[0], acc);
  }
  return acc;
}

// 128-bit ballot helpers for PICKS <= 128 slots (`R = 2..16`, `TOPK = 6` -> 96 picks).
inline uint dec_hyb_pop128(ulong lo, ulong hi) {
  return popcount(uint(lo)) + popcount(uint(lo >> 32)) + popcount(uint(hi)) + popcount(uint(hi >> 32));
}

inline uint dec_hyb_ctz128(ulong lo, ulong hi) {
  if (lo != 0ul) {
    const uint w = uint(lo);
    return w != 0u ? ctz(w) : (32u + ctz(uint(lo >> 32)));
  }
  const uint w = uint(hi);
  return 64u + (w != 0u ? ctz(w) : (32u + ctz(uint(hi >> 32))));
}

inline void dec_hyb_clear_lsb128(thread ulong& lo, thread ulong& hi) {
  if (lo != 0ul) lo &= lo - 1ul;
  else hi &= hi - 1ul;
}

inline void dec_hyb_prev_mask128(ulong m_lo, ulong m_hi, uint pick, thread ulong& p_lo, thread ulong& p_hi) {
  if (pick < 64u) {
    p_lo = m_lo & ((1ul << pick) - 1ul);
    p_hi = 0ul;
  } else {
    p_lo = m_lo;
    p_hi = m_hi & ((1ul << (pick - 64u)) - 1ul);
  }
}

// 128-bit ballot over PICKS <= 128 slots for colliding hot-bank physical rows.
// The first slot of each group of up to MAX_G occurrences returns count > 0 and fills picks[0..count-1];
// every non-leader returns 0. Handles aliased expert IDs (same physical rowof) and repeated picks (> MAX_G
// splits cleanly into disjoint MAX_G-sized groups).
template <int PICKS, int MAX_G>
inline uint dec_hyb_ballot_hot(const device uint32_t* inds, const device uint32_t* rowof,
                               uint pick, uint target_row, uint lane, thread uint (&picks)[MAX_G]) {
  const uint m0 = uint(static_cast<simd_vote::vote_t>(
      simd_ballot(lane < uint(PICKS) && rowof[inds[lane]] == target_row)));
  uint m1 = 0u, m2 = 0u, m3 = 0u;
  if constexpr (PICKS > 32) {
    const uint p = lane + 32u;
    m1 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && rowof[inds[p]] == target_row)));
  }
  if constexpr (PICKS > 64) {
    const uint p = lane + 64u;
    m2 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && rowof[inds[p]] == target_row)));
  }
  if constexpr (PICKS > 96) {
    const uint p = lane + 96u;
    m3 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && rowof[inds[p]] == target_row)));
  }
  const ulong mask_lo = ulong(m0) | (ulong(m1) << 32);
  const ulong mask_hi = ulong(m2) | (ulong(m3) << 32);
  ulong prev_lo, prev_hi;
  dec_hyb_prev_mask128(mask_lo, mask_hi, pick, prev_lo, prev_hi);
  const uint prev_count = dec_hyb_pop128(prev_lo, prev_hi);
  if (prev_count % uint(MAX_G) != 0u) return 0u;
  ulong rest_lo = mask_lo & ~prev_lo;
  ulong rest_hi = mask_hi & ~prev_hi;
  const uint rest_count = dec_hyb_pop128(rest_lo, rest_hi);
  const uint count = min(uint(MAX_G), rest_count);
  for (uint i = 0u; i < count; ++i) {
    picks[i] = dec_hyb_ctz128(rest_lo, rest_hi);
    dec_hyb_clear_lsb128(rest_lo, rest_hi);
  }
  return count;
}

template <int PICKS, int MAX_G>
inline uint dec_hyb_ballot_mixed(const device uint32_t* inds, const device uint32_t* bank, const device uint32_t* rowof,
                                 uint pick, uint target_row, uint lane, thread uint (&picks)[MAX_G]) {
  const uint m0 = uint(static_cast<simd_vote::vote_t>(
      simd_ballot(lane < uint(PICKS) && bank[inds[lane]] == 0u && rowof[inds[lane]] == target_row)));
  uint m1 = 0u, m2 = 0u, m3 = 0u;
  if constexpr (PICKS > 32) {
    const uint p = lane + 32u;
    m1 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && bank[inds[p]] == 0u && rowof[inds[p]] == target_row)));
  }
  if constexpr (PICKS > 64) {
    const uint p = lane + 64u;
    m2 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && bank[inds[p]] == 0u && rowof[inds[p]] == target_row)));
  }
  if constexpr (PICKS > 96) {
    const uint p = lane + 96u;
    m3 = uint(static_cast<simd_vote::vote_t>(
        simd_ballot(p < uint(PICKS) && bank[inds[p]] == 0u && rowof[inds[p]] == target_row)));
  }
  const ulong mask_lo = ulong(m0) | (ulong(m1) << 32);
  const ulong mask_hi = ulong(m2) | (ulong(m3) << 32);
  ulong prev_lo, prev_hi;
  dec_hyb_prev_mask128(mask_lo, mask_hi, pick, prev_lo, prev_hi);
  const uint prev_count = dec_hyb_pop128(prev_lo, prev_hi);
  if (prev_count % uint(MAX_G) != 0u) return 0u;
  ulong rest_lo = mask_lo & ~prev_lo;
  ulong rest_hi = mask_hi & ~prev_hi;
  const uint rest_count = dec_hyb_pop128(rest_lo, rest_hi);
  const uint count = min(uint(MAX_G), rest_count);
  for (uint i = 0u; i < count; ++i) {
    picks[i] = dec_hyb_ctz128(rest_lo, rest_hi);
    dec_hyb_clear_lsb128(rest_lo, rest_hi);
  }
  return count;
}

// Register-slim MXFP8 shared gate/up over a chunk of NR <= 8 rows starting at r_base: bit-identical to `dec_up_shared`.
template <int NR, int R, int K, int N, typename T>
inline void dec_hyb_up_shared_chunk(const device uint32_t* sw, const device uint8_t* ss, uint n,
                                    const device T* x, uint lane, int r_base, thread float (&acc)[R][2]) {
  constexpr uint KWS = K / 4, KGS = K / 32, UPL = K / 1024;
  for (int wr = 0; wr < 2; ++wr) {
    const size_t wbase = size_t(n + uint(wr) * uint(N)) * KWS + lane * 8;
    const size_t sbase = size_t(n + uint(wr) * uint(N)) * KGS + lane;
    float a[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) a[r] = 0.0f;
#pragma unroll
    for (uint k = 0; k < UPL; ++k) {
      const uint e = uint(ss[sbase + 32 * k]);
      const float f = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
      const device uint2* qp = (const device uint2*)(sw + wbase + size_t(k) * 256);
      float dq[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) dq[r] = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 q = qp[c];
        const float4 w0 = dec_up_e4m3x4(q.x), w1 = dec_up_e4m3x4(q.y);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const uint4 xq = ((const device uint4*)(x + size_t(r_base + r) * K))[(32 * k + lane) * 4 + c];
          const float xf[8] = {
              dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
              dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
          float d = dq[r];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            d = fma(xf[i], w0[i], d);
            d = fma(xf[4 + i], w1[i], d);
          }
          dq[r] = d;
        }
      }
#pragma unroll
      for (int r = 0; r < NR; ++r) a[r] = fma(f, dq[r], a[r]);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r_base + r][wr] = simd_sum(a[r]);
  }
}

// Register-slim MXFP8 shared gate/up over R rows: chunks into <= 8 rows so peak PSO registers stay low up to R=16.
template <int R, int K, int N, typename T>
inline void dec_hyb_up_shared_slim(const device uint32_t* sw, const device uint8_t* ss, uint n,
                                   const device T* x, uint lane, thread float (&acc)[R][2]) {
  if constexpr (R <= 8) {
    dec_hyb_up_shared_chunk<R, R, K, N, T>(sw, ss, n, x, lane, 0, acc);
  } else {
    dec_hyb_up_shared_chunk<8, R, K, N, T>(sw, ss, n, x, lane, 0, acc);
    dec_hyb_up_shared_chunk<R - 8, R, K, N, T>(sw, ss, n, x, lane, 8, acc);
  }
}

// Single projection (gate or up) of one hot MXFP4 row against M activation rows (`xoff` in uint4s).
// Used for M >= 5 so gate and up reuse accumulator registers and keep peak PSO registers low.
template <int K, int M, typename T>
inline void dec_hyb_dedup_up_proj(const device uint32_t* w, const device uint8_t* sc, size_t row,
                                  const device T* x, thread const uint* xoff, uint lane, thread float* acc) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* wp = (const device uint4*)(w + row * KW) + lane;
  const device uint8_t* sp = sc + row * KG + lane;
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    const uint4 q = wp[32 * k];
    const float f = dec_fp4_scale(uint(sp[32 * k]));
    const uint u4 = (32 * k + lane) * 4;
    float dot[M];
#pragma unroll
    for (int i = 0; i < M; ++i) dot[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float wv[8];
      dec_hyb_fp4_word(q[c], wv);
#pragma unroll
      for (int i = 0; i < M; ++i) {
        const uint4 xq = ((const device uint4*)x)[xoff[i] + u4 + c];
        const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) dot[i] = fma(xf[e], wv[e], dot[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i] = fma(f, dot[i], acc[i]);
  }
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = simd_sum(acc[i]);
}

// One hot gate+up output column for M colliding picks: reads and decodes each MXFP4 weight word once.
template <int K, int N, int TOPK, int M, typename T>
inline void dec_hyb_dedup_up_task(const device uint32_t* wg, const device uint8_t* sg,
                                  const device uint32_t* wu, const device uint8_t* su,
                                  size_t row_g, size_t row_u, const device T* x, thread const uint* picks,
                                  uint n_col, uint lane, const device float* wts, float limit,
                                  device T* out) {
  uint xrow[M], xoff[M];
#pragma unroll
  for (int i = 0; i < M; ++i) {
    xrow[i] = picks[i] / uint(TOPK);
    xoff[i] = xrow[i] * uint(K / 8);
  }
  if constexpr (M <= 4) {
    constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
    const device uint4* w0 = (const device uint4*)(wg + row_g * KW) + lane;
    const device uint4* w1 = (const device uint4*)(wu + row_u * KW) + lane;
    const device uint8_t* s0 = sg + row_g * KG + lane;
    const device uint8_t* s1 = su + row_u * KG + lane;
    float acc[M][2];
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const float f0 = dec_fp4_scale(uint(s0[32 * k])), f1 = dec_fp4_scale(uint(s1[32 * k]));
      const uint u4 = (32 * k + lane) * 4;
      float dot[M][2];
#pragma unroll
      for (int i = 0; i < M; ++i) dot[i][0] = dot[i][1] = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float g[8], v[8];
        dec_hyb_fp4_word(q0[c], g);
        dec_hyb_fp4_word(q1[c], v);
#pragma unroll
        for (int i = 0; i < M; ++i) {
          const uint4 xq = ((const device uint4*)x)[xoff[i] + u4 + c];
          const float xf[8] = {
              dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
              dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            dot[i][0] = fma(xf[e], g[e], dot[i][0]);
            dot[i][1] = fma(xf[e], v[e], dot[i][1]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < M; ++i) {
        acc[i][0] = fma(f0, dot[i][0], acc[i][0]);
        acc[i][1] = fma(f1, dot[i][1], acc[i][1]);
      }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) {
      const float gs = simd_sum(acc[i][0]), vs = simd_sum(acc[i][1]);
      if (lane == 0) {
        const uint s = picks[i];
        out[(xrow[i] * (TOPK + 1) + s % uint(TOPK)) * N + n_col] = dec_up_act<T>(gs, vs, limit, wts[s]);
      }
    }
  } else {
    float acc_g[M], acc_u[M];
    dec_hyb_dedup_up_proj<K, M, T>(wg, sg, row_g, x, xoff, lane, acc_g);
    dec_hyb_dedup_up_proj<K, M, T>(wu, su, row_u, x, xoff, lane, acc_u);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < M; ++i) {
        const uint s = picks[i];
        out[(xrow[i] * (TOPK + 1) + s % uint(TOPK)) * N + n_col] = dec_up_act<T>(acc_g[i], acc_u[i], limit, wts[s]);
      }
    }
  }
}

template <int K, int N, int TOPK, int R, typename T>
inline void dec_hyb_dedup_up_dispatch(const device uint32_t* wg, const device uint8_t* sg,
                                      const device uint32_t* wu, const device uint8_t* su,
                                      size_t row_g, size_t row_u, const device T* x, thread const uint* picks, uint count,
                                      uint n_col, uint lane, const device float* wts, float limit,
                                      device T* out) {
  if (count == 2u) {
    if constexpr (R >= 2) dec_hyb_dedup_up_task<K, N, TOPK, 2, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 3u) {
    if constexpr (R >= 3) dec_hyb_dedup_up_task<K, N, TOPK, 3, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 4u) {
    if constexpr (R >= 4) dec_hyb_dedup_up_task<K, N, TOPK, 4, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 5u) {
    if constexpr (R >= 5) dec_hyb_dedup_up_task<K, N, TOPK, 5, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 6u) {
    if constexpr (R >= 6) dec_hyb_dedup_up_task<K, N, TOPK, 6, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 7u) {
    if constexpr (R >= 7) dec_hyb_dedup_up_task<K, N, TOPK, 7, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  } else if (count == 8u) {
    if constexpr (R >= 8) dec_hyb_dedup_up_task<K, N, TOPK, 8, T>(wg, sg, wu, su, row_g, row_u, x, picks, n_col, lane, wts, limit, out);
  }
}

// One hot MXFP4 down column across M colliding picks (lowest M bits of `(rest_lo, rest_hi)`): reads and decodes each
// unit once, reduces each pick in exact `dec_hyb_down` lane order, and scatters to `part`.
template <int K, int TOPK, int NC, int M, typename T>
inline void dec_hyb_dedup_down_task(const device uint32_t* wd, const device uint8_t* sd, size_t row,
                                    const device T* x, ulong rest_lo, ulong rest_hi, uint lane,
                                    threadgroup float* part) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(wd + row * (K / 8));
  const device uint8_t* sp = sd + row * (K / 32);
  const uint first = lane / uint(NC);
  const uint step = 32u / uint(NC);
  uint xoff[M];
  {
    ulong t_lo = rest_lo, t_hi = rest_hi;
#pragma unroll
    for (int i = 0; i < M; ++i) {
      const uint s = dec_hyb_ctz128(t_lo, t_hi);
      dec_hyb_clear_lsb128(t_lo, t_hi);
      xoff[i] = ((s / uint(TOPK)) * uint(TOPK + 1) + (s % uint(TOPK))) * uint(K / 8);
    }
  }
  float acc[M];
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q = wp[u];
    const float sc = dec_fp4_scale(uint(sp[u]));
    float d[M];
#pragma unroll
    for (int i = 0; i < M; ++i) d[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float wv[8];
      dec_hyb_fp4_word(q[c], wv);
#pragma unroll
      for (int i = 0; i < M; ++i) {
        const uint4 xq = ((const device uint4*)x)[xoff[i] + u * 4 + c];
        const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) d[i] = fma(xf[e], wv[e], d[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i] = fma(sc, d[i], acc[i]);
  }
  ulong t_lo = rest_lo, t_hi = rest_hi;
#pragma unroll
  for (int i = 0; i < M; ++i) {
    const uint s = dec_hyb_ctz128(t_lo, t_hi);
    dec_hyb_clear_lsb128(t_lo, t_hi);
    float a = acc[i];
#pragma unroll
    for (uint sh = 16u; sh >= uint(NC); sh >>= 1) a += simd_shuffle_xor(a, sh);
    if (lane < uint(NC)) part[((s / uint(TOPK)) * uint(NC) + lane) * uint(TOPK + 1) + (s % uint(TOPK))] = a;
  }
}

template <int K, int TOPK, int NC, int MAX_G, typename T>
inline void dec_hyb_dedup_down_dispatch(const device uint32_t* wd, const device uint8_t* sd, size_t row,
                                        const device T* x, ulong rest_lo, ulong rest_hi, uint count, uint lane,
                                        threadgroup float* part) {
  if (count == 2u) {
    if constexpr (MAX_G >= 2) dec_hyb_dedup_down_task<K, TOPK, NC, 2, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 3u) {
    if constexpr (MAX_G >= 3) dec_hyb_dedup_down_task<K, TOPK, NC, 3, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 4u) {
    if constexpr (MAX_G >= 4) dec_hyb_dedup_down_task<K, TOPK, NC, 4, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 5u) {
    if constexpr (MAX_G >= 5) dec_hyb_dedup_down_task<K, TOPK, NC, 5, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 6u) {
    if constexpr (MAX_G >= 6) dec_hyb_dedup_down_task<K, TOPK, NC, 6, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 7u) {
    if constexpr (MAX_G >= 7) dec_hyb_dedup_down_task<K, TOPK, NC, 7, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  } else if (count == 8u) {
    if constexpr (MAX_G >= 8) dec_hyb_dedup_down_task<K, TOPK, NC, 8, T>(wd, sd, row, x, rest_lo, rest_hi, lane, part);
  }
}

// MXFP8 shared-down over NR <= 8 rows starting at r_base: exact same unit, interleaved word, FMA, scale, and
// simd_shuffle_xor order as `dec_fp4_down_shared`.
template <int NR, int K, int TOPK, int NC, typename T>
inline void dec_hyb_down_shared_chunk(const device uint32_t* sw, const device uint8_t* ss, size_t row,
                                      const device T* x, uint lane, int r_base, threadgroup float* part) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(sw + row * (K / 4));
  const device uint8_t* sp = ss + row * (K / 32);
  const uint first = lane / uint(NC);
  const uint step = 32u / uint(NC);
  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q0 = wp[2 * u], q1 = wp[2 * u + 1];
    const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float d[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) d[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4 a = dec_up_e4m3x4(qs[2 * c]), b = dec_up_e4m3x4(qs[2 * c + 1]);
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const uint xoff = (uint(r_base + r) * uint(TOPK + 1) + uint(TOPK)) * uint(K / 8);
        const uint4 xq = ((const device uint4*)x)[xoff + u * 4 + c];
        const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
        };
        float dr = d[r];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dr = fma(xf[i], a[i], dr);
          dr = fma(xf[4 + i], b[i], dr);
        }
        d[r] = dr;
      }
    }
    const uint e = uint(sp[u]);
    const float sc = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = fma(sc, d[r], acc[r]);
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    float v = acc[r];
#pragma unroll
    for (uint sh = 16u; sh >= uint(NC); sh >>= 1) v += simd_shuffle_xor(v, sh);
    if (lane < uint(NC)) part[(uint(r_base + r) * uint(NC) + lane) * uint(TOPK + 1) + uint(TOPK)] = v;
  }
}

// MXFP8 shared-down over all R rows: chunks into <= 8 rows so PSO register count stays low up to R=16.
template <int R, int K, int TOPK, int NC, typename T>
inline void dec_hyb_down_shared_rows(const device uint32_t* sw, const device uint8_t* ss, size_t row,
                                     const device T* x, uint lane, threadgroup float* part) {
  if constexpr (R <= 8) {
    dec_hyb_down_shared_chunk<R, K, TOPK, NC, T>(sw, ss, row, x, lane, 0, part);
  } else {
    dec_hyb_down_shared_chunk<8, K, TOPK, NC, T>(sw, ss, row, x, lane, 0, part);
    dec_hyb_down_shared_chunk<R - 8, K, TOPK, NC, T>(sw, ss, row, x, lane, 8, part);
  }
}
