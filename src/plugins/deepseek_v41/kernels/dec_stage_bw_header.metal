// A simdgroup ballots the picks for its expert. The first owner records up to five
// picks, including matches in different top-k positions. A sixth starts another group.
template <int PICKS, typename Indices>
inline uint stage_bw_picks(Indices inds, uint pick, uint lane, thread uint (&picks)[5]) {
  const uint expert = inds[pick];
  const bool match = lane < PICKS && inds[lane] == expert;
  const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(match)));
  const uint previous = mask & ((1u << pick) - 1u);
  if (popcount(previous) % 5 != 0) return 0;
  uint rest = mask & ~previous;
  const uint count = min(5u, popcount(rest));
  for (uint i = 0; i < count; ++i) {
    picks[i] = ctz(rest);
    rest &= rest - 1u;
  }
  return count;
}

// PROJ = 2 for gate/up, 1 for down. Each group of eight weights is decoded once
// and used for every source row. Keep the original unit boundaries and FMA order.
template <int K, int PROJ, int ROWS, bool FP8, typename T>
inline void stage_bw_dots(const device uint* w, const device uchar* scales,
                          size_t weight_row, uint projection_stride, const device T* x,
                          thread const uint* xrows, uint first, uint step,
                          thread float (&acc)[ROWS][PROJ]) {
  constexpr uint UNITS = K / 32;
  for (uint u = first; u < UNITS; u += step) {
    float dot[ROWS][PROJ] = {};
    for (uint word = 0; word < 4; ++word) {
      float weights[PROJ][8];
#pragma unroll
      for (uint j = 0; j < PROJ; ++j) {
        const size_t unit = (weight_row + j * projection_stride) * UNITS + u;
        if constexpr (FP8) {
          const uint2 q = ((const device uint2*)w)[unit * 4 + word];
          const float4 lo = dec_up_e4m3x4(q.x), hi = dec_up_e4m3x4(q.y);
#pragma unroll
          for (uint i = 0; i < 4; ++i) {
            weights[j][i] = lo[i];
            weights[j][4+i] = hi[i];
          }
        } else {
          dec_hyb_fp4_word(w[unit * 4 + word], weights[j]);
        }
      }
#pragma unroll
      for (uint r = 0; r < ROWS; ++r) {
        const uint4 xv = ((const device uint4*)x)[(xrows[r] * UNITS + u) * 4 + word];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
          // The existing shared-down reader interleaves the two four-byte halves.
          const uint k = FP8 ? (i / 2 + 4 * (i % 2)) : i;
          const float v = dec_up_bf(xv[k / 2], k);
#pragma unroll
          for (uint j = 0; j < PROJ; ++j) dot[r][j] = fma(v, weights[j][k], dot[r][j]);
        }
      }
    }
#pragma unroll
    for (uint j = 0; j < PROJ; ++j) {
      const uint e = scales[(weight_row + j * projection_stride) * UNITS + u];
      const float scale = FP8 ? as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.f : dec_fp4_scale(e);
#pragma unroll
      for (uint r = 0; r < ROWS; ++r) acc[r][j] = fma(scale, dot[r][j], acc[r][j]);
    }
  }
}

template <int K, int N, int TOPK, int ROWS, typename T, typename Weights>
inline void stage_bw_up(const device uint* w, const device uchar* scales, const device T* x,
                        Weights wts, device T* out, uint expert, uint col,
                        uint lane, thread const uint* picks, float limit) {
  uint rows[ROWS];
#pragma unroll
  for (uint i = 0; i < ROWS; ++i) rows[i] = picks[i] / TOPK;
  float acc[ROWS][2] = {};
  stage_bw_dots<K,2,ROWS,false>(w, scales, size_t(expert) * (2*N) + col, N, x, rows, lane, 32, acc);
#pragma unroll
  for (uint i = 0; i < ROWS; ++i) {
    const float g = simd_sum(acc[i][0]), v = simd_sum(acc[i][1]);
    if (lane == 0) out[(rows[i]*(TOPK+1) + picks[i]%TOPK)*N + col] = dec_up_act<T>(g,v,limit,wts[picks[i]]);
  }
}

// Store each pick's dot where the unchanged, pick-ordered HC combine will read it.
template <int K, int NC, int SLOTS, int ROWS, bool SHARED, typename T>
inline void stage_bw_down(const device uint* w, const device uchar* scales, const device T* x,
                          size_t weight_row, uint lane, thread const uint* slots, threadgroup float* part) {
  float acc[ROWS][1] = {};
  stage_bw_dots<K,1,ROWS,SHARED>(w, scales, weight_row, 0, x, slots, lane / NC, 32 / NC, acc);
#pragma unroll
  for (uint i = 0; i < ROWS; ++i) {
    float v = acc[i][0];
#pragma unroll
    for (uint o = 16; o >= NC; o >>= 1) v += simd_shuffle_xor(v, o);
    if (lane < NC) part[lane * SLOTS + slots[i]] = v;
  }
}
