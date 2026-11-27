// dec_wq_b_proj: Stage 2 of exact 2-stage wq_b (--dec-proj-fast wqb, R=1..8).
// Reads L1-resident pre-normed qr in [5, 4, R, 16] ushort4 layout (2.5..20 KiB total) directly from cache,
// eliminating the 18..21 KiB xs[R*320] TG-memory occupancy cliff at R=7..8, eliminating all barriers on plain
// layers (32/40 layers), and eliminating redundant RMSNorm across 320 TGs.
// Uses outer-i C-pair-per-half-warp (C in {1, 2}) streaming 1 uint32 weight word at a time per pair in the
// EXACT left-associative 16-FMA order of dec_wq_b_header.metal: bit-identical to dec_wq_b.metal on every output.
constexpr int D = 512, IHD = 128;
constexpr int UI = NI / 32, PI = 16 / SGS;
constexpr int RQ = SGS * 2 * C, UQ = NQ / RQ;
static_assert(C == 1 || C == 2, "C must be 1 or 2");
static_assert(16 % SGS == 0, "SGS must divide 16");
const uint tg = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint h = lane >> 4, j = lane & 15;
const device ushort4* qru = (const device ushort4*)qr;

threadgroup float ps[(NI > 0) ? (R * SGS) : 1];

// Indexer units (NI > 0 on 8/40 layers): each unit owns 32 rows (one FP4 scale block).
if constexpr (UI > 0) {
  for (int u = int(tg); u < UI; u += G) {
    const int n_base = u * 32 + int(sg) * 2 * PI;
    float vals[PI];
    float amax = 0.0f;
    // Process PI pairs in chunks of C (PI is a multiple of C when PI >= C, else 1).
    constexpr int IC = (PI >= C) ? C : 1;
    #pragma unroll
    for (int p0 = 0; p0 < PI; p0 += IC) {
      const int n0 = n_base + 2 * p0;
      float acc[IC][R];
      #pragma unroll
      for (int c = 0; c < IC; ++c) {
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
      }
      uint4 q_cur[IC];
      uint e_cur[IC];
      if constexpr (PREFETCH) {
        #pragma unroll
        for (int c = 0; c < IC; ++c) {
          q_cur[c] = ((const device uint4*)w_i + (n0 + 2 * c + int(h)) * 80 + j)[0];
          e_cur[c] = uint(((const device uchar*)s_i + (n0 + 2 * c + int(h)) * 40 + (j >> 1))[0]);
        }
      }
      #pragma unroll
      for (int s = 0; s < 5; ++s) {
        uint4 q[IC];
        float sf[IC];
        if constexpr (PREFETCH) {
          #pragma unroll
          for (int c = 0; c < IC; ++c) {
            q[c] = q_cur[c];
            sf[c] = dsv41_wqb_scale(e_cur[c]);
            if (s + 1 < 5) {
              q_cur[c] = ((const device uint4*)w_i + (n0 + 2 * c + int(h)) * 80 + j)[(s + 1) * 16];
              e_cur[c] = uint(((const device uchar*)s_i + (n0 + 2 * c + int(h)) * 40 + (j >> 1))[(s + 1) * 8]);
            }
          }
        } else {
          #pragma unroll
          for (int c = 0; c < IC; ++c) {
            q[c] = ((const device uint4*)w_i + (n0 + 2 * c + int(h)) * 80 + j)[s * 16];
            sf[c] = dsv41_wqb_scale(uint(((const device uchar*)s_i + (n0 + 2 * c + int(h)) * 40 + (j >> 1))[s * 8]));
          }
        }
        float d[IC][R];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 wv[IC];
          #pragma unroll
          for (int c = 0; c < IC; ++c) wv[c] = dsv41_wqb_e4m3x4(q[c][i]);
          const device ushort4* xslice = qru + (s * 4 + i) * R * 16 + j;
          #pragma unroll
          for (int r = 0; r < R; ++r) {
            const float4 xv = dsv41_wqb_unbf(xslice[r * 16]);
            #pragma unroll
            for (int c = 0; c < IC; ++c) {
              float dv = (i == 0) ? (xv.x * wv[c].x) : metal::fma(xv.x, wv[c].x, d[c][r]);
              dv = metal::fma(xv.y, wv[c].y, dv);
              dv = metal::fma(xv.z, wv[c].z, dv);
              dv = metal::fma(xv.w, wv[c].w, dv);
              d[c][r] = dv;
            }
          }
        }
        #pragma unroll
        for (int c = 0; c < IC; ++c) {
          #pragma unroll
          for (int r = 0; r < R; ++r) acc[c][r] = metal::fma(sf[c], d[c][r], acc[c][r]);
        }
      }
      #pragma unroll
      for (int c = 0; c < IC; ++c) {
        const int p = p0 + c;
        float vr = 0.0f;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
          const float t = float(T(dsv41_wqb_sum16(acc[c][r])));
          if (int(j) == r) vr = t;
        }
        const int col = (n_base + 2 * p) % IHD;
        if (col >= IHD - RD) {
          const float o = metal::simd_shuffle_xor(vr, 16);
          const float theta = float(pos[metal::min(int(j), R - 1)]) * (1.0f / periods_i[(col - (IHD - RD)) / 2]);
          const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
          const float x1 = h == 0 ? vr : o, x2 = h == 0 ? o : vr;
          vr = float(T(h == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
        }
        vals[p] = vr;
        amax = metal::max(amax, metal::abs(vr));
      }
    }
    amax = metal::max(amax, metal::simd_shuffle_xor(amax, 16));
    if (lane < R) ps[lane * SGS + sg] = amax;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float blk = 0.0f;
    for (int g = 0; g < SGS; ++g) blk = metal::max(blk, ps[metal::min(int(j), R - 1) * SGS + g]);
    if (u + G < UI) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float scale = dsv41_pow2ceil(metal::max(blk, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f));
    #pragma unroll
    for (int p = 0; p < PI; ++p) {
      const float qv = dsv41_e2m1(metal::clamp(vals[p] / scale, -6.0f, 6.0f)) * scale;
      if (int(j) < R) q_idx[int(j) * NI + n_base + 2 * p + int(h)] = float(T(qv));
    }
  }
}

// Main wq_b units: zero TG memory, zero barriers, outer-i C-pair L1 reuse over L1-resident qr.
const int u_q0 = int(tg) >= UI ? int(tg) : int(tg) + ((UI - int(tg) + G - 1) / G) * G;
for (int u = u_q0; u < UI + UQ; u += G) {
  const int n_base = (u - UI) * RQ + int(sg) * 2 * C;
  float acc[C][R];
  #pragma unroll
  for (int c = 0; c < C; ++c) {
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
  }
  uint4 q_cur[C];
  uint e_cur[C];
  if constexpr (PREFETCH) {
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      q_cur[c] = ((const device uint4*)w_q + (n_base + 2 * c + int(h)) * 80 + j)[0];
      e_cur[c] = uint(((const device uchar*)s_q + (n_base + 2 * c + int(h)) * 40 + (j >> 1))[0]);
    }
  }
  #pragma unroll
  for (int s = 0; s < 5; ++s) {
    uint4 q[C];
    float sf[C];
    if constexpr (PREFETCH) {
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        q[c] = q_cur[c];
        sf[c] = dsv41_wqb_scale(e_cur[c]);
        if (s + 1 < 5) {
          q_cur[c] = ((const device uint4*)w_q + (n_base + 2 * c + int(h)) * 80 + j)[(s + 1) * 16];
          e_cur[c] = uint(((const device uchar*)s_q + (n_base + 2 * c + int(h)) * 40 + (j >> 1))[(s + 1) * 8]);
        }
      }
    } else {
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        q[c] = ((const device uint4*)w_q + (n_base + 2 * c + int(h)) * 80 + j)[s * 16];
        sf[c] = dsv41_wqb_scale(uint(((const device uchar*)s_q + (n_base + 2 * c + int(h)) * 40 + (j >> 1))[s * 8]));
      }
    }
    float d[C][R];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 wv[C];
      #pragma unroll
      for (int c = 0; c < C; ++c) wv[c] = dsv41_wqb_e4m3x4(q[c][i]);
      const device ushort4* xslice = qru + (s * 4 + i) * R * 16 + j;
      #pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4 xv = dsv41_wqb_unbf(xslice[r * 16]);
        #pragma unroll
        for (int c = 0; c < C; ++c) {
          float dv = (i == 0) ? (xv.x * wv[c].x) : metal::fma(xv.x, wv[c].x, d[c][r]);
          dv = metal::fma(xv.y, wv[c].y, dv);
          dv = metal::fma(xv.z, wv[c].z, dv);
          dv = metal::fma(xv.w, wv[c].w, dv);
          d[c][r] = dv;
        }
      }
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      #pragma unroll
      for (int r = 0; r < R; ++r) acc[c][r] = metal::fma(sf[c], d[c][r], acc[c][r]);
    }
  }
  #pragma unroll
  for (int c = 0; c < C; ++c) {
    float vr = 0.0f;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      const float t = float(T(dsv41_wqb_sum16(acc[c][r])));
      if (int(j) == r) vr = t;
    }
    const int col = (n_base + 2 * c) % D;
    if (col >= D - RD) {
      const float o = metal::simd_shuffle_xor(vr, 16);
      const float theta = float(pos[metal::min(int(j), R - 1)]) * (1.0f / periods[(col - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float x1 = h == 0 ? vr : o, x2 = h == 0 ? o : vr;
      vr = float(T(h == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    if (int(j) < R) q[int(j) * NQ + n_base + 2 * c + int(h)] = T(vr);
  }
}
