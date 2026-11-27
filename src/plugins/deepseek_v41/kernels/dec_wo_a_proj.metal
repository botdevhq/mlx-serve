// dec_wo_a_proj: Stage 2 of exact 2-stage vector-unit (NAX=0) grouped mxfp8 wo_a
// (--dec-attn-out-fast for R=1..4 with C=4; --dec-proj-fast woa58 for R=5..8 with C=2 single-pass).
// Reads pre-merged, inverse-roped heads from merged[H, R, 4, 32] float4 and streams contiguous
// 4096-byte weight rows across all HPG heads in exact head order (hh = 0..HPG-1).
// Architecture:
//   - Outer-j C-column tiling (C in {1, 2, 4}): decodes 1 uint32 weight word per column at a time
//     (4*C weight regs total), reusing each float4 activation load C times across C output columns.
//   - Warp-distributed my_acc: each lane holds 1 scalar accumulator (lane == c*R + m for C*R <= 32),
//     cutting live accumulator registers from C*R down to 1 reg/lane.
//   - Single-pass zero-TG-mem path (USE_TG=0, MB=R): zero TG memory, zero barriers, zero odd-R=7
//     branches. At R=5..8 with C=2, d[2][R] is 10..16 regs (total ~41..47 regs at R=5..8), eliminating
//     the C=4 MB=4 2-pass / 16-barrier penalty on M5 Ultra while keeping 512 TGs (6.4 TGs/core).
// 0 atomics, 0 device fences, no parts/counter buffers. Bit-identical to dec_wo_a (NAX=0) & dec_wo_a_fast.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tid = int(thread_position_in_threadgroup.x);
const int tile = int(threadgroup_position_in_grid.x);
const int g = int(threadgroup_position_in_grid.y);
constexpr int NT = NSG * NR, NTHR = NSG * 32, KW = HPG * D / 4, KG = HPG * D / 32, D4 = D / 4;
constexpr int STEP_W = D / 16, STEP_S = D / 32;
constexpr int NP = NR / C;
constexpr int MB_EFF = (MB < R) ? MB : R;
static_assert(C == 1 || C == 2 || C == 4, "C must be 1, 2, or 4");
static_assert(NR % C == 0, "NR must be a multiple of C");
static_assert(C * R <= 32, "C * R must fit in 32 SIMD lanes");
const uint row0 = uint(g) * OL + uint(tile * NT) + sg * NR;
const device float4* mbase = (const device float4*)merged;

threadgroup float4 xtg[USE_TG ? (MB_EFF * D4) : 1];

float my_acc[NP];
#pragma unroll
for (int p = 0; p < NP; ++p) my_acc[p] = 0.0f;

#pragma clang loop unroll(disable)
for (int hh = 0; hh < HPG; ++hh) {
  const uint h = uint(g * HPG + hh);
  if constexpr (USE_TG && MB_EFF == R) {
    // Single-pass TG staging: issue DRAM weight loads for pass 0 BEFORE staging xtg to hide latency.
    uint4 q_p0[C];
    float sc_p0[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      q_p0[c] = ((const device uint4*)w + (row0 + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
      const uint ec = uint(scales[(row0 + uint(c)) * KG + hh * STEP_S + lane / 2]);
      sc_p0[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
    }
    const device float4* src = mbase + size_t(h) * (R * D4);
    for (int it = tid; it < R * D4; it += NTHR) xtg[it] = src[it];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    #pragma unroll
    for (int p = 0; p < NP; ++p) {
      uint4 q[C];
      float sc[C];
      if (p == 0) {
        #pragma unroll
        for (int c = 0; c < C; ++c) { q[c] = q_p0[c]; sc[c] = sc_p0[c]; }
      } else {
        const uint col = row0 + uint(p * C);
        #pragma unroll
        for (int c = 0; c < C; ++c) {
          q[c] = ((const device uint4*)w + (col + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
          const uint ec = uint(scales[(col + uint(c)) * KG + hh * STEP_S + lane / 2]);
          sc[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
        }
      }
      float d[C][R];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float4 wv[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) wv[c] = dsv41_wo_a_e4m3x4(q[c][j]);
        #pragma unroll
        for (int m = 0; m < R; ++m) {
          const float4 xv = xtg[m * D4 + j * 32 + lane];
          #pragma unroll
          for (int c = 0; c < C; ++c) {
            if (j == 0) d[c][m] = metal::dot(xv, wv[c]);
            else d[c][m] += metal::dot(xv, wv[c]);
          }
        }
      }
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        #pragma unroll
        for (int m = 0; m < R; ++m) {
          const float v = metal::simd_sum(sc[c] * d[c][m]);
          if (lane == uint(c * R + m)) my_acc[p] += v;
        }
      }
    }
    if (hh + 1 < HPG) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  } else if constexpr (USE_TG && MB_EFF < R) {
    // Row-chunked TG staging (MB_EFF <= 4 => <= 8 KiB TG mem).
    uint4 q_p0[C];
    float sc_p0[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      q_p0[c] = ((const device uint4*)w + (row0 + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
      const uint ec = uint(scales[(row0 + uint(c)) * KG + hh * STEP_S + lane / 2]);
      sc_p0[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
    }
    for (int m0 = 0; m0 < R; m0 += MB_EFF) {
      const int ml = (m0 + MB_EFF <= R) ? MB_EFF : (R - m0);
      const device float4* src = mbase + (size_t(h) * R + uint(m0)) * D4;
      for (int it = tid; it < ml * D4; it += NTHR) xtg[it] = src[it];
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      #pragma unroll
      for (int p = 0; p < NP; ++p) {
        uint4 q[C];
        float sc[C];
        if (p == 0) {
          #pragma unroll
          for (int c = 0; c < C; ++c) { q[c] = q_p0[c]; sc[c] = sc_p0[c]; }
        } else {
          const uint col = row0 + uint(p * C);
          #pragma unroll
          for (int c = 0; c < C; ++c) {
            q[c] = ((const device uint4*)w + (col + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
            const uint ec = uint(scales[(col + uint(c)) * KG + hh * STEP_S + lane / 2]);
            sc[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
          }
        }
        float d[C][MB_EFF];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 wv[C];
          #pragma unroll
          for (int c = 0; c < C; ++c) wv[c] = dsv41_wo_a_e4m3x4(q[c][j]);
          #pragma unroll
          for (int mm = 0; mm < MB_EFF; ++mm) {
            if (mm < ml) {
              const float4 xv = xtg[mm * D4 + j * 32 + lane];
              #pragma unroll
              for (int c = 0; c < C; ++c) {
                if (j == 0) d[c][mm] = metal::dot(xv, wv[c]);
                else d[c][mm] += metal::dot(xv, wv[c]);
              }
            }
          }
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
          #pragma unroll
          for (int mm = 0; mm < MB_EFF; ++mm) {
            if (mm < ml) {
              const float v = metal::simd_sum(sc[c] * d[c][mm]);
              if (lane == uint(c * R + m0 + mm)) my_acc[p] += v;
            }
          }
        }
      }
      if (m0 + MB_EFF < R || hh + 1 < HPG) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  } else if constexpr (MB_EFF == R) {
    // USE_TG == 0, single-pass: zero TG memory, zero barriers, zero row-tail branches, outer-j C-column L1 reuse + my_acc.
    #pragma unroll
    for (int p = 0; p < NP; ++p) {
      const uint col = row0 + uint(p * C);
      uint4 q[C];
      float sc[C];
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        q[c] = ((const device uint4*)w + (col + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
        const uint ec = uint(scales[(col + uint(c)) * KG + hh * STEP_S + lane / 2]);
        sc[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
      }
      float d[C][R];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float4 wv[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) wv[c] = dsv41_wo_a_e4m3x4(q[c][j]);
        #pragma unroll
        for (int m = 0; m < R; ++m) {
          const float4 xv = mbase[(size_t(h) * R + uint(m)) * D4 + j * 32 + lane];
          #pragma unroll
          for (int c = 0; c < C; ++c) {
            if (j == 0) d[c][m] = metal::dot(xv, wv[c]);
            else d[c][m] += metal::dot(xv, wv[c]);
          }
        }
      }
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        #pragma unroll
        for (int m = 0; m < R; ++m) {
          const float v = metal::simd_sum(sc[c] * d[c][m]);
          if (lane == uint(c * R + m)) my_acc[p] += v;
        }
      }
    }
  } else {
    // USE_TG == 0, row-chunked fallback (MB_EFF < R): zero TG memory, zero barriers.
    #pragma unroll
    for (int p = 0; p < NP; ++p) {
      const uint col = row0 + uint(p * C);
      uint4 q[C];
      float sc[C];
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        q[c] = ((const device uint4*)w + (col + uint(c)) * (KW / 4) + hh * STEP_W)[lane];
        const uint ec = uint(scales[(col + uint(c)) * KG + hh * STEP_S + lane / 2]);
        sc[c] = as_type<float>(ec == 0u ? 0x400000u : (ec << 23)) * 256.0f;
      }
      for (int m0 = 0; m0 < R; m0 += MB_EFF) {
        const int ml = (m0 + MB_EFF <= R) ? MB_EFF : (R - m0);
        float d[C][MB_EFF];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 wv[C];
          #pragma unroll
          for (int c = 0; c < C; ++c) wv[c] = dsv41_wo_a_e4m3x4(q[c][j]);
          #pragma unroll
          for (int mm = 0; mm < MB_EFF; ++mm) {
            if (mm < ml) {
              const float4 xv = mbase[(size_t(h) * R + uint(m0 + mm)) * D4 + j * 32 + lane];
              #pragma unroll
              for (int c = 0; c < C; ++c) {
                if (j == 0) d[c][mm] = metal::dot(xv, wv[c]);
                else d[c][mm] += metal::dot(xv, wv[c]);
              }
            }
          }
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
          #pragma unroll
          for (int mm = 0; mm < MB_EFF; ++mm) {
            if (mm < ml) {
              const float v = metal::simd_sum(sc[c] * d[c][mm]);
              if (lane == uint(c * R + m0 + mm)) my_acc[p] += v;
            }
          }
        }
      }
    }
  }
}

if (lane < uint(C * R)) {
  const uint c = lane / uint(R);
  const uint m = lane % uint(R);
  #pragma unroll
  for (int p = 0; p < NP; ++p) {
    out[m * OW + row0 + uint(p * C) + c] = OT(my_acc[p]);
  }
}
