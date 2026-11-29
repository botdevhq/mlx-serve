// dec_hyb_down: a hybrid layer's routed down projections (each pick from its bank, as dec_hyb_up: hot, cold 1, cold 2), the shared
// expert's (mxfp8), the combine in routed order and the hc expand, laid out as dec_moe_fp4_down: a threadgroup is NC
// adjacent output columns of one row r, simdgroup j < TOPK the row's j-th pick, simdgroup TOPK the shared expert;
// lane l sums column l % NC over units l / NC, + 32 / NC, ... A hot pick is dec_moe_fp4_down's sum; a cold pick runs
// the same unit order over its GGUF blocks. The slot sums are added in routed order and rounded once, where hcExpand
// reads y.
// BW = 1 (`--dec-bw`, upstream reference's grid): the R rows of a column group are adjacent threadgroups, so rows that read the
// same expert (and the shared expert) find it in the cache; each threadgroup computes exactly what it did before.
// DEDUP = 1 (`--dec-hyb-dedup`, R = 2..8): one threadgroup of NSG simdgroups owns NC output columns across all R rows.
// Warp 0 builds a compact TG-local 64-bit collision leader list (zero extra launch, zero global plan buffer, zero atomics).
// Simdgroup 0 reads and decodes the MXFP8 shared-down weight once for all R rows (`dec_hyb_down_shared_rows`);
// simdgroups 1..NSG-1 stride over ONLY live unique leaders, reading/decoding each colliding hot expert once per group.
// Bit-identical to DEDUP = 0.
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint c = lane % NC;
constexpr uint TG_PICKS = DEDUP != 0 ? uint(TOPK * R) : 1u;
threadgroup float part[(DEDUP != 0 ? R : 1) * NC * (TOPK + 1)];
threadgroup uint tg_row[TG_PICKS];
#ifndef DEC_HYB_HOT_ONLY
threadgroup uchar tg_hot[TG_PICKS];
#endif
threadgroup uchar tg_lead[TG_PICKS];
threadgroup ulong tg_rest_lo[TG_PICKS];
threadgroup ulong tg_rest_hi[TG_PICKS];
threadgroup uint tg_n_lead;

if constexpr (DEDUP != 0) {
  constexpr uint PICKS = uint(TOPK * R);
  constexpr int MAX_G = R < 4 ? R : 4;
  constexpr uint N_CHUNKS = (PICKS + 31u) / 32u;
  const uint d0 = threadgroup_position_in_grid.x * NC;
  const uint col = d0 + c;
  const uint tid = sgi * 32u + lane;
  for (uint t = tid; t < PICKS; t += uint(NSG * 32)) {
    const uint e = inds[t];
    tg_row[t] = rowof[e];
#ifndef DEC_HYB_HOT_ONLY
    tg_hot[t] = uchar(bank[e] == 0u);
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u) {
    uint total = 0u;
    for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
      const uint p = lane + ch * 32u;
      const bool vp = p < PICKS;
      const uint rp = vp ? tg_row[p] : 0u;
#ifdef DEC_HYB_HOT_ONLY
      const bool hp = vp;
#else
      const bool hp = vp && (tg_hot[p] != 0u);
#endif
      ulong m_lo = 0ul, m_hi = 0ul;
      if (vp) {
        if (hp) {
          for (uint q = 0u; q < PICKS; ++q) {
#ifdef DEC_HYB_HOT_ONLY
            const bool match = (tg_row[q] == rp);
#else
            const bool match = (tg_hot[q] != 0u && tg_row[q] == rp);
#endif
            if (match) {
              if (q < 64u) m_lo |= (1ul << q);
              else m_hi |= (1ul << (q - 64u));
            }
          }
        } else {
          if (p < 64u) m_lo = (1ul << p);
          else m_hi = (1ul << (p - 64u));
        }
      }
      ulong prev_lo, prev_hi;
      dec_hyb_prev_mask128(m_lo, m_hi, p, prev_lo, prev_hi);
      const uint pc = dec_hyb_pop128(prev_lo, prev_hi);
      const bool lead = vp && (!hp || (pc % uint(MAX_G) == 0u));
      const uint idx = total + simd_prefix_exclusive_sum(uint(lead));
      total += simd_sum(uint(lead));
      if (lead) {
        tg_lead[idx] = uchar(p);
        tg_rest_lo[idx] = m_lo & ~prev_lo;
        tg_rest_hi[idx] = m_hi & ~prev_hi;
      }
    }
    if (lane == 0u) tg_n_lead = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u) {
    dec_hyb_down_shared_rows<R, K, TOPK, NC, T>(sw, sscales, col, x, lane, part);
  } else {
    const uint n_lead = tg_n_lead;
    for (uint k = sgi - 1u; k < n_lead; k += uint(NSG - 1)) {
      const uint pick = uint(tg_lead[k]);
      const size_t row = size_t(tg_row[pick]);
#ifdef DEC_HYB_HOT_ONLY
      const bool is_hot = true;
#else
      const bool is_hot = (tg_hot[pick] != 0u);
#endif
      if (is_hot) {
        const ulong rest_lo = tg_rest_lo[k];
        const ulong rest_hi = tg_rest_hi[k];
        const uint rest_count = dec_hyb_pop128(rest_lo, rest_hi);
        const uint count = min(uint(MAX_G), rest_count);
        if (count == 1u) {
          const uint rr = pick / uint(TOPK);
          const uint pp = pick % uint(TOPK);
          const device T* xs = x + size_t(rr * (TOPK + 1) + pp) * K;
          float acc = dec_hyb_fp4_down_bw<K, T>(wd, sd, row * N + col, xs, lane / NC, 32 / NC);
#pragma unroll
          for (uint sh = 16; sh >= uint(NC); sh >>= 1) acc += simd_shuffle_xor(acc, sh);
          if (lane < uint(NC)) part[(rr * uint(NC) + lane) * uint(TOPK + 1) + pp] = acc;
        } else {
          dec_hyb_dedup_down_dispatch<K, TOPK, NC, MAX_G, T>(wd, sd, row * N + col, x, rest_lo, rest_hi, count, lane, part);
        }
      }
#ifndef DEC_HYB_HOT_ONLY
      else {
        const uint e = inds[pick];
        const uint rr = pick / uint(TOPK);
        const uint pp = pick % uint(TOPK);
        const device T* xs = x + size_t(rr * (TOPK + 1) + pp) * K;
        float acc = 0.0f;
        if (bank[e] == 1u) {
          const device uint8_t* we = cd + row * N * ROWB;
          for (uint uu = lane / NC; uu < K / UNIT; uu += 32 / NC) {
            GgDotR o;
            for (uint i = 0; i < UNIT / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xs + uu * UNIT + 4 * i));
            o.acc = 0.0f;
            DEQ_AT(we, col, uu / UPB, uu % UPB, o);
            acc += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
          }
        } else {
          const device uint8_t* we = cd2 + row * N * ROWB2;
          for (uint uu = lane / NC; uu < K / UNIT2; uu += 32 / NC) {
            GgDotR o;
            for (uint i = 0; i < UNIT2 / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xs + uu * UNIT2 + 4 * i));
            o.acc = 0.0f;
            DEQ_AT2(we, col, uu / UPB2, uu % UPB2, o);
            acc += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
          }
        }
#pragma unroll
        for (uint sh = 16; sh >= uint(NC); sh >>= 1) acc += simd_shuffle_xor(acc, sh);
        if (lane < uint(NC)) part[(rr * uint(NC) + lane) * uint(TOPK + 1) + pp] = acc;
      }
#endif
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sgi; r < uint(R); r += uint(NSG)) {
    if (lane < uint(NC * HC)) {
      const uint cc = lane / HC;
      const uint h = lane % HC;
      const uint d = d0 + cc;
      float s = 0.0f;
      for (int j = 0; j <= TOPK; ++j) s += part[(r * uint(NC) + cc) * uint(TOPK + 1) + j];
      const float y = float(T(s));
      float a = 0.0f;
      for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
      out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
    }
  }
} else {
  const uint d0 = BW != 0 ? threadgroup_position_in_grid.x / uint(R) * NC : threadgroup_position_in_grid.x * NC;
  const uint r = BW != 0 ? threadgroup_position_in_grid.x % uint(R) : threadgroup_position_in_grid.y;
  float acc = 0.0f;
  const device T* xs = x + size_t(r * (TOPK + 1) + sgi) * K;
  if (sgi == uint(TOPK)) {
    acc = dec_fp4_down_shared<K, T>(sw, sscales, d0 + c, xs, lane / NC, 32 / NC);
  } else {
    const uint e = inds[r * TOPK + sgi];
    const size_t row = size_t(rowof[e]);
#ifdef DEC_HYB_HOT_ONLY
    if constexpr (BW != 0) acc = dec_hyb_fp4_down_bw<K, T>(wd, sd, row * N + d0 + c, xs, lane / NC, 32 / NC);
    else acc = dec_fp4_down_routed<K, T>(wd, sd, row * N + d0 + c, xs, lane / NC, 32 / NC);
#else
    if (bank[e] == 0u) {
      if constexpr (BW != 0) acc = dec_hyb_fp4_down_bw<K, T>(wd, sd, row * N + d0 + c, xs, lane / NC, 32 / NC);
      else acc = dec_fp4_down_routed<K, T>(wd, sd, row * N + d0 + c, xs, lane / NC, 32 / NC);
    } else if (bank[e] == 1u) {
      const device uint8_t* we = cd + row * N * ROWB;
      for (uint uu = lane / NC; uu < K / UNIT; uu += 32 / NC) {
        GgDotR o;
        for (uint i = 0; i < UNIT / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xs + uu * UNIT + 4 * i));
        o.acc = 0.0f;
        DEQ_AT(we, d0 + c, uu / UPB, uu % UPB, o);
        acc += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
      }
    } else {
      const device uint8_t* we = cd2 + row * N * ROWB2;
      for (uint uu = lane / NC; uu < K / UNIT2; uu += 32 / NC) {
        GgDotR o;
        for (uint i = 0; i < UNIT2 / 4; ++i) o.x[i] = float4(*(const device vec<T, 4>*)(xs + uu * UNIT2 + 4 * i));
        o.acc = 0.0f;
        DEQ_AT2(we, d0 + c, uu / UPB2, uu % UPB2, o);
        acc += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
      }
    }
#endif
  }
#pragma unroll
  for (uint sh = 16; sh >= uint(NC); sh >>= 1) acc += simd_shuffle_xor(acc, sh);
  if (lane < uint(NC)) part[lane * (TOPK + 1) + sgi] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 0 && lane < uint(NC * HC)) {
    const uint cc = lane / HC;
    const uint h = lane % HC;
    const uint d = d0 + cc;
    float s = 0.0f;
    for (int j = 0; j <= TOPK; ++j) s += part[cc * (TOPK + 1) + j];
    const float y = float(T(s));
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
    out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
  }
}
