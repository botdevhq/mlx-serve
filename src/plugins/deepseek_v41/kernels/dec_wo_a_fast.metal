// dec_wo_a_fast: exact vector-unit (NAX=0) split merge, inverse rope, and grouped mxfp8 wo_a.
// Bit-identical to dec_wo_a.metal (NAX=0) at every row count R=1..max_rows:
//  1) Hoists split-weight exp() and total into threadgroup coef[] once per row (128x fewer exp() calls, exact o /= total).
//  2) Streams weights double-buffered (2 rows in flight instead of 8, cutting live regs ~2x) and decodes each e4m3x4 row
//     ONCE across all R activation rows (eliminating 2-3x redundant weight decode at R=4..6).
//  3) Preserves exact per-lane dot(), sc *, simd_sum(), and HPG-ordered partial accumulation.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tid = int(thread_position_in_threadgroup.x);
const int h = int(threadgroup_position_in_grid.y), g = h / HPG, hh = h % HPG;
const int tile = int(threadgroup_position_in_grid.x);
constexpr int NT = NSG * NR, NTHR = NSG * 32, TILES = OL / NT, KW = HPG * D / 4, KG = HPG * D / 32, D4 = D / 4;
const uint row0 = uint(g) * OL + uint(tile * NT) + sg * NR;

threadgroup float4 xs[R * D4];
threadgroup float coef[R * (S + 1)];

const device uint4* w4 = (const device uint4*)w + row0 * (KW / 4) + hh * (D / 16) + lane;
const device uint8_t* s0 = scales + row0 * KG + hh * (D / 32) + lane / 2;

// Prefetch first two weight rows before the merge to hide DRAM latency with minimal register pressure.
uint4 cq0 = w4[0];
uint ce0 = uint(s0[0]);
uint4 cq1 = w4[KW / 4];
uint ce1 = uint(s0[KG]);

// Exact per-row split weights and total (computed once per row; identical order & division as dec_wo_a NAX=0).
if (tid < R) {
  const uint base = (uint(tid) * H + h) * S;
  float mx = sink[h];
  for (int j = 0; j < S; ++j) mx = metal::max(mx, pm[base + j]);
  float total = metal::exp(sink[h] - mx);
  for (int j = 0; j < S; ++j) {
    const float wj = pl[base + j] > 0.0f ? metal::exp(pm[base + j] - mx) : 0.0f;
    total += pl[base + j] * wj;
    coef[tid * (S + 1) + j] = wj;
  }
  coef[tid * (S + 1) + S] = total;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

for (int it = tid; it < R * D4; it += NTHR) {
  const int m = it / D4, q = it % D4;
  const uint base = (uint(m) * H + h) * S;
  float4 o = float4(0.0f);
  for (int j = 0; j < S; ++j) o += ((const device float4*)(pacc + (base + j) * D))[q] * coef[m * (S + 1) + j];
  o /= coef[m * (S + 1) + S];
  if (q >= (D - RD) / 4) {
    const int p = 2 * q - (D - RD) / 2;
    const float pos = float(meta[0] + m);
    const float t0 = pos * (1.0f / periods[p]), t1 = pos * (1.0f / periods[p + 1]);
    const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0), c1 = metal::fast::cos(t1), n1 = metal::fast::sin(t1);
    o = float4(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0, o.z * c1 - o.w * n1, o.z * n1 + o.w * c1);
  }
  xs[m * D4 + (q & 3) * 32 + (q >> 2)] = o;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// Single-pass double-buffered weight streaming (NR is even: 8 or 16).
for (int r = 0; r < NR; r += 2) {
  {
    const uint4 cq = cq0;
    const uint ce = ce0;
    if (r + 2 < NR) {
      cq0 = w4[(r + 2) * (KW / 4)];
      ce0 = uint(s0[(r + 2) * KG]);
    }
    const float sc = as_type<float>(ce == 0u ? 0x400000u : (ce << 23)) * 256.0f;
    const float4 w0 = dsv41_wo_a_e4m3x4(cq.x), w1 = dsv41_wo_a_e4m3x4(cq.y), w2 = dsv41_wo_a_e4m3x4(cq.z), w3 = dsv41_wo_a_e4m3x4(cq.w);
    #pragma clang loop unroll(full)
    for (int m = 0; m < R; ++m) {
      const float4 x0 = xs[m * D4 + lane];
      const float4 x1 = xs[m * D4 + 32 + lane];
      const float4 x2 = xs[m * D4 + 64 + lane];
      const float4 x3 = xs[m * D4 + 96 + lane];
      const float v = metal::simd_sum(sc * (metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3)));
      if (lane == uint(r * R + m) % 32u) metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + m) * OW + row0 + r, v, metal::memory_order_relaxed);
    }
  }
  {
    const uint4 cq = cq1;
    const uint ce = ce1;
    if (r + 3 < NR) {
      cq1 = w4[(r + 3) * (KW / 4)];
      ce1 = uint(s0[(r + 3) * KG]);
    }
    const float sc = as_type<float>(ce == 0u ? 0x400000u : (ce << 23)) * 256.0f;
    const float4 w0 = dsv41_wo_a_e4m3x4(cq.x), w1 = dsv41_wo_a_e4m3x4(cq.y), w2 = dsv41_wo_a_e4m3x4(cq.z), w3 = dsv41_wo_a_e4m3x4(cq.w);
    #pragma clang loop unroll(full)
    for (int m = 0; m < R; ++m) {
      const float4 x0 = xs[m * D4 + lane];
      const float4 x1 = xs[m * D4 + 32 + lane];
      const float4 x2 = xs[m * D4 + 64 + lane];
      const float4 x3 = xs[m * D4 + 96 + lane];
      const float v = metal::simd_sum(sc * (metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3)));
      if (lane == uint((r + 1) * R + m) % 32u) metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + m) * OW + row0 + r + 1, v, metal::memory_order_relaxed);
    }
  }
}

// Partials cross threadgroups through L2: plain loads can hit another core's stale L1.
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(metal::mem_flags::mem_device);
threadgroup bool last;
if (tid == 0) {
  const uint old = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)counter + g * TILES + tile, 1u, metal::memory_order_relaxed);
  last = ((old + 1u) % uint(HPG)) == 0u;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!last) return;
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
for (int it = tid; it < R * NT; it += NTHR) {
  const int m = it / NT;
  const uint o = uint(m) * OW + uint(g) * OL + uint(tile * NT + it % NT);
  float s = 0.0f;
  for (int k = 0; k < HPG; ++k) s += metal::atomic_load_explicit((device metal::atomic_float*)parts + k * R * OW + o, metal::memory_order_relaxed);
  out[o] = OT(s);
}
