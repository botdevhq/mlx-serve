// dec_wo_a_merge: Stage 1 of exact 2-stage vector-unit (NAX=0) grouped mxfp8 wo_a (--dec-attn-out-fast).
// Merges attention split partials (with sink and inverse RoPE) ONCE per (head, row) into coalesced
// transposed layout merged[H, R, 4, 32] float4 for dec_wo_a_proj.
// 0 bytes threadgroup memory, 0 barriers, bit-identical to dec_wo_a.metal (NAX=0) and dec_wo_a_fast.metal.
const uint lane = thread_index_in_simdgroup;
const int tid = int(thread_position_in_threadgroup.x);
const int tile = int(threadgroup_position_in_grid.x);
const int h = int(threadgroup_position_in_grid.y);
const int m = int(threadgroup_position_in_grid.z);
constexpr int D4 = D / 4;
constexpr int Q_PER_TG = D4 / NTILES;

const uint base = (uint(m) * H + uint(h)) * S;
float wj[S];
float total = 0.0f;
if (lane == 0) {
  float mx = sink[h];
  #pragma unroll
  for (int j = 0; j < S; ++j) mx = metal::max(mx, pm[base + j]);
  total = metal::exp(sink[h] - mx);
  #pragma unroll
  for (int j = 0; j < S; ++j) {
    const float w = pl[base + j] > 0.0f ? metal::exp(pm[base + j] - mx) : 0.0f;
    total += pl[base + j] * w;
    wj[j] = w;
  }
}
total = metal::simd_broadcast(total, 0);
#pragma unroll
for (int j = 0; j < S; ++j) wj[j] = metal::simd_broadcast(wj[j], 0);

const int q = tile * Q_PER_TG + tid;
float4 o = float4(0.0f);
#pragma unroll
for (int j = 0; j < S; ++j) o += ((const device float4*)(pacc + (base + j) * D))[q] * wj[j];
o /= total;
if (q >= (D - RD) / 4) {
  const int p = 2 * q - (D - RD) / 2;
  const float pos = float(meta[0] + m);
  const float t0 = pos * (1.0f / periods[p]), t1 = pos * (1.0f / periods[p + 1]);
  const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0), c1 = metal::fast::cos(t1), n1 = metal::fast::sin(t1);
  o = float4(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0, o.z * c1 - o.w * n1, o.z * n1 + o.w * c1);
}
device float4* dst = (device float4*)merged + (size_t(h) * R + uint(m)) * D4;
dst[(q & 3) * 32 + (q >> 2)] = o;
