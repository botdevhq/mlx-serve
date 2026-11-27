// dec_wq_b_prep: Stage 1 of exact 2-stage wq_b (--dec-proj-fast wqb, R=1..8).
// Computes kv_row (R TGs), attention HC split pre/post/comb (1 TG), and qr = rms(qa, q_norm) ONCE per row (R TGs)
// in [5, 4, R, 16] ushort4 chunked layout (2.5..20 KiB total, L1-resident for Stage 2 dec_wq_b_proj).
// Uses the exact same SGS=8 (256 threads/TG) reduction order as dec_wq_b.metal: bit-identical on every output.
constexpr int K = 1280, D = 512, SGS = 8, NT = SGS * 32;
const uint tg = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float t_s[16];

if (int(tg) < R) {
  // kv_row[tg]: RMS norm, tail RoPE, FP8 round trip (exact copy of dec_wq_b.metal).
  const int kv_l = int(tg);
  constexpr int NB = 16 / SGS;
  const device T* xr = kv + kv_l * D;
  float xv[NB];
  for (int i = 0; i < NB; ++i) {
    const int b = int(sg) + i * SGS;
    xv[i] = float(xr[32 * b + lane]);
    const float ss = metal::simd_sum(xv[i] * xv[i]);
    if (lane == 0) t_s[b] = ss;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < 16; ++g) tot += t_s[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  for (int i = 0; i < NB; ++i) {
    const int d = 32 * (int(sg) + i * SGS) + int(lane);
    float r = float(kvn[d] * T(xv[i] * inv));
    if (d >= D - RD) {
      const float o = metal::simd_shuffle_xor(r, 1);
      const bool even = (d & 1) == 0;
      const float x1 = even ? r : o, x2 = even ? o : r;
      const float theta = float(pos[kv_l]) * (1.0f / periods[(d - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      r = float(T(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    const float scale = dsv41_pow2ceil(metal::max(metal::simd_max(metal::abs(r)), 1e-4f) * (1.0f / 448.0f));
    r = dsv41_fp8_roundtrip(metal::clamp(r / scale, -448.0f, 448.0f)) * scale;
    kv_row[kv_l * D + d] = T(r);
  }
} else if (int(tg) == R) {
  // Attention HC split: one simdgroup a row, lane a * HC + b holding comb[a][b] (exact copy of dec_wq_b.metal).
  constexpr int MIX = (2 + HC) * HC;
  const float e = eps[1];
  for (int l = int(sg); l < R; l += SGS) {
    const device float* zr = z + l * MIX;
    if (lane < HC) {
      pre[l * HC + lane] = 1.0f / (1.0f + metal::exp(-zr[lane])) + e;
      post[l * HC + lane] = 2.0f / (1.0f + metal::exp(-zr[HC + lane]));
    }
    const bool act = lane < HC * HC;
    const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
    float v = zr[2 * HC + a * HC + b];
    float mx = metal::simd_shuffle(v, a * HC);
    for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    v = metal::exp(v - mx);
    float sm = 0.0f;
    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    v = v / sm + e;
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      const bool rows = t % 2 == 1;
      sm = 0.0f;
      for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
      v = v / (sm + e);
    }
    if (act) comb[l * HC * HC + lane] = v;
  }
} else {
  // qr[r] = rms(qa[r], q_norm) written in [5, 4, R, 16] ushort4 layout (100% coalesced 128B writes).
  // Exact same NT=256 / SGS=8 reduction order as dec_wq_b.metal.
  const int r = int(tg) - (R + 1);
  float ss = 0.0f;
  for (int v = int(tid); v < K / 8; v += NT) {
    const uint4 b = ((const device uint4*)(qa + r * K))[v];
    const uint bw[4] = {b.x, b.y, b.z, b.w};
    for (int i = 0; i < 4; ++i) {
      const float lo = as_type<float>(bw[i] << 16), hi = as_type<float>(bw[i] & 0xFFFF0000u);
      ss += lo * lo;
      ss += hi * hi;
    }
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_s[sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < SGS; ++g) tot += t_s[g];
  const float inv = metal::precise::rsqrt(tot / float(K) + eps[0]);
  for (int v = int(tid); v < K / 8; v += NT) {
    const uint4 nb = ((const device uint4*)qn)[v];
    const uint nw[4] = {nb.x, nb.y, nb.z, nb.w};
    const uint4 b = ((const device uint4*)(qa + r * K))[v];
    const uint bw[4] = {b.x, b.y, b.z, b.w};
    float y[8];
    for (int i = 0; i < 4; ++i) {
      y[2 * i] = float(T(as_type<float>(nw[i] << 16) * float(T(as_type<float>(bw[i] << 16) * inv))));
      y[2 * i + 1] = float(T(as_type<float>(nw[i] & 0xFFFF0000u) * float(T(as_type<float>(bw[i] & 0xFFFF0000u) * inv))));
    }
    const int s = v / 32, u = v & 1, jj = (v & 31) >> 1;
    device ushort4* xd = ((device ushort4*)qr) + ((s * 4 + 2 * u) * R + r) * 16 + jj;
    xd[0] = ushort4(dsv41_wqb_bf(y[0]), dsv41_wqb_bf(y[1]), dsv41_wqb_bf(y[2]), dsv41_wqb_bf(y[3]));
    xd[R * 16] = ushort4(dsv41_wqb_bf(y[4]), dsv41_wqb_bf(y[5]), dsv41_wqb_bf(y[6]), dsv41_wqb_bf(y[7]));
  }
}
