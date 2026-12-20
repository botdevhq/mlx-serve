// W x X.T in 8-column fragments. Reuse the decoded float pair for every row tile.
const int lane = int(thread_index_in_simdgroup);
const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int fn = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
const int n = int(threadgroup_position_in_grid.x) * 8 + fm;
const int rb = int(threadgroup_position_in_grid.y) * BM;
const int rows = X_shape[0];
constexpr int RT = BM / 8;
using Frag = simdgroup_matrix<float, 8, 8>;
Frag acc[RT];
for (int t = 0; t < RT; ++t) acc[t] = Frag(0.0f);
const device uint* wp = W + size_t(n) * (K / 32 * BITS);
for (int g = 0; g < K / GS; ++g) {
  const size_t index = size_t(n) * (K / GS) + g;
  const float scale = float(SC[index]), bias = float(BI[index]);
  _Pragma("unroll")
  for (int i = 0; i < GS; i += 8) {
    const int k = g * GS + i;
    const int bit = (k + fn) * BITS;
    uint q = wp[bit / 32] >> (bit % 32);
    if (bit % 32 + 2 * BITS > 32) q |= wp[bit / 32 + 1] << (32 - bit % 32);
    Frag w;
    for (int e = 0; e < 2; ++e)
      w.thread_elements()[e] = fma(float((q >> (e * BITS)) & ((1u << BITS) - 1)), scale, bias);
    _Pragma("unroll")
    for (int t = 0; t < RT; ++t) {
      Frag x;
      for (int e = 0; e < 2; ++e) {
        const int r = min(rb + 8 * t + fn + e, rows - 1);
        x.thread_elements()[e] = float(X[size_t(r) * K + k + fm]);
      }
      simdgroup_multiply_accumulate(acc[t], w, x, acc[t]);
    }
  }
}
for (int t = 0; t < RT; ++t)
  for (int e = 0; e < 2; ++e) {
    const int r = rb + 8 * t + fn + e;
    if (r < rows) Y[size_t(r) * N + n] = acc[t].thread_elements()[e];
  }
