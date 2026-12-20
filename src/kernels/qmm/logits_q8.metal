// Each SIMD group owns disjoint groups of 64 along K. Reuse each pair of
// decoded weights across the 8 or 16 input rows, then merge partial dots.
const int lane = int(thread_index_in_simdgroup);
const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int fn = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
const int n = int(threadgroup_position_in_grid.x) * 16 + fm;
const int rb = int(threadgroup_position_in_grid.y) * BM;
const int rows = X_shape[0];
constexpr int RT = BM / 8;
using Frag = simdgroup_matrix<float, 8, 8>;
Frag acc[2][RT];
for (int t = 0; t < RT; ++t) for (int j = 0; j < 2; ++j) acc[j][t] = Frag(0.0f);
_Pragma("clang loop unroll_count(2)")
for (int g = simdgroup_index_in_threadgroup; g < K / 64; g += SG) {
  uint4 codes[2];
  float scales[2], biases[2];
  for (int j = 0; j < 2; ++j) {
    const size_t index = size_t(n + 8 * j) * (K / 64) + g;
    codes[j] = ((const device uint4*)W)[index * 4 + fn / 2];
    scales[j] = float(SC[index]);
    biases[j] = float(BI[index]);
  }
  vec<bfloat, 8> xv[RT][2];
  for (int t = 0; t < RT; ++t)
    for (int e = 0; e < 2; ++e) {
      const int r = min(rb + 8 * t + fn + e, rows - 1);
      xv[t][e] = ((const device vec<bfloat, 8>*)X)[size_t(r) * (K / 8) + g * 8 + fm];
    }
  _Pragma("unroll")
  for (int i = 0; i < 8; ++i) {
    Frag x[RT];
    for (int t = 0; t < RT; ++t)
      for (int e = 0; e < 2; ++e) x[t].thread_elements()[e] = float(xv[t][e][i]);
    for (int j = 0; j < 2; ++j) {
      Frag w;
      const uint shift = 8 * (i % 4);
      const uint pair = ((codes[j][i / 4] >> shift) & 255) | (((codes[j][2 + i / 4] >> shift) & 255) << 16);
      // Exact conversion: the low byte is an integer offset from half(1024).
      const float2 q = float2(as_type<half2>(pair | 0x64006400u) - half2(1024.0h));
      w.thread_elements()[0] = fma(q.x, scales[j], biases[j]);
      w.thread_elements()[1] = fma(q.y, scales[j], biases[j]);
      for (int t = 0; t < RT; ++t)
        simdgroup_multiply_accumulate(acc[j][t], w, x[t], acc[j][t]);
    }
  }
}
threadgroup float parts[SG][2][RT][2][32];
const int id = simdgroup_index_in_threadgroup;
for (int t = 0; t < RT; ++t)
  for (int j = 0; j < 2; ++j)
    for (int e = 0; e < 2; ++e)
      parts[id][j][t][e][lane] = acc[j][t].thread_elements()[e];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (id != 0) return;
for (int t = 0; t < RT; ++t)
  for (int e = 0; e < 2; ++e) {
    const int r = rb + 8 * t + fn + e;
    if (r < rows) for (int j = 0; j < 2; ++j) {
      float sum = 0;
      for (int i = 0; i < SG; ++i) sum += parts[i][j][t][e][lane];
      Y[size_t(r) * N + n + j * 8] = sum;
    }
  }
