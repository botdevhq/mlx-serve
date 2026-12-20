// The tensor unit multiplies BF16 activations by exact byte codes.
// Apply the two affine terms in float without materializing a dequantized tile.
constexpr int BN = 32;
const ushort lane = thread_index_in_simdgroup;
const int rows = X_shape[0];
// Neighboring row tiles traverse the same packed columns.
const int blocks = int(threadgroups_per_grid.y);
const int tg = int(threadgroup_position_in_grid.x) + int(threadgroup_position_in_grid.y) * (N / BN);
const int rb = (tg % blocks) * BM;
const int n0 = (tg / blocks) * BN;
constexpr int KG = K / GS;
constexpr auto desc = matmul2d_descriptor(BM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG>> op;
tensor<device bfloat, dextents<int, 2>, tensor_inline> a((device bfloat*)X + size_t(rb) * K, dextents<int, 2>(K, min(BM, rows - rb)));
tensor<device uint8_t, dextents<int, 2>, tensor_inline> b((device uint8_t*)W + size_t(n0) * K, dextents<int, 2>(K, BN));
auto p = op.template get_destination_cooperative_tensor<decltype(a.slice(0, 0)), decltype(b.slice(0, 0)), float>();
constexpr int CAP = BM * BN / (SG * 32);
float acc[CAP];
ushort row[CAP], col[CAP];
for (int i = 0; i < CAP; ++i) {
  auto idx = p.get_multidimensional_index(i);
  col[i] = idx[0];
  row[i] = idx[1];
  acc[i] = 0.0f;
}
for (int g = 0; g < KG; ++g) {
  auto xg = a.slice(g * GS, 0);
  auto wg = b.slice(g * GS, 0);
  op.run(xg, wg, p);
  const size_t index = size_t(n0 + lane) * KG + g;
  const float scale = float(SC[index]), bias = float(BI[index]);
  constexpr int chunks = (BM + 31) / 32;
  float sums[chunks];
  for (int j = 0; j < chunks; ++j)
    sums[j] = XS[size_t(min(rows - 1, rb + j * 32 + int(lane))) * KG + g];
  for (int i = 0; i < CAP; ++i) {
    // The source lane may own a different half of a 64-row tile.
    const ushort src = ushort(row[i] % 32);
    float xs = simd_shuffle(sums[0], src);
    if constexpr (chunks == 2) {
      const float upper = simd_shuffle(sums[1], src);
      xs = row[i] >= 32 ? upper : xs;
    }
    acc[i] = fma(simd_shuffle(scale, col[i]), p[i], fma(simd_shuffle(bias, col[i]), xs, acc[i]));
  }
}
for (int i = 0; i < CAP; ++i)
  if (rb + row[i] < rows) Y[size_t(rb + row[i]) * N + n0 + col[i]] = acc[i];
