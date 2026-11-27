// Single-pass multi-row affine 8-bit QMV, bit-identical to MLX's 1-row `affine_qmv_fast`.
// Adapted from MLX `mlx/backend/metal/kernels/quantized.h` (`qmv_fast_impl`, Copyright © 2023-2026 Apple Inc.).
// Reads weights, scales, and biases once across all R input rows while executing each row's exact 1-row
// reduction order (block_size=256, 8 values/lane, f32 accum, simd_sum across 32 lanes, cast to T).
constexpr int VALUES_PER_THREAD = 8;
constexpr int BLOCK_SIZE = 256;
constexpr int SCALE_STEP = GS / VALUES_PER_THREAD;
constexpr int IN_VEC_SIZE_W = K;
constexpr int IN_VEC_SIZE_G = K / GS;

const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;
const int out_row = int(threadgroup_position_in_grid.x) * (NSG * NR) + int(simd_gid) * NR;
if (out_row >= N) return;

const int last_row = metal::min(NR - 1, N - 1 - out_row);

const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * IN_VEC_SIZE_W + simd_lid * VALUES_PER_THREAD;
const device T* sc = scales + size_t(out_row) * IN_VEC_SIZE_G + simd_lid / SCALE_STEP;
const device T* bi = biases + size_t(out_row) * IN_VEC_SIZE_G + simd_lid / SCALE_STEP;

float result[NR][R];
#pragma clang loop unroll(full)
for (int row = 0; row < NR; ++row) {
  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    result[row][m] = 0.0f;
  }
}

for (int k = 0; k < K; k += BLOCK_SIZE) {
  // Prefetch all NR output rows' 8 weight bytes, scale, and bias ONCE for all R input rows.
  uint2 w2[NR];
  float s[NR];
  float b[NR];
  #pragma clang loop unroll(full)
  for (int row = 0; row < NR; ++row) {
    const int src = metal::min(row, last_row);
    w2[row] = *((const device uint2*)(ws + size_t(src) * IN_VEC_SIZE_W));
    s[row] = sc[size_t(src) * IN_VEC_SIZE_G];
    b[row] = bi[size_t(src) * IN_VEC_SIZE_G];
  }

  // Stream each input row once from L1/L2 cache across all NR prefetched weight rows.
  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    const device T* xm = x + size_t(m) * K + k + simd_lid * VALUES_PER_THREAD;
    float xv[VALUES_PER_THREAD];
    float sm = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < VALUES_PER_THREAD; ++i) {
      const float xi = static_cast<float>(xm[i]);
      xv[i] = xi;
      sm += xi;
    }

    #pragma clang loop unroll(full)
    for (int row = 0; row < NR; ++row) {
      const uint lo = w2[row].x;
      const uint hi = w2[row].y;
      float accum = 0.0f;
      accum += xv[0] * uint8_t(lo);
      accum += xv[1] * uint8_t(lo >> 8);
      accum += xv[2] * uint8_t(lo >> 16);
      accum += xv[3] * uint8_t(lo >> 24);
      accum += xv[4] * uint8_t(hi);
      accum += xv[5] * uint8_t(hi >> 8);
      accum += xv[6] * uint8_t(hi >> 16);
      accum += xv[7] * uint8_t(hi >> 24);
      result[row][m] += s[row] * accum + sm * b[row];
    }
  }

  ws += BLOCK_SIZE;
  sc += BLOCK_SIZE / GS;
  bi += BLOCK_SIZE / GS;
}

#pragma clang loop unroll(full)
for (int row = 0; row < NR; ++row) {
  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    const float v = metal::simd_sum(result[row][m]);
    if (simd_lid == 0 && row <= last_row) {
      y[size_t(m) * N + out_row + row] = static_cast<T>(v);
    }
  }
}
