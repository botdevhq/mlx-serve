// Single-pass multi-row dense GEMV, bit-identical to MLX's 1-row `GEMVKernel` (BN=1, SM=1, SN=32, TM=4, TN=4).
// Adapted from MLX `mlx/backend/metal/kernels/gemv.h` (`GEMVKernel`, Copyright © 2023-2024 Apple Inc.).
// Reads dense weights [N, K] once across all R input rows while executing each row's exact 1-row
// reduction order (blockN=128, TN=4, f32 accum, simd_shuffle_down tree reduction, cast to T).
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int BLOCK_N = 128; // 32 * 4

const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;
int out_row = int(threadgroup_position_in_grid.x) * (NSG * TM) + int(simd_gid) * TM;
if (out_row >= N) return;
out_row = (out_row + TM <= N) ? out_row : (N - TM);

const device T* mat = w + size_t(out_row) * K;

float result[TM][R];
#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm) {
  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    result[tm][m] = 0.0f;
  }
}

const int n_iter = K / BLOCK_N;
const int leftover = K - n_iter * BLOCK_N;
int bn = int(simd_lid) * TN;

for (int it_k = 0; it_k < n_iter; ++it_k) {
  T inter[TM][TN];
  #pragma clang loop unroll(full)
  for (int tm = 0; tm < TM; ++tm) {
    const device T* mr = mat + size_t(tm) * K + bn;
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) {
      inter[tm][tn] = mr[tn];
    }
  }

  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    const device T* xm = x + size_t(m) * K + bn;
    float xv[TN];
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) {
      xv[tn] = static_cast<float>(xm[tn]);
    }
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        result[tm][m] += inter[tm][tn] * xv[tn];
      }
    }
  }
  bn += BLOCK_N;
}

if (leftover > 0) {
  T inter[TM][TN];
  #pragma clang loop unroll(full)
  for (int tm = 0; tm < TM; ++tm) {
    const device T* mr = mat + size_t(tm) * K;
    if (bn + TN <= K) {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        inter[tm][tn] = mr[bn + tn];
      }
    } else {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        inter[tm][tn] = (bn + tn < K) ? mr[bn + tn] : T(0);
      }
    }
  }

  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    const device T* xm = x + size_t(m) * K;
    float xv[TN];
    if (bn + TN <= K) {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        xv[tn] = static_cast<float>(xm[bn + tn]);
      }
    } else {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        xv[tn] = (bn + tn < K) ? static_cast<float>(xm[bn + tn]) : 0.0f;
      }
    }
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) {
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn) {
        result[tm][m] += inter[tm][tn] * xv[tn];
      }
    }
  }
}

#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm) {
  #pragma clang loop unroll(full)
  for (int m = 0; m < R; ++m) {
    #pragma clang loop unroll(full)
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[tm][m] += metal::simd_shuffle_down(result[tm][m], sn);
    }
  }
}

if (simd_lid == 0) {
  #pragma clang loop unroll(full)
  for (int tm = 0; tm < TM; ++tm) {
    #pragma clang loop unroll(full)
    for (int m = 0; m < R; ++m) {
      y[size_t(m) * N + out_row + tm] = static_cast<T>(result[tm][m]);
    }
  }
}
