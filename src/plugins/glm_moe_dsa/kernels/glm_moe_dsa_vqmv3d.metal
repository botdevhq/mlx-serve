// 3D batched multi-head 4-bit affine projection (group 64) for K = 1..8 rows across B heads (`grid.y = B`).
// Loads each row's input `x` ONCE per 512/256-block and shares it across all `NR` output weight rows (4x less
// `glm_dec_load` ALU and L1 traffic, zero register spill). 100% bit-exact to MLX 1-row `quantizedMatmul`.
// NR = 4 for K <= 4, NR = 2 for K = 5..8, NR = 1 for K = 9..16, TG = 64 (2 simdgroups/TG).
// params[0..4]: H (multiple of 64), N (multiple of 8), B (heads), in_rm (0: [1,B,K,H], 1: [K,B,H]), out_rm (0: [1,B,K,N], 1: [K,B,N]).
constexpr uint NR = (K <= 4) ? 4u : ((K <= 8) ? 2u : 1u);
const uint lane = thread_index_in_simdgroup;
const uint row0 = (thread_position_in_grid.x / 32u) * NR;
const uint head = threadgroup_position_in_grid.y;
const int H = params[0];
const int N = params[1];
const int B = params[2];
const int in_rm = params[3];
const int out_rm = params[4];
if (row0 >= uint(N) || head >= uint(B)) return;
const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
const ulong head_row = ulong(head) * ulong(N) + ulong(row0);
float r[K][NR];
for (int i = 0; i < K; i++) {
  for (uint row = 0; row < NR; row++) r[i][row] = 0.0f;
}
if ((H & 511) == 0) {
  const device uint8_t* wl = (const device uint8_t*)w + head_row * in_w + lane * 8u;
  const device T* sl = s + head_row * in_g + lane / 4u;
  const device T* bl = b + head_row * in_g + lane / 4u;
  float xt[16];
  for (int k = 0; k < H; k += 512) {
    ushort4 wv[NR];
    float sv[NR], bv[NR];
    for (uint row = 0; row < NR; row++) {
      wv[row] = *((const device ushort4*)(wl + row * in_w));
      sv[row] = float(sl[row * in_g]);
      bv[row] = float(bl[row * in_g]);
    }
    for (int i = 0; i < K; i++) {
      const ulong xbase = (in_rm != 0 ? (ulong(i) * ulong(B) + ulong(head)) : (ulong(head) * ulong(K) + ulong(i))) * ulong(H);
      const float sum = glm_dec_load<T>(x + xbase + k + lane * 16u, xt);
      for (uint row = 0; row < NR; row++) {
        r[i][row] += glm_dec_qdot_u4(wv[row], xt, sv[row], bv[row], sum);
      }
    }
    wl += 256;
    sl += 8;
    bl += 8;
  }
} else {
  const device uint8_t* wl = (const device uint8_t*)w + head_row * in_w + lane * 4u;
  const device T* sl = s + head_row * in_g + lane / 8u;
  const device T* bl = b + head_row * in_g + lane / 8u;
  float xt[8];
  for (int k = 0; k < H; k += 256) {
    if (k + int(lane) * 8 < H) {
      ushort2 wv[NR];
      float sv[NR], bv[NR];
      for (uint row = 0; row < NR; row++) {
        wv[row] = *((const device ushort2*)(wl + row * in_w));
        sv[row] = float(sl[row * in_g]);
        bv[row] = float(bl[row * in_g]);
      }
      for (int i = 0; i < K; i++) {
        const ulong xbase = (in_rm != 0 ? (ulong(i) * ulong(B) + ulong(head)) : (ulong(head) * ulong(K) + ulong(i))) * ulong(H);
        const float sum = glm_dec_load8<T>(x + xbase + k + lane * 8u, xt);
        for (uint row = 0; row < NR; row++) {
          r[i][row] += glm_dec_qdot8_u2(wv[row], xt, sv[row], bv[row], sum);
        }
      }
    }
    wl += 128;
    sl += 4;
    bl += 4;
  }
}
for (int i = 0; i < K; i++) {
  const ulong dst = (out_rm != 0 ? (ulong(i) * ulong(B) + ulong(head)) : (ulong(head) * ulong(K) + ulong(i))) * ulong(N) + row0;
  for (uint row = 0; row < NR; row++) {
    const float v = simd_sum(r[i][row]);
    if (lane == 0u) out[dst + row] = static_cast<T>(v);
  }
}