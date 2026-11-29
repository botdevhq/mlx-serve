// The 4-bit affine matrix-vector product as MLX's `qmv_fast` computes it (mlx/backend/metal/kernels/quantized.h:
// `load_vector`, `qdot` and `qmv_fast_impl` at bits 4), value for value: a lane owns 16 inputs of each block of 512,
// a simdgroup four output rows, each row's sum is the lanes' partial sums over the blocks in order under `simd_sum`.
// A fused launch that keeps these expressions gives `quantized_matmul`'s and `gather_qmm`'s bits at one row.

template <typename T>
inline float glm_dec_load(const device T* x, thread float* x_thread) {
  float sum = 0;
  const device vec<T, 4>* xv = (const device vec<T, 4>*)x;
  for (int i = 0; i < 4; i++) {
    const vec<T, 4> v = xv[i];
    const float v0 = float(v[0]);
    const float v1 = float(v[1]);
    const float v2 = float(v[2]);
    const float v3 = float(v[3]);
    sum += v0 + v1 + v2 + v3;
    x_thread[4 * i] = v0;
    x_thread[4 * i + 1] = v1 / 16.0f;
    x_thread[4 * i + 2] = v2 / 256.0f;
    x_thread[4 * i + 3] = v3 / 4096.0f;
  }
  return sum;
}

inline float glm_dec_qdot_u4(ushort4 ws, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x_thread[0] * (ws.x & 0x000f) + x_thread[1] * (ws.x & 0x00f0) + x_thread[2] * (ws.x & 0x0f00) + x_thread[3] * (ws.x & 0xf000));
  accum += (x_thread[4] * (ws.y & 0x000f) + x_thread[5] * (ws.y & 0x00f0) + x_thread[6] * (ws.y & 0x0f00) + x_thread[7] * (ws.y & 0xf000));
  accum += (x_thread[8] * (ws.z & 0x000f) + x_thread[9] * (ws.z & 0x00f0) + x_thread[10] * (ws.z & 0x0f00) + x_thread[11] * (ws.z & 0xf000));
  accum += (x_thread[12] * (ws.w & 0x000f) + x_thread[13] * (ws.w & 0x00f0) + x_thread[14] * (ws.w & 0x0f00) + x_thread[15] * (ws.w & 0xf000));
  return scale * accum + sum * bias;
}

inline void glm_dec_unpack_f16(ushort4 ws, thread float* wf) {
  wf[0] = float(ws.x & 0x000fu);
  wf[1] = float(ws.x & 0x00f0u);
  wf[2] = float(ws.x & 0x0f00u);
  wf[3] = float(ws.x & 0xf000u);
  wf[4] = float(ws.y & 0x000fu);
  wf[5] = float(ws.y & 0x00f0u);
  wf[6] = float(ws.y & 0x0f00u);
  wf[7] = float(ws.y & 0xf000u);
  wf[8] = float(ws.z & 0x000fu);
  wf[9] = float(ws.z & 0x00f0u);
  wf[10] = float(ws.z & 0x0f00u);
  wf[11] = float(ws.z & 0xf000u);
  wf[12] = float(ws.w & 0x000fu);
  wf[13] = float(ws.w & 0x00f0u);
  wf[14] = float(ws.w & 0x0f00u);
  wf[15] = float(ws.w & 0xf000u);
}

inline float glm_dec_qdot_f16(const thread float* wf, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x_thread[0] * wf[0] + x_thread[1] * wf[1] + x_thread[2] * wf[2] + x_thread[3] * wf[3]);
  accum += (x_thread[4] * wf[4] + x_thread[5] * wf[5] + x_thread[6] * wf[6] + x_thread[7] * wf[7]);
  accum += (x_thread[8] * wf[8] + x_thread[9] * wf[9] + x_thread[10] * wf[10] + x_thread[11] * wf[11]);
  accum += (x_thread[12] * wf[12] + x_thread[13] * wf[13] + x_thread[14] * wf[14] + x_thread[15] * wf[15]);
  return scale * accum + sum * bias;
}

inline float glm_dec_qdot_f16_tg(const thread float* wf, const threadgroup float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x_thread[0] * wf[0] + x_thread[1] * wf[1] + x_thread[2] * wf[2] + x_thread[3] * wf[3]);
  accum += (x_thread[4] * wf[4] + x_thread[5] * wf[5] + x_thread[6] * wf[6] + x_thread[7] * wf[7]);
  accum += (x_thread[8] * wf[8] + x_thread[9] * wf[9] + x_thread[10] * wf[10] + x_thread[11] * wf[11]);
  accum += (x_thread[12] * wf[12] + x_thread[13] * wf[13] + x_thread[14] * wf[14] + x_thread[15] * wf[15]);
  return scale * accum + sum * bias;
}

inline float glm_dec_qdot_f16_dev(const thread float* wf, const device float* xv, float scale, float bias, float sum) {
  const float4 x0 = *((const device float4*)(xv));
  const float4 x1 = *((const device float4*)(xv + 4));
  const float4 x2 = *((const device float4*)(xv + 8));
  const float4 x3 = *((const device float4*)(xv + 12));
  float accum = 0;
  accum += (x0.x * wf[0] + x0.y * wf[1] + x0.z * wf[2] + x0.w * wf[3]);
  accum += (x1.x * wf[4] + x1.y * wf[5] + x1.z * wf[6] + x1.w * wf[7]);
  accum += (x2.x * wf[8] + x2.y * wf[9] + x2.z * wf[10] + x2.w * wf[11]);
  accum += (x3.x * wf[12] + x3.y * wf[13] + x3.z * wf[14] + x3.w * wf[15]);
  return scale * accum + sum * bias;
}

inline float glm_dec_qdot_u4_v4(ushort4 ws, float4 x0, float4 x1, float4 x2, float4 x3, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x0.x * (ws.x & 0x000f) + x0.y * (ws.x & 0x00f0) + x0.z * (ws.x & 0x0f00) + x0.w * (ws.x & 0xf000));
  accum += (x1.x * (ws.y & 0x000f) + x1.y * (ws.y & 0x00f0) + x1.z * (ws.y & 0x0f00) + x1.w * (ws.y & 0xf000));
  accum += (x2.x * (ws.z & 0x000f) + x2.y * (ws.z & 0x00f0) + x2.z * (ws.z & 0x0f00) + x2.w * (ws.z & 0xf000));
  accum += (x3.x * (ws.w & 0x000f) + x3.y * (ws.w & 0x00f0) + x3.z * (ws.w & 0x0f00) + x3.w * (ws.w & 0xf000));
  return scale * accum + sum * bias;
}

inline void glm_dec_unpack8_f8(ushort2 ws, thread float* wf) {
  wf[0] = float(ws.x & 0x000fu);
  wf[1] = float(ws.x & 0x00f0u);
  wf[2] = float(ws.x & 0x0f00u);
  wf[3] = float(ws.x & 0xf000u);
  wf[4] = float(ws.y & 0x000fu);
  wf[5] = float(ws.y & 0x00f0u);
  wf[6] = float(ws.y & 0x0f00u);
  wf[7] = float(ws.y & 0xf000u);
}

inline float glm_dec_qdot8_f8(const thread float* wf, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x_thread[0] * wf[0] + x_thread[1] * wf[1] + x_thread[2] * wf[2] + x_thread[3] * wf[3]);
  accum += (x_thread[4] * wf[4] + x_thread[5] * wf[5] + x_thread[6] * wf[6] + x_thread[7] * wf[7]);
  return scale * accum + sum * bias;
}

inline float glm_dec_qdot(const device uint8_t* w, const thread float* x_thread, float scale, float bias, float sum) {
  return glm_dec_qdot_u4(*((const device ushort4*)w), x_thread, scale, bias, sum);
}

// 8-value lane load & 4-bit qdot matching MLX's `qmv_impl` (`packs_per_thread = 1`, `values_per_thread = 8`,
// `block_size = 256`) for H < 512 and H % 64 == 0 (e.g., GLM-5.3 `embed_q` H = 192).
template <typename T>
inline float glm_dec_load8(const device T* x, thread float* x_thread) {
  float sum = 0;
  const device vec<T, 4>* xv = (const device vec<T, 4>*)x;
  for (int i = 0; i < 2; i++) {
    const vec<T, 4> v = xv[i];
    const float v0 = float(v[0]);
    const float v1 = float(v[1]);
    const float v2 = float(v[2]);
    const float v3 = float(v[3]);
    sum += v0 + v1 + v2 + v3;
    x_thread[4 * i] = v0;
    x_thread[4 * i + 1] = v1 / 16.0f;
    x_thread[4 * i + 2] = v2 / 256.0f;
    x_thread[4 * i + 3] = v3 / 4096.0f;
  }
  return sum;
}

inline float glm_dec_qdot8_u2(ushort2 ws, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x_thread[0] * (ws.x & 0x000f) + x_thread[1] * (ws.x & 0x00f0) + x_thread[2] * (ws.x & 0x0f00) + x_thread[3] * (ws.x & 0xf000));
  accum += (x_thread[4] * (ws.y & 0x000f) + x_thread[5] * (ws.y & 0x00f0) + x_thread[6] * (ws.y & 0x0f00) + x_thread[7] * (ws.y & 0xf000));
  return scale * accum + sum * bias;
}

inline float glm_dec_qdot8(const device uint8_t* w, const thread float* x_thread, float scale, float bias, float sum) {
  return glm_dec_qdot8_u2(*((const device ushort2*)w), x_thread, scale, bias, sum);
}

// Four output rows of two projections over the same input (gate and up): `wa` / `sa` / `ba` and `wb` / `sb` / `bb`
// point at the first of the four rows of each (rows of IN / 2 bytes and IN / 64 groups), `x` at the input.
template <typename T, int IN>
inline void glm_dec_qmv4x2(const device uint8_t* wa, const device T* sa, const device T* ba, const device uint8_t* wb, const device T* sb, const device T* bb, const device T* x, uint lane, thread float* ra, thread float* rb) {
  constexpr int in_w = IN / 2, in_g = IN / 64;
  float x_thread[16];
  wa += lane * 8;
  wb += lane * 8;
  sa += lane / 4;
  ba += lane / 4;
  sb += lane / 4;
  bb += lane / 4;
  x += lane * 16;
  for (int row = 0; row < 4; row++) ra[row] = rb[row] = 0;
  for (int k = 0; k < IN; k += 512) {
    float sum = glm_dec_load<T>(x, x_thread);
    for (int row = 0; row < 4; row++) {
      float s = sa[row * in_g];
      float b = ba[row * in_g];
      ra[row] += glm_dec_qdot(wa + row * in_w, x_thread, s, b, sum);
    }
    for (int row = 0; row < 4; row++) {
      float s = sb[row * in_g];
      float b = bb[row * in_g];
      rb[row] += glm_dec_qdot(wb + row * in_w, x_thread, s, b, sum);
    }
    wa += 256;
    wb += 256;
    sa += 8;
    ba += 8;
    sb += 8;
    bb += 8;
    x += 512;
  }
  for (int row = 0; row < 4; row++) {
    ra[row] = simd_sum(ra[row]);
    rb[row] = simd_sum(rb[row]);
  }
}

// Four output rows of one projection (single 64-bit `ushort4` weight loads, matching MLX `qmv_fast_impl`).
template <typename T, int IN>
inline void glm_dec_qmv4(const device uint8_t* w, const device T* sc, const device T* bi, const device T* x, uint lane, thread float* r) {
  constexpr int in_w = IN / 2, in_g = IN / 64;
  float x_thread[16];
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  x += lane * 16;
  for (int row = 0; row < 4; row++) r[row] = 0;
  for (int k = 0; k < IN; k += 512) {
    float sum = glm_dec_load<T>(x, x_thread);
    for (int row = 0; row < 4; row++) {
      float s = sc[row * in_g];
      float b = bi[row * in_g];
      r[row] += glm_dec_qdot(w + row * in_w, x_thread, s, b, sum);
    }
    w += 256;
    sc += 8;
    bi += 8;
    x += 512;
  }
  for (int row = 0; row < 4; row++) r[row] = simd_sum(r[row]);
}

// Two output rows of one projection (lean register footprint: ~24 regs, full GPU occupancy).
template <typename T, int IN>
inline void glm_dec_qmv2(const device uint8_t* w, const device T* sc, const device T* bi, const device T* x, uint lane, thread float* r) {
  constexpr int in_w = IN / 2, in_g = IN / 64;
  float x_thread[16];
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  x += lane * 16;
  r[0] = 0;
  r[1] = 0;
  for (int k = 0; k < IN; k += 512) {
    float sum = glm_dec_load<T>(x, x_thread);
    r[0] += glm_dec_qdot(w, x_thread, float(sc[0]), float(bi[0]), sum);
    r[1] += glm_dec_qdot(w + in_w, x_thread, float(sc[in_g]), float(bi[in_g]), sum);
    w += 256;
    sc += 8;
    bi += 8;
    x += 512;
  }
  r[0] = simd_sum(r[0]);
  r[1] = simd_sum(r[1]);
}

inline void glm_dec_unpack_h16(ushort4 ws, thread half* wh) {
  wh[0] = half(ws.x & 0x000fu);
  wh[1] = half(ws.x & 0x00f0u);
  wh[2] = half(ws.x & 0x0f00u);
  wh[3] = half(ws.x & 0xf000u);
  wh[4] = half(ws.y & 0x000fu);
  wh[5] = half(ws.y & 0x00f0u);
  wh[6] = half(ws.y & 0x0f00u);
  wh[7] = half(ws.y & 0xf000u);
  wh[8] = half(ws.z & 0x000fu);
  wh[9] = half(ws.z & 0x00f0u);
  wh[10] = half(ws.z & 0x0f00u);
  wh[11] = half(ws.z & 0xf000u);
  wh[12] = half(ws.w & 0x000fu);
  wh[13] = half(ws.w & 0x00f0u);
  wh[14] = half(ws.w & 0x0f00u);
  wh[15] = half(ws.w & 0xf000u);
}

inline float glm_dec_qdot_h16(const thread half* wh, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0;
  accum += (xt[0] * float(wh[0]) + xt[1] * float(wh[1]) + xt[2] * float(wh[2]) + xt[3] * float(wh[3]));
  accum += (xt[4] * float(wh[4]) + xt[5] * float(wh[5]) + xt[6] * float(wh[6]) + xt[7] * float(wh[7]));
  accum += (xt[8] * float(wh[8]) + xt[9] * float(wh[9]) + xt[10] * float(wh[10]) + xt[11] * float(wh[11]));
  accum += (xt[12] * float(wh[12]) + xt[13] * float(wh[13]) + xt[14] * float(wh[14]) + xt[15] * float(wh[15]));
  return scale * accum + sum * bias;
}

inline void glm_dec_unpack8_h8(ushort2 ws, thread half* wh) {
  wh[0] = half(ws.x & 0x000fu);
  wh[1] = half(ws.x & 0x00f0u);
  wh[2] = half(ws.x & 0x0f00u);
  wh[3] = half(ws.x & 0xf000u);
  wh[4] = half(ws.y & 0x000fu);
  wh[5] = half(ws.y & 0x00f0u);
  wh[6] = half(ws.y & 0x0f00u);
  wh[7] = half(ws.y & 0xf000u);
}

inline float glm_dec_qdot8_h8(const thread half* wh, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0;
  accum += (xt[0] * float(wh[0]) + xt[1] * float(wh[1]) + xt[2] * float(wh[2]) + xt[3] * float(wh[3]));
  accum += (xt[4] * float(wh[4]) + xt[5] * float(wh[5]) + xt[6] * float(wh[6]) + xt[7] * float(wh[7]));
  return scale * accum + sum * bias;
}

// Two output rows of one projection across G input rows (1 <= G <= 4): ZERO barriers, TG=64, bit-exact `half`
// nibble unpack (`wh0` + `wh1` = 16 32-bit regs total!) so `x` is loaded ONCE per row `m` (2x less L1/ALU!).
template <typename T, int IN, int G>
inline void glm_dec_qmv2_mr(
    const device uint8_t* w, const device T* sc, const device T* bi,
    const device T* h, const thread uint* hrows, uint lane,
    thread float (&r)[G][2]) {
  constexpr int in_w = IN / 2, in_g = IN / 64;
  float x_thread[16];
  half wh0[16];
  half wh1[16];
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  for (int m = 0; m < G; m++) {
    r[m][0] = 0.0f;
    r[m][1] = 0.0f;
  }
  for (int k = 0; k < IN; k += 512) {
    const ushort4 w0 = *((const device ushort4*)w);
    const ushort4 w1 = *((const device ushort4*)(w + in_w));
    const float s0 = float(sc[0]);
    const float b0 = float(bi[0]);
    const float s1 = float(sc[in_g]);
    const float b1 = float(bi[in_g]);
    glm_dec_unpack_h16(w0, wh0);
    glm_dec_unpack_h16(w1, wh1);
    for (int m = 0; m < G; m++) {
      const float sum = glm_dec_load<T>(h + ulong(hrows[m]) * ulong(IN) + ulong(k) + ulong(lane) * 16ul, x_thread);
      r[m][0] += glm_dec_qdot_h16(wh0, x_thread, s0, b0, sum);
      r[m][1] += glm_dec_qdot_h16(wh1, x_thread, s1, b1, sum);
    }
    w += 256;
    sc += 8;
    bi += 8;
  }
  for (int m = 0; m < G; m++) {
    r[m][0] = simd_sum(r[m][0]);
    r[m][1] = simd_sum(r[m][1]);
  }
}

inline float glm_dec_qdot_h16_v4(const thread half* wh, float4 x0, float4 x1, float4 x2, float4 x3, float scale, float bias, float sum) {
  float accum = 0;
  accum += (x0.x * float(wh[0]) + x0.y * float(wh[1]) + x0.z * float(wh[2]) + x0.w * float(wh[3]));
  accum += (x1.x * float(wh[4]) + x1.y * float(wh[5]) + x1.z * float(wh[6]) + x1.w * float(wh[7]));
  accum += (x2.x * float(wh[8]) + x2.y * float(wh[9]) + x2.z * float(wh[10]) + x2.w * float(wh[11]));
  accum += (x3.x * float(wh[12]) + x3.y * float(wh[13]) + x3.z * float(wh[14]) + x3.w * float(wh[15]));
  return scale * accum + sum * bias;
}

template <typename T>
inline void glm_dec_load_tg_row(const device T* row_ptr, uint lane, threadgroup float4* dst_xv, threadgroup float* dst_xs) {
  float xt[16];
  const float sum = glm_dec_load<T>(row_ptr + ulong(lane) * 16ul, xt);
  dst_xv[0u * 32u + lane] = float4(xt[0], xt[1], xt[2], xt[3]);
  dst_xv[1u * 32u + lane] = float4(xt[4], xt[5], xt[6], xt[7]);
  dst_xv[2u * 32u + lane] = float4(xt[8], xt[9], xt[10], xt[11]);
  dst_xv[3u * 32u + lane] = float4(xt[12], xt[13], xt[14], xt[15]);
  dst_xs[lane] = sum;
}

// Runtime-H 1-barrier double-buffered TG-shared NR=2 4-bit affine GEMV (`TG = 256` = 8 SGs, K = 2..16):
// - Stores raw `vec<T, 4>` in TG SRAM (1152 B/row: <= 13.5 KiB double-buffered for K<=6, 9.0 KiB at K=8, <= 18 KiB at K=16)
//   so K=2..14 stay strictly under 16 KiB TG SRAM (2x higher TG occupancy on Apple M5 Ultra vs float4's 17 KiB at K=4,8!).
// - Pre-issues DRAM weight loads (`w0/w1/sc/bi`) BEFORE the single `threadgroup_barrier` to overlap DRAM latency.
// - Scales nibbles on read with exact powers of 2 (`1/16, 1/256, 1/4096`): 0 bit diffs vs MLX `qmv_fast`.
template <typename T>
inline void glm_dec_load_tg_row_t(const device T* row_ptr, uint lane, threadgroup vec<T, 4>* dst_xv, threadgroup float* dst_xs) {
  const device vec<T, 4>* xv = (const device vec<T, 4>*)(row_ptr + ulong(lane) * 16ul);
  float sum = 0.0f;
  for (int i = 0; i < 4; i++) {
    const vec<T, 4> v = xv[i];
    dst_xv[uint(i) * 32u + lane] = v;
    sum += float(v[0]) + float(v[1]) + float(v[2]) + float(v[3]);
  }
  dst_xs[lane] = sum;
}

// Zero-barrier runtime-H NR=2 4-bit affine GEMV for `count <= 4` rows starting at `i0` (`TG = 64`, 0 TG SRAM,
// 0 barriers): loads 2 weight rows (`w0/w1` = 4 32-bit regs) ONCE per 512-block and streams `x[i0..i0+count-1]`
// in 4-element chunks directly from L1 cache (`<= 8` accum regs -> stays below Apple GPU occupancy cliff across
// all K = 2..16). Exact `qmv_fast` reduction order: 0 bit diffs vs MLX 1-row `quantizedMatmul`.
template <typename T, int MAX_C>
inline void glm_dec_qmv2_l1_slice_h(
    const device uint8_t* w, const device T* sc, const device T* bi,
    const device T* x, int H, uint lane, int i0, int count,
    thread float (&r)[MAX_C][2]) {
  const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  for (int i = 0; i < count; i++) {
    r[i][0] = 0.0f;
    r[i][1] = 0.0f;
  }
  for (int k = 0; k < H; k += 512) {
    const ushort4 w0 = *((const device ushort4*)w);
    const ushort4 w1 = *((const device ushort4*)(w + in_w));
    const float s0 = float(sc[0]);
    const float b0 = float(bi[0]);
    const float s1 = float(sc[in_g]);
    const float b1 = float(bi[in_g]);
    for (int i = 0; i < count; i++) {
      const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + ulong(i0 + i) * ulong(H) + ulong(k) + ulong(lane) * 16ul);
      float sum = 0.0f;
      float a0 = 0.0f;
      float a1 = 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        const vec<T, 4> v = xv[c];
        const float v0 = float(v[0]);
        const float v1 = float(v[1]);
        const float v2 = float(v[2]);
        const float v3 = float(v[3]);
        sum += v0 + v1 + v2 + v3;
        const float x0 = v0;
        const float x1 = v1 / 16.0f;
        const float x2 = v2 / 256.0f;
        const float x3 = v3 / 4096.0f;
        const ushort m0 = w0[c];
        const ushort m1 = w1[c];
        a0 += (x0 * (m0 & 0x000f) + x1 * (m0 & 0x00f0) + x2 * (m0 & 0x0f00) + x3 * (m0 & 0xf000));
        a1 += (x0 * (m1 & 0x000f) + x1 * (m1 & 0x00f0) + x2 * (m1 & 0x0f00) + x3 * (m1 & 0xf000));
      }
      r[i][0] += s0 * a0 + sum * b0;
      r[i][1] += s1 * a1 + sum * b1;
    }
    w += 256;
    sc += 8;
    bi += 8;
  }
  for (int i = 0; i < count; i++) {
    r[i][0] = simd_sum(r[i][0]);
    r[i][1] = simd_sum(r[i][1]);
  }
}

template <typename T, int K>
inline void glm_dec_qmv2_tg_h(
    const device uint8_t* w, const device T* sc, const device T* bi,
    const device T* x, int H, uint sgi, uint lane, bool active,
    threadgroup vec<T, 4>* tg_xv, threadgroup float* tg_xs,
    thread float (&r)[K][2]) {
  constexpr int NB = (K <= 8) ? 2 : 1;
  const ulong in_w = ulong(H) / 2, in_g = ulong(H) / 64;
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  for (int i = 0; i < K; i++) {
    r[i][0] = 0.0f;
    r[i][1] = 0.0f;
  }
  int buf = 0;
  for (int k = 0; k < H; k += 512) {
    ushort4 w0 = ushort4(0), w1 = ushort4(0);
    float s0 = 0.0f, b0 = 0.0f, s1 = 0.0f, b1 = 0.0f;
    if (active) {
      w0 = *((const device ushort4*)w);
      w1 = *((const device ushort4*)(w + in_w));
      s0 = float(sc[0]);
      b0 = float(bi[0]);
      s1 = float(sc[in_g]);
      b1 = float(bi[in_g]);
      w += 256;
      sc += 8;
      bi += 8;
    }
    const uint xv_off = uint(buf) * uint(K) * 128u;
    const uint xs_off = uint(buf) * uint(K) * 32u;
    for (uint ri = sgi; ri < uint(K); ri += 8u) {
      glm_dec_load_tg_row_t<T>(x + ulong(ri) * ulong(H) + ulong(k), lane, tg_xv + xv_off + ri * 128u, tg_xs + xs_off + ri * 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      for (int i = 0; i < K; i++) {
        const threadgroup vec<T, 4>* rx = tg_xv + xv_off + uint(i) * 128u;
        const vec<T, 4> v0 = rx[0u * 32u + lane];
        const vec<T, 4> v1 = rx[1u * 32u + lane];
        const vec<T, 4> v2 = rx[2u * 32u + lane];
        const vec<T, 4> v3 = rx[3u * 32u + lane];
        const float4 x0 = float4(float(v0[0]), float(v0[1]) * (1.0f / 16.0f), float(v0[2]) * (1.0f / 256.0f), float(v0[3]) * (1.0f / 4096.0f));
        const float4 x1 = float4(float(v1[0]), float(v1[1]) * (1.0f / 16.0f), float(v1[2]) * (1.0f / 256.0f), float(v1[3]) * (1.0f / 4096.0f));
        const float4 x2 = float4(float(v2[0]), float(v2[1]) * (1.0f / 16.0f), float(v2[2]) * (1.0f / 256.0f), float(v2[3]) * (1.0f / 4096.0f));
        const float4 x3 = float4(float(v3[0]), float(v3[1]) * (1.0f / 16.0f), float(v3[2]) * (1.0f / 256.0f), float(v3[3]) * (1.0f / 4096.0f));
        const float sum = tg_xs[xs_off + uint(i) * 32u + lane];
        r[i][0] += glm_dec_qdot_u4_v4(w0, x0, x1, x2, x3, s0, b0, sum);
        r[i][1] += glm_dec_qdot_u4_v4(w1, x0, x1, x2, x3, s1, b1, sum);
      }
    }
    if constexpr (NB == 2) {
      buf ^= 1;
    } else {
      if (k + 512 < H) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (active) {
    for (int i = 0; i < K; i++) {
      r[i][0] = simd_sum(r[i][0]);
      r[i][1] = simd_sum(r[i][1]);
    }
  }
}

// Four output rows of one projection across G input rows (2 <= G <= 4): loads each weight row's `ushort4`, scale,
// and bias ONCE per 512-block into registers, then reuses across all G input rows (zero redundant device loads).
template <typename T, int IN, int G>
inline void glm_dec_qmv4_mr(
    const device uint8_t* w, const device T* sc, const device T* bi,
    const device T* h, const thread uint* hrows, uint lane,
    thread float (&r)[G][4]) {
  constexpr int in_w = IN / 2, in_g = IN / 64;
  float x_thread[16];
  w += lane * 8;
  sc += lane / 4;
  bi += lane / 4;
  for (int m = 0; m < G; m++) {
    for (int row = 0; row < 4; row++) r[m][row] = 0;
  }
  for (int k = 0; k < IN; k += 512) {
    ushort4 wv[4];
    float sv[4], bv[4];
    for (int row = 0; row < 4; row++) {
      wv[row] = *((const device ushort4*)(w + row * in_w));
      sv[row] = float(sc[row * in_g]);
      bv[row] = float(bi[row * in_g]);
    }
    for (int m = 0; m < G; m++) {
      float sum = glm_dec_load<T>(h + ulong(hrows[m]) * ulong(IN) + k + lane * 16, x_thread);
      for (int row = 0; row < 4; row++) {
        r[m][row] += glm_dec_qdot_u4(wv[row], x_thread, sv[row], bv[row], sum);
      }
    }
    w += 256;
    sc += 8;
    bi += 8;
  }
  for (int m = 0; m < G; m++) {
    for (int row = 0; row < 4; row++) r[m][row] = simd_sum(r[m][row]);
  }
}

// MLX's Sigmoid and Multiply on T (unary_ops.h, binary_ops.h): `silu(gate) * up` as the compiled silu and the
// multiply round it, each result in T.
template <typename T>
inline T glm_dec_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

template <typename T>
inline T glm_dec_mul(T x, T y) {
  return x * y;
}

template <typename T>
inline T glm_dec_add(T x, T y) {
  return x + y;
}

template <typename T>
inline T glm_dec_act(float gate, float up) {
  const T g = static_cast<T>(gate);
  const T u = static_cast<T>(up);
  return glm_dec_mul<T>(glm_dec_mul<T>(g, glm_dec_sigmoid<T>(g)), u);
}

// From here products and sums are rounded apart: the routed combine's f32 weighted sum (glm_moe_dsa_combine).
#pragma METAL fp contract(off)

template <typename T>
inline float glm_dec_weigh(float acc, T y, float w) {
  const float p = float(y) * w;
  return acc + p;
}
