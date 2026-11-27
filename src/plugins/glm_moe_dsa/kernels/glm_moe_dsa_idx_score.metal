// Multi-row bf16 NAX indexer scorer (relaxed_precision = false) for K = 32 index heads, 128 head dim, R = 1..8 rows.
// Computes scores[0, r, n] = sum_{h=0..31} max(dot(iq[0, h, r, :], ik[0, 0, n, :]), 0) * wts[r, h] with causal masking
// (n >= start + r + 1 -> -INFINITY). Adjacent TGs serve the R rows of a key tile range so bf16 keys are read ONCE.
// `iq` [1, 32, R, 128] (T), `wts` [R, 32] (f32, pre-scaled), `ik` [1, 1, L_kv, 128] (T).
// params[0..2]: R, start, L_kv. Launch: grid (128 * nranges * R, 1, 1), threadgroup (128, 1, 1). Output `scores` [1, R, L_kv] (f32).
constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
const uint lane = thread_index_in_simdgroup;
const int R = params[0];
const int start = params[1];
const int nkeys = params[2];
const int row = int(threadgroup_position_in_grid.x) % R;
const int nranges = int(threadgroups_per_grid.x) / R;
const int nstreams = int(threads_per_threadgroup.x / 32u);
const ushort qid = lane >> 2;
const ushort fm = (qid & 4) | ((lane >> 1) & 3);
const ushort f4 = (qid & 2) | (lane & 1);

auto ct_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b0 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b1 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b2 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b3 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b4 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b5 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b6 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b7 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b0)>, float>();
#define LOAD_B(KS, CT) { \
  const int d0_ = ((KS) >> 1) * 32 + f4 * 8 + ((KS) & 1) * 4; \
  _Pragma("unroll") for (ushort tn = 0; tn < 2; ++tn) _Pragma("unroll") for (ushort i = 0; i < 2; ++i) { \
    const size_t hd_ = size_t(tn * 16 + fm + i * 8); \
    const vec<float, 4> v = vec<float, 4>(*(const device vec<T, 4>*)(iq + (hd_ * size_t(R) + size_t(row)) * 128 + d0_)); \
    _Pragma("unroll") for (ushort j = 0; j < 4; ++j) CT[tn * 8 + i * 4 + j] = bfloat(v[j]); } }
LOAD_B(0, ct_b0) LOAD_B(1, ct_b1) LOAD_B(2, ct_b2) LOAD_B(3, ct_b3) LOAD_B(4, ct_b4) LOAD_B(5, ct_b5) LOAD_B(6, ct_b6) LOAD_B(7, ct_b7)

float wv[8];
#pragma unroll
for (ushort tn = 0; tn < 2; ++tn)
  #pragma unroll
  for (ushort j = 0; j < 4; ++j) wv[tn * 4 + j] = wts[size_t(row) * 32 + tn * 16 + f4 * 4 + j];
const int seen = metal::min(start + row + 1, nkeys);
device float* out_row = scores + size_t(row) * size_t(nkeys);

const int ntiles = (nkeys + 15) / 16;
const int stride = nranges * nstreams;
for (int tile = (int(threadgroup_position_in_grid.x) / R) * nstreams + int(simdgroup_index_in_threadgroup); tile < ntiles; tile += stride) {
  const int n0 = tile * 16 + fm, n1 = n0 + 8;
  const device vec<bfloat, 8>* k0 = (const device vec<bfloat, 8>*)(ik + size_t(metal::min(n0, nkeys - 1)) * 128 + f4 * 8);
  const device vec<bfloat, 8>* k1 = (const device vec<bfloat, 8>*)(ik + size_t(metal::min(n1, nkeys - 1)) * 128 + f4 * 8);
  vec<bfloat, 8> a0[4], a1[4];
  #pragma unroll
  for (ushort c = 0; c < 4; ++c) { a0[c] = k0[c * 4]; a1[c] = k1[c * 4]; }
  #pragma unroll
  for (short e = 0; e < 16; ++e) ct_c[e] = 0.0f;
#define STEP(KS, CT_B) { \
    _Pragma("unroll") for (ushort j = 0; j < 4; ++j) { ct_a[j] = a0[(KS) >> 1][((KS) & 1) * 4 + j]; ct_a[4 + j] = a1[(KS) >> 1][((KS) & 1) * 4 + j]; } \
    op.run(ct_a, CT_B, ct_c); }
  STEP(0, ct_b0) STEP(1, ct_b1) STEP(2, ct_b2) STEP(3, ct_b3) STEP(4, ct_b4) STEP(5, ct_b5) STEP(6, ct_b6) STEP(7, ct_b7)
  float s0 = 0.0f, s1 = 0.0f;
  #pragma unroll
  for (ushort tn = 0; tn < 2; ++tn)
    #pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      s0 += metal::max(ct_c[tn * 8 + j], 0.0f) * wv[tn * 4 + j];
      s1 += metal::max(ct_c[tn * 8 + 4 + j], 0.0f) * wv[tn * 4 + j];
    }
  s0 += simd_shuffle_xor(s0, 1);
  s0 += simd_shuffle_xor(s0, 8);
  s1 += simd_shuffle_xor(s1, 1);
  s1 += simd_shuffle_xor(s1, 8);
  if (f4 == 0) {
    if (n0 < nkeys) out_row[n0] = (n0 < seen) ? s0 : -INFINITY;
    if (n1 < nkeys) out_row[n1] = (n1 < seen) ? s1 : -INFINITY;
  }
}
