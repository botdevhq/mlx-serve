// Bit-exact zero-copy Metal 4 NAX sparse MLA QK + PE attention scores for R = 1..8 rows (`K = 64` heads, `H = 512`
// latent dim, `N = 64` rope dim, `K_sel = params[1]` multiple of 32, e.g. 2048).
// Clones MLX `steel_gemm_thin_nax_nt_bfloat16_um2_un2_sm1_sn1_ks4` (TSM=32, TSN=32, BK=64, KS=4) gathering `kv[idx]`
// and `pe[idx]` directly into 16 KB threadgroup tiles (zero KV cache copy, zero intermediate qk/pe buffers):
//   scores[r, h, j] = bfloat(matmul(bfloat(q_lat * scale), kv[idx]^T)) + bfloat(matmul(bfloat(q_pe * scale), pe[idx]^T))
// `q_lat` [R, K, H] (T), `q_pe` [1, K, R, N] (T), `kv` [1, 1, L_kv, H] (T), `pe` [1, 1, L_kv, N] (T),
// `idx` [R, K_sel] (int32), `params[0..3]`: R, K_sel, scale_bits (f32 as i32), L_kv.
// Launch: grid (128 * (K / 32) * (K_sel / 32), R, 1), threadgroup (128, 1, 1). Output `scores` [R, K, K_sel] (T).
using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using tg_t = metal::tensor<threadgroup T, extents_t, metal::tensor_inline>;
using tg_f32_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
using dev_t = metal::tensor<device T, extents_t, metal::tensor_inline>;

constexpr int TSM = 32;
constexpr int TSN = 32;
constexpr int BK = 64;
constexpr int KS = 4;

const uint lane = thread_index_in_simdgroup;
const uint k_group = simdgroup_index_in_threadgroup;
const uint r = threadgroup_position_in_grid.y;
const uint R = uint(params[0]);
const int K_sel = params[1];
const T sc_t = static_cast<T>(as_type<float>(params[2]));
const int L_kv = params[3];
if (r >= R) return;

constexpr uint tiles_m = uint(K) / 32u;
const uint tgp = threadgroup_position_in_grid.x;
const uint tile_m = tgp % tiles_m;
const uint tile_n = tgp / tiles_m;
const int m_off = int(tile_m) * TSM;
const int n_off = int(tile_n) * TSN;
if (n_off >= K_sel) return;

// Shared 16 KB threadgroup scratch: 4 x (32 x 64 bfloat) during K-loop, reused as 3 x (32 x 32 float) partials at end.
threadgroup uint32_t tg_raw[4096];
threadgroup T* tg_tile = reinterpret_cast<threadgroup T*>(tg_raw) + k_group * (32u * 64u);
threadgroup float* partials = reinterpret_cast<threadgroup float*>(tg_raw);

// Cache this lane's gathered key position across both k_iters and PE.
const int key_pos = metal::clamp(idx[ulong(r) * ulong(K_sel) + ulong(n_off) + ulong(lane)], 0, L_kv - 1);
const device T* ql_row = q_lat + (ulong(r) * ulong(K) + ulong(m_off + int(lane))) * ulong(H);
const device T* kv_row = kv + ulong(key_pos) * ulong(H);

constexpr auto desc = matmul2d_descriptor(
    TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;

tg_t tTile(tg_tile, extents_t(BK, TSM), strides_t{1, BK});
auto Dacc = op.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();

constexpr int k_iters = (H / BK) / KS; // 512 / 64 / 4 = 2
for (int it = 0; it < k_iters; it++) {
  const int k = (it * KS + int(k_group)) * BK;
  // 1. Load 32 x 64 scaled q_lat into this simdgroup's 4 KB slice -> Areg registers.
  const device vec<T, 8>* qa = (const device vec<T, 8>*)(ql_row + k);
  threadgroup vec<T, 8>* dst = (threadgroup vec<T, 8>*)(tg_tile + lane * 64u);
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    vec<T, 8> v = qa[c];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = sc_t * v[j];
    dst[c] = v;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  Areg.load(tTile);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // 2. Gather 32 x 64 kv[idx] directly into the same 4 KB slice -> op.run(Areg, tTile, Dacc).
  const device vec<T, 8>* kb = (const device vec<T, 8>*)(kv_row + k);
  #pragma unroll
  for (int c = 0; c < 8; c++) dst[c] = kb[c];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  op.run(Areg, tTile, Dacc);
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Compute PE score on k_group == 0 BEFORE reusing tg_raw for partials (k_group 1..3 wait at barrier below).
auto Dpe = op.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
if (k_group == 0u) {
  #pragma unroll
  for (uint16_t i = 0; i < Dpe.get_capacity(); i++) Dpe[i] = 0.0f;
  const device T* qp_row = q_pe + (ulong(m_off + int(lane)) * ulong(R) + ulong(r)) * ulong(N);
  const device vec<T, 8>* qa = (const device vec<T, 8>*)qp_row;
  threadgroup vec<T, 8>* dst = (threadgroup vec<T, 8>*)(tg_tile + lane * 64u);
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    vec<T, 8> v = qa[c];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] * sc_t;
    dst[c] = v;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  Areg.load(tTile);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const device vec<T, 8>* pb = (const device vec<T, 8>*)(pe + ulong(key_pos) * ulong(N));
  #pragma unroll
  for (int c = 0; c < 8; c++) dst[c] = pb[c];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  op.run(Areg, tTile, Dpe);
}

// All simdgroups finished reading tg_tile; now safely reuse tg_raw as partials[3][32 * 32].
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_group > 0u) {
  tg_f32_t tP(partials + (k_group - 1u) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
  Dacc.store(tP);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_group != 0u) return;

for (int g = 0; g < KS - 1; g++) {
  tg_f32_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
  auto part = op.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
  part.load(tP);
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
}

auto Dout = op.template get_destination_cooperative_tensor<tg_t, tg_t, T>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
  Dout[i] = static_cast<T>(static_cast<T>(Dacc[i]) + static_cast<T>(Dpe[i]));
}
device T* D = scores + (ulong(r) * ulong(K) + ulong(m_off)) * ulong(K_sel) + ulong(n_off);
dev_t tD(D, extents_t(TSN, TSM), strides_t{1, K_sel});
Dout.store(tD);
