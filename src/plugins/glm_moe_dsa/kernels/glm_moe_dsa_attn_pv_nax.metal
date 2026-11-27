// Bit-exact zero-copy Metal 4 NAX sparse MLA PV product (`o_lat = probs @ kv[idx]`) for R = 1..8 rows (`K = 64`
// heads, `H = 512` latent dim, `K_sel = params[1]` = 2048).
// Clones MLX `steel_gemm_splitk_nax_nn_bfloat16_float32_bm64_bn64_bk256_wm2_wn2` (split_k_partition_size = 1024 ->
// 2 K-partitions, SM=32, SN=32, SK=32, 16x32x16 NAX MMAs) + `steel_gemm_splitk_accum` in ONE single launch:
// - 16 N-tiles of 32 cols per row (BM = 64, BN = 32 -> 4 simdgroups/TG: 2 M-SGs x 2 K-parts).
// - Each K-part's 2 M-SGs (64 threads) cooperatively gather 32 x 32 `kv[idx]` into 2 KB TG memory and SHARE it.
// - At the end, K-part 1 hands its 64 x 32 f32 partials to K-part 0 in the reused 8 KB TG buffer -> cast to T -> store.
// `probs` [R, K, K_sel] (T), `kv` [1, 1, L_kv, H] (T), `idx` [R, K_sel] (int32), `params[0..2]`: R, K_sel, L_kv.
// Launch: grid (128 * (H / 32), R, 1), threadgroup (128, 1, 1). Output `out` [R, K, H] (T).
using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using tg_t = metal::tensor<threadgroup T, extents_t, metal::tensor_inline>;
using tg_f32_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
using dev_t = metal::tensor<device T, extents_t, metal::tensor_inline>;

const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;
const uint n_tile = threadgroup_position_in_grid.x;
const uint r = threadgroup_position_in_grid.y;
const uint R = uint(params[0]);
const int K_sel = params[1];
const int L_kv = params[2];
if (r >= R || n_tile >= uint(H) / 32u) return;

const uint m_sg = sgi & 1u;      // 0: heads 0..31, 1: heads 32..63
const uint k_part = sgi >> 1u;   // 0: k_start=0, 1: k_start=split_sz
const uint tid64 = m_sg * 32u + lane;
const int m_off = int(m_sg) * 32;
const int n_off = int(n_tile) * 32;

// Match MLX `steel_gemm_splitk_axpby_nax` partition size: K <= 1024 -> K/2, K <= 2048 -> 1024.
const int part_sz = (K_sel <= 1024) ? (K_sel / 2) : 1024;
const int k_start = int(k_part) * part_sz;
const int k_end = metal::min(k_start + part_sz, K_sel);

// 8 KB shared threadgroup buffer: 2 x (32 x 32 bfloat) = 4 KB during K-loop, 64 x 32 float = 8 KB for reduction.
threadgroup uint32_t tg_raw[2048];
threadgroup T* tg_B = reinterpret_cast<threadgroup T*>(tg_raw) + k_part * (32u * 32u);
threadgroup float* tg_P = reinterpret_cast<threadgroup float*>(tg_raw);

constexpr auto desc = matmul2d_descriptor(
    16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;

auto D0 = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
auto D1 = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
#pragma unroll
for (uint16_t i = 0; i < D0.get_capacity(); i++) {
  D0[i] = 0.0f;
  D1[i] = 0.0f;
}

const device int* idx_row = idx + ulong(r) * ulong(K_sel);
const device T* A_row0 = probs + (ulong(r) * ulong(K) + ulong(m_off)) * ulong(K_sel);
const device T* A_row1 = A_row0 + 16ul * ulong(K_sel);

const uint b_row = tid64 >> 1u;        // 0..31
const uint b_col16 = (tid64 & 1u) * 16u; // 0 or 16
threadgroup vec<T, 8>* b_dst = (threadgroup vec<T, 8>*)(tg_B + b_row * 32u + b_col16);

for (int k = k_start; k < k_end; k += 32) {
  // 64 threads of this k_part cooperatively load 32 x 32 gathered kv[idx] (2 x bfloat8 per thread).
  const int ki = k + int(b_row);
  if (ki < k_end) {
    const int pos = metal::clamp(idx_row[ki], 0, L_kv - 1);
    const device vec<T, 8>* src = (const device vec<T, 8>*)(kv + ulong(pos) * ulong(H) + ulong(n_off) + ulong(b_col16));
    b_dst[0] = src[0];
    b_dst[1] = src[1];
  } else {
    b_dst[0] = vec<T, 8>(T(0));
    b_dst[1] = vec<T, 8>(T(0));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact MLX `tile_matmad_nax` order (TM=2, TN=2, TK=2): mm=0 (kk=0,1), then mm=1 (kk=0,1).
  tg_t tB0(tg_B, extents_t(32, 16), strides_t{1, 32});
  tg_t tB1(tg_B + 16u * 32u, extents_t(32, 16), strides_t{1, 32});

  dev_t tA00((device T*)(A_row0 + k), extents_t(16, 16), strides_t{1, K_sel});
  dev_t tA01((device T*)(A_row0 + k + 16), extents_t(16, 16), strides_t{1, K_sel});
  op.run(tA00, tB0, D0);
  op.run(tA01, tB1, D0);

  dev_t tA10((device T*)(A_row1 + k), extents_t(16, 16), strides_t{1, K_sel});
  dev_t tA11((device T*)(A_row1 + k + 16), extents_t(16, 16), strides_t{1, K_sel});
  op.run(tA10, tB0, D1);
  op.run(tA11, tB1, D1);

  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// K-part 1 stores its f32 partials into tg_P; K-part 0 sums and writes bfloat output.
if (k_part == 1u) {
  tg_f32_t tP0(tg_P + ulong(m_off) * 32ul, extents_t(32, 16), strides_t{1, 32});
  tg_f32_t tP1(tg_P + ulong(m_off + 16) * 32ul, extents_t(32, 16), strides_t{1, 32});
  D0.store(tP0);
  D1.store(tP1);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_part != 0u) return;

auto P0 = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
auto P1 = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
tg_f32_t tP0(tg_P + ulong(m_off) * 32ul, extents_t(32, 16), strides_t{1, 32});
tg_f32_t tP1(tg_P + ulong(m_off + 16) * 32ul, extents_t(32, 16), strides_t{1, 32});
P0.load(tP0);
P1.load(tP1);

auto Out0 = op.template get_destination_cooperative_tensor<dev_t, tg_t, T>();
auto Out1 = op.template get_destination_cooperative_tensor<dev_t, tg_t, T>();
#pragma unroll
for (uint16_t i = 0; i < D0.get_capacity(); i++) {
  Out0[i] = static_cast<T>(D0[i] + P0[i]);
  Out1[i] = static_cast<T>(D1[i] + P1[i]);
}
device T* dst0 = out + (ulong(r) * ulong(K) + ulong(m_off)) * ulong(H) + ulong(n_off);
device T* dst1 = dst0 + 16ul * ulong(H);
dev_t tO0(dst0, extents_t(32, 16), strides_t{1, H});
dev_t tO1(dst1, extents_t(32, 16), strides_t{1, H});
Out0.store(tO0);
Out1.store(tO1);
