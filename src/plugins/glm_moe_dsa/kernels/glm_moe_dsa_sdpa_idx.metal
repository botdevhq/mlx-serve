// Single-pass exact FP32 zero-copy sparse MLA decode attention for R = 1..8 rows (matching MLX `sdpa_vector.h`).
// Reads `kv` [1, 1, L_kv, H=512] ONCE (K == V in absorbed MLA) and `pe` [1, 1, L_kv, N=64] directly through `idx`
// (no `takeAlongAxis`, no `ensure_row_contiguous` KV copy, no intermediate scores/probs buffers, full FP32 softmax & PV).
// `q_lat` [R, K=64, H=512] (T), `q_pe` [1, K=64, R, N=64] (T), `kv`, `pe`, `idx` [R, K_sel] (int32),
// `params[0..5]`: R, start, K_sel, use_idx, scale_bits (f32 as i32), L_kv.
// Launch: grid (1024 * K, R, 1), threadgroup (1024, 1, 1) (BN = 32 simdgroups, BD = 32 lanes). Output `out` [R, K, H].
constexpr uint BN = 32u;
constexpr uint BD = 32u;
constexpr int qk_per_thread = H / int(BD); // 512 / 32 = 16
constexpr int pe_per_thread = N / int(BD); // 64 / 32 = 2
const uint head = threadgroup_position_in_grid.x;
const uint r = threadgroup_position_in_grid.y;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lid = thread_index_in_simdgroup;
const uint R = uint(params[0]);
const int start = params[1];
const int k_sel = params[2];
const int use_idx = params[3];
const float sc = as_type<float>(params[4]);
const int l_kv = params[5];
if (head >= uint(K) || r >= R) return;
const int nk = (use_idx != 0) ? k_sel : (start + int(r) + 1);

const device T* ql_p = q_lat + (ulong(r) * ulong(K) + ulong(head)) * ulong(H) + lid * uint(qk_per_thread);
const device T* qp_p = q_pe + (ulong(head) * ulong(R) + ulong(r)) * ulong(N) + lid * uint(pe_per_thread);
float q[qk_per_thread];
float qp[pe_per_thread];
const T sc_t = static_cast<T>(sc);
for (int j = 0; j < qk_per_thread; j++) q[j] = sc * float(ql_p[j]);
for (int j = 0; j < pe_per_thread; j++) qp[j] = float(static_cast<T>(qp_p[j] * sc_t));

float o[qk_per_thread];
for (int j = 0; j < qk_per_thread; j++) o[j] = 0.0f;
float max_score = -FLT_MAX;
float sum_exp_score = 0.0f;

const ulong idx_base = ulong(r) * ulong(k_sel);
for (int i = int(sgi); i < nk; i += int(BN)) {
  const int pos = (use_idx != 0) ? idx[idx_base + ulong(i)] : i;
  if (pos < 0 || pos >= l_kv) continue;
  const device T* kp = kv + ulong(pos) * ulong(H) + lid * uint(qk_per_thread);
  const device T* pp = pe + ulong(pos) * ulong(N) + lid * uint(pe_per_thread);
  float kreg[qk_per_thread];
  float score = 0.0f;
  for (int j = 0; j < qk_per_thread; j++) {
    kreg[j] = float(kp[j]);
    score += q[j] * kreg[j];
  }
  score = simd_sum(score);
  float pe_s = 0.0f;
  for (int j = 0; j < pe_per_thread; j++) pe_s += qp[j] * float(pp[j]);
  pe_s = simd_sum(pe_s);
  score += float(static_cast<T>(pe_s));
  const float new_max = metal::max(max_score, score);
  const float factor = metal::fast::exp(max_score - new_max);
  const float exp_score = metal::fast::exp(score - new_max);
  max_score = new_max;
  sum_exp_score = sum_exp_score * factor + exp_score;
  for (int j = 0; j < qk_per_thread; j++) o[j] = o[j] * factor + exp_score * kreg[j];
}

threadgroup float outputs[BN * BD];
threadgroup float max_scores[BN];
threadgroup float sum_exp_scores[BN];
if (lid == 0u) {
  max_scores[sgi] = max_score;
  sum_exp_scores[sgi] = sum_exp_score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
max_score = max_scores[lid];
const float new_max = simd_max(max_score);
const float factor = metal::fast::exp(max_score - new_max);
sum_exp_score = simd_sum(sum_exp_scores[lid] * factor);

for (int j = 0; j < qk_per_thread; j++) {
  outputs[lid * BD + sgi] = o[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = simd_sum(outputs[sgi * BD + lid] * factor);
  o[j] = (sum_exp_score == 0.0f) ? v : (v / sum_exp_score);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (lid == 0u) {
  device T* out_p = out + (ulong(r) * ulong(K) + ulong(head)) * ulong(H) + sgi * uint(qk_per_thread);
  for (int j = 0; j < qk_per_thread; j++) out_p[j] = static_cast<T>(o[j]);
}
