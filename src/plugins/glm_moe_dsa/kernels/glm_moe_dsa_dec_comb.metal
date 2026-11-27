// Exact L2 combine + shared-expert add + optional residual `res` add after `glm_moe_dsa_dec_down_mr` (R = 1..8 rows).
// Reads L2-resident `part` [R * (K + 1), H] and `wts` [R, K] (f32), executes exact routed-order `glm_dec_weigh`
// (fp contract off) + `glm_dec_add` with shared slot K (+ `glm_dec_add` with `res` when params[1] != 0).
// 100% bit-identical to `g.add(h1, g.add(routed, shared))`.
// Launch: grid (H / 4, R, 1), threadgroup (min(H / 4, 256), 1, 1). Output `out` [R, H].
const uint col4 = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint R = uint(params[0]);
const int has_res = params[1];
if (col4 >= uint(H) / 4u || r >= R) return;
const uint col = col4 * 4u;
const ulong base = ulong(r) * ulong(K + 1);
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
for (uint s = 0u; s < uint(K); s++) {
  const float w = wts[ulong(r) * ulong(K) + s];
  const device T* p = part + (base + s) * ulong(H) + col;
  a0 = glm_dec_weigh<T>(a0, p[0], w);
  a1 = glm_dec_weigh<T>(a1, p[1], w);
  a2 = glm_dec_weigh<T>(a2, p[2], w);
  a3 = glm_dec_weigh<T>(a3, p[3], w);
}
const device T* sh = part + (base + uint(K)) * ulong(H) + col;
device T* dst = out + ulong(r) * ulong(H) + col;
const T f0 = glm_dec_add<T>(static_cast<T>(a0), sh[0]);
const T f1 = glm_dec_add<T>(static_cast<T>(a1), sh[1]);
const T f2 = glm_dec_add<T>(static_cast<T>(a2), sh[2]);
const T f3 = glm_dec_add<T>(static_cast<T>(a3), sh[3]);
if (has_res != 0) {
  const device T* rs = res + ulong(r) * ulong(H) + col;
  dst[0] = glm_dec_add<T>(rs[0], f0);
  dst[1] = glm_dec_add<T>(rs[1], f1);
  dst[2] = glm_dec_add<T>(rs[2], f2);
  dst[3] = glm_dec_add<T>(rs[3], f3);
} else {
  dst[0] = f0;
  dst[1] = f1;
  dst[2] = f2;
  dst[3] = f3;
}
