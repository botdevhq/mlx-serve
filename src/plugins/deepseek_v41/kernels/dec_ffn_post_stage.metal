// dec_ffn_in, launch 2 split (`--fusion ffnpost3`), stage: h2 = rms-norm(hv) (rounded as MLX's rms_norm) once a row
// group, RG rows a threadgroup of 256 threads: the router threadgroup's code of dec_ffn_in_post.metal line for line (the
// same thread mapping and sum order: the same bits), its whole row written instead of a 1/G share.
constexpr int NCH = D / 8;
const int tid = int(thread_index_in_threadgroup);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
const int r0 = int(threadgroup_position_in_grid.x) * RG;
threadgroup float red[8 * RG];
float ss[RG];
for (int rr = 0; rr < RG; ++rr) ss[rr] = 0.0f;
for (int j = 0; j < 3; ++j) {
  const int q = tid + 256 * j;
  if (q < NCH) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    const uint4 h = ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
    const uint wd[4] = {h.x, h.y, h.z, h.w};
    for (int i = 0; i < 4; ++i) {
      const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
      ss[rr] = metal::fma(a, a, ss[rr]);
      ss[rr] = metal::fma(b, b, ss[rr]);
    }
  }
}
for (int rr = 0; rr < RG; ++rr) {
  const float t = metal::simd_sum(ss[rr]);
  if (lane == 0) red[sg * RG + rr] = t;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float inv[RG];
for (int rr = 0; rr < RG; ++rr) {
  float tot = 0.0f;
  for (int g = 0; g < 8; ++g) tot += red[g * RG + rr];
  inv[rr] = metal::precise::rsqrt(tot / float(D) + eps[0]);
}
for (int j = 0; j < 3; ++j) {
  const int q = tid + 256 * j;
  if (q < NCH) {
    const uint4 wq = ((const device uint4*)w)[q];
    const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
    for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
      const uint4 h = ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
      const uint wd[4] = {h.x, h.y, h.z, h.w};
      uint o[4];
      for (int i = 0; i < 4; ++i) {
        const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
        const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
        const T ha = T(wa * float(T(a * inv[rr]))), hb = T(wb * float(T(b * inv[rr])));
        o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
      }
      ((device uint4*)(h2 + (size_t)(r0 + rr) * D))[q] = uint4(o[0], o[1], o[2], o[3]);
    }
  }
}
