// dec_ffn_post_r6's h2 element group q (8 bf16) of the row at `off`: launch 2's formula T(w * T(hv * inv)).
template <typename T, typename P>
inline uint4 dec_ffn_h2at(const device P* hv, const device P* w, size_t off, int q, float inv) {
  const uint4 wq = ((const device uint4*)w)[q];
  const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
  const uint4 h = ((const device uint4*)(hv + off))[q];
  const uint wd[4] = {h.x, h.y, h.z, h.w};
  uint o[4];
  for (int i = 0; i < 4; ++i) {
    const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
    const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
    const T ha = T(wa * float(T(a * inv))), hb = T(wb * float(T(b * inv)));
    o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
  }
  return uint4(o[0], o[1], o[2], o[3]);
}
