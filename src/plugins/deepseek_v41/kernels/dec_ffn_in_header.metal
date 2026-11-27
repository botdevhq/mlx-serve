inline float dsv41_wob_dot4(float d, float4 x, float4 w) {
  d += x.x * w.x;
  d += x.y * w.y;
  d += x.z * w.z;
  d += x.w * w.w;
  return d;
}

METAL_FUNC void dsv41_wob_decode(uint4 q, thread float4 (&weights)[4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 even = mlxserve_e4m3x2(q[i]), odd = mlxserve_e4m3x2(q[i] >> 8);
    weights[i] = float4(even.x, odd.x, even.y, odd.y);
  }
}
