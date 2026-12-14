// MLX fast Metal kernel body: dequantize plain8 [N, K] (u8 - 128) * s_row -> rotated T[N, K].
// Inputs: u8_w (u8[N, K]), s_row (f16[N])
// Output: out (T[N, K])
// Templates: T, N, K
// Grid: (K/4, N, 1)
uint c4 = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint k4 = uint(K) >> 2u;
if (c4 < k4 && row < uint(N)) {
    uchar4 qw = ((const device uchar4*)(u8_w + row * uint(K)))[c4];
    float sr = float(s_row[row]);
    device T* dst = out + row * uint(K) + (c4 << 2u);
    dst[0] = T(float(int(qw.x) - 128) * sr);
    dst[1] = T(float(int(qw.y) - 128) * sr);
    dst[2] = T(float(int(qw.z) - 128) * sr);
    dst[3] = T(float(int(qw.w) - 128) * sr);
}
