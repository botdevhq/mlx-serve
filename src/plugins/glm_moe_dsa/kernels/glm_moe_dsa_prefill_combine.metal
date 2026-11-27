const uint t = thread_position_in_grid.y;
const uint h = thread_position_in_grid.x * 4;
if (h >= H) return;
float4 acc = float4(0.0f);
const ulong base_k = ulong(t) * K;
for (int k = 0; k < K; ++k) {
    const uint r = inv[base_k + k];
    const vec<T, 4> y = *(const device vec<T, 4>*)(y_sorted + ulong(r) * H + h);
    acc = acc + float4(y) * w[base_k + k];
}
const vec<T, 4> routed = vec<T, 4>(acc);
const ulong row_off = ulong(t) * H + h;
const vec<T, 4> sh = *(const device vec<T, 4>*)(shared + row_off);
const vec<T, 4> rs = *(const device vec<T, 4>*)(res + row_off);
const vec<T, 4> f = vec<T, 4>(float4(routed) + float4(sh));
*(device vec<T, 4>*)(out + row_off) = vec<T, 4>(float4(rs) + float4(f));
