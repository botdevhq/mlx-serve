// NemoChonk BG4v3 vectorized FP32 score-weighted MoE reduce for grouped decode (R = 2..32).
// Grid: (((L/4 + 127) / 128) * 128, R, 1), Threadgroup: (128, 1, 1), 0 B TG memory. Universal M1-M5+ safe.

const uint row = threadgroup_position_in_grid.y;
const uint col4 = threadgroup_position_in_grid.x * 128u + thread_position_in_threadgroup.x;
const uint l4 = uint(L) >> 2u;
if (col4 >= l4) return;

const device vec<T, 4>* yp = (const device vec<T, 4>*)y_pairs;
float4 acc = float4(0.0f);
#pragma clang loop unroll_count(2)
for (uint k = 0u; k < uint(TOPK); ++k) {
    const uint p = row * uint(TOPK) + k;
    const float w = scores[p];
    const float4 v = float4(yp[size_t(p) * l4 + col4]);
    acc = metal::fma(float4(w), v, acc);
}
((device vec<T, 4>*)out)[size_t(row) * l4 + col4] = vec<T, 4>(T(acc.x), T(acc.y), T(acc.z), T(acc.w));
