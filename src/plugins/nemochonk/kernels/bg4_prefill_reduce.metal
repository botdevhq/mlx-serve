// NemoChonk BG4v3 fused 4-part prefill inverse-scatter + FP32 score-weighted MoE reduce.
// Eliminates concat + take_axis + reshape + astype(f32) + multiply + sum_axis + astype(T).
// TG = (128, 1, 1), 0 B TG memory. Works identically on M1-M5+ (both NAX and non-NAX prefill).

const uint row = threadgroup_position_in_grid.y;
const uint col4 = threadgroup_position_in_grid.x * 128u + thread_position_in_threadgroup.x;
const uint l4 = uint(L) >> 2u;
if (col4 >= l4) return;

const uint e0 = ends[0];
const uint e1 = ends[1];
const uint e2 = ends[2];

float4 acc = float4(0.0f);
#pragma clang loop unroll_count(2)
for (uint k = 0u; k < uint(TOPK); ++k) {
    const uint p = row * uint(TOPK) + k;
    const uint idx = inverse[p];
    const float w = weights[p];
    vec<T, 4> v;
    if (idx < e0) {
        v = ((const device vec<T, 4>*)p0)[size_t(idx) * l4 + col4];
    } else if (idx < e1) {
        v = ((const device vec<T, 4>*)p1)[size_t(idx - e0) * l4 + col4];
    } else if (idx < e2) {
        v = ((const device vec<T, 4>*)p2)[size_t(idx - e1) * l4 + col4];
    } else {
        v = ((const device vec<T, 4>*)p3)[size_t(idx - e2) * l4 + col4];
    }
    acc = metal::fma(float4(w), float4(v), acc);
}
((device vec<T, 4>*)out)[size_t(row) * l4 + col4] = vec<T, 4>(T(acc.x), T(acc.y), T(acc.z), T(acc.w));
