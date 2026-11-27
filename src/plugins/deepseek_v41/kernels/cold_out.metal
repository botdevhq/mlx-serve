// A cold `kernel-f16` prompt output (f16, flat) back in T at its true scale (`coldOut`): x 2^SHIFT, since its inputs
// went in scaled down by that; a value past f16's range saturates at +-65504 x 2^SHIFT instead of staying infinite,
// NaN stays NaN. Per threadgroup the largest finite |y| (float bits) and the count of non-finite values: `part`
// [threadgroups, 2], folded by `cold_stats`.
const uint n = uint(y_shape[0]);
const float up = float(1u << SHIFT);
float hi = 0.0f;
uint bad = 0;
for (uint i = thread_position_in_grid.x; i < n; i += threads_per_grid.x) {
    const float v = float(y[i]);
    const bool fin = metal::isfinite(v);
    bad += fin ? 0u : 1u;
    hi = metal::max(hi, fin ? metal::abs(v) : 0.0f);
    out[i] = T((metal::isnan(v) ? v : metal::clamp(v, -65504.0f, 65504.0f)) * up);
}
hi = metal::simd_max(hi);
bad = metal::simd_sum(bad);
threadgroup float t_hi[32];
threadgroup uint t_bad[32];
if (thread_index_in_simdgroup == 0) {
    t_hi[simdgroup_index_in_threadgroup] = hi;
    t_bad[simdgroup_index_in_threadgroup] = bad;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup == 0) {
    for (uint k = 1; k < (threads_per_threadgroup.x + 31) / 32; ++k) {
        hi = metal::max(hi, t_hi[k]);
        bad += t_bad[k];
    }
    part[threadgroup_position_in_grid.x * 2] = as_type<uint>(hi);
    part[threadgroup_position_in_grid.x * 2 + 1] = bad;
}
