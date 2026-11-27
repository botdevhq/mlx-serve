// `cold_out`'s per-threadgroup parts folded into a running [largest |y| (float bits), non-finite count] (`prev`), one
// simdgroup.
const uint g = uint(part_shape[0]);
float hi = 0.0f;
uint bad = 0;
for (uint k = thread_index_in_simdgroup; k < g; k += 32) {
    hi = metal::max(hi, as_type<float>(part[k * 2]));
    bad += part[k * 2 + 1];
}
hi = metal::simd_max(hi);
bad = metal::simd_sum(bad);
if (thread_index_in_simdgroup == 0) {
    out[0] = as_type<uint>(metal::max(hi, as_type<float>(prev[0])));
    out[1] = bad + prev[1];
}
