// Exact FP8 E4M3FN round-to-nearest-even with per-group UE8M0 ceil power-of-two scale.
// Inputs: x [N_GROUPS, G], floor_arr [1] (f32 amax floor).
// Output: y [N_GROUPS, G] in T.
// Grid: (32, N_GROUPS, 1), Threadgroup: (32, 1, 1).
const uint lane = thread_index_in_simdgroup;
const uint g = threadgroup_position_in_grid.y;
const float amax_floor = floor_arr[0];
const uint64_t base = uint64_t(g) * uint64_t(G);

float local_max = 0.0f;
bool any_nan = false;
for (uint i = lane; i < uint(G); i += 32u) {
    float v = float(x[base + i]);
    if (v != v) any_nan = true;
    float a = metal::abs(v);
    if (a > local_max) local_max = a;
}
float amax = simd_max(local_max);
if (simd_any(any_nan)) amax = NAN;
float raw_sc = (amax > amax_floor || amax != amax) ? amax : amax_floor;
float sc = 0.0f;
float inv = 0.0f;
if (raw_sc != raw_sc || metal::isinf(raw_sc)) {
    sc = raw_sc;
    inv = (raw_sc != raw_sc) ? NAN : 0.0f;
} else {
    float s0 = raw_sc * (1.0f / 448.0f);
    uint sb = (as_type<uint>(s0) + 0x7FFFFFu) & 0x7F800000u;
    sc = as_type<float>(sb);
    inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
}

for (uint i = lane; i < uint(G); i += 32u) {
    float v = float(x[base + i]);
    if (v != v || sc != sc) {
        y[base + i] = T(NAN);
        continue;
    }
    float q = v * inv;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    float a = metal::abs(q);
    float qa = 0.0f;
    if (a >= 0.015625f) {
        uint u = as_type<uint>(a);
        uint rb = (u >> 20u) & 1u;
        u = (u + 0x7FFFFu + rb) & 0xFFF00000u;
        qa = as_type<float>(u);
    } else if (a > 0.0f) {
        qa = metal::rint(a * 512.0f) * (1.0f / 512.0f);
    }
    float signed_q = (q < 0.0f) ? -qa : qa;
    y[base + i] = T(signed_q * sc);
}
