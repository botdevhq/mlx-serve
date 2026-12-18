// Fused Mamba2 Gated Group RMSNorm (`norm_before_gate = False`): RMSNorm(x * silu(gate)) * weight per head.
// Inputs: x [R, H, DV], gate [R, H, DV], weight [H * DV], eps_arr [1] (f32).
// Output: out [R, H * DV].
// Grid: (32, H, R), Threadgroup: (32, 1, 1).
const uint lane = thread_index_in_simdgroup;
const uint h = threadgroup_position_in_grid.y;
const uint r = threadgroup_position_in_grid.z;
const float eps = eps_arr[0];

const uint64_t base = (uint64_t(r) * uint64_t(H) + uint64_t(h)) * uint64_t(DV);
const uint64_t w_base = uint64_t(h) * uint64_t(DV);

float ss = 0.0f;
for (uint d = lane; d < uint(DV); d += 32u) {
    float xv = float(x[base + d]);
    float gv = float(gate[base + d]);
    float sg = (gv < -80.0f) ? 0.0f : ((gv > 80.0f) ? gv : gv / (1.0f + metal::precise::exp(-gv)));
    float prod = xv * sg;
    ss += prod * prod;
}
float inv = metal::rsqrt(simd_sum(ss) / float(DV) + eps);

for (uint d = lane; d < uint(DV); d += 32u) {
    float xv = float(x[base + d]);
    float gv = float(gate[base + d]);
    float sg = (gv < -80.0f) ? 0.0f : ((gv > 80.0f) ? gv : gv / (1.0f + metal::precise::exp(-gv)));
    float wv = float(weight[w_base + d]);
    out[base + d] = T(xv * sg * inv * wv);
}
