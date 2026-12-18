// Fused tanh-clamped squared ReLU: relu(scale * tanh(x / scale))^2.
// Grid: (256, GRID_Y, 1), Threadgroup: (256, 1, 1).
// Template args: T (bf16/f16/f32), ROUND_MID (0=dense/shared f32 before square, 1=routed cast to T before square).
const uint64_t stride = uint64_t(threads_per_grid.x) * uint64_t(threads_per_grid.y);
const uint64_t start = uint64_t(threadgroup_position_in_grid.y) * 256ull + uint64_t(thread_position_in_threadgroup.x);
const uint64_t total = uint64_t(numel[0]);
const float scale = params[0];
const float inv_scale = params[1];

for (uint64_t i = start; i < total; i += stride) {
    float v = float(x[i]);
    float z = v * inv_scale;
    float th = (z > 20.0f) ? 1.0f : ((z < -20.0f) ? -1.0f : metal::precise::tanh(z));
    float c = scale * th;
    if (ROUND_MID) {
        c = float(T(c));
    }
    float r = (c > 0.0f || c != c) ? c : 0.0f;
    y[i] = T(r * r);
}
