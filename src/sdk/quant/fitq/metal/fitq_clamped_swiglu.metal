// MLX fast Metal kernel body: 0-barrier fused FP32 clampedSwiGLU(g, u, lim) -> T[L, N]!
// Replaces 7 separate eager MLX launches in uncompiled FITQ shared_experts across all 40 layers (-240 launches/tok!).
// Inputs: g (T[L, N]), u (T[L, N]), lim (f32[1])
// Output: out (T[L, N])
// Templates: T, N_TOT
uint i = thread_position_in_grid.x;
if (i >= uint(N_TOT)) return;
float gv = float(g[i]);
float uv = float(u[i]);
float lv = lim[0];
if (lv > 0.0f) {
    gv = metal::min(gv, lv);
    uv = metal::clamp(uv, -lv, lv);
}
float s = 1.0f / (1.0f + metal::exp(metal::abs(gv)));
float silu = gv * (gv < 0.0f ? s : (1.0f - s));
out[i] = T(silu * uv);
