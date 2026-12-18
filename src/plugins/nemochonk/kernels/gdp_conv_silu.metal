// Fused causal depthwise Conv1d (kernel_size K) + SiLU + conv state update.
// Parallelizes across SEQ in tiles of TILE_T=16 tokens (for SEQ=1 decode, grid.y=1 with zero overhead).
// Inputs: x [B, SEQ, C], conv_state [B, K-1, C], conv_w [C, K].
// Outputs: y [B, SEQ, C], new_state [B, K-1, C].
// Grid: (((C + 255) / 256) * 256, (SEQ + 15) / 16, B), Threadgroup: (256, 1, 1).
const uint c = thread_position_in_grid.x;
const uint tile_t = threadgroup_position_in_grid.y;
const uint b = threadgroup_position_in_grid.z;
if (c >= uint(C)) return;

constexpr int TILE_T = 16;
const int SEQ = x_shape[1];
const int t0 = int(tile_t) * TILE_T;
if (t0 >= SEQ) return;
const int t1 = metal::min(t0 + TILE_T, SEQ);

float w[K];
#pragma clang loop unroll(full)
for (int j = 0; j < K; ++j) {
    w[j] = float(conv_w[uint64_t(c) * uint64_t(K) + uint64_t(j)]);
}

float win[K];
const uint64_t st_base = uint64_t(b) * uint64_t(K - 1) * uint64_t(C);
const uint64_t x_base = uint64_t(b) * uint64_t(SEQ) * uint64_t(C);
#pragma clang loop unroll(full)
for (int j = 0; j < K - 1; ++j) {
    const int src_t = t0 - (K - 1) + j;
    win[j] = (src_t < 0)
        ? float(conv_state[st_base + uint64_t(src_t + (K - 1)) * uint64_t(C) + c])
        : float(x[x_base + uint64_t(src_t) * uint64_t(C) + c]);
}

for (int t = t0; t < t1; ++t) {
    const uint64_t off = x_base + uint64_t(t) * uint64_t(C) + c;
    win[K - 1] = float(x[off]);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < K; ++j) {
        acc = metal::fma(win[j], w[j], acc);
    }
    float out_v = (acc < -80.0f) ? 0.0f : ((acc > 80.0f) ? acc : acc / (1.0f + metal::precise::exp(-acc)));
    y[off] = T(out_v);
    #pragma clang loop unroll(full)
    for (int j = 0; j < K - 1; ++j) {
        win[j] = win[j + 1];
    }
}

if (t1 == SEQ) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < K - 1; ++j) {
        new_state[st_base + uint64_t(j) * uint64_t(C) + c] = T(win[j]);
    }
}
