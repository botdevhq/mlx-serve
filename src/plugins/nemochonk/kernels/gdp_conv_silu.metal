// Fused causal depthwise Conv1d (kernel_size K) + SiLU + conv state update.
// Inputs: x [B, SEQ, C], conv_state [B, K-1, C], conv_w [C, K].
// Outputs: y [B, SEQ, C], new_state [B, K-1, C].
// Grid: (((C + 255) / 256) * 256, B, 1), Threadgroup: (256, 1, 1).
const uint c = thread_position_in_grid.x;
const uint b = threadgroup_position_in_grid.y;
if (c >= uint(C)) return;

float w[K];
for (int j = 0; j < K; ++j) {
    w[j] = float(conv_w[uint64_t(c) * uint64_t(K) + uint64_t(j)]);
}

float win[K];
const uint64_t st_base = uint64_t(b) * uint64_t(K - 1) * uint64_t(C);
for (int j = 0; j < K - 1; ++j) {
    win[j] = float(conv_state[st_base + uint64_t(j) * uint64_t(C) + c]);
}

const int SEQ = x_shape[1];
const uint64_t x_base = uint64_t(b) * uint64_t(SEQ) * uint64_t(C);
for (int t = 0; t < SEQ; ++t) {
    const uint64_t off = x_base + uint64_t(t) * uint64_t(C) + c;
    win[K - 1] = float(x[off]);
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        acc += win[j] * w[j];
    }
    float out_v = (acc < -80.0f) ? 0.0f : ((acc > 80.0f) ? acc : acc / (1.0f + metal::precise::exp(-acc)));
    y[off] = T(out_v);
    for (int j = 0; j < K - 1; ++j) {
        win[j] = win[j + 1];
    }
}

for (int j = 0; j < K - 1; ++j) {
    new_state[st_base + uint64_t(j) * uint64_t(C) + c] = T(win[j]);
}
