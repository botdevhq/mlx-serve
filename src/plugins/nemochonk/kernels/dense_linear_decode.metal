// Vectorized multi-row dense linear decode: y[R, N] = x[R, K] @ w[N, K]^T in FP32 accumulation -> T.
// Streams x from L1 with zero register pressure while reading each weight row ONCE across RT activation rows.
// Inputs: x [R, K] (T), w [N, K] (T). Output: out [R, N] (T).
// Grid: (128, (N + 3) / 4, (R + RT - 1) / RT), Threadgroup: (128, 1, 1) (4 simdgroups, 1 output row per sg).
// Template args: T (bf16/f16/f32), N, K, R, RT (1..8).
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = threadgroup_position_in_grid.y * 4u + sg;
const uint r0 = threadgroup_position_in_grid.z * uint(RT);
if (n >= uint(N)) return;

const uint64_t w_base = uint64_t(n) * uint64_t(K);
float acc[RT];
#pragma clang loop unroll(full)
for (int m = 0; m < RT; ++m) acc[m] = 0.0f;

if ((uint(K) & 7u) == 0u) {
    for (uint k = lane * 8u; k < uint(K); k += 256u) {
        const float4 w0 = float4(*((const device vec<T, 4>*)(w + w_base + k)));
        const float4 w1 = float4(*((const device vec<T, 4>*)(w + w_base + k + 4u)));
        #pragma clang loop unroll(full)
        for (int m = 0; m < RT; ++m) {
            const uint r = r0 + uint(m);
            if (r < uint(R)) {
                const uint64_t xb = uint64_t(r) * uint64_t(K) + k;
                const float4 x0 = float4(*((const device vec<T, 4>*)(x + xb)));
                const float4 x1 = float4(*((const device vec<T, 4>*)(x + xb + 4u)));
                float a = acc[m];
                a = metal::fma(x0.x, w0.x, a);
                a = metal::fma(x0.y, w0.y, a);
                a = metal::fma(x0.z, w0.z, a);
                a = metal::fma(x0.w, w0.w, a);
                a = metal::fma(x1.x, w1.x, a);
                a = metal::fma(x1.y, w1.y, a);
                a = metal::fma(x1.z, w1.z, a);
                a = metal::fma(x1.w, w1.w, a);
                acc[m] = a;
            }
        }
    }
} else {
    for (uint k = lane; k < uint(K); k += 32u) {
        const float wv = float(w[w_base + k]);
        #pragma clang loop unroll(full)
        for (int m = 0; m < RT; ++m) {
            const uint r = r0 + uint(m);
            if (r < uint(R)) {
                acc[m] = metal::fma(float(x[uint64_t(r) * uint64_t(K) + k]), wv, acc[m]);
            }
        }
    }
}

#pragma clang loop unroll(full)
for (int m = 0; m < RT; ++m) {
    const float sum = simd_sum(acc[m]);
    const uint r = r0 + uint(m);
    if (lane == 0u && r < uint(R)) {
        out[uint64_t(r) * uint64_t(N) + uint64_t(n)] = T(sum);
    }
}
