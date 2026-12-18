// Vectorized multi-row dense linear decode: y[R, N] = x[R, K] @ w[N, K]^T in FP32 accumulation -> T.
// Uses configurable sub-simdgroup tile (SN lanes/row, TM rows/group) and runtime R to eliminate per-batch JIT.
// Inputs: x [R, K] (T), w [N, K] (T). Output: out [..., N] (T).
// Grid: (n_tg * 128, 1, (R + RT - 1) / RT), Threadgroup: (128, 1, 1) (4 simdgroups).
// Template args: T (bf16/f16/f32), N, K, RT (1/2/4/8), SN (4/8/16/32), TM (1/2/4).
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint SM = 32u / uint(SN);
constexpr uint ROWS_PER_SG = SM * uint(TM);
const uint thrM = (SN == 32) ? 0u : (lane / uint(SN));
const uint thrN = (SN == 32) ? lane : (lane % uint(SN));
const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * ROWS_PER_SG + thrM * uint(TM);
const uint r0 = threadgroup_position_in_grid.z * uint(RT);
const uint R = uint(x_shape[0]);

float acc[TM][RT];
#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm) {
    #pragma clang loop unroll(full)
    for (int m = 0; m < RT; ++m) acc[tm][m] = 0.0f;
}

if ((uint(K) & 7u) == 0u) {
    if (TM == 1) {
        if (row0 < uint(N)) {
            const uint64_t w_base = uint64_t(row0) * uint64_t(K);
            for (uint k = thrN * 8u; k < uint(K); k += uint(SN) * 8u) {
                const float4 w0 = float4(*((const device vec<T, 4>*)(w + w_base + k)));
                const float4 w1 = float4(*((const device vec<T, 4>*)(w + w_base + k + 4u)));
                #pragma clang loop unroll(full)
                for (int m = 0; m < RT; ++m) {
                    const uint r = r0 + uint(m);
                    if (r < R) {
                        const uint64_t xb = uint64_t(r) * uint64_t(K) + k;
                        const float4 x0 = float4(*((const device vec<T, 4>*)(x + xb)));
                        const float4 x1 = float4(*((const device vec<T, 4>*)(x + xb + 4u)));
                        float a = acc[0][m];
                        a = metal::fma(x0.x, w0.x, a);
                        a = metal::fma(x0.y, w0.y, a);
                        a = metal::fma(x0.z, w0.z, a);
                        a = metal::fma(x0.w, w0.w, a);
                        a = metal::fma(x1.x, w1.x, a);
                        a = metal::fma(x1.y, w1.y, a);
                        a = metal::fma(x1.z, w1.z, a);
                        a = metal::fma(x1.w, w1.w, a);
                        acc[0][m] = a;
                    }
                }
            }
        }
    } else {
        for (uint k = thrN * 8u; k < uint(K); k += uint(SN) * 8u) {
            float4 w0[TM];
            float4 w1[TM];
            #pragma clang loop unroll(full)
            for (int tm = 0; tm < TM; ++tm) {
                const uint n = metal::min(row0 + uint(tm), uint(N) - 1u);
                const uint64_t wb = uint64_t(n) * uint64_t(K) + k;
                w0[tm] = float4(*((const device vec<T, 4>*)(w + wb)));
                w1[tm] = float4(*((const device vec<T, 4>*)(w + wb + 4u)));
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < RT; ++m) {
                const uint r = r0 + uint(m);
                if (r < R) {
                    const uint64_t xb = uint64_t(r) * uint64_t(K) + k;
                    const float4 x0 = float4(*((const device vec<T, 4>*)(x + xb)));
                    const float4 x1 = float4(*((const device vec<T, 4>*)(x + xb + 4u)));
                    #pragma clang loop unroll(full)
                    for (int tm = 0; tm < TM; ++tm) {
                        float a = acc[tm][m];
                        a = metal::fma(x0.x, w0[tm].x, a);
                        a = metal::fma(x0.y, w0[tm].y, a);
                        a = metal::fma(x0.z, w0[tm].z, a);
                        a = metal::fma(x0.w, w0[tm].w, a);
                        a = metal::fma(x1.x, w1[tm].x, a);
                        a = metal::fma(x1.y, w1[tm].y, a);
                        a = metal::fma(x1.z, w1[tm].z, a);
                        a = metal::fma(x1.w, w1[tm].w, a);
                        acc[tm][m] = a;
                    }
                }
            }
        }
    }
} else {
    for (uint k = thrN; k < uint(K); k += uint(SN)) {
        #pragma clang loop unroll(full)
        for (int tm = 0; tm < TM; ++tm) {
            const uint n = row0 + uint(tm);
            if (n < uint(N)) {
                const float wv = float(w[uint64_t(n) * uint64_t(K) + k]);
                #pragma clang loop unroll(full)
                for (int m = 0; m < RT; ++m) {
                    const uint r = r0 + uint(m);
                    if (r < R) {
                        acc[tm][m] = metal::fma(float(x[uint64_t(r) * uint64_t(K) + k]), wv, acc[tm][m]);
                    }
                }
            }
        }
    }
}

#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm) {
    const uint n = row0 + uint(tm);
    #pragma clang loop unroll(full)
    for (int m = 0; m < RT; ++m) {
        const uint r = r0 + uint(m);
        float sum = acc[tm][m];
        if (SN == 32) {
            sum = simd_sum(sum);
        } else {
            for (ushort off = uint(SN) / 2u; off >= 1u; off >>= 1u) {
                sum += simd_shuffle_down(sum, off);
            }
        }
        if (thrN == 0u && n < uint(N) && r < R) {
            out[uint64_t(r) * uint64_t(N) + uint64_t(n)] = T(sum);
        }
    }
}
