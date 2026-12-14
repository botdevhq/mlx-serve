// MLX fast Metal kernel body: reduce SPLIT_K partial sums [SPLIT_K, M, N] -> T[M, N] with optional ROT_OUT WHT + out_signs!
// Inputs: partials (f32[SPLIT_K, M, N]), out_signs (u32[...])
// Output: out (T[M, N])
// Templates: T, N, M, SPLIT_K, ROT_OUT, TG_SIZE
uint tid = thread_position_in_threadgroup.x;
uint blk = threadgroup_position_in_grid.x;
uint r   = threadgroup_position_in_grid.y;

if constexpr (ROT_OUT <= 1) {
    uint col = blk * uint(TG_SIZE) + tid;
    if (col < uint(N)) {
        float acc = 0.0f;
        FITQ_UNROLL for (uint sk = 0u; sk < uint(SPLIT_K); ++sk) {
            acc += partials[(ulong(sk) * uint(M) + r) * uint(N) + col];
        }
        out[ulong(r) * uint(N) + col] = T(acc);
    }
} else if constexpr (ROT_OUT == 128) {
    // 0 threadgroup barriers! 4 SGs/TG = 4 blocks of 128!
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint b128 = blk * 4u + sg;
    uint base_c = b128 * 128u;
    if (base_c >= uint(N)) return;
    float4 v = float4(0.0f);
    FITQ_UNROLL for (uint sk = 0u; sk < uint(SPLIT_K); ++sk) {
        ulong off = (ulong(sk) * uint(M) + r) * uint(N) + base_c;
        v.x += partials[off + ln +  0u];
        v.y += partials[off + ln + 32u];
        v.z += partials[off + ln + 64u];
        v.w += partials[off + ln + 96u];
    }
    fitq_fwht128_unscaled(v, ln);
    v *= 0.08838834764831845f;
    v.x *= fitq_sign_bit(out_signs, base_c + ln +  0u);
    v.y *= fitq_sign_bit(out_signs, base_c + ln + 32u);
    v.z *= fitq_sign_bit(out_signs, base_c + ln + 64u);
    v.w *= fitq_sign_bit(out_signs, base_c + ln + 96u);
    ulong out_off = ulong(r) * uint(N) + base_c;
    out[out_off + ln +  0u] = T(v.x);
    out[out_off + ln + 32u] = T(v.y);
    out[out_off + ln + 64u] = T(v.z);
    out[out_off + ln + 96u] = T(v.w);
} else {
    threadgroup float tg_y[128];
    uint n_tg = uint(ROT_OUT);
    if (tid < n_tg) {
        uint col = blk * n_tg + tid;
        float acc = 0.0f;
        if (col < uint(N)) {
            for (uint sk = 0u; sk < uint(SPLIT_K); ++sk) {
                acc += partials[(ulong(sk) * uint(M) + r) * uint(N) + col];
            }
        }
        tg_y[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_n = n_tg >> 1u;
    for (uint h = 1u; h < n_tg; h <<= 1u) {
        if (tid < half_n) {
            uint grp = tid / h;
            uint off = tid % h;
            uint i0 = grp * (2u * h) + off;
            uint i1 = i0 + h;
            float u = tg_y[i0];
            float v = tg_y[i1];
            tg_y[i0] = u + v;
            tg_y[i1] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < n_tg) {
        uint col = blk * n_tg + tid;
        if (col < uint(N)) {
            float yv = tg_y[tid] * rsqrt(float(ROT_OUT)) * fitq_sign_bit(out_signs, col);
            out[ulong(r) * uint(N) + col] = T(yv);
        }
    }
}
