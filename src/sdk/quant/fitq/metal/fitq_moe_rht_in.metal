// MLX fast Metal kernel body: per-expert normalized Walsh-Hadamard transform with signs[E, D/32].
// MODE=0 (in):  out = had(x * signs[eid]) / sqrt(BLOCK)
// MODE=1 (out): out = had(x) / sqrt(BLOCK) * signs[eid]
// Inputs: x (T[N_OUT, D]), signs (u32[E, D/32]), rhs_idx (u32[N_OUT])
// Output: out (T[N_OUT, D])
// Templates: T, D, SIGN_STRIDE, SIGN_OFF, BLOCK, MODE, TG_SIZE
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
uint eid = rhs_idx[row];
auto esigns = signs + ulong(eid) * ulong(SIGN_STRIDE) + ulong(SIGN_OFF);

if constexpr (BLOCK == 128) {
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint blk = threadgroup_position_in_grid.x * 4u + sg;
    uint nblk = uint(D) >> 7u;
    if (blk >= nblk) return;
    uint base_d = blk * 128u;
    ulong row_off = ulong(row) * uint(D) + base_d;
    float4 v = float4(
        float(x[row_off + ln +  0u]),
        float(x[row_off + ln + 32u]),
        float(x[row_off + ln + 64u]),
        float(x[row_off + ln + 96u])
    );
    if constexpr (MODE == 0) {
        v.x *= fitq_sign_bit(esigns, base_d + ln +  0u);
        v.y *= fitq_sign_bit(esigns, base_d + ln + 32u);
        v.z *= fitq_sign_bit(esigns, base_d + ln + 64u);
        v.w *= fitq_sign_bit(esigns, base_d + ln + 96u);
    }
    fitq_fwht128_unscaled(v, ln);
    v *= 0.08838834764831845f;
    if constexpr (MODE == 1) {
        v.x *= fitq_sign_bit(esigns, base_d + ln +  0u);
        v.y *= fitq_sign_bit(esigns, base_d + ln + 32u);
        v.z *= fitq_sign_bit(esigns, base_d + ln + 64u);
        v.w *= fitq_sign_bit(esigns, base_d + ln + 96u);
    }
    out[row_off + ln +  0u] = T(v.x);
    out[row_off + ln + 32u] = T(v.y);
    out[row_off + ln + 64u] = T(v.z);
    out[row_off + ln + 96u] = T(v.w);
} else if constexpr (BLOCK == 256 && TG_SIZE == 128) {
    threadgroup float tg[4][128];
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint pair = sg >> 1u;
    uint sub = sg & 1u;
    uint blk = threadgroup_position_in_grid.x * 2u + pair;
    uint nblk = uint(D) >> 8u;
    if (blk < nblk) {
        uint base_d = blk * 256u;
        ulong row_off = ulong(row) * uint(D) + base_d;
        uint i0 = sub * 128u + ln;
        float4 v = float4(
            float(x[row_off + i0 +  0u]),
            float(x[row_off + i0 + 32u]),
            float(x[row_off + i0 + 64u]),
            float(x[row_off + i0 + 96u])
        );
        if constexpr (MODE == 0) {
            v.x *= fitq_sign_bit(esigns, base_d + i0 +  0u);
            v.y *= fitq_sign_bit(esigns, base_d + i0 + 32u);
            v.z *= fitq_sign_bit(esigns, base_d + i0 + 64u);
            v.w *= fitq_sign_bit(esigns, base_d + i0 + 96u);
        }
        fitq_fwht128_unscaled(v, ln);
        tg[sg][ln +  0u] = v.x;
        tg[sg][ln + 32u] = v.y;
        tg[sg][ln + 64u] = v.z;
        tg[sg][ln + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk < nblk) {
        uint base_d = blk * 256u;
        ulong row_off = ulong(row) * uint(D) + base_d;
        uint sg0 = pair * 2u;
        float4 a = float4(tg[sg0][ln + 0u], tg[sg0][ln + 32u], tg[sg0][ln + 64u], tg[sg0][ln + 96u]);
        float4 b = float4(tg[sg0 + 1u][ln + 0u], tg[sg0 + 1u][ln + 32u], tg[sg0 + 1u][ln + 64u], tg[sg0 + 1u][ln + 96u]);
        float4 v = (sub == 0u ? (a + b) : (a - b)) * 0.0625f;
        uint i0 = sub * 128u + ln;
        if constexpr (MODE == 1) {
            v.x *= fitq_sign_bit(esigns, base_d + i0 +  0u);
            v.y *= fitq_sign_bit(esigns, base_d + i0 + 32u);
            v.z *= fitq_sign_bit(esigns, base_d + i0 + 64u);
            v.w *= fitq_sign_bit(esigns, base_d + i0 + 96u);
        }
        out[row_off + i0 +  0u] = T(v.x);
        out[row_off + i0 + 32u] = T(v.y);
        out[row_off + i0 + 64u] = T(v.z);
        out[row_off + i0 + 96u] = T(v.w);
    }
} else {
    threadgroup float sh[BLOCK];
    uint blk = threadgroup_position_in_grid.x;
    uint base_d = blk * uint(BLOCK);
    ulong row_off = ulong(row) * uint(D) + base_d;
    for (uint i = tid; i < uint(BLOCK); i += uint(TG_SIZE)) {
        float v = float(x[row_off + i]);
        if constexpr (MODE == 0) v *= fitq_sign_bit(esigns, base_d + i);
        sh[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < uint(BLOCK); h <<= 1u) {
        uint half_n = uint(BLOCK) >> 1u;
        for (uint idx = tid; idx < half_n; idx += uint(TG_SIZE)) {
            uint grp = idx / h;
            uint off = idx % h;
            uint i0 = grp * (2u * h) + off;
            uint i1 = i0 + h;
            float a = sh[i0];
            float b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_s = rsqrt(float(BLOCK));
    for (uint i = tid; i < uint(BLOCK); i += uint(TG_SIZE)) {
        float v = sh[i] * inv_s;
        if constexpr (MODE == 1) v *= fitq_sign_bit(esigns, base_d + i);
        out[row_off + i] = T(v);
    }
}
