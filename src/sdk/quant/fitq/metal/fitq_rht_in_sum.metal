// MLX fast Metal kernel body: input RHT -> OUT_T[M, D] PLUS per-block sums f32[M, D/BLOCK] in ONE launch!
// Inputs: x (T[M, D]), signs (u32[D/32])
// Outputs: out (OUT_T[M, D]), blk_sums (f32[M, D/BLOCK])
// Templates: T, OUT_T, D, BLOCK, TG_SIZE
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
uint nblk = uint(D) / uint(BLOCK);

if constexpr (BLOCK == 128) {
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint blk = threadgroup_position_in_grid.x * 4u + sg;
    if (blk >= nblk) return;
    uint base_d = blk * 128u;
    ulong row_off = ulong(row) * uint(D) + base_d;
    float4 v = float4(
        float(x[row_off + ln +  0u]),
        float(x[row_off + ln + 32u]),
        float(x[row_off + ln + 64u]),
        float(x[row_off + ln + 96u])
    );
    v.x *= fitq_sign_bit(signs, base_d + ln +  0u);
    v.y *= fitq_sign_bit(signs, base_d + ln + 32u);
    v.z *= fitq_sign_bit(signs, base_d + ln + 64u);
    v.w *= fitq_sign_bit(signs, base_d + ln + 96u);
    fitq_fwht128_unscaled(v, ln);
    v *= 0.08838834764831845f;
    OUT_T o0 = OUT_T(v.x), o1 = OUT_T(v.y), o2 = OUT_T(v.z), o3 = OUT_T(v.w);
    out[row_off + ln +  0u] = o0;
    out[row_off + ln + 32u] = o1;
    out[row_off + ln + 64u] = o2;
    out[row_off + ln + 96u] = o3;
    float s = simd_sum((float(o0) + float(o1)) + (float(o2) + float(o3)));
    if (ln == 0u) blk_sums[ulong(row) * nblk + blk] = s;
} else if constexpr (BLOCK == 256 && TG_SIZE == 128) {
    threadgroup float tg[4][128];
    threadgroup float sg_red[2][2];
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint pair = sg >> 1u;
    uint sub = sg & 1u;
    uint blk = threadgroup_position_in_grid.x * 2u + pair;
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
        v.x *= fitq_sign_bit(signs, base_d + i0 +  0u);
        v.y *= fitq_sign_bit(signs, base_d + i0 + 32u);
        v.z *= fitq_sign_bit(signs, base_d + i0 + 64u);
        v.w *= fitq_sign_bit(signs, base_d + i0 + 96u);
        fitq_fwht128_unscaled(v, ln);
        tg[sg][ln +  0u] = v.x;
        tg[sg][ln + 32u] = v.y;
        tg[sg][ln + 64u] = v.z;
        tg[sg][ln + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float half_s = 0.0f;
    if (blk < nblk) {
        uint base_d = blk * 256u;
        ulong row_off = ulong(row) * uint(D) + base_d;
        uint sg0 = pair * 2u;
        float4 a = float4(tg[sg0][ln + 0u], tg[sg0][ln + 32u], tg[sg0][ln + 64u], tg[sg0][ln + 96u]);
        float4 b = float4(tg[sg0 + 1u][ln + 0u], tg[sg0 + 1u][ln + 32u], tg[sg0 + 1u][ln + 64u], tg[sg0 + 1u][ln + 96u]);
        float4 v = (sub == 0u ? (a + b) : (a - b)) * 0.0625f;
        uint i0 = sub * 128u + ln;
        OUT_T o0 = OUT_T(v.x), o1 = OUT_T(v.y), o2 = OUT_T(v.z), o3 = OUT_T(v.w);
        out[row_off + i0 +  0u] = o0;
        out[row_off + i0 + 32u] = o1;
        out[row_off + i0 + 64u] = o2;
        out[row_off + i0 + 96u] = o3;
        half_s = simd_sum((float(o0) + float(o1)) + (float(o2) + float(o3)));
        if (ln == 0u) sg_red[pair][sub] = half_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk < nblk && sub == 0u && ln == 0u) {
        blk_sums[ulong(row) * nblk + blk] = sg_red[pair][0] + sg_red[pair][1];
    }
} else if constexpr (BLOCK == 1024 && TG_SIZE == 256) {
    threadgroup float tg[8][128];
    threadgroup float sg_red[4];
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    uint blk = threadgroup_position_in_grid.x;
    uint base_d = blk * 1024u;
    ulong row_off = ulong(row) * uint(D) + base_d;
    uint i0 = sg * 128u + ln;
    float4 v = float4(
        float(x[row_off + i0 +  0u]),
        float(x[row_off + i0 + 32u]),
        float(x[row_off + i0 + 64u]),
        float(x[row_off + i0 + 96u])
    );
    v.x *= fitq_sign_bit(signs, base_d + i0 +  0u);
    v.y *= fitq_sign_bit(signs, base_d + i0 + 32u);
    v.z *= fitq_sign_bit(signs, base_d + i0 + 64u);
    v.w *= fitq_sign_bit(signs, base_d + i0 + 96u);
    fitq_fwht128_unscaled(v, ln);
    tg[sg][ln +  0u] = v.x;
    tg[sg][ln + 32u] = v.y;
    tg[sg][ln + 64u] = v.z;
    tg[sg][ln + 96u] = v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float col_sum = 0.0f;
    if (tid < 128u) {
        float a[8];
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) a[k] = tg[k][tid];
        fitq_fwht8_regs(a);
        FITQ_UNROLL for (uint k = 0u; k < 8u; ++k) {
            OUT_T ov = OUT_T(a[k] * 0.03125f);
            out[row_off + k * 128u + tid] = ov;
            col_sum += float(ov);
        }
    }
    float sg_s = simd_sum(col_sum);
    if (sg < 4u && ln == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        blk_sums[ulong(row) * nblk + blk] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
} else {
    threadgroup float sh[BLOCK];
    threadgroup float sg_red[8];
    uint blk = threadgroup_position_in_grid.x;
    uint base_d = blk * uint(BLOCK);
    ulong row_off = ulong(row) * uint(D) + base_d;
    for (uint i = tid; i < uint(BLOCK); i += uint(TG_SIZE)) {
        sh[i] = float(x[row_off + i]) * fitq_sign_bit(signs, base_d + i);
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
    float lsum = 0.0f;
    for (uint i = tid; i < uint(BLOCK); i += uint(TG_SIZE)) {
        OUT_T ov = OUT_T(sh[i] * inv_s);
        out[row_off + i] = ov;
        lsum += float(ov);
    }
    float sg_s = simd_sum(lsum);
    uint sg = tid >> 5u;
    uint ln = tid & 31u;
    if (ln == 0u) sg_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nsg = uint(TG_SIZE) >> 5u;
        float tot = 0.0f;
        for (uint k = 0u; k < nsg; ++k) tot += sg_red[k];
        blk_sums[ulong(row) * nblk + blk] = tot;
    }
}
