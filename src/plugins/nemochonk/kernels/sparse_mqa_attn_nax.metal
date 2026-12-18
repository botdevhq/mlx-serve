// M5/M6 NAX Flash Sparse MQA attention over per-query top-k indices for HD == 256, H % 16 == 0.
// One threadgroup handles one query row across HGN head groups of 16 heads (4 SGs per head group).
// Processes BK = 128 keys/block: 16x32x16 NAX QK^T -> TG-staged f16 probs -> 16x32x16 NAX PV (2 tiles of 32 dims/SG).
// Inputs: q [S, H, HD] (T), k_cache [T_KV, K_STRIDE] (T), v_cache [T_KV, HD] (T), indices [S, TOPK] (i32), scale_arr [1] (f32).
// Output: out [S, H, HD] (T).
// Grid: (((H / 16) / HGN) * (4 * HGN * 32), S, 1), TG: (4 * HGN * 32, 1, 1).
// Template args: T (bf16/f16), H (mult of 16), HD (256), K_STRIDE (mult of 4), TOPK, HGN (1 or 2).
constexpr int BK = 128;
constexpr int NSG = 4 * HGN;

const int s = int(threadgroup_position_in_grid.y);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const int hgl = int(sg) >> 2;
const int hg = int(threadgroup_position_in_grid.x) * HGN + hgl;
const int qq = int(sg) & 3;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u;

threadgroup int sel[2][BK];
threadgroup float red_max[NSG][16];
threadgroup float red_sum[NSG][16];
threadgroup half p_tg[HGN][BK / 16][32 * 8];

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
auto sc = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
auto o0 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
auto o1 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

#pragma clang loop unroll(full)
for (short e = 0; e < 16; ++e) {
    o0[e] = 0.0f;
    o1[e] = 0.0f;
}

const float scale = scale_arr[0];
const int h0 = 16 * hg + int(fm);
float m_run[2] = {-INFINITY, -INFINITY};
float l_run[2] = {0.0f, 0.0f};
const device T* qr0 = q + (size_t(s) * size_t(H) + size_t(h0)) * size_t(HD) + fn;
const device T* qr1 = qr0 + 8 * HD;
const device int* idx_row = indices + size_t(s) * size_t(TOPK);

const int nb = (TOPK + BK - 1) / BK;
for (int b = 0; b < nb; ++b) {
    const int sb = b & 1;
    if (int(tid) < BK) {
        const int c = b * BK + int(tid);
        const int r = (c < TOPK) ? idx_row[c] : -1;
        sel[sb][tid] = (r >= 0) ? r : -1;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // 1. S = Q * K^T for 16 heads x 32 keys of this quarter.
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
    if (metal::simd_any(sel[sb][qq * 32 + int(lane)] >= 0)) {
        int kr_idx[2][2];
        const device T* kr[2][2];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rk = sel[sb][qq * 32 + tn * 16 + fm + i * 8];
                kr_idx[tn][i] = rk;
                kr[tn][i] = k_cache + size_t(metal::max(rk, 0)) * size_t(K_STRIDE) + fn;
            }
        }
        #pragma clang loop unroll_count(4)
        for (short kk = 0; kk < HD; kk += 16) {
            const metal::vec<T, 4> a0 = *(const device metal::vec<T, 4>*)(qr0 + kk);
            const metal::vec<T, 4> a1 = *(const device metal::vec<T, 4>*)(qr1 + kk);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                qa[j] = a0[j];
                qa[4 + j] = a1[j];
            }
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const metal::vec<T, 4> kv = (kr_idx[tn][i] >= 0)
                        ? *(const device metal::vec<T, 4>*)(kr[tn][i] + kk)
                        : metal::vec<T, 4>(T(0));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv[j];
                }
            }
            qk_op.run(qa, kb, sc);
        }
    }

    // 2. Block max per head reduced across the 4 quarters of the head group.
    bool ok[2][4];
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) ok[tn][j] = sel[sb][qq * 32 + tn * 16 + fn + j] >= 0;

    float bmx[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                if (ok[tn][j]) {
                    const float v = scale * float(sc[tn * 8 + i * 4 + j]);
                    m = (v > m || v != v) ? v : m;
                }
            }
        }
        const float s1 = metal::simd_shuffle_xor(m, ushort(1));
        m = (s1 > m || s1 != s1) ? s1 : m;
        const float s8 = metal::simd_shuffle_xor(m, ushort(8));
        m = (s8 > m || s8 != s8) ? s8 : m;
        bmx[i] = m;
    }
    if (row_writer) {
        red_max[sg][fm] = bmx[0];
        red_max[sg][fm + 8] = bmx[1];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float mnew[2], alpha[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(fm) + i * 8;
        const int s0 = hgl * 4;
        const float bm0 = red_max[s0][r];
        const float bm1 = red_max[s0 + 1][r];
        const float bm2 = red_max[s0 + 2][r];
        const float bm3 = red_max[s0 + 3][r];
        float bm = (bm1 > bm0 || bm1 != bm1) ? bm1 : bm0;
        bm = (bm2 > bm || bm2 != bm2) ? bm2 : bm;
        bm = (bm3 > bm || bm3 != bm3) ? bm3 : bm;
        mnew[i] = (bm > m_run[i] || bm != bm) ? bm : m_run[i];
        alpha[i] = (m_run[i] > -INFINITY && mnew[i] > -INFINITY) ? metal::exp(m_run[i] - mnew[i]) : 0.0f;
        m_run[i] = mnew[i];
    }

    // 3. Stage P = exp(scale * S - mnew) as f16 into p_tg and reduce row sums across 4 quarters.
    float rs[2] = {0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn) {
        metal::vec<half, 8> hv;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const float e = (ok[tn][j] && mnew[i] > -INFINITY)
                    ? metal::exp(scale * float(sc[tn * 8 + i * 4 + j]) - mnew[i])
                    : 0.0f;
                hv[i * 4 + j] = half(e);
                rs[i] += e;
            }
        }
        *(threadgroup metal::vec<half, 8>*)(&p_tg[hgl][qq * 2 + tn][lane * 8]) = hv;
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        rs[i] += metal::simd_shuffle_xor(rs[i], ushort(1));
        rs[i] += metal::simd_shuffle_xor(rs[i], ushort(8));
    }
    if (row_writer) {
        red_sum[sg][fm] = rs[0];
        red_sum[sg][fm + 8] = rs[1];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(fm) + i * 8;
        const int s0 = hgl * 4;
        l_run[i] = l_run[i] * alpha[i]
            + (((red_sum[s0][r] + red_sum[s0 + 1][r]) + red_sum[s0 + 2][r]) + red_sum[s0 + 3][r]);
    }

    // 4. O = O * alpha + P * V for dims qq * 64 .. qq * 64 + 63 (two 16x32 tiles o0, o1).
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
        const float a = alpha[(e >> 2) & 1];
        o0[e] *= a;
        o1[e] *= a;
    }
    for (short ks = 0; ks < BK / 16; ++ks) {
        if (!metal::simd_any(sel[sb][ks * 16 + int(lane & 15u)] >= 0)) continue;
        const metal::vec<half, 8> hv = *(const threadgroup metal::vec<half, 8>*)(&p_tg[hgl][ks][lane * 8]);
        #pragma clang loop unroll(full)
        for (short e = 0; e < 8; ++e) pa[e] = hv[e];
        const int rv0 = sel[sb][ks * 16 + fm];
        const int rv1 = sel[sb][ks * 16 + fm + 8];
        const device T* v0 = v_cache + size_t(metal::max(rv0, 0)) * size_t(HD) + qq * 64 + fn;
        const device T* v1 = v_cache + size_t(metal::max(rv1, 0)) * size_t(HD) + qq * 64 + fn;

        // Tile o0: dims qq*64 + 0..31
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            const metal::vec<T, 4> x0 = (rv0 >= 0) ? *(const device metal::vec<T, 4>*)(v0 + tn * 16) : metal::vec<T, 4>(T(0));
            const metal::vec<T, 4> x1 = (rv1 >= 0) ? *(const device metal::vec<T, 4>*)(v1 + tn * 16) : metal::vec<T, 4>(T(0));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb[tn * 8 + j] = x0[j];
                pb[tn * 8 + 4 + j] = x1[j];
            }
        }
        pv_op.run(pa, pb, o0);

        // Tile o1: dims qq*64 + 32..63
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            const metal::vec<T, 4> x0 = (rv0 >= 0) ? *(const device metal::vec<T, 4>*)(v0 + 32 + tn * 16) : metal::vec<T, 4>(T(0));
            const metal::vec<T, 4> x1 = (rv1 >= 0) ? *(const device metal::vec<T, 4>*)(v1 + 32 + tn * 16) : metal::vec<T, 4>(T(0));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb[tn * 8 + j] = x0[j];
                pb[tn * 8 + 4 + j] = x1[j];
            }
        }
        pv_op.run(pa, pb, o1);
    }
}

// 5. Epilogue: O / l stored directly to out[s, h, d].
const float inv[2] = {
    (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f,
    (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f,
};
#pragma clang loop unroll(full)
for (short e = 0; e < 16; e += 2) {
    const short i = (e >> 2) & 1;
    const short tn = e >> 3;
    const short j = e & 3;
    const int h = h0 + i * 8;
    const int d0 = qq * 64 + tn * 16 + fn + j;
    const int d1 = d0 + 32;
    device T* row_out = out + (size_t(s) * size_t(H) + size_t(h)) * size_t(HD);
    *(device metal::vec<T, 2>*)(row_out + d0) = metal::vec<T, 2>(T(o0[e] * inv[i]), T(o0[e + 1] * inv[i]));
    *(device metal::vec<T, 2>*)(row_out + d1) = metal::vec<T, 2>(T(o1[e] * inv[i]), T(o1[e + 1] * inv[i]));
}
