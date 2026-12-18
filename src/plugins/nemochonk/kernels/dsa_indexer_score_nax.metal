// M5/M6 NAX causal-skipping DSA sparse indexer scorer: loads MQA k_cache ONCE across all IH heads.
// Computes neg_scores[q, k] = (k > past + q) ? +inf : -sum_{h=0..IH-1} max(0, dot(iq[q, h], k_cache[k, HD..])) * iw[q, h].
// Grid: (((T_KV + BN - 1) / BN) * TGN, (Q + BM - 1) / BM, 1), TG: (TGN, 1, 1) where TGN = (BM/16)*(BN/32)*32.
// Template args: T (bf16/f16), IH, IHD (mult of 32, <= 128), HD (mult of 4), K_STRIDE (mult of 4), BM (64), BN (64), DK (32).
constexpr int WM = BM / 16;
constexpr int WN = BN / 32;
constexpr int NSG = WM * WN;
constexpr int TGN = NSG * 32;

const int L = iq_shape[0];
const int past = params[0];
const int t_kv = params[1];
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int l0 = int(threadgroup_position_in_grid.y) * BM;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const int rows_left = metal::min(BM, L - l0);
const int end = metal::min(t_kv, n0 + BN);
if (rows_left <= 0 || n0 >= t_kv) return;

// Causal tile early exit: every key in [n0..end) is strictly future for every query in [l0..l0+rows_left).
if (n0 > past + l0 + rows_left - 1) {
    for (int r = 0; r < rows_left; ++r) {
        const size_t ob = size_t(l0 + r) * size_t(t_kv);
        for (int n = n0 + int(tid); n < end; n += TGN) {
            neg_scores[ob + size_t(n)] = INFINITY;
        }
    }
    return;
}

constexpr int C4 = IHD / 4;
constexpr int KS4 = K_STRIDE / 4;
constexpr int HD4 = HD / 4;
using T4 = metal::vec<T, 4>;
threadgroup T kt[BN * IHD];
for (uint i = tid; i < uint(BN * C4); i += uint(TGN)) {
    const int n = n0 + int(i / uint(C4));
    const int c4 = int(i % uint(C4));
    ((threadgroup T4*)kt)[i] = (n < t_kv)
        ? ((const device T4*)k_cache)[size_t(n) * size_t(KS4) + size_t(HD4 + c4)]
        : T4(T(0));
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const int sg_m = int(sg) / WN;
const int sg_n = int(sg) % WN;
const int sg_l0 = l0 + sg_m * 16;
if (sg_l0 >= L) return;

const int sg_n0 = n0 + sg_n * 32;
const int sg_rows = metal::min(16, L - sg_l0);
const ushort qid = ushort(lane >> 2);
const ushort fm = (qid & 4) | ((ushort(lane) >> 1) & 3);
const ushort fn = ((qid & 2) | (ushort(lane) & 1)) * 4;
const int r0 = sg_l0 + int(fm);
const int r1 = r0 + 8;
const int r0_safe = metal::min(r0, L - 1);
const int r1_safe = metal::min(r1, L - 1);

using ext_t = metal::dextents<int, 2>;
using str_t = metal::array<int, 2>;
constexpr auto desc = matmul2d_descriptor(
    16, 32, DK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;

tensor<threadgroup T, ext_t, metal::tensor_inline> B(kt + sg_n * 32 * IHD, ext_t(IHD, 32));
auto b0 = B.template slice<DK, 32>(0, 0);
tensor<device T, ext_t, metal::tensor_inline> A0(
    (device T*)iq + size_t(sg_l0) * size_t(IH) * size_t(IHD), ext_t(IHD, sg_rows), str_t{1, IH * IHD});
auto a0 = A0.template slice<DK, 16>(0, 0);
auto ct_c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();

float acc[16];
#pragma clang loop unroll(full)
for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

for (int h = 0; h < IH; ++h) {
    const float w0 = iw[size_t(r0_safe) * size_t(IH) + size_t(h)];
    const float w1 = iw[size_t(r1_safe) * size_t(IH) + size_t(h)];
    tensor<device T, ext_t, metal::tensor_inline> A(
        (device T*)iq + (size_t(sg_l0) * size_t(IH) + size_t(h)) * size_t(IHD),
        ext_t(IHD, sg_rows), str_t{1, IH * IHD});
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) ct_c[e] = 0.0f;
    for (int k0 = 0; k0 < IHD; k0 += DK) {
        auto a = A.template slice<DK, 16>(k0, 0);
        auto b = B.template slice<DK, 32>(k0, 0);
        op.run(a, b, ct_c);
    }
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        const float d0 = ct_c[j], d1 = ct_c[4 + j], d2 = ct_c[8 + j], d3 = ct_c[12 + j];
        acc[j]      = metal::fma((d0 > 0.0f || d0 != d0) ? d0 : 0.0f, w0, acc[j]);
        acc[4 + j]  = metal::fma((d1 > 0.0f || d1 != d1) ? d1 : 0.0f, w1, acc[4 + j]);
        acc[8 + j]  = metal::fma((d2 > 0.0f || d2 != d2) ? d2 : 0.0f, w0, acc[8 + j]);
        acc[12 + j] = metal::fma((d3 > 0.0f || d3 != d3) ? d3 : 0.0f, w1, acc[12 + j]);
    }
}

const int max_kv0 = past + r0;
const int max_kv1 = past + r1;
#pragma clang loop unroll(full)
for (short j = 0; j < 4; ++j) {
    const int c0 = sg_n0 + int(fn) + int(j);
    const int c1 = c0 + 16;
    if (r0 < L) {
        if (c0 < t_kv) neg_scores[size_t(r0) * size_t(t_kv) + size_t(c0)] = (c0 > max_kv0) ? INFINITY : -acc[j];
        if (c1 < t_kv) neg_scores[size_t(r0) * size_t(t_kv) + size_t(c1)] = (c1 > max_kv0) ? INFINITY : -acc[8 + j];
    }
    if (r1 < L) {
        if (c0 < t_kv) neg_scores[size_t(r1) * size_t(t_kv) + size_t(c0)] = (c0 > max_kv1) ? INFINITY : -acc[4 + j];
        if (c1 < t_kv) neg_scores[size_t(r1) * size_t(t_kv) + size_t(c1)] = (c1 > max_kv1) ? INFINITY : -acc[12 + j];
    }
}
