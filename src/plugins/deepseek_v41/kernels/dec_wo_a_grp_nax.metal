// dec_wo_a_grp_nax: zero-transpose grouped MXFP8 wo_a on Metal 4 NAX (M5 Ultra).
// Reads x directly in [L, GROUPS, K] bf16 (no [GROUPS, L, K] transpose), reads MXFP8 w [GROUPS, N, K/4]
// and scales [GROUPS, N, K/32] ONCE across all M_TILES (up to 48 rows), and writes [SPLIT_K, L, GROUPS*N].
const int L = int(x_shape[0]);
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int g = int(threadgroup_position_in_grid.y);
const int sk = int(threadgroup_position_in_grid.z);

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);

constexpr int NCH_TOT = K / 64;
constexpr int NCH = NCH_TOT / SPLIT_K;
const int ch0 = sk * NCH;
constexpr int KW4 = K / 16;
constexpr int KG = K / 32;
constexpr int X_STRIDE_U4 = (GROUPS * K) / 8;
constexpr int X_G_OFF_U4 = K / 8;
constexpr int OW = GROUPS * N;

const uint row0 = uint(g) * uint(N) + uint(tile * 128) + sg * 32u;
const device uint4* wptr[4];
const device uchar* sptr[4];
for (int j = 0; j < 4; ++j) {
  const uint wr = row0 + uint(fm) + 8u * uint(j);
  wptr[j] = (const device uint4*)w + wr * uint(KW4) + uint(ch0 * 4) + uint(f4);
  sptr[j] = scales + wr * uint(KG) + uint(ch0 * 2) + uint(f4 >> 1);
}
const device uint4* xbase = (const device uint4*)x + uint(g) * uint(X_G_OFF_U4) + uint(ch0 * 8) + uint(f4) * 2u;

constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
auto ct_c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
auto ct_c2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
for (short i = 0; i < 16; ++i) {
  ct_c0[i] = 0.0f;
  if constexpr (M_TILES > 1) ct_c1[i] = 0.0f;
  if constexpr (M_TILES > 2) ct_c2[i] = 0.0f;
}

uint4 q[4];
uint e[4];
for (int j = 0; j < 4; ++j) {
  q[j] = wptr[j][0];
  e[j] = uint(sptr[j][0]);
}

const int r0a = int(fm), r0b = int(fm) + 8;
const int r1a = 16 + int(fm), r1b = 24 + int(fm);
const int r2a = 32 + int(fm), r2b = 40 + int(fm);

for (int c = 0; c < NCH; ++c) {
  uint4 qn[4];
  uint en[4];
  if (c + 1 < NCH) {
    for (int j = 0; j < 4; ++j) {
      qn[j] = wptr[j][4 * (c + 1)];
      en[j] = uint(sptr[j][2 * (c + 1)]);
    }
  }

  uint4 xa0[2], xb0[2], xa1[2], xb1[2], xa2[2], xb2[2];
  if (r0a < L) { xa0[0] = xbase[size_t(r0a) * X_STRIDE_U4 + 8 * c]; xa0[1] = xbase[size_t(r0a) * X_STRIDE_U4 + 8 * c + 1]; } else { xa0[0] = uint4(0); xa0[1] = uint4(0); }
  if (r0b < L) { xb0[0] = xbase[size_t(r0b) * X_STRIDE_U4 + 8 * c]; xb0[1] = xbase[size_t(r0b) * X_STRIDE_U4 + 8 * c + 1]; } else { xb0[0] = uint4(0); xb0[1] = uint4(0); }
  if constexpr (M_TILES > 1) {
    if (r1a < L) { xa1[0] = xbase[size_t(r1a) * X_STRIDE_U4 + 8 * c]; xa1[1] = xbase[size_t(r1a) * X_STRIDE_U4 + 8 * c + 1]; } else { xa1[0] = uint4(0); xa1[1] = uint4(0); }
    if (r1b < L) { xb1[0] = xbase[size_t(r1b) * X_STRIDE_U4 + 8 * c]; xb1[1] = xbase[size_t(r1b) * X_STRIDE_U4 + 8 * c + 1]; } else { xb1[0] = uint4(0); xb1[1] = uint4(0); }
  }
  if constexpr (M_TILES > 2) {
    if (r2a < L) { xa2[0] = xbase[size_t(r2a) * X_STRIDE_U4 + 8 * c]; xa2[1] = xbase[size_t(r2a) * X_STRIDE_U4 + 8 * c + 1]; } else { xa2[0] = uint4(0); xa2[1] = uint4(0); }
    if (r2b < L) { xb2[0] = xbase[size_t(r2b) * X_STRIDE_U4 + 8 * c]; xb2[1] = xbase[size_t(r2b) * X_STRIDE_U4 + 8 * c + 1]; } else { xb2[0] = uint4(0); xb2[1] = uint4(0); }
  }

  for (int t = 0; t < 4; ++t) {
    for (int j = 0; j < 4; ++j) {
      const uint wv = t == 0 ? q[j].x : t == 1 ? q[j].y : t == 2 ? q[j].z : q[j].w;
      const float sc = as_type<float>(e[j] == 0u ? 0x400000u : (e[j] << 23)) * 256.0f;
      const float2 lo = float2(as_type<half2>(((wv << 7) & 0x3F803F80u) | ((wv << 8) & 0x80008000u))) * sc;
      const float2 hi = float2(as_type<half2>(((wv >> 1) & 0x3F803F80u) | (wv & 0x80008000u))) * sc;
      const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u);
      const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u);
      ct_b[4 * j + 0] = as_type<bfloat>(ushort(p01 & 0xFFFFu));
      ct_b[4 * j + 1] = as_type<bfloat>(ushort(p01 >> 16));
      ct_b[4 * j + 2] = as_type<bfloat>(ushort(p23 & 0xFFFFu));
      ct_b[4 * j + 3] = as_type<bfloat>(ushort(p23 >> 16));
    }
    {
      const uint4 xxa = xa0[t >> 1], xxb = xb0[t >> 1];
      const uint2 wa = (t & 1) ? uint2(xxa.z, xxa.w) : uint2(xxa.x, xxa.y);
      const uint2 wb = (t & 1) ? uint2(xxb.z, xxb.w) : uint2(xxb.x, xxb.y);
      ct_a[0] = as_type<bfloat>(ushort(wa.x & 0xFFFFu));
      ct_a[1] = as_type<bfloat>(ushort(wa.x >> 16));
      ct_a[2] = as_type<bfloat>(ushort(wa.y & 0xFFFFu));
      ct_a[3] = as_type<bfloat>(ushort(wa.y >> 16));
      ct_a[4] = as_type<bfloat>(ushort(wb.x & 0xFFFFu));
      ct_a[5] = as_type<bfloat>(ushort(wb.x >> 16));
      ct_a[6] = as_type<bfloat>(ushort(wb.y & 0xFFFFu));
      ct_a[7] = as_type<bfloat>(ushort(wb.y >> 16));
      op.run(ct_a, ct_b, ct_c0);
    }
    if constexpr (M_TILES > 1) {
      const uint4 xxa = xa1[t >> 1], xxb = xb1[t >> 1];
      const uint2 wa = (t & 1) ? uint2(xxa.z, xxa.w) : uint2(xxa.x, xxa.y);
      const uint2 wb = (t & 1) ? uint2(xxb.z, xxb.w) : uint2(xxb.x, xxb.y);
      ct_a[0] = as_type<bfloat>(ushort(wa.x & 0xFFFFu));
      ct_a[1] = as_type<bfloat>(ushort(wa.x >> 16));
      ct_a[2] = as_type<bfloat>(ushort(wa.y & 0xFFFFu));
      ct_a[3] = as_type<bfloat>(ushort(wa.y >> 16));
      ct_a[4] = as_type<bfloat>(ushort(wb.x & 0xFFFFu));
      ct_a[5] = as_type<bfloat>(ushort(wb.x >> 16));
      ct_a[6] = as_type<bfloat>(ushort(wb.y & 0xFFFFu));
      ct_a[7] = as_type<bfloat>(ushort(wb.y >> 16));
      op.run(ct_a, ct_b, ct_c1);
    }
    if constexpr (M_TILES > 2) {
      const uint4 xxa = xa2[t >> 1], xxb = xb2[t >> 1];
      const uint2 wa = (t & 1) ? uint2(xxa.z, xxa.w) : uint2(xxa.x, xxa.y);
      const uint2 wb = (t & 1) ? uint2(xxb.z, xxb.w) : uint2(xxb.x, xxb.y);
      ct_a[0] = as_type<bfloat>(ushort(wa.x & 0xFFFFu));
      ct_a[1] = as_type<bfloat>(ushort(wa.x >> 16));
      ct_a[2] = as_type<bfloat>(ushort(wa.y & 0xFFFFu));
      ct_a[3] = as_type<bfloat>(ushort(wa.y >> 16));
      ct_a[4] = as_type<bfloat>(ushort(wb.x & 0xFFFFu));
      ct_a[5] = as_type<bfloat>(ushort(wb.x >> 16));
      ct_a[6] = as_type<bfloat>(ushort(wb.y & 0xFFFFu));
      ct_a[7] = as_type<bfloat>(ushort(wb.y >> 16));
      op.run(ct_a, ct_b, ct_c2);
    }
  }
  if (c + 1 < NCH) {
    for (int j = 0; j < 4; ++j) {
      q[j] = qn[j];
      e[j] = en[j];
    }
  }
}

const uint col = row0 + uint(f4) * 4u;
const size_t sk_off = size_t(sk) * size_t(L) * size_t(OW);

if (r0a < L) {
  device OT* o = out + sk_off + size_t(r0a) * size_t(OW) + col;
  for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c0[i]); o[16 + i] = OT(ct_c0[8 + i]); }
}
if (r0b < L) {
  device OT* o = out + sk_off + size_t(r0b) * size_t(OW) + col;
  for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c0[4 + i]); o[16 + i] = OT(ct_c0[12 + i]); }
}
if constexpr (M_TILES > 1) {
  if (r1a < L) {
    device OT* o = out + sk_off + size_t(r1a) * size_t(OW) + col;
    for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c1[i]); o[16 + i] = OT(ct_c1[8 + i]); }
  }
  if (r1b < L) {
    device OT* o = out + sk_off + size_t(r1b) * size_t(OW) + col;
    for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c1[4 + i]); o[16 + i] = OT(ct_c1[12 + i]); }
  }
}
if constexpr (M_TILES > 2) {
  if (r2a < L) {
    device OT* o = out + sk_off + size_t(r2a) * size_t(OW) + col;
    for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c2[i]); o[16 + i] = OT(ct_c2[8 + i]); }
  }
  if (r2b < L) {
    device OT* o = out + sk_off + size_t(r2b) * size_t(OW) + col;
    for (int i = 0; i < 4; ++i) { o[i] = OT(ct_c2[4 + i]); o[16 + i] = OT(ct_c2[12 + i]); }
  }
}
