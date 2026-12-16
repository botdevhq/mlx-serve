// Q3 SWAR codebook and split decoder adapted from Morrowmake/fitq (Copyright 2026 Morrowmake, Apache-2.0).
// Bot.dev changed the state to seven bits, repacked the fine stream and retuned the rates. See NOTICE.
// MLX fast.metal_kernel source bundle. The Zig and Python front ends split
// at the section markers. MLX emits the entry points, attributes and buffers.
// RATE = 15, 20, 25, 30 or 35. All strides are elements. K % 128 == 0.
// @section common
#include <metal_stdlib>
using namespace metal;
namespace swar128 {
constant uint K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

template <int Rate> constexpr uint ksc() { return Rate == 15 || Rate == 25 || Rate == 35 ? 6u : 4u; }
template <int Rate> constexpr uint fbits() { return Rate == 15 ? 0u : (Rate >= 30 ? 2u : 1u); }
template <int Rate> constexpr uint twice_center() {
    if constexpr (Rate == 15) return 45u;
    return Rate == 35 ? 60u : (Rate == 30 ? 63u : (Rate == 25 ? 55u : 57u));
}
template <int Rate> constexpr float unit() {
    if constexpr (Rate == 15) return 0.125f;
    return Rate == 35 ? 0.1150f : (Rate == 30 ? 0.1080f : 0.1120f);
}
template <int Rate> inline uint centered(uint q) {
    // Each byte is initially <= 63. No cross-byte carry or borrow.
    return (q * 2u + (128u - twice_center<Rate>()) * 0x01010101u) ^ 0x80808080u;
}

// Only seven history bits survive. The symbols are packed low-bit first,
// but the oldest symbol contributes the high bit(s) of the state.
template <int Rate> inline uint decode_words(uint word, uint before, uint shift,
                                             uint fine_bits, uint t) {
    constexpr uint KSC = ksc<Rate>();
    constexpr uint FBITS = fbits<Rate>();
    constexpr uint DELTA = Rate == 35 ? 5u : (Rate == 30 ? 6u : (Rate == 25 ? 10u : 12u));
    constexpr uint MASK = (1u << KSC) - 1u;
    uint window = word << shift;
    if (shift > 32u - 3u * KSC) window |= before >> (32u - shift);
    const uint u0 = window >> (32u - KSC);
    const uint u1 = (window >> (32u - 2u * KSC)) & MASK;
    // For sextets only bit zero of u2 survives. Align it directly.
    constexpr uint OLDER_MASK = (127u >> KSC) << (2u*KSC);
    const uint older = (window >> (32u - 5u*KSC)) & OLDER_MASK;
    const uint x = older | (u1 << KSC) | u0;
    const uint a = x * K0[t & 3u];
    const uint b = x * K1[t & 3u];
    constexpr uint mask = 0x0F0F0F0Fu;
    const uint c = (a & mask) + ((a >> 4u) & mask) + (b & mask);

    // Four adjacent fine symbols fit in one word. Spread them into bytes.
    if constexpr (FBITS == 0u) return c;
    uint f = fine_bits;
    if constexpr (FBITS == 1u) {
        f = ((f & 15u) * 0x00204081u) & 0x01010101u;
    } else {
        f &= 255u;
        f = (f | (f << 12u)) & 0x000F000Fu;
        f = (f | (f << 6u)) & 0x03030303u;
    }
    return c + DELTA * f;
}

template <int Rate> inline uint decode_words_hot(uint word, uint before, uint shift, uint rshift,
                                                 bool need_before, uint fine_bits, uint k0, uint k1) {
    constexpr uint KSC = ksc<Rate>();
    constexpr uint FBITS = fbits<Rate>();
    constexpr uint DELTA = Rate == 35 ? 5u : (Rate == 30 ? 6u : (Rate == 25 ? 10u : 12u));
    constexpr uint MASK = (1u << KSC) - 1u;
    uint window = word << shift;
    if (need_before) window |= before >> rshift;
    const uint u0 = window >> (32u - KSC);
    const uint u1 = (window >> (32u - 2u * KSC)) & MASK;
    constexpr uint OLDER_MASK = (127u >> KSC) << (2u*KSC);
    const uint older = (window >> (32u - 5u*KSC)) & OLDER_MASK;
    const uint x = older | (u1 << KSC) | u0;
    const uint a = x * k0;
    const uint b = x * k1;
    constexpr uint mask = 0x0F0F0F0Fu;
    const uint c = (a & mask) + ((a >> 4u) & mask) + (b & mask);
    if constexpr (FBITS == 0u) return c;
    uint f = fine_bits;
    if constexpr (FBITS == 1u) {
        f = ((f & 15u) * 0x00204081u) & 0x01010101u;
    } else {
        f &= 255u;
        f = (f | (f << 12u)) & 0x000F000Fu;
        f = (f | (f << 6u)) & 0x03030303u;
    }
    return c + DELTA * f;
}

template <int Rate> inline uint decode(const device uint* coarse,
                                      const device uint* fine, uint t) {
    constexpr uint KSC = ksc<Rate>();
    const uint last = (t + 1u) * KSC - 1u;
    const uint wi = last >> 5;
    const uint shift = 31u - (last & 31u);
    const uint before = shift > 32u - 3u*KSC && wi != 0u ? coarse[wi-1u] : 0u;
    const uint pos = t * (4u * fbits<Rate>());
    return decode_words<Rate>(coarse[wi], before, shift, Rate == 15 ? 0u : fine[pos >> 5] >> (pos & 31u), t);
}
template <typename Y> inline void store_val(device Y* dst, size_t idx, float v) {
    dst[idx] = Y(v);
}
} // namespace swar128
// @section fwht
namespace swar128 {
// Lane i owns the contiguous octet [8*i,8*i+8). Sylvester order.
inline void h256(thread float* v, uint lane) {
    #pragma clang loop unroll(full)
    for (int h = 1; h < 8; h <<= 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) if ((i & h) == 0) {
            const float a = v[i], b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 1; h < 32; h <<= 1) {
        const float sign = (lane & h) ? -1.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i)
            v[i] = fma(sign, v[i], simd_shuffle_xor(v[i], h));
    }
}
} // namespace swar128
// @section swar_t128_rht1024
// Already normalized x[M,D], signs[D]. Use once per token, before routing
// fan-out. A caller with norm_rotate's rot may omit this entire dispatch.
threadgroup float tg[1024];
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const uint col = threadgroup_position_in_grid.x * 1024u;
const size_t base = size_t(threadgroup_position_in_grid.y) * x_shape[1] + col;
float v[8];
#pragma clang loop unroll(full)
for (uint i = 0; i < 8; ++i)
    v[i] = float(x[base + 8u * tid + i]) * signs[col + 8u * tid + i];
swar128::h256(v, lane);
#pragma clang loop unroll(full)
for (uint i = 0; i < 8; ++i) tg[8u * tid + i] = v[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < 256u; i += 128u) {
    const float a = tg[i] + tg[i+256], b = tg[i] - tg[i+256];
    const float c = tg[i+512] + tg[i+768], d = tg[i+512] - tg[i+768];
    y[base+i]     = T((a+c) * (1.0f/32.0f));
    y[base+i+256] = T((b+d) * (1.0f/32.0f));
    y[base+i+512] = T((a-c) * (1.0f/32.0f));
    y[base+i+768] = T((b-d) * (1.0f/32.0f));
}
// @section swar_t128_unpack
// Diagnostic. Same decode call as QMV and QMM. Return the four raw bytes.
const uint t = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
constexpr uint CS = K / 128 * swar128::ksc<RATE>();
constexpr uint FS = K / 32 * swar128::fbits<RATE>();
const uint q = swar128::decode<RATE>(coarse + size_t(r)*CS, fine + size_t(r)*FS, t);
y[size_t(r)*(K/4)+t] = SIGNED_CODES ? swar128::centered<RATE>(q) : q;
// @section swar_t128_group
// One thread per routed pair (at most 192), once per layer. No readback.
// Each BM-th hit owns a row [expert, live, pair indices...]. Followers
// have live=0. Keep masked pairs as singletons so output is fully defined.
const uint p = thread_position_in_grid.x;
const uint count = uint(ids_shape[0]);
if (p >= count) return;
const int e = ids[p];
device uint* group = groups + p*(BM+2u);
group[0] = uint(e);
uint rank = 0;
if (e >= 0) {
    for (uint i = 0; i < p; ++i) rank += uint(ids[i] == e);
    if (rank % BM != 0u) {
        group[1] = 0;
        return;
    }
}
group[2] = p;
uint live = 1;
if (e >= 0) {
    for (uint i = p+1; i < count && live < BM; ++i)
        if (ids[i] == e) group[2+live++] = i;
}
group[1] = live;
// @section qmv
// swar_t128_qmv_2b, swar_t128_qmv_2p5b, swar_t128_qmv_3b, swar_t128_qmv_3p5b.
constexpr uint BM = 1;
const uint pair[1] = {threadgroup_position_in_grid.y};
const uint expert = uint(ids[pair[0]]);
constexpr uint live = 1;
// @section qmv_batch
// swar_t128_qmv_batch: the same plan feeds w1/w3 (or gu) and down.
const auto group = groups + threadgroup_position_in_grid.y*(BM+2u);
const uint live = group[1];
if (!live) return;
const uint expert = group[0];
const auto pair = group + 2;
// @section qmv_core
// One SIMD group per output row. FAN=6 on unexpanded GU, 1 otherwise.
const uint lane = thread_index_in_simdgroup;
const uint n = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (n >= N) return;
if (expert >= uint(NCOLD)) {
    if (lane == 0)
        for (uint j = 0; j < live; ++j) y[size_t(pair[j])*N+n] = T(0);
    return;
}
constexpr uint CB = swar128::ksc<RATE>();
constexpr uint FB = swar128::fbits<RATE>();
const size_t row = size_t(expert)*N + n;
const device uint* cr = coarse + row*(K/128*CB);
const device uint* fr = fine + row*(K/32*FB);
const device vec<T,4>* xr = (const device vec<T,4>*)x;
// The word and bit positions within each 128-weight group are invariant.
// Each lane loads only its ending word. Shuffle the preceding word from
// its last owner, retaining lane 31's word for the next group's prefix.
const uint last = (lane+1u)*CB-1u;
const uint wi = last >> 5;
const uint shift = 31u - (last & 31u);
const uint from = wi ? (wi*32u)/CB-1u : 31u;
const uint fp = lane*4u*FB;
const device vec<T,4>* first_x = xr + size_t(pair[0]/FAN)*(K/4);
uint carry = 0;
float acc[BM] = {};
#pragma clang loop unroll_count(2)
for (uint g = 0; g < K/128; ++g) {
    const uint word = cr[g*CB+wi];
    const uint neighbor = simd_shuffle(word, ushort(from));
    const uint before = wi ? neighbor : carry;
    carry = neighbor;
    const uint f = FB == 0u ? 0u : fr[g*4u*FB+(fp >> 5)] >> (fp & 31u);
    const uint q = swar128::decode_words<RATE>(word, before, shift, f, lane);
    const float4 z = float4(as_type<uchar4>(q)) - float(swar128::twice_center<RATE>()) * 0.5f;
    acc[0] += dot(z, float4(first_x[g*32u+lane]));
    // Singleton experts are common even at M=32. Skip all extra operands.
    if (live > 1u) {
        #pragma clang loop unroll(full)
        for (uint j = 1; j < BM; ++j) if (j < live) {
            const size_t t = size_t(pair[j]/FAN)*(K/4) + g*32u + lane;
            acc[j] += dot(z, float4(xr[t]));
        }
    }
}
const float scale = float(srow[row])*swar128::unit<RATE>();
#pragma clang loop unroll(full)
for (uint j = 0; j < BM; ++j) if (j < live) {
    const float total = simd_sum(acc[j]);
    if (lane == 0) y[size_t(pair[j])*N+n] = T(total * scale);
}
// @section swiglu_rht256_fused
// gu[P,2*I] is [w1;w3]. Weights are applied exactly once, before down.
// I=2304 gives nine independently normalized simdgroups per pair.
const uint lane = thread_index_in_simdgroup;
const uint p = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x*256u + lane*8u;
const uint width = uint(gu_shape[1])/2u;
const size_t off = size_t(p)*2u*width + col;
float v[8];
#pragma clang loop unroll(full)
for (uint j = 0; j < 8; ++j) {
    const float g = metal::min(float(gu[off+j]), 10.0f);
    const float u = metal::clamp(float(gu[off+j+width]), -10.0f, 10.0f);
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    v[j] = g * (g < 0.0f ? s : 1.0f-s) * u * wts[p] * signs[col+j];
}
swar128::h256(v, lane);
#pragma clang loop unroll(full)
for (uint j = 0; j < 8; ++j)
    y[size_t(p)*width+col+j] = T(v[j] * (1.0f/16.0f));
// @section swar_t128_quant
// Natural K order: each word in bT is four CONSECUTIVE K positions.
// The affine qmm_int8_quant.metal permutation must not be applied here.
const uint row = threadgroup_position_in_grid.y;
const uint g = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint width = uint(x_shape[1]);
const size_t off = size_t(row)*width + g*128u + lane*4u;
float4 v = float4(0.0f);
if (row < uint(x_shape[0])) v = float4(*(const device vec<T,4>*)(x+off));
const float4 a = abs(v);
const float scale = max(simd_max(max(max(a.x,a.y),max(a.z,a.w))) / 127.0f, 1.0e-20f);
*(device char4*)(xq+off) = char4(clamp(rint(v / scale), float4(-127.0f), float4(127.0f)));
if (lane == 0) ascale[size_t(row)*(width/128u)+g] = scale;
// @section transforms
namespace swar128 {
// Each lane owns eight adjacent values. Keep the activation dtype boundary
// of rotate -> quant, including BF16 rounding before the maximum.
template<typename T, typename SrcPtr, typename SignPtr>
inline void h1024(SrcPtr src, SignPtr sign, uint tid,
                  threadgroup float* tmp, thread float* v) {
    #pragma unroll
    for (uint j=0; j<8; ++j) v[j] = float(src[8*tid+j])*sign[8*tid+j];
    h256(v, tid & 31u);
    #pragma unroll
    for (uint j=0; j<8; ++j) tmp[8*tid+j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint quad = tid >> 5;
    #pragma unroll
    for (uint j=0; j<8; ++j) {
        const uint i = 8*(tid & 31u)+j;
        const float a = tmp[i] + ((quad & 1u) ? -tmp[i+256] : tmp[i+256]);
        const float b = tmp[i+512] + ((quad & 1u) ? -tmp[i+768] : tmp[i+768]);
        v[j] = float(T((a + ((quad & 2u) ? -b : b))*(1.0f/32)));
    }
}
inline void quant8(thread const float* v, device int8_t* dst, device float* scale, uint tid) {
    float peak = 0;
    #pragma unroll
    for (uint j=0; j<8; ++j) peak = max(peak, abs(v[j]));
    // Each half SIMD group covers exactly one contiguous K=128 group.
    #pragma unroll
    for (uint d=1; d<16; d*=2) peak = max(peak, simd_shuffle_xor(peak,d));
    const float s = max(peak/127.0f, 1.e-20f);
    if ((tid & 15u)==0) scale[tid/16] = s;
    #pragma unroll
    for (uint j=0; j<8; ++j) dst[8*tid+j] = int8_t(clamp(rint(v[j]/s),-127.0f,127.0f));
}
inline float swiglu(float gate, float up, float wt) {
    const float g = metal::min(gate,10.0f);
    const float u = metal::clamp(up,-10.0f,10.0f);
    const float s = 1.0f/(1.0f+metal::precise::exp(metal::abs(g)));
    return g*(g<0.0f ? s : 1.0f-s)*u*wt;
}
} // namespace swar128
// @section swar_rht1024_quant_a8
// Wide: gather original token by sorted pair, no expanded float activation.
threadgroup float tmp[1024];
const uint p = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x*1024;
const uint tid = thread_position_in_threadgroup.x;
const uint k = uint(x_shape[1]);
float v[8] = {};
if (p < uint(rows_shape[0]))
    swar128::h1024<T>(x+size_t(rows[p])*k+col,signs+col,tid,tmp,v);
const size_t off = size_t(p)*k+col;
swar128::quant8(v,xq+off,ascale+off/128,tid);
// @section swar_rht256_quant_a8
const uint p = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x*256;
const uint lane = thread_index_in_simdgroup;
const uint k = uint(gu_shape[1])/2;
const size_t off = size_t(p)*k+col;
float v[8] = {};
if (p < uint(gu_shape[0])) {
    #pragma unroll
    for (uint j=0; j<8; ++j) {
        const uint i=col+8*lane+j;
        const size_t r=size_t(p)*2*k+i;
        v[j]=swar128::swiglu(float(gu[r]),float(gu[r+k]),wts[p])*signs[i];
    }
    swar128::h256(v,lane);
    #pragma unroll
    for (uint j=0; j<8; ++j) v[j]=float(T(v[j]*(1.0f/16)));
}
swar128::quant8(v,xq+off,ascale+off/128,lane);
// @section route_header
namespace swar128 {
// A leader lists up to BM consumers, followers still need their own rank
// for the transform. Negative slots always use the native dot directly.
template<typename MapPtr>
inline int map_slot(MapPtr map, uint map_len, uint gid) {
    return (gid < map_len) ? map[gid] : (-2147483647 - 1);
}
template<int BM, typename MapPtr, typename IdxPtr>
inline void route(MapPtr map, uint map_len, IdxPtr idx, uint count,
                  uint p, device uint* g) {
    const int e=map_slot(map, map_len, idx[p]);
    g[0]=uint(e);
    uint first=0, rank=0, hits=0;
    const bool valid = (e != (-2147483647 - 1));
    if (valid) {
        for (uint i=0; i<count; ++i) {
            const int other=map_slot(map, map_len, idx[i]);
            if (e>=0) first+=uint(other<e);
            if (other==e) {
                rank+=uint(i<p);
                ++hits;
            }
        }
    }
    const uint begin=rank-rank%BM;
    g[1]=valid ? min(uint(BM),hits-begin) : 1u;
    g[2]=first+rank;
    g[3]=valid ? (rank%BM) : 0u;
    if (!valid) {
        g[4]=p;
    } else if (g[3]==0) {
        uint live=0;
        for (uint i=p; i<count && live<g[1]; ++i)
            if (map_slot(map, map_len, idx[i])==e) g[4+live++]=i;
    }
}
} // namespace swar128
// @section decode_prepare
// The first grid column writes the route plan. Other columns are
// independent, including when a token has no cold picks.
const uint p=threadgroup_position_in_grid.y;
const uint block=threadgroup_position_in_grid.x;
const uint tid=thread_position_in_threadgroup.x;
const uint count=uint(idx_shape[0]);
const uint map_len=uint(bank_shape[0]);
if (block==0) {
    const uint pick=p*6+tid;
    if (tid<6 && pick<count)
        swar128::route<BM>(bank,map_len,idx,count,pick,groups+pick*(BM+4));
    return;
}
const uint col=(block-1)*1024;
constexpr uint K=5120;
threadgroup float tmp[1024];
float v[8]={};
// @section decode_pad
if (p>=count/6) {
    bool cold=false;
    for (uint i=tid&31u; i<count; i+=32) cold |= swar128::map_slot(bank, map_len, idx[i])>=0;
    if (!simd_any(cold)) return;
    const size_t dst=size_t(count+p-count/6)*K+col;
    swar128::quant8(v,xq+dst,ascale+dst/128,tid);
    return;
}
// @section decode_rotate
bool cold=false;
#pragma unroll
for (uint i=0; i<6; ++i) cold |= swar128::map_slot(bank, map_len, idx[p*6+i])>=0;
if (!cold) return;
const size_t off=size_t(p)*K+col;
swar128::h1024<T>(x+off,signs+col,tid,tmp,v);
// @section decode_rotate_a8
// One butterfly per token. Quantize once per token, then store to sorted A8
// destinations while retaining original pair addresses for all projections.
bool need_mv=false;
bool q_ready=false;
uint2 q_packed=uint2(0);
float q_scale=0.0f;
for (uint j=0; j<6; ++j) {
    const uint pick=p*6+j;
    const int e=swar128::map_slot(bank, map_len, idx[pick]);
    if (e<0) continue;
    uint before=0,hits=0,rank=0;
    for (uint i=tid&31u; i<count; i+=32) {
        const int other=swar128::map_slot(bank, map_len, idx[i]);
        before+=uint(other<e || (other==e && i<pick));
        hits+=uint(other==e);
        rank+=uint(other==e && i<pick);
    }
    const uint pos=simd_sum(before);
    // The analytic fixture can repeat a pick within one token.
    const uint prior=simd_sum(rank);
    const uint live=min(uint(BM),simd_sum(hits)-(prior-prior%BM));
    const size_t dst=size_t(pos)*K+col;
    if (live>=CUT) {
        if (!q_ready) {
            float peak=0.0f;
            #pragma unroll
            for (uint qi=0; qi<8; ++qi) peak=max(peak,abs(v[qi]));
            #pragma unroll
            for (uint d=1; d<16; d*=2) peak=max(peak,simd_shuffle_xor(peak,d));
            q_scale=max(peak/127.0f,1.e-20f);
            char4 qlo=char4(
                int8_t(clamp(rint(v[0]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[1]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[2]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[3]/q_scale),-127.0f,127.0f)));
            char4 qhi=char4(
                int8_t(clamp(rint(v[4]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[5]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[6]/q_scale),-127.0f,127.0f)),
                int8_t(clamp(rint(v[7]/q_scale),-127.0f,127.0f)));
            q_packed=uint2(as_type<uint>(qlo),as_type<uint>(qhi));
            q_ready=true;
        }
        *(device uint2*)(xq+dst+8*tid)=q_packed;
        if ((tid&15u)==0) ascale[dst/128+tid/16]=q_scale;
    } else {
        need_mv=true;
        // A neighboring 32-row slice can overlap a QMV row.
        *(device uint2*)(xq+dst+8*tid)=uint2(0);
        if ((tid&15u)==0) ascale[dst/128+tid/16]=0;
    }
}
if (!need_mv) return;
// @section decode_save
#pragma unroll
for (uint j=0; j<8; ++j) xr[off+tid*8+j]=T(v[j]);
// @section decode_project
const uint p=threadgroup_position_in_grid.y - uint(POFF);
const auto group=groups+p*(BM+4);
const uint expert=group[0];
const uint live=group[1];
const auto pair=group+4;
const uint lane=thread_index_in_simdgroup;
const uint n=threadgroup_position_in_grid.x*4+simdgroup_index_in_threadgroup;
if (int(expert)<0) {
    if (group[3]) return;
    if constexpr (HOT) {
        const uint slot=~expert;
        if (slot>=uint(NHOT)) {
            if (!lane) {
                for (uint j=0; j<live; ++j) swar128::store_val(y,size_t(pair[j])*N+n,0.0f);
            }
            return;
        }
        if (SOLO || live==1u) {
            const uint pj=pair[0];
            if constexpr (GU) {
                float a[2];
                dec_fp4_up_routed<K,N,T>(hw,(const device uint8_t*)hs,size_t(slot)*2*N+n,src+size_t(pj/6u)*K,lane,a);
                if (!lane) swar128::store_val(y,size_t(pj)*N+n,float(dec_up_act<T>(a[0],a[1],10.0f,wts[pj])));
            } else {
                const float a=simd_sum(dec_fp4_down_routed<K,T>(hw,(const device uint8_t*)hs,size_t(slot)*N+n,src+size_t(pj)*K,lane,32));
                if (!lane) swar128::store_val(y,size_t(pj)*N+n,float(T(a)));
            }
            return;
        }
        if constexpr (!SOLO) {
        if constexpr (GU) {
            constexpr uint KW=K/8, KG=K/32, UPL=K/1024;
            const size_t r0=size_t(slot)*2*N+n;
            const device uint4* w0=(const device uint4*)(hw+r0*KW)+lane;
            const device uint4* w1=(const device uint4*)(hw+(r0+N)*KW)+lane;
            const device uint8_t* s0=(const device uint8_t*)hs+r0*KG+lane;
            const device uint8_t* s1=(const device uint8_t*)hs+(r0+N)*KG+lane;
            for (uint b0=0; b0<live; b0+=4u) {
                const uint cnt=min(4u,live-b0);
                const device uint4* xp[4];
                #pragma unroll
                for (uint j=0; j<4u; ++j) {
                    const uint pj=pair[b0+(j<cnt ? j : 0u)];
                    xp[j]=(const device uint4*)(src+size_t(pj/6u)*K);
                }
                float a0[4]={}, a1[4]={};
                #pragma unroll
                for (uint k=0; k<UPL; ++k) {
                    const uint4 q0=w0[32u*k], q1=w1[32u*k];
                    const float f0=dec_fp4_scale(uint(s0[32u*k])), f1=dec_fp4_scale(uint(s1[32u*k]));
                    const uint ubase=(32u*k+lane)*4u;
                    float d0[4]={}, d1[4]={};
                    #pragma unroll
                    for (int c=0; c<4; ++c) {
                        const uint qw0=(c==0 ? q0.x : c==1 ? q0.y : c==2 ? q0.z : q0.w);
                        const uint qw1=(c==0 ? q1.x : c==1 ? q1.y : c==2 ? q1.z : q1.w);
                        float2 wv0[4], wv1[4];
                        #pragma unroll
                        for (int q=0; q<4; ++q) {
                            wv0[q]=dec_fp4_pair((qw0>>(8*q))&0xFFu);
                            wv1[q]=dec_fp4_pair((qw1>>(8*q))&0xFFu);
                        }
                        #pragma unroll
                        for (uint j=0; j<4u; ++j) if (j<cnt) {
                            const uint4 xq=xp[j][ubase+uint(c)];
                            const float xf[8]={dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
                            #pragma unroll
                            for (int q=0; q<4; ++q) {
                                d0[j]=fma(xf[2*q],wv0[q].x,d0[j]);
                                d0[j]=fma(xf[2*q+1],wv0[q].y,d0[j]);
                                d1[j]=fma(xf[2*q],wv1[q].x,d1[j]);
                                d1[j]=fma(xf[2*q+1],wv1[q].y,d1[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint j=0; j<4u; ++j) if (j<cnt) {
                        a0[j]=fma(f0,d0[j],a0[j]);
                        a1[j]=fma(f1,d1[j],a1[j]);
                    }
                }
                #pragma unroll
                for (uint j=0; j<4u; ++j) if (j<cnt) {
                    const float s_0=simd_sum(a0[j]), s_1=simd_sum(a1[j]);
                    const uint pj=pair[b0+j];
                    if (!lane) swar128::store_val(y,size_t(pj)*N+n,float(dec_up_act<T>(s_0,s_1,10.0f,wts[pj])));
                }
            }
        } else {
            constexpr uint NU=K/32;
            const size_t r0=size_t(slot)*N+n;
            const device uint4* wp=(const device uint4*)(hw+r0*(K/8));
            const device uint8_t* sp=(const device uint8_t*)hs+r0*(K/32);
            for (uint b0=0; b0<live; b0+=4u) {
                const uint cnt=min(4u,live-b0);
                const device uint4* xp[4];
                #pragma unroll
                for (uint j=0; j<4u; ++j) {
                    const uint pj=pair[b0+(j<cnt ? j : 0u)];
                    xp[j]=(const device uint4*)(src+size_t(pj)*K);
                }
                float acc_h[4]={};
                for (uint u=lane; u<NU; u+=32u) {
                    const uint4 q=wp[u];
                    const float sc=dec_fp4_scale(uint(sp[u]));
                    float d[4]={};
                    #pragma unroll
                    for (int c=0; c<4; ++c) {
                        const uint qw=(c==0 ? q.x : c==1 ? q.y : c==2 ? q.z : q.w);
                        float2 wv[4];
                        #pragma unroll
                        for (int qk=0; qk<4; ++qk) wv[qk]=dec_fp4_pair((qw>>(8*qk))&0xFFu);
                        #pragma unroll
                        for (uint j=0; j<4u; ++j) if (j<cnt) {
                            const uint4 xq=xp[j][u*4u+uint(c)];
                            const float xf[8]={dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
                            #pragma unroll
                            for (int qk=0; qk<4; ++qk) {
                                d[j]=fma(xf[2*qk],wv[qk].x,d[j]);
                                d[j]=fma(xf[2*qk+1],wv[qk].y,d[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint j=0; j<4u; ++j) if (j<cnt) acc_h[j]=fma(sc,d[j],acc_h[j]);
                }
                #pragma unroll
                for (uint j=0; j<4u; ++j) if (j<cnt) {
                    const float s_h=simd_sum(acc_h[j]);
                    if (!lane) swar128::store_val(y,size_t(pair[b0+j])*N+n,float(T(s_h)));
                }
            }
        }
        }
    } else {
        if (!lane) {
            for (uint j=0; j<live; ++j) swar128::store_val(y,size_t(pair[j])*N+n,0.0f);
        }
    }
    return;
}
if (group[3]) return;
// @section decode_mv
// One SIMD group owns a gate/up pair. Direct L1 broadcast loads with hoisted
// row activation pointers (eliminating per-block division by FAN) and hoisted constants.
constexpr uint CB=swar128::ksc<RATE>(), FB=swar128::fbits<RATE>();
constexpr uint CS=K/128*CB, FS=K/32*FB;
const size_t row=size_t(expert)*(GU ? 2*N : N)+n;
const uint last=(lane+1)*CB-1, wi=last>>5, shift=31-(last&31), rshift=32u-shift;
const bool need_before=(shift > 32u - 3u*CB);
const uint k0_l=swar128::K0[lane&3u], k1_l=swar128::K1[lane&3u];
const uint fp=lane*4*FB;
const uint fword=fp>>5, fshift=fp&31u;
const device vec<T,4>* xv=(const device vec<T,4>*)x;
const device vec<T,4>* xp_mv[WIDTH];
#pragma unroll
for (uint j=0; j<WIDTH; ++j) {
    const uint pj=(j<live) ? pair[j] : pair[0];
    xp_mv[j]=xv + size_t(pj/FAN)*(K/4) + lane;
}
const device uint* cr0=coarse+row*CS;
const device uint* fr0=fine+row*FS;
const device uint* cr1=GU ? (coarse+(row+N)*CS) : cr0;
const device uint* fr1=GU ? (fine+(row+N)*FS) : fr0;
constexpr float HALF_C=float(swar128::twice_center<RATE>())*0.5f;
float a[WIDTH]={}, b[WIDTH]={};
{
    const uint b0=(need_before && wi!=0u) ? cr0[wi-1u] : 0u;
    const uint q0=swar128::decode_words_hot<RATE>(cr0[wi],b0,shift,rshift,need_before,FB ? (fr0[fword]>>fshift) : 0u,k0_l,k1_l);
    const float4 z0=float4(as_type<uchar4>(q0))-HALF_C;
    float4 z1=float4(0.0f);
    if constexpr (GU) {
        const uint b1=(need_before && wi!=0u) ? cr1[wi-1u] : 0u;
        const uint q1=swar128::decode_words_hot<RATE>(cr1[wi],b1,shift,rshift,need_before,FB ? (fr1[fword]>>fshift) : 0u,k0_l,k1_l);
        z1=float4(as_type<uchar4>(q1))-HALF_C;
    }
    #pragma unroll
    for (uint j=0; j<WIDTH; ++j) if (WIDTH==1 || j<live) {
        const float4 r=float4(xp_mv[j][0]);
        a[j]+=dot(z0,r);
        if constexpr (GU) b[j]+=dot(z1,r);
    }
}
#pragma clang loop unroll_count(2)
for (uint g=1; g<K/128; ++g) {
    const uint cidx=g*CB+wi;
    const uint fidx=g*4u*FB+fword;
    const uint b0=need_before ? cr0[cidx-1u] : 0u;
    const uint q0=swar128::decode_words_hot<RATE>(cr0[cidx],b0,shift,rshift,need_before,FB ? (fr0[fidx]>>fshift) : 0u,k0_l,k1_l);
    const float4 z0=float4(as_type<uchar4>(q0))-HALF_C;
    float4 z1=float4(0.0f);
    if constexpr (GU) {
        const uint b1=need_before ? cr1[cidx-1u] : 0u;
        const uint q1=swar128::decode_words_hot<RATE>(cr1[cidx],b1,shift,rshift,need_before,FB ? (fr1[fidx]>>fshift) : 0u,k0_l,k1_l);
        z1=float4(as_type<uchar4>(q1))-HALF_C;
    }
    const uint xoff=g*32u;
    #pragma unroll
    for (uint j=0; j<WIDTH; ++j) if (WIDTH==1 || j<live) {
        const float4 r=float4(xp_mv[j][xoff]);
        a[j]+=dot(z0,r);
        if constexpr (GU) b[j]+=dot(z1,r);
    }
}
// @section decode_epilogue
#pragma unroll
for (uint j=0; j<WIDTH; ++j) if (j<live) {
    const T gate=T(simd_sum(a[j])*(float(srow[row])*swar128::unit<RATE>()));
    if constexpr (GU) {
        const T up=T(simd_sum(b[j])*(float(srow[row+N])*swar128::unit<RATE>()));
        if (!lane) swar128::store_val(y,size_t(pair[j])*N+n,swar128::swiglu(float(gate),float(up),wts[pair[j]]));
    } else if (!lane) swar128::store_val(y,size_t(pair[j])*N+n,float(gate));
}
// @section short_down
// Six independent SIMD groups feed a single ordered FP32 sum. No [P,D]
// down buffer. Use at M=1..2 where cross-token reuse is limited.
const uint n=threadgroup_position_in_grid.x;
const uint sg=simdgroup_index_in_threadgroup;
const uint p=threadgroup_position_in_grid.y*6+sg;
const uint expert=groups[p*(BM+4)];
const uint lane=thread_index_in_simdgroup;
threadgroup float part[6];
float value=0;
if (int(expert)<0) {
    if constexpr (HOT) {
        const uint slot=~expert;
        if (slot<uint(NHOT))
            value=float(T(simd_sum(dec_fp4_down_routed<K,T>(hw,(const device uint8_t*)hs,
                size_t(slot)*N+n,x+size_t(p)*K,lane,32))));
    }
} else {
    constexpr uint live=1;
    const uint pair[1]={p};
// @section short_sum
    value=float(T(simd_sum(a[0])*(float(srow[row])*swar128::unit<RATE>())));
}
if (!lane) part[sg]=value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg && !lane) {
    float s=0;
    #pragma unroll
    for (uint j=0; j<6; ++j) s+=part[j];
    y[size_t(threadgroup_position_in_grid.y)*N+n]=s;
}
// @section decode_act
const uint p=threadgroup_position_in_grid.y;
const uint lane=thread_index_in_simdgroup;
const uint col=threadgroup_position_in_grid.x*256;
constexpr uint K=2304;
const size_t base=size_t(p)*K+col+lane*8;
float v[8]={};
uint pos=p;
if (p<uint(groups_shape[0])) {
    const auto g=groups+p*(BM+4);
    if (int(g[0])<0) {
        #pragma unroll
        for (uint j=0; j<8; ++j) y[base+j]=T(gu[base+j]);
        return;
    }
    pos=g[2];
    #pragma unroll
    for (uint j=0; j<8; ++j) {
        const float val=(CUT && g[1]>=CUT) ?
            swar128::swiglu(gu[base+j],gu[base+j+size_t(groups_shape[0])*K],wts[p]) : gu[base+j];
        v[j]=val*signs[col+lane*8+j];
    }
    swar128::h256(v,lane);
    #pragma unroll
    for (uint j=0; j<8; ++j) v[j]=float(T(v[j]*(1.0f/16)));
    if (!CUT || g[1]<CUT) {
        #pragma unroll
        for (uint j=0; j<8; ++j) y[base+j]=T(v[j]);
        if (!CUT) return;
        #pragma unroll
        for (uint j=0; j<8; ++j) v[j]=0;
    }
}
// @section decode_quant
if (p>=uint(groups_shape[0])) {
    bool cold=false;
    for (uint i=lane; i<uint(groups_shape[0]); i+=32)
        cold |= int(groups[i*(BM+4)])>=0;
    if (!simd_any(cold)) return;
}
const size_t off=size_t(pos)*K+col;
swar128::quant8(v,xq+off,ascale+off/128,lane);
// @section decode_sum
const uint n=thread_position_in_grid.x;
const size_t base=size_t(thread_position_in_grid.y)*5120;
float s=0;
#pragma unroll
for (uint j=0; j<6; ++j) s+=float(dn[base*6+j*5120+n]);
y[base+n]=s;
// @section mpp
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// @section qmm
// swar_t128_qmm_int8_2b, swar_t128_qmm_int8_2p5b, swar_t128_qmm_int8_3b, swar_t128_qmm_int8_3p5b.
// tiles[tile,3] = {local expert, first sorted pair, live rows <= 32}.
// The last slice is backed by >=31 extra zero activation rows. A slice
// may overlap the next expert's inputs. Stores only cover its live rows.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint ti = threadgroup_position_in_grid.y*3u;
const uint expert = tiles[ti];
const int ms = int(tiles[ti+1]);
const int tile_live = int(tiles[ti+2]);
constexpr int cols=N;
// @section qmm_core
const int ns = int(threadgroup_position_in_grid.x)*128 + 32*int(sg);
if (ns >= cols || expert >= uint(NCOLD)) return;
constexpr int Kg = K/128;
constexpr int CS = Kg * swar128::ksc<RATE>();
constexpr int FS = K/32 * swar128::fbits<RATE>();
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(K, xq_shape[0]));
auto bT = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
thread uint32_t* bw = (thread uint32_t*)&bT;
auto tA0 = A.template slice<128, 32>(0, ms);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA0)>, metal::remove_addrspace_t<decltype(bT)>, int32_t>();
const int fm = int(((lane >> 4) & 1)*4 + ((lane >> 1) & 3));
const uint kq = (lane & 1u) + 2u*((lane >> 3) & 1u);
const int nb = ns + int(kq)*4;
const size_t first = size_t(expert)*cols;
float acc[32];
#pragma clang loop unroll(full)
for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
for (int g = 0; g < Kg; ++g) {
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
        const size_t r = first + min(ns + fm + 8*c, cols-1);
        const device uint* cr = coarse + r*CS;
        const device uint* fr = fine + r*FS;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            const uint t = uint(g)*32u + j*4u + kq;
            bw[c + 4*j] = swar128::centered<RATE>(swar128::decode<RATE>(cr, fr, t));
        }
    }
    auto tA = A.template slice<128, 32>(g*128, ms);
    op.run(tA, bT, cT);
    float av[4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) av[j] = ascale[size_t(ms+fm+8*j)*Kg+g];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
        const int mh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
        acc[i] = fma(av[mh], float(cT[i]), acc[i]);
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < 32; i += 4) {
    const int nn = nb + 16*((i >> 3) & 1);
    const int mr = fm + 8*((i >> 2) & 1) + 16*((i >> 4) & 1);
    if (mr < tile_live) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) if (nn+c < cols) {
            const float s = float(srow[first+nn+c]) * (0.5f*swar128::unit<RATE>());
// @section qmm_store
            y[size_t(ms+mr)*N+nn+c] = T(acc[i+c]*s);
        }
    }
}
// @section qmm_wide_core
// Wide prefill NAX matmul with 2x M-tile decoded-weight reuse for live in (32..64].
const int ns = int(threadgroup_position_in_grid.x)*128 + 32*int(sg);
if (ns >= cols || expert >= uint(NCOLD)) return;
constexpr int Kg = K/128;
constexpr int CS = Kg * swar128::ksc<RATE>();
constexpr int FS = K/32 * swar128::fbits<RATE>();
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(K, xq_shape[0]));
auto bT = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
thread uint32_t* bw = (thread uint32_t*)&bT;
auto tA0 = A.template slice<128, 32>(0, ms);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(tA0)>, metal::remove_addrspace_t<decltype(bT)>, int32_t>();
const int fm = int(((lane >> 4) & 1)*4 + ((lane >> 1) & 3));
const uint kq = (lane & 1u) + 2u*((lane >> 3) & 1u);
const int nb = ns + int(kq)*4;
const size_t first = size_t(expert)*cols;
if (tile_live > 32) {
    float acc[32], acc2[32];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) { acc[i] = 0.0f; acc2[i] = 0.0f; }
    for (int g = 0; g < Kg; ++g) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const size_t r = first + min(ns + fm + 8*c, cols-1);
            const device uint* cr = coarse + r*CS;
            const device uint* fr = fine + r*FS;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                const uint t = uint(g)*32u + j*4u + kq;
                bw[c + 4*j] = swar128::centered<RATE>(swar128::decode<RATE>(cr, fr, t));
            }
        }
        auto tA_a = A.template slice<128, 32>(g*128, ms);
        op.run(tA_a, bT, cT);
        float av[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) av[j] = ascale[size_t(ms+fm+8*j)*Kg+g];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; ++i) {
            const int mh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
            acc[i] = fma(av[mh], float(cT[i]), acc[i]);
        }
        auto tA_b = A.template slice<128, 32>(g*128, ms + 32);
        op.run(tA_b, bT, cT);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) av[j] = ascale[size_t(ms+32+fm+8*j)*Kg+g];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; ++i) {
            const int mh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
            acc2[i] = fma(av[mh], float(cT[i]), acc2[i]);
        }
    }
    const int live2 = tile_live - 32;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; i += 4) {
        const int nn = nb + 16*((i >> 3) & 1);
        const int mr = fm + 8*((i >> 2) & 1) + 16*((i >> 4) & 1);
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) if (nn+c < cols) {
            const float s = float(srow[first+nn+c]) * (0.5f*swar128::unit<RATE>());
            y[size_t(ms+mr)*N+nn+c] = T(acc[i+c]*s);
            if (mr < live2) y[size_t(ms+32+mr)*N+nn+c] = T(acc2[i+c]*s);
        }
    }
} else {
    float acc[32];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
    for (int g = 0; g < Kg; ++g) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const size_t r = first + min(ns + fm + 8*c, cols-1);
            const device uint* cr = coarse + r*CS;
            const device uint* fr = fine + r*FS;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                const uint t = uint(g)*32u + j*4u + kq;
                bw[c + 4*j] = swar128::centered<RATE>(swar128::decode<RATE>(cr, fr, t));
            }
        }
        auto tA = A.template slice<128, 32>(g*128, ms);
        op.run(tA, bT, cT);
        float av[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) av[j] = ascale[size_t(ms+fm+8*j)*Kg+g];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; ++i) {
            const int mh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
            acc[i] = fma(av[mh], float(cT[i]), acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; i += 4) {
        const int nn = nb + 16*((i >> 3) & 1);
        const int mr = fm + 8*((i >> 2) & 1) + 16*((i >> 4) & 1);
        if (mr < tile_live) {
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) if (nn+c < cols) {
                const float s = float(srow[first+nn+c]) * (0.5f*swar128::unit<RATE>());
                y[size_t(ms+mr)*N+nn+c] = T(acc[i+c]*s);
            }
        }
    }
}
// @section wide_reduce
// Fused inverse gather + ordered 6-slot FP32 sum for wide prefill.
// Eliminates [6*R, D] BF16 take copy and [6*R, D] FP32 widening buffer.
const uint col = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
const size_t base = size_t(row_i) * 6u;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j) {
    s += float(joined[size_t(inv[base + j]) * 5120u + col]);
}
y[size_t(row_i) * 5120u + col] = s;
// @section decode_mm
if (live>=CUT) {
    constexpr int cols=GU ? 2*N : N;
    if (threadgroup_position_in_grid.x>=uint(cols/128)) return;
    const uint sg=simdgroup_index_in_threadgroup;
    for (int tile_off = 0; tile_off < int(live); tile_off += 32) {
        const int ms = int(group[2]) + tile_off;
        const int tile_live = min(32, int(live) - tile_off);
// @section decode_store
            const size_t addr=size_t(pair[tile_off + mr])*N+uint(nn+c)%N;
            const size_t plane=uint(nn+c)>=N ? size_t(groups_shape[0])*N : 0;
            swar128::store_val(y,plane+addr,float(T(acc[i+c]*s)));
        }
    }
}
    }
    return;
}
// @section ffn_shared_proj
// Rows y < POFF run the MXFP8 shared expert in parallel 4-row chunks FIRST in
// the launch grid so smaller routed tiles pack around the heavier shared work.
if (threadgroup_position_in_grid.y < uint(POFF)) {
    const uint lane = thread_index_in_simdgroup;
    const uint n = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    if (n >= uint(N)) return;
    const uint r0 = threadgroup_position_in_grid.y * 4u;
    if constexpr (GU) {
        constexpr uint KWS = K / 4, KGS = K / 32, UPL = K / 1024;
        const size_t wo0 = size_t(n) * KWS + lane * 8u;
        const size_t wo1 = size_t(n + N) * KWS + lane * 8u;
        const size_t so0 = size_t(n) * KGS + lane;
        const size_t so1 = size_t(n + N) * KGS + lane;
        const uint n_rows = uint(src_shape[0]);
        if (r0 >= n_rows) return;
        if constexpr (SOLO) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const device uint4* xp0 = (const device uint4*)src;
            #pragma unroll
            for (uint k = 0; k < UPL; ++k) {
                uint q0[8], q1[8];
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    q0[j] = sw[wo0 + k * 256u + j];
                    q1[j] = sw[wo1 + k * 256u + j];
                }
                const uint e0 = uint(((const device uint8_t*)ss)[so0 + 32u * k]);
                const uint e1 = uint(((const device uint8_t*)ss)[so1 + 32u * k]);
                const float f0 = as_type<float>(e0 == 0u ? 0x400000u : (e0 << 23)) * 256.0f;
                const float f1 = as_type<float>(e1 == 0u ? 0x400000u : (e1 << 23)) * 256.0f;
                float dq0 = 0.0f, dq1 = 0.0f;
                #pragma unroll
                for (uint c = 0; c < 4u; ++c) {
                    const float4 w0a = dec_up_e4m3x4(q0[2u*c]), w0b = dec_up_e4m3x4(q0[2u*c + 1u]);
                    const float4 w1a = dec_up_e4m3x4(q1[2u*c]), w1b = dec_up_e4m3x4(q1[2u*c + 1u]);
                    const uint4 xq = xp0[(32u * k + lane) * 4u + c];
                    const float xf[8] = {dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
                    #pragma unroll
                    for (uint i = 0; i < 4u; ++i) {
                        dq0 = fma(xf[i], w0a[i], dq0);
                        dq0 = fma(xf[4u+i], w0b[i], dq0);
                        dq1 = fma(xf[i], w1a[i], dq1);
                        dq1 = fma(xf[4u+i], w1b[i], dq1);
                    }
                }
                acc0 = fma(f0, dq0, acc0);
                acc1 = fma(f1, dq1, acc1);
            }
            const float g_ = simd_sum(acc0), u_ = simd_sum(acc1);
            if (!lane) s_out[n] = dec_up_act<T>(g_, u_, 10.0f, 1.0f);
            return;
        }
        const uint cnt = min(4u, n_rows - r0);
        float acc0[4] = {}, acc1[4] = {};
        #pragma unroll
        for (uint k = 0; k < UPL; ++k) {
            uint q0[8], q1[8];
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                q0[j] = sw[wo0 + k * 256u + j];
                q1[j] = sw[wo1 + k * 256u + j];
            }
            const uint e0 = uint(((const device uint8_t*)ss)[so0 + 32u * k]);
            const uint e1 = uint(((const device uint8_t*)ss)[so1 + 32u * k]);
            const float f0 = as_type<float>(e0 == 0u ? 0x400000u : (e0 << 23)) * 256.0f;
            const float f1 = as_type<float>(e1 == 0u ? 0x400000u : (e1 << 23)) * 256.0f;
            float dq0[4] = {}, dq1[4] = {};
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                const float4 w0a = dec_up_e4m3x4(q0[2u*c]), w0b = dec_up_e4m3x4(q0[2u*c + 1u]);
                const float4 w1a = dec_up_e4m3x4(q1[2u*c]), w1b = dec_up_e4m3x4(q1[2u*c + 1u]);
                #pragma unroll
                for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) {
                    const uint4 xq = ((const device uint4*)(src + size_t(r0 + ri) * K))[(32u * k + lane) * 4u + c];
                    const float xf[8] = {dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
                    #pragma unroll
                    for (uint i = 0; i < 4u; ++i) {
                        dq0[ri] = fma(xf[i], w0a[i], dq0[ri]);
                        dq0[ri] = fma(xf[4u+i], w0b[i], dq0[ri]);
                        dq1[ri] = fma(xf[i], w1a[i], dq1[ri]);
                        dq1[ri] = fma(xf[4u+i], w1b[i], dq1[ri]);
                    }
                }
            }
            #pragma unroll
            for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) {
                acc0[ri] = fma(f0, dq0[ri], acc0[ri]);
                acc1[ri] = fma(f1, dq1[ri], acc1[ri]);
            }
        }
        #pragma unroll
        for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) {
            const float g_ = simd_sum(acc0[ri]), u_ = simd_sum(acc1[ri]);
            if (!lane) s_out[size_t(r0 + ri) * N + n] = dec_up_act<T>(g_, u_, 10.0f, 1.0f);
        }
    } else {
        constexpr uint NU = K / 32;
        const device uint4* wp = (const device uint4*)(sw + size_t(n) * (K / 4));
        const device uint8_t* sp = (const device uint8_t*)ss + size_t(n) * (K / 32);
        const uint n_rows = uint(s_in_shape[0]);
        if (r0 >= n_rows) return;
        const uint cnt = min(4u, n_rows - r0);
        float acc[4] = {};
        for (uint u = lane; u < NU; u += 32u) {
            const uint4 q0 = wp[2u * u], q1 = wp[2u * u + 1u];
            const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const uint e = uint(sp[u]);
            const float f = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
            float d[4] = {};
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                const float4 wa = dec_up_e4m3x4(qs[2u*c]), wb = dec_up_e4m3x4(qs[2u*c + 1u]);
                #pragma unroll
                for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) {
                    const uint4 xq = ((const device uint4*)(s_in + size_t(r0 + ri) * K))[u * 4u + c];
                    const float xf[8] = {dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
                    #pragma unroll
                    for (uint i = 0; i < 4u; ++i) {
                        d[ri] = fma(xf[i], wa[i], d[ri]);
                        d[ri] = fma(xf[4u+i], wb[i], d[ri]);
                    }
                }
            }
            #pragma unroll
            for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) acc[ri] = fma(f, d[ri], acc[ri]);
        }
        #pragma unroll
        for (uint ri = 0; ri < 4u; ++ri) if (ri < cnt) {
            const float s_ = simd_sum(acc[ri]);
            if (!lane) s_out[size_t(r0 + ri) * N + n] = T(s_);
        }
    }
    return;
}
// @section short_down_hc
// Eight balanced SIMD groups (6 routed + 2 split halves of shared MXFP8) fused
// with hcExpand for M=1..2 so every SIMD group reads ~1.2 KB before the barrier.
const uint n = threadgroup_position_in_grid.x;
const uint row_i = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
threadgroup float part[8];
float value = 0.0f;
if (sg >= 6u) {
    constexpr uint HALF_U = (K / 32) / 2u;
    const uint u_start = (sg == 6u ? 0u : HALF_U) + lane;
    const uint u_end = (sg == 6u ? HALF_U : (K / 32));
    const device uint4* wp = (const device uint4*)(sw + size_t(n) * (K / 4));
    const device uint8_t* sp = (const device uint8_t*)ss + size_t(n) * (K / 32);
    const device uint4* xp = (const device uint4*)(sact + size_t(row_i) * K);
    float acc_s = 0.0f;
    for (uint u = u_start; u < u_end; u += 32u) {
        const uint4 q0 = wp[2u * u], q1 = wp[2u * u + 1u];
        const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float d = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 xq = xp[u * 4u + uint(c)];
            const float xf[8] = {dec_up_bf(xq.x,0),dec_up_bf(xq.x,1),dec_up_bf(xq.y,0),dec_up_bf(xq.y,1),dec_up_bf(xq.z,0),dec_up_bf(xq.z,1),dec_up_bf(xq.w,0),dec_up_bf(xq.w,1)};
            const float4 a_ = dec_up_e4m3x4(qs[2 * c]), b_ = dec_up_e4m3x4(qs[2 * c + 1]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d = fma(xf[i], a_[i], d);
                d = fma(xf[4 + i], b_[i], d);
            }
        }
        const uint e = uint(sp[u]);
        acc_s = fma(as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f, d, acc_s);
    }
    value = simd_sum(acc_s);
} else {
    const uint p = row_i * 6u + sg;
    const uint expert = groups[p * (BM + 4)];
    if (int(expert) < 0) {
        if constexpr (HOT) {
            const uint slot = ~expert;
            if (slot < uint(NHOT))
                value = float(T(simd_sum(dec_fp4_down_routed<K, T>(hw, (const device uint8_t*)hs,
                    size_t(slot) * N + n, x + size_t(p) * K, lane, 32))));
        }
    } else {
        constexpr uint live = 1;
        const uint pair[1] = {p};
// @section short_sum_hc
        value = float(T(simd_sum(a[0]) * (float(srow[row]) * swar128::unit<RATE>())));
    }
}
if (!lane) part[sg] = value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg && lane < uint(HC)) {
    const uint h = lane;
    float s = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 6u; ++j) s += part[j];
    s += float(T(part[6] + part[7]));
    const float yv = float(T(s));
    float acc_hc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < uint(HC); ++j)
        acc_hc = metal::fma(comb[(row_i * uint(HC) + j) * uint(HC) + h], float(res[(row_i * uint(HC) + j) * N + n]), acc_hc);
    y[(row_i * uint(HC) + h) * N + n] = T(metal::fma(post[row_i * uint(HC) + h], yv, acc_hc));
}
// @section decode_sum_hc
const uint n = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
float s = 0.0f;
#pragma unroll
for (uint j = 0; j < 6u; ++j) s += float(dn[(size_t(row_i) * 6u + j) * 5120u + n]);
s += float(sdn[size_t(row_i) * 5120u + n]);
const float yv = float(T(s));
#pragma unroll
for (uint h = 0; h < uint(HC); ++h) {
    float acc_hc = 0.0f;
    #pragma unroll
    for (uint j = 0; j < uint(HC); ++j)
        acc_hc = metal::fma(comb[(row_i * uint(HC) + j) * uint(HC) + h], float(res[(row_i * uint(HC) + j) * 5120u + n]), acc_hc);
    y[(row_i * uint(HC) + h) * 5120u + n] = T(metal::fma(post[row_i * uint(HC) + h], yv, acc_hc));
}
// @section end
