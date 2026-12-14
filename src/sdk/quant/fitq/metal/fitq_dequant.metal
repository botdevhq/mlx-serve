// MLX fast Metal kernel body: Zero-barrier direct-L1 FITQ packed dequantize [N, K] -> T[N, K].
// Inputs: streams (u32[nt*kt*W]), s_row (f16[N]), unit_arr (f32[1])
// Output: out (T[N, K])
// Templates: T, CODE_ID, N, K
// Grid: (ceil(kt / 8) * 128, nt, 1), Threadgroup: (128, 1, 1) (8 tiles per TG, 16 threads/tile = 1 row/thread!)
constexpr uint CID = uint(CODE_ID);
constexpr uint W = FitqCtgMap<CID>::W_tot;

uint tid = thread_position_in_threadgroup.x;
uint lr  = tid & 15u;       // 0..15 row inside 16x16 tile
uint dt  = tid >> 4u;       // 0..7 tile index inside TG
uint tc  = threadgroup_position_in_grid.x * 8u + dt;
uint tr  = threadgroup_position_in_grid.y;
uint kt  = uint(K) >> 4u;
if (tc >= kt) return;

const device uint* tp = streams + (ulong(tr) * ulong(kt) + ulong(tc)) * ulong(W);
uint4 rv;
if constexpr (CID == 0u) {
    uint j0 = (lr + 15u) & 15u;
    rv = fitq_row16_t2(tp, j0, lr);
} else if constexpr (CID == 1u) {
    int raw = int(40u * lr) - 22;
    uint s0 = uint(raw < 0 ? raw + 640 : raw);
    uint j0 = s0 >> 5u, j1 = (j0 + 1u < 20u) ? (j0 + 1u) : 0u, j2 = (j1 + 1u < 20u) ? (j1 + 1u) : 0u;
    rv = fitq_row16_t2p5(tp, j0, j1, j2, lr & 3u);
} else if constexpr (CID == 2u) {
    int raw = int(48u * lr) - 20;
    uint s0 = uint(raw < 0 ? raw + 768 : raw);
    uint j0 = s0 >> 5u, j1 = (j0 + 1u < 24u) ? (j0 + 1u) : 0u, j2 = (j1 + 1u < 24u) ? (j1 + 1u) : 0u;
    rv = fitq_row16_t3(tp, j0, j1, j2, (lr & 1u) != 0u);
} else if constexpr (CID == 3u) {
    int raw = int(24u * lr) - 18;
    uint s0 = uint(raw < 0 ? raw + 384 : raw);
    uint j0 = s0 >> 5u, j1 = (j0 + 1u < 12u) ? (j0 + 1u) : 0u, j2 = (j1 + 1u < 12u) ? (j1 + 1u) : 0u;
    rv = fitq_row16_t3p5(tp, j0, j1, j2, 12u + lr, lr & 3u);
} else if constexpr (CID == 4u) {
    uint j0 = (lr + 15u) & 15u;
    rv = fitq_row16_t4(tp, j0, lr, 16u + lr);
} else if constexpr (CID == 5u) {
    uint j0 = (lr + 15u) & 15u;
    rv = fitq_row16_t5(tp, j0, lr, 16u + 3u * (lr >> 1u), (lr & 1u) != 0u);
} else {
    uint j0 = (lr + 15u) & 15u;
    rv = fitq_row16_t6(tp, j0, lr, 16u + (lr << 1u));
}

uint row = (tr << 4u) + lr;
float cm = fitq_centre_m128(CID);
float sc = float(s_row[row]) * unit_arr[0];
device vec<T, 4>* dst = (device vec<T, 4>*)(out + ulong(row) * uint(K) + (tc << 4u));
dst[0] = vec<T, 4>((float4(as_type<char4>(rv.x)) - cm) * sc);
dst[1] = vec<T, 4>((float4(as_type<char4>(rv.y)) - cm) * sc);
dst[2] = vec<T, 4>((float4(as_type<char4>(rv.z)) - cm) * sc);
dst[3] = vec<T, 4>((float4(as_type<char4>(rv.w)) - cm) * sc);
