// Exact O(N) 8-banked 4-pass 8-bit radix top-k selector on negated DSA scores with fused causal -1 mask.
// Universal M1-M5+ Metal kernel (TG = 256 -> 8 SGs, 8 KiB per-SG banked histogram = zero inter-SG atomic contention).
// Inputs: neg_scores [Q, T_KV] (float32, smaller is better), params [2] (int32: {past, t_kv}).
// Output: out [Q, K] (int32, ascending index order; -1 for positions past causal boundary when n_valid < K).
// Grid: (TG, Q, 1), Threadgroup: (TG, 1, 1). Template args: K (topk), TG (256).
constexpr uint NSG = uint(TG) / 32u;

const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int l = int(threadgroup_position_in_grid.y);
const int past = params[0];
const int t_kv = params[1];
const int n_valid = metal::min(t_kv, metal::max(0, past + l + 1));
device int* dst = out + size_t(l) * size_t(K);

if (n_valid <= K) {
    for (int i = int(tid); i < K; i += TG) {
        dst[i] = (i < n_valid) ? i : -1;
    }
    return;
}

auto order_key = [](float f) -> uint {
    if (f != f) return 0u;
    const float v = (f == 0.0f) ? 0.0f : -f;
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
};

const device float* xr = neg_scores + size_t(l) * size_t(t_kv);
threadgroup atomic_uint hist[NSG][256];
threadgroup uint t_sel[2];
threadgroup uint t_part[NSG];

uint prefix = 0u;
uint krem = uint(K);

for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - 8 * pass);
    const uint hmask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
    for (uint idx = tid; idx < NSG * 256u; idx += uint(TG)) {
        atomic_store_explicit(&hist[idx >> 8u][idx & 255u], 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (int i = int(tid); i < n_valid; i += TG) {
        const uint key = order_key(xr[i]);
        if ((key & hmask) == prefix) {
            atomic_fetch_add_explicit(&hist[sg][(key >> shift) & 255u], 1u, metal::memory_order_relaxed);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint c[8];
        uint tot = 0u;
        for (int j = 0; j < 8; ++j) {
            const uint bin = 255u - (lane * 8u + uint(j));
            uint s_bin = 0u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < NSG; ++b) {
                s_bin += atomic_load_explicit(&hist[b][bin], metal::memory_order_relaxed);
            }
            c[j] = s_bin;
            tot += s_bin;
        }
        const uint before = metal::simd_prefix_exclusive_sum(tot);
        if (before < krem && before + tot >= krem) {
            uint acc = before;
            int j = 0;
            for (; j < 8; ++j) {
                if (acc + c[j] >= krem) break;
                acc += c[j];
            }
            t_sel[0] = prefix | ((255u - (lane * 8u + uint(j))) << shift);
            t_sel[1] = krem - acc;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    prefix = t_sel[0];
    krem = t_sel[1];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

// Contiguous index chunks per thread so output preserves ascending index order.
const int chunk = (n_valid + TG - 1) / TG;
const int i0 = int(tid) * chunk;
const int i1 = metal::min(n_valid, i0 + chunk);
uint gt = 0u;
uint eq = 0u;
for (int i = i0; i < i1; ++i) {
    const uint key = order_key(xr[i]);
    gt += uint(key > prefix);
    eq += uint(key == prefix);
}

uint s = metal::simd_prefix_exclusive_sum(eq);
if (lane == 31u) t_part[sg] = s + eq;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint off = 0u;
for (uint g = 0u; g < sg; ++g) off += t_part[g];
const uint eq_before = s + off;
const uint take = (eq_before >= krem) ? 0u : metal::min(eq, krem - eq_before);
const uint sel = gt + take;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

s = metal::simd_prefix_exclusive_sum(sel);
if (lane == 31u) t_part[sg] = s + sel;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
off = 0u;
for (uint g = 0u; g < sg; ++g) off += t_part[g];
uint pos = s + off;
uint taken = 0u;
for (int i = i0; i < i1; ++i) {
    const uint key = order_key(xr[i]);
    if (key > prefix || (key == prefix && taken < take)) {
        taken += uint(key == prefix);
        dst[pos++] = i;
    }
}
