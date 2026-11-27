// --router-fast. One simdgroup owns an expert's two half-dots. It reduces each
// half separately before adding them, in the order used by dec_ffn_in_post.
// The wrapper selects D=5120, E=384, TOPK=6 and R=1..16. Every gate tile is full.
constexpr int MIX = (2 + HC) * HC;
constexpr int PL = MIX + 1;
constexpr int NCH = D / 8;
constexpr int VECTORS_PER_HALF = D / 512; // Per lane: eight bf16 values per uint4.
constexpr int VECTORS_PER_LANE = (R == 1 || R > 8) ? 1 : 2;
constexpr int TILE = 32 * VECTORS_PER_LANE;
constexpr int TILES_PER_HALF = VECTORS_PER_HALF / VECTORS_PER_LANE;
constexpr int W = D / P;
constexpr int SCRATCH = R * PL > 16 * TOPK ? R * PL : 16 * TOPK;
// Allow a full 16-byte alignment slot for the completion flag.
static_assert(16 * (R == 1 ? 1 : 2 * R * TILE) + 4 * SCRATCH + 16 <= 32768, "router exceeds 32 KiB of threadgroup memory");
const int tg = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup uint4 normalized[R == 1 ? 1 : 2 * R * TILE];
threadgroup float scratch[SCRATCH];
threadgroup bool last;
device atomic_float* partsa = (device atomic_float*)parts;
device atomic_float* scorea = (device atomic_float*)logits;
const bool is_mix = tg < P;

if (is_mix) {
  const int d = tg * W + 4 * int(lane);
  const int m0 = sg * (MIX / 8);
  float4 f[MIX / 8][HC];
  for (int a = 0; a < MIX / 8; ++a) for (int i = 0; i < HC; ++i)
    f[a][i] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
  // Up to three rows at once: their stream loads are all in flight before the first dot.
  constexpr int RM = R < 3 ? R : 3;
  #pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < R; r0 += RM) {
    float xs[RM][HC * 4];
    for (int rr = 0; rr < RM; ++rr) if (r0 + rr < R) for (int i = 0; i < HC; ++i) {
      const uint2 v = *(const device uint2*)(x1 + ((size_t)(r0 + rr) * HC + i) * D + d);
      xs[rr][4 * i + 0] = as_type<float>(v.x << 16);
      xs[rr][4 * i + 1] = as_type<float>(v.x & 0xffff0000u);
      xs[rr][4 * i + 2] = as_type<float>(v.y << 16);
      xs[rr][4 * i + 3] = as_type<float>(v.y & 0xffff0000u);
    }
    for (int rr = 0; rr < RM; ++rr) if (r0 + rr < R) {
      float dd[MIX / 8] = {0.0f, 0.0f, 0.0f};
      float s2 = 0.0f;
      for (int k = 0; k < HC * 4; ++k) {
        const float v = xs[rr][k];
        s2 = metal::fma(v, v, s2);
        for (int a = 0; a < MIX / 8; ++a) dd[a] = metal::fma(v, f[a][k / 4][k % 4], dd[a]);
      }
      for (int a = 0; a < MIX / 8; ++a) {
        const float t = metal::simd_sum(dd[a]);
        if (lane == 0) atomic_store_explicit(partsa + ((size_t)(r0 + rr) * PL + m0 + a) * P + tg, t, metal::memory_order_relaxed);
      }
      if (sg == 0) {
        const float t = metal::simd_sum(s2);
        if (lane == 0) atomic_store_explicit(partsa + ((size_t)(r0 + rr) * PL + MIX) * P + tg, t, metal::memory_order_relaxed);
      }
    }
  }
} else {
  const int group = tg - P;
  const int expert = 8 * group + sg;
  const device uint4* gate_row = (const device uint4*)(gate_w + expert * D);
  uint4 next_gate;
  if (R == 1) next_gate = gate_row[lane];
  // Keep the eight original simdgroup sums, including the order of additions within each lane.
  float inv[R];
  for (int r = 0; r < R; ++r) {
    float sum = 0.0f;
    for (int q = tid; q < NCH; q += 256) {
      const uint4 h = ((const device uint4*)(hv + r * D))[q];
      for (int i = 0; i < 4; ++i) {
        const float lo = as_type<float>(h[i] << 16), hi = as_type<float>(h[i] & 0xffff0000u);
        sum = metal::fma(lo, lo, sum);
        sum = metal::fma(hi, hi, sum);
      }
    }
    const float partial = metal::simd_sum(sum);
    if (lane == 0) scratch[8 * r + sg] = partial;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int r = 0; r < R; ++r) {
    float total = 0.0f;
    for (int g = 0; g < 8; ++g) total += scratch[r * 8 + g];
    inv[r] = metal::precise::rsqrt(total / float(D) + eps[0]);
  }
  auto normalize = [](uint4 h, uint4 nw, float inv_r) {
    uint4 out;
    for (int i = 0; i < 4; ++i) {
      const T lo = T(as_type<float>(nw[i] << 16) * float(T(as_type<float>(h[i] << 16) * inv_r)));
      const T hi = T(as_type<float>(nw[i] & 0xffff0000u) * float(T(as_type<float>(h[i] & 0xffff0000u) * inv_r)));
      out[i] = (uint(as_type<ushort>(hi)) << 16) | uint(as_type<ushort>(lo));
    }
    return out;
  };
  float first_half[R], dots[R];
  for (int tile = 0; tile < 2 * TILES_PER_HALF; ++tile) {
    if (tile % TILES_PER_HALF == 0) for (int r = 0; r < R; ++r) dots[r] = 0.0f;
    uint4 gate[VECTORS_PER_LANE];
    const int tile_start = tile * TILE;
    if (R == 1) {
      gate[0] = next_gate;
      if (tile + 1 < 2 * TILES_PER_HALF) next_gate = gate_row[tile_start + TILE + lane];
    } else {
      for (int c = 0; c < VECTORS_PER_LANE; ++c) gate[c] = gate_row[tile_start + c * 32 + lane];
      // Share this tile across eight experts. Alternating storage lets the next
      // tile's publish barrier also finish all reads of the preceding tile.
      if (tid < TILE) {
        const int q = tile_start + tid;
        const uint4 nw = ((const device uint4*)w)[q];
        for (int r = 0; r < R; ++r) {
          const uint4 h = ((const device uint4*)(hv + r * D))[q];
          const uint4 out = normalize(h, nw, inv[r]);
          normalized[((tile & 1) * R + r) * TILE + tid] = out;
          if (group == 0) ((device uint4*)(h2 + r * D))[q] = out;
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (int c = 0; c < VECTORS_PER_LANE; ++c) for (int r = 0; r < R; ++r) {
      const int local_q = c * 32 + lane;
      uint4 h;
      if (R == 1) {
        const int q = tile_start + local_q;
        h = normalize(((const device uint4*)hv)[q], ((const device uint4*)w)[q], inv[0]);
        if (group == 0 && sg == 0) ((device uint4*)h2)[q] = h;
      } else {
        h = normalized[((tile & 1) * R + r) * TILE + local_q];
      }
      for (int i = 0; i < 4; ++i) {
        const uint gw = gate[c][i];
        dots[r] = metal::fma(as_type<float>(h[i] << 16), as_type<float>(gw << 16), dots[r]);
        dots[r] = metal::fma(as_type<float>(h[i] & 0xffff0000u), as_type<float>(gw & 0xffff0000u), dots[r]);
      }
    }
    if ((tile + 1) % TILES_PER_HALF == 0) for (int r = 0; r < R; ++r) {
      const float subtotal = metal::simd_sum(dots[r]);
      if (tile < TILES_PER_HALF) first_half[r] = subtotal;
      else if (lane == 0) {
        const float z = first_half[r] + subtotal;
        const float y = metal::exp(-metal::abs(z));
        const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
        atomic_store_explicit(scorea + r * E + expert, metal::sqrt(metal::max(z, 0.0f) + lp), metal::memory_order_relaxed);
      }
    }
  }
}
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(metal::mem_flags::mem_device);
if (tid == 0) {
  const uint nt = is_mix ? uint(P) : uint(G);
  const uint old = atomic_fetch_add_explicit((device atomic_uint*)ctr + (is_mix ? 0 : 1), 1u, metal::memory_order_relaxed);
  last = ((old + 1u) % nt) == 0u;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!last) return;
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);

if (is_mix) {
  // Each mix column now has contiguous slice totals. Read them directly. This independent counter lets the mix
  // tail start as soon as P slices arrive, while the routers are still busy.
  for (int pair = sg; pair < R * PL; pair += 8) {
    const int r = pair / PL, m = pair % PL;
    float v = 0.0f;
    for (int p = int(lane); p < P; p += 32)
      v += atomic_load_explicit(partsa + (r * PL + m) * P + p, metal::memory_order_relaxed);
    v = metal::simd_sum(v);
    if (lane == 0) scratch[pair] = v;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  // A quad holds one column. Column sums retain quad_sum's tree, and
  // four explicit column reads retain the original left-to-right row sum.
  const int r = 2 * sg + int(lane) / 16;
  if (r < R) {
    const int i = lane % 4, j = (lane / 4) % 4;
    const ushort first = ushort((lane & 16u) + i);
    const threadgroup float* zz = scratch + r * PL;
    const float inv = metal::precise::rsqrt(zz[MIX] / float(HC * D) + eps[0]);
    const float e1 = eps[1];
    if (j == 0) {
      pre[r * HC + i] = 1.0f / (1.0f + metal::exp(-(zz[i] * inv * scale[i] + base[i]))) + e1;
      post[r * HC + i] = 2.0f / (1.0f + metal::exp(-(zz[HC + i] * inv * scale[HC + i] + base[HC + i])));
    }
    const int m = 2 * HC + i * HC + j;
    float v = zz[m] * inv * scale[m] + base[m];
    float mx = -INFINITY;
    for (int col = 0; col < HC; ++col) mx = metal::max(mx, metal::simd_shuffle(v, ushort(first + 4 * col)));
    v = metal::exp(v - mx);
    float sm = 0.0f;
    for (int col = 0; col < HC; ++col) sm += metal::simd_shuffle(v, ushort(first + 4 * col));
    v = v / sm + e1;
    for (int t = 0; t < ITERS; ++t) {
      v = v / (metal::quad_sum(v) + e1);
      if (t + 1 < ITERS) {
        const float rs = metal::simd_shuffle(v, first) + metal::simd_shuffle(v, ushort(first + 4)) +
                         metal::simd_shuffle(v, ushort(first + 8)) + metal::simd_shuffle(v, ushort(first + 12));
        v = v / (rs + e1);
      }
    }
    comb[(r * HC + i) * HC + j] = v;
  }
} else {
  if constexpr (R <= 8) {
    // Stripe each row over as many simdgroups as fit. All rows rank at once.
    // Every local list and the merge use the lower expert id to break a tie.
    constexpr int STRIPES = 8 / R;
    constexpr int STRIDE = 32 * STRIPES;
    constexpr int PER_LANE = (E + STRIDE - 1) / STRIDE;
    threadgroup int* ids = (threadgroup int*)(scratch + 8 * TOPK);
    const int r = sg / STRIPES, stripe = sg % STRIPES;
    int mine = 0;
    if (r < R) {
      const int start = stripe * 32 + lane;
      float values[PER_LANE];
      for (int k = 0; k < PER_LANE; ++k) {
        const int ex = start + k * STRIDE;
        float b = -INFINITY;
        if (ex < E) {
          b = atomic_load_explicit(scorea + r * E + ex, metal::memory_order_relaxed) + bias[ex];
          b = b == b ? b : -3.4e38f;
        }
        values[k] = b;
      }
      for (int t = 0; t < TOPK; ++t) {
        float best = -INFINITY;
        int id = 0x7fffffff;
        for (int k = 0; k < PER_LANE; ++k) {
          if (values[k] > best) { best = values[k]; id = start + k * STRIDE; }
        }
        const float vmax = metal::simd_max(best);
        const int pick = metal::simd_min(best == vmax ? id : 0x7fffffff);
        if (STRIPES == 1) {
          if (int(lane) == t) mine = pick;
        } else if (lane == 0) {
          scratch[sg * TOPK + t] = vmax;
          ids[sg * TOPK + t] = pick;
        }
        for (int k = 0; k < PER_LANE; ++k) if (start + k * STRIDE == pick) values[k] = -INFINITY;
      }
    }
    if (STRIPES > 1) {
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (r >= R || stripe != 0) return;
      int head = 0;
      for (int t = 0; t < TOPK; ++t) {
        const int slot = (sg + int(lane)) * TOPK + head;
        const float v = lane < STRIPES ? scratch[slot] : -INFINITY;
        const int id = lane < STRIPES ? ids[slot] : 0x7fffffff;
        const float best = metal::simd_max(v);
        const int pick = metal::simd_min(v == best ? id : 0x7fffffff);
        if (int(lane) == t) mine = pick;
        if (id == pick) ++head;
      }
    }
    if (r < R) {
      // Fetch the six winning scores together, then sum in selection order.
      const float score = lane < TOPK ? atomic_load_explicit(scorea + r * E + mine, metal::memory_order_relaxed) : 0.0f;
      float sum = 0.0f;
      for (int t = 0; t < TOPK; ++t) sum += metal::simd_shuffle(score, ushort(t));
      if (lane < TOPK) {
        idx[r * TOPK + lane] = uint(mine);
        wts[r * TOPK + lane] = score / (NORM ? sum + 1e-20f : 1.0f) * scal[0];
      }
    }
  } else {
    // R = 9..16: each of the 8 simdgroups ranks 1-2 rows sequentially with STRIPES = 1 (exact tie-break & sum order).
    constexpr int PER_LANE = (E + 31) / 32;
    for (int r = sg; r < R; r += 8) {
      float values[PER_LANE];
      for (int k = 0; k < PER_LANE; ++k) {
        const int ex = int(lane) + k * 32;
        float b = -INFINITY;
        if (ex < E) {
          b = atomic_load_explicit(scorea + r * E + ex, metal::memory_order_relaxed) + bias[ex];
          b = b == b ? b : -3.4e38f;
        }
        values[k] = b;
      }
      int mine = 0;
      for (int t = 0; t < TOPK; ++t) {
        float best = -INFINITY;
        int id = 0x7fffffff;
        for (int k = 0; k < PER_LANE; ++k) {
          if (values[k] > best) { best = values[k]; id = int(lane) + k * 32; }
        }
        const float vmax = metal::simd_max(best);
        const int pick = metal::simd_min(best == vmax ? id : 0x7fffffff);
        if (int(lane) == t) mine = pick;
        for (int k = 0; k < PER_LANE; ++k) if (int(lane) + k * 32 == pick) values[k] = -INFINITY;
      }
      const float score = lane < TOPK ? atomic_load_explicit(scorea + r * E + mine, metal::memory_order_relaxed) : 0.0f;
      float sum = 0.0f;
      for (int t = 0; t < TOPK; ++t) sum += metal::simd_shuffle(score, ushort(t));
      if (lane < TOPK) {
        idx[r * TOPK + lane] = uint(mine);
        wts[r * TOPK + lane] = score / (NORM ? sum + 1e-20f : 1.0f) * scal[0];
      }
    }
  }
}
