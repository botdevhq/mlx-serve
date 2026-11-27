// One group owns NC columns across all draft rows. Each pick writes a unique partial,
// including all outputs of a colliding expert. Every simdgroup reaches the combine barrier.
// At R*TOPK <= 15 (TASKS <= 16), one simdgroup owns each pick and the shared expert.
// Past 15 picks (e.g. grown B=7, 21 picks + shared = 22 tasks), cap at 16 simdgroups (512 threads):
// simdgroup 0 runs the R-row MXFP8 shared expert in parallel while simdgroups 1..15 cover all
// routed picks in <= 2 passes, hiding the second pass behind the heavier shared expert.
constexpr uint SLOTS = R * (TOPK + 1);
constexpr uint PICKS = R * TOPK;
constexpr uint TASKS = PICKS + 1;
threadgroup float part[NC * SLOTS];
const uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint d0 = threadgroup_position_in_grid.x * NC, col = d0 + lane % NC;
if constexpr (TASKS <= 16) {
  if (sgi == PICKS) {
    uint slots[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) slots[r] = r*(TOPK+1)+TOPK;
    stage_bw_down<K,NC,SLOTS,R,true>(sw, sscales, x, col, lane, slots, part);
  } else {
    uint slots[5];
    const uint count = stage_bw_picks<PICKS>(inds, sgi, lane, slots);
    const size_t weight_row = size_t(inds[sgi]) * N + col;
    for (uint i = 0; i < count; ++i) slots[i] += slots[i] / TOPK;
    switch (count) {
      case 1: stage_bw_down<K,NC,SLOTS,1,false>(w, scales, x, weight_row, lane, slots, part); break;
      case 2: stage_bw_down<K,NC,SLOTS,2,false>(w, scales, x, weight_row, lane, slots, part); break;
      case 3: stage_bw_down<K,NC,SLOTS,3,false>(w, scales, x, weight_row, lane, slots, part); break;
      case 4: stage_bw_down<K,NC,SLOTS,4,false>(w, scales, x, weight_row, lane, slots, part); break;
      case 5: stage_bw_down<K,NC,SLOTS,5,false>(w, scales, x, weight_row, lane, slots, part); break;
    }
  }
} else {
  if (sgi == 0) {
    uint slots[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) slots[r] = r*(TOPK+1)+TOPK;
    stage_bw_down<K,NC,SLOTS,R,true>(sw, sscales, x, col, lane, slots, part);
  } else {
    for (uint pick = sgi - 1; pick < PICKS; pick += 15) {
      uint slots[5];
      const uint count = stage_bw_picks<PICKS>(inds, pick, lane, slots);
      if (count == 0) continue;
      const size_t weight_row = size_t(inds[pick]) * N + col;
      for (uint i = 0; i < count; ++i) slots[i] += slots[i] / TOPK;
      switch (count) {
        case 1: stage_bw_down<K,NC,SLOTS,1,false>(w, scales, x, weight_row, lane, slots, part); break;
        case 2: stage_bw_down<K,NC,SLOTS,2,false>(w, scales, x, weight_row, lane, slots, part); break;
        case 3: stage_bw_down<K,NC,SLOTS,3,false>(w, scales, x, weight_row, lane, slots, part); break;
        case 4: stage_bw_down<K,NC,SLOTS,4,false>(w, scales, x, weight_row, lane, slots, part); break;
        case 5: stage_bw_down<K,NC,SLOTS,5,false>(w, scales, x, weight_row, lane, slots, part); break;
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi < R && lane < NC*HC) {
  const uint r = sgi, c = lane / HC, h = lane % HC, d = d0 + c;
  float s = 0.0f;
  for (int j = 0; j <= TOPK; ++j) s += part[c*SLOTS + r*(TOPK+1) + j];
  const float y = float(T(s));
  float a = 0.0f;
  for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r*HC+j)*HC+h], float(res[(r*HC+j)*N+d]), a);
  out[(r*HC+h)*N+d] = T(metal::fma(post[r*HC+h], y, a));
}
