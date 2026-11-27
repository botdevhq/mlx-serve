// One simdgroup per (column, pick), plus one for the shared expert over all rows.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
const uint pick = sg % (TOPK*R+1), col = sg / (TOPK*R+1);
if (col >= N) return;
if (pick == TOPK*R) {
  float acc[R][2];
  dec_up_shared<R,K,N,T>(sw, sscales, col, x, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r)
      out[(r*(TOPK+1)+TOPK)*N+col] = dec_up_act<T>(acc[r][0], acc[r][1], lim[0], 1.f);
  }
  return;
}
uint picks[5];
const uint count = stage_bw_picks<R*TOPK>(inds, pick, lane, picks);
const uint expert = inds[pick];
switch (count) {
  case 1: stage_bw_up<K,N,TOPK,1>(w, scales, x, wts, out, expert, col, lane, picks, lim[0]); break;
  case 2: stage_bw_up<K,N,TOPK,2>(w, scales, x, wts, out, expert, col, lane, picks, lim[0]); break;
  case 3: stage_bw_up<K,N,TOPK,3>(w, scales, x, wts, out, expert, col, lane, picks, lim[0]); break;
  case 4: stage_bw_up<K,N,TOPK,4>(w, scales, x, wts, out, expert, col, lane, picks, lim[0]); break;
  case 5: stage_bw_up<K,N,TOPK,5>(w, scales, x, wts, out, expert, col, lane, picks, lim[0]); break;
}
