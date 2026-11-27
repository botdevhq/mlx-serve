const uint i = thread_position_in_grid.x;
const uint M = uint(params[0]);
if (i >= M) return;
const uint pos = order[i];
rhs[i] = slots[pos];
row_map[i] = pos / uint(K);
inv[pos] = i;
