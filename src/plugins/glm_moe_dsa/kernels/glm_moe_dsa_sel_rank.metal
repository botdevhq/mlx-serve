// The selection's order: one simdgroup per kept score, its rank among the K kept counted across the lanes. `cand`
// [j] = (order key << 32 | index), in ascending index order (glm_moe_dsa_sel_take's slots), so among equal order
// keys the earlier slot is the lower index: the rank compares the order keys alone. `out` [rank] the score's index:
// ascending (value, index).
const uint lane = thread_index_in_simdgroup;
const uint j = thread_position_in_grid.x / 32u;
if (j >= uint(K)) return;
const device uint* kv = (const device uint*)cand + 1;
const uint key = kv[2u * j];
uint c = 0u;
for (uint i = lane; i < uint(K); i += 32u) {
  const uint x = kv[2u * i];
  c += (x < key || (x == key && i < j)) ? 1u : 0u;
}
const uint rank = simd_sum(c);
if (lane == 0u) out[rank] = int(uint(cand[j] & 0xfffffffful));
