// MLX fast Metal kernel body: decode one FITQ ring of NVALS u8 values (spec conformance test).
// Inputs: words (u32[nw])
// Output: out (u8[NVALS])
// Templates: CODE_ID, NVALS, NW
uint t = thread_position_in_grid.x;
uint ns = uint(NVALS) >> 2u;
if (t < ns) {
    uint r = fitq_decode_step_generic(words, uint(NW), ns, uint(CODE_ID), t);
    out[4u * t + 0u] = uchar(r & 0xFFu);
    out[4u * t + 1u] = uchar((r >> 8u) & 0xFFu);
    out[4u * t + 2u] = uchar((r >> 16u) & 0xFFu);
    out[4u * t + 3u] = uchar((r >> 24u) & 0xFFu);
}
