//! CPU oracle entry for bg4_v3_sim.py. Pointers refer to contiguous CPU buffers.
const std = @import("std");
const bg = @import("bg4_v3_moe.zig");

fn projection(words: [*]const u32, scales: [*]const f16, rows: usize, k: usize, rate: u8) bg.RefProjection {
    return .{ .stream = words[0 .. rows * bg.rowWords(k, rate)], .scale = scales[0..rows] };
}

fn affine(words: [*]const u32, scales: [*]const f16, biases: [*]const f16, elements: usize, bits: u8) bg.RefProjection {
    return .{ .stream = words[0 .. elements / 32 * bits], .scale = scales[0 .. elements / 64], .biases = biases[0 .. elements / 64] };
}

export fn oracle(
    raw: [*]const i32,
    d: usize,
    mid: usize,
    top: usize,
    rows: usize,
    bits: usize,
    map: [*]const i32,
    sg: [*]const f32,
    sd: [*]const f32,
    hw: [*]const u32,
    hs: [*]const f16,
    hd: [*]const u32,
    hds: [*]const f16,
    lw: [*]const u32,
    ls: [*]const f16,
    ld: [*]const u32,
    lds: [*]const f16,
    qw: [*]const u32,
    qs: [*]const f16,
    qb: [*]const f16,
    qd: [*]const u32,
    qds: [*]const f16,
    qdb: [*]const f16,
    x: [*]const f64,
    ids: [*]const u32,
    scores: [*]const f64,
    y: [*]f64,
) c_int {
    const experts: usize = @intCast(raw[2] + raw[3] + raw[4]);
    var m = bg.validateMeta(raw[0..12], 0, .{ .d = d, .inter = mid, .top = top, .experts = experts }) catch return 1;
    if (if (m.n_hot == 0) bits != 0 else bits != 6 and bits != 8) return 1;
    m.hot_bits = @intCast(bits);
    const hot: ?bg.RefBank = if (m.n_hot == 0) null else .{
        .gu = affine(qw, qs, qb, m.n_hot * 2 * mid * d, m.hot_bits),
        .dn = affine(qd, qds, qdb, m.n_hot * d * mid, m.hot_bits),
    };
    const hi = bg.RefBank{
        .gu = projection(hw, hs, 2 * mid * m.hi.count, d, m.hi.gu),
        .dn = projection(hd, hds, d * m.hi.count, mid, m.hi.dn),
    };
    const lo: ?bg.RefBank = if (m.lo.count == 0) null else .{
        .gu = projection(lw, ls, 2 * mid * m.lo.count, d, m.lo.gu),
        .dn = projection(ld, lds, d * m.lo.count, mid, m.lo.dn),
    };
    for (0..rows) |i| {
        bg.forwardRef(std.heap.c_allocator, m, map[0..experts], sg[0..d], sd[0..mid], hot, hi, lo, x[i * d ..][0..d], ids[i * top ..][0..top], scores[i * top ..][0..top], y[i * d ..][0..d]) catch return 2;
    }
    return 0;
}
