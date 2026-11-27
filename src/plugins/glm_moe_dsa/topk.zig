//! GLM-5.3's indexer top-k on the GPU: each row's `k` largest scores as MLX's `argpartition(scores, n - k)[..., n - k:]`
//! gives them, in one launch. MLX partitions by a stable merge sort of the whole row: the last `k` of the stable
//! ascending order, so the `k` largest values, ties at the threshold taken from the highest indices, in ascending
//! (value, index) order. The kernel finds the `k`-th largest of the composite key (the value's order key, then the
//! index) by a radix select over the row, keeps the `k` elements at or above it, and sorts them ascending: the same ids
//! in the same order. Zeros of either sign tie, as they compare equal; a NaN (the indexer writes none) sorts as its
//! bits do. Not the host's glm5_next TOPK_EXPAND: that selects one decode query's pooled scores and writes its pools
//! in chronological order (ties to the lower index); the prompt needs argpartition's ids, in its order, for every row.
//!
//! The texts (one threadgroup of 1024 threads per row, `K` a template argument; the one-buffer form reads its rows from
//! `scores` at one length `params[0]`, the rows form row `r` from its own input `s<r>` at length `params[r]`) are the
//! pinned registry's (`trunk_kernels`: kernels/glm_moe_dsa/), built and run once at the module's construction.
//!
//! One decode row over a long context takes the parallel selection instead (`selectRow`, the fused decode route):
//! the same k ids in the same order from seven launches across threadgroups. Four radix levels over the order key, 8
//! bits each: a block of scores counts its digits under the prefix the levels above fixed, and the next launch finds
//! the digit the k-th largest falls in from every block's counts. The plan gives each block its output slots and how
//! many of its scores at the threshold it keeps, counted from the last block back, so ties go to the highest indices
//! in any row. The compaction writes exactly k composite keys in index order, and the rank places each by counting
//! the keys below it: a strict order, no sort stage. Every buffer has a fixed size and no launch waits on the host.

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const ops = @import("rt/streamed/ops.zig");
const trunk = @import("trunk_kernels.zig");

const G = ops.MlxOps;
const T = G.T;

/// The most rows `topkRows` takes in one launch: its lengths ride in `params`' eight slots (a verify has at most
/// `max_route_ids / n_experts_per_tok` = 6 rows).
pub const max_rows = trunk.max_topk_rows;

/// Whether the kernel serves a top `k`: an instantiation the registry registers (`trunk_kernels.topk_instances`; the
/// memory bill charges the selection by it).
pub fn serves(k: u32) bool {
    return trunk.registersTopk(k);
}

/// The top-k route of one load over the trunk set's kernels (`trunk_kernels`), which the module built and ran once at the
/// model's top-k at its construction (the acceptance), never inside a prompt. The module installs it only where the
/// route takes it (a GPU stream, a top-k the registry serves, `serves`); elsewhere the graph's route is argpartition.
pub const Kernels = struct {
    bound: *const trunk.Bound,
    /// One decode row's selection runs `selectRow` from `parallel_from` scores up (the fused decode route).
    parallel: bool = false,
    /// One decode row's scores take `headSum` (the fused decode route, at the head count the registry serves).
    head_sum: bool = false,
    /// Multi-row bf16 NAX indexer scorer (`fused_idx_score`).
    idx_score: bool = false,
    /// The scores from which `selectRow` serves a row (the model's `select_parallel_from`; `parallel_min` by default).
    parallel_from: u32 = parallel_min,

    /// The scores from which `selectRow` serves a row; below, one threadgroup's launch (`topkRows`) is as fast.
    pub const parallel_min = 32768;

    /// Multi-row bf16 NAX indexer scores `[1, R, L_kv]` (f32) for `iq [1, 32, R, 128]` (bf16), `wts [R, 32]` (f32,
    /// pre-scaled), `ik [1, 1, L_kv, 128]` (bf16) at positions `[start, start + R)`. `ik` is read zero-copy directly
    /// from the KV cache; only tiny `iq` / `wts` are ensured contiguous.
    pub fn scoreRows(ks: *const Kernels, g: *G, iq: T, wts: T, ik: T, start: u32) !T {
        const siq = g.shapeOf(iq);
        const sik = g.shapeOf(ik);
        const rows: u32 = @intCast(siq.dim(2));
        const heads: u32 = @intCast(siq.dim(1));
        const nkeys: u32 = @intCast(sik.dim(2));
        std.debug.assert(rows >= 1 and rows <= 8 and heads == 32 and nkeys > 0);
        const pv = [8]i32{ @intCast(rows), @intCast(start), @intCast(nkeys), 0, 0, 0, 0, 0 };
        const params = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        var iqc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&iqc, iq, false, g.s));
        const iq_c = try g.adopt(iqc);
        var wtsc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&wtsc, wts, false, g.s));
        const wts_c = try g.adopt(wtsc);
        return launch(g, ks.bound, .glm_moe_dsa_idx_score, &.{ iq_c, wts_c, ik, params }, trunk.idxScoreLaunch(rows, heads, nkeys, g.dtypeOf(iq)));
    }

    /// The ids `[1, k]` (int32) of one row's `k` largest scores (`scores` f32 `[..., n]`, every leading dim 1,
    /// `k < n`), as `topkRows` gives them: `trunk_kernels.select_kernels` in order. The invariants are the callers'.
    pub fn selectRow(ks: *const Kernels, g: *G, scores: T, k: u32) !T {
        const sh = g.shapeOf(scores);
        const n: u32 = @intCast(sh.dim(-1));
        std.debug.assert(sh.numel() == n and n > k and g.dtypeOf(scores) == .float32 and serves(k));
        const geo = trunk.SelectGeometry.of(n);
        // The first level reads no counts; eight words keep the input in the device address space.
        var counts = try g.hostArray(std.mem.sliceAsBytes(&@as([8]u32, @splat(0))), &.{8}, .uint32);
        var params: T = undefined;
        for (0..trunk.select_levels) |level| {
            params = try g.hostArray(std.mem.sliceAsBytes(&geo.params(@intCast(level))), &.{8}, .int32);
            counts = try launch(g, ks.bound, .glm_moe_dsa_sel_part, &.{ scores, counts, params }, trunk.selectLaunch(.glm_moe_dsa_sel_part, geo, k));
        }
        const plan = try launch(g, ks.bound, .glm_moe_dsa_sel_plan, &.{ counts, params }, trunk.selectLaunch(.glm_moe_dsa_sel_plan, geo, k));
        const kept = try launch(g, ks.bound, .glm_moe_dsa_sel_take, &.{ scores, plan, params }, trunk.selectLaunch(.glm_moe_dsa_sel_take, geo, k));
        return launch(g, ks.bound, .glm_moe_dsa_sel_rank, &.{kept}, trunk.selectLaunch(.glm_moe_dsa_sel_rank, geo, k));
    }

    /// One decode row's head-summed scores `[1, 1, 1, n]` (f32) from the heads' products `s` (`[1, heads, 1, n]` f32)
    /// and the row's head weights `w` (`[1, heads]` f32): `sum(maximum(s, 0) * w, heads)` in one launch, with the op
    /// chain's bits (MLX's Maximum and Multiply, then its column Sum's order: a lane a head, `simd_sum`).
    pub fn headSum(ks: *const Kernels, g: *G, s: T, w: T) !T {
        const sh = g.shapeOf(s);
        const heads: u32 = @intCast(sh.dim(1));
        const n: u32 = @intCast(sh.dim(3));
        std.debug.assert(sh.n == 4 and sh.dim(0) == 1 and sh.dim(2) == 1 and trunk.registersScore(heads) and g.shapeOf(w).numel() == heads);
        std.debug.assert(g.dtypeOf(s) == .float32 and g.dtypeOf(w) == .float32);
        const pv = [8]i32{ @intCast(n), 0, 0, 0, 0, 0, 0, 0 };
        const params = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        return launch(g, ks.bound, .glm_moe_dsa_idx_sum, &.{ s, w, params }, trunk.headSumLaunch(heads, n));
    }

    /// Multi-row bit-exact head-summed scores `[1, R, n]` (f32) from `[32 * R, n]` (or `[1, 32, R, n]`) and
    /// `w [R, 32]` (f32), with causal masking (`c >= start + r + 1 -> -INFINITY`).
    pub fn headSumMr(ks: *const Kernels, g: *G, s: T, w: T, heads: u32, rows: u32, n: u32, start: u32) !T {
        std.debug.assert(trunk.registersScore(heads) and rows >= 1 and rows <= 8 and g.dtypeOf(s) == .float32 and g.dtypeOf(w) == .float32);
        const pv = [8]i32{ @intCast(n), @intCast(rows), @intCast(start), 0, 0, 0, 0, 0 };
        const params = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        return launch(g, ks.bound, .glm_moe_dsa_idx_sum_mr, &.{ s, w, params }, trunk.headSumMrLaunch(heads, rows, n));
    }

    /// The ids `[1, rows, k]` (int32) of each row's `k` largest scores (`scores` `[1, rows, n]` f32, row-contiguous,
    /// `k < n`), as `argpartition(scores, n - k)[..., n - k:]` orders them. The route's invariants (a GPU stream, `k`
    /// served, f32 scores of one leading row, more keys than `k`) are the callers': asserted, never re-checked.
    pub fn topk(ks: *const Kernels, g: *G, scores: T, k: u32) !T {
        const sh = g.shapeOf(scores);
        std.debug.assert(sh.n == 3 and sh.dim(0) == 1 and g.dtypeOf(scores) == .float32 and serves(k) and sh.dim(2) > k);
        const rows = sh.dim(1);
        // Eight slots: an input of fewer is bound in the constant address space.
        const pv = [8]i32{ sh.dim(2), 0, 0, 0, 0, 0, 0, 0 };
        const params = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        return launch(g, ks.bound, .glm_moe_dsa_topk, &.{ scores, params }, trunk.topkLaunch(@intCast(rows), k, false));
    }

    /// The ids `[rows.len, k]` (int32) of each row's `k` largest scores, `rows[r]` one row of `n_r > k` f32 scores
    /// (`[..., n_r]`, every leading dim 1; the lengths may differ), as `topk` gives them, every row in one launch (a row's
    /// threadgroup reads its own input). The invariants are the callers', asserted.
    pub fn topkRows(ks: *const Kernels, g: *G, rows: []const T, k: u32) !T {
        std.debug.assert(rows.len > 0 and rows.len <= max_rows and serves(k));
        var pv: [8]i32 = @splat(0);
        for (rows, 0..) |r, i| {
            const sh = g.shapeOf(r);
            const n = sh.dim(-1);
            std.debug.assert(sh.numel() == n and n > k and g.dtypeOf(r) == .float32);
            pv[i] = n;
        }
        const params = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        var inputs: [max_rows + 1]T = undefined;
        @memcpy(inputs[0..rows.len], rows);
        inputs[rows.len] = params;
        return launch(g, ks.bound, trunk.topkRowsKernel(rows.len), inputs[0 .. rows.len + 1], trunk.topkLaunch(@intCast(rows.len), k, true));
    }
};

/// One launch of the registry's kernel `kern` over `inputs` at `cfg`: its int32 ids, adopted by `g`.
fn launch(g: *G, bound: *const trunk.Bound, kern: trunk.Kernel, inputs: []const T, cfg: trunk.LaunchConfig) !T {
    var outs: [1]mlx.mlx_array = undefined;
    try bound.apply(kern, inputs, &cfg, &outs);
    return g.adopt(outs[0]);
}

const testing = std.testing;

test "glm topk: each row's k largest scores in argpartition's ids and order, ties, both zeros and masked tails included" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const ks: Kernels = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(17);
    const rand = prng.random();
    var checked: usize = 0;
    // (rows, n, k, case): distinct values; values on a coarse grid (many ties at the threshold); a masked tail of -1e30
    // past each row's causal keys (fewer than k for some rows); zeros of both signs.
    const cases = [_]struct { rows: u32, n: u32, k: u32, kind: u8 }{
        .{ .rows = 33, .n = 5000, .k = 2048, .kind = 0 },
        .{ .rows = 17, .n = 3000, .k = 2048, .kind = 1 },
        .{ .rows = 40, .n = 4100, .k = 2048, .kind = 2 },
        .{ .rows = 9, .n = 2500, .k = 2048, .kind = 3 },
        .{ .rows = 64, .n = 300, .k = 8, .kind = 1 },
        .{ .rows = 5, .n = 70000, .k = 2048, .kind = 0 },
    };
    for (cases) |cs| {
        const m = g.mark();
        defer g.resetTo(m);
        const v = try a.alloc(f32, cs.rows * cs.n);
        defer a.free(v);
        for (v, 0..) |*x, i| {
            const row = i / cs.n;
            const col = i % cs.n;
            x.* = switch (cs.kind) {
                0 => rand.floatNorm(f32),
                1 => @floor(rand.floatNorm(f32) * 4) / 4,
                2 => if (col > 1800 + row * 37) -1e30 else rand.floatNorm(f32),
                else => switch (rand.uintLessThan(u8, 4)) {
                    0 => 0.0,
                    1 => -0.0,
                    else => rand.floatNorm(f32),
                },
            };
        }
        const sc = try g.hostArray(std.mem.sliceAsBytes(v), &.{ 1, @intCast(cs.rows), @intCast(cs.n) }, .float32);
        const got = try ks.topk(&g, sc, cs.k);
        const kth: c_int = @intCast(cs.n - cs.k);
        const want = try g.astype(try lastSlice(&g, try g.argpartition(sc, kth, -1), kth, @intCast(cs.n)), .int32);
        const gv = try a.alloc(u32, cs.rows * cs.k);
        defer a.free(gv);
        const wv = try a.alloc(u32, cs.rows * cs.k);
        defer a.free(wv);
        _ = try g.hostU32(try g.astype(got, .uint32), gv);
        _ = try g.hostU32(try g.astype(want, .uint32), wv);
        try testing.expectEqualSlices(u32, wv, gv);
        checked += gv.len;
    }
    std.debug.print("glm topk: {d} ids equal argpartition's, in its order\n", .{checked});
}

test "glm topk: rows of their own lengths in one launch, each its k largest in argpartition's ids and order (ties, both zeros)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const ks: Kernels = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(19);
    const rand = prng.random();
    const k: u32 = 2048;
    // A verify's lengths (one key more per row), and rows of other lengths on a coarse grid (ties at the threshold)
    // with zeros of both signs; one row up to max_rows rows.
    const sets = [_][]const u32{ &.{ 16900, 16901, 16902, 16903 }, &.{ 2049, 3000, 5000, 2100, 70000, 4097, 2500, 9000 }, &.{6000} };
    var checked: usize = 0;
    for (sets, 0..) |lens, si| {
        const m = g.mark();
        defer g.resetTo(m);
        var rows: [max_rows]T = undefined;
        var want: [max_rows]T = undefined;
        for (lens, 0..) |n, r| {
            const v = try a.alloc(f32, n);
            defer a.free(v);
            for (v) |*x| x.* = switch (si) {
                0 => rand.floatNorm(f32),
                else => switch (rand.uintLessThan(u8, 4)) {
                    0 => 0.0,
                    1 => -0.0,
                    else => @floor(rand.floatNorm(f32) * 4) / 4,
                },
            };
            rows[r] = try g.hostArray(std.mem.sliceAsBytes(v), &.{ 1, 1, 1, @intCast(n) }, .float32);
            const kth: c_int = @intCast(n - k);
            want[r] = try g.astype(try lastSlice(&g, try g.reshape(try g.argpartition(rows[r], kth, -1), &.{ 1, 1, @intCast(n) }), kth, @intCast(n)), .uint32);
        }
        const got = try ks.topkRows(&g, rows[0..lens.len], k);
        try testing.expect(g.dtypeOf(got) == .int32);
        const gv = try a.alloc(u32, lens.len * k);
        defer a.free(gv);
        _ = try g.hostU32(try g.astype(got, .uint32), gv);
        for (0..lens.len) |r| {
            var wv: [2048]u32 = undefined;
            _ = try g.hostU32(want[r], &wv);
            try testing.expectEqualSlices(u32, &wv, gv[r * k ..][0..k]);
            checked += k;
        }
    }
    std.debug.print("glm topk rows: {d} ids equal argpartition's, in its order\n", .{checked});
}

/// A test row of `n` scores of one kind: distinct, a coarse grid, a masked tail, zeros of both signs, all equal,
/// only zeros of both signs, rising, falling, relu'd (half of them zero), one ulp apart, infinities.
fn testRow(rand: std.Random, v: []f32, kind: u8) void {
    for (v, 0..) |*x, i| x.* = switch (kind) {
        0 => rand.floatNorm(f32),
        1 => @floor(rand.floatNorm(f32) * 4) / 4,
        2 => if (i > v.len / 3) -1e30 else rand.floatNorm(f32),
        3 => switch (rand.uintLessThan(u8, 4)) {
            0 => 0.0,
            1 => -0.0,
            else => rand.floatNorm(f32),
        },
        4 => 1.5,
        5 => if (rand.boolean()) 0.0 else -0.0,
        6 => @floatFromInt(i),
        7 => @floatFromInt(v.len - i),
        8 => @max(rand.floatNorm(f32), 0) * 0.01,
        9 => @bitCast(@as(u32, 0x3f800000) + rand.uintLessThan(u32, 3)),
        else => if (i < 5) std.math.inf(f32) else if (i % 7 == 0) -std.math.inf(f32) else @floatFromInt(i % 3),
    };
}
const test_row_kinds = 11;

test "glm select: one row's k largest on the parallel selection are the top-k kernel's ids in its order and argpartition's, from k + 1 to 1,048,576 scores (ties, all-equal rows, both zeros, masked tails)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const ks: Kernels = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(29);
    const rand = prng.random();
    var rows: usize = 0;
    var vs_argpartition: usize = 0;
    const big = [_]u32{ 2049, 2050, 4096, 4097, 5000, 8192, 8193, 16900, 32768, 70000, 131072, 262144, 262145, 1 << 20 };
    const small = [_]u32{ 9, 65, 130, 300, 1025, 9000, 70000 };
    for ([_]u32{ 2048, 64, 8 }) |k| for (if (k == 2048) &big else &small) |n| {
        if (n <= k) continue;
        const v = try a.alloc(f32, n);
        defer a.free(v);
        const gv = try a.alloc(u32, 3 * k);
        defer a.free(gv);
        for (0..test_row_kinds) |kind| {
            // The longest rows: the distinct, the coarse and the all-equal ones.
            if (n > 300_000 and !(kind == 0 or kind == 1 or kind == 4 or kind == 5)) continue;
            const m = g.mark();
            defer g.resetTo(m);
            testRow(rand, v, @intCast(kind));
            const row = try g.hostArray(std.mem.sliceAsBytes(v), &.{ 1, 1, 1, @intCast(n) }, .float32);
            const got = try ks.selectRow(&g, row, k);
            try testing.expect(g.dtypeOf(got) == .int32);
            const gs = g.shapeOf(got);
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(k) }, gs.slice());
            _ = try g.hostU32(try g.astype(got, .uint32), gv[0..k]);
            _ = try g.hostU32(try g.astype(try ks.topkRows(&g, &.{row}, k), .uint32), gv[k .. 2 * k]);
            testing.expectEqualSlices(u32, gv[k .. 2 * k], gv[0..k]) catch |e| {
                std.debug.print("glm select: k {d}, {d} scores, kind {d} differs from the top-k kernel\n", .{ k, n, kind });
                return e;
            };
            rows += 1;
            if (n > 70000) continue;
            const kth: c_int = @intCast(n - k);
            const want = try lastSlice(&g, try g.reshape(try g.argpartition(row, kth, -1), &.{ 1, 1, @intCast(n) }), kth, @intCast(n));
            _ = try g.hostU32(try g.astype(want, .uint32), gv[2 * k ..]);
            try testing.expectEqualSlices(u32, gv[2 * k ..], gv[0..k]);
            vs_argpartition += 1;
        }
    };
    std.debug.print("glm select: {d} rows equal the top-k kernel's ids in order, {d} of them argpartition's too\n", .{ rows, vs_argpartition });
}

fn lastSlice(g: *G, x: T, lo: c_int, hi: c_int) !T {
    const s = g.shapeOf(x);
    return g.slice(x, &.{ 0, 0, lo }, &.{ s.dim(0), s.dim(1), hi }, &.{ 1, 1, 1 });
}

test "glm topk: one decode row's launch time by context (the indexer's selection on a full layer)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const ks: Kernels = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(23);
    const rand = prng.random();
    const k: u32 = 2048;
    // One threadgroup scans the whole row: the time grows with the keys on one GPU core (median of 15 evaluations).
    for ([_]u32{ 8192, 32768, 131072, 262144 }) |n| {
        const m = g.mark();
        defer g.resetTo(m);
        const v = try a.alloc(f32, n);
        defer a.free(v);
        for (v) |*x| x.* = rand.floatNorm(f32);
        const row = try g.hostArray(std.mem.sliceAsBytes(v), &.{ 1, 1, 1, @intCast(n) }, .float32);
        try g.evalAll(&.{row});
        var ts: [15]u64 = undefined;
        for (&ts) |*t| {
            const mk = g.mark();
            defer g.resetTo(mk);
            const t0: u64 = @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds);
            const ids = try ks.topkRows(&g, &.{row}, k);
            try g.evalAll(&.{ids});
            t.* = @as(u64, @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds)) - t0;
        }
        std.mem.sort(u64, &ts, {}, std.sort.asc(u64));
        std.debug.print("GLM-TOPK bench: {d} keys, top {d}: {d:.0} us a launch\n", .{ n, k, @as(f64, @floatFromInt(ts[ts.len / 2])) / 1e3 });
    }
}
