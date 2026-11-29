//! `hybrid_fused.zig` against the kernels it is built from, at a small real-format shape (hidden 1024, expert
//! intermediate 256, 12 experts a bank, 1 and 3 decode rows):
//! - gate/up: an all-hot call is `moe_fp4`'s gate/up over the same experts fused, bit for bit; an all-cold call's picks
//!   are `dsv41_moe_gu_gguf`'s, bit for bit, for either cold bank (IQ2_XXS, and IQ3_XXS read as the second type); a
//!   mixed call over the three banks has each pick j from its bank's call.
//! - down: an all-hot call is `moe_fp4`'s down, bit for bit; a mixed call stays within bf16 rounding of the composed
//!   chain (each pick through its bank's gather, the sum in routed order, the shared expert, the hc expand), and a call
//!   whose rows point at the wrong experts does not.
//! Metal only.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const dsv41 = @import("../deepseek_v41.zig");
const moe_fp4 = @import("moe_fp4.zig");
const hf = @import("hybrid_fused.zig");
const gguf_kernels = @import("../../../sdk/quant/gguf/kernels.zig");

const testing = std.testing;
const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

const K = 1024; // hidden
const F = 256; // expert intermediate
const E = 12;
const TOPK = 6;
const HC = 4;
const LIM: f32 = 10.0;

fn host(a: std.mem.Allocator, rnd: std.Random, n: usize, fill: union(enum) { bytes, e8m0, e4m3, iq: usize }) ![]u8 {
    const b = try a.alloc(u8, n);
    rnd.bytes(b);
    switch (fill) {
        .bytes => {},
        .e8m0 => for (b) |*v| {
            v.* = @as(u8, 121) + rnd.uintLessThan(u8, 4);
        },
        // e4m3 without its NaN codes (0x7F, 0xFF) and with small magnitudes.
        .e4m3 => for (b) |*v| {
            v.* &= 0xB7;
        },
        .iq => |bb| {
            var at: usize = 0;
            while (at + 2 <= b.len) : (at += bb) std.mem.writeInt(u16, b[at..][0..2], 0x211F, .little);
        },
    }
    return b;
}

fn arr(sc: *dsv41.Scope, bytes: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    const x = try sc.keep(mlx.mlx_array_new_data(bytes.ptr, shape.ptr, @intCast(shape.len), dt));
    try mlx.check(mlx.mlx_array_eval(x));
    return x;
}

fn floats(sc: *dsv41.Scope, a: std.mem.Allocator, rnd: std.Random, shape: []const c_int, scale: f32, dt: mlx.mlx_dtype) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try a.alloc(f32, n);
    defer a.free(v);
    for (v) |*x| x.* = (rnd.float(f32) - 0.5) * 2 * scale;
    const f = try sc.keep(mlx.mlx_array_new_data(v.ptr, shape.ptr, @intCast(shape.len), .float32));
    const o = try sc.astype(f, dt);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

const Mx4 = struct { w: A, s: A };

fn mx4(sc: *dsv41.Scope, a: std.mem.Allocator, rnd: std.Random, out: c_int, in: c_int) !Mx4 {
    const w = try host(a, rnd, @intCast(E * out * @divExact(in, 8) * 4), .bytes);
    defer a.free(w);
    const s = try host(a, rnd, @intCast(E * out * @divExact(in, 32)), .e8m0);
    defer a.free(s);
    return .{ .w = try arr(sc, w, &.{ E, out, @divExact(in, 8) }, .uint32), .s = try arr(sc, s, &.{ E, out, @divExact(in, 32) }, .uint8) };
}

fn bankMx4(m: Mx4) dsv41.Bank {
    return .{ .w = m.w, .s = m.s, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } };
}

fn iqBank(sc: *dsv41.Scope, a: std.mem.Allocator, rnd: std.Random, ty: gguf_kernels.GgmlType, out: c_int, in: c_int) !dsv41.Bank {
    const bb: c_int = @intCast(ty.blockBytes());
    const rb: c_int = @divExact(in, 256) * bb;
    const w = try host(a, rnd, @intCast(E * out * rb), .{ .iq = @intCast(bb) });
    defer a.free(w);
    return .{ .w = try arr(sc, w, &.{ E, out, rb }, .uint8), .s = try sc.keep(try gguf_kernels.sentinel(.{ .ty = ty }, sc.s)), .qp = .{ .bits = 0, .group_size = 0, .mode = .gguf } };
}

fn mx8(sc: *dsv41.Scope, a: std.mem.Allocator, rnd: std.Random, out: c_int, in: c_int) !dsv41.Lin {
    const w = try host(a, rnd, @intCast(out * @divExact(in, 4) * 4), .e4m3);
    defer a.free(w);
    const s = try host(a, rnd, @intCast(out * @divExact(in, 32)), .e8m0);
    defer a.free(s);
    return .{ .w = try arr(sc, w, &.{ out, @divExact(in, 4) }, .uint32), .s = try arr(sc, s, &.{ out, @divExact(in, 32) }, .uint8), .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
}

fn u32s(sc: *dsv41.Scope, v: []const u32, shape: []const c_int) !A {
    return arr(sc, std.mem.sliceAsBytes(v), shape, .uint32);
}

/// A bf16 array's bit patterns.
fn bits(sc: *dsv41.Scope, a: std.mem.Allocator, x: A) ![]u16 {
    _ = sc;
    try mlx.check(mlx.mlx_array_eval(x));
    if (mlx.mlx_array_dtype(x) != .bfloat16) return error.NotBf16;
    const n = mlx.mlx_array_size(x);
    const p = mlx.mlx_array_data_uint8(x) orelse return error.NoData;
    const out = try a.alloc(u16, n);
    @memcpy(std.mem.sliceAsBytes(out), p[0 .. 2 * n]);
    return out;
}

fn hostF32(sc: *dsv41.Scope, a: std.mem.Allocator, x: A) ![]f32 {
    const f = try sc.astype(x, .float32);
    try mlx.check(mlx.mlx_array_eval(f));
    const p = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return a.dupe(f32, p[0..mlx.mlx_array_size(f)]);
}

const Fx = struct {
    hot_g: Mx4,
    hot_u: Mx4,
    hot_d: Mx4,
    gu: Mx4, // gate and up rows of each expert stacked, as the resident bank fuses them
    cold: [3]dsv41.Bank,
    cold2: [3]dsv41.Bank, // the second cold bank, IQ3_XXS
    sgu: dsv41.Lin,
    sdn: dsv41.Lin,
    ident: A,
    zeros: A,
    ones: A,
    lim: A,
    dummy_u8: A,
    dummy_u32: A,

    fn init(sc: *dsv41.Scope, a: std.mem.Allocator, rnd: std.Random) !Fx {
        var f: Fx = undefined;
        f.hot_g = try mx4(sc, a, rnd, F, K);
        f.hot_u = try mx4(sc, a, rnd, F, K);
        f.hot_d = try mx4(sc, a, rnd, K, F);
        f.gu = .{ .w = try sc.concat(&.{ f.hot_g.w, f.hot_u.w }, 1), .s = try sc.concat(&.{ f.hot_g.s, f.hot_u.s }, 1) };
        try mlx.check(mlx.mlx_array_eval(f.gu.w));
        try mlx.check(mlx.mlx_array_eval(f.gu.s));
        f.cold = .{ try iqBank(sc, a, rnd, .iq2_xxs, F, K), try iqBank(sc, a, rnd, .iq2_xxs, F, K), try iqBank(sc, a, rnd, .iq2_xxs, K, F) };
        f.cold2 = .{ try iqBank(sc, a, rnd, .iq3_xxs, F, K), try iqBank(sc, a, rnd, .iq3_xxs, F, K), try iqBank(sc, a, rnd, .iq3_xxs, K, F) };
        f.sgu = try mx8(sc, a, rnd, 2 * F, K);
        f.sdn = try mx8(sc, a, rnd, K, F);
        var id: [E]u32 = undefined;
        for (&id, 0..) |*v, i| v.* = @intCast(i);
        f.ident = try u32s(sc, &id, &.{E});
        f.zeros = try u32s(sc, &@as([E]u32, @splat(0)), &.{E});
        f.ones = try u32s(sc, &@as([E]u32, @splat(1)), &.{E});
        f.lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{LIM}, &[_]c_int{1}, 1, .float32));
        f.dummy_u8 = try sc.keep(mlx.mlx_array_new_data(&@as([16]u8, @splat(0)), &[_]c_int{16}, 1, .uint8));
        f.dummy_u32 = try sc.keep(mlx.mlx_array_new_data(&@as([16]u32, @splat(0)), &[_]c_int{16}, 1, .uint32));
        return f;
    }

    /// All three banks hold every expert (row = id); `bank_of` picks the copy each expert uses.
    fn banks(f: *const Fx, bank_of: A, row_of: A) hf.Banks {
        return .{
            .hot = .{ bankMx4(f.hot_g), bankMx4(f.hot_u), bankMx4(f.hot_d) },
            .cold = f.cold,
            .cold2 = f.cold2,
            .bank_of = bank_of,
            .row_of = row_of,
            .shared_gu = f.sgu,
            .shared_dn = f.sdn,
            .lim = f.lim,
            .dummy_u8 = f.dummy_u8,
            .dummy_u32 = f.dummy_u32,
        };
    }
};

fn routes(sc: *dsv41.Scope, rnd: std.Random, R: usize, idx_out: []u32) !struct { idx: A, wts: A } {
    for (0..R) |r| {
        var pool: [E]u32 = undefined;
        for (&pool, 0..) |*v, i| v.* = @intCast(i);
        rnd.shuffle(u32, &pool);
        @memcpy(idx_out[r * TOPK ..][0..TOPK], pool[0..TOPK]);
    }
    var w: [6 * TOPK]f32 = undefined;
    for (w[0 .. R * TOPK]) |*v| v.* = 0.05 + rnd.float(f32) * 0.4;
    return .{
        .idx = try u32s(sc, idx_out[0 .. R * TOPK], &.{ @intCast(R), TOPK }),
        .wts = try sc.keep(mlx.mlx_array_new_data(&w, &[_]c_int{ @intCast(R), TOPK }, 2, .float32)),
    };
}

test "dsv41 hybrid fused decode: gate/up picks are moe_fp4's (hot) and moe_gu_gguf's (cold), bit for bit, in one launch" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(23);
    const rnd = prng.random();
    const f = try Fx.init(&sc, a, rnd);
    const fp4 = try moe_fp4.build(LIM);
    defer fp4.deinit();
    const ggk = try gguf_kernels.pluginKernel("dsv41_moe_gu_gguf", &dsv41.MOE_GU_GGUF_INS, dsv41.MOE_GU_GGUF_SOURCE, dsv41.MOE_HEADER, .iq2_xxs);
    const ggk3 = try gguf_kernels.pluginKernel("dsv41_moe_gu_gguf", &dsv41.MOE_GU_GGUF_INS, dsv41.MOE_GU_GGUF_SOURCE, dsv41.MOE_HEADER, .iq3_xxs);
    for ([_]usize{ 1, 3 }) |R| {
        var ids: [6 * TOPK]u32 = undefined;
        const rt = try routes(&sc, rnd, R, &ids);
        const x = try floats(&sc, a, rnd, &.{ @intCast(R), K }, 0.5, .bfloat16);
        // all hot vs moe_fp4 over the fused gate+up bank
        const bh = f.banks(f.zeros, f.ident);
        const got_h = try hf.runUp(&sc, &bh, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts);
        const want_h = try moe_fp4.runUp(&sc, fp4, R, K, F, TOPK, x, f.gu.w, f.gu.s, f.sgu.w, f.sgu.s, rt.idx, rt.wts);
        try testing.expectEqualSlices(u16, try bits(&sc, a, want_h), try bits(&sc, a, got_h));
        // all cold vs dsv41_moe_gu_gguf: picks z = r * TOPK + j at rows z, then the shared rows (a different reader)
        const bc = f.banks(f.ones, f.ident);
        const got_c = try hf.runUp(&sc, &bc, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts);
        const flat_idx = try sc.reshape(rt.idx, &.{@intCast(R * TOPK)});
        const flat_w = try sc.reshape(rt.wts, &.{@intCast(R * TOPK)});
        const want_c = try dsv41.ggufMoeKernel(&sc, ggk, &.{ x, f.cold[0].w, f.cold[1].w, f.sgu.w, f.sgu.s, f.sgu.s, flat_idx, flat_w, f.lim }, &.{ @intCast(R * (TOPK + 1)), F }, .bfloat16, .iq2_xxs, f.sgu.qp, K, F, TOPK, R, @divExact(K, 256) * 66, null);
        const gc = try bits(&sc, a, got_c);
        const wc = try bits(&sc, a, want_c);
        for (0..R) |r| for (0..TOPK) |j| try testing.expectEqualSlices(u16, wc[(r * TOPK + j) * F ..][0..F], gc[(r * (TOPK + 1) + j) * F ..][0..F]);
        // all from the second cold bank (IQ3_XXS through DEQ_AT2) vs dsv41_moe_gu_gguf built for IQ3_XXS
        var twos: [E]u32 = @splat(2);
        const b2 = f.banks(try u32s(&sc, &twos, &.{E}), f.ident);
        const g2 = try bits(&sc, a, try hf.runUp(&sc, &b2, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts));
        const w2 = try bits(&sc, a, try dsv41.ggufMoeKernel(&sc, ggk3, &.{ x, f.cold2[0].w, f.cold2[1].w, f.sgu.w, f.sgu.s, f.sgu.s, flat_idx, flat_w, f.lim }, &.{ @intCast(R * (TOPK + 1)), F }, .bfloat16, .iq3_xxs, f.sgu.qp, K, F, TOPK, R, @divExact(K, 256) * 98, null));
        for (0..R) |r| for (0..TOPK) |j| try testing.expectEqualSlices(u16, w2[(r * TOPK + j) * F ..][0..F], g2[(r * (TOPK + 1) + j) * F ..][0..F]);
        // mixed over the three banks: each pick is its bank's call's, the shared slot the all-hot call's
        var mix: [E]u32 = undefined;
        for (&mix) |*v| v.* = rnd.uintLessThan(u32, 3);
        const bm = f.banks(try u32s(&sc, &mix, &.{E}), f.ident);
        const gm = try bits(&sc, a, try hf.runUp(&sc, &bm, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts));
        const gh = try bits(&sc, a, got_h);
        for (0..R) |r| for (0..TOPK + 1) |j| {
            const src = if (j == TOPK) gh else switch (mix[ids[r * TOPK + j]]) {
                0 => gh,
                1 => gc,
                else => g2,
            };
            try testing.expectEqualSlices(u16, src[(r * (TOPK + 1) + j) * F ..][0..F], gm[(r * (TOPK + 1) + j) * F ..][0..F]);
        };
    }
}

/// The composed chain over the same banks: each pick's down through its bank's gather (`gatherMm`: MLX's for mxfp4,
/// `gatherLinear` for ggml), rounded to bf16, summed over the picks in f32 in routed order with the shared expert's,
/// rounded, then the hc expand.
fn composedDown(sc: *dsv41.Scope, f: *const Fx, R: usize, act: A, ids: []const u32, mix: []const u32, x1: A, sp: *const dsv41.Split) !A {
    var rows: [6]A = undefined;
    for (0..R) |r| {
        var parts: [TOPK]A = undefined;
        for (0..TOPK) |j| {
            const e = ids[r * TOPK + j];
            const xa = try sc.reshape(try sc.slice(try sc.slice(act, 0, r, r + 1), 1, j, j + 1), &.{ 1, 1, 1, F });
            const ii = try u32s(sc, &.{e}, &.{ 1, 1 });
            const b = switch (mix[e]) {
                0 => bankMx4(f.hot_d),
                1 => f.cold[2],
                else => f.cold2[2],
            };
            parts[j] = try sc.astype(try sc.reshape(try dsv41.gatherMm(sc, xa, &b, none, ii, false), &.{ 1, K }), .float32);
        }
        var y = parts[0];
        for (parts[1..]) |p| y = try sc.add(y, p);
        const sx = try sc.reshape(try sc.slice(try sc.slice(act, 0, r, r + 1), 1, TOPK, TOPK + 1), &.{ 1, F });
        const sy = try sc.astype(try f.sdn.apply(sc, sx), .float32);
        rows[r] = try sc.astype(try sc.add(y, sy), .bfloat16);
    }
    return dsv41.hcExpand(sc, x1, try sc.concat(rows[0..R], 0), sp);
}

fn maxRel(x: []const f32, y: []const f32) f32 {
    var num: f32 = 0;
    var den: f32 = 0;
    for (x, y) |p, q| {
        num = @max(num, @abs(p - q));
        den = @max(den, @abs(q));
    }
    return num / @max(den, 1e-30);
}

test "dsv41 hybrid fused decode: down is moe_fp4's for hot picks bit for bit, the composed chain's within bf16 for picks mixed over a hot and two cold banks" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    const rnd = prng.random();
    const f = try Fx.init(&sc, a, rnd);
    const fp4 = try moe_fp4.build(LIM);
    defer fp4.deinit();
    const nc = moe_fp4.downCols(F, K, HC).?;
    for ([_]usize{ 1, 3 }) |R| {
        var ids: [6 * TOPK]u32 = undefined;
        const rt = try routes(&sc, rnd, R, &ids);
        const act = try floats(&sc, a, rnd, &.{ @intCast(R), TOPK + 1, F }, 0.5, .bfloat16);
        const x1 = try floats(&sc, a, rnd, &.{ @intCast(R), HC, K }, 0.5, .bfloat16);
        const sp: dsv41.Split = .{ .pre = none, .post = try floats(&sc, a, rnd, &.{ @intCast(R), HC }, 1.0, .float32), .comb = try floats(&sc, a, rnd, &.{ @intCast(R), HC, HC }, 0.5, .float32) };
        // all hot vs moe_fp4's down over a layer that holds the same bank
        var ly = std.mem.zeroes(dsv41.Layer);
        ly.experts.down = bankMx4(f.hot_d);
        ly.shared[2] = f.sdn;
        const want = (try moe_fp4.moeDown(&sc, fp4, &ly, act, rt.idx, x1, &sp)).?;
        const bh = f.banks(f.zeros, f.ident);
        const got = try hf.runDown(&sc, &bh, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp);
        try testing.expectEqualSlices(u16, try bits(&sc, a, want), try bits(&sc, a, got));
        // mixed vs the composed chain
        var mix: [E]u32 = undefined;
        for (&mix) |*v| v.* = rnd.uintLessThan(u32, 3);
        const mix_a = try u32s(&sc, &mix, &.{E});
        const bm = f.banks(mix_a, f.ident);
        const gm = try hostF32(&sc, a, try hf.runDown(&sc, &bm, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp));
        const ref = try hostF32(&sc, a, try composedDown(&sc, &f, R, act, ids[0 .. R * TOPK], &mix, x1, &sp));
        const d = maxRel(gm, ref);
        // The wrong rows (every expert one row on) must not pass.
        var shifted: [E]u32 = undefined;
        for (&shifted, 0..) |*v, i| v.* = @intCast((i + 1) % E);
        const bw = f.banks(mix_a, try u32s(&sc, &shifted, &.{E}));
        const d_bad = maxRel(try hostF32(&sc, a, try hf.runDown(&sc, &bw, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp)), ref);
        std.debug.print("dsv41 hybrid fused down ({d} rows): mixed vs composed max rel {e}; misrouted {e}\n", .{ R, d, d_bad });
        try testing.expect(d < 2e-2);
        try testing.expect(d_bad > 10 * d and d_bad > 5e-2);
    }
}

const Rev = struct { hot: [3]dsv41.Bank, cold: [3]dsv41.Bank, cold2: [3]dsv41.Bank, rows: A };

/// `f`'s banks with every expert stored at row E-1-id (MLX's take along the expert axis), and that row table.
fn reversed(sc: *dsv41.Scope, f: *const Fx) !Rev {
    var rv: [E]u32 = undefined;
    for (&rv, 0..) |*v, i| v.* = @intCast(E - 1 - i);
    const rows = try u32s(sc, &rv, &.{E});
    const flip = struct {
        fn bank(s: *dsv41.Scope, b: dsv41.Bank, r: A) !dsv41.Bank {
            var o = b;
            o.w = try s.take(b.w, r, 0);
            try mlx.check(mlx.mlx_array_eval(o.w));
            if (b.qp.mode != .gguf) {
                o.s = try s.take(b.s, r, 0);
                try mlx.check(mlx.mlx_array_eval(o.s));
            }
            return o;
        }
    };
    var out: Rev = undefined;
    out.rows = rows;
    const hot = [3]dsv41.Bank{ bankMx4(f.hot_g), bankMx4(f.hot_u), bankMx4(f.hot_d) };
    for (0..3) |p| {
        out.hot[p] = try flip.bank(sc, hot[p], rows);
        out.cold[p] = try flip.bank(sc, f.cold[p], rows);
        out.cold2[p] = try flip.bank(sc, f.cold2[p], rows);
    }
    return out;
}

test "dsv41 hybrid fused decode: reversed row tables, and IQ2_XXS as the second cold bank (the halves grid), give the same picks bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(37);
    const rnd = prng.random();
    const f = try Fx.init(&sc, a, rnd);
    const rv = try reversed(&sc, &f);
    const nc = moe_fp4.downCols(F, K, HC).?;
    for ([_]usize{ 1, 3 }) |R| {
        var ids: [6 * TOPK]u32 = undefined;
        const rt = try routes(&sc, rnd, R, &ids);
        const x = try floats(&sc, a, rnd, &.{ @intCast(R), K }, 0.5, .bfloat16);
        const act = try floats(&sc, a, rnd, &.{ @intCast(R), TOPK + 1, F }, 0.5, .bfloat16);
        const x1 = try floats(&sc, a, rnd, &.{ @intCast(R), HC, K }, 0.5, .bfloat16);
        const sp: dsv41.Split = .{ .pre = none, .post = try floats(&sc, a, rnd, &.{ @intCast(R), HC }, 1.0, .float32), .comb = try floats(&sc, a, rnd, &.{ @intCast(R), HC, HC }, 0.5, .float32) };
        var mix: [E]u32 = undefined;
        for (&mix) |*v| v.* = rnd.uintLessThan(u32, 3);
        // every bank present among the picks of the first row
        for (0..3) |k| mix[ids[k]] = @intCast(k);
        const mix_a = try u32s(&sc, &mix, &.{E});
        const b_id = f.banks(mix_a, f.ident);
        const up_id = try bits(&sc, a, try hf.runUp(&sc, &b_id, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts));
        const dn_id = try bits(&sc, a, try hf.runDown(&sc, &b_id, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp));
        // the same experts read from rows E-1-id: a kernel that read the id instead of `row_of` would differ
        var b_rv = f.banks(mix_a, rv.rows);
        b_rv.hot = rv.hot;
        b_rv.cold = rv.cold;
        b_rv.cold2 = rv.cold2;
        try testing.expectEqualSlices(u16, up_id, try bits(&sc, a, try hf.runUp(&sc, &b_rv, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts)));
        try testing.expectEqualSlices(u16, dn_id, try bits(&sc, a, try hf.runDown(&sc, &b_rv, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp)));
        // the two cold banks swapped: IQ3_XXS first (DEQ_AT), IQ2_XXS second (DEQ_AT2 over the halves grid)
        var sw: [E]u32 = undefined;
        for (&sw, mix) |*v, m| v.* = if (m == 0) 0 else 3 - m;
        var b_sw = f.banks(try u32s(&sc, &sw, &.{E}), f.ident);
        b_sw.cold = f.cold2;
        b_sw.cold2 = f.cold;
        try testing.expectEqualSlices(u16, up_id, try bits(&sc, a, try hf.runUp(&sc, &b_sw, .iq3_xxs, .iq2_xxs, R, K, F, TOPK, x, rt.idx, rt.wts)));
        try testing.expectEqualSlices(u16, dn_id, try bits(&sc, a, try hf.runDown(&sc, &b_sw, .iq3_xxs, .iq2_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp)));
    }
}

test "dsv41 hybrid fused decode: --dec-bw (PR #1138's layouts: row-adjacent down grid, word decode, one activation decode for gate and up) is bit-identical, rows 1-6, three banks" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    var ov = env.override(.MLX_SERVE_DSV41_DEC_BW, null);
    defer ov.restore();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(1138);
    const rnd = prng.random();
    const f = try Fx.init(&sc, a, rnd);
    const nc = moe_fp4.downCols(F, K, HC).?;
    for (1..7) |R| {
        var ids: [6 * TOPK]u32 = undefined;
        const rt = try routes(&sc, rnd, R, &ids);
        const x = try floats(&sc, a, rnd, &.{ @intCast(R), K }, 0.5, .bfloat16);
        const act = try floats(&sc, a, rnd, &.{ @intCast(R), TOPK + 1, F }, 0.5, .bfloat16);
        const x1 = try floats(&sc, a, rnd, &.{ @intCast(R), HC, K }, 0.5, .bfloat16);
        const sp: dsv41.Split = .{ .pre = none, .post = try floats(&sc, a, rnd, &.{ @intCast(R), HC }, 1.0, .float32), .comb = try floats(&sc, a, rnd, &.{ @intCast(R), HC, HC }, 0.5, .float32) };
        var mix: [E]u32 = undefined;
        for (&mix) |*v| v.* = rnd.uintLessThan(u32, 3);
        for (0..3) |k| mix[ids[k]] = @intCast(k);
        const b = f.banks(try u32s(&sc, &mix, &.{E}), f.ident);
        env.unset(.MLX_SERVE_DSV41_DEC_BW);
        const up0 = try bits(&sc, a, try hf.runUp(&sc, &b, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts));
        const dn0 = try bits(&sc, a, try hf.runDown(&sc, &b, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp));
        env.set(.MLX_SERVE_DSV41_DEC_BW, "1");
        const up1 = try bits(&sc, a, try hf.runUp(&sc, &b, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts));
        const dn1 = try bits(&sc, a, try hf.runDown(&sc, &b, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, act, rt.idx, x1, &sp));
        try testing.expectEqualSlices(u16, up0, up1);
        try testing.expectEqualSlices(u16, dn0, dn1);
    }
}

const RoutePat = enum { random, same_permuted, same_all, disjoint };

fn routesUpTo8(sc: *dsv41.Scope, rnd: std.Random, R: usize, mode: RoutePat, idx_out: []u32) !struct { idx: A, wts: A } {
    switch (mode) {
        .random => for (0..R) |r| {
            var pool: [E]u32 = undefined;
            for (&pool, 0..) |*v, i| v.* = @intCast(i);
            rnd.shuffle(u32, &pool);
            @memcpy(idx_out[r * TOPK ..][0..TOPK], pool[0..TOPK]);
        },
        .same_permuted => {
            const base = [_]u32{ 0, 2, 4, 6, 8, 10 };
            for (0..R) |r| {
                for (0..TOPK) |j| idx_out[r * TOPK + j] = base[(j + r) % TOPK];
            }
        },
        .same_all => {
            @memset(idx_out[0 .. R * TOPK], 3);
        },
        .disjoint => {
            for (0..R * TOPK) |i| idx_out[i] = @intCast(i % E);
        },
    }
    var w: [16 * TOPK]f32 = undefined;
    for (w[0 .. R * TOPK]) |*v| v.* = 0.05 + rnd.float(f32) * 0.4;
    return .{
        .idx = try u32s(sc, idx_out[0 .. R * TOPK], &.{ @intCast(R), TOPK }),
        .wts = try sc.keep(mlx.mlx_array_new_data(&w, &[_]c_int{ @intCast(R), TOPK }, 2, .float32)),
    };
}

test "dsv41 dec-hyb-dedup: bit-identical across R=1..16, all-hot/mixed/all-cold, BW 0/1, aliased rowof, permuted overlap, same-row duplicates, and 1-row independence" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const ov_bw = env.override(.MLX_SERVE_DSV41_DEC_BW, null);
    defer ov_bw.restore();
    const ov_dd = env.override(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, null);
    defer ov_dd.restore();
    const ov_eg = env.override(.MLX_SERVE_DSV41_EXACT_GROUP_VERIFY, "1");
    defer ov_eg.restore();
    const ov_dr = env.override(.MLX_SERVE_DSV41_DEC_ROWS, "8");
    defer ov_dr.restore();

    // Parser and R=1 / bounds guards
    try testing.expectEqual(@as(u8, 0), try hf.parseDedup("off"));
    try testing.expectEqual(@as(u8, 0), try hf.parseDedup("none"));
    try testing.expectEqual(@as(u8, 0), try hf.parseDedup("0"));
    try testing.expectEqual(hf.dedup_up_bit, try hf.parseDedup("up"));
    try testing.expectEqual(hf.dedup_down_bit, try hf.parseDedup("down"));
    try testing.expectEqual(hf.dedup_all_bits, try hf.parseDedup("1"));
    try testing.expectEqual(hf.dedup_all_bits, try hf.parseDedup("on"));
    try testing.expectEqual(hf.dedup_all_bits, try hf.parseDedup("all"));
    try testing.expectEqual(hf.dedup_all_bits, try hf.parseDedup("up+down"));
    try testing.expectError(error.InvalidDecHybDedup, hf.parseDedup("bogus"));

    env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1");
    try testing.expect(!hf.dedupUp(1, TOPK));
    try testing.expect(!hf.dedupDown(1, TOPK));
    for (2..17) |R| {
        try testing.expect(hf.dedupUp(R, TOPK));
        try testing.expect(hf.dedupDown(R, TOPK));
    }
    try testing.expect(!hf.dedupUp(16, 9)); // 144 > 128 falls back safely
    try testing.expect(!hf.dedupDown(16, 9));
    env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(20261124);
    const rnd = prng.random();
    const f = try Fx.init(&sc, a, rnd);
    const nc = moe_fp4.downCols(F, K, HC).?;

    // All-hot (cold=null -> hot-only PSO), mixed 3-bank, aliased rowof (e and e^1 share hot physical row, cold collides on rowof number), and all-cold (hot=null)
    var b_hot = f.banks(f.zeros, f.ident);
    b_hot.cold = null;
    b_hot.cold2 = null;

    var mix: [E]u32 = undefined;
    for (&mix, 0..) |*v, i| v.* = @intCast(i % 3); // 0=hot, 1=iq2, 2=iq3
    const b_mix = f.banks(try u32s(&sc, &mix, &.{E}), f.ident);

    // Aliased hot rowof: experts 0,1,2,3 -> hot row 2; experts 4,5 -> cold1 row 2 (same row number as hot, different bank!)
    var alias_bank = [_]u32{ 0, 0, 0, 0, 1, 1, 0, 2, 0, 0, 1, 2 };
    var alias_row = [_]u32{ 2, 2, 2, 2, 2, 2, 5, 2, 5, 7, 7, 5 };
    const b_alias = f.banks(try u32s(&sc, &alias_bank, &.{E}), try u32s(&sc, &alias_row, &.{E}));

    var b_cold = f.banks(f.ones, f.ident);
    b_cold.hot = null;

    const bank_cases = [_]struct { name: []const u8, b: hf.Banks }{
        .{ .name = "all-hot", .b = b_hot },
        .{ .name = "mixed-3bank", .b = b_mix },
        .{ .name = "aliased-rowof", .b = b_alias },
        .{ .name = "all-cold", .b = b_cold },
    };

    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |R| {
        const x = try floats(&sc, a, rnd, &.{ @intCast(R), K }, 0.5, .bfloat16);
        const x1 = try floats(&sc, a, rnd, &.{ @intCast(R), HC, K }, 0.5, .bfloat16);
        const sp: dsv41.Split = .{
            .pre = none,
            .post = try floats(&sc, a, rnd, &.{ @intCast(R), HC }, 1.0, .float32),
            .comb = try floats(&sc, a, rnd, &.{ @intCast(R), HC, HC }, 0.5, .float32),
        };
        const patterns: []const RoutePat = if (R == 2)
            &.{ .random, .same_permuted, .same_all, .disjoint }
        else
            &.{ .random, .same_permuted, .same_all };

        for (patterns) |pat| {
            var ids: [16 * TOPK]u32 = undefined;
            const rt = try routesUpTo8(&sc, rnd, R, pat, &ids);
            for (bank_cases) |bc| {
                for ([_]?[*:0]const u8{ null, "1" }) |bw_val| {
                    if (bw_val) |v| env.set(.MLX_SERVE_DSV41_DEC_BW, v) else env.unset(.MLX_SERVE_DSV41_DEC_BW);
                    env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);
                    const up_off_a = try hf.runUp(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts);
                    const dn_off_a = try hf.runDown(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, up_off_a, rt.idx, x1, &sp);
                    const up_off = try bits(&sc, a, up_off_a);
                    const dn_off = try bits(&sc, a, dn_off_a);

                    // Full dedup (up + down)
                    env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1");
                    const up_on_a = try hf.runUp(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts);
                    const dn_on_a = try hf.runDown(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, up_on_a, rt.idx, x1, &sp);
                    try testing.expectEqualSlices(u16, up_off, try bits(&sc, a, up_on_a));
                    try testing.expectEqualSlices(u16, dn_off, try bits(&sc, a, dn_on_a));

                    // Partial modes (`up` only, `down` only) at R=2, 6, 8 on all-hot & mixed
                    if ((R == 2 or R == 6 or R == 8) and bw_val != null and (std.mem.eql(u8, bc.name, "all-hot") or std.mem.eql(u8, bc.name, "mixed-3bank"))) {
                        for ([_][*:0]const u8{ "up", "down" }) |part| {
                            env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, part);
                            const up_p = try hf.runUp(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, K, F, TOPK, x, rt.idx, rt.wts);
                            const dn_p = try hf.runDown(&sc, &bc.b, .iq2_xxs, .iq3_xxs, R, F, K, TOPK, HC, nc, up_p, rt.idx, x1, &sp);
                            try testing.expectEqualSlices(u16, up_off, try bits(&sc, a, up_p));
                            try testing.expectEqualSlices(u16, dn_off, try bits(&sc, a, dn_p));
                        }
                    }

                    // Independent R=1 row parity check (decodeMoe) on random pattern at every R=2..8
                    if (R >= 2 and pat == .random and bw_val != null and (std.mem.eql(u8, bc.name, "all-hot") or std.mem.eql(u8, bc.name, "aliased-rowof"))) {
                        env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1");
                        const moe_on = (try hf.decodeMoe(&sc, &bc.b, x, rt.idx, rt.wts, x1, &sp)).?;
                        const moe_bits = try bits(&sc, a, moe_on);
                        const row_stride = HC * K;
                        for (0..R) |r| {
                            const xr = try sc.slice(x, 0, r, r + 1);
                            const ir = try sc.slice(rt.idx, 0, r, r + 1);
                            const wr = try sc.slice(rt.wts, 0, r, r + 1);
                            const x1r = try sc.slice(x1, 0, r, r + 1);
                            const spr: dsv41.Split = .{
                                .pre = none,
                                .post = try sc.slice(sp.post, 0, r, r + 1),
                                .comb = try sc.slice(sp.comb, 0, r, r + 1),
                            };
                            const one = (try hf.decodeMoe(&sc, &bc.b, xr, ir, wr, x1r, &spr)).?;
                            const ob = try bits(&sc, a, one);
                            try testing.expectEqualSlices(u16, ob, moe_bits[r * row_stride ..][0..row_stride]);
                        }
                    }
                }
            }
        }
    }
}

/// Build an [R, 6] routing table with exactly `distinct` unique experts in `0..E_pool-1`,
/// keeping every row's 6 picks distinct (exact real DeepSeek-V4.1 top-6 invariant).
fn makeSkewedRoutes(rnd: std.Random, R: usize, distinct: usize, out: []u32) void {
    std.debug.assert(distinct >= TOPK and distinct <= R * TOPK);
    // Row 0 takes experts 0..5. Each subsequent row introduces new experts up to `distinct`,
    // filling remaining slots from earlier hot experts (simulating Zipf/local coding collisions).
    var next_new: usize = TOPK;
    for (0..TOPK) |j| out[j] = @intCast(j);
    const extra_needed = distinct - TOPK;
    for (1..R) |r| {
        const rows_left = R - r;
        const rem_new = distinct - next_new;
        const add_here = (rem_new + rows_left - 1) / rows_left;
        var row_ids: [TOPK]u32 = undefined;
        var k: usize = 0;
        while (k < add_here and k < TOPK) : (k += 1) {
            row_ids[k] = @intCast(next_new);
            next_new += 1;
        }
        // Fill remaining slots with distinct colliding hot experts from 0..next_new-add_here-1
        const pool_hi = next_new - add_here;
        var c: usize = 0;
        while (k < TOPK) : (k += 1) {
            row_ids[k] = @intCast((r * 2 + c) % pool_hi);
            c += 1;
        }
        _ = extra_needed;
        rnd.shuffle(u32, &row_ids);
        @memcpy(out[r * TOPK ..][0..TOPK], &row_ids);
    }
}

test "dsv41 dec-hyb-dedup: release-shape R=1..8 bit-identity and verify microbench (DSV41_BENCH_HYB_DEDUP=1)" {
    if (std.c.getenv("DSV41_BENCH_HYB_DEDUP") == null or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const ov_bw = env.override(.MLX_SERVE_DSV41_DEC_BW, "1");
    defer ov_bw.restore();
    const ov_dd = env.override(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, null);
    defer ov_dd.restore();

    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc0 = dsv41.Scope.init(gpa, s);
    defer sc0.deinit();
    var prng = std.Random.DefaultPrng.init(0x512d);
    const rnd = prng.random();

    const RK: c_int = 5120;
    const RF: c_int = 2304;
    const RE: c_int = 48; // 48 all-hot MXFP4 experts (~902 MiB) covers up to 100% disjoint R=8 (48 picks)
    const nc = moe_fp4.downCols(@intCast(RF), @intCast(RK), HC).?;

    // Build 48 all-hot release-shape MXFP4 experts + MXFP8 shared expert
    const makeRelMx4 = struct {
        fn build(sc: *dsv41.Scope, alloc: std.mem.Allocator, r: std.Random, e_n: c_int, out_d: c_int, in_d: c_int) !dsv41.Bank {
            const wb = try host(alloc, r, @intCast(e_n * out_d * @divExact(in_d, 8) * 4), .bytes);
            defer alloc.free(wb);
            const sb = try host(alloc, r, @intCast(e_n * out_d * @divExact(in_d, 32)), .e8m0);
            defer alloc.free(sb);
            return .{
                .w = try arr(sc, wb, &.{ e_n, out_d, @divExact(in_d, 8) }, .uint32),
                .s = try arr(sc, sb, &.{ e_n, out_d, @divExact(in_d, 32) }, .uint8),
                .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 },
            };
        }
    }.build;

    const hot_g = try makeRelMx4(&sc0, gpa, rnd, RE, RF, RK);
    const hot_u = try makeRelMx4(&sc0, gpa, rnd, RE, RF, RK);
    const hot_d = try makeRelMx4(&sc0, gpa, rnd, RE, RK, RF);
    const sgu = try mx8(&sc0, gpa, rnd, 2 * RF, RK);
    const sdn = try mx8(&sc0, gpa, rnd, RK, RF);

    var bank_zeros: [48]u32 = @splat(0);
    var row_shuf: [48]u32 = undefined;
    for (&row_shuf, 0..) |*v, i| v.* = @intCast(i);
    rnd.shuffle(u32, &row_shuf);

    const b: hf.Banks = .{
        .hot = .{ hot_g, hot_u, hot_d },
        .cold = null,
        .cold2 = null,
        .bank_of = try u32s(&sc0, &bank_zeros, &.{RE}),
        .row_of = try u32s(&sc0, &row_shuf, &.{RE}),
        .shared_gu = sgu,
        .shared_dn = sdn,
        .lim = try sc0.keep(mlx.mlx_array_new_data(&[_]f32{LIM}, &[_]c_int{1}, 1, .float32)),
        .dummy_u8 = try sc0.keep(mlx.mlx_array_new_data(&@as([16]u8, @splat(0)), &[_]c_int{16}, 1, .uint8)),
        .dummy_u32 = try sc0.keep(mlx.mlx_array_new_data(&@as([16]u32, @splat(0)), &[_]c_int{16}, 1, .uint32)),
    };

    const Case = struct { R: usize, distinct: usize, label: []const u8 };
    const cases = [_]Case{
        .{ .R = 1, .distinct = 6, .label = "R1-ctrl" },
        .{ .R = 2, .distinct = 10, .label = "R2-med" },
        .{ .R = 3, .distinct = 13, .label = "R3-med" },
        .{ .R = 4, .distinct = 16, .label = "R4-med" },
        .{ .R = 5, .distinct = 19, .label = "R5-med" },
        .{ .R = 6, .distinct = 20, .label = "R6-hi" },
        .{ .R = 6, .distinct = 24, .label = "R6-med" },
        .{ .R = 6, .distinct = 28, .label = "R6-lo" },
        .{ .R = 6, .distinct = 36, .label = "R6-0ov" },
        .{ .R = 7, .distinct = 25, .label = "R7-med" },
        .{ .R = 8, .distinct = 24, .label = "R8-hi" },
        .{ .R = 8, .distinct = 28, .label = "R8-med" },
        .{ .R = 8, .distinct = 36, .label = "R8-lo" },
        .{ .R = 8, .distinct = 48, .label = "R8-0ov" },
    };

    std.debug.print("\n[hyb-dedup-bench] release shape K=5120 F=2304 TOPK=6 HC=4 NC=4 all-hot E=48 BW=1 (7 paired A/B/B/A reps)\n", .{});
    std.debug.print("case       R  uniq  rep%   up_off   up_on   up_x   dn_off   dn_on   dn_x  tot_off  tot_on  tot_x  40L_off  40L_on   40L_d  peak_dB  diffs\n", .{});

    const reps: usize = 7;
    for (cases) |cs| {
        var sc = dsv41.Scope.init(gpa, s);
        defer sc.deinit();
        var ids: [8 * TOPK]u32 = undefined;
        makeSkewedRoutes(rnd, cs.R, cs.distinct, ids[0 .. cs.R * TOPK]);
        var wv: [8 * TOPK]f32 = undefined;
        for (wv[0 .. cs.R * TOPK]) |*v| v.* = 0.08 + rnd.float(f32) * 0.25;
        const idx = try u32s(&sc, ids[0 .. cs.R * TOPK], &.{ @intCast(cs.R), TOPK });
        const wts = try sc.keep(mlx.mlx_array_new_data(&wv, &[_]c_int{ @intCast(cs.R), TOPK }, 2, .float32));
        const x = try floats(&sc, a, rnd, &.{ @intCast(cs.R), RK }, 0.5, .bfloat16);
        const x1 = try floats(&sc, a, rnd, &.{ @intCast(cs.R), HC, RK }, 0.5, .bfloat16);
        const sp: dsv41.Split = .{
            .pre = none,
            .post = try floats(&sc, a, rnd, &.{ @intCast(cs.R), HC }, 1.0, .float32),
            .comb = try floats(&sc, a, rnd, &.{ @intCast(cs.R), HC, HC }, 0.5, .float32),
        };

        // 1. Exact bit-identity check before timing
        env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);
        const up_off_a = try hf.runUp(&sc, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RK), @intCast(RF), TOPK, x, idx, wts);
        const dn_off_a = try hf.runDown(&sc, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RF), @intCast(RK), TOPK, HC, nc, up_off_a, idx, x1, &sp);
        env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1");
        const up_on_a = try hf.runUp(&sc, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RK), @intCast(RF), TOPK, x, idx, wts);
        const dn_on_a = try hf.runDown(&sc, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RF), @intCast(RK), TOPK, HC, nc, up_on_a, idx, x1, &sp);

        const b_up_off = try bits(&sc, gpa, up_off_a);
        defer gpa.free(b_up_off);
        const b_up_on = try bits(&sc, gpa, up_on_a);
        defer gpa.free(b_up_on);
        const b_dn_off = try bits(&sc, gpa, dn_off_a);
        defer gpa.free(b_dn_off);
        const b_dn_on = try bits(&sc, gpa, dn_on_a);
        defer gpa.free(b_dn_on);

        var diffs: usize = 0;
        for (b_up_off, b_up_on) |p, q| if (p != q) { diffs += 1; };
        for (b_dn_off, b_dn_on) |p, q| if (p != q) { diffs += 1; };
        try testing.expectEqual(@as(usize, 0), diffs);

        // 2. Warmup both arms (3 pairs)
        for (0..3) |_| {
            for ([_]?[*:0]const u8{ null, "1" }) |dd| {
                if (dd) |v| env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, v) else env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);
                var ts = dsv41.Scope.init(gpa, s);
                defer ts.deinit();
                const u = try hf.runUp(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RK), @intCast(RF), TOPK, x, idx, wts);
                const d = try hf.runDown(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RF), @intCast(RK), TOPK, HC, nc, u, idx, x1, &sp);
                try mlx.check(mlx.mlx_array_eval(d));
                try mlx.check(mlx.mlx_synchronize(s));
            }
        }

        // 3. Measure peak memory delta + paired A/B/B/A timings for up, down, and total
        var peak_off: usize = 0;
        var peak_on: usize = 0;
        for (0..2) |arm| {
            if (arm == 1) env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1") else env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);
            try mlx.check(mlx.mlx_synchronize(s));
            try mlx.check(mlx.mlx_reset_peak_memory());
            var ts = dsv41.Scope.init(gpa, s);
            defer ts.deinit();
            const u = try hf.runUp(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RK), @intCast(RF), TOPK, x, idx, wts);
            const d = try hf.runDown(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RF), @intCast(RK), TOPK, HC, nc, u, idx, x1, &sp);
            try mlx.check(mlx.mlx_array_eval(d));
            try mlx.check(mlx.mlx_synchronize(s));
            if (arm == 0) try mlx.check(mlx.mlx_get_peak_memory(&peak_off)) else try mlx.check(mlx.mlx_get_peak_memory(&peak_on));
        }

        var t_up: [2][reps]f64 = undefined;
        var t_dn: [2][reps]f64 = undefined;
        var t_tot: [2][reps]f64 = undefined;
        for (0..reps) |rep| {
            const order: [2]usize = if ((rep & 1) == 0) .{ 0, 1 } else .{ 1, 0 };
            for (order) |arm| {
                if (arm == 1) env.set(.MLX_SERVE_DSV41_DEC_HYB_DEDUP, "1") else env.unset(.MLX_SERVE_DSV41_DEC_HYB_DEDUP);
                // Time up alone
                {
                    var ts = dsv41.Scope.init(gpa, s);
                    defer ts.deinit();
                    const t0 = std.Io.Timestamp.now(testing.io, .boot);
                    const u = try hf.runUp(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RK), @intCast(RF), TOPK, x, idx, wts);
                    try mlx.check(mlx.mlx_array_eval(u));
                    try mlx.check(mlx.mlx_synchronize(s));
                    t_up[arm][rep] = @as(f64, @floatFromInt(t0.untilNow(testing.io, .boot).nanoseconds)) / 1e6;
                }
                // Time down alone (over pre-evaluated up_off_a)
                {
                    var ts = dsv41.Scope.init(gpa, s);
                    defer ts.deinit();
                    const t0 = std.Io.Timestamp.now(testing.io, .boot);
                    const d = try hf.runDown(&ts, &b, .iq2_xxs, .iq2_xxs, cs.R, @intCast(RF), @intCast(RK), TOPK, HC, nc, up_off_a, idx, x1, &sp);
                    try mlx.check(mlx.mlx_array_eval(d));
                    try mlx.check(mlx.mlx_synchronize(s));
                    t_dn[arm][rep] = @as(f64, @floatFromInt(t0.untilNow(testing.io, .boot).nanoseconds)) / 1e6;
                }
                // Time combined decodeMoe (up + down in one eval)
                {
                    var ts = dsv41.Scope.init(gpa, s);
                    defer ts.deinit();
                    const t0 = std.Io.Timestamp.now(testing.io, .boot);
                    const y = (try hf.decodeMoe(&ts, &b, x, idx, wts, x1, &sp)).?;
                    try mlx.check(mlx.mlx_array_eval(y));
                    try mlx.check(mlx.mlx_synchronize(s));
                    t_tot[arm][rep] = @as(f64, @floatFromInt(t0.untilNow(testing.io, .boot).nanoseconds)) / 1e6;
                }
            }
        }
        for (0..2) |arm| {
            std.mem.sort(f64, &t_up[arm], {}, std.sort.asc(f64));
            std.mem.sort(f64, &t_dn[arm], {}, std.sort.asc(f64));
            std.mem.sort(f64, &t_tot[arm], {}, std.sort.asc(f64));
        }
        const m = reps / 2;
        const rep_pct = 100.0 * @as(f64, @floatFromInt(cs.R * TOPK - cs.distinct)) / @as(f64, @floatFromInt(cs.R * TOPK));
        const peak_d: i64 = @as(i64, @intCast(peak_on)) - @as(i64, @intCast(peak_off));
        std.debug.print("{s:<9}  {d}  {d:>4}  {d:>4.1}%  {d:>6.3}  {d:>6.3}  {d:>5.2}x  {d:>6.3}  {d:>6.3}  {d:>5.2}x  {d:>7.3}  {d:>6.3}  {d:>5.2}x  {d:>7.2}  {d:>6.2}  {d:>6.2}  {d:>7}  {d:>5}\n", .{
            cs.label,
            cs.R,
            cs.distinct,
            rep_pct,
            t_up[0][m],
            t_up[1][m],
            t_up[0][m] / t_up[1][m],
            t_dn[0][m],
            t_dn[1][m],
            t_dn[0][m] / t_dn[1][m],
            t_tot[0][m],
            t_tot[1][m],
            t_tot[0][m] / t_tot[1][m],
            t_tot[0][m] * 40.0,
            t_tot[1][m] * 40.0,
            (t_tot[1][m] - t_tot[0][m]) * 40.0,
            peak_d,
            diffs,
        });
    }
}
