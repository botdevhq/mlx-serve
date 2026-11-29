//! The draft lane's verify, row-exact: a verify of rows `[t1, drafts]` whose every row has the bits a serial decode step
//! of that row computes, so the drafted output is the non-drafted greedy output token for token. MLX's own product of
//! several rows is another kernel than its one-row `qmv_fast` (`qmv_wide`, the matrix units), with other sums; so a
//! projection of several rows runs `glm_moe_dsa_vqmv` (the rows in one launch, the weight read once, each row
//! `qmv_fast`'s expressions: header_dec_qmv4) where it serves the shape (4-bit affine at group 64, H a multiple of 512,
//! N of 8, 2 to 6 rows, x and the scales in one float dtype), and otherwise each row on its own (MLX's one-row product,
//! the serial step's call). Everything else with no weight is per row in `graph.forwardRows` (the attention, the
//! indexer's selection, the router, the routed and shared experts on the fused route), or row-independent by
//! construction (the norms, the rope, elementwise ops).

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const sdk = @import("sdk");
const ops = @import("rt/streamed/ops.zig");
const glm = @import("glm_moe_dsa.zig");
const trunk = @import("trunk_kernels.zig");

const G = ops.MlxOps;
const T = G.T;

/// Launches and row-by-row fallbacks over the process (the request's line and the tests read them).
pub var launched: u64 = 0;
pub var rowwise: u64 = 0;

/// Fused input attention projection results (`q_a + kv_a(lat,pe) [+ wk + wp]` in ONE launch).
pub const InResult = struct { qa: T, lat: T, pe: T, wk: ?T = null, wp: ?T = null };

/// Fused `q_b [+ wq_b]` results scattered directly into contiguous layouts (`q_nope_rm [K, heads, nope]`,
/// `q_pe_hm [1, heads, K, rope]`, `iq_hm [1, iheads, K, ihd]`).
pub const QbResult = struct { q_nope_rm: T, q_pe_hm: T, iq_hm: ?T = null };

/// The verify's projections: the trunk set's `glm_moe_dsa_vqmv` / `_in` / `_qb` (null: every projection row by row).
pub const RowExact = struct {
    bound: ?*const trunk.Bound = null,

    /// `x` has several rows on its second-to-last axis (a verify's projection input).
    pub fn multiRow(g: *G, x: T) bool {
        const s = g.shapeOf(x);
        return s.n >= 2 and s.dim(-2) > 1;
    }

    /// `x @ w.T` (`transpose`) or `x @ w` of an affine weight at `bits` (0: dense `w`), optionally fusing exact
    /// residual add `res + y` into `glm_moe_dsa_vqmv` when `res != null` (TG=256 SRAM, zero xprep).
    pub fn projectAdd(re: *const RowExact, g: *G, x: T, res: ?T, w: T, s: T, b: T, bits: u32, transpose: bool) !T {
        if (re.bound) |bd| if (try kernelServes(g, x, w, s, b, bits, transpose)) {
            const sx = g.shapeOf(x);
            const rows: u32 = @intCast(sx.dim(0));
            const h: u32 = @intCast(sx.dim(1));
            const n: u32 = @intCast(g.shapeOf(w).dim(0));
            const dt = g.dtypeOf(x);
            const has_res: i32 = if (res != null) 1 else 0;
            const params = [8]i32{ @intCast(h), @intCast(n), has_res, 0, 0, 0, 0, 0 };
            const pa = try g.hostArray(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            const cfg = trunk.vqmvLaunch(rows, n, dt);
            var outs: [1]mlx.mlx_array = undefined;
            try bd.apply(.glm_moe_dsa_vqmv, &.{ x, res orelse x, w, s, b, pa }, &cfg, &outs);
            launched +%= 1;
            return g.adopt(outs[0]);
        };
        rowwise +%= 1;
        const y = try perRow(g, x, w, s, b, bits, transpose);
        return if (res) |r| g.add(r, y) else y;
    }

    /// `x @ w.T` (`transpose`) or `x @ w` of an affine weight at `bits` (0: dense `w`), every row as its own one-row
    /// product computes it.
    pub fn project(re: *const RowExact, g: *G, x: T, w: T, s: T, b: T, bits: u32, transpose: bool) !T {
        return re.projectAdd(g, x, null, w, s, b, bits, transpose);
    }

    /// Fused `q_a + kv_a(lat, pe) [+ wk + wp]` in ONE launch using TG=256 SRAM (zero xprep, zero hidden slice copies).
    pub fn projectIn(re: *const RowExact, g: *G, x: T, qa: anytype, kva: anytype, wk_opt: anytype, wp_opt: anytype, kv_lora: u32, rope_dim: u32) !?InResult {
        const bd = re.bound orelse return null;
        if (!(try kernelServes(g, x, qa.w, qa.s, qa.b, qa.bits, true))) return null;
        if (!(try kernelServes(g, x, kva.w, kva.s, kva.b, kva.bits, true))) return null;
        if (kv_lora % 2 != 0 or rope_dim % 2 != 0) return null;
        const n_qa: u32 = @intCast(g.shapeOf(qa.w).dim(0));
        const n_kva: u32 = @intCast(g.shapeOf(kva.w).dim(0));
        if (n_kva != kv_lora + rope_dim) return null;
        const has_idx = wk_opt != null and wp_opt != null;
        var n_wk: u32 = 0;
        var n_wp: u32 = 0;
        if (has_idx) {
            const wk = wk_opt.?;
            const wp = wp_opt.?;
            if (!(try kernelServes(g, x, wk.w, wk.s, wk.b, wk.bits, true))) return null;
            if (!(try kernelServes(g, x, wp.w, wp.s, wp.b, wp.bits, true))) return null;
            n_wk = @intCast(g.shapeOf(wk.w).dim(0));
            n_wp = @intCast(g.shapeOf(wp.w).dim(0));
        }
        const sx = g.shapeOf(x);
        const rows: u32 = @intCast(sx.dim(0));
        const h: u32 = @intCast(sx.dim(1));
        const dt = g.dtypeOf(x);
        const params = [8]i32{ @intCast(h), @intCast(n_qa), @intCast(kv_lora), @intCast(rope_dim), @intCast(n_wk), @intCast(n_wp), if (has_idx) 1 else 0, 0 };
        const pa = try g.hostArray(std.mem.sliceAsBytes(&params), &.{8}, .int32);
        const cfg = trunk.vqmvInLaunch(rows, n_qa, kv_lora, rope_dim, n_wk, n_wp, has_idx, dt);
        const wk_w = if (has_idx) wk_opt.?.w else qa.w;
        const wk_s = if (has_idx) wk_opt.?.s else qa.s;
        const wk_b = if (has_idx) wk_opt.?.b else qa.b;
        const wp_w = if (has_idx) wp_opt.?.w else qa.w;
        const wp_s = if (has_idx) wp_opt.?.s else qa.s;
        const wp_b = if (has_idx) wp_opt.?.b else qa.b;
        var outs: [5]mlx.mlx_array = undefined;
        try bd.apply(.glm_moe_dsa_vqmv_in, &.{ x, qa.w, qa.s, qa.b, kva.w, kva.s, kva.b, wk_w, wk_s, wk_b, wp_w, wp_s, wp_b, pa }, &cfg, &outs);
        launched +%= 1;
        const out_qa = try g.adopt(outs[0]);
        const out_lat = try g.adopt(outs[1]);
        const out_pe = try g.adopt(outs[2]);
        const out_wk = try g.adopt(outs[3]);
        const out_wp = try g.adopt(outs[4]);
        return .{ .qa = out_qa, .lat = out_lat, .pe = out_pe, .wk = if (has_idx) out_wk else null, .wp = if (has_idx) out_wp else null };
    }

    /// Fused `q_b [+ wq_b]` in ONE launch using TG=256 SRAM, scattering directly into contiguous
    /// `q_nope [K, heads, nope]`, `q_pe [1, heads, K, rope]`, and `iq [1, iheads, K, ihd]`.
    pub fn projectQb(re: *const RowExact, g: *G, qr: T, qb: anytype, wqb_opt: anytype, heads: u32, nope: u32, rope: u32, iheads: u32, ihd: u32) !?QbResult {
        const bd = re.bound orelse return null;
        if (!(try kernelServes(g, qr, qb.w, qb.s, qb.b, qb.bits, true))) return null;
        if (nope % 2 != 0 or rope % 2 != 0 or @as(u32, @intCast(g.shapeOf(qb.w).dim(0))) != heads * (nope + rope)) return null;
        const has_idx = wqb_opt != null;
        if (has_idx) {
            const wqb = wqb_opt.?;
            if (!(try kernelServes(g, qr, wqb.w, wqb.s, wqb.b, wqb.bits, true))) return null;
            if (ihd % 2 != 0 or @as(u32, @intCast(g.shapeOf(wqb.w).dim(0))) != iheads * ihd) return null;
        }
        const sx = g.shapeOf(qr);
        const rows: u32 = @intCast(sx.dim(0));
        const h: u32 = @intCast(sx.dim(1));
        const dt = g.dtypeOf(qr);
        const params = [8]i32{ @intCast(h), @intCast(heads), @intCast(nope), @intCast(rope), @intCast(iheads), @intCast(ihd), if (has_idx) 1 else 0, 0 };
        const pa = try g.hostArray(std.mem.sliceAsBytes(&params), &.{8}, .int32);
        const cfg = trunk.vqmvQbLaunch(rows, heads, nope, rope, iheads, ihd, has_idx, dt);
        const wqb_w = if (has_idx) wqb_opt.?.w else qb.w;
        const wqb_s = if (has_idx) wqb_opt.?.s else qb.s;
        const wqb_b = if (has_idx) wqb_opt.?.b else qb.b;
        var outs: [3]mlx.mlx_array = undefined;
        try bd.apply(.glm_moe_dsa_vqmv_qb, &.{ qr, qb.w, qb.s, qb.b, wqb_w, wqb_s, wqb_b, pa }, &cfg, &outs);
        launched +%= 1;
        const out_qn = try g.adopt(outs[0]);
        const out_qp = try g.adopt(outs[1]);
        const out_iq = try g.adopt(outs[2]);
        return .{ .q_nope_rm = out_qn, .q_pe_hm = out_qp, .iq_hm = if (has_idx) out_iq else null };
    }

    /// 3D batched multi-head 4-bit affine projection (`embed_q`, `unembed_out`) reading each head's weights ONCE
    /// across `rows = 1..8` rows, bit-identical to MLX's 1-row `quantizedMatmul`.
    /// `in_rm == false`: `x` is `[1, B, rows, H]`; `in_rm == true`: `x` is `[rows, B, H]` (or `[rows, B, 1, H]`).
    /// `out_rm == true`: output is `[rows, B, N]`; `out_rm == false`: output is `[1, B, rows, N]`.
    pub fn project3d(re: *const RowExact, g: *G, x: T, w: T, s: T, b: T, bits: u32, rows: u32, heads: u32, h: u32, n: u32, in_rm: bool, out_rm: bool) !?T {
        const bd = re.bound orelse return null;
        if (bits != 4 or glm.group_size != 64) return null;
        if (!trunk.registersVerify3d(rows) or h % 64 != 0 or n % 8 != 0) return null;
        const dt = g.dtypeOf(x);
        if (dt != .bfloat16 and dt != .float16) return null;
        if (g.dtypeOf(w) != .uint32 or g.dtypeOf(s) != dt or g.dtypeOf(b) != dt) return null;
        const sw = g.shapeOf(w);
        if (sw.n != 3 or sw.dim(0) != @as(c_int, @intCast(heads)) or sw.dim(1) != @as(c_int, @intCast(n)) or sw.dim(2) * 8 != @as(c_int, @intCast(h))) return null;
        const params = [8]i32{ @intCast(h), @intCast(n), @intCast(heads), if (in_rm) 1 else 0, if (out_rm) 1 else 0, 0, 0, 0 };
        const pa = try g.hostArray(std.mem.sliceAsBytes(&params), &.{8}, .int32);
        const cfg = trunk.vqmv3dLaunch(rows, heads, n, out_rm, dt);
        var outs: [1]mlx.mlx_array = undefined;
        try bd.apply(.glm_moe_dsa_vqmv3d, &.{ x, w, s, b, pa }, &cfg, &outs);
        launched +%= 1;
        return try g.adopt(outs[0]);
    }

    fn kernelServes(g: *G, x: T, w: T, s: T, b: T, bits: u32, transpose: bool) !bool {
        if (bits != 4 or !transpose or glm.group_size != 64) return false;
        const sx = g.shapeOf(x);
        const sw = g.shapeOf(w);
        if (sx.n != 2 or sw.n != 2 or g.shapeOf(s).n != 2) return false;
        const h = sx.dim(1);
        const n = sw.dim(0);
        if (!trunk.registersVerify(@intCast(sx.dim(0))) or @mod(h, 512) != 0 or @mod(n, 8) != 0 or sw.dim(1) * 8 != h) return false;
        const dt = g.dtypeOf(x);
        if (dt != .bfloat16 and dt != .float16) return false;
        return g.dtypeOf(w) == .uint32 and g.dtypeOf(s) == dt and g.dtypeOf(b) == dt;
    }
};

/// Each row of `x` (its second-to-last axis) through its own product, the rows put back in order.
pub fn perRow(g: *G, x: T, w: T, s: T, b: T, bits: u32, transpose: bool) !T {
    const sh = g.shapeOf(x);
    const rows: usize = @intCast(sh.dim(-2));
    var parts: [16]T = undefined;
    std.debug.assert(rows <= parts.len);
    var start: [ops.max_dims]c_int = @splat(0);
    var stop: [ops.max_dims]c_int = undefined;
    const strides: [ops.max_dims]c_int = @splat(1);
    @memcpy(stop[0..sh.n], sh.slice());
    for (parts[0..rows], 0..) |*p, i| {
        start[sh.n - 2] = @intCast(i);
        stop[sh.n - 2] = @intCast(i + 1);
        const xi = try g.slice(x, start[0..sh.n], stop[0..sh.n], strides[0..sh.n]);
        p.* = if (bits == 0)
            try g.matmul(xi, if (transpose) try g.transpose(w) else w)
        else
            try g.quantizedMatmul(xi, w, s, b, transpose, bits, glm.group_size, .affine);
    }
    return g.concat(parts[0..rows], @intCast(sh.n - 2));
}

const testing = std.testing;

fn bf16Bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

test "glm verify rows: glm_moe_dsa_vqmv's rows equal MLX's one-row product of each row bit for bit at GLM-5.3's projection shapes, 2 to 6 rows; its time against the rows one by one" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    var g = try G.init(a, s);
    defer g.deinit();
    const re: RowExact = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(0x7e51);
    const r = prng.random();
    // (N, H): q_a, q_b, kv_a, indexer wq_b / wk / weights_proj, o, the shared expert's gate and down, the dense MLP's
    // up and down, the head; and a small one.
    const shapes = [_][2]u32{ .{ 2048, 6144 }, .{ 12288, 2048 }, .{ 576, 6144 }, .{ 4096, 2048 }, .{ 128, 6144 }, .{ 32, 6144 }, .{ 6144, 16384 }, .{ 2048, 6144 }, .{ 6144, 2048 }, .{ 12288, 6144 }, .{ 6144, 12288 }, .{ 154880, 6144 }, .{ 8, 512 } };
    var checked: u64 = 0;
    var differ: u64 = 0;
    for (shapes) |sh| {
        const n = sh[0];
        const h = sh[1];
        const m0 = g.mark();
        defer g.resetTo(m0);
        const wb = try a.alloc(u32, @as(usize, n) * h / 8);
        defer a.free(wb);
        r.bytes(std.mem.sliceAsBytes(wb));
        const sb = try a.alloc(u16, @as(usize, n) * h / 64);
        defer a.free(sb);
        const bb = try a.alloc(u16, sb.len);
        defer a.free(bb);
        for (sb, bb) |*x, *y| {
            const sc = 0.004 * (0.75 + 0.5 * r.float(f32));
            x.* = bf16Bits(sc);
            y.* = bf16Bits(-7.5 * sc * (0.75 + 0.5 * r.float(f32)));
        }
        const w = try g.hostArray(std.mem.sliceAsBytes(wb), &.{ @intCast(n), @intCast(h / 8) }, .uint32);
        const sa = try g.hostArray(std.mem.sliceAsBytes(sb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
        const ba = try g.hostArray(std.mem.sliceAsBytes(bb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
        try g.evalAll(&.{ w, sa, ba });
        for (2..9) |rows| {
            const m1 = g.mark();
            defer g.resetTo(m1);
            const xb = try a.alloc(u16, rows * h);
            defer a.free(xb);
            for (xb) |*x| x.* = bf16Bits((r.float(f32) * 2 - 1) * 2);
            const x = try g.hostArray(std.mem.sliceAsBytes(xb), &.{ @intCast(rows), @intCast(h) }, .bfloat16);
            try g.evalAll(&.{x});
            const got = try re.project(&g, x, w, sa, ba, 4, true);
            const want = try perRow(&g, x, w, sa, ba, 4, true);
            try g.evalAll(&.{ got, want });
            const gb = try g.hostBytes(got);
            const wbytes = try g.hostBytes(want);
            try testing.expectEqual(wbytes.len, gb.len);
            const gv = std.mem.bytesAsSlice(u16, gb);
            const wv = std.mem.bytesAsSlice(u16, wbytes);
            var d1: u64 = 0;
            var first: usize = gv.len;
            for (gv, wv, 0..) |p, q, j| if (p != q) {
                d1 += 1;
                if (first == gv.len) first = j;
            };
            if (d1 > 0) std.debug.print("GLM-VQMV differ N {d} H {d} rows {d}: {d} of {d}, first at row {d} col {d}: {x} vs {x}\n", .{ n, h, rows, d1, gv.len, first / n, first % n, gv[first], wv[first] });
            differ += d1;
            checked += gv.len;
            // Time: the launch against the rows one by one, each over 8 evaluations after a warm-up.
            if (h >= 2048 and (rows == 2 or rows == 4)) {
                var us: [2]f64 = undefined;
                for (0..2) |arm| {
                    var best: u64 = std.math.maxInt(u64);
                    for (0..9) |it| {
                        const m2 = g.mark();
                        defer g.resetTo(m2);
                        const t0 = std.Io.Timestamp.now(testing.io, .awake);
                        const y = if (arm == 0) try re.project(&g, x, w, sa, ba, 4, true) else try perRow(&g, x, w, sa, ba, 4, true);
                        try g.evalAll(&.{y});
                        const dt: u64 = @intCast(t0.untilNow(testing.io, .awake).nanoseconds);
                        if (it > 0) best = @min(best, dt);
                    }
                    us[arm] = @as(f64, @floatFromInt(best)) / 1e3;
                }
                std.debug.print("GLM-VQMV N {d} H {d} rows {d}: one launch {d:.0} us, row by row {d:.0} us ({d:.2}x)\n", .{ n, h, rows, us[0], us[1], us[1] / us[0] });
            }
        }
    }
    std.debug.print("GLM-VQMV bits: {d} outputs compared, {d} differ; {d} launches, {d} row-by-row\n", .{ checked, differ, launched, rowwise });
    try testing.expectEqual(@as(u64, 0), differ);
    // A shape it does not serve (8-bit) goes row by row: the same bits as the rows alone, trivially.
    try testing.expect(!(try RowExact.kernelServes(&g, try g.zeros(&.{ 2, 512 }, .bfloat16), try g.zeros(&.{ 8, 128 }, .uint32), try g.zeros(&.{ 8, 8 }, .bfloat16), try g.zeros(&.{ 8, 8 }, .bfloat16), 8, true)));
}

test "glm verify rows: glm_moe_dsa_vqmv3d matches MLX quantizedMatmul bit-for-bit at embed_q (H=192) and unembed_out (H=512) for R = 1..8" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    var g = try G.init(a, s);
    defer g.deinit();
    const re: RowExact = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(0x7e53);
    const r = prng.random();
    const heads: u32 = 64;
    const cases = [_]struct { n: u32, h: u32, in_rm: bool, out_rm: bool }{
        .{ .n = 512, .h = 192, .in_rm = false, .out_rm = true }, // embed_q: [1,64,R,192] -> [R,64,512]
        .{ .n = 256, .h = 512, .in_rm = true, .out_rm = true },  // unembed_out: [R,64,512] -> [R,64,256]
        .{ .n = 256, .h = 512, .in_rm = true, .out_rm = false }, // unembed_out head-major: [R,64,512] -> [1,64,R,256]
    };
    var differ: u64 = 0;
    var checked: u64 = 0;
    for (cases) |cs| {
        const m0 = g.mark();
        defer g.resetTo(m0);
        const wb = try a.alloc(u32, @as(usize, heads) * cs.n * cs.h / 8);
        defer a.free(wb);
        r.bytes(std.mem.sliceAsBytes(wb));
        const sb = try a.alloc(u16, @as(usize, heads) * cs.n * cs.h / 64);
        defer a.free(sb);
        const bb = try a.alloc(u16, sb.len);
        defer a.free(bb);
        for (sb, bb) |*sv, *bv| {
            const sc = 0.004 * (0.75 + 0.5 * r.float(f32));
            sv.* = bf16Bits(sc);
            bv.* = bf16Bits(-7.5 * sc * (0.75 + 0.5 * r.float(f32)));
        }
        const w = try g.hostArray(std.mem.sliceAsBytes(wb), &.{ @intCast(heads), @intCast(cs.n), @intCast(cs.h / 8) }, .uint32);
        const sa = try g.hostArray(std.mem.sliceAsBytes(sb), &.{ @intCast(heads), @intCast(cs.n), @intCast(cs.h / 64) }, .bfloat16);
        const ba = try g.hostArray(std.mem.sliceAsBytes(bb), &.{ @intCast(heads), @intCast(cs.n), @intCast(cs.h / 64) }, .bfloat16);
        for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |rows| {
            const m1 = g.mark();
            defer g.resetTo(m1);
            const xb = try a.alloc(u16, @as(usize, rows) * heads * cs.h);
            defer a.free(xb);
            for (xb) |*xv| xv.* = bf16Bits((r.float(f32) * 2 - 1) * 2);
            const x = if (cs.in_rm)
                try g.hostArray(std.mem.sliceAsBytes(xb), &.{ @intCast(rows), @intCast(heads), @intCast(cs.h) }, .bfloat16)
            else
                try g.hostArray(std.mem.sliceAsBytes(xb), &.{ 1, @intCast(heads), @intCast(rows), @intCast(cs.h) }, .bfloat16);
            const got = (try re.project3d(&g, x, w, sa, ba, 4, rows, heads, cs.h, cs.n, cs.in_rm, cs.out_rm)).?;
            // Reference: MLX quantizedMatmul on [rows, heads, 1, H] -> [rows, heads, 1, N]
            const xref = if (cs.in_rm)
                try g.reshape(x, &.{ @intCast(rows), @intCast(heads), 1, @intCast(cs.h) })
            else
                try g.transposeAxes(x, &.{ 2, 1, 0, 3 });
            const wraw = try g.quantizedMatmul(xref, w, sa, ba, true, 4, glm.group_size, .affine);
            const want = if (cs.out_rm)
                try g.reshape(wraw, &.{ @intCast(rows), @intCast(heads), @intCast(cs.n) })
            else
                // Force contiguous 1D materialization of transposeAxes so hostBytes reads in logical [1, B, R, N] order.
                try g.reshape(try g.transposeAxes(wraw, &.{ 2, 1, 0, 3 }), &.{-1});
            try g.evalAll(&.{ got, want });
            const gv = std.mem.bytesAsSlice(u16, try g.hostBytes(got));
            const wv = std.mem.bytesAsSlice(u16, try g.hostBytes(want));
            try testing.expectEqual(wv.len, gv.len);
            var d1: u64 = 0;
            for (gv, wv) |p, q| d1 += @intFromBool(p != q);
            if (d1 > 0) std.debug.print("GLM-VQMV3D case N={d} H={d} in_rm={} out_rm={} R={d}: {d}/{d} differ\n", .{ cs.n, cs.h, cs.in_rm, cs.out_rm, rows, d1, gv.len });
            differ += d1;
            checked += gv.len;
        }
    }
    std.debug.print("GLM-VQMV3D bits: {d} outputs compared, {d} differ\n", .{ checked, differ });
    try testing.expectEqual(@as(u64, 0), differ);
}

test "glm verify fused projections: vqmv_in, vqmv_qb, and vqmv(res) match perRow bit-for-bit across R = 2, 3, 4, 8" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    var g = try G.init(a, s);
    defer g.deinit();
    const re: RowExact = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(0x7e59);
    const rand = prng.random();
    const QL = struct { w: T, s: T, b: T, bits: u32 = 4 };
    const mk = struct {
        fn f(gg: *G, al: std.mem.Allocator, r: std.Random, n: u32, h: u32) !QL {
            const wb = try al.alloc(u32, @as(usize, n) * h / 8);
            defer al.free(wb);
            r.bytes(std.mem.sliceAsBytes(wb));
            const sb = try al.alloc(u16, @as(usize, n) * h / 64);
            defer al.free(sb);
            const bb = try al.alloc(u16, sb.len);
            defer al.free(bb);
            for (sb, bb) |*sv, *bv| {
                const sc = 0.004 * (0.75 + 0.5 * r.float(f32));
                sv.* = bf16Bits(sc);
                bv.* = bf16Bits(-7.5 * sc * (0.75 + 0.5 * r.float(f32)));
            }
            const wa = try gg.hostArray(std.mem.sliceAsBytes(wb), &.{ @intCast(n), @intCast(h / 8) }, .uint32);
            const sa = try gg.hostArray(std.mem.sliceAsBytes(sb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
            const ba = try gg.hostArray(std.mem.sliceAsBytes(bb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
            try gg.evalAll(&.{ wa, sa, ba });
            return .{ .w = wa, .s = sa, .b = ba };
        }
    }.f;
    const h: u32 = 1024;
    const qa = try mk(&g, a, rand, 512, h);
    const kva = try mk(&g, a, rand, 128 + 32, h);
    const wk = try mk(&g, a, rand, 64, h);
    const wp = try mk(&g, a, rand, 16, h);
    const qb = try mk(&g, a, rand, 4 * (48 + 16), 512);
    const wqb = try mk(&g, a, rand, 4 * 32, 512);
    var differ: u64 = 0;
    const cmpBits = struct {
        fn f(gg: *G, got: T, want: T) !u64 {
            const g1 = try gg.reshape(got, &.{-1});
            const w1 = try gg.reshape(want, &.{-1});
            try gg.evalAll(&.{ g1, w1 });
            const gv = std.mem.bytesAsSlice(u16, try gg.hostBytes(g1));
            const wv = std.mem.bytesAsSlice(u16, try gg.hostBytes(w1));
            try testing.expectEqual(wv.len, gv.len);
            var d: u64 = 0;
            for (gv, wv) |p, q| d += @intFromBool(p != q);
            return d;
        }
    }.f;
    for ([_]u32{ 2, 3, 4, 8, 12, 16 }) |rows| {
        const m1 = g.mark();
        defer g.resetTo(m1);
        const rn: c_int = @intCast(rows);
        const xb = try a.alloc(u16, rows * h);
        defer a.free(xb);
        for (xb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 2);
        const x = try g.hostArray(std.mem.sliceAsBytes(xb), &.{ rn, @intCast(h) }, .bfloat16);
        const rb = try a.alloc(u16, rows * 512);
        defer a.free(rb);
        for (rb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 2);
        const res = try g.hostArray(std.mem.sliceAsBytes(rb), &.{ rn, 512 }, .bfloat16);
        try g.evalAll(&.{ x, res });
        // 1. vqmv_in with indexer
        const fi = (try re.projectIn(&g, x, qa, kva, @as(?QL, wk), @as(?QL, wp), 128, 32)).?;
        const w_qa = try perRow(&g, x, qa.w, qa.s, qa.b, 4, true);
        const w_kva = try perRow(&g, x, kva.w, kva.s, kva.b, 4, true);
        const w_lat = try g.slice(w_kva, &.{ 0, 0 }, &.{ rn, 128 }, &.{ 1, 1 });
        const w_pe = try g.reshape(try g.slice(w_kva, &.{ 0, 128 }, &.{ rn, 160 }, &.{ 1, 1 }), &.{ 1, 1, rn, 32 });
        const w_wk = try perRow(&g, x, wk.w, wk.s, wk.b, 4, true);
        const w_wp = try perRow(&g, x, wp.w, wp.s, wp.b, 4, true);
        differ += try cmpBits(&g, fi.qa, w_qa);
        differ += try cmpBits(&g, fi.lat, w_lat);
        differ += try cmpBits(&g, fi.pe, w_pe);
        differ += try cmpBits(&g, fi.wk.?, w_wk);
        differ += try cmpBits(&g, fi.wp.?, w_wp);
        // 2. vqmv_qb with indexer
        const fq = (try re.projectQb(&g, res, qb, @as(?QL, wqb), 4, 48, 16, 4, 32)).?;
        const w_qb_raw = try g.reshape(try perRow(&g, res, qb.w, qb.s, qb.b, 4, true), &.{ rn, 4, 64 });
        const w_qn = try g.slice(w_qb_raw, &.{ 0, 0, 0 }, &.{ rn, 4, 48 }, &.{ 1, 1, 1 });
        const w_qp = try g.transposeAxes(try g.reshape(try g.slice(w_qb_raw, &.{ 0, 0, 48 }, &.{ rn, 4, 64 }, &.{ 1, 1, 1 }), &.{ 1, rn, 4, 16 }), &.{ 0, 2, 1, 3 });
        const w_iq = try g.transposeAxes(try g.reshape(try perRow(&g, res, wqb.w, wqb.s, wqb.b, 4, true), &.{ 1, rn, 4, 32 }), &.{ 0, 2, 1, 3 });
        differ += try cmpBits(&g, fq.q_nope_rm, w_qn);
        differ += try cmpBits(&g, fq.q_pe_hm, w_qp);
        differ += try cmpBits(&g, fq.iq_hm.?, w_iq);
        // 3. vqmv with fused residual add
        const got_add = try re.projectAdd(&g, x, res, qa.w, qa.s, qa.b, 4, true);
        const want_add = try g.add(res, w_qa);
        differ += try cmpBits(&g, got_add, want_add);
    }
    std.debug.print("GLM-VQMV-FUSED bits: {d} differ across R=2,3,4,8 (in+qb+add)\n", .{differ});
    try testing.expectEqual(@as(u64, 0), differ);
}

test "glm exact attn nax + batched idx: 0 bit diffs vs MLX absorbedLatent and serial selectVerifyExact across R = 1, 2, 3, 4, 6, 8" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    var g = try G.init(a, s);
    defer g.deinit();
    const graph = @import("graph.zig");
    const tk_mod = @import("topk.zig");
    const tk: tk_mod.Kernels = .{ .bound = &set.bound, .parallel = true, .head_sum = true };
    const cfg_text = try glm.testConfigJson(a, "");
    defer a.free(cfg_text);
    var cfg = try glm.Config.parse(a, cfg_text, &glm.glm53, null);
    defer cfg.deinit(a);
    // Probe NAX support before running NAX attention test.
    if (!(try graph.dsaKernelsRun(a, s, &cfg))) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x5a77);
    const rand = prng.random();
    const l_kv: u32 = 8192;
    const k_sel: u32 = 2048;

    const kvb = try a.alloc(u16, l_kv * 512);
    defer a.free(kvb);
    for (kvb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 0.5);
    const peb = try a.alloc(u16, l_kv * 64);
    defer a.free(peb);
    for (peb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 0.5);
    const k32b = try a.alloc(f32, l_kv * 128);
    defer a.free(k32b);
    for (k32b) |*v| v.* = (rand.float(f32) * 2 - 1) * 0.5;
    const kv_all = try g.hostArray(std.mem.sliceAsBytes(kvb), &.{ 1, 1, @intCast(l_kv), 512 }, .bfloat16);
    const pe_all = try g.hostArray(std.mem.sliceAsBytes(peb), &.{ 1, 1, @intCast(l_kv), 64 }, .bfloat16);
    const k32_all = try g.hostArray(std.mem.sliceAsBytes(k32b), &.{ 1, 1, @intCast(l_kv), 128 }, .float32);
    try g.evalAll(&.{ kv_all, pe_all, k32_all });

    var attn_diff: u64 = 0;
    var attn_checked: u64 = 0;
    var idx_score_diff: u64 = 0;
    var idx_id_diff: u64 = 0;
    const scale_bf = try g.scalar(1.0 / @sqrt(@as(f64, 256.0)), .bfloat16);
    const scale32: f32 = @floatCast(1.0 / @sqrt(@as(f64, 256.0)));
    try g.evalAll(&.{scale_bf});

    for ([_]u32{ 1, 2, 3, 4, 6, 8 }) |rows| {
        const m1 = g.mark();
        defer g.resetTo(m1);
        const rn: c_int = @intCast(rows);
        const qlb = try a.alloc(u16, rows * 64 * 512);
        defer a.free(qlb);
        for (qlb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 0.5);
        const qpb = try a.alloc(u16, 64 * rows * 64);
        defer a.free(qpb);
        for (qpb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 0.5);
        const idb = try a.alloc(i32, rows * k_sel);
        defer a.free(idb);
        for (idb) |*v| v.* = @intCast(rand.uintLessThan(u32, l_kv));
        const ql = try g.hostArray(std.mem.sliceAsBytes(qlb), &.{ rn, 64, 512 }, .bfloat16);
        const qp = try g.hostArray(std.mem.sliceAsBytes(qpb), &.{ 1, 64, rn, 64 }, .bfloat16);
        const idx2d = try g.hostArray(std.mem.sliceAsBytes(idb), &.{ rn, @intCast(k_sel) }, .int32);
        try g.evalAll(&.{ ql, qp, idx2d });

        // 1. Compare exactNaxAbsorbedLatent vs MLX absorbedLatent row-by-row.
        const got = try graph.exactNaxAbsorbedLatent(&g, &cfg, &set.bound, ql, qp, kv_all, pe_all, rows, idx2d);
        var ref_rows: [8]T = undefined;
        for (0..rows) |i| {
            const r: c_int = @intCast(i);
            const ql_i = try g.reshape(try g.slice(ql, &.{ r, 0, 0 }, &.{ r + 1, 64, 512 }, &.{ 1, 1, 1 }), &.{ 1, 64, 1, 512 });
            const qp_i = try graph.rowSlice(&g, qp, r, r + 1);
            const idx_i = try g.reshape(try g.slice(idx2d, &.{ r, 0 }, &.{ r + 1, @intCast(k_sel) }, &.{ 1, 1 }), &.{@intCast(k_sel)});
            const kv_s = try g.take(kv_all, idx_i, 2);
            const pe_s = try g.take(pe_all, idx_i, 2);
            const pe_sc = try g.matmul(try g.mul(qp_i, scale_bf), try graph.swapLast(&g, pe_s));
            ref_rows[i] = try g.reshape(try graph.sdpa(&g, ql_i, kv_s, kv_s, scale32, pe_sc), &.{ 1, 64, 512 });
        }
        const want = if (rows == 1) ref_rows[0] else try g.concat(ref_rows[0..rows], 0);
        try g.evalAll(&.{ got, want });
        const gv = std.mem.bytesAsSlice(u16, try g.hostBytes(got));
        const wv = std.mem.bytesAsSlice(u16, try g.hostBytes(want));
        var d1: u64 = 0;
        var first_j: usize = gv.len;
        for (gv, wv, 0..) |p, q, j| if (p != q) {
            d1 += 1;
            if (first_j == gv.len) first_j = j;
        };
        if (d1 > 0) std.debug.print("GLM-ATTN-NAX R={d}: {d}/{d} differ (first @{d}: got 0x{x} want 0x{x})\n", .{ rows, d1, gv.len, first_j, gv[first_j], wv[first_j] });
        attn_diff += d1;
        attn_checked += gv.len;

        // 2. Compare batched selectVerifyExact (matmul([32*R, 128], k32^T) + headSumMr + topk) vs serial per-row.
        if (rows >= 2) {
            const start_pos: u32 = l_kv - rows;
            const iqb = try a.alloc(u16, 32 * rows * 128);
            defer a.free(iqb);
            for (iqb) |*v| v.* = bf16Bits((rand.float(f32) * 2 - 1) * 0.5);
            const wb = try a.alloc(f32, rows * 32);
            defer a.free(wb);
            for (wb) |*v| v.* = 0.01 + rand.float(f32) * 0.1;
            const iq = try g.hostArray(std.mem.sliceAsBytes(iqb), &.{ 1, 32, rn, 128 }, .bfloat16);
            const wts = try g.hostArray(std.mem.sliceAsBytes(wb), &.{ rn, 32 }, .float32);
            try g.evalAll(&.{ iq, wts });

            const iq32 = try g.reshape(try g.astype(iq, .float32), &.{ @intCast(32 * rows), 128 });
            const k_sl = try g.reshape(try graph.rowSlice(&g, k32_all, 0, @intCast(l_kv)), &.{ @intCast(l_kv), 128 });
            const s_batched = try tk.headSumMr(&g, try g.matmul(iq32, try graph.swapLast(&g, k_sl)), wts, 32, rows, l_kv, start_pos);
            const ids_batched = try tk.topk(&g, s_batched, k_sel);

            var ser_s: [8]T = undefined;
            for (0..rows) |i| {
                const r: c_int = @intCast(i);
                const nb: c_int = @intCast(start_pos + @as(u32, @intCast(i)) + 1);
                const qb = try g.astype(try graph.rowSlice(&g, iq, r, r + 1), .float32);
                const sm = try g.matmul(qb, try graph.swapLast(&g, try graph.rowSlice(&g, k32_all, 0, nb)));
                const wr = try g.slice(wts, &.{ r, 0 }, &.{ r + 1, 32 }, &.{ 1, 1 });
                ser_s[i] = try tk.headSum(&g, sm, wr);
            }
            const ids_ser = try tk.topkRows(&g, ser_s[0..rows], k_sel);
            try g.evalAll(&.{ s_batched, ids_batched, ids_ser });
            try g.evalAll(ser_s[0..rows]);
            const sb_v = std.mem.bytesAsSlice(u32, try g.hostBytes(s_batched));
            for (0..rows) |i| {
                const nb = start_pos + i + 1;
                const sr_v = std.mem.bytesAsSlice(u32, try g.hostBytes(ser_s[i]));
                for (0..nb) |c_i| idx_score_diff += @intFromBool(sb_v[i * l_kv + c_i] != sr_v[c_i]);
            }
            const ib_v = std.mem.bytesAsSlice(i32, try g.hostBytes(ids_batched));
            const is_v = std.mem.bytesAsSlice(i32, try g.hostBytes(ids_ser));
            for (ib_v, is_v) |p, q| idx_id_diff += @intFromBool(p != q);
        }
    }
    std.debug.print("GLM-EXACT-NAX: attn {d}/{d} bits differ | idx scores {d} bits differ, topk ids {d} differ\n", .{ attn_diff, attn_checked, idx_score_diff, idx_id_diff });
    try testing.expectEqual(@as(u64, 0), attn_diff);
    try testing.expectEqual(@as(u64, 0), idx_score_diff);
    try testing.expectEqual(@as(u64, 0), idx_id_diff);
}

test "glm verify breakdown: exact 78-layer GPU time split on GLM-5.3 shapes for R = 1, 3, 4 (GLM53_EXPMAJ_BENCH)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    if (env.span(.GLM53_EXPMAJ_BENCH) == null) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    var g = try G.init(a, s);
    defer g.deinit();
    const re: RowExact = .{ .bound = &set.bound };
    var prng = std.Random.DefaultPrng.init(0x9a11);
    const rand = prng.random();
    const makeQ = struct {
        fn f(gg: *G, al: std.mem.Allocator, r: std.Random, n: u32, h: u32) ![3]T {
            const wb = try al.alloc(u32, @as(usize, n) * h / 8);
            defer al.free(wb);
            r.bytes(std.mem.sliceAsBytes(wb));
            const sb = try al.alloc(u16, @as(usize, n) * h / 64);
            defer al.free(sb);
            const bb = try al.alloc(u16, sb.len);
            defer al.free(bb);
            for (sb, bb) |*sv, *bv| {
                sv.* = bf16Bits(0.004);
                bv.* = bf16Bits(-0.03);
            }
            const w = try gg.hostArray(std.mem.sliceAsBytes(wb), &.{ @intCast(n), @intCast(h / 8) }, .uint32);
            const sa = try gg.hostArray(std.mem.sliceAsBytes(sb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
            const ba = try gg.hostArray(std.mem.sliceAsBytes(bb), &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
            try gg.evalAll(&.{ w, sa, ba });
            return .{ w, sa, ba };
        }
    }.f;
    // Cold-DRAM pool: 4 copies of each weight (~420 MB total) cycled across 24 layers so nothing stays L2-resident.
    const P = 4;
    const L = 24;
    var qa: [P][3]T = undefined;
    var qb: [P][3]T = undefined;
    var kva: [P][3]T = undefined;
    var oproj: [P][3]T = undefined;
    var eq: [P][3]T = undefined;
    var uo: [P][3]T = undefined;
    for (0..P) |p| {
        qa[p] = try makeQ(&g, a, rand, 2048, 6144);
        qb[p] = try makeQ(&g, a, rand, 16384, 2048);
        kva[p] = try makeQ(&g, a, rand, 576, 6144);
        oproj[p] = try makeQ(&g, a, rand, 6144, 16384);
        eq[p] = try makeQ(&g, a, rand, 64 * 512, 192);
        eq[p][0] = try g.reshape(eq[p][0], &.{ 64, 512, 192 / 8 });
        eq[p][1] = try g.reshape(eq[p][1], &.{ 64, 512, 192 / 64 });
        eq[p][2] = try g.reshape(eq[p][2], &.{ 64, 512, 192 / 64 });
        uo[p] = try makeQ(&g, a, rand, 64 * 256, 512);
        uo[p][0] = try g.reshape(uo[p][0], &.{ 64, 256, 512 / 8 });
        uo[p][1] = try g.reshape(uo[p][1], &.{ 64, 256, 512 / 64 });
        uo[p][2] = try g.reshape(uo[p][2], &.{ 64, 256, 512 / 64 });
    }
    const lm = try makeQ(&g, a, rand, 154880, 6144);
    const kv_buf = try g.zeros(&.{ 1, 1, 8192, 512 }, .bfloat16);
    const pe_buf = try g.zeros(&.{ 1, 1, 8192, 64 }, .bfloat16);
    const k32_buf = try g.zeros(&.{ 1, 1, 8192, 128 }, .float32);
    try g.evalAll(&.{ kv_buf, pe_buf, k32_buf });
    const graph = @import("graph.zig");
    const tk_mod = @import("topk.zig");
    const tk: tk_mod.Kernels = .{ .bound = &set.bound, .parallel = true, .head_sum = true };

    // Warm up GPU clocks before timing R=1, 3, 4 so cold-ramp doesn't distort R=1 qkv+o.
    {
        const xw = try g.zeros(&.{ 1, 6144 }, .bfloat16);
        const yw = try g.quantizedMatmul(xw, lm[0], lm[1], lm[2], true, 4, 64, .affine);
        try g.evalAll(&.{yw});
    }
    for ([_]u32{ 1, 3, 4, 8 }) |rows| {
        const rn: c_int = @intCast(rows);
        const x_h = try g.zeros(&.{ rn, 6144 }, .bfloat16);
        const x_q = try g.zeros(&.{ rn, 2048 }, .bfloat16);
        const x_o = try g.zeros(&.{ rn, 16384 }, .bfloat16);
        const x_qn = try g.zeros(&.{ 1, 64, rn, 192 }, .bfloat16);
        const x_ol = try g.zeros(&.{ rn, 64, 512 }, .bfloat16);
        const x_qp = try g.zeros(&.{ 1, 64, rn, 64 }, .bfloat16);
        const x_iq = try g.zeros(&.{ 1, 32, rn, 128 }, .float32);
        const x_wb = try g.zeros(&.{ rn, 32 }, .float32);
        const idv = try a.alloc(i32, rows * 2048);
        defer a.free(idv);
        for (idv, 0..) |*v, i| v.* = @intCast((i * 3) % 8192);
        const flat_idx = try g.hostArray(std.mem.sliceAsBytes(idv), &.{@intCast(rows * 2048)}, .int32);
        try g.evalAll(&.{ x_h, x_q, x_o, x_qn, x_ol, x_qp, x_iq, x_wb, flat_idx });

        const timeFn = struct {
            fn ms(gg: *G, iters: usize, comptime body: anytype, ctx: anytype) !f64 {
                var best: u64 = std.math.maxInt(u64);
                for (0..iters) |it| {
                    const mk = gg.mark();
                    defer gg.resetTo(mk);
                    var outs_buf: [64]T = undefined;
                    const t0 = std.Io.Timestamp.now(testing.io, .awake);
                    const n_out = try body(gg, ctx, &outs_buf);
                    try gg.evalAll(outs_buf[0..n_out]);
                    const dt: u64 = @intCast(t0.untilNow(testing.io, .awake).nanoseconds);
                    if (it > 0) best = @min(best, dt);
                }
                return @as(f64, @floatFromInt(best)) / 1e6;
            }
        }.ms;

        const scale_bf = try g.scalar(1.0 / @sqrt(@as(f64, 256.0)), .bfloat16);
        const scale32: f32 = @floatCast(1.0 / @sqrt(@as(f64, 256.0)));
        try g.evalAll(&.{scale_bf});

        // 1. Fused q_a+kv_a(lat,pe) + fused q_b(q_nope,q_pe) + o_proj+res (12 layers -> scale to 78)
        const QL = struct { w: T, s: T, b: T, bits: u32 = 4 };
        const t_qkv_o = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                var n: usize = 0;
                for (0..12) |l| {
                    const p = l % P;
                    if (c.rows == 1) {
                        const y1 = try gg.quantizedMatmul(c.x_h, c.qa[p][0], c.qa[p][1], c.qa[p][2], true, 4, 64, .affine);
                        out[n] = try gg.quantizedMatmul(y1, c.qb[p][0], c.qb[p][1], c.qb[p][2], true, 4, 64, .affine);
                        n += 1;
                        out[n] = try gg.quantizedMatmul(c.x_h, c.kva[p][0], c.kva[p][1], c.kva[p][2], true, 4, 64, .affine);
                        n += 1;
                        out[n] = try gg.quantizedMatmul(c.x_o, c.oproj[p][0], c.oproj[p][1], c.oproj[p][2], true, 4, 64, .affine);
                        n += 1;
                    } else {
                        const qa_l: QL = .{ .w = c.qa[p][0], .s = c.qa[p][1], .b = c.qa[p][2] };
                        const kva_l: QL = .{ .w = c.kva[p][0], .s = c.kva[p][1], .b = c.kva[p][2] };
                        const qb_l: QL = .{ .w = c.qb[p][0], .s = c.qb[p][1], .b = c.qb[p][2] };
                        const ir = (try c.re.projectIn(gg, c.x_h, qa_l, kva_l, @as(?QL, null), @as(?QL, null), 512, 64)).?;
                        const qr = (try c.re.projectQb(gg, ir.qa, qb_l, @as(?QL, null), 64, 192, 64, 32, 128)).?;
                        out[n] = qr.q_nope_rm;
                        n += 1;
                        out[n] = ir.lat;
                        n += 1;
                        out[n] = try c.re.projectAdd(gg, c.x_o, c.x_h, c.oproj[p][0], c.oproj[p][1], c.oproj[p][2], 4, true);
                        n += 1;
                    }
                }
                return n;
            }
        }.run, .{ .rows = rows, .re = &re, .x_h = x_h, .x_o = x_o, .qa = &qa, .qb = &qb, .kva = &kva, .oproj = &oproj }) * (78.0 / 12.0);

        // 1b. MLX stock quantizedMatmul (qmv_wide/qmv_nax) on the exact same q_a+q_b+kv_a+o_proj for comparison!
        const t_qkv_o_mlx = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                var n: usize = 0;
                for (0..12) |l| {
                    const p = l % P;
                    const y1 = try gg.quantizedMatmul(c.x_h, c.qa[p][0], c.qa[p][1], c.qa[p][2], true, 4, 64, .affine);
                    out[n] = try gg.quantizedMatmul(y1, c.qb[p][0], c.qb[p][1], c.qb[p][2], true, 4, 64, .affine);
                    n += 1;
                    out[n] = try gg.quantizedMatmul(c.x_h, c.kva[p][0], c.kva[p][1], c.kva[p][2], true, 4, 64, .affine);
                    n += 1;
                    out[n] = try gg.quantizedMatmul(c.x_o, c.oproj[p][0], c.oproj[p][1], c.oproj[p][2], true, 4, 64, .affine);
                    n += 1;
                }
                return n;
            }
        }.run, .{ .rows = rows, .x_h = x_h, .x_o = x_o, .qa = &qa, .qb = &qb, .kva = &kva, .oproj = &oproj }) * (78.0 / 12.0);

        // 2. embed_q + unembed_out (vqmv3d, 24 layers -> scale to 78)
        const t_3d = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                for (0..L) |l| {
                    const p = l % P;
                    const y1 = (try c.re.project3d(gg, c.x_qn, c.eq[p][0], c.eq[p][1], c.eq[p][2], 4, c.rows, 64, 192, 512, false, true)).?;
                    out[l] = (try c.re.project3d(gg, y1, c.uo[p][0], c.uo[p][1], c.uo[p][2], 4, c.rows, 64, 512, 256, true, true)).?;
                }
                return L;
            }
        }.run, .{ .rows = rows, .re = &re, .x_qn = x_qn, .eq = &eq, .uo = &uo }) * (78.0 / @as(f64, L));

        // 3. lm_head (1 call)
        const t_lm = try timeFn(&g, 7, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                out[0] = if (c.rows == 1) try gg.quantizedMatmul(c.x_h, c.lm[0], c.lm[1], c.lm[2], true, 4, 64, .affine) else try c.re.project(gg, c.x_h, c.lm[0], c.lm[1], c.lm[2], 4, true);
                return 1;
            }
        }.run, .{ .rows = rows, .re = &re, .x_h = x_h, .lm = &lm });

        // 4. absorbedLatent at K_sel=2048 (batched g.take + per-row sdpa, 24 layers -> scale to 78)
        const t_attn8k = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                for (0..L) |l| {
                    const kv_b = try gg.take(c.kv_buf, c.flat_idx, 2);
                    const pe_b = try gg.take(c.pe_buf, c.flat_idx, 2);
                    var outs: [4]T = undefined;
                    for (0..c.rows) |i| {
                        const r: c_int = @intCast(i);
                        const lo: c_int = r * 2048;
                        const hi: c_int = lo + 2048;
                        const ql = try gg.reshape(try gg.slice(c.x_ol, &.{ r, 0, 0 }, &.{ r + 1, 64, 512 }, &.{ 1, 1, 1 }), &.{ 1, 64, 1, 512 });
                        const qp = try graph.rowSlice(gg, c.x_qp, r, r + 1);
                        const kvs = try graph.rowSlice(gg, kv_b, lo, hi);
                        const pes = try graph.rowSlice(gg, pe_b, lo, hi);
                        const sc = try gg.matmul(try gg.mul(qp, c.scale_bf), try graph.swapLast(gg, pes));
                        outs[i] = try graph.sdpa(gg, ql, kvs, kvs, c.scale32, sc);
                    }
                    out[l] = if (c.rows == 1) outs[0] else try gg.concat(outs[0..c.rows], 0);
                }
                return L;
            }
        }.run, .{ .rows = rows, .x_ol = x_ol, .x_qp = x_qp, .kv_buf = kv_buf, .pe_buf = pe_buf, .flat_idx = flat_idx, .scale_bf = scale_bf, .scale32 = scale32 }) * (78.0 / @as(f64, L));

        // 4c. Bit-exact zero-copy NAX absorbedLatent (24 layers -> scale to 78)
        const cfg_text = try glm.testConfigJson(a, "");
        defer a.free(cfg_text);
        var cfg = try glm.Config.parse(a, cfg_text, &glm.glm53, null);
        defer cfg.deinit(a);
        const idx2d = try g.reshape(flat_idx, &.{ rn, 2048 });
        try g.evalAll(&.{idx2d});
        const t_attn_nax = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                for (0..L) |l| {
                    out[l] = try graph.exactNaxAbsorbedLatent(gg, c.cfg, c.bd, c.x_ol, c.x_qp, c.kv_buf, c.pe_buf, c.rows, c.idx2d);
                }
                return L;
            }
        }.run, .{ .rows = rows, .cfg = &cfg, .bd = &set.bound, .x_ol = x_ol, .x_qp = x_qp, .kv_buf = kv_buf, .pe_buf = pe_buf, .idx2d = idx2d }) * (78.0 / @as(f64, L));

        // 5. selectVerifyExact at L=8192 (21 full layers): old per-row vs new batched matmul + headSumMr + topk
        const t_idx8k = try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                for (0..21) |l| {
                    var ss: [4]T = undefined;
                    for (0..c.rows) |i| {
                        const r: c_int = @intCast(i);
                        const qbi = try graph.rowSlice(gg, c.x_iq, r, r + 1);
                        const sm = try gg.matmul(qbi, try graph.swapLast(gg, c.k32_buf));
                        const wb = try gg.slice(c.x_wb, &.{ r, 0 }, &.{ r + 1, 32 }, &.{ 1, 1 });
                        ss[i] = try c.tk.headSum(gg, sm, wb);
                    }
                    out[l] = try c.tk.topkRows(gg, ss[0..c.rows], 2048);
                }
                return 21;
            }
        }.run, .{ .rows = rows, .x_iq = x_iq, .x_wb = x_wb, .k32_buf = k32_buf, .tk = &tk });

        const t_idx8k_mr = if (rows >= 2) try timeFn(&g, 5, struct {
            fn run(gg: *G, c: anytype, out: *[64]T) !usize {
                const iq32 = try gg.reshape(c.x_iq, &.{ @intCast(32 * c.rows), 128 });
                const k_sl = try gg.reshape(c.k32_buf, &.{ 8192, 128 });
                for (0..21) |l| {
                    const sm = try gg.matmul(iq32, try graph.swapLast(gg, k_sl));
                    const sc = try c.tk.headSumMr(gg, sm, c.x_wb, 32, c.rows, 8192, 8192 - c.rows);
                    out[l] = try c.tk.topk(gg, sc, 2048);
                }
                return 21;
            }
        }.run, .{ .rows = rows, .x_iq = x_iq, .x_wb = x_wb, .k32_buf = k32_buf, .tk = &tk }) else t_idx8k;

        std.debug.print("GLM-BREAKDOWN R={d}: qkv+o(78)={d:.2}ms (mlx={d:.2}ms) | 3d(78)={d:.2}ms | lm_head={d:.2}ms | attn8k={d:.2}ms -> nax={d:.2}ms | idx8k={d:.2}ms -> mr={d:.2}ms | NEW-NON-MOE-8K={d:.2}ms\n", .{
            rows,
            t_qkv_o,
            t_qkv_o_mlx,
            t_3d,
            t_lm,
            t_attn8k,
            t_attn_nax,
            t_idx8k,
            t_idx8k_mr,
            t_qkv_o + t_3d + t_lm + t_attn_nax + t_idx8k_mr,
        });
    }
}
