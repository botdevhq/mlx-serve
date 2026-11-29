//! GLM-5.3's router of one decode row in two launches (`fused_router`, off unless the model sets it): the logits
//! (`glm_moe_dsa_rt_gemv`: MLX's f32 `gemv` over the bf16 weight widened in registers, so no f32 copy of the weight or
//! the row is written and read back), then the choice (`glm_moe_dsa_rt_pick`: sigmoid, the correction bias, the top-k
//! in argpartition's order, the chosen sigmoids normalized and scaled). The op chain it replaces (`graph.route`) is
//! thirteen launches: two f32 copies (the weight's 6.3 MB a layer), the gemv, sigmoid, add, negate, the block sort,
//! the take, sum, divide, multiply and the ids' cast. The same ids in the same order and the same weights, bit for
//! bit: the device test below against the chain, and GLM53_SYNTH_REAL's fused 4 over a few layers at the release's
//! dims.

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const ops = @import("rt/streamed/ops.zig");
const trunk = @import("trunk_kernels.zig");

const G = ops.MlxOps;
const T = G.T;

/// Rows routed on the fused router since the process started (a test's evidence that the route engaged).
pub var engaged: usize = 0;
/// Rows the installed route declined (`Kernels.takes`): the op chain routed them.
pub var declined: usize = 0;
/// The first declined row's dtypes and sizes.
pub var why: [160]u8 = undefined;
pub var why_len: usize = 0;

/// The route over the trunk set's kernels, which the module built and ran once at the model's instantiation at its
/// construction; installed only where the model turns it on and the registry serves its shape (`trunk.registersRouter`).
pub const Kernels = struct {
    bound: *const trunk.Bound,
    k: u32,
    hidden: u32,
    experts: u32,
    scale: f32,
    norm: bool,

    /// Whether the route takes router `w` / `bias` on `x` (1 to 8 bf16 rows, a bf16 weight, an f32 or bf16 bias, the
    /// model's normalized top-k); the chain otherwise.
    pub fn takesRows(rk: *const Kernels, g: *G, w: T, bias: T, x: T) bool {
        const xs = g.shapeOf(x);
        if (!rk.norm or xs.n != 2 or xs.dim(0) < 1 or xs.dim(0) > 16 or xs.dim(1) != rk.hidden) return false;
        return g.dtypeOf(x) == .bfloat16 and
            g.dtypeOf(w) == .bfloat16 and g.shapeOf(w).numel() == @as(usize, rk.hidden) * rk.experts and
            (g.dtypeOf(bias) == .float32 or g.dtypeOf(bias) == .bfloat16) and g.shapeOf(bias).numel() == rk.experts;
    }

    pub fn takes(rk: *const Kernels, g: *G, w: T, bias: T, x: T) bool {
        const xs = g.shapeOf(x);
        return rk.norm and xs.numel() == rk.hidden and xs.dim(-1) == rk.hidden and g.dtypeOf(x) == .bfloat16 and
            g.dtypeOf(w) == .bfloat16 and g.shapeOf(w).numel() == @as(usize, rk.hidden) * rk.experts and
            (g.dtypeOf(bias) == .float32 or g.dtypeOf(bias) == .bfloat16) and g.shapeOf(bias).numel() == rk.experts;
    }

    /// Whether `rt_pick` serves `logits [rows, experts]` f32 (`rows` up to 65535) for prompt routing.
    pub fn takesPick(rk: *const Kernels, g: *G, bias: T, logits: T) bool {
        const ls = g.shapeOf(logits);
        if (!rk.norm or ls.n != 2 or ls.dim(0) < 1 or ls.dim(0) > 65535 or ls.dim(1) != rk.experts) return false;
        return g.dtypeOf(logits) == .float32 and
            (g.dtypeOf(bias) == .float32 or g.dtypeOf(bias) == .bfloat16) and g.shapeOf(bias).numel() == rk.experts;
    }

    /// Top-k ids `[R, k]` (int32) and normalized scaled weights `[R, k]` (f32) from f32 `logits [R, experts]` (`R <= 65535`).
    pub fn pickRows(rk: *const Kernels, g: *G, logits: T, bias: T) !struct { indices: T, weights: T } {
        const rows: u32 = @intCast(g.shapeOf(logits).dim(0));
        var outs: [trunk.max_outputs]mlx.mlx_array = undefined;
        const sv = [1]f32{rk.scale};
        const scale = try g.hostArray(std.mem.sliceAsBytes(&sv), &.{1}, .float32);
        const pk = trunk.routerPickRowsLaunch(rows, rk.k, rk.hidden, rk.experts, .bfloat16);
        const b32 = if (g.dtypeOf(bias) == .float32) bias else try g.astype(bias, .float32);
        try rk.bound.apply(.glm_moe_dsa_rt_pick, &.{ logits, b32, scale }, &pk, outs[0..2]);
        const inds = try g.adopt(outs[0]);
        return .{ .indices = inds, .weights = try g.adopt(outs[1]) };
    }

    /// The ids `[R, k]` (int32) and weights `[R, k]` (f32) of `x` (`R = 1..8` rows), bit-identical to `graph.route`.
    pub fn route(rk: *const Kernels, g: *G, w: T, bias: T, x: T) !struct { indices: T, weights: T } {
        const rows: u32 = @intCast(g.shapeOf(x).dim(0));
        var outs: [trunk.max_outputs]mlx.mlx_array = undefined;
        const logits = blk: {
            if (rows == 1) {
                const gv = trunk.routerGemvLaunch(rk.k, rk.hidden, rk.experts, .bfloat16);
                try rk.bound.apply(.glm_moe_dsa_rt_gemv, &.{ x, w }, &gv, outs[0..1]);
            } else {
                const pv = [8]i32{ @intCast(rows), 0, 0, 0, 0, 0, 0, 0 };
                const pa = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
                const gv = trunk.routerGemvMrLaunch(rows, rk.k, rk.hidden, rk.experts, .bfloat16);
                try rk.bound.apply(.glm_moe_dsa_rt_gemv_mr, &.{ x, w, pa }, &gv, outs[0..1]);
            }
            break :blk try g.adopt(outs[0]);
        };
        const sv = [1]f32{rk.scale};
        const scale = try g.hostArray(std.mem.sliceAsBytes(&sv), &.{1}, .float32);
        const pk = trunk.routerPickRowsLaunch(rows, rk.k, rk.hidden, rk.experts, .bfloat16);
        const b32 = if (g.dtypeOf(bias) == .float32) bias else try g.astype(bias, .float32);
        try rk.bound.apply(.glm_moe_dsa_rt_pick, &.{ logits, b32, scale }, &pk, outs[0..2]);
        const inds = try g.adopt(outs[0]);
        return .{ .indices = inds, .weights = try g.adopt(outs[1]) };
    }
};

const testing = std.testing;

/// The op chain of `graph.route` (kept here so the test reads as the comparison it is).
fn chain(g: *G, w: T, bias: T, x: T, k: c_int, scale: f32) !struct { indices: T, weights: T } {
    const logits = try g.matmul(try g.astype(x, .float32), try g.transpose(try g.astype(w, .float32)));
    const sig = try g.sigmoid(logits);
    const sc = try g.add(sig, bias);
    const p = try g.argpartition(try g.neg(sc), k - 1, -1);
    const inds = try g.slice(p, &.{ 0, 0 }, &.{ 1, k }, &.{ 1, 1 });
    var wt = try g.takeAlongAxis(sig, inds, -1);
    wt = try g.div(wt, try g.sum(wt, -1, true));
    wt = try g.mul(wt, try g.scalar(scale, .float32));
    return .{ .indices = try g.astype(inds, .int32), .weights = wt };
}

fn bf16Bits(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(v)) >> 16);
}

test "glm router: one row's ids, order and weights equal the op chain's bits (GLM-5.3's shape and the small one; ties; f32 and bf16 bias)" {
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
    var prng = std.Random.DefaultPrng.init(53);
    const rand = prng.random();
    var rows_checked: usize = 0;
    var weights_checked: usize = 0;
    for (trunk.router_instances) |inst| {
        const h = inst.hidden;
        const e = inst.inter;
        const rk: Kernels = .{ .bound = &set.bound, .k = inst.k, .hidden = h, .experts = e, .scale = 2.5, .norm = true };
        const wv = try a.alloc(u16, h * e);
        defer a.free(wv);
        const xv = try a.alloc(u16, h);
        defer a.free(xv);
        const bv = try a.alloc(f32, e);
        defer a.free(bv);
        // kinds: random router and bias; a bias on a coarse grid with a flat weight (many key ties); a zero row (every
        // logit zero: all keys the bias, ties among equal biases); large logits (saturated sigmoids).
        for (0..48) |trial| {
            const kind = trial % 4;
            const m = g.mark();
            defer g.resetTo(m);
            for (wv) |*x| x.* = bf16Bits(rand.floatNorm(f32) * @as(f32, if (kind == 3) 0.5 else 0.02));
            for (xv) |*x| x.* = if (kind == 2) 0 else bf16Bits(rand.floatNorm(f32));
            for (bv) |*x| x.* = switch (kind) {
                1, 2 => @floor(rand.floatNorm(f32) * 2) / 8,
                else => rand.floatNorm(f32) * 0.01,
            };
            if (kind == 1) for (0..e) |r| {
                // Rows in pairs equal: their logits tie exactly.
                if (r % 2 == 1) @memcpy(wv[r * h ..][0..h], wv[(r - 1) * h ..][0..h]);
            };
            const w = try g.hostArray(std.mem.sliceAsBytes(wv), &.{ @intCast(e), @intCast(h) }, .bfloat16);
            const x = try g.hostArray(std.mem.sliceAsBytes(xv), &.{ 1, @intCast(h) }, .bfloat16);
            // Half the trials store the bias in bf16 (the synthetic pack's form), half in f32 (the release's).
            var b16: [1024]u16 = undefined;
            for (bv, b16[0..e]) |v, *o| o.* = bf16Bits(v);
            const b = if (trial % 8 < 4) try g.hostArray(std.mem.sliceAsBytes(bv), &.{@intCast(e)}, .float32) else try g.hostArray(std.mem.sliceAsBytes(b16[0..e]), &.{@intCast(e)}, .bfloat16);
            try testing.expect(rk.takes(&g, w, b, x));
            const got = try rk.route(&g, w, b, x);
            const want = try chain(&g, w, b, x, @intCast(inst.k), 2.5);
            var gi: [32]u32 = undefined;
            var wi: [32]u32 = undefined;
            _ = try g.hostU32(try g.astype(got.indices, .uint32), gi[0..inst.k]);
            _ = try g.hostU32(try g.astype(want.indices, .uint32), wi[0..inst.k]);
            try testing.expectEqualSlices(u32, wi[0..inst.k], gi[0..inst.k]);
            var gw: [32]f32 = undefined;
            var ww: [32]f32 = undefined;
            _ = try g.hostF32(got.weights, gw[0..inst.k]);
            _ = try g.hostF32(want.weights, ww[0..inst.k]);
            const gb: []const u32 = @ptrCast(gw[0..inst.k]);
            const wb: []const u32 = @ptrCast(ww[0..inst.k]);
            try testing.expectEqualSlices(u32, wb, gb);
            rows_checked += 1;
            weights_checked += inst.k;
        }
    }
    std.debug.print("glm router: {d} rows, {d} ids and weights equal the op chain's bits, in its order\n", .{ rows_checked, weights_checked });
}

test "glm router: multi-row (R = 2..8) ids, order and weights equal row-by-row rt_gemv/rt_pick bits" {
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
    var prng = std.Random.DefaultPrng.init(0x53a);
    const rand = prng.random();
    for (trunk.router_instances) |inst| {
        const h = inst.hidden;
        const e = inst.inter;
        const rk: Kernels = .{ .bound = &set.bound, .k = inst.k, .hidden = h, .experts = e, .scale = 2.5, .norm = true };
        const wv = try a.alloc(u16, h * e);
        defer a.free(wv);
        for (wv) |*v| v.* = bf16Bits(rand.floatNorm(f32) * 0.03);
        const bv = try a.alloc(f32, e);
        defer a.free(bv);
        for (bv) |*v| v.* = rand.floatNorm(f32) * 0.01;
        const w = try g.hostArray(std.mem.sliceAsBytes(wv), &.{ @intCast(e), @intCast(h) }, .bfloat16);
        const b = try g.hostArray(std.mem.sliceAsBytes(bv), &.{@intCast(e)}, .float32);
        for ([_]u32{ 2, 3, 4, 6, 8 }) |rows| {
            const m = g.mark();
            defer g.resetTo(m);
            const xv = try a.alloc(u16, rows * h);
            defer a.free(xv);
            for (xv) |*v| v.* = bf16Bits(rand.floatNorm(f32));
            const x = try g.hostArray(std.mem.sliceAsBytes(xv), &.{ @intCast(rows), @intCast(h) }, .bfloat16);
            try testing.expect(rk.takesRows(&g, w, b, x));
            const got = try rk.route(&g, w, b, x);
            const gi = try a.alloc(u32, rows * inst.k);
            defer a.free(gi);
            const gw = try a.alloc(f32, rows * inst.k);
            defer a.free(gw);
            _ = try g.hostU32(try g.astype(got.indices, .uint32), gi);
            _ = try g.hostF32(got.weights, gw);
            for (0..rows) |r| {
                const xi = try g.slice(x, &.{ @intCast(r), 0 }, &.{ @intCast(r + 1), @intCast(h) }, &.{ 1, 1 });
                const want = try rk.route(&g, w, b, xi);
                var wi: [32]u32 = undefined;
                var ww: [32]f32 = undefined;
                _ = try g.hostU32(try g.astype(want.indices, .uint32), wi[0..inst.k]);
                _ = try g.hostF32(want.weights, ww[0..inst.k]);
                try testing.expectEqualSlices(u32, wi[0..inst.k], gi[r * inst.k ..][0..inst.k]);
                const wb: []const u32 = @ptrCast(ww[0..inst.k]);
                const gb: []const u32 = @ptrCast(gw[r * inst.k ..][0..inst.k]);
                try testing.expectEqualSlices(u32, wb, gb);
            }
        }
        // Prompt-width `pickRows` (R = 512) must match the op chain bit for bit.
        {
            const m = g.mark();
            defer g.resetTo(m);
            const p_rows: u32 = 512;
            const lv = try a.alloc(f32, p_rows * e);
            defer a.free(lv);
            for (lv) |*v| v.* = rand.floatNorm(f32) * 2.0;
            const logits = try g.hostArray(std.mem.sliceAsBytes(lv), &.{ @intCast(p_rows), @intCast(e) }, .float32);
            try testing.expect(rk.takesPick(&g, b, logits));
            const got = try rk.pickRows(&g, logits, b);
            const sig = try g.sigmoid(logits);
            const sc = try g.add(sig, b);
            const p = try g.argpartition(try g.neg(sc), @as(c_int, @intCast(inst.k)) - 1, -1);
            const inds = try g.slice(p, &.{ 0, 0 }, &.{ @intCast(p_rows), @intCast(inst.k) }, &.{ 1, 1 });
            var wt = try g.takeAlongAxis(sig, inds, -1);
            wt = try g.div(wt, try g.sum(wt, -1, true));
            wt = try g.mul(wt, try g.scalar(2.5, .float32));
            const gi = try a.alloc(u32, p_rows * inst.k);
            defer a.free(gi);
            const wi = try a.alloc(u32, p_rows * inst.k);
            defer a.free(wi);
            const gw = try a.alloc(f32, p_rows * inst.k);
            defer a.free(gw);
            const ww = try a.alloc(f32, p_rows * inst.k);
            defer a.free(ww);
            _ = try g.hostU32(try g.astype(got.indices, .uint32), gi);
            _ = try g.hostU32(try g.astype(inds, .uint32), wi);
            _ = try g.hostF32(got.weights, gw);
            _ = try g.hostF32(wt, ww);
            try testing.expectEqualSlices(u32, wi, gi);
            try testing.expectEqualSlices(u32, @ptrCast(ww), @ptrCast(gw));
        }
    }
}
