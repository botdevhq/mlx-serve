//! Kernel contract for NemoChonk's custom Metal kernels (core, prefill, and BG4v3), listed in
//! `kernel_contract/registry.zig`. Covers gates 1-5 (non-finite handling, repeatability & buffer guards,
//! shape & edge accuracy, fp32 sum precision, M1..M5 limits) plus byte-for-byte drift checks against
//! the shipped `kernels.zig` wrappers.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const kernels = @import("kernels.zig");
const prefill_kernels = @import("prefill_kernels.zig");
const bg4_v3 = @import("bg4_v3.zig");
const bg4_decode = @import("bg4_v3_decode.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

fn bf(v: f64) f64 {
    return spec.roundTo(.bf16, v);
}

fn sumF64(xs: []const f64) f64 {
    var s: f64 = 0;
    for (xs) |v| s += v;
    return s;
}

fn zeroDepth(_: Shape) usize {
    return 0;
}

fn kDepth(s: Shape) usize {
    return s.k;
}

// ── 1. Clamped ReLU^2 ──

const relu2_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_clamped_relu2",
    .inputs = &.{ "x", "params", "numel" },
    .outputs = &.{"y"},
    .source = kernels.CLAMPED_RELU2_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const ClampedRelu2 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &relu2_launch,
    round_mid: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, round_mid: bool) ClampedRelu2 {
        return .{ .rig = metal.Rig.init(a), .round_mid = round_mid, .arena = .init(a) };
    }

    pub fn deinit(self: *ClampedRelu2) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const ClampedRelu2, shape: Shape) ?metal.Geometry {
        const total = shape.rows * shape.k;
        if (total == 0) return null;
        const n_tg = @min((total + 255) / 256, 65535);
        var g = metal.Geometry{ .grid = .{ 256, @intCast(n_tg), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ @intCast(shape.rows), @intCast(shape.k) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("ROUND_MID", @intFromBool(self.round_mid));
        return g;
    }

    pub fn prepare(self: *ClampedRelu2, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const total = shape.rows * shape.k;
        self.x = try a.alloc(f64, total);
        var prng = std.Random.DefaultPrng.init(seed);
        host.uniformInto(prng.random(), self.x, -24.0, 24.0, .bfloat16);
        if (fill == .nonfinite and total >= 3) {
            self.x[0] = std.math.nan(f64);
            self.x[1] = std.math.inf(f64);
            self.x[2] = -std.math.inf(f64);
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.k) }, self.x);
        const pvals = [_]f64{ 16.0, 1.0 / 16.0 };
        self.args[1] = try self.rig.input(.float32, &.{2}, &pvals);
        const nval: i64 = @intCast(total);
        self.args[2] = try self.rig.inputRaw(.int64, &.{1}, std.mem.asBytes(&nval));
        return true;
    }

    pub fn run(self: *ClampedRelu2) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const ClampedRelu2) usize {
        return self.shape.rows * self.shape.k;
    }

    pub fn reference(self: *const ClampedRelu2, want: []f64, mag: []f64) !void {
        for (self.x, want, mag) |v, *o, *m| {
            const z = v / 16.0;
            const th = if (z > 20.0) 1.0 else if (z < -20.0) -1.0 else std.math.tanh(z);
            var c = 16.0 * th;
            if (self.round_mid) c = bf(c);
            const r = if (c > 0.0 or std.math.isNan(c)) c else 0.0;
            o.* = r * r;
            m.* = @abs(o.*);
        }
    }
};

// ── 2. Wide Residual Step ──

const wide_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_wide_step",
    .inputs = &.{ "streams", "update", "extra_update", "write_logit", "ret_logit", "read_logit1", "norm_w1", "read_logit2", "norm_w2", "params" },
    .outputs = &.{ "new_streams", "out1", "out2" },
    .source = kernels.WIDE_RESIDUAL_SOURCE,
    .tg_bytes = 64,
    .m1 = 1024,
    .m2 = 1024,
};

const WideStep = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &wide_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    streams: []f64 = &.{},
    update: []f64 = &.{},
    extra: []f64 = &.{},
    wl: [3]f64 = .{ -1.2, 0.3, -0.5 },
    rl: [3]f64 = .{ 0.4, -0.2, 0.8 },
    r1: [3]f64 = .{ 0.2, -0.4, 0.6 },
    r2: [3]f64 = .{ -0.3, 0.5, 0.1 },
    nw1: []f64 = &.{},
    nw2: []f64 = &.{},
    args: [10]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) WideStep {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *WideStep) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const WideStep, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0) return null;
        const r: c_int = @intCast(shape.rows);
        const d: c_int = @intCast(shape.k);
        var g = metal.Geometry{ .grid = .{ 256, r, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ r, 3, d }, .bfloat16);
        g.out(&.{ r, d }, .bfloat16);
        g.out(&.{ r, d }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("C", 3);
        g.int("D", d);
        g.int("WRITE", 1);
        g.int("EXTRA", 1);
        g.int("READ2", 1);
        return g;
    }

    pub fn prepare(self: *WideStep, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const r = shape.rows;
        const d = shape.k;
        self.streams = try a.alloc(f64, r * 3 * d);
        self.update = try a.alloc(f64, r * d);
        self.extra = try a.alloc(f64, r * d);
        self.nw1 = try a.alloc(f64, d);
        self.nw2 = try a.alloc(f64, d);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.streams, -1.5, 1.5, .bfloat16);
        host.uniformInto(rng, self.update, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.extra, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.nw1, 0.5, 1.5, .bfloat16);
        host.uniformInto(rng, self.nw2, 0.5, 1.5, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                if (r >= 1) self.streams[0] = std.math.nan(f64);
                if (r >= 2) self.streams[1 * 3 * d + d / 2] = std.math.inf(f64);
                if (r >= 3) self.streams[2 * 3 * d + d - 1] = -std.math.inf(f64);
            },
            .stress => {
                // Large values where sum of squares overflows f16 (>65504) but stays exact in f32.
                for (self.streams) |*v| v.* = if (rng.boolean()) 32.0 else -32.0;
                @memset(self.update, 0.0);
                @memset(self.extra, 0.0);
                @memset(self.nw1, 1.0);
                @memset(self.nw2, 1.0);
            },
        }
        self.rig.reset();
        const ri: c_int = @intCast(r);
        const di: c_int = @intCast(d);
        self.args[0] = try self.rig.input(.bfloat16, &.{ ri, 3, di }, self.streams);
        self.args[1] = try self.rig.input(.bfloat16, &.{ ri, di }, self.update);
        self.args[2] = try self.rig.input(.bfloat16, &.{ ri, di }, self.extra);
        self.args[3] = try self.rig.input(.float32, &.{3}, &self.wl);
        self.args[4] = try self.rig.input(.float32, &.{3}, &self.rl);
        self.args[5] = try self.rig.input(.float32, &.{3}, &self.r1);
        self.args[6] = try self.rig.input(.bfloat16, &.{di}, self.nw1);
        self.args[7] = try self.rig.input(.float32, &.{3}, &self.r2);
        self.args[8] = try self.rig.input(.bfloat16, &.{di}, self.nw2);
        const pvals = [_]f64{ 0.1, 1e-5, 1e-5 };
        self.args[9] = try self.rig.input(.float32, &.{3}, &pvals);
        return true;
    }

    pub fn run(self: *WideStep) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const WideStep) usize {
        return self.shape.rows * 5 * self.shape.k;
    }

    fn evalIn(self: *const WideStep, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const r = self.shape.rows;
        const d = self.shape.k;
        var wg: [3]f64 = undefined;
        var ret: [3]f64 = undefined;
        var g1: [3]f64 = undefined;
        var g2: [3]f64 = undefined;
        for (0..3) |c| {
            wg[c] = 2.0 / (1.0 + @exp(-self.wl[c]));
            ret[c] = 1.0 - 0.1 / (1.0 + @exp(self.rl[c]));
            g1[c] = bf(1.0 / (1.0 + @exp(-self.r1[c])));
            g2[c] = bf(1.0 / (1.0 + @exp(-self.r2[c])));
        }
        const st_out = want[0 .. r * 3 * d];
        const o1_out = want[r * 3 * d .. r * 4 * d];
        const o2_out = want[r * 4 * d .. r * 5 * d];
        const tmp_sq1 = std.heap.c_allocator.alloc(f64, d) catch unreachable;
        defer std.heap.c_allocator.free(tmp_sq1);
        const tmp_sq2 = std.heap.c_allocator.alloc(f64, d) catch unreachable;
        defer std.heap.c_allocator.free(tmp_sq2);
        const m1s = std.heap.c_allocator.alloc(f64, d) catch unreachable;
        defer std.heap.c_allocator.free(m1s);
        const m2s = std.heap.c_allocator.alloc(f64, d) catch unreachable;
        defer std.heap.c_allocator.free(m2s);

        for (0..r) |row| {
            for (0..d) |col| {
                const u = self.update[row * d + col] + self.extra[row * d + col];
                var mix1: f64 = 0;
                var mix2: f64 = 0;
                for (0..3) |c| {
                    const idx = (row * 3 + c) * d + col;
                    const xn = bf(self.streams[idx] * ret[c] + u * wg[c]);
                    st_out[idx] = xn;
                    mix1 += g1[c] * xn;
                    mix2 += g2[c] * xn;
                }
                m1s[col] = bf(mix1);
                m2s[col] = bf(mix2);
                tmp_sq1[col] = m1s[col] * m1s[col];
                tmp_sq2[col] = m2s[col] * m2s[col];
            }
            const ss1 = if (acc) |ac| spec.sumIn(ac, order, tmp_sq1) else sumF64(tmp_sq1);
            const ss2 = if (acc) |ac| spec.sumIn(ac, order, tmp_sq2) else sumF64(tmp_sq2);
            const inv1 = 1.0 / @sqrt(ss1 / @as(f64, @floatFromInt(d)) + 1e-5);
            const inv2 = 1.0 / @sqrt(ss2 / @as(f64, @floatFromInt(d)) + 1e-5);
            for (0..d) |col| {
                o1_out[row * d + col] = m1s[col] * inv1 * self.nw1[col];
                o2_out[row * d + col] = m2s[col] * inv2 * self.nw2[col];
            }
        }
        if (mag) |mg| for (mg, want) |*m, w| {
            m.* = @abs(w) + 1.0;
        };
    }

    pub fn reference(self: *const WideStep, want: []f64, mag: []f64) !void {
        self.evalIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const WideStep, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.evalIn(out, null, acc, order);
    }
};

// ── 3. GDP Conv1d + SiLU ──

const conv_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_gdp_conv_silu",
    .inputs = &.{ "x", "conv_state", "conv_w" },
    .outputs = &.{ "y", "new_state" },
    .source = kernels.GDP_CONV_SILU_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const GdpConv = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &conv_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    st: []f64 = &.{},
    w: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) GdpConv {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *GdpConv) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const GdpConv, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0) return null;
        const seq: c_int = @intCast(shape.rows);
        const c: c_int = @intCast(shape.k);
        var g = metal.Geometry{ .grid = .{ @divTrunc(c + 255, 256) * 256, @divTrunc(seq + 15, 16), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, seq, c }, .bfloat16);
        g.out(&.{ 1, 3, c }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("C", c);
        g.int("K", 4);
        return g;
    }

    pub fn prepare(self: *GdpConv, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const seq = shape.rows;
        const c = shape.k;
        self.x = try a.alloc(f64, seq * c);
        self.st = try a.alloc(f64, 3 * c);
        self.w = try a.alloc(f64, c * 4);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.x, -2.0, 2.0, .bfloat16);
        host.uniformInto(rng, self.st, -2.0, 2.0, .bfloat16);
        host.uniformInto(rng, self.w, -0.5, 0.5, .bfloat16);
        if (fill == .nonfinite and c >= 3) {
            self.x[0] = std.math.nan(f64);
            self.x[1] = std.math.inf(f64);
            self.x[2] = -std.math.inf(f64);
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ 1, @intCast(seq), @intCast(c) }, self.x);
        self.args[1] = try self.rig.input(.bfloat16, &.{ 1, 3, @intCast(c) }, self.st);
        self.args[2] = try self.rig.input(.bfloat16, &.{ @intCast(c), 4 }, self.w);
        return true;
    }

    pub fn run(self: *GdpConv) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const GdpConv) usize {
        return (self.shape.rows + 3) * self.shape.k;
    }

    pub fn reference(self: *const GdpConv, want: []f64, mag: []f64) !void {
        const seq = self.shape.rows;
        const c = self.shape.k;
        const y_out = want[0 .. seq * c];
        const ns_out = want[seq * c ..];
        for (0..c) |col| {
            var win = [4]f64{ self.st[col], self.st[c + col], self.st[2 * c + col], 0.0 };
            for (0..seq) |t| {
                win[3] = self.x[t * c + col];
                var acc: f64 = 0;
                for (0..4) |j| acc += win[j] * self.w[col * 4 + j];
                const out_v = if (acc < -80.0) 0.0 else if (acc > 80.0) acc else acc / (1.0 + @exp(-acc));
                y_out[t * c + col] = out_v;
                win[0] = win[1];
                win[1] = win[2];
                win[2] = win[3];
            }
            for (0..3) |j| ns_out[j * c + col] = win[j];
        }
        for (mag, want) |*m, v| m.* = @abs(v) + 0.5;
    }
};

// ── 4. Mamba2 Gated Group RMSNorm ──

const mamba2_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_mamba2_norm",
    .inputs = &.{ "x", "gate", "weight", "eps_arr" },
    .outputs = &.{"out"},
    .source = kernels.GDP_MAMBA2_NORM_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const Mamba2Norm = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mamba2_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    gate: []f64 = &.{},
    w: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) Mamba2Norm {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Mamba2Norm) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Mamba2Norm, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return null;
        const r: c_int = @intCast(shape.rows);
        const h: c_int = @intCast(shape.n);
        const dv: c_int = @intCast(shape.k);
        var g = metal.Geometry{ .grid = .{ 32, h, r }, .tg = .{ 32, 1, 1 } };
        g.out(&.{ r, h * dv }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", h);
        g.int("DV", dv);
        return g;
    }

    pub fn prepare(self: *Mamba2Norm, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const r = shape.rows;
        const h = shape.n;
        const dv = shape.k;
        self.x = try a.alloc(f64, r * h * dv);
        self.gate = try a.alloc(f64, r * h * dv);
        self.w = try a.alloc(f64, h * dv);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.x, -2.0, 2.0, .bfloat16);
        host.uniformInto(rng, self.gate, -3.0, 3.0, .bfloat16);
        host.uniformInto(rng, self.w, 0.5, 1.5, .bfloat16);
        if (fill == .nonfinite and r >= 1) {
            self.x[0] = std.math.nan(f64);
            if (h >= 2) self.x[dv] = std.math.inf(f64);
            if (h >= 3) self.x[2 * dv] = -std.math.inf(f64);
        } else if (fill == .stress) {
            for (self.x) |*v| v.* = if (rng.boolean()) 32.0 else -32.0;
            @memset(self.gate, 16.0);
            @memset(self.w, 1.0);
        }
        self.rig.reset();
        const ri: c_int = @intCast(r);
        const hi: c_int = @intCast(h);
        const dvi: c_int = @intCast(dv);
        self.args[0] = try self.rig.input(.bfloat16, &.{ ri, hi, dvi }, self.x);
        self.args[1] = try self.rig.input(.bfloat16, &.{ ri, hi, dvi }, self.gate);
        self.args[2] = try self.rig.input(.bfloat16, &.{hi * dvi}, self.w);
        const eps = [_]f64{1e-5};
        self.args[3] = try self.rig.input(.float32, &.{1}, &eps);
        return true;
    }

    pub fn run(self: *Mamba2Norm) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Mamba2Norm) usize {
        return self.shape.rows * self.shape.n * self.shape.k;
    }

    fn evalIn(self: *const Mamba2Norm, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const r = self.shape.rows;
        const h = self.shape.n;
        const dv = self.shape.k;
        const sq = std.heap.c_allocator.alloc(f64, dv) catch unreachable;
        defer std.heap.c_allocator.free(sq);
        for (0..r) |row| for (0..h) |hd| {
            const base = (row * h + hd) * dv;
            for (0..dv) |d| {
                const gv = self.gate[base + d];
                const sg = if (gv < -80.0) 0.0 else if (gv > 80.0) gv else gv / (1.0 + @exp(-gv));
                const p = self.x[base + d] * sg;
                sq[d] = p * p;
            }
            const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else sumF64(sq);
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(dv)) + 1e-5);
            for (0..dv) |d| {
                const gv = self.gate[base + d];
                const sg = if (gv < -80.0) 0.0 else if (gv > 80.0) gv else gv / (1.0 + @exp(-gv));
                want[base + d] = self.x[base + d] * sg * inv * self.w[hd * dv + d];
            }
        };
        if (mag) |mg| for (mg, want) |*m, v| {
            m.* = @abs(v) + 0.5;
        };
    }

    pub fn reference(self: *const Mamba2Norm, want: []f64, mag: []f64) !void {
        self.evalIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const Mamba2Norm, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.evalIn(out, null, acc, order);
    }
};

// ── 5. Exact BF16 -> F32 LM Head ──

const lm_head_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_lm_head_f32",
    .inputs = &.{ "x", "w" },
    .outputs = &.{"out"},
    .source = kernels.LM_HEAD_F32_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const LmHeadF32 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &lm_head_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) LmHeadF32 {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *LmHeadF32) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const LmHeadF32, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return null;
        const r: c_int = @intCast(shape.rows);
        const v: c_int = @intCast(shape.n);
        const d: c_int = @intCast(shape.k);
        const rt: c_int = kernels.matvecRowTile(r);
        const gz: c_int = @divTrunc(r + rt - 1, rt);
        const tile = kernels.matvecTile(r, v, true);
        const rows_per_tg: c_int = 4 * @divExact(@as(c_int, 32), tile.sn) * tile.tm;
        const n_tg: c_int = @divTrunc(v + rows_per_tg - 1, rows_per_tg);
        var g = metal.Geometry{ .grid = .{ n_tg * 128, 1, gz }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ r, v }, .float32);
        g.dtype("T", .bfloat16);
        g.int("V", v);
        g.int("D", d);
        g.int("RT", rt);
        g.int("SN", tile.sn);
        g.int("TM", tile.tm);
        return g;
    }

    pub fn prepare(self: *LmHeadF32, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.x = try a.alloc(f64, shape.rows * shape.k);
        self.w = try a.alloc(f64, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.x, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.w, -0.25, 0.25, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                if (shape.rows >= 1) self.x[0] = std.math.nan(f64);
                if (shape.rows >= 2) self.x[shape.k] = std.math.inf(f64);
            },
            .stress => {
                // 65536 (bf16 ULP=512, overflows fp16) + 127 ones: exact in f32 in any order,
                // overflows fp16 and drops all ones in both sequential and tree bf16 sums.
                for (self.x) |*v| v.* = 1.0;
                for (0..shape.n) |v| for (0..shape.k) |k| {
                    self.w[v * shape.k + k] = if (k == 0) 65536.0 else 1.0;
                };
            },
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.k) }, self.x);
        self.args[1] = try self.rig.input(.bfloat16, &.{ @intCast(shape.n), @intCast(shape.k) }, self.w);
        return true;
    }

    pub fn run(self: *LmHeadF32) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const LmHeadF32) usize {
        return self.shape.rows * self.shape.n;
    }

    fn evalIn(self: *const LmHeadF32, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const d = self.shape.k;
        const terms = std.heap.c_allocator.alloc(f64, d) catch unreachable;
        defer std.heap.c_allocator.free(terms);
        for (0..self.shape.rows) |r| for (0..self.shape.n) |v| {
            var abssum: f64 = 0;
            for (0..d) |k| {
                const t = self.x[r * d + k] * self.w[v * d + k];
                terms[k] = t;
                abssum += @abs(t);
            }
            want[r * self.shape.n + v] = if (acc) |ac| spec.sumIn(ac, order, terms) else sumF64(terms);
            if (mag) |mg| mg[r * self.shape.n + v] = abssum;
        };
    }

    pub fn reference(self: *const LmHeadF32, want: []f64, mag: []f64) !void {
        self.evalIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const LmHeadF32, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.evalIn(out, null, acc, order);
    }
};

// ── 6. GDP Recurrence + Sparse MQA + FP8 Round + MXFP4 MoE (Limits / Gate 5 + Wrapper Drift) ──

const gdp_rec_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_gdp_rec",
    .inputs = &.{ "q_in", "k_in", "v_in", "decay", "beta_logits", "a_log", "dt_bias", "state_in", "lb_arr" },
    .outputs = &.{ "o_out", "state_out", "state_seq" },
    .source = kernels.GDP_RECURRENCE_SOURCE,
    .tg_bytes = 520,
    .m1 = 1024,
    .m2 = 1024,
};

const fp8_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_fp8_round",
    .inputs = &.{ "x", "floor_arr" },
    .outputs = &.{"y"},
    .source = kernels.FP8_ROUND_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const sparse_mqa_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_sparse_mqa",
    .inputs = &.{ "q", "k_cache", "v_cache", "indices", "scale_arr" },
    .outputs = &.{"out"},
    .source = kernels.SPARSE_MQA_SOURCE,
    .tg_bytes = 8224,
    .m1 = 1024,
    .m2 = 1024,
};

const gdp_wy_prep_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_gdp_wy_prep",
    .inputs = &.{ "q_in", "k_in", "v_in", "decay", "beta_logits", "a_log", "dt_bias", "lb_arr" },
    .outputs = &.{ "W_out", "U_out", "K_dec_out", "Q_dec_out", "P_out", "g_end_out" },
    .source = prefill_kernels.GDP_WY_PREP_SOURCE,
    .header = prefill_kernels.SIMDGROUP_MATRIX_HEADER,
    .tg_bytes = 30496,
    .m1 = 1024,
    .m2 = 1024,
};

const gdp_wy_scan_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_gdp_wy_scan",
    .inputs = &.{ "W_in", "U_in", "K_dec_in", "Q_dec_in", "P_in", "g_end_in", "state_in", "seq_arr" },
    .outputs = &.{ "o_out", "state_out" },
    .source = prefill_kernels.GDP_WY_SCAN_SOURCE,
    .header = prefill_kernels.SIMDGROUP_MATRIX_HEADER,
    .tg_bytes = 6912,
    .m1 = 1024,
    .m2 = 1024,
};

const dsa_indexer_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_dsa_indexer",
    .inputs = &.{ "iq", "iw", "k_cache", "params" },
    .outputs = &.{"neg_scores"},
    .source = prefill_kernels.DSA_INDEXER_SCORE_SOURCE,
    .header = prefill_kernels.SIMDGROUP_MATRIX_HEADER,
    .tg_bytes = 24576,
    .m1 = 1024,
    .m2 = 1024,
};

const dsa_indexer_nax_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_dsa_indexer_nax",
    .inputs = &.{ "iq", "iw", "k_cache", "params" },
    .outputs = &.{"neg_scores"},
    .source = prefill_kernels.DSA_INDEXER_SCORE_NAX_SOURCE,
    .header = prefill_kernels.NAX_HEADER_SOURCE,
    .tg_bytes = 16384,
    .offline = false,
    .min_gen = 17,
};

const dsa_topk_select_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_dsa_topk_select",
    .inputs = &.{ "neg_scores", "params" },
    .outputs = &.{"out"},
    .source = prefill_kernels.DSA_TOPK_SELECT_SOURCE,
    .tg_bytes = 8232,
    .m1 = 1024,
    .m2 = 1024,
};

const sparse_mqa_nax_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_sparse_mqa_nax",
    .inputs = &.{ "q", "k_cache", "v_cache", "indices", "scale_arr" },
    .outputs = &.{"out"},
    .source = prefill_kernels.SPARSE_MQA_NAX_SOURCE,
    .header = prefill_kernels.NAX_HEADER_SOURCE,
    .tg_bytes = 10240,
    .offline = false,
    .min_gen = 17,
};

const sparse_mqa_split_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_sparse_mqa_split",
    .inputs = &.{ "q", "k_cache", "v_cache", "indices", "scale_arr" },
    .outputs = &.{ "out_part", "m_part", "l_part" },
    .source = prefill_kernels.SPARSE_MQA_SPLIT_SOURCE,
    .tg_bytes = 8208,
    .m1 = 1024,
    .m2 = 1024,
};

const moe_w1_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_moe_mxfp4_w1",
    .inputs = &.{ "x", "w1_q", "w1_scales", "inds", "params" },
    .outputs = &.{"y"},
    .source = kernels.MOE_MXFP4_W1_SOURCE,
    .header = kernels.MOE_MXFP4_HEADER,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const moe_w2_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_moe_mxfp4_w2",
    .inputs = &.{ "act", "w2_q", "w2_scales", "inds", "scores" },
    .outputs = &.{"y"},
    .source = kernels.MOE_MXFP4_W2_SOURCE,
    .header = kernels.MOE_MXFP4_HEADER,
    .tg_bytes = 80,
    .m1 = 1024,
    .m2 = 1024,
};

const dense_linear_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_dense_linear",
    .inputs = &.{ "x", "w" },
    .outputs = &.{"out"},
    .source = kernels.DENSE_LINEAR_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

fn ragged(comptime base: metal.Launch) metal.Launch {
    var launch = base;
    launch.name = base.name ++ "_ragged";
    launch.inputs = base.inputs ++ .{"widths"};
    launch.header = bg4_v3.RAGGED_HEADER ++ base.header;
    return launch;
}

const bg4_rht_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_rht",
    .inputs = &.{ "x", "signs", "params" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_RHT_SOURCE,
    .tg_bytes = 4096,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_w1_simd_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_w1_simd",
    .inputs = &.{ "x_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "bg4_map", "inds" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_W1_SIMD_SOURCE,
    .header = bg4_v3.BG4_HEADER_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_w2_simd_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_w2_simd",
    .inputs = &.{ "act_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "bg4_map", "inds", "scores" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_W2_SIMD_SOURCE,
    .header = bg4_v3.BG4_HEADER_SOURCE,
    .tg_bytes = 80,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_qmv_batch_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_qmv_batch",
    .inputs = &.{ "x", "stream", "srow", "groups", "src_rows" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_QMV_BATCH_SOURCE,
    .header = bg4_v3.BG4_HEADER_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_rht_quant_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_rht_quant",
    .inputs = &.{ "x", "signs", "src_rows", "params", "meta" },
    .outputs = &.{ "xq", "ascale" },
    .source = bg4_v3.BG4_RHT_QUANT_SOURCE,
    .tg_bytes = 4128,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_rht_half_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_rht_half",
    .inputs = &.{ "x", "signs", "params", "meta" },
    .outputs = &.{ "xh", "ascale" },
    .source = bg4_v3.BG4_RHT_HALF_SOURCE,
    .tg_bytes = 4128,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_simd_qmm_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_simd_qmm",
    .inputs = &.{ "xh", "ascale", "stream", "srow", "tiles", "src_rows", "nbank" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_SIMD_QMM_SOURCE,
    .header = bg4_v3.BG4_SIMD_QMM_HEADER_SOURCE,
    .tg_bytes = 18432,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_prefill_reduce_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_prefill_reduce",
    .inputs = &.{ "p0", "p1", "p2", "p3", "ends", "inverse", "weights" },
    .outputs = &.{"out"},
    .source = bg4_v3.BG4_PREFILL_REDUCE_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_decode_prep_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_decode_prep",
    .inputs = &.{ "x", "signs", "bg4_map", "inds" },
    .outputs = &.{ "x_rot", "groups" },
    .source = bg4_decode.BG4_DECODE_PREP_SOURCE,
    .tg_bytes = 5640,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_w1_grouped_rht256_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_w1_grouped_rht256",
    .inputs = &.{ "x_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "bg4_map", "inds", "groups", "signs_w2", "params" },
    .outputs = &.{"act_rot"},
    .source = bg4_decode.BG4_W1_GROUPED_RHT256_SOURCE,
    .header = bg4_v3.BG4_HEADER_SOURCE,
    .tg_bytes = 4096,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_w2_grouped_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_w2_grouped",
    .inputs = &.{ "act_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "groups" },
    .outputs = &.{"y"},
    .source = bg4_decode.BG4_W2_GROUPED_SOURCE,
    .header = bg4_v3.BG4_HEADER_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_decode_reduce_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_decode_reduce",
    .inputs = &.{ "y_pairs", "scores" },
    .outputs = &.{"out"},
    .source = bg4_decode.BG4_DECODE_REDUCE_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const moe_router_topk_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_moe_router_topk",
    .inputs = &.{ "logits", "biases", "params" },
    .outputs = &.{ "inds", "weights" },
    .source = prefill_kernels.MOE_ROUTER_TOPK_SOURCE,
    .tg_bytes = 48,
    .m1 = 1024,
    .m2 = 1024,
};

const bg4_nax_qmm_launch: metal.Launch = .{
    .name = "mlxserve_nemochonk_bg4_nax_qmm",
    .inputs = &.{ "xq", "stream", "srow", "ascale", "tiles", "nbank" },
    .outputs = &.{"y"},
    .source = bg4_v3.BG4_NAX_QMM_SOURCE,
    .header = bg4_v3.BG4_NAX_HEADER_SOURCE,
    .tg_bytes = 16384,
    .offline = false,
    .min_gen = 17,
};

const DenseLinear = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &dense_linear_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) DenseLinear {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *DenseLinear) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const DenseLinear, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0) return null;
        const r: c_int = @intCast(shape.rows);
        const n: c_int = @intCast(shape.n);
        const k: c_int = @intCast(shape.k);
        const rt: c_int = kernels.matvecRowTile(r);
        const gz: c_int = @divTrunc(r + rt - 1, rt);
        const tile = kernels.matvecTile(r, n, false);
        const rows_per_tg: c_int = 4 * @divExact(@as(c_int, 32), tile.sn) * tile.tm;
        const n_tg: c_int = @divTrunc(n + rows_per_tg - 1, rows_per_tg);
        var g = metal.Geometry{ .grid = .{ n_tg * 128, 1, gz }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ r, n }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("N", n);
        g.int("K", k);
        g.int("RT", rt);
        g.int("SN", tile.sn);
        g.int("TM", tile.tm);
        return g;
    }

    pub fn prepare(self: *DenseLinear, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.x = try a.alloc(f64, shape.rows * shape.k);
        self.w = try a.alloc(f64, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.x, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.w, -0.25, 0.25, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                if (shape.rows >= 1) self.x[0] = std.math.nan(f64);
                if (shape.rows >= 2) self.x[shape.k] = std.math.inf(f64);
            },
            .stress => {
                for (self.x) |*v| v.* = 1.0;
                for (0..shape.n) |n| for (0..shape.k) |k| {
                    self.w[n * shape.k + k] = if (k == 0) 65536.0 else 1.0;
                };
            },
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.k) }, self.x);
        self.args[1] = try self.rig.input(.bfloat16, &.{ @intCast(shape.n), @intCast(shape.k) }, self.w);
        return true;
    }

    pub fn run(self: *DenseLinear) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DenseLinear) usize {
        return self.shape.rows * self.shape.n;
    }

    fn evalIn(self: *const DenseLinear, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const k_dim = self.shape.k;
        const terms = std.heap.c_allocator.alloc(f64, k_dim) catch unreachable;
        defer std.heap.c_allocator.free(terms);
        for (0..self.shape.rows) |r| for (0..self.shape.n) |n| {
            var abssum: f64 = 0;
            for (0..k_dim) |k| {
                const t = self.x[r * k_dim + k] * self.w[n * k_dim + k];
                terms[k] = t;
                abssum += @abs(t);
            }
            want[r * self.shape.n + n] = if (acc) |ac| spec.sumIn(ac, order, terms) else sumF64(terms);
            if (mag) |mg| mg[r * self.shape.n + n] = abssum;
        };
    }

    pub fn reference(self: *const DenseLinear, want: []f64, mag: []f64) !void {
        self.evalIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DenseLinear, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.evalIn(out, null, acc, order);
    }
};

const SparseMqa = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &sparse_mqa_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    kc: []f64 = &.{},
    vc: []f64 = &.{},
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) SparseMqa {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *SparseMqa) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const SparseMqa, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 32 != 0) return null;
        const s_dim: c_int = @intCast(shape.rows);
        const h: c_int = @intCast(shape.n);
        const hd: c_int = @intCast(shape.k);
        const nsg: c_int = if (h >= 24) 16 else if (h >= 8) 8 else 4;
        const h_per_sg: c_int = @divTrunc(h + nsg - 1, nsg);
        var g = metal.Geometry{ .grid = .{ nsg * 32, 1, s_dim }, .tg = .{ nsg * 32, 1, 1 } };
        g.out(&.{ s_dim, h, hd }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", h);
        g.int("HD", hd);
        g.int("K_STRIDE", hd);
        g.int("TOPK", 4);
        g.int("NSG", nsg);
        g.int("H_PER_SG", h_per_sg);
        g.int("BK", 8);
        return g;
    }

    pub fn prepare(self: *SparseMqa, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const s_dim = shape.rows;
        const h = shape.n;
        const hd = shape.k;
        self.q = try a.alloc(f64, s_dim * h * hd);
        self.kc = try a.alloc(f64, 4 * hd);
        self.vc = try a.alloc(f64, 4 * hd);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.q, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.kc, -1.0, 1.0, .bfloat16);
        host.uniformInto(rng, self.vc, -1.0, 1.0, .bfloat16);
        if (fill == .nonfinite and s_dim >= 1) {
            self.q[0] = std.math.nan(f64);
        }
        const idxs = try a.alloc(f64, s_dim * 4);
        for (0..s_dim) |r| for (0..4) |k| {
            idxs[r * 4 + k] = @floatFromInt(k);
        };
        self.rig.reset();
        const si: c_int = @intCast(s_dim);
        const hi: c_int = @intCast(h);
        const hdi: c_int = @intCast(hd);
        self.args[0] = try self.rig.input(.bfloat16, &.{ si, hi, hdi }, self.q);
        self.args[1] = try self.rig.input(.bfloat16, &.{ 4, hdi }, self.kc);
        self.args[2] = try self.rig.input(.bfloat16, &.{ 4, hdi }, self.vc);
        self.args[3] = try self.rig.input(.int32, &.{ si, 4 }, idxs);
        const sc = [_]f64{1.0 / @sqrt(@as(f64, @floatFromInt(hd)))};
        self.args[4] = try self.rig.input(.float32, &.{1}, &sc);
        return true;
    }

    pub fn run(self: *SparseMqa) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SparseMqa) usize {
        return self.shape.rows * self.shape.n * self.shape.k;
    }

    pub fn reference(self: *const SparseMqa, want: []f64, mag: []f64) !void {
        const s_dim = self.shape.rows;
        const h = self.shape.n;
        const hd = self.shape.k;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        for (0..s_dim) |r| for (0..h) |hi| {
            const qoff = (r * h + hi) * hd;
            var scores: [4]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            for (0..4) |k| {
                var dot: f64 = 0;
                for (0..hd) |d| dot += self.q[qoff + d] * scale * self.kc[k * hd + d];
                scores[k] = dot;
                if (dot > max_s or std.math.isNan(dot)) max_s = dot;
            }
            var l: f64 = 0;
            var probs: [4]f64 = undefined;
            for (0..4) |k| {
                probs[k] = @exp(scores[k] - max_s);
                l += probs[k];
            }
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (0..4) |k| acc += probs[k] * self.vc[k * hd + d];
                want[qoff + d] = acc / l;
                mag[qoff + d] = @abs(want[qoff + d]) + 1.0;
            }
        };
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    try set.add(ClampedRelu2, .init(a, false), .{
        .name = "nemochonk clamped_relu2 dense bf16",
        .accum = .none,
        .depth = zeroDepth,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 256 } },
        .served = &.{ .{ .rows = 1, .n = 1, .k = 4096 }, .{ .rows = 4, .n = 1, .k = 512 } },
    }, null);
    try set.add(ClampedRelu2, .init(a, true), .{
        .name = "nemochonk clamped_relu2 routed bf16",
        .accum = .none,
        .depth = zeroDepth,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 256 } },
        .served = &.{ .{ .rows = 2, .n = 1, .k = 4096 }, .{ .rows = 4, .n = 1, .k = 128 } },
    }, null);
    try set.add(WideStep, .init(a), .{
        .name = "nemochonk wide_residual_step bf16",
        .accum = .f32,
        .depth = kDepth,
        .ops = 16,
        .mids = 2,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } },
        .served = &.{ .{ .rows = 1, .n = 1, .k = 3072 }, .{ .rows = 1, .n = 1, .k = 5632 }, .{ .rows = 4, .n = 1, .k = 128 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "bf16 norm output rounds away low-order sum-of-squares ULP differences" },
    }, null);
    try set.add(GdpConv, .init(a), .{
        .name = "nemochonk gdp_conv_silu bf16",
        .accum = .none,
        .depth = zeroDepth,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } },
        .served = &.{ .{ .rows = 1, .n = 1, .k = 704 }, .{ .rows = 8, .n = 1, .k = 128 } },
    }, null);
    try set.add(Mamba2Norm, .init(a), .{
        .name = "nemochonk gdp_mamba2_norm bf16",
        .accum = .f32,
        .depth = kDepth,
        .ops = 12,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 16, .min = 16 } },
        .served = &.{ .{ .rows = 1, .n = 24, .k = 64 }, .{ .rows = 1, .n = 40, .k = 64 }, .{ .rows = 4, .n = 4, .k = 16 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "bf16 norm output rounds away low-order sum-of-squares ULP differences" },
    }, null);
    try set.add(LmHeadF32, .init(a), .{
        .name = "nemochonk lm_head_f32 bf16->f32",
        .accum = .f32,
        .depth = kDepth,
        .ops = 4,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 4, .step = 1, .min = 1 }, .{ .size = 128, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 1256, .k = 128 }, .{ .rows = 1, .n = 16384, .k = 32 }, .{ .rows = 4, .n = 64, .k = 3072 }, .{ .rows = 8, .n = 512, .k = 3072 } },
    }, null);
    try set.add(DenseLinear, .init(a), .{
        .name = "nemochonk dense_linear_decode bf16",
        .accum = .f32,
        .depth = kDepth,
        .ops = 4,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 4, .step = 1, .min = 1 }, .{ .size = 128, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 768, .k = 3072 }, .{ .rows = 4, .n = 18528, .k = 3072 }, .{ .rows = 8, .n = 3072, .k = 768 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "bf16 output rounds low-order accumulation bits" },
    }, null);
    try set.add(SparseMqa, .init(a), .{
        .name = "nemochonk sparse_mqa_attn bf16",
        .accum = .none,
        .depth = zeroDepth,
        .ops = 16,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 256 }, .{ .rows = 1, .n = 32, .k = 256 }, .{ .rows = 4, .n = 4, .k = 32 } },
    }, null);
}

// ── tests ──

test "kernel contract nemochonk: declared launches match shipped wrappers and fit M1..M5 limits" {
    const a = std.testing.allocator;
    // Gate 5 limits check for every NemoChonk Metal kernel (runs without GPU too).
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    const all_launches = [_]struct { l: metal.Launch, thr: u32 }{
        .{ .l = relu2_launch, .thr = 256 },
        .{ .l = wide_launch, .thr = 256 },
        .{ .l = conv_launch, .thr = 256 },
        .{ .l = gdp_rec_launch, .thr = 128 },
        .{ .l = mamba2_launch, .thr = 32 },
        .{ .l = fp8_launch, .thr = 32 },
        .{ .l = sparse_mqa_launch, .thr = 512 },
        .{ .l = sparse_mqa_split_launch, .thr = 512 },
        .{ .l = gdp_wy_prep_launch, .thr = 128 },
        .{ .l = gdp_wy_scan_launch, .thr = 256 },
        .{ .l = dsa_indexer_launch, .thr = 128 },
        .{ .l = dsa_indexer_nax_launch, .thr = 256 },
        .{ .l = dsa_topk_select_launch, .thr = 256 },
        .{ .l = sparse_mqa_nax_launch, .thr = 256 },
        .{ .l = moe_w1_launch, .thr = 64 },
        .{ .l = moe_w2_launch, .thr = 160 },
        .{ .l = lm_head_launch, .thr = 128 },
        .{ .l = dense_linear_launch, .thr = 128 },
        .{ .l = bg4_rht_launch, .thr = 128 },
        .{ .l = ragged(bg4_rht_launch), .thr = 128 },
        .{ .l = bg4_rht_half_launch, .thr = 256 },
        .{ .l = ragged(bg4_rht_half_launch), .thr = 256 },
        .{ .l = bg4_w1_simd_launch, .thr = 128 },
        .{ .l = ragged(bg4_w1_simd_launch), .thr = 128 },
        .{ .l = bg4_w2_simd_launch, .thr = 160 },
        .{ .l = ragged(bg4_w2_simd_launch), .thr = 160 },
        .{ .l = bg4_qmv_batch_launch, .thr = 128 },
        .{ .l = ragged(bg4_qmv_batch_launch), .thr = 128 },
        .{ .l = bg4_simd_qmm_launch, .thr = 128 },
        .{ .l = ragged(bg4_simd_qmm_launch), .thr = 128 },
        .{ .l = bg4_prefill_reduce_launch, .thr = 128 },
        .{ .l = bg4_decode_prep_launch, .thr = 128 },
        .{ .l = bg4_w1_grouped_rht256_launch, .thr = 256 },
        .{ .l = ragged(bg4_w1_grouped_rht256_launch), .thr = 256 },
        .{ .l = bg4_w2_grouped_launch, .thr = 128 },
        .{ .l = ragged(bg4_w2_grouped_launch), .thr = 128 },
        .{ .l = bg4_decode_reduce_launch, .thr = 128 },
        .{ .l = moe_router_topk_launch, .thr = 128 },
        .{ .l = bg4_rht_quant_launch, .thr = 256 },
        .{ .l = ragged(bg4_rht_quant_launch), .thr = 256 },
        .{ .l = bg4_nax_qmm_launch, .thr = 128 },
        .{ .l = ragged(bg4_nax_qmm_launch), .thr = 128 },
    };
    for (all_launches) |item| {
        const rec = item.l.record(item.l.name, .{ .rows = 1, .n = 1, .k = 1 }, item.thr);
        const probs = try kc.limits.metalAll(&.{rec}, &buf, a);
        try std.testing.expectEqual(@as(usize, 0), probs);
    }

    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Gates 1-4 over every registered NemoChonk kernel.
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &tally);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());

    // Drift check: clampedRelu2 wrapper == declared launch bytes.
    var cr = ClampedRelu2.init(a, true);
    defer cr.deinit();
    try std.testing.expect(try cr.prepare(.{ .rows = 2, .n = 1, .k = 128 }, .random, 7));
    try cr.run();
    const ours = try a.dupe(u8, cr.rig.outputBytes());
    defer a.free(ours);
    const wrapped = try kernels.clampedRelu2(cr.rig.stream(), cr.args[0], 16.0, true);
    defer _ = mlx.mlx_array_free(wrapped);
    const theirs = try cr.rig.bytesOf(&.{wrapped});
    try std.testing.expectEqualSlices(u8, theirs, ours);
}
