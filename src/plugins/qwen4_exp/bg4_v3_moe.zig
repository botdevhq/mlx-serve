//! Qwen4 routed BG4v3. The wire decoder and oracle are independent of MLX.
//! A layer borrows its arrays from the resident map. Only JIT handles
//! and the validated dimensions live outside it.
const std = @import("std");

pub const MAGIC_VER = 3001;
const rates = [_]u8{ 15, 20, 25, 30, 35 };
pub const Geometry = struct { d: usize, inter: usize, experts: usize, top: usize };
const Tier = struct { count: usize, gu: u8, dn: u8 };
pub const Meta = struct {
    shape: Geometry,
    n_hot: usize,
    hot_bits: u8,
    hi: Tier,
    lo: Tier,
    rot_gu: usize,
    rot_dn: usize,

    /// Safetensors payload only. The resident bill includes the shard once.
    pub fn bytes(m: Meta) u64 {
        const d = m.shape.d;
        const i = m.shape.inter;
        var total: u64 = 4 * (12 + m.shape.experts + d + i);
        // Each affine group stores 8 * bits bytes plus two F16s.
        total += m.n_hot * 3 * (d / 64) * i * (8 * @as(usize, m.hot_bits) + 4);
        for ([_]Tier{ m.hi, m.lo }) |t| {
            total += t.count * (2 * i * (4 * rowWords(d, t.gu) + 2) +
                d * (4 * rowWords(i, t.dn) + 2));
        }
        return total;
    }
};

pub fn validateMeta(raw: []const i32, layer: usize, s: Geometry) !Meta {
    if (raw.len != 12 or raw[0] != MAGIC_VER or raw[1] != layer or raw[2] < 0 or
        raw[3] <= 0 or raw[4] < 0 or @as(i64, raw[2]) + raw[3] + raw[4] != s.experts or raw[11] != 1)
        return error.Bg4BadMeta;
    for (raw[5..9]) |r| if (r < 15 or r > 35 or @mod(r, 5) != 0) return error.Bg4BadRate;
    if ((raw[9] != 256 and raw[9] != 512 and raw[9] != 1024) or
        (raw[10] != 256 and raw[10] != 512)) return error.Bg4BadRotation;
    const rg: usize = @intCast(raw[9]);
    const rd: usize = @intCast(raw[10]);
    if (s.d == 0 or s.inter == 0 or s.top == 0 or s.top > s.experts or
        s.d % rg != 0 or s.inter % rd != 0 or s.d > std.math.maxInt(c_int) / 32 or
        s.inter > std.math.maxInt(c_int) / 2 or s.experts > std.math.maxInt(c_int) or
        @as(u128, s.d) * s.inter * s.experts * 4 > std.math.maxInt(u64))
        return error.Bg4BadGeometry;
    return .{
        .shape = s,
        .n_hot = @intCast(raw[2]),
        // The 12 wire fields carry no precision. Preserve legacy Q8 for
        // metadata-only callers. The loader resolves both packed shapes.
        .hot_bits = if (raw[2] == 0) 0 else 8,
        .hi = .{ .count = @intCast(raw[3]), .gu = @intCast(raw[5]), .dn = @intCast(raw[6]) },
        .lo = .{ .count = @intCast(raw[4]), .gu = @intCast(raw[7]), .dn = @intCast(raw[8]) },
        .rot_gu = rg,
        .rot_dn = rd,
    };
}

pub fn validateMap(a: std.mem.Allocator, map: []const i32, experts: usize) !void {
    if (map.len != experts) return error.Bg4BadMap;
    const seen = try a.alloc(bool, experts);
    defer a.free(seen);
    @memset(seen, false);
    for (map) |v| {
        if (v < 0 or v >= experts or seen[@intCast(v)]) return error.Bg4BadMap;
        seen[@intCast(v)] = true;
    }
}

pub fn validateSigns(signs: []const f32) !void {
    for (signs) |v| if (@abs(v) != 1) return error.Bg4BadSign;
}

fn coarseBits(rate: u8) usize {
    return if (rate % 10 == 5) 6 else 4;
}

pub fn coarseWords(k: usize, rate: u8) usize {
    return k / 128 * coarseBits(rate);
}

pub fn rowWords(k: usize, rate: u8) usize {
    return k / 128 * (rate / 5 * 2);
}

pub fn rateUnit(rate: u8) f32 {
    return switch (rate) {
        15 => 0.054,
        20, 30 => 0.042,
        25, 35 => 0.048,
        else => unreachable,
    };
}

pub fn rateBias(rate: u8) i32 {
    return switch (rate) {
        15 => 59,
        20 => 75,
        25 => 71,
        30 => 86,
        35 => 77,
        else => unreachable,
    };
}

/// Read the MSB-first edge through a zero-extended 64-bit window. Evaluate
/// each byte separately so this also checks the packed Metal arithmetic.
pub fn decodeI8At(row: []const u32, sw: usize, g: usize, rate: u8) [4]i8 {
    const c0 = [_]u32{ 2256053735, 2307823053, 757290639, 202243275 };
    const c1 = [_]u32{ 3975542247, 4239313087, 1619884813, 2437584051 };
    const bits = coarseBits(rate);
    const end = (g + 1) * bits;
    const w = (end - 1) / 32;
    const prev: u64 = if (w == 0) 0 else row[w - 1];
    const window = (prev << 32) | row[w];
    const edge: u32 = @truncate((window >> @as(u6, @intCast((0 -% end) & 31))) &
        ((@as(u64, 256) << @intCast(bits)) - 1));
    const x = edge ^ (edge >> 7) ^ 0x2A55;
    const p = x *% c0[g % 4];
    const q = x *% c1[g % 4] +% 0x5B93A71D;
    const delta: i32 = switch (rate) {
        15 => 0,
        20 => 32,
        25 => 24,
        30 => 18,
        35 => 12,
        else => unreachable,
    };
    var out: [4]i8 = undefined;
    for (&out, 0..) |*dst, j| {
        const shift: u5 = @intCast(8 * j);
        const u: i32 = @intCast((p >> shift) & 255);
        const v: i32 = @intCast((q >> shift) & 255);
        const fine: i32 = if (rate == 15) 0 else if (rate < 30)
            @intCast((row[sw + g / 8] >> @as(u5, @intCast(8 * j + g % 8))) & 1)
        else
            @intCast((row[sw + g / 4] >> @as(u5, @intCast(8 * j + 2 * (g % 4)))) & 3);
        dst.* = @intCast((u >> 3) + (v >> 3) + 4 * ((u & 7) + (v & 7)) + fine * delta - rateBias(rate));
    }
    return out;
}

fn rotate(x: []f64, signs: []const f32, block: usize) void {
    for (x, signs) |*v, sign| v.* *= sign;
    var step: usize = 1;
    while (step < block) : (step *= 2) {
        var base: usize = 0;
        while (base < x.len) : (base += 2 * step) {
            for (base..base + step) |j| {
                const a = x[j];
                const b = x[j + step];
                x[j] = a + b;
                x[j + step] = a - b;
            }
        }
    }
    const norm = @sqrt(@as(f64, @floatFromInt(block)));
    for (x) |*v| v.* /= norm;
}

pub const RefProjection = struct {
    stream: []const u32,
    scale: []const f16,
    biases: ?[]const f16 = null,

    fn dot(self: RefProjection, x: []const f64, n: usize, rate: u8) f64 {
        if (self.biases) |bias| {
            var sum: f64 = 0;
            for (x, 0..) |v, j| {
                const index = n * x.len + j;
                // Scalar bit window, independent of the four-code Metal path.
                const bit = index * rate;
                const wi = bit / 32;
                const shift = bit % 32;
                var window: u64 = self.stream[wi];
                if (shift + rate > 32) window |= @as(u64, self.stream[wi + 1]) << 32;
                const q = (window >> @intCast(shift)) & ((@as(u64, 1) << @intCast(rate)) - 1);
                const scale: f64 = self.scale[index / 64];
                sum += v * (@as(f64, @floatFromInt(q)) * scale + bias[index / 64]);
            }
            return sum;
        }
        const stride = rowWords(x.len, rate);
        const row = self.stream[n * stride ..][0..stride];
        var sum: f64 = 0;
        for (0..x.len / 4) |g| {
            for (decodeI8At(row, coarseWords(x.len, rate), g, rate), 0..) |q, j|
                sum += x[g * 4 + j] * @as(f64, @floatFromInt(q));
        }
        return sum * @as(f64, self.scale[n]) * rateUnit(rate);
    }
};

pub const RefBank = struct { gu: RefProjection, dn: RefProjection };

/// One token. Inputs are validated pack views and router outputs.
pub fn forwardRef(a: std.mem.Allocator, m: Meta, map: []const i32, gu_sign: []const f32, dn_sign: []const f32, hot: ?RefBank, hi: RefBank, lo: ?RefBank, x: []const f64, ids: []const u32, scores: []const f64, y: []f64) !void {
    const xr = try a.dupe(f64, x);
    defer a.free(xr);
    rotate(xr, gu_sign, m.rot_gu);
    const i = m.shape.inter;
    const act = try a.alloc(f64, i);
    defer a.free(act);
    @memset(y, 0);
    for (ids, scores) |id, weight| {
        const slot: usize = @intCast(map[id]);
        const low_start = m.n_hot + m.hi.count;
        const bank = if (slot < m.n_hot) hot.? else if (slot < low_start) hi else lo.?;
        const tier = if (slot < m.n_hot)
            Tier{ .count = m.n_hot, .gu = m.hot_bits, .dn = m.hot_bits }
        else if (slot < low_start) m.hi else m.lo;
        const e = if (slot < m.n_hot) slot else if (slot < low_start) slot - m.n_hot else slot - low_start;
        for (act, 0..) |*v, j| {
            const g = bank.gu.dot(xr, e * 2 * i + j, tier.gu);
            const u = bank.gu.dot(xr, e * 2 * i + i + j, tier.gu);
            v.* = (g / (1 + @exp(-g))) * u;
        }
        rotate(act, dn_sign, m.rot_dn);
        for (y, 0..) |*v, j| v.* += weight * bank.dn.dot(act, e * m.shape.d + j, tier.dn);
    }
}

const bundle = @embedFile("kernels/qwen4_bg4_v3.metal");
fn section(comptime name: []const u8) [:0]const u8 {
    @setEvalBranchQuota(500000);
    const tag = "// @section " ++ name ++ "\n";
    const start = std.mem.indexOf(u8, bundle, tag).? + tag.len;
    const stop = std.mem.indexOfPos(u8, bundle, start, "// @section ").?;
    return bundle[start..stop] ++ "\n";
}

fn ci(n: usize) c_int {
    return @intCast(n);
}

const Stage = enum {
    fwht_sign_rows,
    bg4_gu_swiglu,
    fwht_dn_rows,
    bg4_dn_accum,
    bg4_group_routes,
    bg4_gu_tile,
    bg4_dn_tile,
    bg4_reduce,
};
const stages = std.meta.tags(Stage);
const group_size = 256;
fn tileRows(rows: usize) usize {
    return if (rows >= 32) 32 else 8;
}

fn fused(_: Geometry, _: usize) bool {
    // Hardware-verified on Apple M5 Ultra: standalone 1x FWHT (2 + 8 TGs) beats
    // repeating FWHT across 256 GU / 128 DN decode TGs (+18 tok/s c=1, +38 tok/s c=4).
    return false;
}
const chunk_rows = 1024;

fn grouped(rows: usize) bool {
    return rows >= 6;
}

fn tileCols(stage: Stage, rows: usize) usize {
    const bm = tileRows(rows);
    return switch (stage) {
        .bg4_gu_tile => if (bm == 32) 32 else 16,
        .bg4_dn_tile => if (bm == 32) 64 else 32,
        else => unreachable,
    };
}

// Each nonempty expert adds at most BM-1 padding entries. Round down
// because the number of slots reserved by the kernel is a multiple of BM.
fn tileCount(g: Geometry, rows: usize) usize {
    const pairs = rows * g.top;
    const bm = tileRows(rows);
    return (pairs + (bm - 1) * @min(pairs, g.experts)) / bm;
}

fn chunkLimit(g: Geometry) usize {
    // Keep the largest per-pair f32 scratch tensor at or below 64 MiB
    // for prefill. Very large shapes can still run one row at a time.
    const elems = 64 * 1024 * 1024 / @sizeOf(f32);
    return @max(1, @min(chunk_rows, elems / g.top / @max(g.d, g.inter)));
}

// MLX uses signed 32-bit grid axes. The wire permits very large MID
// values, always divisible by 256, which can only run one row per chunk.
fn guRows(mid: usize) usize {
    return if (mid <= std.math.maxInt(c_int) / (group_size / 16)) 16 else 256;
}

fn grid(m: Meta, stage: Stage, rows: usize) [3]c_int {
    const g = m.shape;
    return switch (stage) {
        .fwht_sign_rows => .{ ci(g.d / m.rot_gu * group_size), 1, ci(rows) },
        .bg4_gu_swiglu => .{ ci(g.inter / guRows(g.inter) * group_size), ci(g.top), ci(rows) },
        .fwht_dn_rows => .{ ci(g.inter / m.rot_dn * group_size), ci(g.top), ci(rows) },
        .bg4_dn_accum => .{ ci(g.d * 16), 1, ci(rows) },
        .bg4_group_routes => .{ group_size, 1, 1 },
        .bg4_gu_tile => .{ ci(g.inter / tileCols(.bg4_gu_tile, rows) * group_size), ci(tileCount(g, rows)), 1 },
        .bg4_dn_tile => .{ ci(g.d / tileCols(.bg4_dn_tile, rows) * group_size), ci(tileCount(g, rows)), 1 },
        .bg4_reduce => .{ ci(g.d), 1, ci(rows) },
    };
}

pub fn Backend(comptime mlx: type) type {
    return struct {
        const Self = @This();
        layers: std.AutoHashMapUnmanaged(usize, Layer) = .empty,
        kernel_cache: [stages.len][6]?Kernel = @splat(@splat(null)),

        pub fn deinit(self: *Self, a: std.mem.Allocator) void {
            self.layers.deinit(a);
            for (&self.kernel_cache) |*row| {
                for (row) |*slot| {
                    if (slot.*) |k| {
                        _ = mlx.mlx_fast_metal_kernel_free(k);
                        slot.* = null;
                    }
                }
            }
        }

        fn rateSlot(rate: u8) usize {
            return switch (rate) {
                0 => 0,
                15 => 1,
                20 => 2,
                25 => 3,
                30 => 4,
                35 => 5,
                else => unreachable,
            };
        }

        fn getKernel(self: *Self, comptime stage: Stage, rate: u8) !Kernel {
            const si = comptime std.mem.indexOfScalar(Stage, stages, stage).?;
            const ri = rateSlot(rate);
            if (self.kernel_cache[si][ri]) |k| return k;
            const k = try kernel(stage, rate);
            self.kernel_cache[si][ri] = k;
            return k;
        }

        pub fn payloadBytes(self: *const Self) u64 {
            var it = self.layers.valueIterator();
            var total: u64 = 0;
            while (it.next()) |layer| total += layer.meta.bytes();
            return total;
        }

        pub fn lookup(self: *const Self, gate: A) ?*const Layer {
            if (self.layers.count() == 0) return null;
            return self.layers.getPtr(@intFromPtr(gate.ctx));
        }

        /// The shared binder requires three projection names even when a
        /// plugin owns the banks. Use views of existing sign vectors as
        /// handles. No dense expert or extra backing storage is allocated.
        /// The map owns the views, and copies of an MLP retain their keys.
        pub fn prepare(self: *Self, a: std.mem.Allocator, w: anytype, cfg: anytype, s: Stream) !void {
            var name: [256]u8 = undefined;
            for (0..cfg.num_hidden_layers) |li| {
                const base = try std.fmt.bufPrint(&name, "{s}.layers.{d}.mlp.switch_mlp", .{ cfg.weight_prefix, li });
                var key: [256]u8 = undefined;
                if (w.get(try std.fmt.bufPrint(&key, "{s}.bg4_meta", .{base})) == null) continue;
                if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return error.Bg4RequiresMetal;
                if (cfg.dist_shard != null or cfg.dist_span != null) return error.Bg4UnsupportedPartition;
                const layer = try self.load(a, w, base, li, .{
                    .d = cfg.hidden_size,
                    .inter = cfg.moe_intermediate_size,
                    .experts = cfg.num_experts,
                    .top = cfg.num_experts_per_tok,
                });
                var gate: A = undefined;
                inline for (.{ "gate", "up", "down" }, 0..) |proj, j| {
                    const tail = "." ++ proj ++ "_proj.";
                    inline for (.{ "weight", "scales", "biases", "expert_scale" }) |leaf| {
                        if (w.get(try std.fmt.bufPrint(&key, "{s}" ++ tail ++ leaf, .{base})) != null)
                            return error.Bg4ConflictingProjection;
                    }
                    const vec = if (j == 2) layer.sign_dn else layer.sign_gu;
                    var w_view = mlx.mlx_array_new();
                    errdefer if (w_view.ctx != null) {
                        _ = mlx.mlx_array_free(w_view);
                    };
                    try mlx.check(mlx.mlx_reshape(&w_view, vec, &.{ 1, 1, -1 }, 3, s));
                    const w_handle = w_view;
                    try w.put(try std.fmt.bufPrint(&key, "{s}" ++ tail ++ "weight", .{base}), w_view);
                    w_view = mlx.mlx_array_new();
                    // Bind a zero-copy scales view too so maybeTransposeForBf16 sees sc.ctx != null
                    // and leaves switch_*_w untouched (preserving the lookup handle identity).
                    var s_view = mlx.mlx_array_new();
                    errdefer if (s_view.ctx != null) {
                        _ = mlx.mlx_array_free(s_view);
                    };
                    try mlx.check(mlx.mlx_reshape(&s_view, vec, &.{ 1, 1, -1 }, 3, s));
                    try w.put(try std.fmt.bufPrint(&key, "{s}" ++ tail ++ "scales", .{base}), s_view);
                    s_view = mlx.mlx_array_new();
                    if (j == 0) gate = w_handle;
                }
                try self.layers.put(a, @intFromPtr(gate.ctx), layer);
            }
        }

        /// Fail closed if a binder ever substitutes an array or a dense MLP.
        pub fn checkBound(self: *const Self, layers: anytype, expected: usize) !void {
            if (expected == 0) return;
            var found: usize = 0;
            for (layers) |*lw| {
                if (lw.mlp != .moe) continue;
                const mw = &lw.mlp.moe;
                if (self.lookup(mw.switch_gate_w) == null) continue;
                if (mw.per_expert_scale != null or mw.gate_expert_scale.ctx != null or mw.up_expert_scale.ctx != null)
                    return error.Bg4ConflictingProjection;
                found += 1;
            }
            if (found != expected) return error.Bg4BindingMismatch;
        }

        const A = mlx.mlx_array;
        const Kernel = mlx.mlx_fast_metal_kernel;
        const Stream = mlx.mlx_stream;
        const Projection = struct { words: A, scale: A };
        const Bank = struct { gu: Projection, dn: Projection };
        const HotProjection = struct {
            words: A,
            scales: A,
            biases: A,

            fn alias(p: Projection) HotProjection {
                return .{ .words = p.words, .scales = p.scale, .biases = p.scale };
            }
        };
        const HotBank = struct { gu: HotProjection, dn: HotProjection };
        pub const Layer = struct {
            meta: Meta,
            map: A,
            sign_gu: A,
            sign_dn: A,
            hot: ?HotBank,
            hi: Bank,
            lo: ?Bank,
            kernels: [stages.len]Kernel,

            pub fn deinit(_: Layer) void {}

            pub fn appendArrays(self: Layer, vec: mlx.mlx_vector_array) !void {
                if (self.hot) |hot| {
                    for ([_]HotProjection{ hot.gu, hot.dn }) |proj| {
                        for ([_]A{ proj.words, proj.scales, proj.biases }) |arr|
                            try mlx.check(mlx.mlx_vector_array_append_value(vec, arr));
                    }
                }
                for ([_]?Bank{ self.hi, self.lo }) |opt| {
                    const bank = opt orelse continue;
                    for ([_]A{ bank.gu.words, bank.gu.scale, bank.dn.words, bank.dn.scale }) |arr|
                        try mlx.check(mlx.mlx_vector_array_append_value(vec, arr));
                }
            }

            // Batch and sequence axes are independent. Only chunked inputs need views.
            pub fn forward(self: *const Layer, x: A, ids: A, scores: A, s: Stream) !A {
                const sh = mlx.getShape(x);
                const geom = self.meta.shape;
                const rows = mlx.mlx_array_size(x) / geom.d;
                if (sh.len == 0 or sh[sh.len - 1] != geom.d or rows == 0 or rows > std.math.maxInt(c_int) or
                    mlx.mlx_array_size(ids) != rows * geom.top or mlx.mlx_array_size(scores) != rows * geom.top)
                    return error.Bg4BadInput;
                switch (mlx.mlx_array_dtype(ids)) {
                    .uint32, .int32 => {},
                    else => return error.Bg4BadInput,
                }
                switch (mlx.mlx_array_dtype(x)) {
                    .float16, .bfloat16, .float32 => {},
                    else => return error.Bg4BadInput,
                }
                const limit = chunkLimit(geom);
                if (rows <= limit) return self.run(x, ids, scores, rows, sh, s);

                const parts = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(parts);
                var start: usize = 0;
                while (start < rows) : (start += limit) {
                    const end = @min(rows, start + limit);
                    const xx = try slice(x, geom.d, start, end, s);
                    defer _ = mlx.mlx_array_free(xx);
                    const ii = try slice(ids, geom.top, start, end, s);
                    defer _ = mlx.mlx_array_free(ii);
                    const ww = try slice(scores, geom.top, start, end, s);
                    defer _ = mlx.mlx_array_free(ww);
                    const part = try self.run(xx, ii, ww, end - start, &.{ ci(end - start), ci(geom.d) }, s);
                    defer _ = mlx.mlx_array_free(part);
                    try mlx.check(mlx.mlx_vector_array_append_value(parts, part));
                }
                var flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(flat);
                try mlx.check(mlx.mlx_concatenate_axis(&flat, parts, 0, s));
                var result = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(result);
                try mlx.check(mlx.mlx_reshape(&result, flat, sh.ptr, @intCast(sh.len), s));
                return result;
            }

            fn slice(x: A, width: usize, start: usize, end: usize, s: Stream) !A {
                var flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(flat);
                try mlx.check(mlx.mlx_reshape(&flat, x, &.{ -1, ci(width) }, 2, s));
                var view = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(view);
                try mlx.check(mlx.mlx_slice(&view, flat, &.{ ci(start), 0 }, 2, &.{ ci(end), ci(width) }, 2, &.{ 1, 1 }, 2, s));
                return view;
            }

            fn run(self: *const Layer, x: A, ids: A, scores: A, rows: usize, out: []const c_int, s: Stream) !A {
                const m = self.meta;
                const h = self.hi;
                // Absent banks reuse hi handles. NHOT=0 compiles out all affine reads.
                const q = self.hot orelse HotBank{ .gu = .alias(h.gu), .dn = .alias(h.dn) };
                const l = self.lo orelse h;
                const g = m.shape;
                const act_shape = &[_]c_int{ ci(rows), ci(g.top), ci(g.inter) };
                const fuse = fused(g, rows);
                const xr = if (fuse) x else try self.launch(.fwht_sign_rows, rows, &.{ x, self.sign_gu }, &.{ ci(rows), ci(g.d) }, .float32, s);
                defer if (!fuse) {
                    _ = mlx.mlx_array_free(xr);
                };
                const tiles = grouped(rows);
                const order: ?A = if (tiles) try self.launch(.bg4_group_routes, rows, &.{ ids, self.map }, &.{ci(tileCount(g, rows) * tileRows(rows))}, .uint32, s) else null;
                defer if (order) |arr| {
                    _ = mlx.mlx_array_free(arr);
                };
                const gu = [_]A{ xr, ids, self.map, h.gu.words, h.gu.scale, l.gu.words, l.gu.scale, q.gu.words, q.gu.scales, q.gu.biases };
                const raw = if (tiles)
                    try self.launch(.bg4_gu_tile, rows, &(gu ++ [_]A{order.?}), act_shape, .float32, s)
                else
                    try self.launch(.bg4_gu_swiglu, rows, &(gu ++ [_]A{self.sign_gu}), act_shape, .float32, s);
                defer _ = mlx.mlx_array_free(raw);
                const act = if (fuse) raw else try self.launch(.fwht_dn_rows, rows, &.{ raw, self.sign_dn }, act_shape, .float32, s);
                defer if (!fuse) {
                    _ = mlx.mlx_array_free(act);
                };
                const dn = [_]A{ act, ids, self.map, h.dn.words, h.dn.scale, l.dn.words, l.dn.scale, q.dn.words, q.dn.scales, q.dn.biases };
                if (!tiles)
                    return self.launch(.bg4_dn_accum, rows, &(dn ++ [_]A{ scores, self.sign_dn }), out, mlx.mlx_array_dtype(x), s);
                const partials = try self.launch(.bg4_dn_tile, rows, &(dn ++ [_]A{order.?}), &.{ ci(rows), ci(g.top), ci(g.d) }, .float32, s);
                defer _ = mlx.mlx_array_free(partials);
                return self.launch(.bg4_reduce, rows, &.{ partials, scores }, out, mlx.mlx_array_dtype(x), s);
            }

            fn launch(self: *const Layer, comptime stage: Stage, rows: usize, inputs: []const A, shape: []const c_int, dtype: mlx.mlx_dtype, s: Stream) !A {
                return apply(stage, self.kernels[comptime std.mem.indexOfScalar(Stage, stages, stage).?], self.meta, rows, inputs, shape, dtype, s);
            }
        };

        fn kernel(comptime stage: Stage, rate: u8) !Kernel {
            const fields = [_][*:0]const u8{ "ids", "remap", "hi_words", "hi_scale", "lo_words", "lo_scale", "hot_words", "hot_scales", "hot_biases" };
            const names: []const [*:0]const u8 = switch (stage) {
                .fwht_sign_rows, .fwht_dn_rows => &.{ "src", "signs" },
                .bg4_group_routes => &.{ "ids", "remap" },
                .bg4_gu_swiglu => &([_][*:0]const u8{"xr"} ++ fields ++ [_][*:0]const u8{"sign_gu"}),
                .bg4_gu_tile => &([_][*:0]const u8{"xr"} ++ fields ++ [_][*:0]const u8{"order"}),
                .bg4_dn_tile => &([_][*:0]const u8{"act"} ++ fields ++ [_][*:0]const u8{"order"}),
                .bg4_reduce => &.{ "partials", "scores" },
                .bg4_dn_accum => &([_][*:0]const u8{"act"} ++ fields ++ [_][*:0]const u8{ "scores", "sign_dn" }),
            };
            const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
            defer _ = mlx.mlx_vector_string_free(ins);
            const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"result"}, 1);
            defer _ = mlx.mlx_vector_string_free(outs);
            const name: [*:0]const u8 = if (rate == 0) @tagName(stage) else switch (rate) {
                inline 15, 20, 25, 30, 35 => |r| std.fmt.comptimePrint("{s}_r{d}", .{ @tagName(stage), r }),
                else => unreachable,
            };
            const k = mlx.mlx_fast_metal_kernel_new(name, ins, outs, comptime section(@tagName(stage)), comptime section("common"), true, false);
            if (k.ctx == null) return error.MetalKernelCompileFailed;
            return k;
        }

        fn apply(comptime stage: Stage, k: Kernel, m: Meta, rows: usize, inputs: []const A, shape: []const c_int, dtype: mlx.mlx_dtype, s: Stream) !A {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            const g = grid(m, stage, rows);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g[0], g[1], g[2]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group_size, 1, 1));
            const arg = mlx.mlx_fast_metal_kernel_config_add_template_arg_int;
            if (stage == .bg4_group_routes) {
                try mlx.check(arg(cfg, "EXPERTS", ci(m.shape.experts)));
                try mlx.check(arg(cfg, "PAIRS", ci(rows * m.shape.top)));
                try mlx.check(arg(cfg, "CAPACITY", ci(tileCount(m.shape, rows) * tileRows(rows))));
            } else {
                try mlx.check(arg(cfg, "WIDTH", ci(m.shape.d)));
                if (stage != .fwht_sign_rows) {
                    try mlx.check(arg(cfg, "MID", ci(m.shape.inter)));
                    try mlx.check(arg(cfg, "TOP", ci(m.shape.top)));
                }
            }
            if (stage == .bg4_group_routes or stage == .bg4_gu_tile or stage == .bg4_dn_tile)
                try mlx.check(arg(cfg, "BM", ci(tileRows(rows))));
            if (stage == .fwht_sign_rows or stage == .fwht_dn_rows)
                try mlx.check(arg(cfg, "ROT", ci(if (stage == .fwht_sign_rows) m.rot_gu else m.rot_dn)));
            if (stage == .bg4_gu_swiglu or stage == .bg4_dn_accum)
                try mlx.check(arg(cfg, "ROT", ci(if (stage == .bg4_gu_swiglu) m.rot_gu else m.rot_dn)));
            if (stage == .bg4_gu_swiglu)
                try mlx.check(arg(cfg, "GU_ROWS", ci(guRows(m.shape.inter))));
            const gu = stage == .bg4_gu_swiglu or stage == .bg4_gu_tile;
            if (gu or stage == .bg4_dn_accum or stage == .bg4_dn_tile) {
                try mlx.check(arg(cfg, "EXPERTS", ci(m.shape.experts)));
                try mlx.check(arg(cfg, "NHOT", ci(m.n_hot)));
                try mlx.check(arg(cfg, "HOT_BITS", m.hot_bits));
                try mlx.check(arg(cfg, "NHI", ci(m.hi.count)));
                try mlx.check(arg(cfg, "RHI", if (gu) m.hi.gu else m.hi.dn));
                try mlx.check(arg(cfg, "RLO", if (gu) m.lo.gu else m.lo.dn));
            }
            if (stage == .bg4_dn_accum or stage == .bg4_reduce)
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, @intCast(shape.len), dtype));
            const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
            var result = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result);
            try mlx.check(mlx.mlx_vector_array_get(&result, ov, 0));
            return result;
        }

        fn get(w: anytype, base: []const u8, comptime tail: []const u8, dt: mlx.mlx_dtype, shape: []const c_int) !A {
            var buf: [256]u8 = undefined;
            const arr = w.get(try std.fmt.bufPrint(&buf, "{s}." ++ tail, .{base})) orelse return error.Bg4MissingTensor;
            if (mlx.mlx_array_dtype(arr) != dt or !std.mem.eql(c_int, mlx.getShape(arr), shape)) return error.Bg4BadTensor;
            return arr;
        }

        fn projection(w: anytype, base: []const u8, comptime key: []const u8, n: usize, rows: usize, cols: usize, rate: u8) !Projection {
            return .{
                .words = try get(w, base, key ++ ".stream", .uint32, &.{ ci(n), ci(rows), ci(rowWords(cols, rate)) }),
                .scale = try get(w, base, key ++ ".scale", .float16, &.{ ci(n), ci(rows) }),
            };
        }

        fn bankOf(w: anytype, base: []const u8, comptime key: []const u8, t: Tier, geom: Geometry) !Bank {
            return .{
                .gu = try projection(w, base, key ++ ".gu", t.count, 2 * geom.inter, geom.d, t.gu),
                .dn = try projection(w, base, key ++ ".dn", t.count, geom.d, geom.inter, t.dn),
            };
        }

        fn hotProjection(w: anytype, base: []const u8, comptime key: []const u8, n: usize, rows: usize, cols: usize, bits: u8) !HotProjection {
            const groups = &[_]c_int{ ci(n), ci(rows), ci(cols / 64) };
            var sbuf: [256]u8 = undefined;
            const sc = w.get(try std.fmt.bufPrint(&sbuf, "{s}." ++ key ++ ".scales", .{base})) orelse return error.Bg4MissingTensor;
            const sdt = mlx.mlx_array_dtype(sc);
            if ((sdt != .float16 and sdt != .bfloat16) or !std.mem.eql(c_int, mlx.getShape(sc), groups)) return error.Bg4BadTensor;
            return .{
                .words = try get(w, base, key ++ ".weight", .uint32, &.{ ci(n), ci(rows), ci(cols / 32 * bits) }),
                .scales = sc,
                .biases = try get(w, base, key ++ ".biases", sdt, groups),
            };
        }

        fn hotBank(w: anytype, base: []const u8, m: *Meta) !?HotBank {
            if (m.n_hot == 0) {
                var buf: [256]u8 = undefined;
                inline for (.{ "gu", "dn" }) |proj| {
                    inline for (.{ "weight", "scales", "biases" }) |leaf| {
                        if (w.get(try std.fmt.bufPrint(&buf, "{s}.hot." ++ proj ++ "." ++ leaf, .{base})) != null)
                            return error.Bg4UnexpectedBank;
                    }
                }
                return null;
            }
            var name: [256]u8 = undefined;
            const gu = w.get(try std.fmt.bufPrint(&name, "{s}.hot.gu.weight", .{base})) orelse return error.Bg4MissingTensor;
            const shape = mlx.getShape(gu);
            if (shape.len != 3 or m.shape.d % 64 != 0 or m.shape.inter % 64 != 0) return error.Bg4BadTensor;
            const bits: u8 = if (shape[2] == ci(m.shape.d / 4)) 8 else if (shape[2] == ci(m.shape.d / 16 * 3)) 6 else return error.Bg4BadTensor;
            const bank = HotBank{
                .gu = try hotProjection(w, base, "hot.gu", m.n_hot, 2 * m.shape.inter, m.shape.d, bits),
                .dn = try hotProjection(w, base, "hot.dn", m.n_hot, m.shape.d, m.shape.inter, bits),
            };
            m.hot_bits = bits;
            return bank;
        }

        fn signs(w: anytype, base: []const u8, comptime key: []const u8, n: usize) !A {
            const arr = try get(w, base, key, .float32, &.{ci(n)});
            try mlx.check(mlx.mlx_array_eval(arr));
            try validateSigns((mlx.mlx_array_data_float32(arr) orelse return error.Bg4BadSign)[0..n]);
            return arr;
        }

        pub fn load(self: *Self, a: std.mem.Allocator, w: anytype, base: []const u8, li: usize, geom: Geometry) !Layer {
            var buf: [256]u8 = undefined;
            const raw = try get(w, base, "bg4_meta", .int32, &.{12});
            try mlx.check(mlx.mlx_array_eval(raw));
            var m = try validateMeta((mlx.mlx_array_data_int32(raw) orelse return error.Bg4BadMeta)[0..12], li, geom);
            const map = try get(w, base, "bg4_map", .int32, &.{ci(geom.experts)});
            try mlx.check(mlx.mlx_array_eval(map));
            try validateMap(a, (mlx.mlx_array_data_int32(map) orelse return error.Bg4BadMap)[0..geom.experts], geom.experts);
            const sg = try signs(w, base, "bg4_sign_gu", geom.d);
            const sd = try signs(w, base, "bg4_sign_dn", geom.inter);
            const hot = try hotBank(w, base, &m);
            const hi = try bankOf(w, base, "bg4_hi", m.hi, geom);
            const lo = if (m.lo.count != 0) try bankOf(w, base, "bg4_lo", m.lo, geom) else null;
            if (lo == null) {
                inline for (.{ "gu.stream", "gu.scale", "dn.stream", "dn.scale" }) |tail| {
                    if (w.get(try std.fmt.bufPrint(&buf, "{s}.bg4_lo." ++ tail, .{base})) != null)
                        return error.Bg4UnexpectedBank;
                }
            }
            var kernels: [stages.len]Kernel = undefined;
            inline for (stages, 0..) |stage, i| {
                kernels[i] = try self.getKernel(stage, switch (stage) {
                    .bg4_gu_swiglu, .bg4_gu_tile => m.hi.gu,
                    .bg4_dn_accum, .bg4_dn_tile => m.hi.dn,
                    else => 0,
                });
            }
            return .{
                .meta = m,
                .map = map,
                .sign_gu = sg,
                .sign_dn = sd,
                .hot = hot,
                .hi = hi,
                .lo = lo,
                .kernels = kernels,
            };
        }
    };
}

const testing = std.testing;
const sample_shape = Geometry{ .d = 2048, .inter = 512, .experts = 256, .top = 8 };
const sample_meta = [_]i32{ 3001, 3, 0, 96, 160, 35, 30, 25, 20, 1024, 256, 1 };

test "BG4v3 all signed bytes match the shipping decoder, including cross-word edges" {
    // FNV-1a over all 2048 signed bytes of the same patterned row decoded
    // by deepseek_v41/bg4_v3_dispatch.zig, in group and then lane order.
    const expected = [_]u64{ 0x69b6b0f38c2147c1, 0x38913a09dbb6fd1d, 0x544f2c4080ae2951, 0x98469936de4ebfb7, 0x6dcf2c2b9419d339 };
    var words: [224]u32 = undefined;
    for (&words, 0..) |*p, i| p.* = 0x2f012567 +% @as(u32, @intCast(i)) *% 0x9e3779b9;
    for (rates, expected, 0..) |r, want, i| {
        try testing.expectEqual(96 + 32 * i, rowWords(2048, r));
        var hash = std.hash.Fnv1a_64.init();
        for (0..512) |g| {
            const bytes = decodeI8At(words[0..rowWords(2048, r)], coarseWords(2048, r), g, r);
            hash.update(std.mem.asBytes(&bytes));
        }
        try testing.expectEqual(want, hash.final());
    }
}

test "BG4v3 validates version, partition, rates, flags and block geometry" {
    const m = try validateMeta(&sample_meta, 3, sample_shape);
    try testing.expectEqual(160, m.lo.count);
    var sole = sample_meta;
    sole[3] = 256;
    sole[4] = 0;
    for ([_]i32{ 256, 512, 1024 }) |gu| for ([_]i32{ 256, 512 }) |dn| {
        sole[9] = gu;
        sole[10] = dn;
        try testing.expectEqual(0, (try validateMeta(&sole, 3, sample_shape)).lo.count);
    };
    try testing.expectError(error.Bg4BadMeta, validateMeta(sole[0..11], 3, sample_shape));
    for ([_]usize{ 0, 1, 2, 3, 4, 11 }, [_]i32{ 3000, 2, 1, 0, -1, 0 }) |i, bad| {
        var raw = sample_meta;
        raw[i] = bad;
        try testing.expectError(error.Bg4BadMeta, validateMeta(&raw, 3, sample_shape));
    }
    for (5..9) |i| {
        var raw = sole;
        raw[i] = 21;
        try testing.expectError(error.Bg4BadRate, validateMeta(&raw, 3, sample_shape));
    }
    for (9..11) |i| {
        var raw = sample_meta;
        raw[i] = 128;
        try testing.expectError(error.Bg4BadRotation, validateMeta(&raw, 3, sample_shape));
    }
    inline for (.{ "d", "inter", "top" }, .{ 1536, 384, 257 }) |field, value| {
        var shape = sample_shape;
        @field(shape, field) = value;
        try testing.expectError(error.Bg4BadGeometry, validateMeta(&sample_meta, 3, shape));
    }
}

test "BG4v3 permutations and signs reject holes, duplicates, sentinels and nonfinite values" {
    try validateMap(testing.allocator, &.{ 3, 2, 0, 1 }, 4);
    for ([_][]const i32{ &.{ 1, 1 }, &.{ -1, 0 }, &.{ 0, 2 }, &.{0} }) |map|
        try testing.expectError(error.Bg4BadMap, validateMap(testing.allocator, map, 2));
    try validateSigns(&.{ 1, -1 });
    for ([_]f32{ 0, 1.01, std.math.nan(f32), std.math.inf(f32) }) |v|
        try testing.expectError(error.Bg4BadSign, validateSigns(&.{v}));
}

test "BG4v3 exact safetensors payload for mixed and uniform layers" {
    const m = try validateMeta(&sample_meta, 3, sample_shape);
    const common = 48 + 4 * (256 + 2048 + 512);
    const high = 1024 * (224 * 4 + 2) + 2048 * (48 * 4 + 2);
    const low = 1024 * (160 * 4 + 2) + 2048 * (32 * 4 + 2);
    try testing.expectEqual(common + 96 * high + 160 * low, m.bytes());
    var raw = sample_meta;
    raw[3] = 256;
    raw[4] = 0;
    try testing.expectEqual(common + 256 * high, (try validateMeta(&raw, 3, sample_shape)).bytes());
}

test "BG4v3 grid covers every token, expert and row, including short final chunks" {
    const m = try validateMeta(&sample_meta, 3, sample_shape);
    for ([_]usize{ 1, 4, 8, 128, 256, 257, 1023, 1024, 1025, 8191, 8192, 16385 }) |n| {
        try testing.expectEqual(1024, chunkLimit(m.shape));
        var done: usize = 0;
        while (done < n) {
            const chunk = @min(n - done, chunkLimit(m.shape));
            const rx = grid(m, .fwht_sign_rows, chunk);
            const gu = grid(m, .bg4_gu_swiglu, chunk);
            const dn = grid(m, .bg4_dn_accum, chunk);
            try testing.expectEqual([3]c_int{ 512, 1, ci(chunk) }, rx);
            try testing.expectEqual([3]c_int{ 8192, 8, ci(chunk) }, gu);
            try testing.expectEqual([3]c_int{ 32768, 1, ci(chunk) }, dn);
            try testing.expectEqual([3]c_int{ 512, 8, ci(chunk) }, grid(m, .fwht_dn_rows, chunk));
            const tiles = ci(tileCount(m.shape, chunk));
            try testing.expectEqual([3]c_int{ if (chunk >= 32) 4096 else 8192, tiles, 1 }, grid(m, .bg4_gu_tile, chunk));
            try testing.expectEqual([3]c_int{ if (chunk >= 32) 8192 else 16384, tiles, 1 }, grid(m, .bg4_dn_tile, chunk));
            try testing.expectEqual([3]c_int{ 2048, 1, ci(chunk) }, grid(m, .bg4_reduce, chunk));
            done += chunk;
        }
        try testing.expectEqual(n, done);
    }
    var wide = m;
    wide.shape.inter = 1 << 28;
    try testing.expectEqual(1, chunkLimit(wide.shape));
    try testing.expectEqual([3]c_int{ 1 << 28, 8, 1 }, grid(wide, .bg4_gu_swiglu, 1));
    inline for (stages) |tag| _ = comptime section(@tagName(tag));
}

fn testProjection(a: std.mem.Allocator, rand: std.Random, n: usize, k: usize, r: u8) !RefProjection {
    const stream = try a.alloc(u32, n * rowWords(k, r));
    for (stream) |*word| word.* = rand.int(u32);
    const scales = try a.alloc(f16, n);
    for (scales, 0..) |*v, idx| v.* = @floatCast(0.125 + @as(f32, @floatFromInt(idx % 7)) / 32);
    return .{ .stream = stream, .scale = scales };
}

fn testAffine(a: std.mem.Allocator, rand: std.Random, rows: usize, k: usize) !RefProjection {
    const stream = try a.alloc(u32, rows * k / 4);
    for (stream) |*word| word.* = rand.int(u32);
    const scales = try a.alloc(f16, rows * k / 64);
    const biases = try a.alloc(f16, scales.len);
    for (scales, biases, 0..) |*sc, *bi, j| {
        sc.* = if (j % 3 == 0) -0.001953125 else 0.0009765625;
        bi.* = sc.* * (if (j % 5 == 0) @as(f16, -136) else -128);
    }
    return .{ .stream = stream, .scale = scales, .biases = biases };
}

// Independent dense oracle. Recover each original weight by multiplying
// the decoded row by the explicit Sylvester matrix, then by the signs.
fn denseDot(p: RefProjection, r: u8, n: usize, x: []const f64, sign: []const f32, rot: usize) f64 {
    const stride = if (p.biases != null) x.len / 4 else rowWords(x.len, r);
    const row = p.stream[n * stride ..][0..stride];
    var sum: f64 = 0;
    for (0..x.len / 4) |g| {
        var weights: [4]f64 = undefined;
        if (p.biases) |bias| {
            const sb = n * (x.len / 64) + g / 16;
            const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, row[g]));
            for (&weights, bytes) |*w, q| w.* = @as(f64, @floatFromInt(q)) * p.scale[sb] + bias[sb];
        } else {
            for (&weights, decodeI8At(row, coarseWords(x.len, r), g, r)) |*w, q|
                w.* = @as(f64, @floatFromInt(q)) * @as(f64, p.scale[n]) * rateUnit(r);
        }
        for (weights, 0..) |z, lane| {
            const col = g * 4 + lane;
            const b = col / rot * rot;
            for (0..rot) |j| {
                const w = if (@popCount((col - b) & j) % 2 == 0) z else -z;
                sum += x[b + j] * sign[b + j] * w;
            }
        }
    }
    return sum / @sqrt(@as(f64, @floatFromInt(rot)));
}

test "BG4v3 unclamped routed forward matches dense signed Sylvester reconstruction" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(3001);
    const rand = prng.random();
    const n = 256;
    const m = try validateMeta(&.{ 3001, 0, 0, 1, 1, 35, 30, 15, 25, 256, 256, 1 }, 0, .{ .d = n, .inter = n, .experts = 2, .top = 2 });
    var x: [n]f64 = undefined;
    var sg: [n]f32 = undefined;
    var sd: [n]f32 = undefined;
    for (&x, &sg, &sd) |*v, *g, *d| {
        v.* = 10 * (rand.float(f64) - 0.5);
        g.* = if (rand.boolean()) 1 else -1;
        d.* = if (rand.boolean()) 1 else -1;
    }
    var banks: [2]RefBank = undefined;
    for (&banks, [_]Tier{ m.hi, m.lo }) |*b, t| {
        b.* = .{ .gu = try testProjection(a, rand, 2 * n, n, t.gu), .dn = try testProjection(a, rand, n, n, t.dn) };
    }
    var got: [n]f64 = undefined;
    try forwardRef(a, m, &.{ 1, 0 }, &sg, &sd, null, banks[0], banks[1], &x, &.{ 0, 1 }, &.{ 0.13, 0.67 }, &got);
    var want: [n]f64 = @splat(0);
    var above_limit = false;
    for (banks, [_]Tier{ m.hi, m.lo }, [_]f64{ 0.67, 0.13 }) |b, t, score| {
        var act: [n]f64 = undefined;
        for (&act, 0..) |*v, j| {
            const gate = denseDot(b.gu, t.gu, j, &x, &sg, n);
            const up = denseDot(b.gu, t.gu, j + n, &x, &sg, n);
            if (gate > 10 and @abs(up) > 1) above_limit = true;
            v.* = gate * up / (1 + @exp(-gate));
        }
        for (&want, 0..) |*v, j| v.* += score * denseDot(b.dn, t.dn, j, &act, &sd, n);
    }
    try testing.expect(above_limit);
    for (got, want) |actual, expected| try testing.expect(@abs(actual - expected) < 1e-5);

    // Route the last hot slot between two BG4 experts under a nonidentity map.
    const hybrid = try validateMeta(&.{ 3001, 0, 2, 1, 1, 35, 30, 15, 25, 256, 256, 1 }, 0, .{ .d = n, .inter = n, .experts = 4, .top = 3 });
    const hot = RefBank{ .gu = try testAffine(a, rand, 4 * n, n), .dn = try testAffine(a, rand, 2 * n, n) };
    try forwardRef(a, hybrid, &.{ 3, 1, 0, 2 }, &sg, &sd, hot, banks[0], banks[1], &x, &.{ 0, 1, 3 }, &.{ 0.13, 0.2, 0.67 }, &got);
    var hot_act: [n]f64 = undefined;
    for (&hot_act, 0..) |*v, j| {
        const gate = denseDot(hot.gu, 8, 2 * n + j, &x, &sg, n);
        const up = denseDot(hot.gu, 8, 3 * n + j, &x, &sg, n);
        v.* = gate * up / (1 + @exp(-gate));
    }
    for (got, want, 0..) |actual, cold, j| {
        const expected = cold + 0.2 * denseDot(hot.dn, 8, n + j, &hot_act, &sd, n);
        try testing.expectApproxEqAbs(expected, actual, 1e-8);
    }
}

test "BG4v3 orthonormal FWHT never mixes adjacent rotation blocks" {
    var original: [2048]f64 = undefined;
    var signs: [2048]f32 = undefined;
    for (&original, &signs, 0..) |*v, *sign, j| {
        v.* = @as(f64, @floatFromInt(j % 23)) - 11;
        sign.* = if (j % 3 == 0) -1 else 1;
    }
    for ([_]usize{ 256, 512, 1024 }) |block| {
        var actual = original;
        rotate(&actual, &signs, block);
        for (actual, 0..) |v, j| {
            const start = j / block * block;
            var expected: f64 = 0;
            for (0..block) |k| {
                const entry = if (@popCount(k & (j % block)) % 2 == 0) original[start + k] else -original[start + k];
                expected += signs[start + k] * entry;
            }
            try testing.expectApproxEqAbs(expected / @sqrt(@as(f64, @floatFromInt(block))), v, 1e-12);
        }
    }
}

// Exercise the actual launch builder without linking MLX on CPU-only hosts.
const Trace = struct {
    const mlx_dtype = enum { uint32, float32, float16 };
    const mlx_array = u32;
    const mlx_stream = void;
    const mlx_fast_metal_kernel = Stage;
    const mlx_vector_array = []const u32;
    const Config = struct {
        dims: [3]c_int = undefined,
        elems: usize = 1,
        dtype: mlx_dtype = undefined,
        nhot: c_int = -1,
        hot_bits: c_int = -1,
        bm: c_int = 0,
        rot: c_int = 0,
        capacity: c_int = 0,
        nhi: c_int = -1,
        rhi: c_int = 0,
        rlo: c_int = 0,
    };
    var config: Config = .{};
    var calls: [6]Stage = undefined;
    var count: usize = 0;
    var meta: Meta = undefined;
    var rows: usize = undefined;
    var appended: [14]u32 = undefined;
    var appended_count: usize = 0;

    fn mlx_vector_array_append_value(_: mlx_vector_array, arr: u32) bool {
        appended[appended_count] = arr;
        appended_count += 1;
        return true;
    }

    fn check(ok: bool) !void {
        try testing.expect(ok);
    }
    fn mlx_array_new() u32 {
        return 0;
    }
    fn mlx_array_free(_: u32) void {}
    fn mlx_array_dtype(_: u32) mlx_dtype {
        return .float16;
    }
    fn mlx_vector_array_new_data(p: [*]const u32, n: usize) mlx_vector_array {
        return p[0..n];
    }
    fn mlx_vector_array_new() mlx_vector_array {
        return &.{};
    }
    fn mlx_vector_array_free(_: mlx_vector_array) void {}
    fn mlx_vector_array_get(v: *u32, _: mlx_vector_array, _: usize) bool {
        v.* = @intCast(100 + count);
        return true;
    }
    fn mlx_fast_metal_kernel_config_new() *Config {
        config = .{};
        return &config;
    }
    fn mlx_fast_metal_kernel_config_free(_: *Config) void {}
    fn mlx_fast_metal_kernel_config_set_grid(c: *Config, x: c_int, y: c_int, z: c_int) bool {
        c.dims = .{ x, y, z };
        return x > 0 and @mod(x, 256) == 0 and y > 0 and z > 0;
    }
    fn mlx_fast_metal_kernel_config_set_thread_group(_: *Config, x: c_int, y: c_int, z: c_int) bool {
        return x == 256 and y == 1 and z == 1;
    }
    fn mlx_fast_metal_kernel_config_add_template_arg_int(c: *Config, name: [*:0]const u8, value: c_int) bool {
        if (std.mem.eql(u8, std.mem.span(name), "BM")) c.bm = value;
        if (std.mem.eql(u8, std.mem.span(name), "ROT")) c.rot = value;
        if (std.mem.eql(u8, std.mem.span(name), "CAPACITY")) c.capacity = value;
        if (std.mem.eql(u8, std.mem.span(name), "HOT_BITS")) {
            c.hot_bits = value;
            return value == 0 or value == 6 or value == 8;
        }
        if (std.mem.eql(u8, std.mem.span(name), "NHOT")) {
            c.nhot = value;
            return value >= 0;
        }
        if (std.mem.eql(u8, std.mem.span(name), "NHI")) c.nhi = value;
        if (std.mem.eql(u8, std.mem.span(name), "RHI")) c.rhi = value;
        if (std.mem.eql(u8, std.mem.span(name), "RLO")) c.rlo = value;
        return value > 0;
    }
    fn mlx_fast_metal_kernel_config_add_template_arg_dtype(_: *Config, _: [*:0]const u8, dt: mlx_dtype) bool {
        return dt == .float16;
    }
    fn mlx_fast_metal_kernel_config_add_output_arg(c: *Config, p: [*]const c_int, n: usize, dt: mlx_dtype) bool {
        c.dtype = dt;
        for (p[0..n]) |v| c.elems *= @intCast(v);
        return true;
    }
    fn mlx_fast_metal_kernel_apply(_: *mlx_vector_array, k: Stage, inputs: mlx_vector_array, c: *Config, _: void) bool {
        calls[count] = k;
        count += 1;
        const pairs = rows * meta.shape.top;
        const bm: usize = if (rows >= 32) 32 else 8;
        const tiles = (pairs + (bm - 1) * @min(pairs, meta.shape.experts)) / bm;
        if ((k == .bg4_group_routes or k == .bg4_gu_tile or k == .bg4_dn_tile) and c.bm != bm) return false;
        const gu = k == .bg4_gu_swiglu or k == .bg4_gu_tile;
        if (gu or k == .bg4_dn_accum or k == .bg4_dn_tile) {
            if (c.rhi != (if (gu) meta.hi.gu else meta.hi.dn) or c.rlo != (if (gu) meta.lo.gu else meta.lo.dn)) return false;
            if (c.hot_bits != meta.hot_bits or c.nhot != meta.n_hot or c.nhi != meta.hi.count) return false;
            if (inputs.len != @as(usize, if (k == .bg4_dn_accum) 12 else 11)) return false;
            if ((inputs[3] == inputs[5]) != (meta.lo.count == 0)) return false;
            const q: [3]u32 = if (meta.n_hot == 0) .{ inputs[3], inputs[4], inputs[4] } else if (gu) .{ 15, 16, 17 } else .{ 18, 19, 20 };
            if (!std.mem.eql(u32, inputs[7..10], &q)) return false;
            if (k == .bg4_gu_swiglu and (inputs[10] != 2 or c.rot != meta.rot_gu or inputs[0] != @as(u32, if (fused(meta.shape, rows)) 12 else 101))) return false;
            if (k == .bg4_dn_accum and (inputs[10] != 14 or inputs[11] != 3 or c.rot != meta.rot_dn or inputs[0] != @as(u32, if (fused(meta.shape, rows)) 101 else 103))) return false;
            if (k == .bg4_gu_tile or k == .bg4_dn_tile) {
                if (c.dims[1] != tiles or inputs[10] != 102) return false;
            }
        } else if (inputs.len != 2) return false;
        return switch (k) {
            .bg4_group_routes => c.dtype == .uint32 and c.elems == tiles * bm and c.capacity == tiles * bm,
            .bg4_gu_swiglu, .bg4_gu_tile, .fwht_dn_rows => c.dtype == .float32 and c.elems == pairs * meta.shape.inter,
            .fwht_sign_rows => c.dtype == .float32 and c.elems == rows * meta.shape.d,
            .bg4_dn_tile => c.dtype == .float32 and c.elems == pairs * meta.shape.d,
            .bg4_reduce, .bg4_dn_accum => c.dtype == .float16 and c.elems == rows * meta.shape.d,
        };
    }
};

test "BG4v3 decode and tiled launch sequences, bank aliases, shapes and rate arguments" {
    const B = Backend(Trace);
    for (rates, 0..) |r, i| {
        for ([_][3]i32{ .{ 0, 256, 0 }, .{ 0, 96, 160 }, .{ 2, 4, 2 }, .{ 3, 5, 0 } }) |counts| {
            var raw = sample_meta;
            raw[2..5].* = counts;
            var shape = sample_shape;
            shape.experts = @intCast(counts[0] + counts[1] + counts[2]);
            raw[5..9].* = .{ r, rates[(i + 1) % 5], rates[(i + 2) % 5], rates[(i + 3) % 5] };
            Trace.meta = try validateMeta(&raw, 3, shape);
            if (counts[0] == 2) Trace.meta.hot_bits = 6;
            var layer = B.Layer{
                .meta = Trace.meta,
                .map = 1,
                .sign_gu = 2,
                .sign_dn = 3,
                .hi = .{ .gu = .{ .words = 4, .scale = 5 }, .dn = .{ .words = 6, .scale = 7 } },
                .hot = if (counts[0] > 0) .{
                    .gu = .{ .words = 15, .scales = 16, .biases = 17 },
                    .dn = .{ .words = 18, .scales = 19, .biases = 20 },
                } else null,
                .lo = if (counts[2] > 0) .{ .gu = .{ .words = 8, .scale = 9 }, .dn = .{ .words = 10, .scale = 11 } } else null,
                .kernels = stages[0..stages.len].*,
            };
            Trace.appended_count = 0;
            try layer.appendArrays(&.{});
            const start: usize = if (counts[0] > 0) 0 else 6;
            const end: usize = if (counts[2] > 0) 14 else 10;
            const arrays = [_]u32{ 15, 16, 17, 18, 19, 20, 4, 5, 6, 7, 8, 9, 10, 11 };
            try testing.expectEqualSlices(u32, arrays[start..end], Trace.appended[0..Trace.appended_count]);
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 15, 16, 17, 32, 64, 129, 300, 1024 }) |rows| {
                Trace.rows = rows;
                Trace.count = 0;
                _ = try layer.run(12, 13, 14, rows, &.{ ci(rows), 2048 }, {});
                const want: []const Stage = if (rows < 6)
                    &.{ .fwht_sign_rows, .bg4_gu_swiglu, .fwht_dn_rows, .bg4_dn_accum }
                else
                    &.{ .fwht_sign_rows, .bg4_group_routes, .bg4_gu_tile, .fwht_dn_rows, .bg4_dn_tile, .bg4_reduce };
                try testing.expectEqualSlices(Stage, want, Trace.calls[0..Trace.count]);
            }
            for ([_][2]usize{ .{ 5120, 512 }, .{ 2048, 1024 }, .{ 5120, 1024 } }) |dims| {
                layer.meta.shape.d = dims[0];
                layer.meta.shape.inter = dims[1];
                Trace.meta = layer.meta;
                Trace.rows = 1;
                Trace.count = 0;
                _ = try layer.run(12, 13, 14, 1, &.{ 1, ci(dims[0]) }, {});
                try testing.expectEqualSlices(Stage, &.{ .fwht_sign_rows, .bg4_gu_swiglu, .fwht_dn_rows, .bg4_dn_accum }, Trace.calls[0..Trace.count]);
            }
        }
    }
}

test "BG4v3 hot counts partition the permutation and bill exact affine g64 bytes" {
    const geom = Geometry{ .d = 2048, .inter = 512, .experts = 8, .top = 2 };
    const common = 48 + 4 * (8 + 2048 + 512);
    const hot = 1024 * (2048 + 32 * 4) + 2048 * (512 + 8 * 4);
    const high = 1024 * (224 * 4 + 2) + 2048 * (48 * 4 + 2);
    const low = 1024 * (160 * 4 + 2) + 2048 * (32 * 4 + 2);
    var raw = sample_meta;
    for ([_][3]i32{ .{ 2, 4, 2 }, .{ 3, 5, 0 } }) |counts| {
        raw[2..5].* = counts;
        const m = try validateMeta(&raw, 3, geom);
        try validateMap(testing.allocator, &.{ 2, 7, 0, 3, 5, 6, 1, 4 }, m.shape.experts);
        try testing.expectError(error.Bg4BadMap, validateMap(testing.allocator, &.{ 2, 7, 0, 3, 5, 6, 0, 4 }, m.shape.experts));
        const want = common + hot * @as(u64, @intCast(counts[0])) + high * m.hi.count + low * m.lo.count;
        try testing.expectEqual(want, m.bytes());
    }
    for ([_][3]i32{ .{ -1, 7, 2 }, .{ 1, 0, 7 }, .{ 4, 5, -1 }, .{ 2, 4, 1 }, .{ 2147483647, 2147483647, 2 } }) |bad| {
        raw[2..5].* = bad;
        try testing.expectError(error.Bg4BadMeta, validateMeta(&raw, 3, geom));
    }
}

test "BG4v3 requires exactly six correctly typed and shaped hot arrays only for hybrid layers" {
    const Mock = struct {
        const mlx_dtype = enum { uint32, float16, bfloat16 };
        const mlx_array = struct { dt: mlx_dtype, shape: []const c_int };
        const mlx_fast_metal_kernel = void;
        const mlx_stream = void;
        const keys = [_][]const u8{ "x.hot.gu.weight", "x.hot.gu.scales", "x.hot.gu.biases", "x.hot.dn.weight", "x.hot.dn.scales", "x.hot.dn.biases" };
        const shapes = [_][3]c_int{ .{ 2, 1024, 512 }, .{ 2, 1024, 32 }, .{ 2, 1024, 32 }, .{ 2, 2048, 128 }, .{ 2, 2048, 8 }, .{ 2, 2048, 8 } };
        const six_gu = [3]c_int{ 2, 1024, 384 };
        const six_dn = [3]c_int{ 2, 2048, 96 };
        const bad_gu = [3]c_int{ 2, 1024, 385 };
        gu6: bool = false,
        dn6: bool = false,
        bad: bool = false,
        missing: ?usize = null,
        only: ?usize = null,
        wrong_type: ?usize = null,
        wrong_shape: ?usize = null,

        fn get(self: @This(), key: []const u8) ?mlx_array {
            for (keys, 0..) |k, j| {
                if (!std.mem.eql(u8, key, k) or self.missing == j or (self.only != null and self.only != j)) continue;
                const sh: []const c_int = if (self.wrong_shape == j) shapes[j][0..2] else if (j == 0 and self.bad) &bad_gu else if (j == 0 and self.gu6) &six_gu else if (j == 3 and self.dn6) &six_dn else &shapes[j];
                return .{ .dt = if ((j % 3 == 0) != (self.wrong_type == j)) .uint32 else .float16, .shape = sh };
            }
            return null;
        }
        fn mlx_array_dtype(arr: mlx_array) mlx_dtype {
            return arr.dt;
        }
        fn getShape(arr: mlx_array) []const c_int {
            return arr.shape;
        }
    };
    const B = Backend(Mock);
    var pure = try validateMeta(&sample_meta, 3, sample_shape);
    var raw = sample_meta;
    raw[2..4].* = .{ 2, 94 };
    var hybrid = try validateMeta(&raw, 3, sample_shape);
    try testing.expect((try B.hotBank(Mock{}, "x", &hybrid)) != null);
    try testing.expect((try B.hotBank(Mock{ .only = 6 }, "x", &pure)) == null);
    try testing.expectEqual(0, pure.hot_bits);
    try testing.expectEqual(8, hybrid.hot_bits);
    const eight = hybrid.bytes();
    try testing.expect((try B.hotBank(Mock{ .gu6 = true, .dn6 = true }, "x", &hybrid)) != null);
    try testing.expectEqual(6, hybrid.hot_bits);
    try testing.expectEqual(eight - 2 * 786432, hybrid.bytes());
    for ([_]Mock{ .{ .gu6 = true }, .{ .dn6 = true }, .{ .bad = true } }) |mock|
        try testing.expectError(error.Bg4BadTensor, B.hotBank(mock, "x", &hybrid));
    for (0..6) |j| {
        try testing.expectError(error.Bg4UnexpectedBank, B.hotBank(Mock{ .only = j }, "x", &pure));
        try testing.expectError(error.Bg4MissingTensor, B.hotBank(Mock{ .missing = j }, "x", &hybrid));
        try testing.expectError(error.Bg4BadTensor, B.hotBank(Mock{ .wrong_type = j }, "x", &hybrid));
        try testing.expectError(error.Bg4BadTensor, B.hotBank(Mock{ .wrong_shape = j }, "x", &hybrid));
    }
}

test "BG4v3 MLX g64 six bit crossing words and both scale signs" {
    const words = [_]u32{
        0x440c2040, 0xa2481c61, 0x3ce34c2c, 0x544d2450, 0xa6585d65, 0x7de75c6d,
        0x648e2860, 0xaa689e69, 0xbeeb6cae, 0x74cf2c70, 0xae78df6d, 0xffef7cef,
        0xbbf3dfbf, 0x5db7e39e, 0xc31cb3d3, 0xabb2dbaf, 0x59a7a29a, 0x8218a392,
        0x9b71d79f, 0x55976196, 0x41149351, 0x8b30d38f, 0x51872092, 0x00108310,
    };
    const p = RefProjection{ .stream = &words, .scale = &.{ 1, -1 }, .biases = &.{ 0, 63 } };
    for (0..2) |n| for (0..64) |j| {
        var x: [64]f64 = @splat(0);
        x[j] = 1;
        try testing.expectEqual(@as(f64, @floatFromInt(j)), p.dot(&x, n, 6));
    };
}

test "BG4v3 BM32 grid changes at 32 rows and covers worst case padding" {
    const m = try validateMeta(&sample_meta, 3, sample_shape);
    try testing.expectEqual([3]c_int{ 8192, 248, 1 }, grid(m, .bg4_gu_tile, 31));
    try testing.expectEqual([3]c_int{ 4096, 256, 1 }, grid(m, .bg4_gu_tile, 32));
    try testing.expectEqual([3]c_int{ 8192, 504, 1 }, grid(m, .bg4_dn_tile, 1024));
}
