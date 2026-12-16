//! Resident DeepSeek-V4.1 routed experts. Instantiate Backend from deepseek_v41.zig.
//! No new global quantization mode, process-wide cache or inference-thread I/O.
//! The layout and routing tests run without MLX or an Apple SDK.
//! Attribution: the zero-LUT Q3 SWAR codebook multipliers (K0/K1) in
//! kernels/swar_t128_mlx_serve.metal originate from Morrowmake/fitq (Apache-2.0;
//! see NOTICE and LICENSE-APACHE-2.0).
const std = @import("std");
const D = 5120;
const I = 2304;
const E = 384;
const TOP = 6;
const PRUNED = std.math.minInt(i32);

const Rates = [3]u8; // w1, w3, w2
const all_rates = [_]u8{ 20, 25, 30, 35 };

fn rateIndex(rate: u8) usize {
    return (rate - 15) / 5;
}

fn coarseWords(k: usize, rate: u8) usize {
    return k / 128 * @as(usize, if (rate == 15 or rate == 25 or rate == 35) 6 else 4);
}

fn fineWords(k: usize, rate: u8) usize {
    if (rate == 15) return 0;
    return k / 32 * @as(usize, if (rate >= 30) 2 else 1);
}

pub const Profile = struct {
    rates: Rates = @splat(0),
    int8_min: u8 = 0,
    hot_count: u16 = 0,
    edge1: bool = false,
    edge39: bool = false,
    legacy: bool = false,
    keep: u16 = 0,

    pub fn native(p: Profile, li: usize) bool {
        return (li == 0 and p.keep == 0) or (p.edge1 and li == 1) or (p.edge39 and li == 39);
    }

    pub fn hot(p: Profile) usize {
        return p.hot_count;
    }

    fn layout(p: Profile, li: usize) [9]i32 {
        return if (p.legacy)
            .{ 1, ci(li), p.rates[0], ci(p.hot()), 1024, 256, 1, 0, 0 }
        else
            .{ if (p.keep == 0) 2 else 3, ci(li), p.rates[0], p.rates[1], p.rates[2], ci(p.hot()), 1024, 256, 1 };
    }

    fn named(name: []const u8) ?Profile {
        if (std.mem.eql(u8, name, "Univ-v4.2-Asym48")) return .{ .rates = .{ 25, 25, 35 }, .hot_count = 48 };
        if (std.mem.eql(u8, name, "Univ-v4.2-192G-Asym16")) return .{ .rates = .{ 20, 20, 30 }, .hot_count = 16 };
        if (std.mem.eql(u8, name, "Univ-v4.1-Asym256")) return .{ .rates = .{ 25, 25, 30 }, .hot_count = 88 };
        if (std.mem.eql(u8, name, "Univ-v4.1-192G")) return .{ .rates = .{ 20, 20, 25 }, .hot_count = 32 };
        if (std.mem.eql(u8, name, "Univ-v4-2Bank")) return .{ .rates = @splat(25), .hot_count = 110 };
        if (std.mem.eql(u8, name, "Univ-v4-3b")) return .{ .rates = @splat(30) };
        if (std.mem.eql(u8, name, "Generic-v2")) return .{ .rates = @splat(30), .edge1 = true, .edge39 = true, .legacy = true };
        if (std.mem.eql(u8, name, "Hybrid-v2")) return .{ .rates = @splat(25), .hot_count = 128, .legacy = true };
        if (std.mem.eql(u8, name, "Generic-v3-Asym283")) return .{ .rates = .{ 25, 25, 35 }, .edge39 = true };
        if (std.mem.eql(u8, name, "Generic-v3-Tight")) return .{ .rates = @splat(30) };
        if (std.mem.eql(u8, name, "Hybrid-v3-256K")) return .{ .rates = .{ 20, 20, 25 }, .hot_count = 128 };
        if (std.mem.eql(u8, name, "Hybrid-v3-Lean")) return .{ .rates = @splat(25), .hot_count = 112 };
        if (std.mem.eql(u8, name, "EN-EU-Code-192G")) return .{ .rates = .{ 25, 25, 30 }, .hot_count = 112, .keep = 256 };
        if (std.mem.eql(u8, name, "EN-EU-Code-Sub100G")) return .{ .rates = @splat(15), .hot_count = 48, .keep = 192 };
        return null;
    }
};

/// Absence preserves the stock path. Legacy profiles retain the five-key schema.
pub fn parse(root: std.json.ObjectMap) error{UnsupportedDsv41Config}!Profile {
    const v = root.get("swar_trellis128_v1") orelse return .{};
    const bad = error.UnsupportedDsv41Config;
    if (v != .object) return bad;
    const name = v.object.get("profile") orelse return bad;
    const a = v.object.get("int8_min_rows") orelse return bad;
    const gu = v.object.get("rot_gu") orelse return bad;
    const dn = v.object.get("rot_down") orelse return bad;
    const fold = v.object.get("d_scale_folded") orelse return bad;
    if (name != .string or a != .integer or gu != .integer or dn != .integer or fold != .bool or
        !fold.bool or gu.integer != 1024 or dn.integer != 256) return bad;
    var p = Profile.named(name.string) orelse return bad;
    if (v.object.count() != 5) {
        if (p.legacy or v.object.count() != 8) return bad;
        for ([_][]const u8{ "rate_w1", "rate_w3", "rate_w2" }, &p.rates) |key, *rate| {
            const r = v.object.get(key) orelse return bad;
            if (r != .integer) return bad;
            rate.* = switch (r.integer) {
                15 => if (p.keep == 192) 15 else return bad,
                20, 25, 30, 35 => @intCast(r.integer),
                else => return bad,
            };
        }
    }
    p.int8_min = switch (a.integer) {
        0, 3, 4, 8, 16, 64 => @intCast(a.integer),
        else => return bad,
    };
    return p;
}

fn ci(x: usize) c_int {
    return @intCast(x);
}

/// Hot slots encode -(slot+1). Cold slots are nonnegative. Each slot occurs once.
fn validateMap(map: []const i32, hot: usize) !void {
    _ = try coldCount(map, hot, 0);
}

fn coldCount(map: []const i32, hot: usize, keep: usize) !usize {
    const live = map.len - std.mem.count(i32, map, &.{PRUNED});
    if (map.len != E or hot > live or
        (keep == 0 and live != E) or
        (keep != 0 and (hot == 0 or hot == live or live > keep or live < (if (keep == 192) @as(usize, 168) else keep)))) return error.SwarBadMap;
    var seen: [E]bool = @splat(false);
    for (map) |v| {
        if (v == PRUNED) continue;
        if (v < -ci(hot) or v >= ci(live - hot)) return error.SwarBadMap;
        const pos: usize = @intCast(v + ci(hot));
        if (seen[pos]) return error.SwarBadMap;
        seen[pos] = true;
    }
    return live - hot;
}

fn checkBias(map: []const i32, bias: []const f32) !void {
    if (bias.len != E) return error.SwarBadBias;
    for (map, bias) |v, b| {
        if (!std.math.isFinite(b) or (if (v == PRUNED) b != -1e9 else b <= -1e8)) return error.SwarBadBias;
    }
}

const Tile = extern struct { expert: u32, first: u32, live: u32 };

/// One stable counting sort, once per wide layer. The three spans are MXFP4,
/// small cold groups, and A8 cold groups. One tile never writes another group.
const Plan = struct {
    order: []u32,
    inverse: []u32,
    slots: []u32,
    tiles: []Tile,
    hot_end: usize,
    mv_end: usize,

    fn build(arena: std.mem.Allocator, map: []const i32, ids: []const u32, threshold: usize) !Plan {
        if (ids.len == 0 or ids.len > 8192 * TOP or map.len != E) return error.SwarBadShape;
        var counts: [E]usize = @splat(0);
        var global: [E]usize = @splat(E);
        for (map, 0..) |v, e| {
            if (v == PRUNED) continue;
            global[if (v < 0) @as(usize, @intCast(-1 - v)) else E - 1 - @as(usize, @intCast(v))] = e;
        }
        for (ids) |e| {
            if (e >= E or map[e] == PRUNED) return error.SwarBadExpert;
            counts[e] += 1;
        }
        var next: [E]usize = undefined;
        const order = try arena.alloc(u32, ids.len);
        const inverse = try arena.alloc(u32, ids.len);
        const slots = try arena.alloc(u32, ids.len);
        const tiles = try arena.alloc(Tile, E + ids.len / 32);
        var ends: [3]usize = undefined;
        var nt: usize = 0;
        var pos: usize = 0;
        for (0..3) |part| {
            const start = pos;
            for (0..E) |j| {
                // Iterate in increasing bank-local order, as sortedBank requires.
                const e = global[if (part == 0) j else E - 1 - j];
                if (e == E) continue;
                const count = counts[e];
                const v = map[e];
                const which: usize = if (v < 0) 0 else if (threshold != 0 and count >= threshold) 2 else 1;
                if (count == 0 or which != part) continue;
                const slot: u32 = @intCast(if (v < 0) -1 - v else v);
                next[e] = pos;
                @memset(slots[pos..][0..count], slot);
                if (part == 2) {
                    var off: usize = 0;
                    while (off < count) : (off += 32) {
                        tiles[nt] = .{ .expert = slot, .first = @intCast(pos - start + off), .live = @intCast(@min(32, count - off)) };
                        nt += 1;
                    }
                }
                pos += count;
            }
            ends[part] = pos;
        }
        for (ids, 0..) |e, p| {
            order[next[e]] = @intCast(p);
            inverse[p] = @intCast(next[e]);
            next[e] += 1;
        }
        return .{ .order = order, .inverse = inverse, .slots = slots, .tiles = tiles[0..nt], .hot_end = ends[0], .mv_end = ends[1] };
    }
};

// A top-6 route has distinct slots per token, so M bounds the per-expert
// fan-in at decode. Wide sorted groups below the A8 threshold fit in 64.
fn batchWidth(count: usize) usize {
    for ([_]usize{ 2, 4, 8, 16, 32 }) |width| if (count <= width) return width;
    return 64;
}

const Groups = struct {
    data: []u32,
    width: usize,

    /// The same [expert, live, pairs...] ABI as the GPU planner, compact
    /// because wide() already knows the number of distinct cold experts.
    fn sorted(arena: std.mem.Allocator, slots: []const u32) !Groups {
        var max_count: usize = 1;
        var runs: usize = 0;
        var i: usize = 0;
        while (i < slots.len) {
            const first = i;
            while (i < slots.len and slots[i] == slots[first]) i += 1;
            max_count = @max(max_count, i - first);
            runs += (i - first + 63) / 64;
        }
        const width = batchWidth(max_count);
        const data = try arena.alloc(u32, runs * (width + 2));
        @memset(data, 0);
        i = 0;
        var cursor: usize = 0;
        while (i < slots.len) : (cursor += width + 2) {
            const first = i;
            data[cursor] = slots[i];
            while (i < slots.len and slots[i] == slots[first] and i - first < width) : (i += 1) {
                data[cursor + 2 + i - first] = @intCast(i);
            }
            data[cursor + 1] = @intCast(i - first);
        }
        return .{ .data = data, .width = width };
    }
};

fn section(comptime bundle: []const u8, comptime key: []const u8) [:0]const u8 {
    @setEvalBranchQuota(5_000_000);
    const tag = "// @section " ++ key ++ "\n";
    const start = (std.mem.indexOf(u8, bundle, tag) orelse @compileError("missing Metal section: " ++ key)) + tag.len;
    const stop = std.mem.indexOfPos(u8, bundle, start, "// @section ") orelse @compileError("unterminated Metal section");
    return bundle[start..stop] ++ "\n";
}

/// All weight handles are borrowed from resident.Weights, except the small
/// decoded routing tables on m.owned. Model owns the pipelines, Scope owns ops.
pub fn Backend(comptime mlx: type, comptime ds: type, comptime bundle: []const u8) type {
    return struct {
        const A = mlx.mlx_array;
        const K = mlx.mlx_fast_metal_kernel;
        const Cfg = mlx.mlx_fast_metal_kernel_config;
        const Scope = ds.Scope;
        const Model = ds.Dsv41Model;
        const none: A = .{ .ctx = null };
        const common = section(bundle, "common");
        const fwht = common ++ section(bundle, "fwht");
        const Projection = struct { coarse: A, fine: A, srow: A, coarse_v: A = none, fine_v: A = none, srow_v: A = none, rate: u8 };
        const Schedule = union(enum) { solo: A, batch: A, mm: A };
        const Hot = struct { gu: ds.Bank, dn: ds.Bank, gu_v: ds.Bank = .{ .w = none }, dn_v: ds.Bank = .{ .w = none }, count: usize = 0, ids: A, mask: A };
        pub const Layer = struct {
            gu: Projection, // fused gu or just w1 when up is present
            up: ?Projection = null,
            dn: Projection,
            n_cold: usize = 0,
            sign_gu: A,
            sign_dn: A,
            map: A,
            hot: ?Hot,
        };

        const Decode = struct {
            prep: K = .{},
            proj: K = .{},
            ffn_proj: K = .{},
            act: K = .{},

            fn build(self: *Decode, comptime a8: bool) !void {
                const tail = if (a8) "_a8" else "_mv";
                const header = comptime fwht ++ section(bundle, "transforms");
                const prep_body = comptime section(bundle, "decode_prepare") ++
                    (if (a8) section(bundle, "decode_pad") else "") ++ section(bundle, "decode_rotate") ++
                    (if (a8) section(bundle, "decode_rotate_a8") else "") ++ section(bundle, "decode_save");
                self.prep = try ds.buildKernel(
                    "swar_decode_prepare" ++ tail,
                    &.{ "x", "signs", "bank", "idx" },
                    if (a8) &.{ "groups", "xr", "xq", "ascale" } else &.{ "groups", "xr" },
                    prep_body,
                    comptime header ++ section(bundle, "route_header"),
                );
                const args = [_][*:0]const u8{ "x", "coarse", "fine", "srow", "groups", "wts", "src", "hw", "hs" };
                const mm_body = comptime if (a8)
                    section(bundle, "decode_mm") ++ section(bundle, "qmm_core") ++ section(bundle, "decode_store")
                else
                    "";
                const proj_hdr = comptime header ++ ds.swar_fp4_header ++ "\n" ++ (if (a8) section(bundle, "mpp") else "");
                const proj_body = comptime section(bundle, "decode_project") ++ mm_body ++ section(bundle, "decode_mv") ++ section(bundle, "decode_epilogue");
                self.proj = try ds.buildKernel(
                    "swar_decode_project" ++ tail,
                    if (a8) &(args ++ [_][*:0]const u8{ "xq", "ascale" }) else &args,
                    &.{"y"},
                    proj_body,
                    proj_hdr,
                );
                const ffn_args = args ++ [_][*:0]const u8{ "sw", "ss", "s_in" };
                self.ffn_proj = try ds.buildKernel(
                    "swar_ffn_project" ++ tail,
                    if (a8) &(ffn_args ++ [_][*:0]const u8{ "xq", "ascale" }) else &ffn_args,
                    &.{ "y", "s_out" },
                    comptime section(bundle, "ffn_shared_proj") ++ proj_body,
                    proj_hdr,
                );
                self.act = try ds.buildKernel(
                    "swar_decode_act" ++ tail,
                    &.{ "gu", "wts", "signs", "groups" },
                    if (a8) &.{ "y", "xq", "ascale" } else &.{"y"},
                    comptime section(bundle, "decode_act") ++ (if (a8) section(bundle, "decode_quant") else ""),
                    header,
                );
            }

            fn deinit(self: Decode) void {
                for ([_]K{ self.prep, self.proj, self.ffn_proj, self.act }) |k| if (k.ctx != null) {
                    _ = mlx.mlx_fast_metal_kernel_free(k);
                };
            }
        };

        pub const Kernels = struct {
            dec: [2]Decode = .{ .{}, .{} },
            sum: K = .{},
            sum_hc: K = .{},
            wide_red: K = .{},
            short: K = .{},
            short_hc: K = .{},
            gu_a8: K = .{},
            dn_a8: K = .{},
            profile: Profile,
            rotate: K = .{},
            group: K = .{},
            batch: K = .{},
            mv: [5]K = @splat(.{}),
            act: K = .{},
            mm: [5]K = @splat(.{}),

            pub fn init(p: Profile, nax: bool) !Kernels {
                var self: Kernels = .{ .profile = p };
                errdefer self.deinit();
                if (!nax) self.profile.int8_min = 0;
                self.rotate = try ds.buildKernel("swar_t128_rht1024", &.{ "x", "signs" }, &.{"y"}, comptime section(bundle, "swar_t128_rht1024"), fwht);
                self.act = try ds.buildKernel("swiglu_rht256_fused", &.{ "gu", "wts", "signs" }, &.{"y"}, comptime section(bundle, "swiglu_rht256_fused"), fwht);
                self.group = try ds.buildKernel("swar_t128_group", &.{"ids"}, &.{"groups"}, comptime section(bundle, "swar_t128_group"), common);
                self.batch = try ds.buildKernel("swar_t128_qmv_batch", &.{ "x", "coarse", "fine", "srow", "groups" }, &.{"y"}, comptime section(bundle, "qmv_batch") ++ section(bundle, "qmv_core"), common);
                self.wide_red = try ds.buildKernel("swar_wide_reduce", &.{ "joined", "inv" }, &.{"y"}, comptime section(bundle, "wide_reduce"), common);
                if (p.rates[0] == p.rates[1]) {
                    try self.dec[0].build(false);
                    if (self.profile.int8_min != 0 and self.profile.int8_min <= ds.region_rows) try self.dec[1].build(true);
                    self.short = try ds.buildKernel("swar_short_down", &.{ "x", "coarse", "fine", "srow", "groups", "hw", "hs" }, &.{"y"}, comptime section(bundle, "short_down") ++ section(bundle, "decode_mv") ++ section(bundle, "short_sum"), common ++ ds.swar_fp4_header);
                    self.short_hc = try ds.buildKernel("swar_short_down_hc", &.{ "x", "coarse", "fine", "srow", "groups", "hw", "hs", "sact", "sw", "ss", "res", "post", "comb" }, &.{"y"}, comptime section(bundle, "short_down_hc") ++ section(bundle, "decode_mv") ++ section(bundle, "short_sum_hc"), common ++ ds.swar_fp4_header);
                    self.sum = try ds.buildKernel("swar_decode_sum", &.{"dn"}, &.{"y"}, comptime section(bundle, "decode_sum"), common);
                    self.sum_hc = try ds.buildKernel("swar_decode_sum_hc", &.{ "dn", "sdn", "res", "post", "comb" }, &.{"y"}, comptime section(bundle, "decode_sum_hc"), common);
                }
                if (self.profile.int8_min != 0) {
                    const header = comptime fwht ++ section(bundle, "transforms");
                    self.gu_a8 = try ds.buildKernel("swar_rht1024_quant_a8", &.{ "x", "rows", "signs" }, &.{ "xq", "ascale" }, comptime section(bundle, "swar_rht1024_quant_a8"), header);
                    self.dn_a8 = try ds.buildKernel("swar_rht256_quant_a8", &.{ "gu", "wts", "signs" }, &.{ "xq", "ascale" }, comptime section(bundle, "swar_rht256_quant_a8"), header);
                }
                for (p.rates) |rate| {
                    if (rate != 15 and std.mem.indexOfScalar(u8, &all_rates, rate) == null) return error.SwarRate;
                    const i = rateIndex(rate);
                    if (self.mv[i].ctx != null) continue;
                    self.mv[i] = try ds.buildKernel(try name(false, rate), &.{ "x", "coarse", "fine", "srow", "ids" }, &.{"y"}, comptime section(bundle, "qmv") ++ section(bundle, "qmv_core"), common);
                    if (self.profile.int8_min != 0)
                        self.mm[i] = try ds.buildKernel(try name(true, rate), &.{ "xq", "coarse", "fine", "srow", "ascale", "tiles" }, &.{"y"}, comptime section(bundle, "qmm") ++ section(bundle, "qmm_wide_core"), common ++ comptime section(bundle, "mpp"));
                }
                return self;
            }

            fn name(mm: bool, rate: u8) ![*:0]const u8 {
                return switch (rate) {
                    15 => if (mm) "swar_t128_qmm_int8_1p5b" else "swar_t128_qmv_1p5b",
                    20 => if (mm) "swar_t128_qmm_int8_2b" else "swar_t128_qmv_2b",
                    25 => if (mm) "swar_t128_qmm_int8_2p5b" else "swar_t128_qmv_2p5b",
                    30 => if (mm) "swar_t128_qmm_int8_3b" else "swar_t128_qmv_3b",
                    35 => if (mm) "swar_t128_qmm_int8_3p5b" else "swar_t128_qmv_3p5b",
                    else => error.SwarRate,
                };
            }

            pub fn deinit(self: Kernels) void {
                for (self.dec) |dk| dk.deinit();
                for ([_]K{ self.rotate, self.group, self.batch, self.act, self.sum, self.sum_hc, self.wide_red, self.short, self.short_hc, self.gu_a8, self.dn_a8 } ++ self.mv ++ self.mm) |k|
                    if (k.ctx != null) {
                        _ = mlx.mlx_fast_metal_kernel_free(k);
                    };
            }
        };

        fn constantProjection(sc: *Scope, rate: u8, n: usize, k: usize) !Projection {
            const cs = coarseWords(k, rate);
            const fs = fineWords(k, rate);
            const scale = try sc.mul(try sc.ones(&.{ 1, ci(n) }, .float32), try sc.f(1.0 / 256.0));
            const coarse = try sc.zeros(&.{ 1, ci(n), ci(cs) }, .uint32);
            const fine = try sc.zeros(&.{ 1, ci(n), ci(@max(fs, 1)) }, .uint32);
            const srow = try sc.astype(scale, .float16);
            return .{
                .rate = rate,
                .coarse = coarse,
                .fine = fine,
                .srow = srow,
                .coarse_v = coarse,
                .fine_v = fine,
                .srow_v = srow,
            };
        }

        fn constantHot(sc: *Scope, n: usize, k: usize) !ds.Bank {
            // E2M1 code 2 is one. E8M0 scale 115 is 2^-12.
            return .{
                .w = try sc.mul(try sc.ones(&.{ 1, ci(n), ci(k / 8) }, .uint32), try sc.u(0x22222222)),
                .s = try sc.astype(try sc.mul(try sc.ones(&.{ 1, ci(n), ci(k / 32) }, .uint32), try sc.u(115)), .uint8),
                .qp = .{ .mode = .mxfp4, .bits = 4, .group_size = 32 },
            };
        }

        /// All-zero packed streams decode to -centre * unit / 256. A vector
        /// of ones has one nonzero coefficient per Hadamard block. Thus A8
        /// preserves these inputs and both projections have a closed form.
        pub fn testDevice(s: mlx.mlx_stream) !void {
            const a = std.testing.allocator;
            const m = try a.create(Model);
            defer a.destroy(m);
            m.act = .float32;
            var identity: [E]i32 = undefined;
            for (&identity, 0..) |*v, i| v.* = ci(i);
            for ([_]Rates{ @splat(15), @splat(20), @splat(25), @splat(30), @splat(35), .{ 25, 25, 35 }, .{ 20, 35, 25 } }) |rates| {
                const split = rates[0] != rates[1];
                m.swar = try Kernels.init(.{ .rates = rates, .int8_min = if (rates[0] == 25) 3 else 4 }, true);
                defer m.swar.?.deinit();
                var sc = Scope.init(a, s);
                defer sc.deinit();
                const b: Layer = .{
                    .gu = try constantProjection(&sc, rates[0], if (split) I else 2 * I, D),
                    .up = if (split) try constantProjection(&sc, rates[1], I, D) else null,
                    .dn = try constantProjection(&sc, rates[2], D, I),
                    .n_cold = 1,
                    .sign_gu = try sc.ones(&.{D}, .float32),
                    .sign_dn = try sc.ones(&.{I}, .float32),
                    .map = try sc.ints(&identity, &.{E}),
                    .hot = null,
                };
                try mlx.check(mlx.mlx_array_eval(b.map));
                const weights = [_]f32{ -22.5 * 0.125 / 256.0, -28.5 * 0.112 / 256.0, -27.5 * 0.112 / 256.0, -31.5 * 0.108 / 256.0, -30.0 * 0.115 / 256.0 };
                const g = weights[rateIndex(rates[0])] * (5 * 32);
                const u = weights[rateIndex(rates[1])] * (5 * 32);
                const want = TOP * (9 * 16) * weights[rateIndex(rates[2])] * g * u / (1.0 + @exp(-g));
                for ([_]usize{ 1, 2, 3, 4, 8, 32, 33, 48, 65 }) |rows| {
                    const x = try sc.ones(&.{ ci(rows), D }, .float32);
                    const idx = try sc.zeros(&.{ ci(rows), TOP }, .uint32);
                    const wts = try sc.ones(&.{ ci(rows), TOP }, .float32);
                    const y = try routed(&sc, m, &b, x, idx, wts);
                    try mlx.check(mlx.mlx_array_eval(y));
                    const got = mlx.mlx_array_data_float32(y) orelse return error.NoData;
                    for (got[0 .. rows * D]) |value| try std.testing.expectApproxEqAbs(want, value, 0.0001);
                }
            }
            // Hot-only, mixed QMV and mixed MPP. A zero cold down scale
            // isolates the native contribution and catches dummy hot picks.
            m.act = .bfloat16;
            m.swar = try Kernels.init(.{ .rates = @splat(25), .hot_count = 1, .int8_min = 3 }, true);
            defer m.swar.?.deinit();
            var hs = Scope.init(a, s);
            defer hs.deinit();
            var dn = try constantProjection(&hs, 25, D, I);
            dn.srow = try hs.zeros(&.{ 1, D }, .float16);
            dn.srow_v = dn.srow;
            const hot_gu = try constantHot(&hs, 2 * I, D);
            const hot_dn = try constantHot(&hs, D, I);
            const layer: Layer = .{
                .gu = try constantProjection(&hs, 25, 2 * I, D),
                .dn = dn,
                .n_cold = 1,
                .sign_gu = try hs.ones(&.{D}, .float32),
                .sign_dn = try hs.ones(&.{I}, .float32),
                .map = try hs.ints(&.{ -1, 0 }, &.{2}),
                .hot = .{ .gu = hot_gu, .dn = hot_dn, .gu_v = hot_gu, .dn_v = hot_dn, .count = 1, .ids = none, .mask = none },
            };
            for ([_]usize{ 1, 2, 3, 4, 8 }) |rows| {
                const x = try hs.ones(&.{ ci(rows), D }, .bfloat16);
                const wts = try hs.ones(&.{ ci(rows), TOP }, .float32);
                for ([_]usize{ 5, 6 }) |hot_picks| {
                    var picks: [8 * TOP]u32 = @splat(0);
                    for (0..rows) |r| picks[r * TOP + r % TOP] = @intCast(TOP - hot_picks);
                    const idx = try hs.reshape(try array(&hs, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                    const y = try routed(&hs, m, &layer, x, idx, wts);
                    try mlx.check(mlx.mlx_array_eval(y));
                    const got = mlx.mlx_array_data_float32(y) orelse return error.NoData;
                    // GU=1.25, rounded SwiGLU=1.2109375, rounded DN=0.6796875.
                    const want = @as(f32, @floatFromInt(hot_picks)) * 0.6796875;
                    for (got[0 .. rows * D]) |value| try std.testing.expectEqual(want, value);
                }
            }
            // Verify fused ffnDecode (routed + MXFP8 shared + hcExpand) against composed reference.
            m.cfg.dsv4_swiglu_limit = 10.0;
            var ds_ly: ds.Layer = undefined;
            const sgu_w = try hs.mul(try hs.ones(&.{ ci(2 * I), ci(D / 4) }, .uint32), try hs.u(0x38383838));
            const sgu_s = try hs.astype(try hs.mul(try hs.ones(&.{ ci(2 * I), ci(D / 32) }, .uint32), try hs.u(115)), .uint8);
            const sdn_w = try hs.mul(try hs.ones(&.{ ci(D), ci(I / 4) }, .uint32), try hs.u(0x38383838));
            const sdn_s = try hs.astype(try hs.mul(try hs.ones(&.{ ci(D), ci(I / 32) }, .uint32), try hs.u(115)), .uint8);
            ds_ly.shared[0] = .{ .w = none };
            ds_ly.shared[1] = .{ .w = none };
            ds_ly.shared_gu = .{ .w = sgu_w, .s = sgu_s, .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 } };
            ds_ly.shared[2] = .{ .w = sdn_w, .s = sdn_s, .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 } };
            for ([_]usize{ 1, 2, 3, 4, 8 }) |rows| {
                const x = try hs.ones(&.{ ci(rows), D }, .bfloat16);
                const wts = try hs.ones(&.{ ci(rows), TOP }, .float32);
                const x1 = try hs.astype(try hs.mul(try hs.ones(&.{ ci(rows), 4, D }, .float32), try hs.f(0.5)), .bfloat16);
                var post_buf: [8 * 4]f32 = undefined;
                var comb_buf: [8 * 16]f32 = undefined;
                for (0..rows) |r| {
                    post_buf[r * 4 + 0] = 1.0;
                    post_buf[r * 4 + 1] = 0.5;
                    post_buf[r * 4 + 2] = 2.0;
                    post_buf[r * 4 + 3] = -1.0;
                    for (0..16) |k| comb_buf[r * 16 + k] = 0.1 * @as(f32, @floatFromInt(k + 1));
                }
                const sp: ds.Split = .{
                    .pre = none,
                    .post = try hs.keep(mlx.mlx_array_new_data(&post_buf, &[_]c_int{ ci(rows), 4 }, 2, .float32)),
                    .comb = try hs.keep(mlx.mlx_array_new_data(&comb_buf, &[_]c_int{ ci(rows), 4, 4 }, 3, .float32)),
                };
                var picks: [8 * TOP]u32 = @splat(0);
                for (0..rows) |r| picks[r * TOP + r % TOP] = 1;
                const idx = try hs.reshape(try array(&hs, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                const fused = (try ffnDecode(&hs, m, &ds_ly, &layer, x, idx, wts, x1, &sp)).?;
                const ref = try ds.hcExpand(&hs, x1, try ds.withShared(&hs, m, &ds_ly, x, try routed(&hs, m, &layer, x, idx, wts)), &sp);
                const f32_got = try hs.astype(fused, .float32);
                const f32_ref = try hs.astype(ref, .float32);
                try mlx.check(mlx.mlx_array_eval(f32_got));
                try mlx.check(mlx.mlx_array_eval(f32_ref));
                const gptr = mlx.mlx_array_data_float32(f32_got) orelse return error.NoData;
                const rptr = mlx.mlx_array_data_float32(f32_ref) orelse return error.NoData;
                for (gptr[0 .. rows * 4 * D], rptr[0 .. rows * 4 * D]) |gv, rv| {
                    try std.testing.expectApproxEqAbs(rv, gv, 0.05);
                }
                if (rows >= 3) {
                    const z0 = try hs.zeros(&.{ ci(rows), D }, .float32);
                    const sdn_out = try ds.withShared(&hs, m, &ds_ly, x, z0);
                    const rhc = (try routedWithSharedHc(&hs, m, &layer, x, idx, wts, sdn_out, x1, &sp)).?;
                    const f32_rhc = try hs.astype(rhc, .float32);
                    try mlx.check(mlx.mlx_array_eval(f32_rhc));
                    const rhc_ptr = mlx.mlx_array_data_float32(f32_rhc) orelse return error.NoData;
                    for (rhc_ptr[0 .. rows * 4 * D], rptr[0 .. rows * 4 * D]) |gv, rv| {
                        try std.testing.expectApproxEqAbs(rv, gv, 0.05);
                    }
                    // Reject undersized sdn_out, post, comb, or shared MXFP8 scale shapes cleanly.
                    const bad_sdn = try hs.zeros(&.{ ci(rows), 1 }, .bfloat16);
                    try std.testing.expect((try routedWithSharedHc(&hs, m, &layer, x, idx, wts, bad_sdn, x1, &sp)) == null);
                    const bad_sp_post: ds.Split = .{ .pre = none, .post = try hs.zeros(&.{ ci(rows), 1 }, .float32), .comb = sp.comb };
                    try std.testing.expect((try routedWithSharedHc(&hs, m, &layer, x, idx, wts, sdn_out, x1, &bad_sp_post)) == null);
                    try std.testing.expect((try ffnDecode(&hs, m, &ds_ly, &layer, x, idx, wts, x1, &bad_sp_post)) == null);
                    const bad_sp_comb: ds.Split = .{ .pre = none, .post = sp.post, .comb = try hs.zeros(&.{ ci(rows), 4, 1 }, .float32) };
                    try std.testing.expect((try routedWithSharedHc(&hs, m, &layer, x, idx, wts, sdn_out, x1, &bad_sp_comb)) == null);
                    try std.testing.expect((try ffnDecode(&hs, m, &ds_ly, &layer, x, idx, wts, x1, &bad_sp_comb)) == null);
                    var bad_ly = ds_ly;
                    bad_ly.shared[2].s = try hs.zeros(&.{ 1, ci(I / 32) }, .uint8);
                    try std.testing.expect((try ffnDecode(&hs, m, &bad_ly, &layer, x, idx, wts, x1, &sp)) == null);
                }
            }
            // Verify distinct picks, partial second decode tile (35 hits on cold slot 0) at rows=18 and 33,
            // forced pruned and out-of-range picks (checked analytically per row), and hot=null pruned picks at rows=1..2.
            {
                const p_layer: Layer = .{
                    .gu = layer.gu,
                    .dn = try constantProjection(&hs, 25, D, I), // nonzero cold srow so dropped cold hits fail!
                    .n_cold = 1,
                    .sign_gu = layer.sign_gu,
                    .sign_dn = layer.sign_dn,
                    .map = try hs.ints(&.{ -1, 0, PRUNED }, &.{3}),
                    .hot = layer.hot,
                };
                const w25: f32 = -27.5 * 0.112 / 256.0;
                const g25: f32 = w25 * (5 * 32);
                const cold_one: f32 = (9 * 16) * w25 * g25 * g25 / (1.0 + @exp(-g25));
                for ([_]usize{ 18, 33 }) |rows| {
                    const x = try hs.ones(&.{ ci(rows), D }, .bfloat16);
                    const wts = try hs.ones(&.{ ci(rows), TOP }, .float32);
                    const x1 = try hs.zeros(&.{ ci(rows), 4, D }, .bfloat16);
                    var post_b: [33 * 4]f32 = undefined;
                    var comb_b: [33 * 16]f32 = @splat(0.0);
                    for (0..rows) |r| {
                        post_b[r * 4 + 0] = 1.0;
                        post_b[r * 4 + 1] = 0.0;
                        post_b[r * 4 + 2] = 0.0;
                        post_b[r * 4 + 3] = 0.0;
                    }
                    const sp: ds.Split = .{
                        .pre = none,
                        .post = try hs.keep(mlx.mlx_array_new_data(&post_b, &[_]c_int{ ci(rows), 4 }, 2, .float32)),
                        .comb = try hs.keep(mlx.mlx_array_new_data(&comb_b, &[_]c_int{ ci(rows), 4, 4 }, 3, .float32)),
                    };
                    var picks: [33 * TOP]u32 = @splat(0);
                    var row_hot: [33]usize = @splat(0);
                    var row_cold: [33]usize = @splat(0);
                    var cold_hits: usize = 0;
                    for (0..rows) |r| {
                        picks[r * TOP + 0] = 0; // hot
                        picks[r * TOP + 1] = 1; // cold
                        cold_hits += 1;
                        picks[r * TOP + 2] = if (cold_hits < 35) blk: {
                            cold_hits += 1;
                            break :blk 1;
                        } else 0;
                        picks[r * TOP + 3] = 0;
                        picks[r * TOP + 4] = if (r == 0) 2 else 0; // pruned on row 0
                        picks[r * TOP + 5] = if (r == 1) 99 else 0; // out-of-range gid on row 1
                        var hcnt: usize = 0;
                        var ccnt: usize = 0;
                        for (0..TOP) |s_i| {
                            if (picks[r * TOP + s_i] == 0) hcnt += 1 else if (picks[r * TOP + s_i] == 1) ccnt += 1;
                        }
                        row_hot[r] = hcnt;
                        row_cold[r] = ccnt;
                    }
                    const idx = try hs.reshape(try array(&hs, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                    // Zero shared output isolates exact analytical routed output per row (post[0]=1, x1=0).
                    const z_sdn = try hs.zeros(&.{ ci(rows), D }, .bfloat16);
                    const rhc = (try routedWithSharedHc(&hs, m, &p_layer, x, idx, wts, z_sdn, x1, &sp)).?;
                    const f32_rhc = try hs.astype(rhc, .float32);
                    try mlx.check(mlx.mlx_array_eval(f32_rhc));
                    const gp = mlx.mlx_array_data_float32(f32_rhc) orelse return error.NoData;
                    for (0..rows) |r| {
                        const want_r = @as(f32, @floatFromInt(row_hot[r])) * 0.6796875 + @as(f32, @floatFromInt(row_cold[r])) * cold_one;
                        for (gp[(r * 4) * D .. (r * 4 + 1) * D]) |gv| try std.testing.expectApproxEqAbs(want_r, gv, 0.05);
                    }
                }
                // Verify pruned and OOB picks at rows=1..2 with hot=null produce exact zero without OOB writes.
                const nohot_layer: Layer = .{
                    .gu = layer.gu,
                    .dn = layer.dn,
                    .n_cold = 1,
                    .sign_gu = layer.sign_gu,
                    .sign_dn = layer.sign_dn,
                    .map = try hs.ints(&.{ 0, PRUNED }, &.{2}),
                    .hot = null,
                };
                for ([_]usize{ 1, 2 }) |rows| {
                    const x = try hs.ones(&.{ ci(rows), D }, .bfloat16);
                    const wts = try hs.ones(&.{ ci(rows), TOP }, .float32);
                    var picks: [2 * TOP]u32 = @splat(1); // pruned
                    picks[0] = 99; // OOB gid
                    const idx = try hs.reshape(try array(&hs, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                    const y = try routed(&hs, m, &nohot_layer, x, idx, wts);
                    try mlx.check(mlx.mlx_array_eval(y));
                    const yp = mlx.mlx_array_data_float32(y) orelse return error.NoData;
                    for (yp[0 .. rows * D]) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
                }
            }
        }

        fn get(w: anytype, li: usize, comptime suffix: []const u8, dt: mlx.mlx_dtype, shape: []const c_int) !A {
            var buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "layers.{d}.ffn.experts." ++ suffix, .{li});
            const a = w.get(key) orelse return error.SwarMissingTensor;
            if (mlx.mlx_array_dtype(a) != dt or !std.mem.eql(c_int, mlx.getShape(a), shape)) return error.SwarBadTensor;
            return a;
        }

        fn oneExpertSlice(m: *Model, a: A) !A {
            const s = mlx.getShape(a);
            var v = mlx.mlx_array_new();
            if (s.len == 3) {
                try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, s[1], s[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
            } else {
                try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, s[1] }, 2, &[_]c_int{ 1, 1 }, 2, m.s));
            }
            return m.own(v);
        }

        fn oneExpertBank(m: *Model, b: ds.Bank) !ds.Bank {
            var out = b;
            out.w = try oneExpertSlice(m, b.w);
            out.s = try oneExpertSlice(m, b.s);
            return out;
        }

        fn projection(m: *Model, w: anytype, li: usize, comptime proj: []const u8, n_cold: usize, rate: u8, n: usize, k: usize) !Projection {
            const count = ci(n_cold);
            const cs = coarseWords(k, rate);
            const fs = fineWords(k, rate);
            const coarse = try get(w, li, "cold." ++ proj ++ ".swar_coarse", .uint32, &.{ count, ci(n), ci(cs) });
            const fine = if (fs == 0) coarse else try get(w, li, "cold." ++ proj ++ ".swar_fine", .uint32, &.{ count, ci(n), ci(fs) });
            const srow = try get(w, li, "cold." ++ proj ++ ".swar_srow", .float16, &.{ count, ci(n) });
            const coarse_v = try oneExpertSlice(m, coarse);
            return .{
                .rate = rate,
                .coarse = coarse,
                // Preserve the MLX kernel ABI without allocating a dummy stream.
                .fine = fine,
                .srow = srow,
                .coarse_v = coarse_v,
                .fine_v = if (fs == 0) coarse_v else try oneExpertSlice(m, fine),
                .srow_v = try oneExpertSlice(m, srow),
            };
        }

        fn fp4(w: anytype, li: usize, comptime proj: []const u8, hot: usize, n: usize, k: usize) !ds.Bank {
            return .{
                .w = try get(w, li, "hot." ++ proj ++ ".weight", .uint32, &.{ ci(hot), ci(n), ci(k / 8) }),
                .s = try get(w, li, "hot." ++ proj ++ ".scales", .uint8, &.{ ci(hot), ci(n), ci(k / 32) }),
                .qp = .{ .mode = .mxfp4, .bits = 4, .group_size = 32 },
            };
        }

        fn signs(w: anytype, li: usize, comptime field: []const u8, size: usize) !A {
            const a = try get(w, li, field, .float32, &.{ci(size)});
            try mlx.check(mlx.mlx_array_eval(a));
            const ptr = mlx.mlx_array_data_float32(a) orelse return error.SwarBadTensor;
            for (ptr[0..size]) |v| if (@abs(v) != 1) return error.SwarBadSign;
            return a;
        }

        /// Native layers retain the ordinary w1/w3/w2 loader and fused kernels.
        pub fn load(m: *Model, w: anytype, li: usize) !?Layer {
            const p = (m.swar orelse return null).profile;
            // Two-bank profiles can leave layer zero entirely native, or prune all 40 layers.
            if (p.native(li) or (li == 0 and p.keep != 0 and w.get("layers.0.ffn.experts.swar_layout") == null)) {
                inline for (.{ "w1", "w3", "w2" }, 0..) |proj, i| {
                    const n = if (i == 2) D else I;
                    const k = if (i == 2) I else D;
                    _ = try get(w, li, proj ++ ".weight", .uint32, &.{ E, n, k / 8 });
                    _ = try get(w, li, proj ++ ".scales", .uint8, &.{ E, n, k / 32 });
                }
                return null;
            }
            var expected = p.layout(li);
            const len: usize = if (p.legacy) 7 else 9;
            const meta = try get(w, li, "swar_layout", .int32, &.{ci(len)});
            try mlx.check(mlx.mlx_array_eval(meta));
            const desc = mlx.mlx_array_data_int32(meta) orelse return error.SwarBadTensor;
            const hot_idx: usize = if (p.legacy) 3 else 5;
            const actual_hot: usize = if (p.hot() != 0 and desc[hot_idx] > 0 and desc[hot_idx] < E)
                @intCast(desc[hot_idx])
            else
                p.hot();
            expected[hot_idx] = ci(actual_hot);
            if (!std.mem.eql(i32, desc[0..len], expected[0..len])) return error.SwarBadLayout;
            const map = try get(w, li, "swar_map", .int32, &.{E});
            try mlx.check(mlx.mlx_array_eval(map));
            const ptr = mlx.mlx_array_data_int32(map) orelse return error.SwarBadMap;
            const n_cold = try coldCount(ptr[0..E], actual_hot, p.keep);
            if (p.keep != 0) {
                for ([_][]const u8{ "bias", "bias_vl" }, 0..) |suffix, i| {
                    var buf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&buf, "layers.{d}.ffn.gate.{s}", .{ li, suffix });
                    const bias = w.get(key) orelse {
                        if (i == 0) return error.SwarBadBias;
                        continue;
                    };
                    if (mlx.mlx_array_dtype(bias) != .float32 or mlx.mlx_array_size(bias) != E) return error.SwarBadBias;
                    try mlx.check(mlx.mlx_array_eval(bias));
                    const values = mlx.mlx_array_data_float32(bias) orelse return error.SwarBadBias;
                    try checkBias(ptr[0..E], values[0..E]);
                }
            }
            var hot: ?Hot = null;
            if (actual_hot != 0) {
                var ids: [E]u32 = undefined;
                var mask: [E]f32 = undefined;
                for (ptr[0..E], 0..) |v, e| {
                    ids[e] = if (v != PRUNED and v < 0) @intCast(-1 - v) else 0;
                    mask[e] = if (v != PRUNED and v < 0) 1 else 0;
                }
                const hgu = try fp4(w, li, "gu", actual_hot, 2 * I, D);
                const hdn = try fp4(w, li, "dn", actual_hot, D, I);
                hot = .{
                    .gu = hgu,
                    .dn = hdn,
                    .gu_v = try oneExpertBank(m, hgu),
                    .dn_v = try oneExpertBank(m, hdn),
                    .count = actual_hot,
                    .ids = try m.own(mlx.mlx_array_new_data(&ids, &[_]c_int{E}, 1, .uint32)),
                    .mask = try m.own(mlx.mlx_array_new_data(&mask, &[_]c_int{E}, 1, .float32)),
                };
            }
            const split = p.rates[0] != p.rates[1];
            return .{
                .gu = if (split) try projection(m, w, li, "w1", n_cold, p.rates[0], I, D) else try projection(m, w, li, "gu", n_cold, p.rates[0], 2 * I, D),
                .up = if (split) try projection(m, w, li, "w3", n_cold, p.rates[1], I, D) else null,
                .dn = try projection(m, w, li, "dn", n_cold, p.rates[2], D, I),
                .n_cold = n_cold,
                .sign_gu = try signs(w, li, "sign_gu", D),
                .sign_dn = try signs(w, li, "sign_dn", I),
                .map = map,
                .hot = hot,
            };
        }

        fn launch(sc: *Scope, kernel: K, ins: []const A, cfg: Cfg, comptime count: usize) ![count]A {
            const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
            var result: [count]A = undefined;
            for (&result, 0..) |*r, i| {
                var o = mlx.mlx_array_new();
                r.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, @intCast(i)), &o);
            }
            return result;
        }

        fn configure(dt: mlx.mlx_dtype, gx: usize, gy: usize, tg: usize) !Cfg {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(gx), ci(gy), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            return cfg;
        }

        fn output(cfg: Cfg, rows: usize, cols: usize, dt: mlx.mlx_dtype) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(cols) }, 2, dt));
        }

        fn output3(cfg: Cfg, d0: usize, d1: usize, d2: usize, dt: mlx.mlx_dtype) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(d0), ci(d1), ci(d2) }, 3, dt));
        }

        fn rotate(sc: *Scope, kernels: Kernels, b: *const Layer, x: A) !A {
            const rows: usize = @intCast(mlx.getShape(x)[0]);
            const dt = mlx.mlx_array_dtype(x);
            const cfg = try configure(dt, D / 1024 * 128, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, D, dt);
            return (try launch(sc, kernels.rotate, &.{ x, b.sign_gu }, cfg, 1))[0];
        }

        fn arg(cfg: Cfg, key: [*:0]const u8, value: usize) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, key, ci(value)));
        }

        fn quantOutputs(cfg: Cfg, pairs: usize, k: usize) !void {
            try output(cfg, pairs + 31, k, .int8);
            try output(cfg, pairs + 31, k / 128, .float32);
        }

        // The projection's fixed grid selects native, grouped SWAR or MPP
        // per expert. A single compiled region can serve different routes.
        const DecodePlan = struct {
            kernels: Decode,
            pairs: usize,
            bm: usize,
            cut: usize,
            n_cold: usize,
            n_hot: usize,
            groups: A,
            wts: A,
            dt: mlx.mlx_dtype,

            fn run(p: DecodePlan, sc: *Scope, w: Projection, hot: ?ds.Bank, src: A, x: A, q: ?[2]A, comptime gu: bool) !A {
                const n = if (gu) I else D;
                const cfg = try configure(p.dt, n / 4 * 128, p.pairs, 128);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                try arg(cfg, "RATE", w.rate);
                try arg(cfg, "K", if (gu) D else I);
                try arg(cfg, "N", n);
                try arg(cfg, "BM", p.bm);
                try arg(cfg, "WIDTH", if (p.cut == 0) p.bm else batchWidth(p.cut - 1));
                try arg(cfg, "CUT", p.cut);
                try arg(cfg, "FAN", if (gu) TOP else 1);
                try arg(cfg, "GU", @intFromBool(gu));
                try arg(cfg, "HOT", @intFromBool(hot != null));
                try arg(cfg, "NCOLD", p.n_cold);
                try arg(cfg, "NHOT", p.n_hot);
                try arg(cfg, "SOLO", @intFromBool(p.pairs == TOP));
                try arg(cfg, "POFF", 0);
                // Only MPP can need the second plane. QMV stores activated FP32.
                try output(cfg, if (gu and q != null) p.pairs * 2 else p.pairs, n, if (gu) .float32 else p.dt);
                const inputs = [_]A{ x, w.coarse_v, w.fine_v, w.srow_v, p.groups, p.wts, src, if (hot) |h| h.w else p.groups, if (hot) |h| h.s else p.groups };
                const args = inputs ++ (q orelse [2]A{ none, none });
                return (try launch(sc, p.kernels.proj, args[0..if (q != null) args.len else inputs.len], cfg, 1))[0];
            }

            fn runShared(p: DecodePlan, sc: *Scope, w: Projection, hot: ?ds.Bank, src: A, x: A, sbank: ds.Lin, s_in: A, rows: usize, q: ?[2]A, comptime gu: bool) ![2]A {
                const n = if (gu) I else D;
                const s_slices = (rows + 3) / 4;
                const cfg = try configure(p.dt, n / 4 * 128, p.pairs + s_slices, 128);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                try arg(cfg, "RATE", w.rate);
                try arg(cfg, "K", if (gu) D else I);
                try arg(cfg, "N", n);
                try arg(cfg, "BM", p.bm);
                try arg(cfg, "WIDTH", if (p.cut == 0) p.bm else batchWidth(p.cut - 1));
                try arg(cfg, "CUT", p.cut);
                try arg(cfg, "FAN", if (gu) TOP else 1);
                try arg(cfg, "GU", @intFromBool(gu));
                try arg(cfg, "HOT", @intFromBool(hot != null));
                try arg(cfg, "NCOLD", p.n_cold);
                try arg(cfg, "NHOT", p.n_hot);
                try arg(cfg, "SOLO", @intFromBool(rows == 1));
                try arg(cfg, "POFF", s_slices);
                try output(cfg, if (gu and q != null) p.pairs * 2 else p.pairs, n, if (gu) .float32 else p.dt);
                try output(cfg, rows, n, p.dt);
                const inputs = [_]A{ x, w.coarse_v, w.fine_v, w.srow_v, p.groups, p.wts, src, if (hot) |h| h.w else p.groups, if (hot) |h| h.s else p.groups, sbank.w, sbank.s, s_in };
                const args = inputs ++ (q orelse [2]A{ none, none });
                return launch(sc, p.kernels.ffn_proj, args[0..if (q != null) args.len else inputs.len], cfg, 2);
            }
        };

        fn decodeFfn(sc: *Scope, kernels: Kernels, b: *const Layer, sgu: ds.Lin, sdn: ds.Lin, x: A, flat: A, wts: A, x1: A, sp: *const ds.Split, rows: usize, hc: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) kernels.profile.int8_min else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(8, if (rows == 1) @as(usize, 1) else batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .n_cold = b.n_cold, .n_hot = if (b.hot) |h| h.count else 0, .groups = prep[0], .wts = wts, .dt = dt };
            const gu_res = try p.runShared(sc, b.gu, if (b.hot) |h| h.gu_v else null, x, prep[1], sgu, x, rows, if (a8) .{ prep[2], prep[3] } else null, true);
            const gu = gu_res[0];
            const sact = gu_res[1];
            const ac = try configure(dt, I / 256 * 32, if (a8) pairs + 31 else pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(ac);
            try arg(ac, "BM", bm);
            try arg(ac, "CUT", cut);
            try output(ac, pairs, I, dt);
            if (a8) try quantOutputs(ac, pairs, I);
            const act = try launch(sc, dk.act, &.{ gu, wts, b.sign_dn, prep[0] }, ac, if (a8) 3 else 1);
            if (rows <= 2) {
                const dc = try configure(dt, D * 256, rows, 256);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(dc);
                try arg(dc, "BM", bm);
                try arg(dc, "RATE", b.dn.rate);
                try arg(dc, "K", I);
                try arg(dc, "N", D);
                try arg(dc, "GU", 0);
                try arg(dc, "FAN", 1);
                try arg(dc, "WIDTH", 1);
                try arg(dc, "HOT", @intFromBool(b.hot != null));
                try arg(dc, "NHOT", p.n_hot);
                try arg(dc, "HC", hc);
                try output3(dc, rows, hc, D, dt);
                const w = b.dn;
                return (try launch(sc, kernels.short_hc, &.{ act[0], w.coarse_v, w.fine_v, w.srow_v, prep[0], if (b.hot) |h| h.dn_v.w else prep[0], if (b.hot) |h| h.dn_v.s else prep[0], sact, sdn.w, sdn.s, x1, sp.post, sp.comb }, dc, 1))[0];
            }
            const dn_res = try p.runShared(sc, b.dn, if (b.hot) |h| h.dn_v else null, act[0], act[0], sdn, sact, rows, if (a8) .{ act[1], act[2] } else null, false);
            const rc = try configure(dt, D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            try arg(rc, "HC", hc);
            try output3(rc, rows, hc, D, dt);
            return (try launch(sc, kernels.sum_hc, &.{ dn_res[0], dn_res[1], x1, sp.post, sp.comb }, rc, 1))[0];
        }

        /// Fused routed + MXFP8 shared expert + hcExpand for decode widths (1..region_rows).
        /// Returns null whenever formats or shapes fall outside the fused BF16+MXFP8 path.
        pub fn ffnDecode(sc: *Scope, m: *const Model, ly: *const ds.Layer, b: *const Layer, x: A, idx: A, weights: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.swar orelse return null;
            if (b.up != null or m.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const sgu = ly.shared_gu orelse return null;
            const sdn = ly.shared[2];
            if (sgu.qp.mode != .mxfp8 or sgu.qp.bits != 8 or sgu.qp.group_size != 32 or sgu.s.ctx == null) return null;
            if (sdn.qp.mode != .mxfp8 or sdn.qp.bits != 8 or sdn.qp.group_size != 32 or sdn.s.ctx == null) return null;
            if (mlx.mlx_array_dtype(sgu.w) != .uint32 or mlx.mlx_array_dtype(sgu.s) != .uint8) return null;
            if (mlx.mlx_array_dtype(sdn.w) != .uint32 or mlx.mlx_array_dtype(sdn.s) != .uint8) return null;
            if (!std.mem.eql(c_int, mlx.getShape(sgu.w), &.{ 2 * I, D / 4 }) or
                !std.mem.eql(c_int, mlx.getShape(sgu.s), &.{ 2 * I, D / 32 }) or
                !std.mem.eql(c_int, mlx.getShape(sdn.w), &.{ D, I / 4 }) or
                !std.mem.eql(c_int, mlx.getShape(sdn.s), &.{ D, I / 32 })) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[1] != D) return null;
            const rows: usize = @intCast(xs[0]);
            if (rows == 0 or rows > ds.region_rows) return null;
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != ci(rows) or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            const hc: usize = @intCast(x1s[1]);
            if (hc == 0 or hc > 32) return null;
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            if (!std.mem.eql(c_int, mlx.getShape(sp.post), &.{ ci(rows), ci(hc) }) or
                !std.mem.eql(c_int, mlx.getShape(sp.comb), &.{ ci(rows), ci(hc), ci(hc) })) return null;
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs) return null;
            const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(try sc.astype(weights, .float32), &.{ci(pairs)});
            if (kernels.profile.int8_min != 0 and rows >= kernels.profile.int8_min)
                return try decodeFfn(sc, kernels, b, sgu, sdn, x, flat, wts, x1, sp, rows, hc, true);
            return try decodeFfn(sc, kernels, b, sgu, sdn, x, flat, wts, x1, sp, rows, hc, false);
        }

        fn routedWithSharedHcImpl(sc: *Scope, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, sdn_out: A, x1: A, sp: *const ds.Split, rows: usize, hc: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) kernels.profile.int8_min else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(8, batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .n_cold = b.n_cold, .n_hot = if (b.hot) |h| h.count else 0, .groups = prep[0], .wts = wts, .dt = dt };
            const gu = try p.run(sc, b.gu, if (b.hot) |h| h.gu_v else null, x, prep[1], if (a8) .{ prep[2], prep[3] } else null, true);
            const ac = try configure(dt, I / 256 * 32, if (a8) pairs + 31 else pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(ac);
            try arg(ac, "BM", bm);
            try arg(ac, "CUT", cut);
            try output(ac, pairs, I, dt);
            if (a8) try quantOutputs(ac, pairs, I);
            const act = try launch(sc, dk.act, &.{ gu, wts, b.sign_dn, prep[0] }, ac, if (a8) 3 else 1);
            const dn = try p.run(sc, b.dn, if (b.hot) |h| h.dn_v else null, act[0], act[0], if (a8) .{ act[1], act[2] } else null, false);
            const rc = try configure(dt, D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            try arg(rc, "HC", hc);
            try output3(rc, rows, hc, D, dt);
            return (try launch(sc, kernels.sum_hc, &.{ dn, sdn_out, x1, sp.post, sp.comb }, rc, 1))[0];
        }

        /// Fused routed decode + precomputed shared output + hcExpand for medium
        /// batches (rows 18..region_rows), eliminating decode_sum + addShared + hcExpand.
        pub fn routedWithSharedHc(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A, sdn_out: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.swar orelse return null;
            if (b.up != null or m.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[1] != D) return null;
            const rows: usize = @intCast(xs[0]);
            if (rows < 3 or rows > ds.region_rows) return null;
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != ci(rows) or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            if (mlx.mlx_array_dtype(sdn_out) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(sdn_out), &.{ ci(rows), D })) return null;
            const hc: usize = @intCast(x1s[1]);
            if (hc == 0 or hc > 32) return null;
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            if (!std.mem.eql(c_int, mlx.getShape(sp.post), &.{ ci(rows), ci(hc) }) or
                !std.mem.eql(c_int, mlx.getShape(sp.comb), &.{ ci(rows), ci(hc), ci(hc) })) return null;
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs) return null;
            const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(try sc.astype(weights, .float32), &.{ci(pairs)});
            if (kernels.profile.int8_min != 0 and rows >= kernels.profile.int8_min)
                return try routedWithSharedHcImpl(sc, kernels, b, x, flat, wts, sdn_out, x1, sp, rows, hc, true);
            return try routedWithSharedHcImpl(sc, kernels, b, x, flat, wts, sdn_out, x1, sp, rows, hc, false);
        }

        fn decode(sc: *Scope, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, rows: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) kernels.profile.int8_min else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(8, if (rows == 1) @as(usize, 1) else batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .n_cold = b.n_cold, .n_hot = if (b.hot) |h| h.count else 0, .groups = prep[0], .wts = wts, .dt = dt };
            const gu = try p.run(sc, b.gu, if (b.hot) |h| h.gu_v else null, x, prep[1], if (a8) .{ prep[2], prep[3] } else null, true);
            const ac = try configure(dt, I / 256 * 32, if (a8) pairs + 31 else pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(ac);
            try arg(ac, "BM", bm);
            try arg(ac, "CUT", cut);
            try output(ac, pairs, I, dt);
            if (a8) try quantOutputs(ac, pairs, I);
            const act = try launch(sc, dk.act, &.{ gu, wts, b.sign_dn, prep[0] }, ac, if (a8) 3 else 1);
            if (rows <= 2) {
                const dc = try configure(dt, D * 192, rows, 192);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(dc);
                try arg(dc, "BM", bm);
                try arg(dc, "RATE", b.dn.rate);
                try arg(dc, "K", I);
                try arg(dc, "N", D);
                try arg(dc, "GU", 0);
                try arg(dc, "FAN", 1);
                try arg(dc, "WIDTH", 1);
                try arg(dc, "HOT", @intFromBool(b.hot != null));
                try arg(dc, "NHOT", p.n_hot);
                try output(dc, rows, D, .float32);
                const w = b.dn;
                return (try launch(sc, kernels.short, &.{ act[0], w.coarse_v, w.fine_v, w.srow_v, prep[0], if (b.hot) |h| h.dn_v.w else prep[0], if (b.hot) |h| h.dn_v.s else prep[0] }, dc, 1))[0];
            }
            const dn = try p.run(sc, b.dn, if (b.hot) |h| h.dn_v else null, act[0], act[0], if (a8) .{ act[1], act[2] } else null, false);
            const rc = try configure(dt, D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            try output(rc, rows, D, .float32);
            return (try launch(sc, kernels.sum, &.{dn}, rc, 1))[0];
        }

        fn wideQuant(sc: *Scope, kernel: K, src: A, aux: A, signs_in: A, pairs: usize, comptime gu: bool) ![2]A {
            const k = if (gu) D else I;
            const cfg = try configure(mlx.mlx_array_dtype(src), k / 8, pairs + 31, if (gu) 128 else 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try quantOutputs(cfg, pairs, k);
            return launch(sc, kernel, &.{ src, aux, signs_in }, cfg, 2);
        }

        fn decodeSchedule(sc: *Scope, kernels: Kernels, ids: A, rows: usize) !Schedule {
            if (rows == 1) return .{ .solo = ids };
            const pairs = rows * TOP;
            const bm = batchWidth(rows);
            const cfg = try configure(.int32, pairs, 1, @min(32, pairs));
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", ci(bm)));
            try output(cfg, pairs, bm + 2, .uint32);
            return .{ .batch = (try launch(sc, kernels.group, &.{ids}, cfg, 1))[0] };
        }

        fn project(sc: *Scope, kernels: Kernels, w: Projection, n_cold: usize, x: A, schedule: Schedule, rows: usize, fan: usize, n: usize, k: usize, a8: ?[2]A) !A {
            const dt = mlx.mlx_array_dtype(x);
            const gx = if (schedule == .mm) (n + 127) / 128 * 128 else (n + 3) / 4 * 128;
            const gy: usize = switch (schedule) {
                .solo => rows,
                .mm, .batch => |t| @intCast(mlx.getShape(t)[0]),
            };
            const cfg = try configure(dt, gx, gy, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, n, dt);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE", w.rate));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(k)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(n)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NCOLD", ci(n_cold)));
            const index = rateIndex(w.rate);
            if (schedule == .mm) {
                const q = a8 orelse return error.SwarMissingQuantization;
                return (try launch(sc, kernels.mm[index], &.{ q[0], w.coarse_v, w.fine_v, w.srow_v, q[1], schedule.mm }, cfg, 1))[0];
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FAN", ci(fan)));
            if (schedule == .batch) {
                const groups = schedule.batch;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", mlx.getShape(groups)[1] - 2));
                return (try launch(sc, kernels.batch, &.{ x, w.coarse_v, w.fine_v, w.srow_v, groups }, cfg, 1))[0];
            }
            return (try launch(sc, kernels.mv[index], &.{ x, w.coarse_v, w.fine_v, w.srow_v, schedule.solo }, cfg, 1))[0];
        }

        fn cold(sc: *Scope, kernels: Kernels, b: *const Layer, xr: A, schedule: Schedule, wts: A, fan: usize, row_map: ?A) !A {
            const pairs = mlx.mlx_array_size(wts);
            const q = if (row_map) |r| try wideQuant(sc, kernels.gu_a8, xr, r, b.sign_gu, pairs, true) else null;
            const gu = if (b.up) |up| blk: {
                const gate = try project(sc, kernels, b.gu, b.n_cold, xr, schedule, pairs, fan, I, D, q);
                const u = try project(sc, kernels, up, b.n_cold, xr, schedule, pairs, fan, I, D, q);
                break :blk try sc.concat(&.{ gate, u }, 1);
            } else try project(sc, kernels, b.gu, b.n_cold, xr, schedule, pairs, fan, 2 * I, D, q);
            if (schedule == .mm) {
                const aq = try wideQuant(sc, kernels.dn_a8, gu, wts, b.sign_dn, pairs, false);
                return project(sc, kernels, b.dn, b.n_cold, gu, schedule, pairs, 1, D, I, aq);
            }
            const dt = mlx.mlx_array_dtype(xr);
            const cfg = try configure(dt, I / 256 * 32, pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs, I, dt);
            const act = (try launch(sc, kernels.act, &.{ gu, wts, b.sign_dn }, cfg, 1))[0];
            return project(sc, kernels, b.dn, b.n_cold, act, schedule, pairs, 1, D, I, null);
        }

        /// Pass a row map to the native sorted NAX path. Only expand inputs
        /// for the fallback with split projections or non-BF16 hot activations.
        fn nativePairs(sc: *Scope, m: *const Model, h: Hot, x: A, ids: A, wts: A, row_map: ?A) !A {
            const pairs = mlx.mlx_array_size(ids);
            const x3 = try sc.reshape(x, &.{ -1, 1, D });
            const gu = if (row_map != null) try ds.sortedBank(sc, x3, row_map, &h.gu, ids) else try ds.gatherMm(sc, x3, &h.gu, none, ids, false);
            const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{10}, &[_]c_int{1}, 1, .float32));
            const act = try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(gu, &.{ ci(pairs), 2 * I }), wts, lim }, &.{ ci(pairs), 1, I }, m.act, pairs * I, &.{.{ .name = "N", .v = I }});
            const dn = if (row_map != null) try ds.sortedBank(sc, act, null, &h.dn, ids) else try ds.gatherMm(sc, act, &h.dn, none, ids, false);
            return sc.reshape(dn, &.{ ci(pairs), D });
        }

        fn array(sc: *Scope, data: []const u32) !A {
            return sc.keep(mlx.mlx_array_new_data(data.ptr, &[_]c_int{ci(data.len)}, 1, .uint32));
        }

        fn reduce(sc: *Scope, dn: A, rows: usize) !A {
            return sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(rows), TOP, D }), .float32), 1, false);
        }

        /// Compiled decode keeps routes on device. Only split gate/up and
        /// non-BF16 hybrid activations require the masked gather fallback.
        pub fn routed(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A) !A {
            const kernels = m.swar orelse return error.SwarNotInitialized;
            const rows: usize = @intCast(mlx.getShape(x)[0]);
            const pairs = rows * TOP;
            if (rows == 0 or rows > 8192 or !std.mem.eql(c_int, mlx.getShape(x), &.{ ci(rows), D }) or
                !std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs or
                mlx.mlx_array_dtype(x) != m.act) return error.SwarBadShape;
            const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(try sc.astype(weights, .float32), &.{ci(pairs)});
            if (rows > ds.region_rows) return wide(sc, m, kernels, b, x, flat, wts, rows);
            if (b.up == null and (b.hot == null or m.act == .bfloat16)) {
                if (kernels.profile.int8_min != 0 and rows >= kernels.profile.int8_min)
                    return decode(sc, kernels, b, x, flat, wts, rows, true);
                return decode(sc, kernels, b, x, flat, wts, rows, false);
            }
            const ids = try sc.take(b.map, flat, 0);
            const xr = try rotate(sc, kernels, b, x);
            const schedule = try decodeSchedule(sc, kernels, ids, rows);
            const dn = try cold(sc, kernels, b, xr, schedule, wts, TOP, null);
            if (b.hot) |h| {
                const hids = try sc.take(h.ids, flat, 0);
                const hw = try sc.mul(wts, try sc.take(h.mask, flat, 0));
                const expanded = try sc.broadcast(try sc.expand(x, 1), &.{ ci(rows), TOP, D });
                const hd = try nativePairs(sc, m, h, expanded, hids, hw, null);
                return reduce(sc, try sc.add(hd, dn), rows);
            }
            return reduce(sc, dn, rows);
        }

        /// Wide, untraced prompts only. A single route readback per layer,
        /// independent of E. No weight reads or per-expert launches on the host.
        fn wide(sc: *Scope, m: *const Model, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, rows: usize) !A {
            var arena = std.heap.ArenaAllocator.init(sc.a);
            defer arena.deinit();
            var c = mlx.mlx_array_new();
            const host = try sc.res(mlx.mlx_contiguous(&c, flat, false, sc.s), &c);
            try mlx.check(mlx.mlx_array_eval(host));
            const ids = mlx.mlx_array_data_uint32(host) orelse return error.SwarBadExpert;
            const map = mlx.mlx_array_data_int32(b.map) orelse return error.SwarBadMap;
            const p = try Plan.build(arena.allocator(), map[0..E], ids[0 .. rows * TOP], kernels.profile.int8_min);
            const order = try array(sc, p.order);
            const src = try sc.op2(mlx.mlx_floor_divide, order, try sc.u(TOP));
            const ws = try sc.take(wts, order, 0);
            const xr = if (p.hot_end < p.mv_end) try rotate(sc, kernels, b, x) else none;
            var parts: [3]A = undefined;
            var np: usize = 0;
            var lo: usize = 0;
            for ([_]usize{ p.hot_end, p.mv_end, p.order.len }, 0..) |hi, part| {
                if (hi == lo) continue;
                const row_map = try sc.slice(src, 0, lo, hi);
                const sw = try sc.slice(ws, 0, lo, hi);
                if (part == 0) {
                    const slot = try array(sc, p.slots[lo..hi]);
                    parts[np] = try nativePairs(sc, m, b.hot orelse return error.SwarBadMap, x, slot, sw, row_map);
                } else {
                    const schedule: Schedule = if (part == 2) blk: {
                        // Pair consecutive same-expert 32-row tiles (live up to 64) for 2x decoded weight reuse.
                        const paired = try arena.allocator().alloc(Tile, p.tiles.len);
                        var np_tiles: usize = 0;
                        var ti: usize = 0;
                        while (ti < p.tiles.len) {
                            const t0 = p.tiles[ti];
                            if (ti + 1 < p.tiles.len and p.tiles[ti + 1].expert == t0.expert and t0.live == 32 and p.tiles[ti + 1].first == t0.first + 32) {
                                paired[np_tiles] = .{ .expert = t0.expert, .first = t0.first, .live = 32 + p.tiles[ti + 1].live };
                                ti += 2;
                            } else {
                                paired[np_tiles] = t0;
                                ti += 1;
                            }
                            np_tiles += 1;
                        }
                        break :blk .{ .mm = try sc.keep(mlx.mlx_array_new_data(paired.ptr, &[_]c_int{ ci(np_tiles), 3 }, 2, .uint32)) };
                    } else blk: {
                        const groups = try Groups.sorted(arena.allocator(), p.slots[lo..hi]);
                        const cols = groups.width + 2;
                        break :blk .{ .batch = try sc.keep(mlx.mlx_array_new_data(groups.data.ptr, &[_]c_int{ ci(groups.data.len / cols), ci(cols) }, 2, .uint32)) };
                    };
                    const input = if (part == 2) x else try sc.take(xr, row_map, 0);
                    parts[np] = try cold(sc, kernels, b, input, schedule, sw, 1, if (part == 2) row_map else null);
                }
                np += 1;
                lo = hi;
            }
            const joined = if (np == 1) parts[0] else try sc.concat(parts[0..np], 0);
            const inv = try array(sc, p.inverse);
            const rcfg = try configure(mlx.mlx_array_dtype(joined), D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rcfg);
            try output(rcfg, rows, D, .float32);
            return (try launch(sc, kernels.wide_red, &.{ joined, inv }, rcfg, 1))[0];
        }
    };
}

test "v1 is opt-in and refuses runtime smoothing and unrecognized keys" {
    const obj = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"swar_trellis128_v1":{"profile":"Generic-v2","int8_min_rows":64,"rot_gu":1024,"rot_down":256,"d_scale_folded":true}}
    , .{});
    defer obj.deinit();
    const p = try parse(obj.value.object);
    try std.testing.expect(p.native(0) and p.native(1) and p.native(39) and !p.native(2));
    try std.testing.expectEqual(@as(u8, 64), p.int8_min);
    const nested = obj.value.object.get("swar_trellis128_v1").?.object;
    try std.testing.expectEqual(@as(u8, 0), (try parse(nested)).rates[0]);
    nested.getPtr("d_scale_folded").?.* = .{ .bool = false };
    try std.testing.expectError(error.UnsupportedDsv41Config, parse(obj.value.object));
}

test "permuted global slots, mixed expert counts, partial tile and duplicate rejection" {
    var map: [E]i32 = undefined;
    for (&map, 0..) |*v, e| v.* = ci((e * 5) % E) - 128;
    try validateMap(&map, 128);
    var ids: [90]u32 = @splat(150);
    for (0..17) |i| ids[i * 3] = 1;
    for (0..8) |i| ids[i * 3 + 1] = 37;
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const plan = try Plan.build(a.allocator(), &map, &ids, 16);
    try std.testing.expectEqual(@as(usize, 17), plan.hot_end);
    try std.testing.expectEqual(@as(usize, 25), plan.mv_end);
    try std.testing.expectEqual(@as(usize, 3), plan.tiles.len);
    try std.testing.expectEqual(@as(u32, 1), plan.tiles[2].live);
    for (plan.order, 0..) |o, i| try std.testing.expectEqual(i, plan.inverse[o]);
    map[1] = map[0];
    try std.testing.expectError(error.SwarBadMap, validateMap(&map, 128));
}

test "the threshold is per expert and padded tiles have disjoint valid stores" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var map: [E]i32 = undefined;
    for (&map, 0..) |*v, e| v.* = ci(e);
    try validateMap(&map, 0);
    var ids: [159]u32 = @splat(0);
    @memset(ids[63..127], 1);
    @memset(ids[127..], 2);
    for ([_]usize{ 0, 16, 64 }, [_]usize{ 159, 0, 95 }) |threshold, small| {
        const plan = try Plan.build(arena.allocator(), &map, &ids, threshold);
        try std.testing.expectEqual(@as(usize, 0), plan.hot_end);
        try std.testing.expectEqual(small, plan.mv_end);
        var cursor: u32 = 0;
        for (plan.tiles) |tile| {
            try std.testing.expectEqual(cursor, tile.first);
            try std.testing.expect(tile.live >= 1 and tile.live <= 32);
            for (plan.slots[small + cursor ..][0..tile.live]) |slot|
                try std.testing.expectEqual(tile.expert, slot);
            cursor += tile.live;
        }
        try std.testing.expectEqual(ids.len, small + cursor);
    }
    ids[0] = E;
    try std.testing.expectError(error.SwarBadExpert, Plan.build(arena.allocator(), &map, &ids, 64));
}

test "all hot routes bypass the cold bank and keep their original weights' order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var map: [E]i32 = undefined;
    for (&map, 0..) |*v, e| v.* = ci(e) - 128;
    try validateMap(&map, 128);
    const ids = [_]u32{ 123, 126, 125, 123, 125, 127 };
    const plan = try Plan.build(arena.allocator(), &map, &ids, 16);
    try std.testing.expectEqual(ids.len, plan.hot_end);
    try std.testing.expectEqual(ids.len, plan.mv_end);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 2, 4, 4 }, plan.slots);
    try std.testing.expectEqualSlices(u32, &.{ 5, 1, 2, 4, 0, 3 }, plan.order);
    try std.testing.expectEqual(@as(usize, 0), plan.tiles.len);
}

test "the MLX source splitter returns one NUL-terminated section" {
    const fixture = "// @section header\nalpha\n// @section body\nbeta\n// @section end\n";
    const text = comptime section(fixture, "body");
    try std.testing.expectEqualStrings("beta\n\n", text);
    try std.testing.expectEqual(@as(u8, 0), text[text.len]);
}

test "all profile presets, edges, rates, storage versions and hot counts" {
    const names = [_][]const u8{ "Generic-v2", "Hybrid-v2", "Generic-v3-Asym283", "Generic-v3-Tight", "Hybrid-v3-256K", "Hybrid-v3-Lean" };
    const rates = [_]Rates{ @splat(30), @splat(25), .{ 25, 25, 35 }, @splat(30), .{ 20, 20, 25 }, @splat(25) };
    const hot = [_]usize{ 0, 128, 0, 0, 128, 112 };
    for (names, 0..) |name, j| {
        const p = Profile.named(name).?;
        try std.testing.expectEqual(rates[j], p.rates);
        try std.testing.expectEqual(hot[j], p.hot());
        try std.testing.expectEqual(j < 2, p.legacy);
        for (0..40) |li| try std.testing.expectEqual(li == 0 or (li == 1 and j == 0) or (li == 39 and (j == 0 or j == 2)), p.native(li));
        const layout = p.layout(17);
        if (p.legacy) {
            try std.testing.expectEqualSlices(i32, &.{ 1, 17, rates[j][0], ci(hot[j]), 1024, 256, 1 }, layout[0..7]);
        } else {
            try std.testing.expectEqualSlices(i32, &.{ 2, 17, rates[j][0], rates[j][1], rates[j][2], ci(hot[j]), 1024, 256, 1 }, &layout);
        }
    }
    try std.testing.expect(Profile.named("generic-v3") == null);
}

test "v3 projection overrides validated separately and never accepted on v2" {
    const obj = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"swar_trellis128_v1":{"profile":"Hybrid-v3-Lean","int8_min_rows":16,"rot_gu":1024,"rot_down":256,"d_scale_folded":true,"rate_w1":20,"rate_w3":35,"rate_w2":25}}
    , .{});
    defer obj.deinit();
    const v = obj.value.object.get("swar_trellis128_v1").?.object;
    for (all_rates) |w1| for (all_rates) |w3| for (all_rates) |w2| {
        const rates: Rates = .{ w1, w3, w2 };
        for ([_][]const u8{ "rate_w1", "rate_w3", "rate_w2" }, rates) |key, r| {
            v.getPtr(key).?.* = .{ .integer = r };
            for ([_]usize{ 128, I, D }) |k| try std.testing.expectEqual(k * r / 80, (coarseWords(k, r) + fineWords(k, r)) * 4);
        }
        const parsed = try parse(obj.value.object);
        try std.testing.expectEqual(rates, parsed.rates);
        try std.testing.expectEqual(@as(usize, 112), parsed.hot());
    };
    v.getPtr("rate_w2").?.* = .{ .integer = 40 };
    try std.testing.expectError(error.UnsupportedDsv41Config, parse(obj.value.object));
    v.getPtr("rate_w2").?.* = .{ .integer = 25 };
    v.getPtr("profile").?.* = .{ .string = "Hybrid-v2" };
    try std.testing.expectError(error.UnsupportedDsv41Config, parse(obj.value.object));
}

test "grouped QMV covers sorted cold pairs once across A8 cutoffs and disabled A8" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var map: [E]i32 = undefined;
    for (&map, 0..) |*slot, i| slot.* = ci(i) - 112;
    try validateMap(&map, 112);
    var ids: [340]u32 = undefined;
    var end: usize = 0;
    const counts = [_]usize{ 1, 2, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65 };
    for (counts, 0..) |cnt, i| {
        @memset(ids[end..][0..cnt], @as(u32, @intCast(111 + i)));
        end += cnt;
    }
    for ([_]usize{ 0, 16, 64 }) |threshold| {
        const plan = try Plan.build(arena.allocator(), &map, ids[0..end], threshold);
        const slots = plan.slots[plan.hot_end..plan.mv_end];
        const groups = try Groups.sorted(arena.allocator(), slots);
        var pos: usize = 0;
        var cursor: usize = 0;
        while (cursor < groups.data.len) : (cursor += groups.width + 2) {
            const group = groups.data[cursor..][0 .. groups.width + 2];
            try std.testing.expect(group[1] > 0 and group[1] <= groups.width);
            for (group[2..][0..group[1]]) |pair| {
                try std.testing.expectEqual(pos, pair);
                try std.testing.expectEqual(slots[pos], group[0]);
                pos += 1;
            }
            if (pos < slots.len and slots[pos] == group[0]) try std.testing.expectEqual(@as(u32, 64), group[1]);
        }
        try std.testing.expectEqual(slots.len, pos);
    }
}

test "pruned slot gaps are never dispatched, even with hot and tiled routes" {
    var map: [E]i32 = @splat(PRUNED);
    var bias: [E]f32 = @splat(-1e9);
    for (0..192) |j| {
        map[2 * j] = ci(j) - 48;
        bias[2 * j] = 0;
    }
    try std.testing.expectEqual(@as(usize, 144), try coldCount(&map, 48, 192));
    try std.testing.expectError(error.SwarBadMap, validateMap(&map, 48));
    try std.testing.expectError(error.SwarBadMap, coldCount(&map, 48, 256));
    try checkBias(&map, &bias);
    bias[1] = 0;
    try std.testing.expectError(error.SwarBadBias, checkBias(&map, &bias));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plan = try Plan.build(a, &map, &.{ 96, 382, 96, 94, 0, 96 }, 3);
    try std.testing.expectEqualSlices(u32, &.{ 0, 47, 143, 0, 0, 0 }, plan.slots);
    try std.testing.expectEqual(@as(usize, 1), plan.tiles.len);
    try std.testing.expectError(error.SwarBadExpert, Plan.build(a, &map, &.{1}, 3));
    map[0] = -1;
    try std.testing.expectError(error.SwarBadMap, coldCount(&map, 48, 192));
}

test "pruned descriptors and coarse-only config stay opt in" {
    const obj = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"swar_trellis128_v1":{"profile":"EN-EU-Code-Sub100G","int8_min_rows":16,"rot_gu":1024,"rot_down":256,"d_scale_folded":true,"rate_w1":15,"rate_w3":15,"rate_w2":15}}
    , .{});
    defer obj.deinit();
    const p = try parse(obj.value.object);
    try std.testing.expectEqualSlices(i32, &.{ 3, 1, 15, 15, 15, 48, 1024, 256, 1 }, &p.layout(1));
    try std.testing.expectEqual(@as(usize, 0), fineWords(D, 15));
    try std.testing.expectEqual(@as(usize, 240), coarseWords(D, 15));
    const v = obj.value.object.get("swar_trellis128_v1").?.object;
    v.getPtr("profile").?.* = .{ .string = "Hybrid-v3-Lean" };
    try std.testing.expectError(error.UnsupportedDsv41Config, parse(obj.value.object));
    const big = Profile.named("EN-EU-Code-192G").?;
    try std.testing.expect(!big.native(0));
    try std.testing.expectEqualSlices(i32, &.{ 3, 0, 25, 25, 30, 112, 1024, 256, 1 }, &big.layout(0));
}

test "universal stacked v2 maps and A8 crossover at three and four" {
    const two = Profile.named("Univ-v4-2Bank") orelse return error.MissingProfile;
    const one = Profile.named("Univ-v4-3b") orelse return error.MissingProfile;
    try std.testing.expectEqualSlices(i32, &.{ 2, 1, 25, 25, 25, 110, 1024, 256, 1 }, &two.layout(1));
    try std.testing.expectEqualSlices(i32, &.{ 2, 1, 30, 30, 30, 0, 1024, 256, 1 }, &one.layout(1));
    var map: [E]i32 = undefined;
    for (&map, 0..) |*v, i| v.* = ci(i) - 110;
    try validateMap(&map, two.hot());
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_]usize{ 3, 4 }) |threshold| {
        const p = try Plan.build(arena.allocator(), &map, &.{ 105, 110, 111, 112, 110, 111, 112, 111, 112, 112 }, threshold);
        try std.testing.expectEqual(@as(usize, 1), p.hot_end);
        try std.testing.expectEqual(@as(usize, if (threshold == 3) 3 else 6), p.mv_end);
        try std.testing.expectEqual(5 - threshold, p.tiles.len);
        try std.testing.expectEqual(threshold, p.tiles[0].live);
    }
}
