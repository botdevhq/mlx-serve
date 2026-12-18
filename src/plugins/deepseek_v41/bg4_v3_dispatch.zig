//! Bot.dev BG4v3 Resident DeepSeek-V4.1 Routed Experts (2-Tier Cold + Native MXFP4 Hot).
//! New BG4v3 codebook/wire format (256-state MSB-first trellis, PCG64(20261216) constants,
//! 5/3-bit byte-split unpack, single contiguous [coarse | lane-strided fine] row layout,
//! 2-tier cold bank dispatch). Built on earlier Bot.dev mlx-serve deepseek_v41 dispatch
//! scaffolding (Groups, MLX kernel launcher, fused shared MXFP8 + HC routing).
//! Prior-art note: draws conceptually on QTIP trellis quantization and coarse-plus-refinement
//! trellises (e.g. Morrowmake FITQ Q3).
//! Layout, plan, and metadata unit tests run without MLX or an Apple SDK.
const std = @import("std");

const D = 5120;
const I = 2304;
const E = 384;
const TOP = 6;
const PRUNED = std.math.minInt(i32);
pub const MAGIC_VER: i32 = 3001;

const all_rates = [_]u8{ 15, 20, 25, 30, 35 };

pub fn isValidRate(rate: i32) bool {
    return rate == 15 or rate == 20 or rate == 25 or rate == 30 or rate == 35;
}

pub fn rateIndex(rate: u8) usize {
    return (rate - 15) / 5;
}

pub fn coarseWords(k: usize, rate: u8) usize {
    return (k / 128) * @as(usize, if (rate == 15 or rate == 25 or rate == 35) 6 else 4);
}

pub fn fineWords(k: usize, rate: u8) usize {
    if (rate == 15) return 0;
    return (k / 32) * @as(usize, if (rate >= 30) 2 else 1);
}

pub fn rowWords(k: usize, rate: u8) usize {
    return coarseWords(k, rate) + fineWords(k, rate);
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

/// Exact signed int8 weight at group g, lane 0..3 decoded from a BG4v3 row stream.
pub fn decodeI8At(row: []const u32, sw_w: usize, g: usize, rate: u8) [4]i8 {
    const c0_tbl = [_]u32{ 2256053735, 2307823053, 757290639, 202243275 };
    const c1_tbl = [_]u32{ 3975542247, 4239313087, 1619884813, 2437584051 };
    const ksc: usize = if (rate == 15 or rate == 25 or rate == 35) 6 else 4;
    const fb: usize = if (rate == 15) 0 else if (rate >= 30) 2 else 1;
    const width: u5 = @intCast(8 + ksc);
    const emask: u32 = (@as(u32, 1) << width) - 1;
    const dlt: u32 = switch (rate) {
        15 => 0,
        20 => 32,
        25 => 24,
        30 => 18,
        35 => 12,
        else => unreachable,
    };
    const off: u32 = (@as(u32, 128) - @as(u32, @intCast(rateBias(rate)))) *% 0x01010101;
    const end = (g + 1) * ksc;
    const wi = (end - 1) >> 5;
    const rshift: u5 = @intCast((0 -% end) & 31);
    const need_prev = @as(usize, rshift) > (32 - @as(usize, width));
    const prev: u32 = if (need_prev and wi != 0) row[wi - 1] else 0;
    var w: u32 = row[wi] >> rshift;
    if (need_prev) w |= prev << @as(u5, @intCast(32 - @as(usize, rshift)));
    const edge = w & emask;
    const x = (edge ^ (edge >> 7)) ^ 0x2A55;
    const p0 = x *% c0_tbl[g & 3];
    const p1 = x *% c1_tbl[g & 3] +% 0x5B93A71D;
    const c = ((p0 >> 3) & 0x1F1F1F1F) +% ((p1 >> 3) & 0x1F1F1F1F) +% (((p0 & 0x07070707) +% (p1 & 0x07070707)) << 2);
    const packed_i8: u32 = if (fb == 0)
        (c +% off) ^ 0x80808080
    else if (fb == 1) blk: {
        const f = (row[sw_w + (g >> 3)] >> @as(u5, @intCast(g & 7))) & 0x01010101;
        break :blk (c +% dlt *% f +% off) ^ 0x80808080;
    } else blk: {
        const f = (row[sw_w + (g >> 2)] >> @as(u5, @intCast((g & 3) << 1))) & 0x03030303;
        break :blk (c +% dlt *% f +% off) ^ 0x80808080;
    };
    return .{
        @bitCast(@as(u8, @truncate(packed_i8))),
        @bitCast(@as(u8, @truncate(packed_i8 >> 8))),
        @bitCast(@as(u8, @truncate(packed_i8 >> 16))),
        @bitCast(@as(u8, @truncate(packed_i8 >> 24))),
    };
}

/// Exact signed int8 weight at phase=0, lane=0 when stream words are all zero.
fn zeroStreamCode(rate: u8) f32 {
    const zeros: [16]u32 = @splat(0);
    return @floatFromInt(decodeI8At(&zeros, 8, 0, rate)[0]);
}

pub const Config = struct {
    version: u8 = 0,
    int8_min: u8 = 0,

    pub fn enabled(self: Config) bool {
        return self.version != 0;
    }

    pub fn native(self: Config, li: usize) bool {
        _ = self;
        return li == 0;
    }
};

/// Absence preserves stock / legacy paths. Strict schema check for "botdev_bg4_v3".
pub fn parse(root: std.json.ObjectMap) error{UnsupportedDsv41Config}!Config {
    const v = root.get("botdev_bg4_v3") orelse return .{};
    const bad = error.UnsupportedDsv41Config;
    if (v != .object or v.object.count() != 5) return bad;
    const ver = v.object.get("version") orelse return bad;
    const a8 = v.object.get("int8_min_rows") orelse return bad;
    const rgu = v.object.get("rot_gu") orelse return bad;
    const rdn = v.object.get("rot_dn") orelse return bad;
    const fold = v.object.get("scale_folded") orelse return bad;
    if (ver != .integer or ver.integer != 1 or a8 != .integer or
        rgu != .integer or rgu.integer != 1024 or
        rdn != .integer or rdn.integer != 256 or
        fold != .bool or !fold.bool) return bad;
    const int8_min: u8 = switch (a8.integer) {
        0, 3, 4, 8, 16, 64 => @intCast(a8.integer),
        else => return bad,
    };
    return .{ .version = 1, .int8_min = int8_min };
}

fn ci(x: usize) c_int {
    return @intCast(x);
}

pub const Meta = struct {
    n_hot: usize,
    n_hi: usize,
    n_lo: usize,
    rate_hi_gu: u8,
    rate_hi_dn: u8,
    rate_lo_gu: u8,
    rate_lo_dn: u8,
};

pub fn validateMeta(raw: []const i32, li: usize) !Meta {
    if (raw.len != 12) return error.Bg4BadMeta;
    if (raw[0] != MAGIC_VER or raw[1] != ci(li)) return error.Bg4BadMeta;
    if (raw[2] < 0 or raw[3] < 0 or raw[4] < 0) return error.Bg4BadMeta;
    const n_hot: usize = @intCast(raw[2]);
    const n_hi: usize = @intCast(raw[3]);
    const n_lo: usize = @intCast(raw[4]);
    if (n_hot + n_hi + n_lo != E or n_hi + n_lo == 0) return error.Bg4BadMeta;
    for (raw[5..9]) |r| if (!isValidRate(r)) return error.Bg4BadRate;
    if (raw[9] != 1024 or raw[10] != 256 or raw[11] != 1) return error.Bg4BadMeta;
    return .{
        .n_hot = n_hot,
        .n_hi = n_hi,
        .n_lo = n_lo,
        .rate_hi_gu = @intCast(raw[5]),
        .rate_hi_dn = @intCast(raw[6]),
        .rate_lo_gu = @intCast(raw[7]),
        .rate_lo_dn = @intCast(raw[8]),
    };
}

/// Hot slots encode -(slot+1) for slot in 0..n_hot-1.
/// Cold slots encode 0..n_hi-1 (bg4_hi) and n_hi..n_hi+n_lo-1 (bg4_lo).
pub fn validateMap(map: []const i32, n_hot: usize, n_cold: usize) !void {
    if (map.len != E or n_hot + n_cold != E) return error.Bg4BadMap;
    var seen: [E]bool = @splat(false);
    for (map) |v| {
        if (v < -ci(n_hot) or v >= ci(n_cold)) return error.Bg4BadMap;
        const pos: usize = @intCast(v + ci(n_hot));
        if (seen[pos]) return error.Bg4BadMap;
        seen[pos] = true;
    }
}

const Tile = extern struct { expert: u32, first: u32, live: u32 };

/// Five-part stable counting sort for wide prefill:
///   0: hot MXFP4
///   1: bg4_hi small groups (< threshold)
///   2: bg4_hi A8 NAX tiles (>= threshold)
///   3: bg4_lo small groups (< threshold)
///   4: bg4_lo A8 NAX tiles (>= threshold)
const Plan = struct {
    order: []u32,
    src: []u32,
    inverse: []u32,
    slots: []u32,
    tiles_hot: []Tile,
    tiles_hi: []Tile,
    tiles_lo: []Tile,
    ends: [5]usize,

    fn build(arena: std.mem.Allocator, map: []const i32, n_hi: usize, ids: []const u32, threshold: usize) !Plan {
        if (ids.len == 0 or ids.len > 8192 * TOP or map.len != E) return error.Bg4BadShape;
        var counts: [E]usize = @splat(0);
        var global: [E]usize = @splat(E);
        for (map, 0..) |v, e| {
            if (v == PRUNED) continue;
            if (v < -ci(E) or v >= ci(E)) return error.Bg4BadMap;
            global[if (v < 0) @as(usize, @intCast(-1 - v)) else E - 1 - @as(usize, @intCast(v))] = e;
        }
        for (ids) |e| {
            if (e >= E or map[e] == PRUNED) return error.Bg4BadExpert;
            counts[e] += 1;
        }
        var next: [E]usize = undefined;
        const order = try arena.alloc(u32, ids.len);
        const src = try arena.alloc(u32, ids.len);
        const inverse = try arena.alloc(u32, ids.len);
        const slots = try arena.alloc(u32, ids.len);
        const tiles_hot = try arena.alloc(Tile, E + ids.len / 32);
        const tiles_hi = try arena.alloc(Tile, E + ids.len / 32);
        const tiles_lo = try arena.alloc(Tile, E + ids.len / 32);
        var ends: [5]usize = undefined;
        var nt_hot: usize = 0;
        var nt_hi: usize = 0;
        var nt_lo: usize = 0;
        var pos: usize = 0;
        for (0..5) |part| {
            const start = pos;
            for (0..E) |j| {
                const e = global[if (part == 0) j else E - 1 - j];
                if (e == E) continue;
                const count = counts[e];
                if (count == 0) continue;
                const v = map[e];
                const is_a8 = threshold != 0 and count >= threshold;
                const which: usize = if (v < 0)
                    0
                else if (@as(usize, @intCast(v)) < n_hi)
                    (if (is_a8) 2 else 1)
                else
                    (if (is_a8) 4 else 3);
                if (which != part) continue;
                const slot: u32 = if (v < 0)
                    @intCast(-1 - v)
                else if (@as(usize, @intCast(v)) < n_hi)
                    @intCast(v)
                else
                    @intCast(@as(usize, @intCast(v)) - n_hi);
                next[e] = pos;
                @memset(slots[pos..][0..count], slot);
                if ((part == 0 and threshold != 0) or part == 2 or part == 4) {
                    const tdst = if (part == 0) tiles_hot else if (part == 2) tiles_hi else tiles_lo;
                    const tcnt = if (part == 0) &nt_hot else if (part == 2) &nt_hi else &nt_lo;
                    var off: usize = 0;
                    while (off < count) : (off += 32) {
                        tdst[tcnt.*] = .{
                            .expert = slot,
                            .first = @intCast(pos - start + off),
                            .live = @intCast(@min(32, count - off)),
                        };
                        tcnt.* += 1;
                    }
                }
                pos += count;
            }
            ends[part] = pos;
        }
        for (ids, 0..) |e, p| {
            const dst = next[e];
            order[dst] = @intCast(p);
            src[dst] = @intCast(p / TOP);
            inverse[p] = @intCast(dst);
            next[e] = dst + 1;
        }
        return .{
            .order = order,
            .src = src,
            .inverse = inverse,
            .slots = slots,
            .tiles_hot = tiles_hot[0..nt_hot],
            .tiles_hi = tiles_hi[0..nt_hi],
            .tiles_lo = tiles_lo[0..nt_lo],
            .ends = ends,
        };
    }

    /// Single-bank Plan for Layer 0 (all E experts are native MXFP4).
    fn buildNative(arena: std.mem.Allocator, ids: []const u32) !struct { order: []u32, src: []u32, inverse: []u32, tiles: []Tile } {
        if (ids.len == 0 or ids.len > 8192 * TOP) return error.Bg4BadShape;
        var counts: [E]usize = @splat(0);
        for (ids) |e| {
            if (e >= E) return error.Bg4BadExpert;
            counts[e] += 1;
        }
        var next: [E]usize = undefined;
        const order = try arena.alloc(u32, ids.len);
        const src = try arena.alloc(u32, ids.len);
        const inverse = try arena.alloc(u32, ids.len);
        const tiles = try arena.alloc(Tile, E + ids.len / 32);
        var nt: usize = 0;
        var pos: usize = 0;
        for (0..E) |e| {
            const count = counts[e];
            if (count == 0) continue;
            next[e] = pos;
            var off: usize = 0;
            while (off < count) : (off += 32) {
                tiles[nt] = .{ .expert = @intCast(e), .first = @intCast(pos + off), .live = @intCast(@min(32, count - off)) };
                nt += 1;
            }
            pos += count;
        }
        for (ids, 0..) |e, p| {
            const dst = next[e];
            order[dst] = @intCast(p);
            src[dst] = @intCast(p / TOP);
            inverse[p] = @intCast(dst);
            next[e] = dst + 1;
        }
        return .{ .order = order, .src = src, .inverse = inverse, .tiles = tiles[0..nt] };
    }
};

fn batchWidth(count: usize) usize {
    for ([_]usize{ 2, 4, 8, 16, 32 }) |width| if (count <= width) return width;
    return 64;
}

const Groups = struct {
    data: []u32,
    width: usize,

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

pub fn section(comptime bundle: []const u8, comptime key: []const u8) [:0]const u8 {
    @setEvalBranchQuota(5_000_000);
    const tag = "// @section " ++ key ++ "\n";
    const start = (std.mem.indexOf(u8, bundle, tag) orelse @compileError("missing Metal section: " ++ key)) + tag.len;
    const stop = std.mem.indexOfPos(u8, bundle, start, "// @section ") orelse @compileError("unterminated Metal section");
    return bundle[start..stop] ++ "\n";
}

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

        const BankProj = struct {
            stream: A,
            scale: A,
            stream_v: A = none,
            scale_v: A = none,
            count: usize = 0,
            rate: u8 = 25,
        };
        const TierPair = struct {
            hi: BankProj,
            lo: BankProj,
        };
        const Hot = struct {
            gu: ds.Bank,
            dn: ds.Bank,
            gu_v: ds.Bank = .{ .w = none },
            dn_v: ds.Bank = .{ .w = none },
            count: usize = 0,
            ids: A,
            mask: A,
        };
        pub const Layer = struct {
            gu: TierPair,
            dn: TierPair,
            n_hi: usize = 0,
            n_lo: usize = 0,
            dims: A,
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
                    "bg4_decode_prepare" ++ tail,
                    &.{ "x", "signs", "bank", "idx" },
                    if (a8) &.{ "groups", "xr", "xq", "ascale" } else &.{ "groups", "xr" },
                    prep_body,
                    comptime header ++ section(bundle, "route_header"),
                );
                const args = [_][*:0]const u8{ "x", "hi_s", "hi_sc", "lo_s", "lo_sc", "groups", "wts", "src", "hw", "hs", "dims" };
                const mm_body = comptime if (a8) section(bundle, "decode_mm") else "";
                const proj_hdr = comptime header ++ ds.swar_fp4_header ++ "\n" ++ (if (a8) section(bundle, "mpp") else "");
                const proj_body = comptime section(bundle, "decode_project") ++ mm_body ++ section(bundle, "decode_mv_2tier");
                self.proj = try ds.buildKernel(
                    "bg4_decode_project" ++ tail,
                    if (a8) &(args ++ [_][*:0]const u8{ "xq", "ascale" }) else &args,
                    &.{"y"},
                    proj_body,
                    proj_hdr,
                );
                const ffn_args = args ++ [_][*:0]const u8{ "sw", "ss", "s_in" };
                self.ffn_proj = try ds.buildKernel(
                    "bg4_ffn_project" ++ tail,
                    if (a8) &(ffn_args ++ [_][*:0]const u8{ "xq", "ascale" }) else &ffn_args,
                    &.{ "y", "s_out" },
                    comptime section(bundle, "ffn_shared_proj") ++ proj_body,
                    proj_hdr,
                );
                self.act = try ds.buildKernel(
                    "bg4_decode_act" ++ tail,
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
            qmm_mv: K = .{},
            wide_red3: K = .{},
            wide_red3_hc: K = .{},
            wide_red1_hc: K = .{},
            hc_ss_norm: K = .{},
            hc_exp_norm_ss: K = .{},
            hc_mix_scale: K = .{},
            short: K = .{},
            short_hc: K = .{},
            gu_tok: K = .{},
            hot_tok: K = .{},
            gather_q: K = .{},
            gather_q_row: K = .{},
            dn_a8: K = .{},
            hot_act_a8: K = .{},
            hot_mm: K = .{},
            dense_qx: K = .{},
            mxfp8_pack: K = .{},
            dense_mm: K = .{},
            woa_qx: K = .{},
            woa_mm: K = .{},
            dspark_attn: K = .{},
            config: Config,
            rotate: K = .{},
            batch: K = .{},
            act: K = .{},
            mm: [5]K = @splat(.{}),

            pub fn init(cfg: Config, nax: bool) !Kernels {
                var self: Kernels = .{ .config = cfg };
                errdefer self.deinit();
                if (!nax) self.config.int8_min = 0;
                self.rotate = try ds.buildKernel("bg4_rht1024", &.{ "x", "signs" }, &.{"y"}, comptime section(bundle, "bg4_rht1024"), fwht);
                self.act = try ds.buildKernel("bg4_swiglu_rht256", &.{ "gu", "wts", "signs" }, &.{"y"}, comptime section(bundle, "swiglu_rht256_fused"), fwht);
                self.batch = try ds.buildKernel("bg4_qmv_batch", &.{ "x", "stream", "srow", "groups" }, &.{"y"}, comptime section(bundle, "qmv_batch") ++ section(bundle, "qmv_core"), common);
                if (!nax) self.qmm_mv = try ds.buildKernel("bg4_qmm_mv", &.{ "x", "stream", "srow", "groups" }, &.{"y"}, comptime section(bundle, "qmm_mv"), comptime common ++ "#include <metal_simdgroup_matrix>\n");
                self.wide_red = try ds.buildKernel("bg4_wide_reduce", &.{ "joined", "inv" }, &.{"y"}, comptime section(bundle, "wide_reduce"), common);
                self.wide_red3 = try ds.buildKernel("bg4_wide_reduce_3", &.{ "p0", "p1", "p2", "inv", "sh", "bounds" }, &.{"y"}, comptime section(bundle, "wide_reduce_3"), common);
                self.wide_red3_hc = try ds.buildKernel("bg4_wide_reduce_3_hc", &.{ "p0", "p1", "p2", "inv", "sh", "bounds", "res", "post", "comb" }, &.{"y"}, comptime section(bundle, "wide_reduce_3_hc"), common);
                self.wide_red1_hc = try ds.buildKernel("bg4_wide_reduce_1_hc", &.{ "p0", "inv", "sh", "res", "post", "comb" }, &.{"y"}, comptime section(bundle, "wide_reduce_1_hc"), common);
                self.hc_ss_norm = try ds.buildKernel("bg4_hc_ss_norm", &.{ "x", "dots", "scale", "base", "eps", "cpre", "w" }, &.{ "z", "h_out" }, comptime section(bundle, "bg4_hc_ss_norm"), common);
                self.hc_exp_norm_ss = try ds.buildKernel("bg4_hc_expand_norm_ss", &.{ "y", "res", "post", "comb", "cpre", "w", "eps" }, &.{ "h_out", "inv_x1", "x1" }, comptime section(bundle, "bg4_hc_expand_norm_ss"), common);
                self.hc_mix_scale = try ds.buildKernel("bg4_hc_mix_scale", &.{ "dots", "inv_x1", "scale", "base" }, &.{"z"}, comptime section(bundle, "bg4_hc_mix_scale"), common);
                self.dspark_attn = try ds.buildKernel("bg4_dspark_attn", &.{ "q", "main_keys", "kv_roped", "sink" }, &.{"o"}, comptime section(bundle, "bg4_dspark_attn"), common);
                try self.dec[0].build(false);
                if (self.config.int8_min != 0 and self.config.int8_min <= ds.region_rows) try self.dec[1].build(true);
                self.short = try ds.buildKernel(
                    "bg4_short_down",
                    &.{ "x", "hi_s", "hi_sc", "lo_s", "lo_sc", "groups", "hw", "hs", "dims" },
                    &.{"y"},
                    comptime section(bundle, "short_down"),
                    common ++ ds.swar_fp4_header,
                );
                self.short_hc = try ds.buildKernel(
                    "bg4_short_down_hc",
                    &.{ "x", "hi_s", "hi_sc", "lo_s", "lo_sc", "groups", "hw", "hs", "dims", "sact", "sw", "ss", "res", "post", "comb" },
                    &.{"y"},
                    comptime section(bundle, "short_down_hc"),
                    common ++ ds.swar_fp4_header,
                );
                self.sum = try ds.buildKernel("bg4_decode_sum", &.{"dn"}, &.{"y"}, comptime section(bundle, "decode_sum"), common);
                self.sum_hc = try ds.buildKernel("bg4_decode_sum_hc", &.{ "dn", "sdn", "res", "post", "comb" }, &.{"y"}, comptime section(bundle, "decode_sum_hc"), common);
                if (self.config.int8_min != 0) {
                    const header = comptime fwht ++ section(bundle, "transforms");
                    self.gu_tok = try ds.buildKernel("bg4_rht1024_quant_tok_a8", &.{ "x", "signs" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_rht1024_quant_tok_a8"), header);
                    self.hot_tok = try ds.buildKernel("bg4_hot_quant_tok_a8", &.{"x"}, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_hot_quant_tok_a8"), header);
                    self.gather_q = try ds.buildKernel("bg4_gather_q_a8", &.{ "xq_tok", "as_tok", "rows" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_gather_q_a8"), common);
                    self.gather_q_row = try ds.buildKernel("bg4_gather_q_row", &.{ "xq_tok", "as_tok", "rows" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_gather_q_row"), common);
                    self.dn_a8 = try ds.buildKernel("bg4_rht256_quant_a8", &.{ "gu", "wts", "signs" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_rht256_quant_a8"), header);
                    self.hot_act_a8 = try ds.buildKernel("bg4_hot_swiglu_quant_a8", &.{ "gu", "wts" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_hot_swiglu_quant_a8"), header);
                    self.hot_mm = try ds.buildKernel("bg4_hot_qmm_i8", &.{ "xq", "hw", "hs", "ascale", "tiles", "nbank" }, &.{"y"}, comptime section(bundle, "hot_qmm_i8"), common ++ comptime section(bundle, "mpp"));
                    self.dense_qx = try ds.buildKernel("bg4_dense_quant_x_a8", &.{"x"}, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_dense_quant_x_a8"), fwht);
                    self.mxfp8_pack = try ds.buildKernel("bg4_mxfp8_pack_i8", &.{ "w", "s" }, &.{ "wq", "wsc" }, comptime section(bundle, "bg4_mxfp8_pack_i8"), fwht);
                    self.dense_mm = try ds.buildKernel("bg4_dense_qmm_i8", &.{ "xq", "wq", "ascale", "wsc", "meta" }, &.{"y"}, comptime section(bundle, "bg4_dense_qmm_i8"), common ++ comptime section(bundle, "mpp"));
                    self.woa_qx = try ds.buildKernel("bg4_woa_rht256_qx", &.{ "x", "meta" }, &.{ "xq", "ascale" }, comptime section(bundle, "bg4_woa_rht256_qx"), fwht);
                    self.woa_mm = try ds.buildKernel("bg4_woa_qmm_i8", &.{ "xq", "wq", "ascale", "wsc", "meta" }, &.{"y"}, comptime section(bundle, "bg4_woa_qmm_i8"), common ++ comptime section(bundle, "mpp"));
                    for (all_rates, 0..) |rate, idx| {
                        self.mm[idx] = try ds.buildKernel(
                            mmName(rate),
                            &.{ "xq", "stream", "srow", "ascale", "tiles", "nbank" },
                            &.{"y"},
                            comptime section(bundle, "qmm") ++ section(bundle, "qmm_wide_core"),
                            common ++ comptime section(bundle, "mpp"),
                        );
                    }
                }
                return self;
            }

            fn mmName(rate: u8) [*:0]const u8 {
                return switch (rate) {
                    15 => "bg4_v3_qmm_int8_1p5b",
                    20 => "bg4_v3_qmm_int8_2b",
                    25 => "bg4_v3_qmm_int8_2p5b",
                    30 => "bg4_v3_qmm_int8_3b",
                    35 => "bg4_v3_qmm_int8_3p5b",
                    else => unreachable,
                };
            }

            pub fn deinit(self: Kernels) void {
                for (self.dec) |dk| dk.deinit();
                for ([_]K{ self.rotate, self.batch, self.qmm_mv, self.act, self.sum, self.sum_hc, self.wide_red, self.wide_red3, self.wide_red3_hc, self.wide_red1_hc, self.hc_ss_norm, self.hc_exp_norm_ss, self.hc_mix_scale, self.dspark_attn, self.short, self.short_hc, self.gu_tok, self.hot_tok, self.gather_q, self.gather_q_row, self.dn_a8, self.hot_act_a8, self.hot_mm, self.dense_qx, self.mxfp8_pack, self.dense_mm, self.woa_qx, self.woa_mm } ++ self.mm) |k|
                    if (k.ctx != null) {
                        _ = mlx.mlx_fast_metal_kernel_free(k);
                    };
            }
        };

        fn get(w: anytype, li: usize, comptime suffix: []const u8, dt: mlx.mlx_dtype, shape: []const c_int) !A {
            var buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "layers.{d}.ffn.experts." ++ suffix, .{li});
            const a = w.get(key) orelse return error.Bg4MissingTensor;
            if (mlx.mlx_array_dtype(a) != dt or !std.mem.eql(c_int, mlx.getShape(a), shape)) return error.Bg4BadTensor;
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

        fn loadBank(m: *Model, w: anytype, li: usize, comptime bank: []const u8, comptime proj: []const u8, count: usize, rate: u8, n: usize, k: usize) !BankProj {
            const rw = rowWords(k, rate);
            const stream = try get(w, li, bank ++ "." ++ proj ++ ".stream", .uint32, &.{ ci(count), ci(n), ci(rw) });
            const scale = try get(w, li, bank ++ "." ++ proj ++ ".scale", .float16, &.{ ci(count), ci(n) });
            return .{
                .stream = stream,
                .scale = scale,
                .stream_v = try oneExpertSlice(m, stream),
                .scale_v = try oneExpertSlice(m, scale),
                .count = count,
                .rate = rate,
            };
        }

        fn loadTierPair(m: *Model, w: anytype, li: usize, comptime proj: []const u8, n_hi: usize, rate_hi: u8, n_lo: usize, rate_lo: u8, n: usize, k: usize) !TierPair {
            const hi_opt: ?BankProj = if (n_hi > 0) try loadBank(m, w, li, "bg4_hi", proj, n_hi, rate_hi, n, k) else null;
            const lo_opt: ?BankProj = if (n_lo > 0) try loadBank(m, w, li, "bg4_lo", proj, n_lo, rate_lo, n, k) else null;
            const hi = hi_opt orelse blk: {
                const lo_ref = lo_opt.?;
                break :blk BankProj{
                    .stream = lo_ref.stream,
                    .scale = lo_ref.scale,
                    .stream_v = lo_ref.stream_v,
                    .scale_v = lo_ref.scale_v,
                    .count = 0,
                    .rate = rate_hi,
                };
            };
            const lo = lo_opt orelse blk: {
                const hi_ref = hi_opt.?;
                break :blk BankProj{
                    .stream = hi_ref.stream,
                    .scale = hi_ref.scale,
                    .stream_v = hi_ref.stream_v,
                    .scale_v = hi_ref.scale_v,
                    .count = 0,
                    .rate = rate_lo,
                };
            };
            return .{ .hi = hi, .lo = lo };
        }

        fn fp4(w: anytype, li: usize, comptime proj: []const u8, hot: usize, n: usize, k: usize) !ds.Bank {
            return .{
                .w = try get(w, li, "hot." ++ proj ++ ".weight", .uint32, &.{ ci(hot), ci(n), ci(k / 8) }),
                .s = try get(w, li, "hot." ++ proj ++ ".scales", .uint8, &.{ ci(hot), ci(n), ci(k / 32) }),
                .qp = .{ .mode = .mxfp4, .bits = 4, .group_size = 32 },
            };
        }

        fn loadSigns(w: anytype, li: usize, comptime field: []const u8, size: usize) !A {
            const a = try get(w, li, field, .float32, &.{ci(size)});
            try mlx.check(mlx.mlx_array_eval(a));
            const ptr = mlx.mlx_array_data_float32(a) orelse return error.Bg4BadTensor;
            for (ptr[0..size]) |v| if (@abs(v) != 1.0) return error.Bg4BadSign;
            return a;
        }

        pub fn load(m: *Model, w: anytype, li: usize) !?Layer {
            const cfg = (m.bg4 orelse return null).config;
            if (cfg.native(li)) {
                inline for (.{ "w1", "w3", "w2" }, 0..) |proj, i| {
                    const n = if (i == 2) D else I;
                    const k = if (i == 2) I else D;
                    _ = try get(w, li, proj ++ ".weight", .uint32, &.{ E, n, k / 8 });
                    _ = try get(w, li, proj ++ ".scales", .uint8, &.{ E, n, k / 32 });
                }
                return null;
            }
            const meta_a = try get(w, li, "bg4_meta", .int32, &.{12});
            try mlx.check(mlx.mlx_array_eval(meta_a));
            const meta_ptr = mlx.mlx_array_data_int32(meta_a) orelse return error.Bg4BadMeta;
            const meta = try validateMeta(meta_ptr[0..12], li);

            const map = try get(w, li, "bg4_map", .int32, &.{E});
            try mlx.check(mlx.mlx_array_eval(map));
            const ptr = mlx.mlx_array_data_int32(map) orelse return error.Bg4BadMap;
            try validateMap(ptr[0..E], meta.n_hot, meta.n_hi + meta.n_lo);

            var hot: ?Hot = null;
            if (meta.n_hot != 0) {
                var ids: [E]u32 = undefined;
                var mask: [E]f32 = undefined;
                for (ptr[0..E], 0..) |v, e| {
                    ids[e] = if (v < 0) @intCast(-1 - v) else 0;
                    mask[e] = if (v < 0) 1.0 else 0.0;
                }
                const hgu = try fp4(w, li, "gu", meta.n_hot, 2 * I, D);
                const hdn = try fp4(w, li, "dn", meta.n_hot, D, I);
                hot = .{
                    .gu = hgu,
                    .dn = hdn,
                    .gu_v = try oneExpertBank(m, hgu),
                    .dn_v = try oneExpertBank(m, hdn),
                    .count = meta.n_hot,
                    .ids = try m.own(mlx.mlx_array_new_data(&ids, &[_]c_int{E}, 1, .uint32)),
                    .mask = try m.own(mlx.mlx_array_new_data(&mask, &[_]c_int{E}, 1, .float32)),
                };
            }
            const dims_data = [_]u32{ @intCast(meta.n_hi), @intCast(meta.n_lo), @intCast(meta.n_hot) };
            return .{
                .gu = try loadTierPair(m, w, li, "gu", meta.n_hi, meta.rate_hi_gu, meta.n_lo, meta.rate_lo_gu, 2 * I, D),
                .dn = try loadTierPair(m, w, li, "dn", meta.n_hi, meta.rate_hi_dn, meta.n_lo, meta.rate_lo_dn, D, I),
                .n_hi = meta.n_hi,
                .n_lo = meta.n_lo,
                .dims = try m.own(mlx.mlx_array_new_data(&dims_data, &[_]c_int{3}, 1, .uint32)),
                .sign_gu = try loadSigns(w, li, "bg4_sign_gu", D),
                .sign_dn = try loadSigns(w, li, "bg4_sign_dn", I),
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

        fn configure3(dt: mlx.mlx_dtype, gx: usize, gy: usize, gz: usize, tg: usize) !Cfg {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(gx), ci(gy), ci(gz)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            return cfg;
        }

        fn output1(cfg: Cfg, n: usize, dt: mlx.mlx_dtype) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, dt));
        }

        fn output(cfg: Cfg, rows: usize, cols: usize, dt: mlx.mlx_dtype) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(cols) }, 2, dt));
        }

        fn output3(cfg: Cfg, d0: usize, d1: usize, d2: usize, dt: mlx.mlx_dtype) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(d0), ci(d1), ci(d2) }, 3, dt));
        }

        fn arg(cfg: Cfg, key: [*:0]const u8, value: usize) !void {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, key, ci(value)));
        }

        fn quantOutputs(cfg: Cfg, pairs: usize, k: usize) !void {
            try output(cfg, pairs + 31, k, .int8);
            try output(cfg, pairs + 31, k / 128, .float32);
        }

        fn rotate(sc: *Scope, kernels: Kernels, b: *const Layer, x: A) !A {
            const rows: usize = @intCast(mlx.getShape(x)[0]);
            const dt = mlx.mlx_array_dtype(x);
            const cfg = try configure(dt, D / 1024 * 128, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, D, dt);
            return (try launch(sc, kernels.rotate, &.{ x, b.sign_gu }, cfg, 1))[0];
        }

        const DecodePlan = struct {
            kernels: Decode,
            pairs: usize,
            bm: usize,
            cut: usize,
            dims: A,
            groups: A,
            wts: A,
            dt: mlx.mlx_dtype,

            fn run(p: DecodePlan, sc: *Scope, w: TierPair, hot: ?ds.Bank, src: A, x: A, q: ?[2]A, comptime gu: bool) !A {
                const n = if (gu) I else D;
                const nc: usize = if (gu) 2 else 4;
                const cfg = try configure(p.dt, n / (4 * nc) * 128, p.pairs, 128);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                try arg(cfg, "RATE_HI", w.hi.rate);
                try arg(cfg, "RATE_LO", w.lo.rate);
                try arg(cfg, "K", if (gu) D else I);
                try arg(cfg, "N", n);
                try arg(cfg, "BM", p.bm);
                try arg(cfg, "CUT", p.cut);
                try arg(cfg, "FAN", if (gu) TOP else 1);
                try arg(cfg, "GU", @intFromBool(gu));
                try arg(cfg, "HOT", @intFromBool(hot != null));
                try arg(cfg, "SOLO", @intFromBool(p.pairs == TOP));
                try arg(cfg, "PASS", 4);
                try arg(cfg, "HOT_PASS", 4);
                try arg(cfg, "POFF", 0);
                try output(cfg, if (gu and q != null) p.pairs * 2 else p.pairs, n, if (gu) .float32 else p.dt);
                const inputs = [_]A{ x, w.hi.stream_v, w.hi.scale_v, w.lo.stream_v, w.lo.scale_v, p.groups, p.wts, src, if (hot) |h| h.w else p.groups, if (hot) |h| h.s else p.groups, p.dims };
                const args = inputs ++ (q orelse [2]A{ none, none });
                return (try launch(sc, p.kernels.proj, args[0..if (q != null) args.len else inputs.len], cfg, 1))[0];
            }

            fn runShared(p: DecodePlan, sc: *Scope, w: TierPair, hot: ?ds.Bank, src: A, x: A, sbank: ds.Lin, s_in: A, rows: usize, q: ?[2]A, comptime gu: bool) ![2]A {
                const n = if (gu) I else D;
                const nc: usize = if (gu) 2 else 4;
                const cold_pass: usize = if (rows == 1) 1 else 4;
                const hot_pass: usize = if (rows == 1) 1 else 4;
                const sh_pass: usize = if (rows == 1) 1 else if (rows <= 4) 4 else 6;
                const s_slices = (rows + sh_pass - 1) / sh_pass;
                const cfg = try configure(p.dt, n / (4 * nc) * 128, p.pairs + s_slices, 128);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                try arg(cfg, "RATE_HI", w.hi.rate);
                try arg(cfg, "RATE_LO", w.lo.rate);
                try arg(cfg, "K", if (gu) D else I);
                try arg(cfg, "N", n);
                try arg(cfg, "BM", p.bm);
                try arg(cfg, "CUT", p.cut);
                try arg(cfg, "FAN", if (gu) TOP else 1);
                try arg(cfg, "GU", @intFromBool(gu));
                try arg(cfg, "HOT", @intFromBool(hot != null));
                try arg(cfg, "SOLO", @intFromBool(rows == 1));
                try arg(cfg, "PASS", cold_pass);
                try arg(cfg, "HOT_PASS", hot_pass);
                try arg(cfg, "SH_PASS", sh_pass);
                try arg(cfg, "POFF", s_slices);
                try output(cfg, if (gu and q != null) p.pairs * 2 else p.pairs, n, if (gu) .float32 else p.dt);
                try output(cfg, rows, n, p.dt);
                const inputs = [_]A{ x, w.hi.stream_v, w.hi.scale_v, w.lo.stream_v, w.lo.scale_v, p.groups, p.wts, src, if (hot) |h| h.w else p.groups, if (hot) |h| h.s else p.groups, p.dims, sbank.w, sbank.s, s_in };
                const args = inputs ++ (q orelse [2]A{ none, none });
                return launch(sc, p.kernels.ffn_proj, args[0..if (q != null) args.len else inputs.len], cfg, 2);
            }
        };

        fn decodeCut(cfg: Config) usize {
            return if (cfg.int8_min != 0) @max(@as(usize, 16), @as(usize, cfg.int8_min)) else 0;
        }

        fn decodeFfn(sc: *Scope, kernels: Kernels, b: *const Layer, sgu: ds.Lin, sdn: ds.Lin, x: A, flat: A, wts: A, x1: A, sp: *const ds.Split, rows: usize, hc: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) decodeCut(kernels.config) else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(16, if (rows == 1) @as(usize, 1) else batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .dims = b.dims, .groups = prep[0], .wts = wts, .dt = dt };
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
            if (rows == 1) {
                const dc = try configure(dt, D * 256, rows, 256);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(dc);
                try arg(dc, "BM", bm);
                try arg(dc, "RATE_HI", b.dn.hi.rate);
                try arg(dc, "RATE_LO", b.dn.lo.rate);
                try arg(dc, "K", I);
                try arg(dc, "N", D);
                try arg(dc, "HOT", @intFromBool(b.hot != null));
                try arg(dc, "HC", hc);
                try output3(dc, rows, hc, D, dt);
                return (try launch(sc, kernels.short_hc, &.{
                    act[0], b.dn.hi.stream_v, b.dn.hi.scale_v, b.dn.lo.stream_v, b.dn.lo.scale_v,
                    prep[0], if (b.hot) |h| h.dn_v.w else prep[0], if (b.hot) |h| h.dn_v.s else prep[0], b.dims,
                    sact, sdn.w, sdn.s, x1, sp.post, sp.comb,
                }, dc, 1))[0];
            }
            const dn_res = try p.runShared(sc, b.dn, if (b.hot) |h| h.dn_v else null, act[0], act[0], sdn, sact, rows, if (a8) .{ act[1], act[2] } else null, false);
            const rc = try configure(dt, D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            try arg(rc, "HC", hc);
            try output3(rc, rows, hc, D, dt);
            return (try launch(sc, kernels.sum_hc, &.{ dn_res[0], dn_res[1], x1, sp.post, sp.comb }, rc, 1))[0];
        }

        pub fn ffnDecode(sc: *Scope, m: *const Model, ly: *const ds.Layer, b: *const Layer, x: A, idx: A, weights: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.bg4 orelse return null;
            if (m.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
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
            if (xs.len != 2 or xs[0] <= 0 or xs[0] > ci(ds.region_rows) or xs[1] != D) return null;
            const rows: usize = @intCast(xs[0]);
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != ci(rows) or x1s[1] <= 0 or x1s[1] > 32 or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            const hc: usize = @intCast(x1s[1]);
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            if (!std.mem.eql(c_int, mlx.getShape(sp.post), &.{ ci(rows), ci(hc) }) or
                !std.mem.eql(c_int, mlx.getShape(sp.comb), &.{ ci(rows), ci(hc), ci(hc) })) return null;
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs) return null;
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(if (mlx.mlx_array_dtype(weights) == .float32) weights else try sc.astype(weights, .float32), &.{ci(pairs)});
            const dcut = decodeCut(kernels.config);
            if (dcut != 0 and rows >= dcut)
                return try decodeFfn(sc, kernels, b, sgu, sdn, x, flat, wts, x1, sp, rows, hc, true);
            return try decodeFfn(sc, kernels, b, sgu, sdn, x, flat, wts, x1, sp, rows, hc, false);
        }

        fn routedWithSharedHcImpl(sc: *Scope, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, sdn_out: A, x1: A, sp: *const ds.Split, rows: usize, hc: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) decodeCut(kernels.config) else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(16, batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .dims = b.dims, .groups = prep[0], .wts = wts, .dt = dt };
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

        pub fn routedWithSharedHc(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A, sdn_out: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.bg4 orelse return null;
            if (m.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] < 3 or xs[0] > ci(ds.region_rows) or xs[1] != D) return null;
            const rows: usize = @intCast(xs[0]);
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != ci(rows) or x1s[1] <= 0 or x1s[1] > 32 or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            if (mlx.mlx_array_dtype(sdn_out) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(sdn_out), &.{ ci(rows), D })) return null;
            const hc: usize = @intCast(x1s[1]);
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            if (!std.mem.eql(c_int, mlx.getShape(sp.post), &.{ ci(rows), ci(hc) }) or
                !std.mem.eql(c_int, mlx.getShape(sp.comb), &.{ ci(rows), ci(hc), ci(hc) })) return null;
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs) return null;
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(if (mlx.mlx_array_dtype(weights) == .float32) weights else try sc.astype(weights, .float32), &.{ci(pairs)});
            const dcut = decodeCut(kernels.config);
            if (dcut != 0 and rows >= dcut)
                return try routedWithSharedHcImpl(sc, kernels, b, x, flat, wts, sdn_out, x1, sp, rows, hc, true);
            return try routedWithSharedHcImpl(sc, kernels, b, x, flat, wts, sdn_out, x1, sp, rows, hc, false);
        }

        fn decode(sc: *Scope, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, rows: usize, comptime a8: bool) !A {
            const dt = mlx.mlx_array_dtype(x);
            const pairs = rows * TOP;
            const cut = if (a8) decodeCut(kernels.config) else 0;
            const dk = kernels.dec[@intFromBool(a8)];
            const bm = if (a8) batchWidth(rows) else @min(16, if (rows == 1) @as(usize, 1) else batchWidth(rows));
            const padded = if (a8) rows + 31 else rows;
            const cfg = try configure(dt, (1 + D / 1024) * 128, padded, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try arg(cfg, "BM", bm);
            try arg(cfg, "CUT", cut);
            try output(cfg, pairs, bm + 4, .uint32);
            try output(cfg, rows, D, dt);
            if (a8) try quantOutputs(cfg, pairs, D);
            const prep = try launch(sc, dk.prep, &.{ x, b.sign_gu, b.map, flat }, cfg, if (a8) 4 else 2);
            const p: DecodePlan = .{ .kernels = dk, .pairs = pairs, .bm = bm, .cut = cut, .dims = b.dims, .groups = prep[0], .wts = wts, .dt = dt };
            const gu = try p.run(sc, b.gu, if (b.hot) |h| h.gu_v else null, x, prep[1], if (a8) .{ prep[2], prep[3] } else null, true);
            const ac = try configure(dt, I / 256 * 32, if (a8) pairs + 31 else pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(ac);
            try arg(ac, "BM", bm);
            try arg(ac, "CUT", cut);
            try output(ac, pairs, I, dt);
            if (a8) try quantOutputs(ac, pairs, I);
            const act = try launch(sc, dk.act, &.{ gu, wts, b.sign_dn, prep[0] }, ac, if (a8) 3 else 1);
            if (rows == 1) {
                const dc = try configure(dt, D * 192, rows, 192);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(dc);
                try arg(dc, "BM", bm);
                try arg(dc, "RATE_HI", b.dn.hi.rate);
                try arg(dc, "RATE_LO", b.dn.lo.rate);
                try arg(dc, "K", I);
                try arg(dc, "N", D);
                try arg(dc, "HOT", @intFromBool(b.hot != null));
                try output(dc, rows, D, .float32);
                return (try launch(sc, kernels.short, &.{
                    act[0], b.dn.hi.stream_v, b.dn.hi.scale_v, b.dn.lo.stream_v, b.dn.lo.scale_v,
                    prep[0], if (b.hot) |h| h.dn_v.w else prep[0], if (b.hot) |h| h.dn_v.s else prep[0], b.dims,
                }, dc, 1))[0];
            }
            const dn = try p.run(sc, b.dn, if (b.hot) |h| h.dn_v else null, act[0], act[0], if (a8) .{ act[1], act[2] } else null, false);
            const rc = try configure(dt, D, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            try output(rc, rows, D, .float32);
            return (try launch(sc, kernels.sum, &.{dn}, rc, 1))[0];
        }

        fn wideQuantTok(sc: *Scope, kernels: Kernels, x: A, signs_in: A, rows: usize) ![2]A {
            const cfg = try configure(mlx.mlx_array_dtype(x), 128, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, D, .int8);
            try output1(cfg, rows, .float32);
            return launch(sc, kernels.gu_tok, &.{ x, signs_in }, cfg, 2);
        }

        fn wideHotQuantTok(sc: *Scope, kernels: Kernels, x: A, rows: usize) ![2]A {
            const cfg = try configure(mlx.mlx_array_dtype(x), (D / 1024) * 128, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, D, .int8);
            try output(cfg, rows, D / 128, .float32);
            return launch(sc, kernels.hot_tok, &.{x}, cfg, 2);
        }

        fn wideGatherQ(sc: *Scope, kernels: Kernels, tok_q: [2]A, row_map: A, pairs: usize, pad: usize) ![2]A {
            const cfg = try configure(.bfloat16, 128, pairs + pad, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs + pad, D, .int8);
            try output(cfg, pairs + pad, D / 128, .float32);
            return launch(sc, kernels.gather_q, &.{ tok_q[0], tok_q[1], row_map }, cfg, 2);
        }

        fn wideGatherQRow(sc: *Scope, kernels: Kernels, tok_q: [2]A, row_map: A, pairs: usize, pad: usize) ![2]A {
            const cfg = try configure(.bfloat16, 128, pairs + pad, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs + pad, D, .int8);
            try output1(cfg, pairs + pad, .float32);
            return launch(sc, kernels.gather_q_row, &.{ tok_q[0], tok_q[1], row_map }, cfg, 2);
        }

        fn wideQuantDn(sc: *Scope, kernels: Kernels, gu: A, wts: A, signs_in: A, pairs: usize, pad: usize) ![2]A {
            const cfg = try configure(mlx.mlx_array_dtype(gu), 128, pairs + pad, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs + pad, I, .int8);
            try output1(cfg, pairs + pad, .float32);
            return launch(sc, kernels.dn_a8, &.{ gu, wts, signs_in }, cfg, 2);
        }

        fn wideHotSwiGluQuant(sc: *Scope, kernels: Kernels, gu: A, wts: A, pairs: usize, pad: usize) ![2]A {
            const cfg = try configure(mlx.mlx_array_dtype(gu), (I / 256) * 32, pairs + pad, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs + pad, I, .int8);
            try output(cfg, pairs + pad, I / 128, .float32);
            return launch(sc, kernels.hot_act_a8, &.{ gu, wts }, cfg, 2);
        }

        fn projectBank(sc: *Scope, kernels: Kernels, w: BankProj, x: A, sched: A, is_mm: bool, mode: u8, rows: usize, n: usize, k: usize, a8: ?[2]A) !A {
            const dt = mlx.mlx_array_dtype(x);
            const tg: usize = if (!is_mm) 128 else if (mode == 1 or mode == 3) 256 else if (mode == 2) 64 else 128;
            const gx = if (is_mm) (n + 63) / 64 * tg else (n + 31) / 32 * 128;
            const gy: usize = @intCast(mlx.getShape(sched)[0]);
            const cfg = try configure(dt, gx, gy, tg);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, n, dt);
            try arg(cfg, "RATE", w.rate);
            try arg(cfg, "K", k);
            try arg(cfg, "N", n);
            if (is_mm) {
                try arg(cfg, "PAIRED", mode);
                const q = a8 orelse return error.Bg4MissingQuantization;
                const nb = [_]u32{@intCast(w.count)};
                const nb_arr = try array(sc, &nb);
                return (try launch(sc, kernels.mm[rateIndex(w.rate)], &.{ q[0], w.stream_v, w.scale_v, q[1], sched, nb_arr }, cfg, 1))[0];
            }
            try arg(cfg, "NBANK", w.count);
            try arg(cfg, "BM", @intCast(mlx.getShape(sched)[1] - 2));
            return (try launch(sc, kernels.qmm_mv, &.{ x, w.stream_v, w.scale_v, sched }, cfg, 1))[0];
        }

        fn projectHotMm(sc: *Scope, kernels: Kernels, b: ds.Bank, count: usize, dt_ref: A, sched: A, mode: u8, rows: usize, n: usize, k: usize, q: [2]A) !A {
            const dt = mlx.mlx_array_dtype(dt_ref);
            const tg: usize = if (mode >= 1) 256 else 128;
            const gx = (n + 63) / 64 * tg;
            const gy: usize = @intCast(mlx.getShape(sched)[0]);
            const cfg = try configure(dt, gx, gy, tg);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, rows, n, dt);
            try arg(cfg, "K", k);
            try arg(cfg, "N", n);
            try arg(cfg, "PAIRED", mode);
            const nb = [_]u32{@intCast(count)};
            const nb_arr = try array(sc, &nb);
            return (try launch(sc, kernels.hot_mm, &.{ q[0], b.w, b.s, q[1], sched, nb_arr }, cfg, 1))[0];
        }

        fn hotBankMm(sc: *Scope, kernels: Kernels, h_gu: ds.Bank, h_dn: ds.Bank, count: usize, dt_ref: A, hot_q: [2]A, sched: A, mode: u8, wts: A, row_map: A) !A {
            const pairs = mlx.mlx_array_size(wts);
            const pad: usize = if (mode == 2) 255 else 127;
            const q = try wideGatherQ(sc, kernels, hot_q, row_map, pairs, pad);
            const gu = try projectHotMm(sc, kernels, h_gu, count, dt_ref, sched, mode, pairs, 2 * I, D, q);
            const aq = try wideHotSwiGluQuant(sc, kernels, gu, wts, pairs, pad);
            return projectHotMm(sc, kernels, h_dn, count, gu, sched, mode, pairs, D, I, aq);
        }

        fn coldBankMm(sc: *Scope, kernels: Kernels, gu_b: BankProj, dn_b: BankProj, sign_dn: A, dt_ref: A, tok_q: [2]A, sched: A, mode: u8, wts: A, row_map: A) !A {
            const pairs = mlx.mlx_array_size(wts);
            const pad: usize = if (mode == 3) 255 else 127;
            const q = try wideGatherQRow(sc, kernels, tok_q, row_map, pairs, pad);
            const gu = try projectBank(sc, kernels, gu_b, dt_ref, sched, true, mode, pairs, 2 * I, D, q);
            const aq = try wideQuantDn(sc, kernels, gu, wts, sign_dn, pairs, pad);
            return projectBank(sc, kernels, dn_b, gu, sched, true, mode, pairs, D, I, aq);
        }

        fn coldBankMv(sc: *Scope, kernels: Kernels, gu_b: BankProj, dn_b: BankProj, sign_dn: A, xr: A, sched: A, wts: A) !A {
            const pairs = mlx.mlx_array_size(wts);
            const gu = try projectBank(sc, kernels, gu_b, xr, sched, false, 0, pairs, 2 * I, D, null);
            const dt = mlx.mlx_array_dtype(xr);
            const cfg = try configure(dt, I / 256 * 32, pairs, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, pairs, I, dt);
            const act = (try launch(sc, kernels.act, &.{ gu, wts, sign_dn }, cfg, 1))[0];
            return projectBank(sc, kernels, dn_b, act, sched, false, 0, pairs, D, I, null);
        }

        fn nativePairs(sc: *Scope, m: *const Model, h: Hot, x: A, ids: A, wts: A, row_map: ?A) !A {
            const pairs = mlx.mlx_array_size(ids);
            const x3 = try sc.reshape(x, &.{ -1, 1, D });
            const act = if (row_map) |rm|
                (try ds.sortedGateUpPaired(sc, m, &h.gu, x3, rm, ids, wts)) orelse blk: {
                    const gu = try ds.sortedBank(sc, x3, rm, &h.gu, ids);
                    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{10}, &[_]c_int{1}, 1, .float32));
                    break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(gu, &.{ ci(pairs), 2 * I }), wts, lim }, &.{ ci(pairs), 1, I }, m.act, pairs * I, &.{.{ .name = "N", .v = I }});
                }
            else blk: {
                const gu = try ds.gatherMm(sc, x3, &h.gu, none, ids, false);
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{10}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(gu, &.{ ci(pairs), 2 * I }), wts, lim }, &.{ ci(pairs), 1, I }, m.act, pairs * I, &.{.{ .name = "N", .v = I }});
            };
            const dn = if (row_map != null) try ds.sortedBank(sc, act, null, &h.dn, ids) else try ds.gatherMm(sc, act, &h.dn, none, ids, false);
            return sc.reshape(dn, &.{ ci(pairs), D });
        }

        fn array(sc: *Scope, data: []const u32) !A {
            return sc.keep(mlx.mlx_array_new_data(data.ptr, &[_]c_int{ci(data.len)}, 1, .uint32));
        }

        fn packTilesTgsg(arena: std.mem.Allocator, sc: *Scope, tiles: []const Tile, comptime is_hot: bool) !struct { sched: A, mode: u8 } {
            var ge5_tiles: usize = 0;
            var ge3_tiles: usize = 0;
            var eq1_tiles: usize = 0;
            var i: usize = 0;
            while (i < tiles.len) {
                const e = tiles[i].expert;
                var j = i + 1;
                while (j < tiles.len and tiles[j].expert == e) : (j += 1) {}
                const run_len = j - i;
                if (run_len >= 5) ge5_tiles += run_len;
                if (run_len >= 3) ge3_tiles += run_len;
                if (run_len == 1) eq1_tiles += 1;
                i = j;
            }
            const mode: u8 = if (is_hot)
                (if (ge5_tiles * 2 >= tiles.len) 2 else if (ge3_tiles * 2 >= tiles.len) 1 else 0)
            else
                (if (ge5_tiles * 2 >= tiles.len) 3 else if (ge3_tiles * 2 >= tiles.len) 1 else if (eq1_tiles * 2 >= tiles.len) 2 else 0);
            const max_group: usize = if (is_hot)
                (if (mode == 2) 8 else if (mode == 1) 4 else 2)
            else
                (if (mode == 3) 8 else if (mode == 1) 4 else if (mode == 2) 1 else 2);
            const packed_tiles = try arena.alloc(Tile, tiles.len);
            var np_tiles: usize = 0;
            i = 0;
            while (i < tiles.len) {
                const t0 = tiles[i];
                var live: u32 = t0.live;
                var consumed: usize = 1;
                while (consumed < max_group and i + consumed < tiles.len) {
                    const tn = tiles[i + consumed];
                    if (tn.expert != t0.expert or tn.first != t0.first + live) break;
                    live += tn.live;
                    consumed += 1;
                }
                packed_tiles[np_tiles] = .{ .expert = t0.expert, .first = t0.first, .live = live };
                np_tiles += 1;
                i += consumed;
            }
            return .{
                .sched = try sc.keep(mlx.mlx_array_new_data(packed_tiles.ptr, &[_]c_int{ ci(np_tiles), 3 }, 2, .uint32)),
                .mode = mode,
            };
        }

        pub fn routed(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A) !A {
            return routedOpt(sc, m, b, x, idx, weights, null, null);
        }

        pub fn routedWithShared(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A, sh: A) !A {
            const xs = mlx.getShape(x);
            if (xs.len == 2 and xs[0] > ci(ds.region_rows) and (m.bg4 orelse return error.Bg4NotInitialized).config.int8_min != 0)
                return routedOpt(sc, m, b, x, idx, weights, sh, null);
            return ds.addShared(sc, m, try routedOpt(sc, m, b, x, idx, weights, null, null), sh);
        }

        const WideHc = struct { x1: A, sp: *const ds.Split, hc: usize };

        /// Wide prefill fused 3-bank MoE + shared + vec4 HC expand (returns [rows, HC, D] in m.act).
        pub fn routedWideWithSharedHc(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.bg4 orelse return null;
            if (kernels.config.int8_min == 0 or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] <= ci(ds.region_rows) or xs[0] > 8192 or xs[1] != D) return null;
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != xs[0] or x1s[1] <= 0 or x1s[1] > 8 or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            return try routedOpt(sc, m, b, x, idx, weights, sh, .{ .x1 = x1, .sp = sp, .hc = @intCast(x1s[1]) });
        }

        /// Layer 0 wide prefill: native 384 MXFP4 experts through hot_qmm_i8 (256x64) + fused vec4 HC expand.
        pub fn routedNativeHotWideHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, weights: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            const kernels = m.bg4 orelse return null;
            if (kernels.config.int8_min == 0 or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const gu = ly.experts.gu orelse return null;
            const dn = ly.experts.down;
            if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32 or gu.s.ctx == null) return null;
            if (dn.qp.mode != .mxfp4 or dn.qp.bits != 4 or dn.qp.group_size != 32 or dn.s.ctx == null) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] <= ci(ds.region_rows) or xs[0] > 8192 or xs[1] != D) return null;
            const rows: usize = @intCast(xs[0]);
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] != xs[0] or x1s[1] <= 0 or x1s[1] > 8 or x1s[2] != D or mlx.mlx_array_dtype(x1) != .bfloat16) return null;
            if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            const hc: usize = @intCast(x1s[1]);
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs) return null;

            var arena = std.heap.ArenaAllocator.init(sc.a);
            defer arena.deinit();
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(if (mlx.mlx_array_dtype(weights) == .float32) weights else try sc.astype(weights, .float32), &.{ci(pairs)});
            var c = mlx.mlx_array_new();
            const host = try sc.res(mlx.mlx_contiguous(&c, flat, false, sc.s), &c);
            {
                const ev_id = [_]A{host};
                const vid = mlx.mlx_vector_array_new_data(&ev_id, 1);
                defer _ = mlx.mlx_vector_array_free(vid);
                try mlx.check(mlx.mlx_async_eval(vid));
            }
            const pre_hot_q = try wideHotQuantTok(sc, kernels, x, rows);
            {
                const ev_ov = [_]A{ sh, pre_hot_q[0], pre_hot_q[1] };
                const vov = mlx.mlx_vector_array_new_data(&ev_ov, ev_ov.len);
                defer _ = mlx.mlx_vector_array_free(vov);
                try mlx.check(mlx.mlx_async_eval(vov));
            }
            try mlx.check(mlx.mlx_array_eval(host));
            const ids = mlx.mlx_array_data_uint32(host) orelse return error.Bg4BadExpert;
            const p = try Plan.buildNative(arena.allocator(), ids[0..pairs]);
            const order = try array(sc, p.order);
            const src = try array(sc, p.src);
            const ws = try sc.take(wts, order, 0);
            const ts = try packTilesTgsg(arena.allocator(), sc, p.tiles, true);
            const p0 = try hotBankMm(sc, kernels, gu, dn, E, x, pre_hot_q, ts.sched, ts.mode, ws, src);
            const dt = mlx.mlx_array_dtype(p0);
            const inv = try array(sc, p.inverse);
            const sh_in = if (mlx.mlx_array_dtype(sh) == dt) sh else try sc.astype(sh, dt);
            const rcfg = try configure(dt, D / 4, rows, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rcfg);
            try arg(rcfg, "HC", hc);
            try output3(rcfg, rows, hc, D, dt);
            return (try launch(sc, kernels.wide_red1_hc, &.{ p0, inv, sh_in, x1, sp.post, sp.comb }, rcfg, 1))[0];
        }

        /// Fast NAX BF16 HC attention pre-mix + single-pass RMS & collapse norm (replaces 5-pass scalar hc_mix_norm).
        pub fn hcMixNormNax(sc: *Scope, m: *const Model, x: A, cpre: A, hc: *const ds.Hc, norm_w: A, eps: A) !?ds.Normed {
            const kernels = m.bg4 orelse return null;
            if (m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 3 or xs[0] < 1024 or xs[1] != 4 or xs[2] != D or mlx.mlx_array_dtype(x) != .bfloat16) return null;
            const fs = mlx.getShape(hc.fn_w);
            if (fs.len != 2 or fs[0] != 24 or fs[1] != 4 * D) return null;
            const L: usize = @intCast(xs[0]);
            const x2 = try sc.reshape(x, &.{ ci(L), 4 * D });
            const fn_bf = try sc.astype(hc.fn_w, .bfloat16);
            const dots = try sc.matmul(x2, try sc.transpose(fn_bf, &.{ 1, 0 }));
            const cfg = try configure(.bfloat16, 512, L, 512);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, L, 24, .float32);
            try output(cfg, L, D, .bfloat16);
            const outs = try launch(sc, kernels.hc_ss_norm, &.{ x, dots, hc.scale, hc.base, eps, cpre, norm_w }, cfg, 2);
            const sp = try ds.hcSplitWide(sc, m, outs[0], eps);
            return .{ .sp = sp, .h = outs[1] };
        }

        /// Fast fused HC expand + collapse norm + NAX BF16 post-attention mix (1 read of x, 0 re-read of x1 for RMS).
        pub fn hcExpandPreNormNax(sc: *Scope, m: *const Model, x: A, y: A, sp_in: *const ds.Split, cpre: A, hc: *const ds.Hc, norm_w: A) !?ds.Staged {
            const kernels = m.bg4 orelse return null;
            if (m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 3 or xs[0] < 1024 or xs[1] != 4 or xs[2] != D or mlx.mlx_array_dtype(x) != .bfloat16) return null;
            const fs = mlx.getShape(hc.fn_w);
            if (fs.len != 2 or fs[0] != 24 or fs[1] != 4 * D) return null;
            const L: usize = @intCast(xs[0]);
            const eps = try ds.hcEps(sc, m);
            const yt = if (mlx.mlx_array_dtype(y) == .bfloat16) y else try sc.astype(y, .bfloat16);
            const cfg = try configure(.bfloat16, 512, L, 512);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output(cfg, L, D, .bfloat16);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(L)}, 1, .float32));
            try output3(cfg, L, 4, D, .bfloat16);
            const exp = try launch(sc, kernels.hc_exp_norm_ss, &.{ yt, x, sp_in.post, sp_in.comb, cpre, norm_w, eps }, cfg, 3);
            const x1 = exp[2];
            const x1_2d = try sc.reshape(x1, &.{ ci(L), 4 * D });
            const fn_bf = try sc.astype(hc.fn_w, .bfloat16);
            const dots = try sc.matmul(x1_2d, try sc.transpose(fn_bf, &.{ 1, 0 }));
            const scfg = try configure(.bfloat16, 32, L, 32);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(scfg);
            try output(scfg, L, 24, .float32);
            const z = (try launch(sc, kernels.hc_mix_scale, &.{ dots, exp[1], hc.scale, hc.base }, scfg, 1))[0];
            const sp_out = try ds.hcSplitWide(sc, m, z, eps);
            return .{ .x1 = x1, .sp = sp_out, .h = exp[0], .in_region = false };
        }

        fn routedOpt(sc: *Scope, m: *const Model, b: *const Layer, x: A, idx: A, weights: A, sh: ?A, hc_opt: ?WideHc) !A {
            const kernels = m.bg4 orelse return error.Bg4NotInitialized;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] <= 0 or xs[0] > 8192 or xs[1] != D) return error.Bg4BadShape;
            const rows: usize = @intCast(xs[0]);
            const pairs = rows * TOP;
            if (!std.mem.eql(c_int, mlx.getShape(idx), &.{ ci(rows), TOP }) or mlx.mlx_array_size(weights) != pairs or
                mlx.mlx_array_dtype(x) != m.act) return error.Bg4BadShape;
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(pairs)});
            const wts = try sc.reshape(if (mlx.mlx_array_dtype(weights) == .float32) weights else try sc.astype(weights, .float32), &.{ci(pairs)});
            if (rows > ds.region_rows or (b.hot != null and m.act != .bfloat16)) return wide(sc, m, kernels, b, x, flat, wts, rows, sh, hc_opt);
            const dcut = decodeCut(kernels.config);
            if (dcut != 0 and rows >= dcut)
                return decode(sc, kernels, b, x, flat, wts, rows, true);
            return decode(sc, kernels, b, x, flat, wts, rows, false);
        }

        /// RHT-256 + per-row INT8 + execution_simdgroups<8> 128x128 dynK NAX GEMM (172-231 TOP/s, 38-40.6 dB SQNR).
        /// Runs in a nested Scope so transient int8 weights drop immediately.
        pub fn linearMxfp8(sc: *Scope, m: *const Model, lin: *const ds.Lin, x: A) !?A {
            const kernels = m.bg4 orelse return null;
            if (kernels.config.int8_min == 0 or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (lin.ext != null or lin.s.ctx == null or lin.qp.mode != .mxfp8 or lin.qp.bits != 8 or lin.qp.group_size != 32) return null;
            if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(lin.w) != .uint32 or mlx.mlx_array_dtype(lin.s) != .uint8) return null;
            const xs = mlx.getShape(x);
            const ws = mlx.getShape(lin.w);
            const ss = mlx.getShape(lin.s);
            if (xs.len != 2 or ws.len != 2 or ss.len != 2) return null;
            if (xs[0] < 1024 or xs[1] <= 0 or ws[0] <= 0) return null;
            const rows: usize = @intCast(xs[0]);
            const k: usize = @intCast(xs[1]);
            const n: usize = @intCast(ws[0]);
            if (k % 256 != 0 or k > 8192 or n % 64 != 0) return null;
            if (ws[1] != ci(k / 4) or ss[0] != ci(n) or ss[1] != ci(k / 32)) return null;

            const m_pad = ((rows + 127) / 128) * 128;
            const n_pad = ((n + 127) / 128) * 128;
            var lsc = Scope.init(sc.a, sc.s);
            defer lsc.deinit();
            const qx_cfg = try configure(.bfloat16, 256, m_pad, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(qx_cfg);
            try output(qx_cfg, m_pad, k, .int8);
            try output1(qx_cfg, m_pad, .float32);
            const qx = try launch(&lsc, kernels.dense_qx, &.{x}, qx_cfg, 2);

            const pw_cfg = try configure(.bfloat16, 256, n_pad, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(pw_cfg);
            try output(pw_cfg, n_pad, k, .int8);
            try output1(pw_cfg, n_pad, .float32);
            const qw = try launch(&lsc, kernels.mxfp8_pack, &.{ lin.w, lin.s }, pw_cfg, 2);

            const meta_v = [_]u32{ @intCast(rows), @intCast(n) };
            const meta = try array(&lsc, &meta_v);
            const mm_cfg = try configure(.bfloat16, (n_pad / 128) * 256, m_pad / 128, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(mm_cfg);
            try output(mm_cfg, rows, n, .bfloat16);
            const y = (try launch(&lsc, kernels.dense_mm, &.{ qx[0], qw[0], qx[1], qw[1], meta }, mm_cfg, 1))[0];
            return try sc.keep(lsc.out(y));
        }

        /// Pack grouped MXFP8 wo_a [G, N, K/4] once per layer into RHT-256 per-row INT8 [G*N, K] + [G*N] f32.
        pub fn packWoaMxfp8(sc: *Scope, m: *const Model, wo_a: *const ds.Lin) !?[2]A {
            const kernels = m.bg4 orelse return null;
            if (kernels.config.int8_min == 0 or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (wo_a.ext != null or wo_a.s.ctx == null or wo_a.qp.mode != .mxfp8 or wo_a.qp.bits != 8 or wo_a.qp.group_size != 32) return null;
            if (mlx.mlx_array_dtype(wo_a.w) != .uint32 or mlx.mlx_array_dtype(wo_a.s) != .uint8) return null;
            const ws = mlx.getShape(wo_a.w);
            const ss = mlx.getShape(wo_a.s);
            if (ws.len != 3 or ss.len != 3) return null;
            const g: usize = @intCast(ws[0]);
            const n: usize = @intCast(ws[1]);
            const k: usize = @intCast(ws[2] * 4);
            if (g == 0 or n % 128 != 0 or k % 256 != 0 or k > 4096) return null;
            if (ss[0] != ws[0] or ss[1] != ws[1] or ss[2] != ci(k / 32)) return null;
            const gn = g * n;
            const w2 = try sc.reshape(wo_a.w, &.{ ci(gn), ci(k / 4) });
            const s2 = try sc.reshape(wo_a.s, &.{ ci(gn), ci(k / 32) });
            const pw_cfg = try configure(.bfloat16, 256, gn, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(pw_cfg);
            try output(pw_cfg, gn, k, .int8);
            try output1(pw_cfg, gn, .float32);
            return try launch(sc, kernels.mxfp8_pack, &.{ w2, s2 }, pw_cfg, 2);
        }

        /// Grouped wo_a RHT-256 INT8 sg8 128x128 dynK GEMM with fused [G,M,N]->[M,G*N] store (zero transpose!).
        pub fn woaGroupedI8(sc: *Scope, m: *const Model, ob: A, packed_woa: [2]A) !?A {
            const kernels = m.bg4 orelse return null;
            if (kernels.config.int8_min == 0 or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(ob) != .bfloat16) return null;
            const xs = mlx.getShape(ob);
            const ws = mlx.getShape(packed_woa[0]);
            if (xs.len != 3 or ws.len != 2 or xs[1] < 1024) return null;
            const g: usize = @intCast(xs[0]);
            const rows: usize = @intCast(xs[1]);
            const k: usize = @intCast(xs[2]);
            const gn: usize = @intCast(ws[0]);
            if (g == 0 or gn % g != 0 or ws[1] != ci(k) or k % 256 != 0 or k > 4096) return null;
            const n = gn / g;
            if (n % 128 != 0) return null;
            const m_pad = ((rows + 127) / 128) * 128;

            var lsc = Scope.init(sc.a, sc.s);
            defer lsc.deinit();
            const m_qx = try array(&lsc, &[_]u32{@intCast(m_pad)});
            const qx_cfg = try configure3(.bfloat16, 256, m_pad, g, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(qx_cfg);
            try output3(qx_cfg, g, m_pad, k, .int8);
            try output(qx_cfg, g, m_pad, .float32);
            const qx = try launch(&lsc, kernels.woa_qx, &.{ ob, m_qx }, qx_cfg, 2);

            const m_mm = try array(&lsc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(g) });
            const mm_cfg = try configure3(.bfloat16, (n / 128) * 256, m_pad / 128, g, 256);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(mm_cfg);
            try output(mm_cfg, rows, gn, .bfloat16);
            const y = (try launch(&lsc, kernels.woa_mm, &.{ qx[0], packed_woa[0], qx[1], packed_woa[1], m_mm }, mm_cfg, 1))[0];
            return try sc.keep(lsc.out(y));
        }

        /// Fused BF16->FP32 online-softmax FlashAttention for DSpark stages (replaces 12 FP32 MLX ops/stage).
        pub fn dsparkAttn(sc: *Scope, m: *const Model, q_roped: A, main_keys: A, kv_roped: A, sink: A) !?A {
            const kernels = m.bg4 orelse return null;
            if (m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(q_roped) != .bfloat16 or mlx.mlx_array_dtype(main_keys) != .bfloat16 or mlx.mlx_array_dtype(kv_roped) != .bfloat16) return null;
            const qs = mlx.getShape(q_roped);
            const ms = mlx.getShape(main_keys);
            const ks = mlx.getShape(kv_roped);
            if (qs.len != 3 or ms.len != 2 or ks.len != 2) return null;
            if (qs[1] != 64 or qs[2] != 512 or ms[1] != 512 or ks[1] != 512 or ks[0] != qs[0]) return null;
            const b: usize = @intCast(qs[0]);
            const cfg = try configure3(.bfloat16, 128, 64, b, 128);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try output3(cfg, b, 64, 512, .bfloat16);
            return (try launch(sc, kernels.dspark_attn, &.{ q_roped, main_keys, kv_roped, sink }, cfg, 1))[0];
        }

        fn wide(sc: *Scope, m: *const Model, kernels: Kernels, b: *const Layer, x: A, flat: A, wts: A, rows: usize, sh: ?A, hc_opt: ?WideHc) !A {
            var arena = std.heap.ArenaAllocator.init(sc.a);
            defer arena.deinit();
            const use_mm = kernels.config.int8_min != 0;
            var c = mlx.mlx_array_new();
            const host = try sc.res(mlx.mlx_contiguous(&c, flat, false, sc.s), &c);
            // Split commitEarly: router IDs first so CPU wakes immediately; shared + token quant overlap Plan.build!
            {
                const ev_id = [_]A{host};
                const vid = mlx.mlx_vector_array_new_data(&ev_id, 1);
                defer _ = mlx.mlx_vector_array_free(vid);
                try mlx.check(mlx.mlx_async_eval(vid));
            }
            const pre_tok_q = if (use_mm) try wideQuantTok(sc, kernels, x, b.sign_gu, rows) else [2]A{ none, none };
            const pre_hot_q = if (use_mm and b.hot != null and m.act == .bfloat16) try wideHotQuantTok(sc, kernels, x, rows) else [2]A{ none, none };
            {
                var ev_ov: [5]A = undefined;
                var n_ov: usize = 0;
                if (sh) |s_arr| {
                    ev_ov[n_ov] = s_arr;
                    n_ov += 1;
                }
                if (use_mm) {
                    ev_ov[n_ov] = pre_tok_q[0];
                    ev_ov[n_ov + 1] = pre_tok_q[1];
                    n_ov += 2;
                    if (b.hot != null and m.act == .bfloat16) {
                        ev_ov[n_ov] = pre_hot_q[0];
                        ev_ov[n_ov + 1] = pre_hot_q[1];
                        n_ov += 2;
                    }
                }
                if (n_ov > 0) {
                    const vov = mlx.mlx_vector_array_new_data(&ev_ov, n_ov);
                    defer _ = mlx.mlx_vector_array_free(vov);
                    try mlx.check(mlx.mlx_async_eval(vov));
                }
            }
            try mlx.check(mlx.mlx_array_eval(host));
            const ids = mlx.mlx_array_data_uint32(host) orelse return error.Bg4BadExpert;
            const map = mlx.mlx_array_data_int32(b.map) orelse return error.Bg4BadMap;
            // On NAX, route all hot + cold hits (>=1) directly through fast int8 NAX TGSG (3 parts: Hot / HI / LO -> zero concat).
            const p = try Plan.build(arena.allocator(), map[0..E], b.n_hi, ids[0 .. rows * TOP], if (use_mm) 1 else 0);
            const order = try array(sc, p.order);
            const src = try array(sc, p.src);
            const ws = try sc.take(wts, order, 0);
            if (use_mm) {
                const e0 = p.ends[0];
                const e1 = p.ends[2];
                const e2 = p.ends[4];
                var p0: ?A = null;
                var p1: ?A = null;
                var p2: ?A = null;
                if (e0 > 0) {
                    const rm = try sc.slice(src, 0, 0, e0);
                    const sw = try sc.slice(ws, 0, 0, e0);
                    const h = b.hot orelse return error.Bg4BadMap;
                    if (m.act == .bfloat16) {
                        const ts = try packTilesTgsg(arena.allocator(), sc, p.tiles_hot, true);
                        p0 = try hotBankMm(sc, kernels, h.gu_v, h.dn_v, h.count, x, pre_hot_q, ts.sched, ts.mode, sw, rm);
                    } else {
                        const slot = try array(sc, p.slots[0..e0]);
                        p0 = try nativePairs(sc, m, h, x, slot, sw, rm);
                    }
                }
                if (e1 > e0) {
                    const rm = try sc.slice(src, 0, e0, e1);
                    const sw = try sc.slice(ws, 0, e0, e1);
                    const ts = try packTilesTgsg(arena.allocator(), sc, p.tiles_hi, false);
                    p1 = try coldBankMm(sc, kernels, b.gu.hi, b.dn.hi, b.sign_dn, x, pre_tok_q, ts.sched, ts.mode, sw, rm);
                }
                if (e2 > e1) {
                    const rm = try sc.slice(src, 0, e1, e2);
                    const sw = try sc.slice(ws, 0, e1, e2);
                    const ts = try packTilesTgsg(arena.allocator(), sc, p.tiles_lo, false);
                    p2 = try coldBankMm(sc, kernels, b.gu.lo, b.dn.lo, b.sign_dn, x, pre_tok_q, ts.sched, ts.mode, sw, rm);
                }
                const any_p = p0 orelse p1 orelse p2 orelse return error.Bg4BadShape;
                const dt = mlx.mlx_array_dtype(any_p);
                const inv = try array(sc, p.inverse);
                const sh_in = if (sh) |s_arr| (if (mlx.mlx_array_dtype(s_arr) == dt) s_arr else try sc.astype(s_arr, dt)) else any_p;
                const bounds_data = [_]u32{ @intCast(e0), @intCast(e1) };
                const bounds = try array(sc, &bounds_data);
                if (hc_opt) |hco| {
                    const rcfg = try configure(dt, D / 4, rows, 128);
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(rcfg);
                    try arg(rcfg, "HC", hco.hc);
                    try output3(rcfg, rows, hco.hc, D, dt);
                    return (try launch(sc, kernels.wide_red3_hc, &.{ p0 orelse any_p, p1 orelse any_p, p2 orelse any_p, inv, sh_in, bounds, hco.x1, hco.sp.post, hco.sp.comb }, rcfg, 1))[0];
                }
                const rcfg = try configure(dt, D, rows, 128);
                defer _ = mlx.mlx_fast_metal_kernel_config_free(rcfg);
                try arg(rcfg, "HAS_SH", @intFromBool(sh != null));
                try output(rcfg, rows, D, if (sh != null) dt else .float32);
                return (try launch(sc, kernels.wide_red3, &.{ p0 orelse any_p, p1 orelse any_p, p2 orelse any_p, inv, sh_in, bounds }, rcfg, 1))[0];
            }
            const need_xr = (p.ends[0] < p.ends[1]) or (p.ends[2] < p.ends[3]);
            const xr = if (need_xr) try rotate(sc, kernels, b, x) else none;
            var parts: [5]A = undefined;
            var np: usize = 0;
            var lo: usize = 0;
            for (p.ends, 0..) |hi, part| {
                if (hi == lo) continue;
                const row_map = try sc.slice(src, 0, lo, hi);
                const sw = try sc.slice(ws, 0, lo, hi);
                if (part == 0) {
                    const slot = try array(sc, p.slots[lo..hi]);
                    parts[np] = try nativePairs(sc, m, b.hot orelse return error.Bg4BadMap, x, slot, sw, row_map);
                } else {
                    const is_hi = (part == 1 or part == 2);
                    const gu_b = if (is_hi) b.gu.hi else b.gu.lo;
                    const dn_b = if (is_hi) b.dn.hi else b.dn.lo;
                    const groups = try Groups.sorted(arena.allocator(), p.slots[lo..hi]);
                    const cols = groups.width + 2;
                    const sched = try sc.keep(mlx.mlx_array_new_data(groups.data.ptr, &[_]c_int{ ci(groups.data.len / cols), ci(cols) }, 2, .uint32));
                    const input = try sc.take(xr, row_map, 0);
                    parts[np] = try coldBankMv(sc, kernels, gu_b, dn_b, b.sign_dn, input, sched, sw);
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

        fn makePatternBank(a: std.mem.Allocator, sc: *Scope, rate: u8, count: usize, n: usize, k: usize, seed: u32) !struct { bank: BankProj, words: []u32, scales: []f32 } {
            const rw = rowWords(k, rate);
            const words = try a.alloc(u32, count * n * rw);
            errdefer a.free(words);
            const scales = try a.alloc(f32, count * n);
            errdefer a.free(scales);
            for (0..count) |slot| {
                const s_base = seed ^ (@as(u32, @intCast(slot + 1)) *% 0x9E3779B9);
                const sc_val: f32 = @as(f32, @floatFromInt(slot + 1)) / 256.0;
                for (0..n) |r| {
                    scales[slot * n + r] = sc_val;
                    const r_mix = s_base ^ (@as(u32, @intCast(r & 7)) *% 0x85EBCA6B);
                    const base = (slot * n + r) * rw;
                    for (0..rw) |w| {
                        words[base + w] = r_mix ^ (@as(u32, @intCast(w)) *% 0x27D4EB2D);
                    }
                }
            }
            const stream = try sc.keep(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ ci(count), ci(n), ci(rw) }, 3, .uint32));
            const scale_f32 = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &[_]c_int{ ci(count), ci(n) }, 2, .float32));
            const scale = try sc.astype(scale_f32, .float16);
            var stream_v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&stream_v, stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(n), ci(rw) }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s));
            var scale_v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&scale_v, scale, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, ci(n) }, 2, &[_]c_int{ 1, 1 }, 2, sc.s));
            return .{
                .bank = .{
                    .stream = stream,
                    .scale = scale,
                    .stream_v = try sc.keep(stream_v),
                    .scale_v = try sc.keep(scale_v),
                    .count = count,
                    .rate = rate,
                },
                .words = words,
                .scales = scales,
            };
        }

        fn constantHot(sc: *Scope, count: usize, n: usize, k: usize) !ds.Bank {
            const w = try sc.mul(try sc.ones(&.{ ci(count), ci(n), ci(k / 8) }, .uint32), try sc.u(0x22222222));
            const s = try sc.astype(try sc.mul(try sc.ones(&.{ ci(count), ci(n), ci(k / 32) }, .uint32), try sc.u(115)), .uint8);
            return .{ .w = w, .s = s, .qp = .{ .mode = .mxfp4, .bits = 4, .group_size = 32 } };
        }

        fn oneExpertHot(sc: *Scope, h: ds.Bank) !ds.Bank {
            const ws = mlx.getShape(h.w);
            const ss = mlx.getShape(h.s);
            var wv = mlx.mlx_array_new();
            var sv = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&wv, h.w, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ws[1], ws[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s));
            try mlx.check(mlx.mlx_slice(&sv, h.s, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ss[1], ss[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s));
            return .{ .w = try sc.keep(wv), .s = try sc.keep(sv), .qp = h.qp };
        }

        fn fwhtInplace(buf: []f32, block: usize) void {
            const inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block)));
            var b: usize = 0;
            while (b < buf.len) : (b += block) {
                var h: usize = 1;
                while (h < block) : (h <<= 1) {
                    var i: usize = 0;
                    while (i < block) : (i += h * 2) {
                        for (0..h) |j| {
                            const x0 = buf[b + i + j];
                            const x1 = buf[b + i + j + h];
                            buf[b + i + j] = x0 + x1;
                            buf[b + i + j + h] = x0 - x1;
                        }
                    }
                }
                for (0..block) |j| buf[b + j] *= inv;
            }
        }

        fn evalColdExpertRef(a: std.mem.Allocator, x_rot: []const f32, gu_words: []const u32, gu_scales: []const f32, rgu: u8,
                             dn_words: []const u32, dn_scales: []const f32, rdn: u8, slot: usize, out: *[D]f32) !void {
            const gu_sw = coarseWords(D, rgu);
            const gu_rw = rowWords(D, rgu);
            const dn_sw = coarseWords(I, rdn);
            const dn_rw = rowWords(I, rdn);
            const gu_u = rateUnit(rgu);
            const dn_u = rateUnit(rdn);
            const act = try a.alloc(f32, I);
            defer a.free(act);
            for (0..I) |i| {
                const row_g = gu_words[(slot * (2 * I) + i) * gu_rw ..][0..gu_rw];
                const row_u = gu_words[(slot * (2 * I) + I + i) * gu_rw ..][0..gu_rw];
                var dg: f32 = 0;
                var du: f32 = 0;
                for (0..D / 4) |g| {
                    const qg = decodeI8At(row_g, gu_sw, g, rgu);
                    const qu = decodeI8At(row_u, gu_sw, g, rgu);
                    for (0..4) |l| {
                        const xv = x_rot[g * 4 + l];
                        dg += @as(f32, @floatFromInt(qg[l])) * xv;
                        du += @as(f32, @floatFromInt(qu[l])) * xv;
                    }
                }
                const g_val = @min(dg * gu_scales[slot * (2 * I) + i] * gu_u, 10.0);
                const u_val = std.math.clamp(du * gu_scales[slot * (2 * I) + I + i] * gu_u, -10.0, 10.0);
                act[i] = (g_val / (1.0 + @exp(-g_val))) * u_val;
            }
            fwhtInplace(act, 256);
            for (0..D) |n| {
                const row_d = dn_words[(slot * D + n) * dn_rw ..][0..dn_rw];
                var dd: f32 = 0;
                for (0..I / 4) |g| {
                    const qd = decodeI8At(row_d, dn_sw, g, rdn);
                    for (0..4) |l| dd += @as(f32, @floatFromInt(qd[l])) * act[g * 4 + l];
                }
                out[n] = dd * dn_scales[slot * D + n] * dn_u;
            }
        }

        pub fn testDevice(s: mlx.mlx_stream, use_nax: bool) !void {
            const a = std.testing.allocator;
            const m = try a.create(Model);
            defer a.destroy(m);
            m.act = .float32;
            m.moe_act_kernel = try ds.buildKernel("dsv41_moe_act", &.{ "y", "wts", "lim" }, &.{"out"}, ds.MOE_ACT_SOURCE, "");
            defer _ = mlx.mlx_fast_metal_kernel_free(m.moe_act_kernel);
            m.bg4 = try Kernels.init(.{ .version = 1, .int8_min = 4 }, use_nax);
            defer m.bg4.?.deinit();

            // Nonzero varied input vector so every lane and every fine/coarse word is exercised.
            var x_vec: [D]f32 = undefined;
            var x_rot: [D]f32 = undefined;
            for (0..D) |k| x_vec[k] = 0.5 + 0.05 * @as(f32, @floatFromInt(k % 17));
            @memcpy(&x_rot, &x_vec);
            fwhtInplace(&x_rot, 1024);

            // 1. All 5 rates with 2-slot nonzero banks (both slot 0 and last slot 1), rows=1..65 + OOB/pruned + empty tiers.
            var map_2tier: [E]i32 = @splat(PRUNED);
            map_2tier[0] = 0; // hi slot 0
            map_2tier[1] = 1; // hi slot 1 (last hi slot)
            map_2tier[2] = 2; // lo slot 0
            map_2tier[3] = 3; // lo slot 1 (last lo slot)

            const pairs_cfg = [_][4]u8{
                .{ 25, 35, 20, 30 },
                .{ 15, 20, 30, 35 },
                .{ 35, 35, 15, 15 },
            };
            for (pairs_cfg, 0..) |rc, ci_cfg| {
                var sc = Scope.init(a, s);
                defer sc.deinit();
                const gu_hi = try makePatternBank(a, &sc, rc[0], 2, 2 * I, D, 0x11110001 + @as(u32, @intCast(ci_cfg)));
                defer { a.free(gu_hi.words); a.free(gu_hi.scales); }
                const dn_hi = try makePatternBank(a, &sc, rc[1], 2, D, I, 0x22220001 + @as(u32, @intCast(ci_cfg)));
                defer { a.free(dn_hi.words); a.free(dn_hi.scales); }
                const gu_lo = try makePatternBank(a, &sc, rc[2], 2, 2 * I, D, 0x33330001 + @as(u32, @intCast(ci_cfg)));
                defer { a.free(gu_lo.words); a.free(gu_lo.scales); }
                const dn_lo = try makePatternBank(a, &sc, rc[3], 2, D, I, 0x44440001 + @as(u32, @intCast(ci_cfg)));
                defer { a.free(dn_lo.words); a.free(dn_lo.scales); }

                const ly: Layer = .{
                    .gu = .{ .hi = gu_hi.bank, .lo = gu_lo.bank },
                    .dn = .{ .hi = dn_hi.bank, .lo = dn_lo.bank },
                    .n_hi = 2,
                    .n_lo = 2,
                    .dims = try array(&sc, &.{ 2, 2, 0 }),
                    .sign_gu = try sc.ones(&.{D}, .float32),
                    .sign_dn = try sc.ones(&.{I}, .float32),
                    .map = try sc.ints(&map_2tier, &.{E}),
                    .hot = null,
                };
                try mlx.check(mlx.mlx_array_eval(ly.map));

                var ref_hi0: [D]f32 = undefined;
                var ref_hi1: [D]f32 = undefined;
                var ref_lo0: [D]f32 = undefined;
                var ref_lo1: [D]f32 = undefined;
                try evalColdExpertRef(a, &x_rot, gu_hi.words, gu_hi.scales, rc[0], dn_hi.words, dn_hi.scales, rc[1], 0, &ref_hi0);
                try evalColdExpertRef(a, &x_rot, gu_hi.words, gu_hi.scales, rc[0], dn_hi.words, dn_hi.scales, rc[1], 1, &ref_hi1);
                try evalColdExpertRef(a, &x_rot, gu_lo.words, gu_lo.scales, rc[2], dn_lo.words, dn_lo.scales, rc[3], 0, &ref_lo0);
                try evalColdExpertRef(a, &x_rot, gu_lo.words, gu_lo.scales, rc[2], dn_lo.words, dn_lo.scales, rc[3], 1, &ref_lo1);

                const tol: f32 = if (use_nax) 0.08 else 0.01;
                for ([_]usize{ 1, 2, 4, 8, 33, 65 }) |rows| {
                    const x_buf = try a.alloc(f32, rows * D);
                    defer a.free(x_buf);
                    for (0..rows) |r| @memcpy(x_buf[r * D ..][0..D], &x_vec);
                    const x = try sc.keep(mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ ci(rows), D }, 2, .float32));
                    var picks: [65 * TOP]u32 = undefined;
                    for (0..rows) |r| {
                        // Mix slot 0 + last slot 1 of both hi and lo, including >=33 hits on last slot when rows=33!
                        picks[r * TOP + 0] = 0; // hi slot 0
                        picks[r * TOP + 1] = 1; // hi slot 1 (last hi slot, 33 hits at rows=33!)
                        picks[r * TOP + 2] = 1; // hi slot 1
                        picks[r * TOP + 3] = 2; // lo slot 0
                        picks[r * TOP + 4] = 3; // lo slot 1 (last lo slot, 33 hits at rows=33!)
                        picks[r * TOP + 5] = 3; // lo slot 1
                    }
                    const idx = try sc.reshape(try array(&sc, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                    const wts = try sc.ones(&.{ ci(rows), TOP }, .float32);
                    const y = try routed(&sc, m, &ly, x, idx, wts);
                    try mlx.check(mlx.mlx_array_eval(y));
                    const got = mlx.mlx_array_data_float32(y) orelse return error.NoData;
                    for (0..rows) |r| {
                        for (0..D) |n| {
                            const want = ref_hi0[n] + 2.0 * ref_hi1[n] + ref_lo0[n] + 2.0 * ref_lo1[n];
                            try std.testing.expectApproxEqAbs(want, got[r * D + n], tol);
                        }
                    }
                }

                // Only run extra edge tests once (production rate pair 25/35 + 20/30)
                if (ci_cfg == 0) {
                    // Bad/OOB expert IDs (384, 999) + PRUNED slot (4) in decode zero cleanly without corrupting valid picks
                    var x4: [4 * D]f32 = undefined;
                    for (0..4) |r| @memcpy(x4[r * D ..][0..D], &x_vec);
                    const x = try sc.keep(mlx.mlx_array_new_data(&x4, &[_]c_int{ 4, D }, 2, .float32));
                    var bad_picks: [4 * TOP]u32 = undefined;
                    for (0..4) |r| {
                        bad_picks[r * TOP + 0] = 0;   // valid hi slot 0
                        bad_picks[r * TOP + 1] = 3;   // valid lo slot 1
                        bad_picks[r * TOP + 2] = 4;   // PRUNED in map
                        bad_picks[r * TOP + 3] = 384; // OOB
                        bad_picks[r * TOP + 4] = 999; // OOB
                        bad_picks[r * TOP + 5] = 10;  // PRUNED in map
                    }
                    const idx_b = try sc.reshape(try array(&sc, &bad_picks), &.{ 4, TOP });
                    const wts_b = try sc.ones(&.{ 4, TOP }, .float32);
                    const y_b = try routed(&sc, m, &ly, x, idx_b, wts_b);
                    try mlx.check(mlx.mlx_array_eval(y_b));
                    const got_b = mlx.mlx_array_data_float32(y_b) orelse return error.NoData;
                    for (0..4) |r| for (0..D) |n| try std.testing.expectApproxEqAbs(ref_hi0[n] + ref_lo1[n], got_b[r * D + n], tol);

                    // Empty-tier tests: n_hi == 0 (lo-only) and n_lo == 0 (hi-only) on rows=1, 4, 65
                    var map_lo_only: [E]i32 = @splat(PRUNED);
                    map_lo_only[0] = 0;
                    map_lo_only[1] = 1;
                    var gu_empty_hi = gu_lo.bank;
                    gu_empty_hi.count = 0;
                    var dn_empty_hi = dn_lo.bank;
                    dn_empty_hi.count = 0;
                    const ly_lo_only: Layer = .{
                        .gu = .{ .hi = gu_empty_hi, .lo = gu_lo.bank },
                        .dn = .{ .hi = dn_empty_hi, .lo = dn_lo.bank },
                        .n_hi = 0,
                        .n_lo = 2,
                        .dims = try array(&sc, &.{ 0, 2, 0 }),
                        .sign_gu = ly.sign_gu,
                        .sign_dn = ly.sign_dn,
                        .map = try sc.ints(&map_lo_only, &.{E}),
                        .hot = null,
                    };
                    try mlx.check(mlx.mlx_array_eval(ly_lo_only.map));
                    var gu_empty_lo = gu_hi.bank;
                    gu_empty_lo.count = 0;
                    var dn_empty_lo = dn_hi.bank;
                    dn_empty_lo.count = 0;
                    const ly_hi_only: Layer = .{
                        .gu = .{ .hi = gu_hi.bank, .lo = gu_empty_lo },
                        .dn = .{ .hi = dn_hi.bank, .lo = dn_empty_lo },
                        .n_hi = 2,
                        .n_lo = 0,
                        .dims = try array(&sc, &.{ 2, 0, 0 }),
                        .sign_gu = ly.sign_gu,
                        .sign_dn = ly.sign_dn,
                        .map = ly_lo_only.map,
                        .hot = null,
                    };
                    for ([_]usize{ 1, 4, 65 }) |rows| {
                        const xb = try a.alloc(f32, rows * D);
                        defer a.free(xb);
                        for (0..rows) |r| @memcpy(xb[r * D ..][0..D], &x_vec);
                        const xa = try sc.keep(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ ci(rows), D }, 2, .float32));
                        var pk: [65 * TOP]u32 = undefined;
                        for (0..rows) |r| {
                            pk[r * TOP + 0] = 0; pk[r * TOP + 1] = 0; pk[r * TOP + 2] = 0;
                            pk[r * TOP + 3] = 1; pk[r * TOP + 4] = 1; pk[r * TOP + 5] = 1;
                        }
                        const idxa = try sc.reshape(try array(&sc, pk[0 .. rows * TOP]), &.{ ci(rows), TOP });
                        const wtsa = try sc.ones(&.{ ci(rows), TOP }, .float32);
                        const ylo = try routed(&sc, m, &ly_lo_only, xa, idxa, wtsa);
                        const yhi = try routed(&sc, m, &ly_hi_only, xa, idxa, wtsa);
                        try mlx.check(mlx.mlx_array_eval(ylo));
                        try mlx.check(mlx.mlx_array_eval(yhi));
                        const glo = mlx.mlx_array_data_float32(ylo) orelse return error.NoData;
                        const ghi = mlx.mlx_array_data_float32(yhi) orelse return error.NoData;
                        for (0..rows) |r| for (0..D) |n| {
                            try std.testing.expectApproxEqAbs(3.0 * (ref_lo0[n] + ref_lo1[n]), glo[r * D + n], tol);
                            try std.testing.expectApproxEqAbs(3.0 * (ref_hi0[n] + ref_hi1[n]), ghi[r * D + n], tol);
                        };
                    }
                }
            }

            // 2. Mixed 2-slot Hot MXFP4 + 2-slot bg4_hi (25/35) + 2-slot bg4_lo (20/30)
            //    Covers: ffnDecode, routedWithSharedHc, partial 2nd A8 tile IN FUSED PATH (rows=33, live=33!),
            //    wide path WITH hot experts (rows=65), and negative/undersized bounds guards!
            m.act = .bfloat16;
            m.cfg.dsv4_swiglu_limit = 10.0;
            var hs = Scope.init(a, s);
            defer hs.deinit();
            var mix_map: [E]i32 = @splat(PRUNED);
            mix_map[0] = -1; // hot slot 0
            mix_map[1] = -2; // hot slot 1 (last hot slot)
            mix_map[2] = 0;  // bg4_hi slot 0
            mix_map[3] = 1;  // bg4_hi slot 1 (last hi slot)
            mix_map[4] = 2;  // bg4_lo slot 0
            mix_map[5] = 3;  // bg4_lo slot 1 (last lo slot)
            const hgu = try constantHot(&hs, 2, 2 * I, D);
            const hdn = try constantHot(&hs, 2, D, I);
            const m_gu_hi = try makePatternBank(a, &hs, 25, 2, 2 * I, D, 0x55550001);
            defer { a.free(m_gu_hi.words); a.free(m_gu_hi.scales); }
            const m_dn_hi = try makePatternBank(a, &hs, 35, 2, D, I, 0x66660001);
            defer { a.free(m_dn_hi.words); a.free(m_dn_hi.scales); }
            const m_gu_lo = try makePatternBank(a, &hs, 20, 2, 2 * I, D, 0x77770001);
            defer { a.free(m_gu_lo.words); a.free(m_gu_lo.scales); }
            const m_dn_lo = try makePatternBank(a, &hs, 30, 2, D, I, 0x88880001);
            defer { a.free(m_dn_lo.words); a.free(m_dn_lo.scales); }

            const layer: Layer = .{
                .gu = .{ .hi = m_gu_hi.bank, .lo = m_gu_lo.bank },
                .dn = .{ .hi = m_dn_hi.bank, .lo = m_dn_lo.bank },
                .n_hi = 2,
                .n_lo = 2,
                .dims = try array(&hs, &.{ 2, 2, 2 }),
                .sign_gu = try hs.ones(&.{D}, .float32),
                .sign_dn = try hs.ones(&.{I}, .float32),
                .map = try hs.ints(&mix_map, &.{E}),
                .hot = .{
                    .gu = hgu,
                    .dn = hdn,
                    .gu_v = try oneExpertHot(&hs, hgu),
                    .dn_v = try oneExpertHot(&hs, hdn),
                    .count = 2,
                    .ids = none,
                    .mask = none,
                },
            };
            try mlx.check(mlx.mlx_array_eval(layer.map));
            var ds_ly: ds.Layer = undefined;
            const sgu_w = try hs.mul(try hs.ones(&.{ ci(2 * I), ci(D / 4) }, .uint32), try hs.u(0x38383838));
            const sgu_s = try hs.astype(try hs.mul(try hs.ones(&.{ ci(2 * I), ci(D / 32) }, .uint32), try hs.u(115)), .uint8);
            const sdn_w = try hs.mul(try hs.ones(&.{ ci(D), ci(I / 4) }, .uint32), try hs.u(0x38383838));
            const sdn_s = try hs.astype(try hs.mul(try hs.ones(&.{ ci(D), ci(I / 32) }, .uint32), try hs.u(115)), .uint8);
            ds_ly.shared[0] = .{ .w = none };
            ds_ly.shared[1] = .{ .w = none };
            ds_ly.shared_gu = .{ .w = sgu_w, .s = sgu_s, .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 } };
            ds_ly.shared[2] = .{ .w = sdn_w, .s = sdn_s, .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 } };

            // Include rows=5,6 (b0+=6u single-pass Hot/Cold!) and rows=33 (partial 2nd A8 tile).
            for ([_]usize{ 1, 2, 4, 5, 6, 8, 33 }) |rows| {
                const x = try hs.ones(&.{ ci(rows), D }, .bfloat16);
                const wts = try hs.ones(&.{ ci(rows), TOP }, .float32);
                const x1 = try hs.astype(try hs.mul(try hs.ones(&.{ ci(rows), 4, D }, .float32), try hs.f(0.5)), .bfloat16);
                var post_buf: [33 * 4]f32 = undefined;
                var comb_buf: [33 * 16]f32 = undefined;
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
                var picks: [33 * TOP]u32 = undefined;
                for (0..rows) |r| {
                    picks[r * TOP + 0] = 0; // hot slot 0
                    picks[r * TOP + 1] = 1; // hot slot 1 (last hot slot)
                    picks[r * TOP + 2] = 2; // bg4_hi slot 0
                    picks[r * TOP + 3] = 3; // bg4_hi slot 1 (33 hits at rows=33 -> 2nd A8 tile!)
                    picks[r * TOP + 4] = 4; // bg4_lo slot 0
                    picks[r * TOP + 5] = 5; // bg4_lo slot 1 (33 hits at rows=33 -> 2nd A8 tile!)
                }
                const idx = try hs.reshape(try array(&hs, picks[0 .. rows * TOP]), &.{ ci(rows), TOP });
                const fused = (try ffnDecode(&hs, m, &ds_ly, &layer, x, idx, wts, x1, &sp)).?;
                const ref = try ds.hcExpand(&hs, x1, try ds.withShared(&hs, m, &ds_ly, x, try routed(&hs, m, &layer, x, idx, wts)), &sp);
                const f32_got = try hs.astype(fused, .float32);
                const f32_ref = try hs.astype(ref, .float32);
                try mlx.check(mlx.mlx_array_eval(f32_got));
                try mlx.check(mlx.mlx_array_eval(f32_ref));
                const gp = mlx.mlx_array_data_float32(f32_got) orelse return error.NoData;
                const rp = mlx.mlx_array_data_float32(f32_ref) orelse return error.NoData;
                for (gp[0 .. rows * 4 * D], rp[0 .. rows * 4 * D]) |gv, rv| try std.testing.expectApproxEqAbs(rv, gv, 0.08);
                if (rows >= 4) {
                    const z0 = try hs.zeros(&.{ ci(rows), D }, .float32);
                    const sdn_out = try ds.withShared(&hs, m, &ds_ly, x, z0);
                    const rhc = (try routedWithSharedHc(&hs, m, &layer, x, idx, wts, sdn_out, x1, &sp)).?;
                    const f32_rhc = try hs.astype(rhc, .float32);
                    try mlx.check(mlx.mlx_array_eval(f32_rhc));
                    const rhc_p = mlx.mlx_array_data_float32(f32_rhc) orelse return error.NoData;
                    for (rhc_p[0 .. rows * 4 * D], rp[0 .. rows * 4 * D]) |gv, rv| try std.testing.expectApproxEqAbs(rv, gv, 0.08);
                    if (rows == 4) {
                        const bad_sdn = try hs.zeros(&.{ ci(rows), 1 }, .bfloat16);
                        try std.testing.expect((try routedWithSharedHc(&hs, m, &layer, x, idx, wts, bad_sdn, x1, &sp)) == null);
                        var bad_ly = ds_ly;
                        bad_ly.shared[2].s = try hs.zeros(&.{ 1, ci(I / 32) }, .uint8);
                        try std.testing.expect((try ffnDecode(&hs, m, &bad_ly, &layer, x, idx, wts, x1, &sp)) == null);
                    }
                }
            }

            // 3. Wide prefill path (rows=65 & rows=260 for HOT 256x64 + wide_reduce_3_hc + L0 routedNativeHotWideHc) matches 1-row decode!
            {
                const x1_bf = try hs.ones(&.{ 1, D }, .bfloat16);
                const x65_bf = try hs.ones(&.{ 65, D }, .bfloat16);
                const sh65 = try hs.astype(try hs.mul(try hs.ones(&.{ 65, D }, .float32), try hs.f(0.25)), .bfloat16);
                var p1 = [_]u32{ 0, 1, 2, 3, 4, 5 };
                var p65: [65 * TOP]u32 = undefined;
                for (0..65) |r| @memcpy(p65[r * TOP ..][0..TOP], &p1);
                const idx65 = try hs.reshape(try array(&hs, &p65), &.{ 65, TOP });
                const wts65 = try hs.ones(&.{ 65, TOP }, .float32);
                const y1 = try hs.astype(try routed(&hs, m, &layer, x1_bf, try hs.reshape(try array(&hs, &p1), &.{ 1, TOP }), try hs.ones(&.{ 1, TOP }, .float32)), .float32);
                const y65 = try hs.astype(try routed(&hs, m, &layer, x65_bf, idx65, wts65), .float32);
                const y65_sh = try hs.astype(try routedWithShared(&hs, m, &layer, x65_bf, idx65, wts65, sh65), .float32);
                try mlx.check(mlx.mlx_array_eval(y1));
                try mlx.check(mlx.mlx_array_eval(y65));
                try mlx.check(mlx.mlx_array_eval(y65_sh));
                const g1 = mlx.mlx_array_data_float32(y1) orelse return error.NoData;
                const g65 = mlx.mlx_array_data_float32(y65) orelse return error.NoData;
                const g65_sh = mlx.mlx_array_data_float32(y65_sh) orelse return error.NoData;
                for (0..65) |r| for (0..D) |n| {
                    try std.testing.expectApproxEqAbs(g1[n], g65[r * D + n], 0.10);
                    try std.testing.expectApproxEqAbs(g1[n] + 0.25, g65_sh[r * D + n], 0.12);
                };
                if (use_nax) {
                    // rows=260 triggers HOT 256x64 (PAIRED==2: 256 full + 4 partial) AND wide_reduce_3_hc!
                    const x260 = try hs.ones(&.{ 260, D }, .bfloat16);
                    const sh260 = try hs.astype(try hs.mul(try hs.ones(&.{ 260, D }, .float32), try hs.f(0.25)), .bfloat16);
                    const res260 = try hs.astype(try hs.mul(try hs.ones(&.{ 260, 4, D }, .float32), try hs.f(0.5)), .bfloat16);
                    const post260 = try hs.ones(&.{ 260, 4 }, .float32);
                    const comb260 = try hs.mul(try hs.ones(&.{ 260, 4, 4 }, .float32), try hs.f(0.1));
                    const sp260: ds.Split = .{ .pre = none, .post = post260, .comb = comb260 };
                    const p260 = try a.alloc(u32, 260 * TOP);
                    defer a.free(p260);
                    for (0..260) |r| {
                        // Hot experts 0,1 hit 260 times (>128 -> mode=2 256x64!); Cold hi/lo hit 260 times.
                        @memcpy(p260[r * TOP ..][0..TOP], &p1);
                    }
                    const idx260 = try hs.reshape(try array(&hs, p260), &.{ 260, TOP });
                    const wts260 = try hs.ones(&.{ 260, TOP }, .float32);
                    const got_hc = (try routedWideWithSharedHc(&hs, m, &layer, x260, idx260, wts260, sh260, res260, &sp260)).?;
                    const ref_hc = try ds.hcExpand(&hs, res260, try routedWithShared(&hs, m, &layer, x260, idx260, wts260, sh260), &sp260);
                    const gh32 = try hs.astype(got_hc, .float32);
                    const rh32 = try hs.astype(ref_hc, .float32);
                    try mlx.check(mlx.mlx_array_eval(gh32));
                    try mlx.check(mlx.mlx_array_eval(rh32));
                    const ghp = mlx.mlx_array_data_float32(gh32) orelse return error.NoData;
                    const rhp = mlx.mlx_array_data_float32(rh32) orelse return error.NoData;
                    for (ghp[0 .. 260 * 4 * D], rhp[0 .. 260 * 4 * D]) |gv, rv| try std.testing.expectApproxEqAbs(rv, gv, 0.05);
                }
            }

            // 4. Dense spine MXFP8 -> INT8xINT8 direct tensor_inline NAX GEMM parity (exact + partial M tiles).
            if (use_nax) {
                const dn_k: usize = 1024;
                const dn_n: usize = 512;
                const w_words = try a.alloc(u32, dn_n * (dn_k / 4));
                defer a.free(w_words);
                const w_scales = try a.alloc(u8, dn_n * (dn_k / 32));
                defer a.free(w_scales);
                // Varied finite E4M3FN bytes (avoiding NaN 0x7F/0xFF) and varied E8M0 scales across blocks.
                for (0..dn_n) |r| {
                    for (0..dn_k / 4) |c| {
                        const base = (r * 131 + c * 17) & 0x7F;
                        const b0: u8 = @intCast((base & 0x3F) | if (((r + c) & 1) != 0) @as(usize, 0x80) else 0);
                        const b1: u8 = @intCast((((base + 11) & 0x3F)) | if (((r + c) & 2) != 0) @as(usize, 0x80) else 0);
                        const b2: u8 = @intCast((((base + 23) & 0x3F)) | if (((r + c) & 4) != 0) @as(usize, 0x80) else 0);
                        const b3: u8 = @intCast((((base + 37) & 0x3F)) | if ((r & 1) != 0) @as(usize, 0x80) else 0);
                        w_words[r * (dn_k / 4) + c] = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
                    }
                    for (0..dn_k / 32) |g| {
                        w_scales[r * (dn_k / 32) + g] = @intCast(117 + ((r + g) % 5));
                    }
                }
                const dlin: ds.Lin = .{
                    .w = try hs.keep(mlx.mlx_array_new_data(w_words.ptr, &[_]c_int{ ci(dn_n), ci(dn_k / 4) }, 2, .uint32)),
                    .s = try hs.keep(mlx.mlx_array_new_data(w_scales.ptr, &[_]c_int{ ci(dn_n), ci(dn_k / 32) }, 2, .uint8)),
                    .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 },
                };
                for ([_]usize{ 1024, 1027 }) |rows| {
                    const xf = try a.alloc(f32, rows * dn_k);
                    defer a.free(xf);
                    for (0..rows) |r| {
                        for (0..dn_k) |c| {
                            const sgn: f32 = if (((r * 7 + c * 3) & 1) != 0) -1.0 else 1.0;
                            xf[r * dn_k + c] = sgn * (0.2 + 0.05 * @as(f32, @floatFromInt((r + c) % 19)));
                        }
                    }
                    const x_bf = try hs.astype(try hs.keep(mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ ci(rows), ci(dn_k) }, 2, .float32)), .bfloat16);
                    const y_got = (try linearMxfp8(&hs, m, &dlin, x_bf)).?;
                    const y_ref = try dlin.apply(&hs, x_bf);
                    const g32 = try hs.astype(y_got, .float32);
                    const r32 = try hs.astype(y_ref, .float32);
                    try mlx.check(mlx.mlx_array_eval(g32));
                    try mlx.check(mlx.mlx_array_eval(r32));
                    const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
                    const rp = mlx.mlx_array_data_float32(r32) orelse return error.NoData;
                    var sum_e2: f64 = 0;
                    var sum_r2: f64 = 0;
                    for (gp[0 .. rows * dn_n], rp[0 .. rows * dn_n]) |gv, rv| {
                        const d = @as(f64, gv) - @as(f64, rv);
                        sum_e2 += d * d;
                        sum_r2 += @as(f64, rv) * @as(f64, rv);
                        try std.testing.expectApproxEqAbs(rv, gv, 0.08);
                    }
                    try std.testing.expect(sum_r2 > 0 and sum_e2 / sum_r2 < 0.001);
                }

                // Verify grouped wo_a RHT-256 INT8 fused-transpose GEMM against BF16 matmul + transpose!
                {
                    const wg: usize = 2;
                    const wn: usize = 128;
                    const wk: usize = 512;
                    const wm: usize = 1027;
                    const ww = try a.alloc(u32, wg * wn * (wk / 4));
                    defer a.free(ww);
                    const ws_ = try a.alloc(u8, wg * wn * (wk / 32));
                    defer a.free(ws_);
                    for (0..wg * wn) |r| {
                        for (0..wk / 4) |c| {
                            const b0: u8 = @intCast((0x30 + ((r * 5 + c * 3) & 15)) | (((r + c) & 1) << 7));
                            const b1: u8 = @intCast((0x32 + ((r * 3 + c * 7) & 15)) | (((r + c + 1) & 1) << 7));
                            const b2: u8 = @intCast((0x34 + ((r * 7 + c * 5) & 15)) | (((r + c) & 1) << 7));
                            const b3: u8 = @intCast((0x36 + ((r * 11 + c * 2) & 15)) | (((r + c + 1) & 1) << 7));
                            ww[r * (wk / 4) + c] = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
                        }
                        for (0..wk / 32) |g| ws_[r * (wk / 32) + g] = @intCast(117 + ((r + g) % 4));
                    }
                    const wlin: ds.Lin = .{
                        .w = try hs.keep(mlx.mlx_array_new_data(ww.ptr, &[_]c_int{ ci(wg), ci(wn), ci(wk / 4) }, 3, .uint32)),
                        .s = try hs.keep(mlx.mlx_array_new_data(ws_.ptr, &[_]c_int{ ci(wg), ci(wn), ci(wk / 32) }, 3, .uint8)),
                        .qp = .{ .mode = .mxfp8, .bits = 8, .group_size = 32 },
                    };
                    const pwoa = (try packWoaMxfp8(&hs, m, &wlin)).?;
                    const obf = try a.alloc(f32, wg * wm * wk);
                    defer a.free(obf);
                    for (0..wg * wm * wk) |idx| {
                        const sgn: f32 = if (((idx * 7 + 3) & 1) != 0) -1.0 else 1.0;
                        obf[idx] = sgn * (0.15 + 0.04 * @as(f32, @floatFromInt(idx % 17)));
                    }
                    const ob_bf = try hs.astype(try hs.keep(mlx.mlx_array_new_data(obf.ptr, &[_]c_int{ ci(wg), ci(wm), ci(wk) }, 3, .float32)), .bfloat16);
                    const y_got = (try woaGroupedI8(&hs, m, ob_bf, pwoa)).?;
                    const wd = try wlin.dense(&hs, .bfloat16);
                    const y_ref = try hs.reshape(try hs.transpose(try hs.matmul(ob_bf, try hs.transpose(wd, &.{ 0, 2, 1 })), &.{ 1, 0, 2 }), &.{ ci(wm), ci(wg * wn) });
                    const g32 = try hs.astype(y_got, .float32);
                    const r32 = try hs.astype(y_ref, .float32);
                    try mlx.check(mlx.mlx_array_eval(g32));
                    try mlx.check(mlx.mlx_array_eval(r32));
                    const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
                    const rp = mlx.mlx_array_data_float32(r32) orelse return error.NoData;
                    var se2: f64 = 0;
                    var sr2: f64 = 0;
                    for (gp[0 .. wm * wg * wn], rp[0 .. wm * wg * wn]) |gv, rv| {
                        const d = @as(f64, gv) - @as(f64, rv);
                        se2 += d * d;
                        sr2 += @as(f64, rv) * @as(f64, rv);
                    }
                    try std.testing.expect(sr2 > 0 and se2 / sr2 < 0.001);
                }

                // Verify fused bg4_dspark_attn online-softmax kernel against FP32 reference across
                // distinct heterogeneous keys on every row, B=1 and B=5, multiple windows, and repeated launches.
                for ([_][2]usize{ .{ 1, 64 }, .{ 5, 128 } }) |case| {
                    const db: usize = case[0];
                    const dw: usize = case[1];
                    const qf = try a.alloc(f32, db * 64 * 512);
                    defer a.free(qf);
                    const mkf = try a.alloc(f32, dw * 512);
                    defer a.free(mkf);
                    const kvf = try a.alloc(f32, db * 512);
                    defer a.free(kvf);
                    var skf: [64]f32 = undefined;
                    for (qf, 0..) |*v, i| {
                        const mix: u32 = @truncate((i *% 2654435761) ^ (i >> 7));
                        v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(mix & 255)) - 128)) / 128.0) * 0.4;
                    }
                    for (mkf, 0..) |*v, i| {
                        const row = i / 512;
                        const col = i % 512;
                        const mix: u32 = @truncate(((row +% 17) *% 2246822519) ^ ((col +% 31) *% 3266489917));
                        v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(mix & 255)) - 128)) / 128.0) * 0.6;
                    }
                    for (kvf, 0..) |*v, i| {
                        const row = i / 512;
                        const col = i % 512;
                        const mix: u32 = @truncate(((row +% 97) *% 668265263) ^ ((col +% 13) *% 374761393));
                        v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(mix & 255)) - 128)) / 128.0) * 0.6;
                    }
                    for (&skf, 0..) |*v, i| v.* = -0.8 + 0.03 * @as(f32, @floatFromInt(i));
                    const qa = try hs.astype(try hs.keep(mlx.mlx_array_new_data(qf.ptr, &[_]c_int{ ci(db), 64, 512 }, 3, .float32)), .bfloat16);
                    const mka = try hs.astype(try hs.keep(mlx.mlx_array_new_data(mkf.ptr, &[_]c_int{ ci(dw), 512 }, 2, .float32)), .bfloat16);
                    const kva = try hs.astype(try hs.keep(mlx.mlx_array_new_data(kvf.ptr, &[_]c_int{ ci(db), 512 }, 2, .float32)), .bfloat16);
                    const ska = try hs.keep(mlx.mlx_array_new_data(&skf, &[_]c_int{ 1, 64, 1 }, 3, .float32));
                    const keys = try hs.astype(try hs.concat(&.{ mka, kva }, 0), .float32);
                    const logits = try hs.mul(try hs.matmul(try hs.astype(qa, .float32), try hs.t2(keys)), try hs.f(1.0 / @sqrt(512.0)));
                    const mx_ = try hs.op2(mlx.mlx_maximum, try hs.max(logits, -1, true), ska);
                    const pr = try hs.op1(mlx.mlx_exp, try hs.sub(logits, mx_));
                    const dn_ = try hs.add(try hs.sum(pr, -1, true), try hs.op1(mlx.mlx_exp, try hs.sub(ska, mx_)));
                    const o_ref = try hs.astype(try hs.div(try hs.matmul(pr, keys), dn_), .bfloat16);
                    const r32 = try hs.astype(o_ref, .float32);
                    try mlx.check(mlx.mlx_array_eval(r32));
                    const rp = mlx.mlx_array_data_float32(r32) orelse return error.NoData;
                    var first_run: ?[]f32 = null;
                    defer if (first_run) |fr| a.free(fr);
                    for (0..5) |_| {
                        const o_got = (try dsparkAttn(&hs, m, qa, mka, kva, ska)).?;
                        const g32 = try hs.astype(o_got, .float32);
                        try mlx.check(mlx.mlx_array_eval(g32));
                        const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
                        const slice = gp[0 .. db * 64 * 512];
                        for (slice, rp[0 .. db * 64 * 512]) |gv, rv| {
                            try std.testing.expectApproxEqAbs(rv, gv, 0.01);
                        }
                        if (first_run) |fr| {
                            try std.testing.expectEqualSlices(f32, fr, slice);
                        } else {
                            first_run = try a.dupe(f32, slice);
                        }
                    }
                }
            }
        }
    };
}

test "botdev_bg4_v3 config parsing is strict and opt-in" {
    const obj = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"botdev_bg4_v3":{"version":1,"int8_min_rows":4,"rot_gu":1024,"rot_dn":256,"scale_folded":true}}
    , .{});
    defer obj.deinit();
    const c = try parse(obj.value.object);
    try std.testing.expect(c.enabled());
    try std.testing.expectEqual(@as(u8, 4), c.int8_min);
    try std.testing.expect(c.native(0) and !c.native(1) and !c.native(39));
    const inner = obj.value.object.get("botdev_bg4_v3").?.object;
    inner.getPtr("version").?.* = .{ .integer = 2 };
    try std.testing.expectError(error.UnsupportedDsv41Config, parse(obj.value.object));
}

test "bg4_v3 metadata, map bijection, word strides, and 5-part wide plan" {
    for (all_rates) |r| {
        for ([_]usize{ 128, I, D }) |k| try std.testing.expectEqual(k * r / 80, rowWords(k, r) * 4);
    }
    const raw = [_]i32{ MAGIC_VER, 19, 88, 196, 100, 25, 35, 20, 30, 1024, 256, 1 };
    const meta = try validateMeta(&raw, 19);
    try std.testing.expectEqual(@as(usize, 88), meta.n_hot);
    try std.testing.expectEqual(@as(usize, 196), meta.n_hi);
    try std.testing.expectEqual(@as(usize, 100), meta.n_lo);

    var map: [E]i32 = undefined;
    for (0..88) |i| map[i] = -ci(i + 1);
    for (0..196) |i| map[88 + i] = ci(i);
    for (0..100) |i| map[284 + i] = ci(196 + i);
    try validateMap(&map, 88, 296);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // Mix hot (e=0), hi small (e=88, 2 hits), hi A8 (e=89, 5 hits), lo small (e=284, 3 hits), lo A8 (e=285, 35 hits)
    var ids: [48]u32 = undefined;
    for (0..3) |i| ids[i] = 0; // hot
    for (3..5) |i| ids[i] = 88; // hi small
    for (5..10) |i| ids[i] = 89; // hi A8
    for (10..13) |i| ids[i] = 284; // lo small
    for (13..48) |i| ids[i] = 285; // lo A8 (35 hits -> 2 tiles: 32 + 3!)
    const plan = try Plan.build(arena.allocator(), &map, 196, &ids, 4);
    try std.testing.expectEqualSlices(usize, &.{ 3, 5, 10, 13, 48 }, &plan.ends);
    try std.testing.expectEqual(@as(usize, 1), plan.tiles_hi.len);
    try std.testing.expectEqual(@as(u32, 5), plan.tiles_hi[0].live);
    try std.testing.expectEqual(@as(usize, 2), plan.tiles_lo.len);
    try std.testing.expectEqual(@as(u32, 32), plan.tiles_lo[0].live);
    try std.testing.expectEqual(@as(u32, 3), plan.tiles_lo[1].live);
    for (plan.order, 0..) |o, i| try std.testing.expectEqual(i, plan.inverse[o]);
}
