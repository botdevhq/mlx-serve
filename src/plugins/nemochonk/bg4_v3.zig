//! NemoChonk BG4v3 2-tier trellis MoE loader and forward dispatch.
//! Supports universal M1-M5+ SIMD decode/prefill, M5/M6 NAX INT8xINT8->INT32 prefill
//! (compiled lazily only when `device.naxAvailable()`), and exact CPU fallback.
//! Preserves native MXFP4 MTP experts alongside BG4v3 main trunk routed banks.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const quant_abi = @import("../../abi/quant.zig");
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const config = @import("config.zig");
const bg4_decode = @import("bg4_v3_decode.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const gpa = std.heap.c_allocator;

pub const MAGIC_VER: i32 = 3001;
pub const ALL_RATES = [_]u8{ 15, 20, 25, 30, 35 };

pub const BG4_HEADER_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_v3_header.metal");
pub const BG4_SIMD_QMM_HEADER_SOURCE = "#include <metal_simdgroup_matrix>\n" ++ BG4_HEADER_SOURCE;
pub const BG4_NAX_HEADER_SOURCE = BG4_HEADER_SOURCE ++ "\n" ++ kernelSource("plugins/nemochonk/kernels/bg4_v3_nax_header.metal");
pub const BG4_RHT_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_rht.metal");
pub const BG4_RHT_HALF_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_rht_half.metal");
pub const BG4_W1_SIMD_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_w1_simd.metal");
pub const BG4_W2_SIMD_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_w2_simd.metal");
pub const BG4_QMV_BATCH_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_qmv_batch.metal");
pub const BG4_SIMD_QMM_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_v3_simd_qmm.metal");
pub const BG4_PREFILL_REDUCE_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_prefill_reduce.metal");
pub const BG4_RHT_QUANT_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_rht_quant.metal");
pub const BG4_NAX_QMM_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_v3_nax_qmm.metal");

var rht_kernel: Ksc6Kernels = .{};
var rht_half_kernel: Ksc6Kernels = .{};
var w1_simd_kernel: Ksc6Kernels = .{};
var w2_simd_kernel: Ksc6Kernels = .{};
var qmv_batch_kernel: Ksc6Kernels = .{};
var simd_qmm_kernel: Ksc6Kernels = .{};
var prefill_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rht_quant_kernel: Ksc6Kernels = .{};
var nax_qmm_kernel: Ksc6Kernels = .{};

pub fn ksc6Mode(latent: u32, inter: u32, is_ragged: bool) struct { fast: bool, source: enum { auto, env } } {
    if (env.flagOverride(.MLX_SERVE_BG4_KSC6_FAST)) |fast| return .{ .fast = fast, .source = .env };
    return .{ .fast = is_ragged or (latent <= 1024 and inter <= 4096), .source = .auto };
}

// Specialize the ABI as well as the code. Dense kernels bind no extra input.
pub const RAGGED_HEADER = "#define NC_BG4_RAGGED 1\n";

pub const Ksc6Kernels = struct {
    slots: [2][2]?mlx.mlx_fast_metal_kernel = @splat(@splat(null)),

    pub fn get(
        self: *Ksc6Kernels,
        fast: bool,
        table: Array,
        comptime name: [:0]const u8,
        comptime ins: []const [*:0]const u8,
        outs: []const [*:0]const u8,
        source: [*:0]const u8,
        comptime header: [:0]const u8,
    ) !mlx.mlx_fast_metal_kernel {
        const ragged = table.ctx != null;
        const slot = &self.slots[@intFromBool(ragged)][@intFromBool(fast)];
        if (slot.*) |k| return k;
        const fast_header = "#define NC_BG4_FAST6 1\n";
        if (ragged) {
            const text: [*:0]const u8 = if (fast) fast_header ++ RAGGED_HEADER ++ header else RAGGED_HEADER ++ header;
            slot.* = try makeKernel(name ++ "_ragged", ins ++ .{"widths"}, outs, source, text);
        } else {
            const text: [*:0]const u8 = if (fast) fast_header ++ header else header.ptr;
            slot.* = try makeKernel(name.ptr, ins, outs, source, text);
        }
        return slot.*.?;
    }
};

// One line per observed decode width, plus the first wider prefill.
var ksc6_logged: [34]bool = @splat(false);

fn traceKsc6(layer: *const Layer, rows: c_int, path: []const u8) void {
    if (!layer.fast6) return;
    const idx: usize = @intCast(@min(rows, 33));
    if (ksc6_logged[idx]) return;
    const a = &layer.w1;
    const b = &layer.w2;
    if (!isKsc6(a.hi.rate) and !isKsc6(a.lo.rate) and !isKsc6(b.hi.rate) and !isKsc6(b.lo.rate)) return;
    ksc6_logged[idx] = true;
    log.info("[nemochonk] BG4 KSC6 fast path={s} rows={d} W1={d}/{d} W2={d}/{d} L={d} U={d}\n", .{
        path, rows, a.hi.rate, a.lo.rate, b.hi.rate, b.lo.rate, layer.latent_dim, layer.inter_dim,
    });
}

fn qmvRowsPerTg(rate: u8, k: c_int, n: c_int, fast: bool) c_int {
    if (@rem(k, 256) != 0 or @rem(n, 2) != 0) return 4;
    if (!isKsc6(rate)) return 32;
    if (!fast) return 4;
    return if (@rem(k, 512) == 0) 32 else 64;
}

pub fn isValidRate(rate: i32) bool {
    return rate == 15 or rate == 20 or rate == 25 or rate == 30 or rate == 35;
}

fn isKsc6(rate: u8) bool {
    return rate == 15 or rate == 25 or rate == 35;
}

pub fn coarseWords(k: usize, rate: u8) usize {
    const ksc: usize = if (isKsc6(rate)) 6 else 4;
    return (k * ksc) / 128;
}

pub fn fineWords(k: usize, rate: u8) usize {
    if (rate == 15) return 0;
    const fb: usize = if (rate >= 30) 2 else 1;
    return (k * fb) / 32;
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

/// Exact signed int8 weights at group g (columns 4*g..4*g+3) decoded from a BG4v3 row stream.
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

pub const Meta = struct {
    n_hi: u32,
    n_lo: u32,
    rate_hi_w1: u8,
    rate_hi_w2: u8,
    rate_lo_w1: u8,
    rate_lo_w2: u8,
    rot_w1: u32,
    rot_w2: u32,
};

pub fn validateMeta(raw: []const i32, moe_ordinal: u32, num_experts: u32, exp_rot_w1: u32, exp_rot_w2: u32) !Meta {
    if (raw.len != 12) return error.Bg4BadMeta;
    if (raw[0] != MAGIC_VER or raw[1] != @as(i32, @intCast(moe_ordinal)) or raw[2] != 0) return error.Bg4BadMeta;
    if (raw[3] < 0 or raw[4] < 0) return error.Bg4BadMeta;
    const n_hi: u32 = @intCast(raw[3]);
    const n_lo: u32 = @intCast(raw[4]);
    if (n_hi + n_lo != num_experts or n_hi + n_lo == 0) return error.Bg4BadMeta;
    for (raw[5..9]) |r| if (!isValidRate(r)) return error.Bg4BadRate;
    if (raw[9] != @as(i32, @intCast(exp_rot_w1)) or raw[10] != @as(i32, @intCast(exp_rot_w2)) or raw[11] != 1)
        return error.Bg4BadMeta;
    return .{
        .n_hi = n_hi,
        .n_lo = n_lo,
        .rate_hi_w1 = @intCast(raw[5]),
        .rate_hi_w2 = @intCast(raw[6]),
        .rate_lo_w1 = @intCast(raw[7]),
        .rate_lo_w2 = @intCast(raw[8]),
        .rot_w1 = exp_rot_w1,
        .rot_w2 = exp_rot_w2,
    };
}

pub fn validateMap(map: []const i32, num_experts: u32) !void {
    if (map.len != num_experts) return error.Bg4BadMap;
    const seen = try gpa.alloc(bool, num_experts);
    defer gpa.free(seen);
    @memset(seen, false);
    for (map) |v| {
        if (v < 0 or v >= @as(i32, @intCast(num_experts))) return error.Bg4BadMap;
        const pos: usize = @intCast(v);
        if (seen[pos]) return error.Bg4BadMap;
        seen[pos] = true;
    }
}

// Indexed by packed slot. Prefix counts hidden rows within this bank.
// Both streams start at prefix * rowWords(latent, rate), even for W2.
const Span = extern struct { width: u32, prefix: u32 };
const WidthPlan = struct {
    max: u32 = 0,
    totals: [2]u32 = .{ 0, 0 },
    table: Array = .{},
};

fn planWidths(widths: []const u32, spans: []Span, n_hi: u32, limit: u32) !WidthPlan {
    var plan = WidthPlan{};
    if (widths.len == 0 or widths.len != spans.len or n_hi > widths.len) return error.Bg4BadWidth;
    for (widths, spans, 0..) |u, *span, slot| {
        if (u == 0 or u > limit or u % 256 != 0) return error.Bg4BadWidth;
        const sum = &plan.totals[@intFromBool(slot >= n_hi)];
        if (u > std.math.maxInt(c_int) - sum.*) return error.Bg4BadWidth;
        span.* = .{ .width = u, .prefix = sum.* };
        sum.* += u;
        plan.max = @max(plan.max, u);
    }
    return plan;
}

fn flatWords(total: u32, latent: u32, rate: u8) !c_int {
    const words = @as(u64, total) * rowWords(latent, rate);
    return std.math.cast(c_int, words) orelse error.Bg4BadWidth;
}

fn uploadSpans(owned: *std.ArrayList(Array), spans: []const Span) !Array {
    const raw = mlx.mlx_array_new_data(spans.ptr, &[_]c_int{ @intCast(spans.len), 2 }, 2, .uint32);
    if (raw.ctx == null) return error.Bg4BadTensor;
    defer _ = mlx.mlx_array_free(raw);
    return keepArray(owned, raw);
}

pub const BankProj = struct {
    stream: Array = .{},
    scale: Array = .{},
    count: u32 = 0,
    rate: u8 = 20,
    table: Array = .{},
    slot_base: u32 = 0,
    up: bool = false,

    fn configure(self: *const BankProj, cfg: mlx.mlx_fast_metal_kernel_config) !void {
        if (self.table.ctx == null) return;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SLOT_BASE", @intCast(self.slot_base)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "UP", @intFromBool(self.up)));
    }
};

pub const TierPair = struct {
    hi: BankProj = .{},
    lo: BankProj = .{},
};

pub const Layer = struct {
    w1: TierPair = .{},
    w2: TierPair = .{},
    sign_w1: Array = .{},
    sign_w2: Array = .{},
    map: Array = .{},
    map_host: []i32 = &.{},
    spans: []Span = &.{},
    table: Array = .{},
    num_experts: u32 = 0,
    n_hi: u32 = 0,
    n_lo: u32 = 0,
    latent_dim: u32 = 0,
    inter_dim: u32 = 0,
    fast6: bool = false,
    rot_w1: u32 = 256,
    rot_w2: u32 = 256,

    pub fn deinit(self: *Layer) void {
        if (self.map_host.len > 0) gpa.free(self.map_host);
        self.map_host = &.{};
        if (self.spans.len > 0) gpa.free(self.spans);
        self.spans = &.{};
    }
};

fn keepArray(owned: *std.ArrayList(Array), a: Array) !Array {
    if (a.ctx == null) return a;
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_set(&h, a));
    try owned.append(gpa, h);
    return h;
}

fn getTensor(
    src: *const quant_abi.Source,
    prefix: []const u8,
    base: []const u8,
    suffix: []const u8,
    dt: mlx.mlx_dtype,
    shape: []const c_int,
) !Array {
    var buf: [256]u8 = undefined;
    const key = if (prefix.len == 0)
        try std.fmt.bufPrint(&buf, "{s}.experts.{s}", .{ base, suffix })
    else
        try std.fmt.bufPrint(&buf, "{s}.{s}.experts.{s}", .{ prefix, base, suffix });
    const a: Array = .{ .ctx = src.tensor(key).ctx };
    if (a.ctx == null) return error.Bg4MissingTensor;
    if (mlx.mlx_array_dtype(a) != dt or !std.mem.eql(c_int, mlx.getShape(a), shape)) return error.Bg4BadTensor;
    return a;
}

fn loadBank(
    src: *const quant_abi.Source,
    owned: *std.ArrayList(Array),
    prefix: []const u8,
    base: []const u8,
    comptime bank: []const u8,
    comptime proj: []const u8,
    count: u32,
    rate: u8,
    n: u32,
    k: u32,
    plan: WidthPlan,
    slot_base: u32,
) !BankProj {
    const up = comptime std.mem.eql(u8, proj, "w1");
    const hi = comptime std.mem.eql(u8, bank, "bg4_hi");
    const total = plan.totals[@intFromBool(!hi)];
    const flat = plan.table.ctx != null;
    const l = if (up) k else n;
    const st_shape: []const c_int = if (flat)
        &.{try flatWords(total, l, rate)}
    else
        &.{ @intCast(count), @intCast(n), @intCast(rowWords(k, rate)) };
    const sc_shape: []const c_int = if (flat)
        &.{if (up) @intCast(total) else std.math.cast(c_int, @as(u64, count) * l) orelse return error.Bg4BadWidth}
    else
        &.{ @intCast(count), @intCast(n) };
    const st = try getTensor(src, prefix, base, bank ++ "." ++ proj ++ ".stream", .uint32, st_shape);
    const sc = try getTensor(src, prefix, base, bank ++ "." ++ proj ++ ".scale", .float16, sc_shape);
    return .{
        .stream = try keepArray(owned, st),
        .scale = try keepArray(owned, sc),
        .count = count,
        .rate = rate,
        .table = plan.table,
        .slot_base = slot_base,
        .up = up,
    };
}

fn loadTierPair(
    src: *const quant_abi.Source,
    owned: *std.ArrayList(Array),
    prefix: []const u8,
    base: []const u8,
    comptime proj: []const u8,
    n_hi: u32,
    rate_hi: u8,
    n_lo: u32,
    rate_lo: u8,
    n: u32,
    k: u32,
    plan: WidthPlan,
) !TierPair {
    const hi_opt: ?BankProj = if (n_hi > 0) try loadBank(src, owned, prefix, base, "bg4_hi", proj, n_hi, rate_hi, n, k, plan, 0) else null;
    const lo_opt: ?BankProj = if (n_lo > 0) try loadBank(src, owned, prefix, base, "bg4_lo", proj, n_lo, rate_lo, n, k, plan, n_hi) else null;
    // When one bank is empty, alias its Metal binding to the active bank (zero extra RAM).
    const hi = hi_opt orelse blk: {
        const ref = lo_opt.?;
        break :blk BankProj{ .stream = ref.stream, .scale = ref.scale, .count = 0, .rate = ref.rate };
    };
    const lo = lo_opt orelse blk: {
        const ref = hi_opt.?;
        break :blk BankProj{ .stream = ref.stream, .scale = ref.scale, .count = 0, .rate = ref.rate };
    };
    return .{ .hi = hi, .lo = lo };
}

fn loadSigns(
    src: *const quant_abi.Source,
    owned: *std.ArrayList(Array),
    prefix: []const u8,
    base: []const u8,
    comptime suffix: []const u8,
    k: u32,
) !Array {
    const raw = try getTensor(src, prefix, base, suffix, .float32, &.{@intCast(k)});
    try mlx.check(mlx.mlx_array_eval(raw));
    const ptr = mlx.mlx_array_data_float32(raw) orelse return error.Bg4BadTensor;
    for (ptr[0..k]) |v| if (@abs(v) != 1.0) return error.Bg4BadSign;
    return keepArray(owned, raw);
}

pub fn loadLayer(
    src: *const quant_abi.Source,
    c: *const config.Config,
    owned: *std.ArrayList(Array),
    prefix: []const u8,
    base: []const u8,
    moe_ordinal: u32,
) !Layer {
    for ([_]u32{ c.num_experts, c.moe_latent_size, c.moe_intermediate_size }) |dim| {
        if (dim == 0 or dim > std.math.maxInt(c_int)) return error.Bg4BadWidth;
    }
    const meta_a = try getTensor(src, prefix, base, "bg4_meta", .int32, &.{12});
    try mlx.check(mlx.mlx_array_eval(meta_a));
    const meta_ptr = mlx.mlx_array_data_int32(meta_a) orelse return error.Bg4BadMeta;
    const meta = try validateMeta(meta_ptr[0..12], moe_ordinal, c.num_experts, c.bg4_rot_w1, c.bg4_rot_w2);

    const map_raw = try getTensor(src, prefix, base, "bg4_map", .int32, &.{@intCast(c.num_experts)});
    try mlx.check(mlx.mlx_array_eval(map_raw));
    const map_ptr = mlx.mlx_array_data_int32(map_raw) orelse return error.Bg4BadMap;
    try validateMap(map_ptr[0..c.num_experts], c.num_experts);

    const map_host = try gpa.alloc(i32, c.num_experts);
    errdefer gpa.free(map_host);
    @memcpy(map_host, map_ptr[0..c.num_experts]);

    const widths = getTensor(src, prefix, base, "bg4_expert_u", .uint32, &.{@intCast(c.num_experts)}) catch |err| switch (err) {
        error.Bg4MissingTensor => Array{},
        else => return err,
    };
    var spans: []Span = &.{};
    errdefer if (spans.len > 0) gpa.free(spans);
    var plan = WidthPlan{ .max = c.moe_intermediate_size };
    if (widths.ctx != null) {
        if (meta.rot_w2 != 256 or c.moe_latent_size % 256 != 0) return error.Bg4BadWidth;
        try mlx.check(mlx.mlx_array_eval(widths));
        const ptr = mlx.mlx_array_data_uint32(widths) orelse return error.Bg4BadWidth;
        spans = try gpa.alloc(Span, c.num_experts);
        plan = try planWidths(ptr[0..c.num_experts], spans, meta.n_hi, c.moe_intermediate_size);
        plan.table = try uploadSpans(owned, spans);
    }

    const sign_w1 = try loadSigns(src, owned, prefix, base, "bg4_sign_w1", c.moe_latent_size);
    const sign_w2 = try loadSigns(src, owned, prefix, base, "bg4_sign_w2", c.moe_intermediate_size);
    const w1 = try loadTierPair(
        src,
        owned,
        prefix,
        base,
        "w1",
        meta.n_hi,
        meta.rate_hi_w1,
        meta.n_lo,
        meta.rate_lo_w1,
        c.moe_intermediate_size,
        c.moe_latent_size,
        plan,
    );
    const w2 = try loadTierPair(
        src,
        owned,
        prefix,
        base,
        "w2",
        meta.n_hi,
        meta.rate_hi_w2,
        meta.n_lo,
        meta.rate_lo_w2,
        c.moe_latent_size,
        c.moe_intermediate_size,
        plan,
    );
    return .{
        .w1 = w1,
        .w2 = w2,
        .sign_w1 = sign_w1,
        .sign_w2 = sign_w2,
        .map = try keepArray(owned, map_raw),
        .map_host = map_host,
        .num_experts = c.num_experts,
        .n_hi = meta.n_hi,
        .n_lo = meta.n_lo,
        .latent_dim = c.moe_latent_size,
        .inter_dim = plan.max,
        .table = plan.table,
        .spans = spans,
        .fast6 = ksc6Mode(c.moe_latent_size, c.moe_intermediate_size, plan.table.ctx != null).fast,
        .rot_w1 = meta.rot_w1,
        .rot_w2 = meta.rot_w2,
    };
}

// ── Metal Kernel Helpers ──

fn makeKernel(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn runKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    inputs: []const Array,
    s: Stream,
    res: []Array,
) !void {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != res.len) return error.MetalKernelBadOutputCount;
    var got: usize = 0;
    errdefer for (res[0..got]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (res, 0..) |*dst, i| {
        dst.* = mlx.mlx_array_new();
        got = i + 1;
        try mlx.check(mlx.mlx_vector_array_get(dst, ov, i));
    }
}

pub inline fn runWithTable(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    table: Array,
    inputs: anytype,
    s: Stream,
    res: []Array,
) !void {
    if (table.ctx == null) return runKernel(k, cfg, &inputs, s, res);
    return runKernel(k, cfg, &(inputs ++ [_]Array{table}), s, res);
}

fn ensureContig(a: Array, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

fn launchRht(s: Stream, x: Array, signs: Array, row_widths: Array, rot: u32, act: bool, clamp_scale: f32) !Array {
    const ins = [_][*:0]const u8{ "x", "signs", "params" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try rht_kernel.get(false, row_widths, "mlxserve_nemochonk_bg4_rht", &ins, &outs, BG4_RHT_SOURCE, "");
    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    const sh = mlx.getShape(xc);
    const rows = sh[0];
    const k = sh[1];
    const dt = mlx.mlx_array_dtype(xc);
    const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);

    const tg_x: c_int = if (rot == 1024) 128 else 32;
    const n_blk: c_int = @divExact(k, @as(c_int, @intCast(rot)));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_blk * tg_x, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, k }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROT", @intCast(rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ACT", @intFromBool(act)));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, row_widths, [_]Array{ xc, signs, p_arr }, s, &out);
    return out[0];
}

fn useFusedW1(layer: *const Layer) !bool {
    if (bg4_decode.canUseFusedW1Rht256(layer)) return true;
    // The standalone W1 leaves ragged tails unwritten and its RHT has no width mask.
    if (layer.table.ctx != null) return error.Bg4RaggedRequiresFusedW1;
    return false;
}

fn launchW1Simd(s: Stream, layer: *const Layer, x_rot: Array, inds_u32: Array, rows: c_int, topk: c_int) !Array {
    const ins = [_][*:0]const u8{ "x_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "bg4_map", "inds" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try w1_simd_kernel.get(layer.fast6, layer.table, "mlxserve_nemochonk_bg4_w1_simd", &ins, &outs, BG4_W1_SIMD_SOURCE, BG4_HEADER_SOURCE);
    const dt = mlx.mlx_array_dtype(x_rot);
    const n: c_int = @intCast(layer.inter_dim);
    const k: c_int = @intCast(layer.latent_dim);
    const pairs = rows * topk;
    // Mixed KSC tiers share one grid and keep the full-group single-row dot.
    const rows_per_tg: c_int = if (isKsc6(layer.w1.hi.rate) and isKsc6(layer.w1.lo.rate))
        qmvRowsPerTg(layer.w1.hi.rate, k, n, layer.fast6)
    else
        4;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + rows_per_tg - 1, rows_per_tg) * 128, pairs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_HI", layer.w1.hi.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_LO", layer.w1.lo.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_TG", rows_per_tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", @intCast(layer.num_experts)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_HI", @intCast(layer.n_hi)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_LO", @intCast(layer.n_lo)));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, layer.table, [_]Array{
        x_rot,              layer.w1.hi.stream, layer.w1.hi.scale,
        layer.w1.lo.stream, layer.w1.lo.scale,  layer.map,
        inds_u32,
    }, s, &out);
    return out[0];
}

fn launchW2Simd(s: Stream, layer: *const Layer, act_rot: Array, inds_u32: Array, weights_f32: Array, rows: c_int, topk: c_int) !Array {
    const ins = [_][*:0]const u8{ "act_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "bg4_map", "inds", "scores" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try w2_simd_kernel.get(layer.fast6, layer.table, "mlxserve_nemochonk_bg4_w2_simd", &ins, &outs, BG4_W2_SIMD_SOURCE, BG4_HEADER_SOURCE);
    const dt = mlx.mlx_array_dtype(act_rot);
    const n: c_int = @intCast(layer.latent_dim);
    const k: c_int = @intCast(layer.inter_dim);
    const e_sgs: c_int = @min(topk, 5);
    const w2_rows: c_int = if (rows <= 2) 2 else 4;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + w2_rows - 1, w2_rows) * e_sgs * 32, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, e_sgs * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_HI", layer.w2.hi.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_LO", layer.w2.lo.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", @intCast(layer.num_experts)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_HI", @intCast(layer.n_hi)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_LO", @intCast(layer.n_lo)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_SGS", e_sgs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W2_ROWS", w2_rows));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, layer.table, [_]Array{
        act_rot,            layer.w2.hi.stream, layer.w2.hi.scale,
        layer.w2.lo.stream, layer.w2.lo.scale,  layer.map,
        inds_u32,           weights_f32,
    }, s, &out);
    return out[0];
}

// ── Prefill Batched SIMD + M5/M6 NAX Planning & Dispatch ──

const Tile = extern struct { expert: u32, first: u32, live: u32 };

const PrefillPlan = struct {
    src: []u32,
    inverse: []u32,
    slots: []u32,
    tiles_hi: []Tile,
    tiles_lo: []Tile,
    max_hi_tile: u32,
    max_lo_tile: u32,
    ends: [4]usize, // [hi_small, hi_nax, lo_small, lo_nax]

    fn rowWidths(self: *const PrefillPlan, a: std.mem.Allocator, part: usize, spans: []const Span, slot_base: u32) ![]u32 {
        const start = if (part == 0) 0 else self.ends[part - 1];
        const slots = self.slots[start..self.ends[part]];
        const u = try a.alloc(u32, slots.len);
        for (slots, u) |local, *w| w.* = spans[slot_base + local].width;
        return u;
    }

    fn build(
        arena: std.mem.Allocator,
        map: []const i32,
        n_hi: u32,
        ids: []const u32,
        topk: u32,
        nax_thresh: usize,
        tile_m: usize,
    ) !PrefillPlan {
        const e_cnt = map.len;
        const counts = try arena.alloc(usize, e_cnt);
        @memset(counts, 0);
        const by_slot = try arena.alloc(usize, e_cnt);
        @memset(by_slot, e_cnt);
        for (map, 0..) |v, e| {
            if (v < 0 or @as(usize, @intCast(v)) >= e_cnt) return error.Bg4BadMap;
            by_slot[@intCast(v)] = e;
        }
        for (ids, 0..) |e, pos_i| {
            if (e >= e_cnt) {
                std.log.err(
                    "nemochonk bg4_v3: bad expert id rows={d} topk={d} first_bad_pos={d} first_bad_e={d} (0x{x}) e_cnt={d}",
                    .{ ids.len / topk, topk, pos_i, e, e, e_cnt },
                );
                return error.Bg4BadExpert;
            }
            counts[e] += 1;
        }

        const next = try arena.alloc(usize, e_cnt);
        const src = try arena.alloc(u32, ids.len);
        const inverse = try arena.alloc(u32, ids.len);
        const slots = try arena.alloc(u32, ids.len);
        const tiles_hi = try arena.alloc(Tile, e_cnt + ids.len / tile_m + 1);
        const tiles_lo = try arena.alloc(Tile, e_cnt + ids.len / tile_m + 1);

        var ends: [4]usize = undefined;
        var nt_hi: usize = 0;
        var nt_lo: usize = 0;
        var max_hi_tile: u32 = 0;
        var max_lo_tile: u32 = 0;
        var pos: usize = 0;

        for (0..4) |part| {
            const start = pos;
            for (0..e_cnt) |slot_idx| {
                const e = by_slot[slot_idx];
                if (e == e_cnt) continue;
                const count = counts[e];
                if (count == 0) continue;
                const is_hi = slot_idx < n_hi;
                const is_nax = nax_thresh > 0 and count >= nax_thresh;
                const which: usize = if (is_hi)
                    (if (is_nax) 1 else 0)
                else
                    (if (is_nax) 3 else 2);
                if (which != part) continue;
                const local_slot: u32 = if (is_hi) @intCast(slot_idx) else @intCast(slot_idx - n_hi);
                next[e] = pos;
                @memset(slots[pos..][0..count], local_slot);
                if (part == 1 or part == 3) {
                    const tdst = if (part == 1) tiles_hi else tiles_lo;
                    const tcnt = if (part == 1) &nt_hi else &nt_lo;
                    const tmax = if (part == 1) &max_hi_tile else &max_lo_tile;
                    var off: usize = 0;
                    while (off < count) : (off += tile_m) {
                        const live: u32 = @intCast(@min(tile_m, count - off));
                        tdst[tcnt.*] = .{
                            .expert = local_slot,
                            .first = @intCast(pos - start + off),
                            .live = live,
                        };
                        tcnt.* += 1;
                        if (live > tmax.*) tmax.* = live;
                    }
                }
                pos += count;
            }
            ends[part] = pos;
        }

        for (ids, 0..) |e, p| {
            const dst = next[e];
            src[dst] = @intCast(p / topk);
            inverse[p] = @intCast(dst);
            next[e] = dst + 1;
        }
        return .{
            .src = src,
            .inverse = inverse,
            .slots = slots,
            .tiles_hi = tiles_hi[0..nt_hi],
            .tiles_lo = tiles_lo[0..nt_lo],
            .max_hi_tile = max_hi_tile,
            .max_lo_tile = max_lo_tile,
            .ends = ends,
        };
    }
};

fn batchWidth(count: usize) usize {
    for ([_]usize{ 2, 4, 8, 16 }) |w| if (count <= w) return w;
    return 32;
}

const Groups = struct {
    data: []u32,
    width: usize,
    n_groups: usize,

    fn fromSortedSlots(arena: std.mem.Allocator, slots: []const u32) !Groups {
        var max_count: usize = 1;
        var runs: usize = 0;
        var i: usize = 0;
        while (i < slots.len) {
            const first = i;
            while (i < slots.len and slots[i] == slots[first]) i += 1;
            const c = i - first;
            max_count = @max(max_count, c);
            runs += (c + 31) / 32;
        }
        const width = batchWidth(max_count);
        const data = try arena.alloc(u32, runs * (width + 2));
        @memset(data, 0);
        i = 0;
        var cursor: usize = 0;
        var ng: usize = 0;
        while (i < slots.len) : (cursor += width + 2) {
            const first = i;
            data[cursor] = slots[i];
            while (i < slots.len and slots[i] == slots[first] and i - first < width) : (i += 1) {
                data[cursor + 2 + (i - first)] = @intCast(i);
            }
            data[cursor + 1] = @intCast(i - first);
            ng += 1;
        }
        return .{ .data = data, .width = width, .n_groups = ng };
    }
};

fn launchQmvBatch(
    s: Stream,
    fast6: bool,
    x: Array,
    bank: *const BankProj,
    groups: Groups,
    src_rows: Array,
    use_src: bool,
    m_out: c_int,
    n: c_int,
    k: c_int,
) !Array {
    const ins = [_][*:0]const u8{ "x", "stream", "srow", "groups", "src_rows" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try qmv_batch_kernel.get(fast6, bank.table, "mlxserve_nemochonk_bg4_qmv_batch", &ins, &outs, BG4_QMV_BATCH_SOURCE, BG4_HEADER_SOURCE);
    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    const dt = mlx.mlx_array_dtype(xc);
    const grp_arr = mlx.mlx_array_new_data(groups.data.ptr, &[_]c_int{@intCast(groups.data.len)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(grp_arr);
    const src_arg = if (use_src) src_rows else grp_arr;

    const rows_per_tg = qmvRowsPerTg(bank.rate, k, n, fast6);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try bank.configure(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + rows_per_tg - 1, rows_per_tg) * 128, @intCast(groups.n_groups), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_out, n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE", bank.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", @intCast(groups.width)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USE_SRC", @intFromBool(use_src)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NBANK", @intCast(bank.count)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_TG", rows_per_tg));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, bank.table, [_]Array{ xc, bank.stream, bank.scale, grp_arr, src_arg }, s, &out);
    return out[0];
}

const QuantOut = struct { xq: Array, ascale: Array };

fn launchRhtQuant(
    s: Stream,
    x: Array,
    signs: Array,
    row_widths: Array,
    src_rows: Array,
    use_src: bool,
    m_live: c_int,
    k: c_int,
    rot: u32,
    act: bool,
    clamp_scale: f32,
) !QuantOut {
    const ins = [_][*:0]const u8{ "x", "signs", "src_rows", "params", "meta" };
    const outs = [_][*:0]const u8{ "xq", "ascale" };
    const kernel = try rht_quant_kernel.get(false, row_widths, "mlxserve_nemochonk_bg4_rht_quant", &ins, &outs, BG4_RHT_QUANT_SOURCE, "");
    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    const dt = mlx.mlx_array_dtype(xc);
    const m_pad: c_int = m_live + 64;
    const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);
    const meta_vals = [_]u32{@intCast(m_live)};
    const m_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(m_arr);
    const src_arg = if (use_src) src_rows else m_arr;

    const nsg: c_int = if (rot == 256 and k >= 2048) 8 else 4;
    const tg: c_int = nsg * 32;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, m_pad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_pad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{m_pad}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROT", @intCast(rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ACT", @intFromBool(act)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USE_SRC", @intFromBool(use_src)));

    var out: [2]Array = undefined;
    try runWithTable(kernel, cfg, row_widths, [_]Array{ xc, signs, src_arg, p_arr, m_arr }, s, &out);
    return .{ .xq = out[0], .ascale = out[1] };
}

fn launchNaxQmm(
    s: Stream,
    fast6: bool,
    xq: Array,
    ascale: Array,
    bank: *const BankProj,
    tiles: []const Tile,
    max_live: u32,
    m_out: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
) !Array {
    const ins = [_][*:0]const u8{ "xq", "stream", "srow", "ascale", "tiles", "nbank" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try nax_qmm_kernel.get(fast6, bank.table, "mlxserve_nemochonk_bg4_nax_qmm", &ins, &outs, BG4_NAX_QMM_SOURCE, BG4_NAX_HEADER_SOURCE);
    const tile_u32: [*]const u32 = @ptrCast(tiles.ptr);
    const tile_arr = mlx.mlx_array_new_data(tile_u32, &[_]c_int{@intCast(tiles.len * 3)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(tile_arr);
    const nb_val = [_]u32{bank.count};
    const nb_arr = mlx.mlx_array_new_data(&nb_val, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(nb_arr);

    const paired: c_int = if (max_live <= 32) 2 else 0;
    const tg_x: c_int = if (paired == 2) 64 else 128;
    const n_tiles_x: c_int = @divTrunc(n + 63, 64);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try bank.configure(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles_x * tg_x, @intCast(tiles.len), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_out, n }, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE", bank.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAIRED", paired));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, bank.table, [_]Array{ xq, bank.stream, bank.scale, ascale, tile_arr, nb_arr }, s, &out);
    return out[0];
}

const HalfOut = struct { xh: Array, ascale: Array };

fn launchRhtHalf(s: Stream, x: Array, signs: Array, row_widths: Array, rot: u32, act: bool, clamp_scale: f32, pad_rows: c_int) !HalfOut {
    const ins = [_][*:0]const u8{ "x", "signs", "params", "meta" };
    const outs = [_][*:0]const u8{ "xh", "ascale" };
    const kernel = try rht_half_kernel.get(false, row_widths, "mlxserve_nemochonk_bg4_rht_half", &ins, &outs, BG4_RHT_HALF_SOURCE, "");
    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    const sh = mlx.getShape(xc);
    const rows = sh[0];
    const m_out = rows + pad_rows;
    const k = sh[1];
    const dt = mlx.mlx_array_dtype(xc);
    const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);
    const meta_vals = [_]u32{@intCast(rows)};
    const m_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(m_arr);

    const nsg: c_int = if (rot == 256 and k >= 2048) 8 else 4;
    const tg: c_int = nsg * 32;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, m_out, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_out, k }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{m_out}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROT", @intCast(rot)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ACT", @intFromBool(act)));

    var out: [2]Array = undefined;
    try runWithTable(kernel, cfg, row_widths, [_]Array{ xc, signs, p_arr, m_arr }, s, &out);
    return .{ .xh = out[0], .ascale = out[1] };
}

fn launchSimdQmm(
    s: Stream,
    fast6: bool,
    xh: Array,
    ascale: Array,
    bank: *const BankProj,
    tiles: []const Tile,
    src_rows: Array,
    use_src: bool,
    max_live: u32,
    m_out: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
) !Array {
    const ins = [_][*:0]const u8{ "xh", "ascale", "stream", "srow", "tiles", "src_rows", "nbank" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try simd_qmm_kernel.get(fast6, bank.table, "mlxserve_nemochonk_bg4_simd_qmm", &ins, &outs, BG4_SIMD_QMM_SOURCE, BG4_SIMD_QMM_HEADER_SOURCE);
    const tile_u32: [*]const u32 = @ptrCast(tiles.ptr);
    const tile_arr = mlx.mlx_array_new_data(tile_u32, &[_]c_int{@intCast(tiles.len * 3)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(tile_arr);
    const nb_val = [_]u32{bank.count};
    const nb_arr = mlx.mlx_array_new_data(&nb_val, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(nb_arr);
    const src_arg = if (use_src) src_rows else nb_arr;

    const bm: c_int = if (max_live <= 32) 32 else 64;
    const n_tiles_x: c_int = @divTrunc(n + 63, 64);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try bank.configure(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles_x * 128, @intCast(tiles.len), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_out, n }, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE", bank.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USE_SRC", @intFromBool(use_src)));

    var out: [1]Array = undefined;
    try runWithTable(kernel, cfg, bank.table, [_]Array{ xh, ascale, bank.stream, bank.scale, tile_arr, src_arg, nb_arr }, s, &out);
    return out[0];
}

fn launchPrefillReduce(
    s: Stream,
    part_arrs: [4]Array,
    ends: [4]usize,
    inverse: []const u32,
    weights_f32: Array,
    rows: c_int,
    topk: c_int,
    l_dim: c_int,
    out_dt: mlx.mlx_dtype,
) !Array {
    if (prefill_reduce_kernel == null) {
        const ins = [_][*:0]const u8{ "p0", "p1", "p2", "p3", "ends", "inverse", "weights" };
        const outs = [_][*:0]const u8{"out"};
        prefill_reduce_kernel = try makeKernel("mlxserve_nemochonk_bg4_prefill_reduce", &ins, &outs, BG4_PREFILL_REDUCE_SOURCE, "");
    }
    var fallback_arr: Array = .{};
    for (part_arrs) |a| {
        if (a.ctx != null) {
            fallback_arr = a;
            break;
        }
    }
    const p0 = if (part_arrs[0].ctx != null) part_arrs[0] else fallback_arr;
    const p1 = if (part_arrs[1].ctx != null) part_arrs[1] else fallback_arr;
    const p2 = if (part_arrs[2].ctx != null) part_arrs[2] else fallback_arr;
    const p3 = if (part_arrs[3].ctx != null) part_arrs[3] else fallback_arr;

    const end_u32 = [_]u32{ @intCast(ends[0]), @intCast(ends[1]), @intCast(ends[2]), @intCast(ends[3]) };
    const ends_arr = mlx.mlx_array_new_data(&end_u32, &[_]c_int{4}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ends_arr);
    const inv_arr = mlx.mlx_array_new_data(inverse.ptr, &[_]c_int{@intCast(inverse.len)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inv_arr);

    const l4 = @divExact(l_dim, 4);
    const tg_x: c_int = @divTrunc(l4 + 127, 128) * 128;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg_x, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, l_dim }, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "L", l_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));

    var out: [1]Array = undefined;
    try runKernel(prefill_reduce_kernel.?, cfg, &.{ p0, p1, p2, p3, ends_arr, inv_arr, weights_f32 }, s, &out);
    return out[0];
}

fn canUseTiledPrefill(layer: *const Layer) bool {
    if (layer.latent_dim % 128 != 0 or layer.inter_dim % 128 != 0) return false;
    const r1_ok = layer.rot_w1 == 256 or layer.rot_w1 == 1024;
    const r2_ok = layer.rot_w2 == 256 or layer.rot_w2 == 1024;
    return r1_ok and r2_ok;
}

fn canUseNax(layer: *const Layer) bool {
    return device.naxAvailable() and canUseTiledPrefill(layer);
}

const PrefillMode = enum { qmv_only, simd_qmm, nax_qmm };

fn forwardPrefillGpu(
    s: Stream,
    layer: *const Layer,
    latent: Array,
    inds_u32: Array,
    weights_f32: Array,
    clamp_scale: f32,
    mode: PrefillMode,
    tile_thresh: usize,
    tile_m: usize,
) !Array {
    const sh = mlx.getShape(latent);
    const rows = sh[0];
    const dt = mlx.mlx_array_dtype(latent);
    const topk = mlx.getShape(inds_u32)[1];
    const total_pairs: usize = @intCast(rows * topk);
    const l_dim: c_int = @intCast(layer.latent_dim);
    const u_dim: c_int = @intCast(layer.inter_dim);

    var inds_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_flat);
    try mlx.check(mlx.mlx_reshape(&inds_flat, inds_u32, &[_]c_int{@intCast(total_pairs)}, 1, s));
    const inds_c = try ensureContig(inds_flat, s);
    defer _ = mlx.mlx_array_free(inds_c);
    try mlx.check(mlx.mlx_array_eval(inds_c));
    const id_ptr = mlx.mlx_array_data_uint32(inds_c) orelse {
        std.log.err(
            "nemochonk bg4_v3: bad expert id (null id_ptr) rows={d} topk={d} total_pairs={d} e_cnt={d}",
            .{ rows, topk, total_pairs, layer.num_experts },
        );
        return error.Bg4BadExpert;
    };

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const thresh: usize = if (mode == .qmv_only) 0 else tile_thresh;
    const plan = try PrefillPlan.build(aa, layer.map_host, layer.n_hi, id_ptr[0..total_pairs], @intCast(topk), thresh, tile_m);

    const has_small = plan.ends[0] > 0 or (plan.ends[2] > plan.ends[1]);
    const has_tiled = (plan.ends[1] > plan.ends[0]) or (plan.ends[3] > plan.ends[2]);

    var x_rot: Array = .{};
    defer if (x_rot.ctx != null) {
        _ = mlx.mlx_array_free(x_rot);
    };
    if (has_small) {
        x_rot = try launchRht(s, latent, layer.sign_w1, .{}, layer.rot_w1, false, clamp_scale);
    }

    var x_half: HalfOut = .{ .xh = .{}, .ascale = .{} };
    defer if (x_half.xh.ctx != null) {
        _ = mlx.mlx_array_free(x_half.xh);
    };
    defer if (x_half.ascale.ctx != null) {
        _ = mlx.mlx_array_free(x_half.ascale);
    };
    if (has_tiled and mode == .simd_qmm) {
        x_half = try launchRhtHalf(s, latent, layer.sign_w1, .{}, layer.rot_w1, false, clamp_scale, 0);
    }

    var part_arrs: [4]Array = .{ .{}, .{}, .{}, .{} };
    defer for (part_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };

    var prev: usize = 0;
    for (0..4) |part| {
        const end = plan.ends[part];
        const count = end - prev;
        defer prev = end;
        if (count == 0) continue;

        const is_hi = (part == 0 or part == 1);
        const is_tiled = (part == 1 or part == 3);
        const b1 = if (is_hi) &layer.w1.hi else &layer.w1.lo;
        const b2 = if (is_hi) &layer.w2.hi else &layer.w2.lo;
        const m_part: c_int = @intCast(count);
        const src_arr = mlx.mlx_array_new_data(plan.src[prev..end].ptr, &[_]c_int{m_part}, 1, .uint32);
        defer _ = mlx.mlx_array_free(src_arr);

        // RHT precedes W2 and the tiled paths compute a scale across each live row.
        var row_widths: Array = .{};
        if (layer.spans.len != 0) {
            const u = try plan.rowWidths(aa, part, layer.spans, b1.slot_base);
            row_widths = mlx.mlx_array_new_data(u.ptr, &[_]c_int{m_part}, 1, .uint32);
            if (row_widths.ctx == null) return error.Bg4BadTensor;
        }
        defer if (row_widths.ctx != null) {
            _ = mlx.mlx_array_free(row_widths);
        };

        if (!is_tiled) {
            const grp = try Groups.fromSortedSlots(aa, plan.slots[prev..end]);
            const h1 = try launchQmvBatch(s, layer.fast6, x_rot, b1, grp, src_arr, true, m_part, u_dim, l_dim);
            defer _ = mlx.mlx_array_free(h1);
            const act_rot = try launchRht(s, h1, layer.sign_w2, row_widths, layer.rot_w2, true, clamp_scale);
            defer _ = mlx.mlx_array_free(act_rot);
            part_arrs[part] = try launchQmvBatch(s, layer.fast6, act_rot, b2, grp, src_arr, false, m_part, l_dim, u_dim);
        } else if (mode == .simd_qmm) {
            const tiles = if (is_hi) plan.tiles_hi else plan.tiles_lo;
            const max_live = if (is_hi) plan.max_hi_tile else plan.max_lo_tile;
            const h1 = try launchSimdQmm(s, layer.fast6, x_half.xh, x_half.ascale, b1, tiles, src_arr, true, max_live, m_part, u_dim, l_dim, dt);
            defer _ = mlx.mlx_array_free(h1);
            const act_h = try launchRhtHalf(s, h1, layer.sign_w2, row_widths, layer.rot_w2, true, clamp_scale, 64);
            defer _ = mlx.mlx_array_free(act_h.xh);
            defer _ = mlx.mlx_array_free(act_h.ascale);
            part_arrs[part] = try launchSimdQmm(s, layer.fast6, act_h.xh, act_h.ascale, b2, tiles, src_arr, false, max_live, m_part, l_dim, u_dim, dt);
        } else {
            const tiles = if (is_hi) plan.tiles_hi else plan.tiles_lo;
            const max_live = if (is_hi) plan.max_hi_tile else plan.max_lo_tile;
            const q1 = try launchRhtQuant(s, latent, layer.sign_w1, .{}, src_arr, true, m_part, l_dim, layer.rot_w1, false, clamp_scale);
            defer _ = mlx.mlx_array_free(q1.xq);
            defer _ = mlx.mlx_array_free(q1.ascale);
            const h1 = try launchNaxQmm(s, layer.fast6, q1.xq, q1.ascale, b1, tiles, max_live, m_part, u_dim, l_dim, dt);
            defer _ = mlx.mlx_array_free(h1);
            const q2 = try launchRhtQuant(s, h1, layer.sign_w2, row_widths, src_arr, false, m_part, u_dim, layer.rot_w2, true, clamp_scale);
            defer _ = mlx.mlx_array_free(q2.xq);
            defer _ = mlx.mlx_array_free(q2.ascale);
            part_arrs[part] = try launchNaxQmm(s, layer.fast6, q2.xq, q2.ascale, b2, tiles, max_live, m_part, l_dim, u_dim, dt);
        }
    }

    if (@rem(l_dim, 4) == 0) {
        return launchPrefillReduce(s, part_arrs, plan.ends, plan.inverse, weights_f32, rows, topk, l_dim, dt);
    }

    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    for (part_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(parts, a);
    }
    var sorted_y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_y);
    if (mlx.mlx_vector_array_size(parts) == 1) {
        try mlx.check(mlx.mlx_vector_array_get(&sorted_y, parts, 0));
    } else {
        try mlx.check(mlx.mlx_concatenate_axis(&sorted_y, parts, 0, s));
    }
    const inv_arr = mlx.mlx_array_new_data(plan.inverse.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inv_arr);
    var uns = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uns);
    try mlx.check(mlx.mlx_take_axis(&uns, sorted_y, inv_arr, 0, s));
    var y3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y3);
    try mlx.check(mlx.mlx_reshape(&y3, uns, &[_]c_int{ rows, topk, l_dim }, 3, s));
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y3, .float32, s));
    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, weights_f32, &[_]c_int{ rows, topk, 1 }, 3, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, yf, w3, s));
    var summed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(summed);
    try mlx.check(mlx.mlx_sum_axis(&summed, prod, 1, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, summed, dt, s));
    return out;
}

// ── Exact CPU Fallback (conformance / non-GPU / tiny widths) ──

fn roundToDtype(v: f32, dt: mlx.mlx_dtype) f32 {
    if (dt == .bfloat16) {
        const u: u32 = @bitCast(v);
        if ((u & 0x7F800000) == 0x7F800000) return v;
        const lsb = (u >> 16) & 1;
        const r = u +% (0x7FFF + lsb);
        return @bitCast(r & 0xFFFF0000);
    }
    if (dt == .float16) return @floatCast(@as(f16, @floatCast(v)));
    return v;
}

pub fn fwhtCpu(dst: []f32, src: []const f32, sign: []const f32, block: usize) void {
    const k = src.len;
    for (0..k) |i| dst[i] = src[i] * sign[i];
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(block)));
    var base: usize = 0;
    while (base < k) : (base += block) {
        var h: usize = 1;
        while (h < block) : (h *= 2) {
            var i: usize = 0;
            while (i < block) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = dst[base + i + j];
                    const b = dst[base + i + j + h];
                    dst[base + i + j] = a + b;
                    dst[base + i + j + h] = a - b;
                }
            }
        }
        for (0..block) |i| dst[base + i] *= scale;
    }
}

fn bg4MatvecCpu(
    stream_all: []const u32,
    scale_all: []const f32,
    expert: usize,
    n: usize,
    k: usize,
    rate: u8,
    x_rot: []const f32,
    out: []f32,
    dt: mlx.mlx_dtype,
) void {
    const sw = coarseWords(k, rate);
    const rw = rowWords(k, rate);
    const unit = rateUnit(rate);
    const groups = k / 4;
    for (0..n) |ni| {
        const row_idx = expert * n + ni;
        const row = stream_all[row_idx * rw ..][0..rw];
        var acc: f32 = 0.0;
        for (0..groups) |g| {
            const q = decodeI8At(row, sw, g, rate);
            inline for (0..4) |lane| {
                acc += @as(f32, @floatFromInt(q[lane])) * x_rot[g * 4 + lane];
            }
        }
        out[ni] = roundToDtype(acc * (scale_all[row_idx] * unit), dt);
    }
}

fn evalAsF32(s: Stream, a: Array) !Array {
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    const c = try ensureContig(f, s);
    _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_array_eval(c));
    return c;
}

pub fn forwardCpu(
    s: Stream,
    layer: *const Layer,
    latent: Array,
    inds_u32: Array,
    weights_f32: Array,
    clamp_scale: f32,
) !Array {
    const sh = mlx.getShape(latent);
    const rows: usize = @intCast(sh[0]);
    const dt = mlx.mlx_array_dtype(latent);
    const topk: usize = @intCast(mlx.getShape(inds_u32)[1]);
    const l_dim: usize = layer.latent_dim;
    const u_dim: usize = layer.inter_dim;

    const lat_f = try evalAsF32(s, latent);
    defer _ = mlx.mlx_array_free(lat_f);
    const lat_p = mlx.mlx_array_data_float32(lat_f).?;

    const ind_c = try ensureContig(inds_u32, s);
    defer _ = mlx.mlx_array_free(ind_c);
    try mlx.check(mlx.mlx_array_eval(ind_c));
    const ind_p = mlx.mlx_array_data_uint32(ind_c).?;

    const wt_f = try evalAsF32(s, weights_f32);
    defer _ = mlx.mlx_array_free(wt_f);
    const wt_p = mlx.mlx_array_data_float32(wt_f).?;

    try mlx.check(mlx.mlx_array_eval(layer.sign_w1));
    try mlx.check(mlx.mlx_array_eval(layer.sign_w2));
    const s1_p = mlx.mlx_array_data_float32(layer.sign_w1).?[0..l_dim];
    const s2_p = mlx.mlx_array_data_float32(layer.sign_w2).?[0..u_dim];

    const hi_w1_st = try ensureContig(layer.w1.hi.stream, s);
    defer _ = mlx.mlx_array_free(hi_w1_st);
    try mlx.check(mlx.mlx_array_eval(hi_w1_st));
    const hi_w1_sc = try evalAsF32(s, layer.w1.hi.scale);
    defer _ = mlx.mlx_array_free(hi_w1_sc);

    const lo_w1_st = try ensureContig(layer.w1.lo.stream, s);
    defer _ = mlx.mlx_array_free(lo_w1_st);
    try mlx.check(mlx.mlx_array_eval(lo_w1_st));
    const lo_w1_sc = try evalAsF32(s, layer.w1.lo.scale);
    defer _ = mlx.mlx_array_free(lo_w1_sc);

    const hi_w2_st = try ensureContig(layer.w2.hi.stream, s);
    defer _ = mlx.mlx_array_free(hi_w2_st);
    try mlx.check(mlx.mlx_array_eval(hi_w2_st));
    const hi_w2_sc = try evalAsF32(s, layer.w2.hi.scale);
    defer _ = mlx.mlx_array_free(hi_w2_sc);

    const lo_w2_st = try ensureContig(layer.w2.lo.stream, s);
    defer _ = mlx.mlx_array_free(lo_w2_st);
    try mlx.check(mlx.mlx_array_eval(lo_w2_st));
    const lo_w2_sc = try evalAsF32(s, layer.w2.lo.scale);
    defer _ = mlx.mlx_array_free(lo_w2_sc);

    const hi_w1_st_s = mlx.mlx_array_data_uint32(hi_w1_st).?[0..mlx.mlx_array_size(hi_w1_st)];
    const hi_w1_sc_s = mlx.mlx_array_data_float32(hi_w1_sc).?[0..mlx.mlx_array_size(hi_w1_sc)];
    const lo_w1_st_s = mlx.mlx_array_data_uint32(lo_w1_st).?[0..mlx.mlx_array_size(lo_w1_st)];
    const lo_w1_sc_s = mlx.mlx_array_data_float32(lo_w1_sc).?[0..mlx.mlx_array_size(lo_w1_sc)];

    const hi_w2_st_s = mlx.mlx_array_data_uint32(hi_w2_st).?[0..mlx.mlx_array_size(hi_w2_st)];
    const hi_w2_sc_s = mlx.mlx_array_data_float32(hi_w2_sc).?[0..mlx.mlx_array_size(hi_w2_sc)];
    const lo_w2_st_s = mlx.mlx_array_data_uint32(lo_w2_st).?[0..mlx.mlx_array_size(lo_w2_st)];
    const lo_w2_sc_s = mlx.mlx_array_data_float32(lo_w2_sc).?[0..mlx.mlx_array_size(lo_w2_sc)];

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const x_rot = try aa.alloc(f32, l_dim);
    const h1 = try aa.alloc(f32, u_dim);
    const act = try aa.alloc(f32, u_dim);
    const act_rot = try aa.alloc(f32, u_dim);
    const h2 = try aa.alloc(f32, l_dim);
    const out_buf = try aa.alloc(f32, rows * l_dim);
    @memset(out_buf, 0.0);

    const inv_clamp: f32 = 1.0 / clamp_scale;
    for (0..rows) |r| {
        fwhtCpu(x_rot, lat_p[r * l_dim ..][0..l_dim], s1_p, layer.rot_w1);
        for (x_rot) |*v| v.* = roundToDtype(v.*, dt);

        for (0..topk) |k| {
            const pair = r * topk + k;
            const eid = ind_p[pair];
            if (eid >= layer.num_experts) {
                std.log.err(
                    "nemochonk bg4_v3: bad expert id (cpu) rows={d} topk={d} first_bad_pos={d} first_bad_e={d} (0x{x}) e_cnt={d}",
                    .{ rows, topk, pair, eid, eid, layer.num_experts },
                );
                return error.Bg4BadExpert;
            }
            const slot: u32 = @intCast(layer.map_host[eid]);
            const is_hi = slot < layer.n_hi;
            const le: usize = if (is_hi) slot else slot - layer.n_hi;

            const u = if (layer.spans.len == 0) u_dim else layer.spans[slot].width;
            const prefix = if (layer.spans.len == 0) le * u_dim else layer.spans[slot].prefix;
            const rate1 = if (is_hi) layer.w1.hi.rate else layer.w1.lo.rate;
            const st1 = if (is_hi) hi_w1_st_s else lo_w1_st_s;
            const sc1 = if (is_hi) hi_w1_sc_s else lo_w1_sc_s;
            bg4MatvecCpu(st1[prefix * rowWords(l_dim, rate1) ..], sc1[prefix..], 0, u, l_dim, rate1, x_rot, h1[0..u], dt);
            for (h1[0..u], act[0..u]) |v, *a| {
                const z = v * inv_clamp;
                const th: f32 = if (z > 20.0) 1.0 else if (z < -20.0) -1.0 else std.math.tanh(z);
                const c_val = roundToDtype(clamp_scale * th, dt);
                const rv = if (c_val > 0.0 or std.math.isNan(c_val)) c_val else 0.0;
                a.* = roundToDtype(rv * rv, dt);
            }
            fwhtCpu(act_rot[0..u], act[0..u], s2_p[0..u], layer.rot_w2);
            for (act_rot[0..u]) |*v| v.* = roundToDtype(v.*, dt);

            const rate2 = if (is_hi) layer.w2.hi.rate else layer.w2.lo.rate;
            const st2 = if (is_hi) hi_w2_st_s else lo_w2_st_s;
            const sc2 = if (is_hi) hi_w2_sc_s else lo_w2_sc_s;
            bg4MatvecCpu(st2[prefix * rowWords(l_dim, rate2) ..], sc2[le * l_dim ..], 0, l_dim, u, rate2, act_rot[0..u], h2, dt);
            const wt = wt_p[pair];
            for (0..l_dim) |d| out_buf[r * l_dim + d] += wt * h2[d];
        }
    }

    const out_f = mlx.mlx_array_new_data(out_buf.ptr, &[_]c_int{ @intCast(rows), @intCast(l_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(out_f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, out_f, dt, s));
    return out;
}

/// Public entry point for NemoChonk BG4v3 routed expert forward pass.
/// Computes weighted sum over `topk` routed experts in `[R, L]` with exact `clamped_relu2(round_mid=1)`.
pub fn forward(
    s: Stream,
    layer: *const Layer,
    latent: Array, // [R, L]
    inds: Array, // [R, TOPK] u32/i32
    weights: Array, // [R, TOPK] f32
    clamp_scale: f32,
) !Array {
    const dt = mlx.mlx_array_dtype(latent);
    const sh = mlx.getShape(latent);
    const rows = sh[0];
    const topk = mlx.getShape(inds)[1];

    var inds_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u32);
    if (mlx.mlx_array_dtype(inds) == .uint32) {
        try mlx.check(mlx.mlx_contiguous(&inds_u32, inds, false, s));
    } else {
        var casted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(casted);
        try mlx.check(mlx.mlx_astype(&casted, inds, .uint32, s));
        try mlx.check(mlx.mlx_contiguous(&inds_u32, casted, false, s));
    }

    var wts_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wts_f32);
    if (mlx.mlx_array_dtype(weights) == .float32) {
        try mlx.check(mlx.mlx_contiguous(&wts_f32, weights, false, s));
    } else {
        var casted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(casted);
        try mlx.check(mlx.mlx_astype(&casted, weights, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&wts_f32, casted, false, s));
    }

    const rht_gpu_ok = (layer.rot_w1 == 64 or layer.rot_w1 == 128 or layer.rot_w1 == 256 or layer.rot_w1 == 1024) and
        (layer.rot_w2 == 64 or layer.rot_w2 == 128 or layer.rot_w2 == 256 or layer.rot_w2 == 1024);
    const dt_gpu_ok = dt == .bfloat16 or dt == .float16 or dt == .float32;

    if (!mlx.streamIsGpu(s) or !rht_gpu_ok or !dt_gpu_ok) {
        return forwardCpu(s, layer, latent, inds_u32, wts_f32, clamp_scale);
    }

    // Zero-sync GPU-grouped decode starts at three rows and batches up to four tokens per expert.
    if (bg4_decode.canUseGroupedDecode(layer, rows, topk)) {
        traceKsc6(layer, rows, "grouped");
        return bg4_decode.forwardGroupedDecode(s, layer, latent, inds_u32, wts_f32, rows, topk, clamp_scale);
    }

    // Fast zero-sort SIMD path for solo decode (R=1) and non-grouped small batches (R <= 16).
    if (rows <= 16 or rows * topk < 64) {
        const fused = try useFusedW1(layer);
        const x_rot = try launchRht(s, latent, layer.sign_w1, .{}, layer.rot_w1, false, clamp_scale);
        defer _ = mlx.mlx_array_free(x_rot);
        if (fused) {
            traceKsc6(layer, rows, "fused");
            const act_rot = try bg4_decode.launchW1GroupedRht256(s, layer, x_rot, inds_u32, null, rows, topk, 1, clamp_scale);
            defer _ = mlx.mlx_array_free(act_rot);
            return launchW2Simd(s, layer, act_rot, inds_u32, wts_f32, rows, topk);
        }
        traceKsc6(layer, rows, "simd");
        const h1 = try launchW1Simd(s, layer, x_rot, inds_u32, rows, topk);
        defer _ = mlx.mlx_array_free(h1);
        const act_rot = try launchRht(s, h1, layer.sign_w2, .{}, layer.rot_w2, true, clamp_scale);
        defer _ = mlx.mlx_array_free(act_rot);
        return launchW2Simd(s, layer, act_rot, inds_u32, wts_f32, rows, topk);
    }

    // Wide prefill path: sorted 2-tier dispatch using M5/M6 NAX GEMM (when available) or universal
    // M1-M5+ simdgroup_half8x8 tiled GEMM (on non-NAX GPUs / fallback), plus batched SIMD tails.
    const mode: PrefillMode = if (canUseNax(layer)) .nax_qmm else if (canUseTiledPrefill(layer)) .simd_qmm else .qmv_only;
    // Cap simd_qmm tile_m to 32 on <=1024-row chunks (e.g., 512-tok M1-M4 prefill) so one hot
    // expert does not force BM=64 register pressure and zero-padded MMA across all ~460 small tiles.
    const tile_m: usize = if (mode == .simd_qmm and rows <= 1024) 32 else 64;
    traceKsc6(layer, rows, @tagName(mode));
    return forwardPrefillGpu(s, layer, latent, inds_u32, wts_f32, clamp_scale, mode, 4, tile_m);
}

// ── tests ──

const testing = std.testing;

fn makeSynthLayer(
    a: std.mem.Allocator,
    seed: u64,
    num_experts: u32,
    n_hi: u32,
    l_dim: u32,
    u_dim: u32,
    rot_w1: u32,
    rot_w2: u32,
    r_hi_w1: u8,
    r_hi_w2: u8,
    r_lo_w1: u8,
    r_lo_w2: u8,
    owned: *std.ArrayList(Array),
) !Layer {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n_lo = num_experts - n_hi;

    const map_host = try gpa.alloc(i32, num_experts);
    errdefer gpa.free(map_host);
    // Reversed permutation exercises non-trivial bg4_map lookup.
    for (0..num_experts) |e| map_host[e] = @intCast(num_experts - 1 - e);
    const map_raw = mlx.mlx_array_new_data(map_host.ptr, &[_]c_int{@intCast(num_experts)}, 1, .int32);
    defer _ = mlx.mlx_array_free(map_raw);
    const map_arr = try keepArray(owned, map_raw);

    const s1 = try a.alloc(f32, l_dim);
    defer a.free(s1);
    for (s1) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
    const s1_raw = mlx.mlx_array_new_data(s1.ptr, &[_]c_int{@intCast(l_dim)}, 1, .float32);
    defer _ = mlx.mlx_array_free(s1_raw);
    const sign_w1 = try keepArray(owned, s1_raw);

    const s2 = try a.alloc(f32, u_dim);
    defer a.free(s2);
    for (s2) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
    const s2_raw = mlx.mlx_array_new_data(s2.ptr, &[_]c_int{@intCast(u_dim)}, 1, .float32);
    defer _ = mlx.mlx_array_free(s2_raw);
    const sign_w2 = try keepArray(owned, s2_raw);

    const makeBank = struct {
        fn build(al: std.mem.Allocator, r: std.Random, ow: *std.ArrayList(Array), cnt: u32, n: u32, k: u32, rate: u8) !BankProj {
            const rw = rowWords(k, rate);
            const st = try al.alloc(u32, @as(usize, cnt) * n * rw);
            defer al.free(st);
            for (st) |*v| v.* = r.int(u32);
            const sc = try al.alloc(f16, @as(usize, cnt) * n);
            defer al.free(sc);
            for (sc) |*v| v.* = @floatCast(0.02 + r.float(f32) * 0.04);
            const st_a = mlx.mlx_array_new_data(st.ptr, &[_]c_int{ @intCast(cnt), @intCast(n), @intCast(rw) }, 3, .uint32);
            defer _ = mlx.mlx_array_free(st_a);
            const sc_a = mlx.mlx_array_new_data(sc.ptr, &[_]c_int{ @intCast(cnt), @intCast(n) }, 2, .float16);
            defer _ = mlx.mlx_array_free(sc_a);
            return .{
                .stream = try keepArray(ow, st_a),
                .scale = try keepArray(ow, sc_a),
                .count = cnt,
                .rate = rate,
            };
        }
    }.build;

    const hi_w1 = try makeBank(a, rng, owned, n_hi, u_dim, l_dim, r_hi_w1);
    const hi_w2 = try makeBank(a, rng, owned, n_hi, l_dim, u_dim, r_hi_w2);
    const lo_w1 = if (n_lo > 0) try makeBank(a, rng, owned, n_lo, u_dim, l_dim, r_lo_w1) else BankProj{
        .stream = hi_w1.stream,
        .scale = hi_w1.scale,
        .count = 0,
        .rate = hi_w1.rate,
    };
    const lo_w2 = if (n_lo > 0) try makeBank(a, rng, owned, n_lo, l_dim, u_dim, r_lo_w2) else BankProj{
        .stream = hi_w2.stream,
        .scale = hi_w2.scale,
        .count = 0,
        .rate = hi_w2.rate,
    };

    return .{
        .w1 = .{ .hi = hi_w1, .lo = lo_w1 },
        .w2 = .{ .hi = hi_w2, .lo = lo_w2 },
        .sign_w1 = sign_w1,
        .sign_w2 = sign_w2,
        .map = map_arr,
        .map_host = map_host,
        .num_experts = num_experts,
        .n_hi = n_hi,
        .n_lo = n_lo,
        .latent_dim = l_dim,
        .inter_dim = u_dim,
        .fast6 = ksc6Mode(l_dim, u_dim, false).fast,
        .rot_w1 = rot_w1,
        .rot_w2 = rot_w2,
    };
}

fn freeOwned(owned: *std.ArrayList(Array)) void {
    for (owned.items) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    }
    owned.deinit(gpa);
}

fn maxAbsDiff(s: Stream, a: Array, b: Array) !struct { max_abs: f32, max_ref: f32 } {
    const af = try evalAsF32(s, a);
    defer _ = mlx.mlx_array_free(af);
    const bf = try evalAsF32(s, b);
    defer _ = mlx.mlx_array_free(bf);
    const n = mlx.mlx_array_size(af);
    const ap = mlx.mlx_array_data_float32(af).?;
    const bp = mlx.mlx_array_data_float32(bf).?;
    var md: f32 = 0.0;
    var mr: f32 = 0.0;
    for (0..n) |i| {
        const d = @abs(ap[i] - bp[i]);
        if (d > md) md = d;
        const r = @abs(bp[i]);
        if (r > mr) mr = r;
    }
    return .{ .max_abs = md, .max_ref = mr };
}

test "nemochonk bg4_v3: metadata, map validation, and rowWords match Nano spec" {
    const good_meta = [_]i32{ 3001, 14, 0, 384, 128, 30, 30, 20, 20, 256, 256, 1 };
    const m = try validateMeta(&good_meta, 14, 512, 256, 256);
    try testing.expectEqual(@as(u32, 384), m.n_hi);
    try testing.expectEqual(@as(u32, 128), m.n_lo);
    try testing.expectEqual(@as(u8, 30), m.rate_hi_w1);
    try testing.expectEqual(@as(u8, 20), m.rate_lo_w2);

    // Exact word counts from BG4V3_NANO_64GB_SPEC.md table + fixture_tiny K=64.
    try testing.expectEqual(@as(usize, 36), rowWords(768, 15));
    try testing.expectEqual(@as(usize, 48), rowWords(768, 20));
    try testing.expectEqual(@as(usize, 60), rowWords(768, 25));
    try testing.expectEqual(@as(usize, 72), rowWords(768, 30));
    try testing.expectEqual(@as(usize, 84), rowWords(768, 35));
    try testing.expectEqual(@as(usize, 192), rowWords(4096, 15));
    try testing.expectEqual(@as(usize, 256), rowWords(4096, 20));
    try testing.expectEqual(@as(usize, 320), rowWords(4096, 25));
    try testing.expectEqual(@as(usize, 384), rowWords(4096, 30));
    try testing.expectEqual(@as(usize, 448), rowWords(4096, 35));
    try testing.expectEqual(@as(usize, 3), rowWords(64, 15));
    try testing.expectEqual(@as(usize, 4), rowWords(64, 20));
    try testing.expectEqual(@as(usize, 5), rowWords(64, 25));
    try testing.expectEqual(@as(usize, 6), rowWords(64, 30));
    try testing.expectEqual(@as(usize, 7), rowWords(64, 35));

    const bad_hot = [_]i32{ 3001, 0, 1, 511, 0, 20, 20, 20, 20, 256, 256, 1 };
    try testing.expectError(error.Bg4BadMeta, validateMeta(&bad_hot, 0, 512, 256, 256));
    const bad_map = [_]i32{ 0, 1, 1, 3 };
    try testing.expectError(error.Bg4BadMap, validateMap(&bad_map, 4));
}

test "nemochonk bg4_v3: GPU SIMD decode and batched prefill match exact CPU reference across all rates and 2-tier splits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;

    const Case = struct { e: u32, n_hi: u32, topk: u32, l: u32, u: u32, r1: u32, r2: u32, hw1: u8, hw2: u8, lw1: u8, lw2: u8, rows: u32 };
    const cases = [_]Case{
        // fixture_tiny uniform & 2-tier (K=64/128, RHT-64/128)
        .{ .e = 8, .n_hi = 8, .topk = 2, .l = 64, .u = 128, .r1 = 64, .r2 = 128, .hw1 = 20, .hw2 = 20, .lw1 = 20, .lw2 = 20, .rows = 4 },
        .{ .e = 8, .n_hi = 6, .topk = 2, .l = 64, .u = 128, .r1 = 64, .r2 = 128, .hw1 = 30, .hw2 = 30, .lw1 = 20, .lw2 = 20, .rows = 8 },
        // Real Nano dims: uniform 20/20, uniform 25/30, 2-tier 30/30 + 20/20, and extreme 15/35 + 35/15
        .{ .e = 16, .n_hi = 16, .topk = 10, .l = 768, .u = 4096, .r1 = 256, .r2 = 256, .hw1 = 20, .hw2 = 20, .lw1 = 20, .lw2 = 20, .rows = 1 },
        .{ .e = 16, .n_hi = 10, .topk = 10, .l = 768, .u = 4096, .r1 = 256, .r2 = 256, .hw1 = 30, .hw2 = 30, .lw1 = 20, .lw2 = 20, .rows = 4 },
        .{ .e = 16, .n_hi = 8, .topk = 10, .l = 768, .u = 4096, .r1 = 256, .r2 = 1024, .hw1 = 15, .hw2 = 35, .lw1 = 25, .lw2 = 30, .rows = 2 },
        .{ .e = 8, .n_hi = 8, .topk = 4, .l = 768, .u = 4096, .r1 = 256, .r2 = 256, .hw1 = 25, .hw2 = 15, .lw1 = 25, .lw2 = 15, .rows = 1 },
        .{ .e = 8, .n_hi = 4, .topk = 4, .l = 768, .u = 4096, .r1 = 256, .r2 = 256, .hw1 = 25, .hw2 = 15, .lw1 = 15, .lw2 = 25, .rows = 2 },
        .{ .e = 4, .n_hi = 2, .topk = 4, .l = 768, .u = 1024, .r1 = 256, .r2 = 256, .hw1 = 25, .hw2 = 25, .lw1 = 15, .lw2 = 15, .rows = 3 },
        .{ .e = 4, .n_hi = 2, .topk = 4, .l = 768, .u = 1024, .r1 = 256, .r2 = 1024, .hw1 = 35, .hw2 = 25, .lw1 = 25, .lw2 = 35, .rows = 4 },
        .{ .e = 8, .n_hi = 8, .topk = 2, .l = 1536, .u = 7168, .r1 = 256, .r2 = 256, .hw1 = 25, .hw2 = 15, .lw1 = 25, .lw2 = 15, .rows = 1 },
        .{ .e = 8, .n_hi = 8, .topk = 1, .l = 768, .u = 256, .r1 = 256, .r2 = 256, .hw1 = 25, .hw2 = 15, .lw1 = 25, .lw2 = 15, .rows = 1 },
    };

    for (cases, 0..) |tc, ci| {
        var owned: std.ArrayList(Array) = .empty;
        defer freeOwned(&owned);
        var layer = try makeSynthLayer(a, 0xB6400 + ci, tc.e, tc.n_hi, tc.l, tc.u, tc.r1, tc.r2, tc.hw1, tc.hw2, tc.lw1, tc.lw2, &owned);
        defer layer.deinit();

        var prng = std.Random.DefaultPrng.init(0xD00D + ci);
        const rng = prng.random();
        const x_f = try a.alloc(f32, tc.rows * tc.l);
        defer a.free(x_f);
        for (x_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
        const x_raw = mlx.mlx_array_new_data(x_f.ptr, &[_]c_int{ @intCast(tc.rows), @intCast(tc.l) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_raw);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

        const inds_buf = try a.alloc(u32, tc.rows * tc.topk);
        defer a.free(inds_buf);
        const wts_buf = try a.alloc(f32, tc.rows * tc.topk);
        defer a.free(wts_buf);
        for (0..tc.rows) |r| {
            var wsum: f32 = 0;
            for (0..tc.topk) |k| {
                inds_buf[r * tc.topk + k] = @intCast((r * 3 + k) % tc.e);
                const w = 0.1 + rng.float(f32);
                wts_buf[r * tc.topk + k] = w;
                wsum += w;
            }
            for (0..tc.topk) |k| wts_buf[r * tc.topk + k] *= 3.16 / wsum;
        }
        const inds_a = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(tc.rows), @intCast(tc.topk) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds_a);
        const wts_a = mlx.mlx_array_new_data(wts_buf.ptr, &[_]c_int{ @intCast(tc.rows), @intCast(tc.topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wts_a);

        const y_gpu = try forward(s, &layer, x_bf, inds_a, wts_a, 16.0);
        defer _ = mlx.mlx_array_free(y_gpu);
        const y_cpu = try forwardCpu(s, &layer, x_bf, inds_a, wts_a, 16.0);
        defer _ = mlx.mlx_array_free(y_cpu);

        const diff = try maxAbsDiff(s, y_gpu, y_cpu);
        const tol = @max(@as(f32, 0.05), diff.max_ref * 0.02);
        try testing.expect(diff.max_abs <= tol);

        if (tc.rows == 1 and tc.topk <= 2) {
            const grouped = try bg4_decode.forwardGroupedDecode(s, &layer, x_bf, inds_a, wts_a, 1, @intCast(tc.topk), 16.0);
            defer _ = mlx.mlx_array_free(grouped);
            try testing.expect((try maxAbsDiff(s, grouped, y_cpu)).max_abs <= tol);
        }

        // Also test batched SIMD prefill path (`qmv_only`) directly.
        const y_batch = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .qmv_only, 0, 64);
        defer _ = mlx.mlx_array_free(y_batch);
        const bdiff = try maxAbsDiff(s, y_batch, y_cpu);
        try testing.expect(bdiff.max_abs <= tol);
    }
}

test "nemochonk bg4_v3: M1-M5 simd_qmm prefill matches exact CPU/SIMD reference across all 5 rates and RHT-256/1024" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;

    const rate_pairs = [_][4]u8{
        .{ 20, 20, 20, 20 },
        .{ 30, 30, 20, 20 },
        .{ 25, 30, 15, 35 },
    };
    const rots_w2 = [_]u32{ 256, 1024 };
    const row_counts = [_]u32{ 12, 40, 96 }; // exercises BM=16, BM=32, BM=64 tiles + tail rows

    for (rate_pairs, 0..) |rp, ri| {
        for (rots_w2, 0..) |rw2, wi| {
            var owned: std.ArrayList(Array) = .empty;
            defer freeOwned(&owned);
            const e: u32 = 8;
            const topk: u32 = 4;
            const rows: u32 = row_counts[(ri + wi) % row_counts.len];
            var layer = try makeSynthLayer(a, 0x51D0 + ri * 16 + wi, e, 5, 768, 4096, 256, rw2, rp[0], rp[1], rp[2], rp[3], &owned);
            defer layer.deinit();

            var prng = std.Random.DefaultPrng.init(0x51D1 + ri * 16 + wi);
            const rng = prng.random();
            const x_f = try a.alloc(f32, rows * 768);
            defer a.free(x_f);
            for (x_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.4;
            const x_raw = mlx.mlx_array_new_data(x_f.ptr, &[_]c_int{ @intCast(rows), 768 }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_raw);
            var x_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_bf);
            try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

            const inds_buf = try a.alloc(u32, rows * topk);
            defer a.free(inds_buf);
            const wts_buf = try a.alloc(f32, rows * topk);
            defer a.free(wts_buf);
            for (0..rows) |r| {
                var wsum: f32 = 0;
                for (0..topk) |k| {
                    inds_buf[r * topk + k] = @intCast((r + k) % e);
                    const w = 0.2 + rng.float(f32);
                    wts_buf[r * topk + k] = w;
                    wsum += w;
                }
                for (0..topk) |k| wts_buf[r * topk + k] *= 3.16 / wsum;
            }
            const inds_a = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(rows), @intCast(topk) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(inds_a);
            const wts_a = mlx.mlx_array_new_data(wts_buf.ptr, &[_]c_int{ @intCast(rows), @intCast(topk) }, 2, .float32);
            defer _ = mlx.mlx_array_free(wts_a);

            const y_tiled = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .simd_qmm, 1, 64);
            defer _ = mlx.mlx_array_free(y_tiled);
            const y_ref = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .qmv_only, 0, 64);
            defer _ = mlx.mlx_array_free(y_ref);

            const af = try evalAsF32(s, y_tiled);
            defer _ = mlx.mlx_array_free(af);
            const bf = try evalAsF32(s, y_ref);
            defer _ = mlx.mlx_array_free(bf);
            const n = mlx.mlx_array_size(af);
            const ap = mlx.mlx_array_data_float32(af).?;
            const bp = mlx.mlx_array_data_float32(bf).?;
            var err2: f64 = 0;
            var ref2: f64 = 0;
            for (0..n) |i| {
                const d = @as(f64, ap[i]) - @as(f64, bp[i]);
                err2 += d * d;
                ref2 += @as(f64, bp[i]) * @as(f64, bp[i]);
            }
            const rel_l2 = @sqrt(err2 / @max(ref2, 1e-12));
            try testing.expect(rel_l2 < 1e-3);
        }
    }
}

test "nemochonk bg4_v3: zero-sync GPU-grouped decode (R=2,4,8,16,32) matches exact CPU reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;

    const rows_list = [_]u32{ 2, 4, 8, 16, 32 };
    for (rows_list, 0..) |rows, ri| {
        var owned: std.ArrayList(Array) = .empty;
        defer freeOwned(&owned);
        const e: u32 = 16;
        const topk: u32 = 10;
        const rw1: u8 = if (ri % 2 == 0) 30 else 25;
        const rw2: u8 = if (ri % 2 == 0) 30 else 35;
        const lw1: u8 = if (ri % 2 == 0) 20 else 15;
        const lw2: u8 = if (ri % 2 == 0) 20 else 20;
        var layer = try makeSynthLayer(a, 0x600D + ri, e, 10, 768, 4096, 256, 256, rw1, rw2, lw1, lw2, &owned);
        defer layer.deinit();

        var prng = std.Random.DefaultPrng.init(0x700D + ri);
        const rng = prng.random();
        const x_f = try a.alloc(f32, rows * 768);
        defer a.free(x_f);
        for (x_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;
        const x_raw = mlx.mlx_array_new_data(x_f.ptr, &[_]c_int{ @intCast(rows), 768 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_raw);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

        const inds_buf = try a.alloc(u32, rows * topk);
        defer a.free(inds_buf);
        const wts_buf = try a.alloc(f32, rows * topk);
        defer a.free(wts_buf);
        for (0..rows) |r| {
            var wsum: f32 = 0;
            for (0..topk) |k| {
                // Heavy expert sharing across rows (tests BM chunking when >BM rows hit same expert).
                inds_buf[r * topk + k] = @intCast((k + (r % 3)) % e);
                const w = 0.2 + rng.float(f32);
                wts_buf[r * topk + k] = w;
                wsum += w;
            }
            for (0..topk) |k| wts_buf[r * topk + k] *= 3.16 / wsum;
        }
        const inds_a = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(rows), @intCast(topk) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds_a);
        const wts_a = mlx.mlx_array_new_data(wts_buf.ptr, &[_]c_int{ @intCast(rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wts_a);

        const y_gpu = try forward(s, &layer, x_bf, inds_a, wts_a, 16.0);
        defer _ = mlx.mlx_array_free(y_gpu);
        const y_cpu = try forwardCpu(s, &layer, x_bf, inds_a, wts_a, 16.0);
        defer _ = mlx.mlx_array_free(y_cpu);

        const af = try evalAsF32(s, y_gpu);
        defer _ = mlx.mlx_array_free(af);
        const bf = try evalAsF32(s, y_cpu);
        defer _ = mlx.mlx_array_free(bf);
        const n = mlx.mlx_array_size(af);
        const ap = mlx.mlx_array_data_float32(af).?;
        const bp = mlx.mlx_array_data_float32(bf).?;
        var err2: f64 = 0;
        var ref2: f64 = 0;
        for (0..n) |i| {
            const d = @as(f64, ap[i]) - @as(f64, bp[i]);
            err2 += d * d;
            ref2 += @as(f64, bp[i]) * @as(f64, bp[i]);
        }
        const rel_l2 = @sqrt(err2 / @max(ref2, 1e-12));
        try testing.expect(rel_l2 < 1e-3);
    }
}

test "nemochonk bg4_v3: M5 NAX prefill matches GPU SIMD across all 5 rates and RHT-256/1024" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;

    const rate_pairs = [_][4]u8{
        .{ 20, 20, 20, 20 },
        .{ 30, 30, 20, 20 },
        .{ 25, 30, 15, 35 },
    };
    const rots_w2 = [_]u32{ 256, 1024 };

    for (rate_pairs, 0..) |rp, ri| {
        for (rots_w2, 0..) |rw2, wi| {
            var owned: std.ArrayList(Array) = .empty;
            defer freeOwned(&owned);
            const e: u32 = 8;
            const topk: u32 = 4;
            const rows: u32 = 40; // ~20 rows per expert -> engages NAX tiles cleanly
            var layer = try makeSynthLayer(a, 0x9A00 + ri * 16 + wi, e, 5, 768, 4096, 256, rw2, rp[0], rp[1], rp[2], rp[3], &owned);
            defer layer.deinit();

            var prng = std.Random.DefaultPrng.init(0x7777 + ri * 16 + wi);
            const rng = prng.random();
            const x_f = try a.alloc(f32, rows * 768);
            defer a.free(x_f);
            for (x_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;
            const x_raw = mlx.mlx_array_new_data(x_f.ptr, &[_]c_int{ rows, 768 }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_raw);
            var x_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_bf);
            try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

            const inds_buf = try a.alloc(u32, rows * topk);
            defer a.free(inds_buf);
            const wts_buf = try a.alloc(f32, rows * topk);
            defer a.free(wts_buf);
            for (0..rows) |r| {
                var wsum: f32 = 0;
                for (0..topk) |k| {
                    inds_buf[r * topk + k] = @intCast((r + k) % e);
                    const w = 0.2 + rng.float(f32);
                    wts_buf[r * topk + k] = w;
                    wsum += w;
                }
                for (0..topk) |k| wts_buf[r * topk + k] *= 3.16 / wsum;
            }
            const inds_a = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ rows, topk }, 2, .uint32);
            defer _ = mlx.mlx_array_free(inds_a);
            const wts_a = mlx.mlx_array_new_data(wts_buf.ptr, &[_]c_int{ rows, topk }, 2, .float32);
            defer _ = mlx.mlx_array_free(wts_a);

            const y_nax = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .nax_qmm, 4, 64);
            defer _ = mlx.mlx_array_free(y_nax);
            const y_simd = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .qmv_only, 0, 64);
            defer _ = mlx.mlx_array_free(y_simd);

            // INT8 activation quant vs BF16 SIMD: cosine > 0.999 and bounded relative max error.
            const af = try evalAsF32(s, y_nax);
            defer _ = mlx.mlx_array_free(af);
            const bf = try evalAsF32(s, y_simd);
            defer _ = mlx.mlx_array_free(bf);
            const n = mlx.mlx_array_size(af);
            const ap = mlx.mlx_array_data_float32(af).?;
            const bp = mlx.mlx_array_data_float32(bf).?;
            var dot_v: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (0..n) |i| {
                const av: f64 = ap[i];
                const bv: f64 = bp[i];
                dot_v += av * bv;
                na += av * av;
                nb += bv * bv;
            }
            const cos = dot_v / (@sqrt(na) * @sqrt(nb));
            try testing.expect(cos > 0.999);
        }
    }
}

test "nemochonk bg4_v3: Flash 422B widths (L=1536, U=7168, 1-tier 30/30) simd_qmm and grouped decode parity" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;

    for ([_]u32{ 256, 1024 }) |rw2| {
        var owned: std.ArrayList(Array) = .empty;
        defer freeOwned(&owned);
        const e: u32 = 4;
        const topk: u32 = 2;
        var layer = try makeSynthLayer(a, 0x422B_3030 + rw2, e, e, 1536, 7168, 256, rw2, 30, 30, 30, 30, &owned);
        defer layer.deinit();

        var prng = std.Random.DefaultPrng.init(0x422B_BEEF + rw2);
        const rng = prng.random();
        const rows: u32 = 8;
        const x_f = try a.alloc(f32, rows * 1536);
        defer a.free(x_f);
        for (x_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;
        const x_raw = mlx.mlx_array_new_data(x_f.ptr, &[_]c_int{ rows, 1536 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_raw);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

        var inds_buf: [rows * topk]u32 = undefined;
        var wts_buf: [rows * topk]f32 = undefined;
        for (0..rows) |r| {
            inds_buf[r * topk + 0] = @intCast(r % e);
            inds_buf[r * topk + 1] = @intCast((r + 1) % e);
            wts_buf[r * topk + 0] = 1.9;
            wts_buf[r * topk + 1] = 1.26;
        }
        const inds_a = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{ rows, topk }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds_a);
        const wts_a = mlx.mlx_array_new_data(&wts_buf, &[_]c_int{ rows, topk }, 2, .float32);
        defer _ = mlx.mlx_array_free(wts_a);

        const y_ref = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .qmv_only, 0, 64);
        defer _ = mlx.mlx_array_free(y_ref);
        const y_simd = try forwardPrefillGpu(s, &layer, x_bf, inds_a, wts_a, 16.0, .simd_qmm, 2, 32);
        defer _ = mlx.mlx_array_free(y_simd);

        const ref_f = try evalAsF32(s, y_ref);
        defer _ = mlx.mlx_array_free(ref_f);
        const checkClose = struct {
            fn f(st: Stream, rf: Array, cand: Array) !void {
                const cf = try evalAsF32(st, cand);
                defer _ = mlx.mlx_array_free(cf);
                const n = mlx.mlx_array_size(rf);
                const rp = mlx.mlx_array_data_float32(rf).?;
                const cp = mlx.mlx_array_data_float32(cf).?;
                var num: f64 = 0;
                var den: f64 = 0;
                for (0..n) |i| {
                    const d = @as(f64, cp[i]) - @as(f64, rp[i]);
                    num += d * d;
                    den += @as(f64, rp[i]) * @as(f64, rp[i]);
                }
                try testing.expect(@sqrt(num / @max(den, 1e-12)) < 2e-3);
            }
        }.f;
        try checkClose(s, ref_f, y_simd);
        if (bg4_decode.canUseGroupedDecode(&layer, rows, topk)) {
            const y_dec = try bg4_decode.forwardGroupedDecode(s, &layer, x_bf, inds_a, wts_a, rows, topk, 16.0);
            defer _ = mlx.mlx_array_free(y_dec);
            try checkClose(s, ref_f, y_dec);
        }
    }
}

test "nemochonk bg4_v3: GPU KSC6 partial SIMD group with alternating headers" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const k = 768;
    const n = 70;
    const rate = 25;
    const rw = comptime rowWords(k, rate);
    var prng = std.Random.DefaultPrng.init(17);
    var words: [n * rw]u32 = undefined;
    for (&words) |*w| w.* = prng.random().int(u32);
    const scales: [n]f32 = @splat(1);
    const x: [k]f32 = @splat(1);
    const stream = mlx.mlx_array_new_data(&words, &.{ 1, n, rw }, 3, .uint32);
    defer _ = mlx.mlx_array_free(stream);
    const scale = mlx.mlx_array_new_data(&scales, &.{ 1, n }, 2, .float32);
    defer _ = mlx.mlx_array_free(scale);
    const input = mlx.mlx_array_new_data(&x, &.{ 1, k }, 2, .float32);
    defer _ = mlx.mlx_array_free(input);
    const bank: BankProj = .{ .stream = stream, .scale = scale, .count = 1, .rate = rate };
    var data = [_]u32{ 0, 1, 0 };
    const groups: Groups = .{ .data = &data, .width = 1, .n_groups = 1 };
    var want: [n]f32 = undefined;
    bg4MatvecCpu(&words, &scales, 0, n, k, rate, &x, &want, .float32);
    for ([_]bool{ true, false, true }) |fast| {
        const y = try launchQmvBatch(s, fast, input, &bank, groups, .{}, false, 1, n, k);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        const got = mlx.mlx_array_data_float32(y).?;
        for (want, 0..) |v, i| try testing.expectApproxEqAbs(v, got[i], 0.0001);
    }
}

test "nemochonk bg4_v3: KSC6 default follows each layer and both projection grids" {
    const name = .MLX_SERVE_BG4_KSC6_FAST;
    const saved = env.override(name, null);
    defer saved.restore();
    const Case = struct { value: ?[*:0]const u8, forced: ?bool = null };
    for ([_]Case{
        .{ .value = null },                   .{ .value = "auto" },                .{ .value = "bad" },
        .{ .value = "1", .forced = true },    .{ .value = "yes", .forced = true }, .{ .value = "TRUE", .forced = true },
        .{ .value = "0", .forced = false },   .{ .value = "no", .forced = false }, .{ .value = "False", .forced = false },
        .{ .value = "on", .forced = true },   .{ .value = "oN", .forced = true },  .{ .value = "off", .forced = false },
        .{ .value = "OfF", .forced = false },
    }) |case| {
        if (case.value) |v| env.set(name, v);
        const mode = ksc6Mode(768, 4096, false);
        try testing.expectEqual(case.forced != null, mode.source == .env);
        const nano = mode.fast;
        const flash = ksc6Mode(1536, 7168, false).fast;
        const ragged = ksc6Mode(1536, 7168, true);
        try testing.expectEqual(case.forced orelse true, ragged.fast);
        try testing.expectEqual(mode.source, ragged.source);
        try testing.expectEqual(case.forced orelse true, nano);
        try testing.expectEqual(case.forced orelse false, flash);
        try testing.expectEqual(nano, ksc6Mode(1024, 4096, false).fast);
        try testing.expectEqual(flash, ksc6Mode(1025, 4096, false).fast);
        try testing.expectEqual(flash, ksc6Mode(768, 4097, false).fast);
        try testing.expectEqual(if (nano) @as(c_int, 64) else 4, qmvRowsPerTg(25, 768, 4096, nano));
        try testing.expectEqual(if (nano) @as(c_int, 32) else 4, qmvRowsPerTg(15, 4096, 768, nano));
        try testing.expectEqual(if (flash) @as(c_int, 32) else 4, qmvRowsPerTg(25, 1536, 7168, flash));
        try testing.expectEqual(if (flash) @as(c_int, 32) else 4, qmvRowsPerTg(15, 7168, 1536, flash));
    }
}

test "nemochonk bg4_v3: KSC6 launch geometry respects the switch and paired row bounds" {
    for ([_]u8{ 15, 25, 35 }) |rate| {
        try testing.expectEqual(4, qmvRowsPerTg(rate, 768, 4096, false));
        try testing.expectEqual(64, qmvRowsPerTg(rate, 768, 4096, true));
        try testing.expectEqual(32, qmvRowsPerTg(rate, 4096, 768, true));
        try testing.expectEqual(4, qmvRowsPerTg(rate, 384, 128, true));
        try testing.expectEqual(4, qmvRowsPerTg(rate, 512, 127, true));
    }
    for ([_]u8{ 20, 30 }) |rate| {
        for ([_]bool{ false, true }) |fast| {
            try testing.expectEqual(32, qmvRowsPerTg(rate, 768, 4096, fast));
            try testing.expectEqual(4, qmvRowsPerTg(rate, 128, 768, fast));
        }
    }
    const nano: Layer = .{ .latent_dim = 768, .inter_dim = 4096 };
    for (1..34) |rows| {
        try testing.expectEqual(rows >= 3 and rows <= 32, bg4_decode.canUseGroupedDecode(&nano, @intCast(rows), 10));
    }
}

test "nemochonk bg4_v3: KSC6 block edges, phase and fine planes agree with decodeI8At" {
    const c0 = [_]u32{ 2256053735, 2307823053, 757290639, 202243275 };
    const c1 = [_]u32{ 3975542247, 4239313087, 1619884813, 2437584051 };
    var prng = std.Random.DefaultPrng.init(0x641425);
    const random = prng.random();
    var storage: [rowWords(7168, 35)]u32 = undefined;
    for ([_]u8{ 15, 25, 35 }) |rate| {
        const fb: usize = (rate - 15) / 10;
        const delta: i32 = if (rate == 25) 24 else 12;
        for ([_]usize{ 256, 768, 1536, 2048, 4096, 5632, 7168 }) |k| {
            const row = storage[0..rowWords(k, rate)];
            const sw = coarseWords(k, rate);
            for (0..20) |trial| {
                for (row) |*word| word.* = switch (trial) {
                    0 => 0,
                    1 => 0xffffffff,
                    2 => 0x80000001,
                    3 => 0xaaaaaaaa,
                    else => random.int(u32),
                };
                var prev: u32 = 0;
                for (0..k / 64) |s| {
                    const w = row[3 * s ..][0..3];
                    const stream = (@as(u128, prev) << 96) | (@as(u128, w[0]) << 64) | (@as(u128, w[1]) << 32) | w[2];
                    prev = w[2];
                    for (0..16) |g| {
                        const edge: u32 = @intCast((stream >> @intCast(90 - 6 * g)) & 0x3fff);
                        const x = edge ^ (edge >> 7) ^ 0x2a55;
                        const a = x *% c0[g % 4];
                        const b = x *% c1[g % 4] +% 0x5b93a71d;
                        const actual = decodeI8At(row, sw, s * 16 + g, rate);
                        for (actual, 0..) |v, i| {
                            const shift: u5 = @intCast(i * 8);
                            const u: i32 = @intCast((a >> shift) & 255);
                            const t: i32 = @intCast((b >> shift) & 255);
                            const coarse = (u >> 3) + (t >> 3) + 4 * ((u & 7) + (t & 7));
                            const fine: i32 = if (fb == 0) 0 else blk: {
                                const word = row[sw + 2 * fb * s + g * fb / 8];
                                const bit: u5 = @intCast(i * 8 + g * fb % 8);
                                break :blk @intCast((word >> bit) & @as(u32, if (fb == 1) 1 else 3));
                            };
                            try testing.expectEqual(coarse + delta * fine - rateBias(rate), @as(i32, v));
                        }
                    }
                }
            }
        }
    }
}

test "nemochonk bg4_v3: ragged widths reset prefixes at the split" {
    const widths = [_]u32{ 1792, 2304, 7168, 256 };
    var spans: [4]Span = undefined;
    const layout = try planWidths(&widths, &spans, 2, 7168);
    try testing.expectEqual(@as(u32, 7168), layout.max);
    try testing.expectEqualSlices(u32, &.{ 4096, 7424 }, &layout.totals);
    try testing.expectEqualSlices(Span, &.{
        .{ .width = 1792, .prefix = 0 }, .{ .width = 2304, .prefix = 1792 },
        .{ .width = 7168, .prefix = 0 }, .{ .width = 256, .prefix = 7168 },
    }, &spans);
    for ([_]u32{ 0, 1, 255, 257, 7424 }) |bad| {
        try testing.expectError(error.Bg4BadWidth, planWidths(&.{bad}, spans[0..1], 1, 7168));
    }
    for ([_]u32{ 0, 4 }) |split| {
        const single = try planWidths(&widths, &spans, split, 7168);
        try testing.expectEqual(@as(u32, 11520), single.totals[@intFromBool(split == 0)]);
    }
    try testing.expectError(error.Bg4BadWidth, planWidths(&.{ 2147483392, 256 }, spans[0..2], 2, 2147483392));
    try testing.expectError(error.Bg4BadWidth, flatWords(36864000, 1536, 35));
    try testing.expectEqual(@as(c_int, 616562688), try flatWords(512 * 7168, 1536, 35));
}

test "nemochonk bg4_v3: ragged widths follow sorted groups and partial prefill tiles" {
    const widths = [_]u32{ 256, 512, 768, 1024, 1280, 1536 };
    const map = [_]i32{ 2, 5, 3, 0, 1, 4 };
    const ids = @as([67]u32, @splat(0)) ++ @as([2]u32, @splat(1)) ++ @as([59]u32, @splat(2)) ++ @as([3]u32, @splat(3)) ++ @as([12]u32, @splat(4)) ++ @as([17]u32, @splat(5));
    for ([_]usize{ 32, 64 }) |tile_m| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var spans: [6]Span = undefined;
        _ = try planWidths(&widths, &spans, 3, 1536);
        const plan = try PrefillPlan.build(a, &map, 3, &ids, 1, 4, tile_m);
        var start: usize = 0;
        for (plan.ends, 0..) |end, part| {
            const base: u32 = if (part < 2) 0 else 3;
            const u = try plan.rowWidths(a, part, &spans, base);
            for (u, plan.src[start..end], start..) |width, src, dst| {
                try testing.expectEqual(widths[@intCast(map[ids[src]])], width);
                try testing.expectEqual(dst, plan.inverse[src]);
            }
            var seen: usize = 0;
            if (part % 2 == 0) {
                const groups = try Groups.fromSortedSlots(a, plan.slots[start..end]);
                for (0..groups.n_groups) |i| {
                    const g = groups.data[i * (groups.width + 2) ..];
                    for (g[2..][0..g[1]]) |idx| try testing.expectEqual(widths[base + g[0]], u[idx]);
                    seen += g[1];
                }
            } else {
                for (if (part == 1) plan.tiles_hi else plan.tiles_lo) |tile| {
                    try testing.expectEqual(seen, tile.first);
                    try testing.expect(tile.live > 0 and tile.live <= tile_m);
                    for (u[tile.first..][0..tile.live]) |width| try testing.expectEqual(widths[base + tile.expert], width);
                    seen += tile.live;
                }
            }
            try testing.expectEqual(end - start, seen);
            start = end;
        }
    }
}

const RaggedFixture = struct {
    const Weights = @import("../../sdk/weights/resident.zig").Weights;
    const prefix = "layers.5.experts.bg4_";
    const widths = [_]u32{ 256, 768, 512, 256 };
    const cfg = config.Config{ .num_experts = 4, .moe_latent_size = 256, .moe_intermediate_size = 1024 };
    const meta = [_]i32{ 3001, 0, 0, 2, 2, 35, 30, 20, 25, 256, 256, 1 };

    fn put(w: *Weights, key: []const u8, data: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
        const a = mlx.mlx_array_new_data(data, shape.ptr, @intCast(shape.len), dtype);
        errdefer _ = mlx.mlx_array_free(a);
        try w.put(key, a);
    }

    // Both layouts consume the same random words. Move the W2 fine plane
    // behind the full coarse plane in the dense control and mask extra W1 rows.
    fn fill(w: *Weights, flat: bool) !void {
        try put(w, prefix ++ "meta", &meta, &.{12}, .int32);
        try put(w, prefix ++ "map", &[_]i32{ 1, 3, 2, 0 }, &.{4}, .int32);
        if (flat) try put(w, prefix ++ "expert_u", &widths, &.{4}, .uint32);
        var prng = std.Random.DefaultPrng.init(57);
        const rng = prng.random();
        var signs: [1024]f32 = undefined;
        for (&signs) |*v| v.* = if (rng.boolean()) 1 else -1;
        try put(w, prefix ++ "sign_w1", &signs, &.{256}, .float32);
        try put(w, prefix ++ "sign_w2", &signs, &.{1024}, .float32);
        inline for (.{ "hi.", "lo." }, 0..) |bank_name, bank| {
            inline for (.{ "w1.", "w2." }, 0..) |proj, j| {
                const key = prefix ++ bank_name ++ proj;
                const rate = meta[5 + bank * 2 + j];
                const n: usize = if (j == 0) 1024 else 256;
                const rw = rowWords(if (j == 0) 256 else 1024, rate);
                const st = try testing.allocator.alloc(u32, 2 * n * rw);
                defer testing.allocator.free(st);
                @memset(st, 0);
                var sc: [2 * n]f16 = @splat(0);
                var wi: usize = 0;
                var si: usize = 0;
                for (widths[bank * 2 ..][0..2], 0..) |u, le| {
                    const k = if (j == 0) 256 else u;
                    const sw = coarseWords(k, rate);
                    const fw = fineWords(k, rate);
                    for (0..if (j == 0) u else 256) |r| {
                        const off = if (flat) wi else (le * n + r) * rw;
                        const fine = off + (if (flat) sw else coarseWords(if (j == 0) 256 else 1024, rate));
                        for (st[off..][0..sw]) |*v| v.* = rng.int(u32);
                        for (st[fine..][0..fw]) |*v| v.* = rng.int(u32);
                        sc[if (flat) si else le * n + r] = @floatCast(0.02 + 0.03 * rng.float(f32));
                        wi += sw + fw;
                        si += 1;
                    }
                }
                try put(w, key ++ "stream", st.ptr, if (flat) &.{@intCast(wi)} else &.{ 2, n, @intCast(rw) }, .uint32);
                try put(w, key ++ "scale", &sc, if (flat) &.{@intCast(si)} else &.{ 2, n }, .float16);
            }
        }
    }

    fn load(owned: *std.ArrayList(Array), flat: bool) !Layer {
        var weights = Weights.init(testing.allocator);
        defer weights.deinit();
        try fill(&weights, flat);
        return loadLayer(&weights.source(), &cfg, owned, "", "layers.5", 0);
    }

    fn inputs(rows: usize) [3]Array {
        var x: [80 * 256]f32 = undefined;
        var ids: [80 * 2]u32 = undefined;
        var weights: [80 * 2]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(73);
        for (x[0 .. rows * 256]) |*v| v.* = prng.random().float(f32) - 0.5;
        for (0..rows) |i| {
            ids[2 * i] = @intCast(i % 2);
            ids[2 * i + 1] = if (i == 0) 3 else 2;
            weights[2 * i] = 0.75;
            weights[2 * i + 1] = 0.25;
        }
        const m: c_int = @intCast(rows);
        return .{
            mlx.mlx_array_new_data(&x, &[_]c_int{ m, 256 }, 2, .float32),
            mlx.mlx_array_new_data(&ids, &[_]c_int{ m, 2 }, 2, .uint32),
            mlx.mlx_array_new_data(&weights, &[_]c_int{ m, 2 }, 2, .float32),
        };
    }
};

test "nemochonk bg4_v3: ragged safetensors survive 1-D narrowing and bind both banks" {
    const load = @import("../../sdk/weights/load.zig");
    const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var t = Tensors.init(arena.allocator(), 57);
    const base = "language_model.model.layers.5.experts.bg4_";
    const meta = [_]i32{ 3001, 0, 0, 1, 1, 35, 35, 35, 35, 256, 256, 1 };
    const widths = [_]u32{ 256, 512 };
    try t.put(base ++ "meta", .{}, .I32, &.{12}, std.mem.asBytes(&meta));
    try t.put(base ++ "map", .{}, .I32, &.{2}, std.mem.asBytes(&[_]i32{ 1, 0 }));
    try t.put(base ++ "expert_u", .{}, .U32, &.{2}, std.mem.asBytes(&widths));
    try t.fill(base ++ "sign_w1", .{}, &.{256}, .F32, 1);
    try t.fill(base ++ "sign_w2", .{}, &.{512}, .F32, -1);
    inline for (.{ "hi", "lo" }, widths) |bank, u| {
        inline for (.{ "w1", "w2" }, .{ u, 256 }) |proj, rows| {
            const key = base ++ bank ++ "." ++ proj;
            try t.words(key ++ ".stream", .{}, &.{u * rowWords(256, 35)});
            try t.fill(key ++ ".scale", .{}, &.{rows}, .F16, 1.0009765625); // Next f16 after 1 rounds to 1 in bf16.
        }
    }
    const control = "language_model.model.layers.5.ffn_norm.weight";
    try t.fill(control, .{}, &.{256}, .F16, 1);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = try t.bytes() });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    const saved = load.narrow_1d_cached;
    defer load.narrow_1d_cached = saved;
    load.narrow_1d_cached = true;
    var w = try load.loadWeightsOpt(testing.io, testing.allocator, dir, .{});
    defer w.deinit();
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(w.get(control).?));
    var owned: std.ArrayList(Array) = .empty;
    defer freeOwned(&owned);
    const cfg = config.Config{ .num_experts = 2, .moe_latent_size = 256, .moe_intermediate_size = 512 };
    var layer = try loadLayer(&w.source(), &cfg, &owned, "language_model.model", "layers.5", 0);
    defer layer.deinit();
    try testing.expectEqual(@as(usize, 2), layer.spans.len);
    for (t.list.items) |entry| {
        if (std.mem.eql(u8, entry.name, control)) continue;
        const a = w.get(entry.name).?;
        try testing.expect(!load.narrowsLoadedF32Norm(entry.name, 1, mlx.mlx_array_dtype(a)));
        try testing.expect(@import("../../sdk/weights/shard.zig").Shard.axis(entry.name) == null);
        try testing.expect(!@import("../../sdk/weights/streamed.zig").expertTensor(entry.name));
        try mlx.check(mlx.mlx_array_eval(a));
        try testing.expectEqual(entry.bytes.len, mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a));
        try testing.expectEqualSlices(u8, entry.bytes, mlx.mlx_array_data_uint8(a).?[0..entry.bytes.len]);
    }
}

test "nemochonk bg4_v3: ragged decode rejects an unfused W1 before the unmasked RHT" {
    var owned: std.ArrayList(Array) = .empty;
    defer freeOwned(&owned);
    var flat = try RaggedFixture.load(&owned, true);
    defer flat.deinit();
    try testing.expect(try useFusedW1(&flat));
    flat.rot_w2 = 128;
    try testing.expectError(error.Bg4RaggedRequiresFusedW1, useFusedW1(&flat));
    var dense = try RaggedFixture.load(&owned, false);
    defer dense.deinit();
    dense.rot_w2 = 128;
    try testing.expect(!try useFusedW1(&dense));
}

test "nemochonk bg4_v3: compact loader and CPU forward equal a dense zero-padded control" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var owned: std.ArrayList(Array) = .empty;
    defer freeOwned(&owned);
    var dense = try RaggedFixture.load(&owned, false);
    defer dense.deinit();
    var flat = try RaggedFixture.load(&owned, true);
    defer flat.deinit();
    try testing.expect(dense.table.ctx == null and dense.inter_dim == 1024);
    try testing.expect(flat.table.ctx != null and flat.inter_dim == 768);
    const inputs = RaggedFixture.inputs(4);
    defer for (inputs) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const ref = try forwardCpu(s, &dense, inputs[0], inputs[1], inputs[2], 16);
    defer _ = mlx.mlx_array_free(ref);
    const got = try forwardCpu(s, &flat, inputs[0], inputs[1], inputs[2], 16);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(ref));
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqualSlices(u32, @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(ref).?))[0..1024], @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(got).?))[0..1024]);

    var w = RaggedFixture.Weights.init(testing.allocator);
    defer w.deinit();
    try RaggedFixture.fill(&w, true);
    const key = RaggedFixture.prefix ++ "expert_u";
    try RaggedFixture.put(&w, key, &RaggedFixture.widths, &.{ 2, 2 }, .uint32);
    try testing.expectError(error.Bg4BadTensor, loadLayer(&w.source(), &RaggedFixture.cfg, &owned, "", "layers.5", 0));
    try RaggedFixture.put(&w, key, &RaggedFixture.widths, &.{4}, .int32);
    try testing.expectError(error.Bg4BadTensor, loadLayer(&w.source(), &RaggedFixture.cfg, &owned, "", "layers.5", 0));
    try RaggedFixture.put(&w, key, &[_]u32{ 256, 256, 512, 256 }, &.{4}, .uint32);
    try testing.expectError(error.Bg4BadTensor, loadLayer(&w.source(), &RaggedFixture.cfg, &owned, "", "layers.5", 0));
    w.remove(key);
    try testing.expectError(error.Bg4BadTensor, loadLayer(&w.source(), &RaggedFixture.cfg, &owned, "", "layers.5", 0));
}

test "nemochonk bg4_v3: GPU ragged decode and mixed prefill match padded CPU" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var owned: std.ArrayList(Array) = .empty;
    defer freeOwned(&owned);
    var dense = try RaggedFixture.load(&owned, false);
    defer dense.deinit();
    var flat = try RaggedFixture.load(&owned, true);
    defer flat.deinit();
    for ([_]usize{ 1, 2, 4, 17, 80 }) |rows| {
        const args = RaggedFixture.inputs(rows);
        defer for (args) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const ref = try forwardCpu(s, &dense, args[0], args[1], args[2], 16);
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_eval(ref));
        for ([_]?PrefillMode{ null, .qmv_only, .simd_qmm, .nax_qmm }) |mode| {
            if (mode != null and rows < 17) continue;
            if (mode == .nax_qmm and !canUseNax(&flat)) continue;
            const y = if (mode) |m|
                try forwardPrefillGpu(s, &flat, args[0], args[1], args[2], 16, m, 4, 64)
            else
                try forward(s, &flat, args[0], args[1], args[2], 16);
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_array_eval(y));
            var err: f64 = 0;
            var norm: f64 = 0;
            for (0..rows * 256) |i| {
                const want: f64 = mlx.mlx_array_data_float32(ref).?[i];
                const d = mlx.mlx_array_data_float32(y).?[i] - want;
                err += d * d;
                norm += want * want;
            }
            const quant = mode == .nax_qmm or (mode == null and rows >= 64 and canUseNax(&flat));
            try testing.expect(norm > 0 and @sqrt(err / norm) < (if (quant) @as(f64, 0.05) else 0.003));
        }
    }
}

// Keep one compact bank resident. Even at 25/35 both streams total 10.69 MiB.
// The widest slot follows a short one, so both projections need a nonzero prefix.
const FlashRagged = struct {
    const l = 1536;
    const u = 7168;
    const widths = [_]u32{ 256, u, 512, 1792 };
    const map = [_]i32{ 1, 3, 0, 2 };
    const cfg = config.Config{ .num_experts = 4, .moe_latent_size = l, .moe_intermediate_size = u };

    fn load(owned: *std.ArrayList(Array), comptime hi: bool) !Layer {
        const prefix = RaggedFixture.prefix;
        const put = RaggedFixture.put;
        var w = RaggedFixture.Weights.init(testing.allocator);
        defer w.deinit();
        const n: i32 = if (hi) 4 else 0;
        const meta = [_]i32{ 3001, 0, 0, n, 4 - n, 25, 35, 15, 15, 256, 256, 1 };
        try put(&w, prefix ++ "meta", &meta, &.{12}, .int32);
        try put(&w, prefix ++ "map", &map, &.{4}, .int32);
        try put(&w, prefix ++ "expert_u", &widths, &.{4}, .uint32);
        var prng = std.Random.DefaultPrng.init(15153525);
        const rng = prng.random();
        var signs: [u]f32 = undefined;
        for (&signs) |*v| v.* = if (rng.boolean()) 1 else -1;
        try put(&w, prefix ++ "sign_w1", &signs, &.{l}, .float32);
        try put(&w, prefix ++ "sign_w2", &signs, &.{u}, .float32);

        var total: usize = 0;
        for (widths) |width| total += width;
        inline for (.{ "w1.", "w2." }, 0..) |proj, j| {
            const rate: u8 = @intCast(meta[if (hi) 5 + j else 7 + j]);
            const st = try testing.allocator.alloc(u32, total * rowWords(l, rate));
            defer testing.allocator.free(st);
            rng.bytes(std.mem.sliceAsBytes(st));
            const sc = try testing.allocator.alloc(f16, if (j == 0) total else widths.len * l);
            defer testing.allocator.free(sc);
            for (sc) |*v| v.* = @floatCast(0.01 + 0.02 * rng.float(f32));
            const key = prefix ++ (if (hi) "hi." else "lo.") ++ proj;
            try put(&w, key ++ "stream", st.ptr, &.{@intCast(st.len)}, .uint32);
            try put(&w, key ++ "scale", sc.ptr, &.{@intCast(sc.len)}, .float16);
        }
        return loadLayer(&w.source(), &cfg, owned, "", "layers.5", 0);
    }

    // Only four distinct CPU dots per output column. At 17 rows the split is
    // 14/1/1/1 (tiles plus QMV tails). At 80 it is 65/5/5/5 (both tile sizes
    // get a full tile and a one-row remainder for the widest expert).
    fn expert(r: usize) u32 {
        const i = r % 16;
        return if (i < 4) @intCast(i) else 0;
    }

    fn inputs(rows: usize) ![3]Array {
        const x = try testing.allocator.alloc(f32, rows * l);
        defer testing.allocator.free(x);
        var ids: [80]u32 = undefined;
        const weights: [80]f32 = @splat(1);
        var prng = std.Random.DefaultPrng.init(7168);
        for (0..rows) |r| {
            ids[r] = expert(r);
            const dst = x[r * l ..][0..l];
            if (r < 4) {
                for (dst) |*v| v.* = prng.random().float(f32) - 0.5;
            } else @memcpy(dst, x[ids[r] * l ..][0..l]);
        }
        const m: c_int = @intCast(rows);
        return .{
            mlx.mlx_array_new_data(x.ptr, &.{ m, l }, 2, .float32),
            mlx.mlx_array_new_data(&ids, &.{ m, 1 }, 2, .uint32),
            mlx.mlx_array_new_data(&weights, &.{ m, 1 }, 2, .float32),
        };
    }

    fn reference(s: Stream, layer: *const Layer) !Array {
        const args = try inputs(4);
        defer for (args) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const ref = try forwardCpu(s, layer, args[0], args[1], args[2], 16);
        errdefer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_eval(ref));
        return ref;
    }

    fn compare(y: Array, ref: Array, rows: usize, tol: f64) !void {
        try testing.expectEqualSlices(c_int, &.{ @intCast(rows), l }, mlx.getShape(y));
        try mlx.check(mlx.mlx_array_eval(y));
        const actual = mlx.mlx_array_data_float32(y) orelse return error.Bg4BadTensor;
        const want = mlx.mlx_array_data_float32(ref) orelse return error.Bg4BadTensor;
        for (0..rows) |r| {
            var err: f64 = 0;
            var norm: f64 = 0;
            for (actual[r * l ..][0..l], want[expert(r) * l ..][0..l]) |v, target| {
                const d = @as(f64, v) - target;
                err += d * d;
                norm += @as(f64, target) * target;
            }
            try testing.expect(norm > 0 and @sqrt(err / norm) < tol);
        }
    }
};

test "nemochonk bg4_v3: ragged Flash single-bank loader, CPU reference and tile sizes" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    inline for (.{ false, true }) |hi| {
        var owned: std.ArrayList(Array) = .empty;
        defer freeOwned(&owned);
        var layer = try FlashRagged.load(&owned, hi);
        defer layer.deinit();
        try testing.expect(layer.inter_dim == 7168 and layer.spans.len == 4);
        try testing.expectEqual(env.flagOverride(.MLX_SERVE_BG4_KSC6_FAST) orelse true, layer.fast6);
        try testing.expectEqual(if (hi) 4 else 0, layer.n_hi);
        try testing.expectEqual(if (hi) 0 else 4, layer.n_lo);
        for ([_]TierPair{ layer.w1, layer.w2 }, 0..) |pair, j| {
            try testing.expect(pair.hi.stream.ctx == pair.lo.stream.ctx and pair.hi.scale.ctx == pair.lo.scale.ctx);
            const active = if (hi) pair.hi else pair.lo;
            try testing.expect(active.slot_base == 0 and active.table.ctx != null);
            try testing.expectEqual(if (hi) @as(u8, if (j == 0) 25 else 35) else 15, active.rate);
        }
        try testing.expect(!bg4_decode.canUseGroupedDecode(&layer, 2, 1));
        try testing.expect(bg4_decode.canUseGroupedDecode(&layer, 4, 1));
        const ref = try FlashRagged.reference(s, &layer);
        defer _ = mlx.mlx_array_free(ref);
        const values = mlx.mlx_array_data_float32(ref).?;
        for (0..4) |r| {
            var energy: f64 = 0;
            for (values[r * FlashRagged.l ..][0..FlashRagged.l]) |v| energy += @as(f64, v) * v;
            try testing.expect(std.math.isFinite(energy) and energy > 0);
        }
        var ids: [80]u32 = undefined;
        for (&ids, 0..) |*id, r| id.* = FlashRagged.expert(r);
        for ([_]usize{ 32, 64 }) |tile| {
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            const plan = try PrefillPlan.build(arena.allocator(), layer.map_host, layer.n_hi, &ids, 1, 4, tile);
            try testing.expectEqual(tile, if (hi) plan.max_hi_tile else plan.max_lo_tile);
        }
    }
}

test "nemochonk bg4_v3: GPU ragged Flash single-bank decode, QMV and 32/64-row QMM" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const started = std.Io.Clock.awake.now(testing.io);
    var active: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&active));
    try mlx.check(mlx.mlx_reset_peak_memory());
    inline for (.{ false, true }) |hi| {
        var owned: std.ArrayList(Array) = .empty;
        defer freeOwned(&owned);
        var layer = try FlashRagged.load(&owned, hi);
        defer layer.deinit();
        const ref = try FlashRagged.reference(s, &layer);
        defer _ = mlx.mlx_array_free(ref);
        for ([_]usize{ 2, 4, 17, 80 }) |rows| {
            const args = try FlashRagged.inputs(rows);
            defer for (args) |a| {
                _ = mlx.mlx_array_free(a);
            };
            if (rows <= 4) {
                const y = try forward(s, &layer, args[0], args[1], args[2], 16);
                defer _ = mlx.mlx_array_free(y);
                try FlashRagged.compare(y, ref, rows, 0.003);
                continue;
            }
            for ([_]PrefillMode{ .qmv_only, .simd_qmm, .nax_qmm }) |mode| {
                if (mode == .nax_qmm and !canUseNax(&layer)) continue;
                for ([_]usize{ 32, 64 }) |tile| {
                    if (tile == 64 and (rows == 17 or mode == .qmv_only)) continue;
                    const y = try forwardPrefillGpu(s, &layer, args[0], args[1], args[2], 16, mode, 4, tile);
                    defer _ = mlx.mlx_array_free(y);
                    try FlashRagged.compare(y, ref, rows, if (mode == .nax_qmm) 0.05 else 0.003);
                }
            }
        }
        std.debug.print("BG4 Flash ragged hi={d} fast6={d} nax={d} passed\n", .{
            layer.n_hi, @intFromBool(layer.fast6), @intFromBool(canUseNax(&layer)),
        });
    }
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    const elapsed = std.Io.Clock.awake.now(testing.io).nanoseconds - started.nanoseconds;
    std.debug.print("BG4 Flash ragged elapsed_ms={d} peak_extra_bytes={d}\n", .{ @divTrunc(elapsed, 1000000), peak -| active });
}
