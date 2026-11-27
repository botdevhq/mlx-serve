//! A verify's rows as the 1-row step computes them (`--verify-exact PARTS`, MLX_SERVE_DSV41_VERIFY_EXACT), and the
//! probe that finds which stage gives a row other bits at another row count (`--verify-probe FILE`,
//! MLX_SERVE_DSV41_VERIFY_PROBE; `probeVerify` in deepseek_v41.zig).
//!
//! Parts (comma list, `served`, or `all`; default off, today's launches):
//! - `woa`: wo_a on the vector units at every row count (the 1-row step's units; the matrix units take 4+ rows).
//! - `inproj`, `wqb`, `attn` (indexer, partials and wo_a), `ffnin`, `moe`, `engram`, `head`: that stage as one 1-row launch a row.
//! - `served`: `woa,engram,head` (the minimal exact set on the served hybrid M5 stack).
//! - `fused`: single-pass multi-row exact kernels for `head` and `engram` (`wkv`) (default off; combine as e.g.
//!   `served,fused`, `head,fused`, `engram,fused`, or `all,fused`; `woa` already reads weights once in `NAX=0`).
//! Each part changes only calls of 2+ rows; a 1-row call (every drafting-off step) is untouched.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const A = mlx.mlx_array;

pub const Part = enum(u5) { woa, inproj, wqb, attn, ffnin, moe, engram, head, fused };

/// The probe's choice while it runs (null: the switch as set).
pub var override: ?u32 = null;
var cached: ?u32 = null;

pub fn servedBits() u32 {
    return (@as(u32, 1) << @intFromEnum(Part.woa)) |
        (@as(u32, 1) << @intFromEnum(Part.engram)) |
        (@as(u32, 1) << @intFromEnum(Part.head));
}

pub fn servedFusedBits() u32 {
    return servedBits() | (@as(u32, 1) << @intFromEnum(Part.fused));
}

/// All stage-split parts (without `fused`, so `--verify-exact all` remains the pure per-row split diagnostic).
pub fn allBits() u32 {
    return (@as(u32, 1) << @intFromEnum(Part.fused)) - 1;
}

pub fn parse(v: []const u8) error{InvalidVerifyExact}!u32 {
    if (std.mem.eql(u8, v, "off")) return 0;
    var bits: u32 = 0;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |raw| {
        const p = std.mem.trim(u8, raw, " ");
        bits |= if (std.mem.eql(u8, p, "all")) allBits() else if (std.mem.eql(u8, p, "served")) servedBits() else blk: {
            const part = std.meta.stringToEnum(Part, p) orelse return error.InvalidVerifyExact;
            break :blk @as(u32, 1) << @intFromEnum(part);
        };
    }
    return bits;
}

pub fn mask() u32 {
    if (override) |o| return o;
    const env = @import("../../env.zig");
    if (!env.requestOverridden()) {
        if (cached) |c| return c;
    }
    const v = env.span(.MLX_SERVE_DSV41_VERIFY_EXACT) orelse "off";
    const b = parse(v) catch @panic("invalid MLX_SERVE_DSV41_VERIFY_EXACT");
    if (!env.requestOverridden()) cached = b;
    return b;
}

pub fn enabled(comptime p: Part) bool {
    return mask() & (@as(u32, 1) << @intFromEnum(p)) != 0;
}

/// Whether `p` is active for a call of `rows` rows.
pub fn on(comptime p: Part, rows: usize) bool {
    return rows > 1 and enabled(p);
}

/// Whether `p` should use the single-pass multi-row exact kernel for `rows` rows (both `p` and `fused` set).
pub fn fusedOn(comptime p: Part, rows: usize) bool {
    const want = (@as(u32, 1) << @intFromEnum(p)) | (@as(u32, 1) << @intFromEnum(Part.fused));
    return rows > 1 and (mask() & want) == want;
}

pub fn name(gpa: std.mem.Allocator, bits: u32) ![]u8 {
    if (bits == 0) return gpa.dupe(u8, "off");
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    inline for (comptime std.enums.values(Part)) |f| if (bits & (@as(u32, 1) << @intFromEnum(f)) != 0) {
        if (buf.items.len > 0) try buf.append(gpa, ',');
        try buf.appendSlice(gpa, @tagName(f));
    };
    return buf.toOwnedSlice(gpa);
}

/// Stage outputs held by name while the probe records a call.
pub const Probe = struct {
    gpa: std.mem.Allocator,
    records: Records = .{},

    pub fn add(self: *Probe, comptime fmt: []const u8, args: anytype, x: A) !void {
        errdefer self.records.incomplete = true;
        const n = try std.fmt.allocPrint(self.gpa, fmt, args);
        errdefer self.gpa.free(n);
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, x));
        try self.records.entries.append(self.gpa, .{ .name = n, .tensor = h });
    }

    pub fn take(self: *Probe) Records {
        const r = self.records;
        self.records = .{};
        return r;
    }

    pub fn deinit(self: *Probe) void {
        self.records.deinit(self.gpa);
    }
};

pub const Records = struct {
    const Entry = struct { name: []u8, tensor: A };
    entries: std.ArrayList(Entry) = .empty,
    incomplete: bool = false,

    pub fn deinit(self: *Records, gpa: std.mem.Allocator) void {
        for (self.entries.items) |e| {
            gpa.free(e.name);
            _ = mlx.mlx_array_free(e.tensor);
        }
        self.entries.deinit(gpa);
    }

    /// These layer boundaries exist on both fused and unfused reference paths.
    pub fn checkLayers(self: *const Records, layers: usize) !void {
        var at: usize = 0;
        for (0..layers) |li| {
            inline for (.{ "in", "out" }) |stage| {
                var buf: [48]u8 = undefined;
                const n = try std.fmt.bufPrint(&buf, "L{d}." ++ stage, .{li});
                while (at < self.entries.items.len and !std.mem.eql(u8, self.entries.items[at].name, n)) at += 1;
                if (at == self.entries.items.len) return error.IncompleteProbeInventory;
                at += 1;
            }
        }
    }

    /// Compare only like-for-like traces, including their last two mandatory outputs.
    /// A different path may expose different intermediates. Such traces cannot certify parity.
    pub fn checkInventory(self: *const Records, ref: *const Records) !void {
        const got = self.entries.items;
        const want = ref.entries.items;
        if (self.incomplete or ref.incomplete or got.len != want.len or got.len < 2)
            return error.IncompleteProbeInventory;
        if (!std.mem.eql(u8, got[got.len - 2].name, "final.h") or
            !std.mem.eql(u8, got[got.len - 1].name, "final.logits")) return error.IncompleteProbeInventory;
        for (got, want) |a, b| if (!std.mem.eql(u8, a.name, b.name)) return error.IncompleteProbeInventory;
    }
};

pub var probe: ?*Probe = null;

/// Records `x` under the name while the probe runs (an allocation or retain failure invalidates this trace).
pub fn put(comptime fmt: []const u8, args: anytype, x: ?A) void {
    const p = probe orelse return;
    const v = x orelse return;
    if (v.ctx == null) return;
    p.add(fmt, args, v) catch {};
}

test "dsv41 verify exact: parts parse, all, off and the 1-row rule" {
    try std.testing.expectEqual(@as(u32, 0), try parse("off"));
    try std.testing.expectEqual(allBits(), try parse("all"));
    try std.testing.expectEqual((@as(u32, 1) << @intFromEnum(Part.woa)) | (@as(u32, 1) << @intFromEnum(Part.head)), try parse("woa,head"));
    try std.testing.expectEqual(servedBits(), try parse("served"));
    try std.testing.expectEqual(servedBits(), try parse("woa,engram,head"));
    try std.testing.expectEqual(servedFusedBits(), try parse("served,fused"));
    try std.testing.expectEqual(allBits() | (@as(u32, 1) << @intFromEnum(Part.fused)), try parse("all,fused"));
    override = try parse("woa");
    defer override = null;
    try std.testing.expect(on(.woa, 4));
    try std.testing.expect(!on(.woa, 1));
    try std.testing.expect(!on(.head, 4));
    try std.testing.expect(!fusedOn(.woa, 4));
    override = try parse("served,fused");
    try std.testing.expect(fusedOn(.woa, 4));
    try std.testing.expect(fusedOn(.engram, 2));
    try std.testing.expect(fusedOn(.head, 6));
    try std.testing.expect(!fusedOn(.head, 1));
    try std.testing.expect(!fusedOn(.moe, 4));
    const n = try name(std.testing.allocator, try parse("moe,woa"));
    defer std.testing.allocator.free(n);
    try std.testing.expectEqualStrings("woa,moe", n);
    const nf = try name(std.testing.allocator, try parse("served,fused"));
    defer std.testing.allocator.free(nf);
    try std.testing.expectEqualStrings("woa,engram,head,fused", nf);
}

test "dsv41 verify exact rejects unknown and empty parts even after a preset" {
    for ([_][]const u8{ "", "serve", "woa,hed", "all,typo", "served,", "off,head" }) |v|
        try std.testing.expectError(error.InvalidVerifyExact, parse(v));
}

fn addProbeRecord(a: std.mem.Allocator) !void {
    var p: Probe = .{ .gpa = a };
    defer p.deinit();
    const x = mlx.mlx_array_new_int(7);
    defer _ = mlx.mlx_array_free(x);
    p.add("stage{d}", .{1}, x) catch |err| {
        try std.testing.expectEqual(@as(usize, 0), p.records.entries.items.len);
        try std.testing.expect(p.records.incomplete);
        return err;
    };
    try std.testing.expectEqualStrings("stage1", p.records.entries.items[0].name);
    var value: c_int = 0;
    try mlx.check(mlx.mlx_array_item_int32(&value, p.records.entries.items[0].tensor));
    try std.testing.expectEqual(@as(c_int, 7), value);
}

test "dsv41 verify probe appends the name and tensor atomically on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, addProbeRecord, .{});
}

test "fixes3 probe refuses missing, extra, reordered and incomplete stage inventories" {
    const x = mlx.mlx_array_new_int(1);
    defer _ = mlx.mlx_array_free(x);
    var ref: Probe = .{ .gpa = std.testing.allocator };
    defer ref.deinit();
    inline for (.{ "a", "b", "final.h", "final.logits" }) |n| try ref.add(n, .{}, x);
    try ref.records.checkInventory(&ref.records);
    try std.testing.expectError(error.IncompleteProbeInventory, ref.records.checkLayers(1));
    inline for (.{ .{"a"}, .{ "b", "a" }, .{ "a", "b", "c" } }) |stages| {
        var p: Probe = .{ .gpa = std.testing.allocator };
        defer p.deinit();
        inline for (stages) |n| try p.add(n, .{}, x);
        try p.add("final.h", .{}, x);
        try p.add("final.logits", .{}, x);
        try std.testing.expectError(error.IncompleteProbeInventory, p.records.checkInventory(&ref.records));
    }
    ref.records.incomplete = true;
    try std.testing.expectError(error.IncompleteProbeInventory, ref.records.checkInventory(&ref.records));
}
