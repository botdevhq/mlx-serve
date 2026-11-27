//! Exact streaming variants, selected at dispatch so a request can override the CLI.
const std = @import("std");
const env = @import("../../../env.zig");

pub const Mode = enum { off, g2, g4, g8, m5, m5_wide };

pub fn parseMode(v: []const u8) ?Mode {
    if (std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "0")) return .off;
    if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "g8")) return .g8;
    if (std.mem.eql(u8, v, "2") or std.mem.eql(u8, v, "g4")) return .g4;
    if (std.mem.eql(u8, v, "3") or std.mem.eql(u8, v, "g2")) return .g2;
    if (std.mem.eql(u8, v, "4") or std.mem.eql(u8, v, "m5")) return .m5;
    if (std.mem.eql(u8, v, "5")) return .m5_wide;
    return null;
}

pub fn canonical(m: Mode) [:0]const u8 {
    return switch (m) {
        .off => "0",
        .g8 => "1",
        .g4 => "2",
        .g2 => "3",
        .m5 => "4",
        .m5_wide => "5",
    };
}

/// At the original widths mode 5 always uses mode 4's dispatch.
pub fn forRows(m: Mode, rows: usize) Mode {
    if (rows <= 6) return if (m == .m5_wide) .m5 else m;
    return if (rows <= 8 and m == .m5_wide) m else .off;
}

pub fn mode() Mode {
    const v = env.span(.MLX_SERVE_DSV41_ATTN_PROJ_FAST) orelse return .off;
    return parseMode(v) orelse .off;
}

/// Bitmask for `MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST` (`--dec-attn-out-fast` / `--dec-attn-out-fast-parts`):
/// bit 0 = `woa` (2-stage merge-once + contiguous zero-atomic/zero-TG-mem grouped mxfp8 wo_a, NAX=0),
/// bit 1 = `wob` (register-slim dec_ffn_in Launch 1 wo_b across R=1..8).
pub const attn_out_woa_bit: u8 = 1;
pub const attn_out_wob_bit: u8 = 2;
pub const attn_out_all_bits: u8 = attn_out_woa_bit | attn_out_wob_bit;

pub fn parseAttnOutFast(raw: []const u8) error{InvalidDecAttnOutFast}!u8 {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "off") or std.mem.eql(u8, trimmed, "none")) return 0;
    var mask: u8 = 0;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, trimmed, ",+ ");
    while (it.next()) |p| {
        count += 1;
        if (std.mem.eql(u8, p, "1") or std.mem.eql(u8, p, "on") or std.mem.eql(u8, p, "all")) {
            mask |= attn_out_all_bits;
        } else if (std.mem.eql(u8, p, "woa")) {
            mask |= attn_out_woa_bit;
        } else if (std.mem.eql(u8, p, "wob")) {
            mask |= attn_out_wob_bit;
        } else {
            return error.InvalidDecAttnOutFast;
        }
    }
    return if (count == 0) error.InvalidDecAttnOutFast else mask;
}

/// Live read of `MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST` (never latched so `X-MLX-Override` toggles and restores cleanly).
pub fn attnOutFastMask() u8 {
    const v = env.span(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST) orelse return 0;
    return parseAttnOutFast(v) catch 0;
}

pub fn attnOutFastWoa() bool {
    return (attnOutFastMask() & attn_out_woa_bit) != 0;
}

pub fn attnOutFastWob() bool {
    return (attnOutFastMask() & attn_out_wob_bit) != 0;
}

/// Bitmask for `MLX_SERVE_DSV41_DEC_PROJ_FAST` (`--dec-proj-fast` / `--dec-proj-fast-parts`):
/// bit 0 = `woa58` (exact C=2 single-pass zero-TG-mem 2-stage wo_a for R=5..8, NAX=0),
/// bit 1 = `wqb`   (exact 2-stage zero-TG-mem outer-i C=2 wq_b for R=1..8),
/// bit 2 = `inproj` (exact register-slim single-pass dec_in_proj for !FUSE R=2..8, eliminating DSV41_ROW_TILES 2x DRAM read).
pub const dec_proj_woa58_bit: u8 = 1;
pub const dec_proj_wqb_bit: u8 = 2;
pub const dec_proj_inproj_bit: u8 = 4;
pub const dec_proj_all_bits: u8 = dec_proj_woa58_bit | dec_proj_wqb_bit | dec_proj_inproj_bit;

pub fn parseDecProjFast(raw: []const u8) error{InvalidDecProjFast}!u8 {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "off") or std.mem.eql(u8, trimmed, "none")) return 0;
    var mask: u8 = 0;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, trimmed, ",+ ");
    while (it.next()) |p| {
        count += 1;
        if (std.mem.eql(u8, p, "1") or std.mem.eql(u8, p, "on") or std.mem.eql(u8, p, "all")) {
            mask |= dec_proj_all_bits;
        } else if (std.mem.eql(u8, p, "woa58")) {
            mask |= dec_proj_woa58_bit;
        } else if (std.mem.eql(u8, p, "wqb")) {
            mask |= dec_proj_wqb_bit;
        } else if (std.mem.eql(u8, p, "inproj")) {
            mask |= dec_proj_inproj_bit;
        } else {
            return error.InvalidDecProjFast;
        }
    }
    return if (count == 0) error.InvalidDecProjFast else mask;
}

/// Live read of `MLX_SERVE_DSV41_DEC_PROJ_FAST` (never latched so `X-MLX-Override` toggles and restores cleanly).
pub fn decProjFastMask() u8 {
    const v = env.span(.MLX_SERVE_DSV41_DEC_PROJ_FAST) orelse return 0;
    return parseDecProjFast(v) catch 0;
}

pub fn decProjFastWoa58() bool {
    return (decProjFastMask() & dec_proj_woa58_bit) != 0;
}

pub fn decProjFastWqb() bool {
    return (decProjFastMask() & dec_proj_wqb_bit) != 0;
}

pub fn decProjFastInproj() bool {
    return (decProjFastMask() & dec_proj_inproj_bit) != 0;
}

test "dec-proj-fast: parseDecProjFast validates parts and decProjFastMask reads live" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), try parseDecProjFast("off"));
    try t.expectEqual(@as(u8, 0), try parseDecProjFast("none"));
    try t.expectEqual(@as(u8, 0), try parseDecProjFast("0"));
    try t.expectEqual(dec_proj_woa58_bit, try parseDecProjFast("woa58"));
    try t.expectEqual(dec_proj_wqb_bit, try parseDecProjFast("wqb"));
    try t.expectEqual(dec_proj_inproj_bit, try parseDecProjFast("inproj"));
    try t.expectEqual(dec_proj_woa58_bit | dec_proj_wqb_bit, try parseDecProjFast("woa58,wqb"));
    try t.expectEqual(dec_proj_wqb_bit | dec_proj_inproj_bit, try parseDecProjFast("wqb+inproj"));
    try t.expectEqual(dec_proj_all_bits, try parseDecProjFast("1"));
    try t.expectEqual(dec_proj_all_bits, try parseDecProjFast("on"));
    try t.expectEqual(dec_proj_all_bits, try parseDecProjFast("all"));
    try t.expectEqual(dec_proj_all_bits, try parseDecProjFast("woa58,wqb,inproj"));
    try t.expectError(error.InvalidDecProjFast, parseDecProjFast("bogus"));
    try t.expectError(error.InvalidDecProjFast, parseDecProjFast("wqb,bad"));

    const ov = env.override(.MLX_SERVE_DSV41_DEC_PROJ_FAST, null);
    defer ov.restore();
    try t.expectEqual(@as(u8, 0), decProjFastMask());
    try t.expect(!decProjFastWoa58() and !decProjFastWqb() and !decProjFastInproj());
    env.set(.MLX_SERVE_DSV41_DEC_PROJ_FAST, "woa58");
    try t.expect(decProjFastWoa58() and !decProjFastWqb() and !decProjFastInproj());
    env.set(.MLX_SERVE_DSV41_DEC_PROJ_FAST, "wqb");
    try t.expect(!decProjFastWoa58() and decProjFastWqb() and !decProjFastInproj());
    env.set(.MLX_SERVE_DSV41_DEC_PROJ_FAST, "inproj");
    try t.expect(!decProjFastWoa58() and !decProjFastWqb() and decProjFastInproj());
    env.set(.MLX_SERVE_DSV41_DEC_PROJ_FAST, "on");
    try t.expect(decProjFastWoa58() and decProjFastWqb() and decProjFastInproj());
}

test "dec-attn-out-fast: parseAttnOutFast validates parts and attnOutFastMask reads live" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), try parseAttnOutFast("off"));
    try t.expectEqual(@as(u8, 0), try parseAttnOutFast("none"));
    try t.expectEqual(@as(u8, 0), try parseAttnOutFast("0"));
    try t.expectEqual(attn_out_woa_bit, try parseAttnOutFast("woa"));
    try t.expectEqual(attn_out_wob_bit, try parseAttnOutFast("wob"));
    try t.expectEqual(attn_out_all_bits, try parseAttnOutFast("1"));
    try t.expectEqual(attn_out_all_bits, try parseAttnOutFast("on"));
    try t.expectEqual(attn_out_all_bits, try parseAttnOutFast("all"));
    try t.expectEqual(attn_out_all_bits, try parseAttnOutFast("woa,wob"));
    try t.expectEqual(attn_out_all_bits, try parseAttnOutFast("wob+woa"));
    try t.expectError(error.InvalidDecAttnOutFast, parseAttnOutFast("bogus"));
    try t.expectError(error.InvalidDecAttnOutFast, parseAttnOutFast("woa,bad"));

    const ov = env.override(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, null);
    defer ov.restore();
    try t.expectEqual(@as(u8, 0), attnOutFastMask());
    try t.expect(!attnOutFastWoa());
    try t.expect(!attnOutFastWob());
    env.set(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, "woa");
    try t.expect(attnOutFastWoa() and !attnOutFastWob());
    env.set(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, "wob");
    try t.expect(!attnOutFastWoa() and attnOutFastWob());
    env.set(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, "on");
    try t.expect(attnOutFastWoa() and attnOutFastWob());
}

test "attn-proj-fast parseMode accepts valid modes and rejects typos" {
    const t = std.testing;
    try t.expectEqual(Mode.off, parseMode("off").?);
    try t.expectEqual(Mode.off, parseMode("0").?);
    try t.expectEqual(Mode.g8, parseMode("1").?);
    try t.expectEqual(Mode.g4, parseMode("2").?);
    try t.expectEqual(Mode.g2, parseMode("3").?);
    try t.expectEqual(Mode.m5, parseMode("4").?);
    try t.expectEqual(Mode.m5, parseMode("m5").?);
    try t.expectEqual(Mode.m5_wide, parseMode("5").?);
    try t.expect(parseMode("6") == null);
    try t.expect(parseMode("typo") == null);
    try t.expectEqualStrings("4", canonical(.m5));
}

test "wide verify mode 5 inherits each narrow dispatch and falls back above eight" {
    for (1..7) |rows| try std.testing.expectEqual(forRows(.m5, rows), forRows(.m5_wide, rows));
    for (7..9) |rows| {
        for ([_]Mode{ .off, .g2, .g4, .g8, .m5 }) |m| try std.testing.expectEqual(Mode.off, forRows(m, rows));
        try std.testing.expectEqual(Mode.m5_wide, forRows(.m5_wide, rows));
    }
    try std.testing.expectEqual(Mode.off, forRows(.m5_wide, 9));
}
