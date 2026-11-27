//! Lossless DeepSeek-V4.1 prompt prefill switches.
//!
//! Ported from David Tai (ddalcu/mlx-serve, commit 505081c6). All EXACT wins
//! stay enabled by default. Bounded REORDER wins (pass sizing, fused MXFP8
//! QMM, paired FP4 MoE gate/up, flash attention, NAX indexer, hc_v2, bf16
//! compressor) are enabled by default and disabled together when
//! `MLX_SERVE_DSV41_PREFILL_EXACT=1` (`--prefill-exact`) is set.

const std = @import("std");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const QuantMode = @import("../../../sdk/quant/params.zig").QuantMode;

const State = struct {
    resident: bool = false,
};

pub const shared_state = @import("../../../sdk/util/shared.zig").Shared(State, "dsv41_prefill_opts", .{});

pub inline fn ps() *State {
    return shared_state.get();
}

pub fn setResident(resident: bool) void {
    ps().resident = resident;
}

/// True when `--prefill-exact` (`MLX_SERVE_DSV41_PREFILL_EXACT=1`) disables
/// bounded REORDER prefill optimizations for bit-exact parity verification.
pub fn exactOnly() bool {
    return env.on(.MLX_SERVE_DSV41_PREFILL_EXACT);
}

/// Bit-exact prefill optimizations stay on at all times.
pub fn exact() bool {
    return true;
}

/// Bounded lossless REORDER prefill optimizations: on by default, off under `--prefill-exact`.
pub fn reorder() bool {
    return !exactOnly();
}

/// Flash attention setting for `flash_attn.configure`: honors explicit
/// `MLX_SERVE_DSV41_FLASH_ATTN`, otherwise follows `reorder()` (on by default).
pub fn flashSetting() ?[]const u8 {
    if (env.span(.MLX_SERVE_DSV41_FLASH_ATTN)) |v| return v;
    return if (reorder()) null else "0";
}

var mxfp8_qmm_logged: std.atomic.Value(bool) = .init(false);

/// Keep prompt MXFP8 linears on MLX's quantized matmul instead of dequantizing
/// to bf16 first (credit: David Tai, ddalcu/mlx-serve, commit 505081c6).
pub fn mxfp8Qmm(mode: QuantMode) bool {
    if (mode != .mxfp8 or !ps().resident or !reorder()) return false;
    if (!mxfp8_qmm_logged.swap(true, .monotonic)) {
        log.info("[dsv41] FUSE_MXFP8_QMM engaged (MLX's quantized matmul, no bf16 weight)\n", .{});
    }
    return true;
}

pub fn resetLogged() void {
    mxfp8_qmm_logged.store(false, .monotonic);
}

pub fn line(comptime name: []const u8) []const u8 {
    return "[dsv41] " ++ name ++ " engaged";
}

test "prefill_opts: default enables reorder wins, MLX_SERVE_DSV41_PREFILL_EXACT disables them" {
    const off = env.override(.MLX_SERVE_DSV41_PREFILL_EXACT, "0");
    defer off.restore();
    try std.testing.expect(exact());
    try std.testing.expect(reorder());
    try std.testing.expect(flashSetting() == null or std.mem.eql(u8, flashSetting().?, "1"));
    const on = env.override(.MLX_SERVE_DSV41_PREFILL_EXACT, "1");
    defer on.restore();
    try std.testing.expect(exact());
    try std.testing.expect(!reorder());
}
