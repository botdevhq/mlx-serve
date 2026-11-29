//! The Linux and iOS builds, which have no mlx-stream: a pack it serves is refused by name at load.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;

pub const built = false;

pub fn setForeignBytes(_: u64) void {}

pub const Model = struct {
    pub const DraftRound = struct {
        tokens: []u32,
        accepted: u32,
        next_token: u32,
    };
};

fn refuse(config: *const ModelConfig) error{MlxStreamNotBuilt} {
    @import("../../../sdk/util/log.zig").err("{s}: this pack streams its experts on mlx-stream, which only the macOS build includes\n", .{config.model_type});
    return error.MlxStreamNotBuilt;
}

pub fn loadBytes(_: std.mem.Allocator, _: std.Io, config: *const ModelConfig) !u64 {
    return refuse(config);
}

pub fn contextLength(_: *const ModelConfig) u32 {
    return 0;
}

pub fn noteMaxOutput(_: []const u8, _: u64) void {}

pub fn open(_: std.mem.Allocator, _: std.Io, _: mlx.mlx_stream, config: *const ModelConfig) !*Model {
    return refuse(config);
}

pub fn close(_: *Model) void {}
pub fn maxSlots(_: *const Model) u32 {
    return 1;
}
pub fn batchesDecode(_: *const Model) bool {
    return false;
}
pub fn batchesSpec(_: *const Model) bool {
    return false;
}
pub fn canAdmit(_: *const Model, _: usize) bool {
    return true;
}
pub fn begin(_: *Model, _: []const u32, _: u32, _: u64, slot_id_out: *u32) !u64 {
    slot_id_out.* = 0;
    return 0;
}
pub fn end(_: *Model, _: u32) void {}
pub fn forward(_: *Model, _: u32, _: []const u32, _: mlx.mlx_stream) !mlx.mlx_array {
    return error.MlxStreamNotBuilt;
}
pub fn stepBatch(_: *Model, _: []const u32, _: []const u32, _: mlx.mlx_stream, _: []mlx.mlx_array) !void {
    return error.MlxStreamNotBuilt;
}
pub fn position(_: *const Model, _: u32) u64 {
    return 0;
}
pub fn blockSize(_: *const Model) u32 {
    return 0;
}
pub fn laneName(_: *const Model) []const u8 {
    return "serial";
}
pub const SamplingParams = struct { temperature: f32 = 1.0, top_p: f32 = 1.0, top_k: u32 = 0, min_p: ?f32 = null, seed: u64 = 0 };
pub const ConstrainedDecision = struct { accepted: u32 = 0, next: u32 = 0 };
pub const ConstrainedPrepared = struct { top_vals: mlx.mlx_array = .{ .ctx = null }, top_ids: mlx.mlx_array = .{ .ctx = null } };
pub const ConstrainedHooks = struct {
    ctx: *anyopaque,
    filter_drafts: *const fn (ctx: *anyopaque, drafts: []const u32, out_len: *u32) bool,
    prepare: *const fn (ctx: *anyopaque, logits: mlx.mlx_array, out: *ConstrainedPrepared) bool,
    decide: *const fn (ctx: *anyopaque, logits: mlx.mlx_array, drafts: []const u32, prepared: *const ConstrainedPrepared, out: *ConstrainedDecision) bool,
    deinit_prepared: *const fn (prepared: *ConstrainedPrepared) void,
};
pub fn arm(_: *Model, _: u32, _: ?SamplingParams) bool {
    return false;
}
pub fn round(_: *Model, _: u32, _: std.mem.Allocator, _: u32, _: u32) !Model.DraftRound {
    return error.MlxStreamNotBuilt;
}
pub fn roundConstrained(_: *Model, _: u32, _: std.mem.Allocator, _: u32, _: u32, _: ConstrainedHooks) !Model.DraftRound {
    return error.MlxStreamNotBuilt;
}
pub fn roundBatch(_: *Model, _: []const u32, _: []const std.mem.Allocator, _: []const u32, _: []const u32, _: []Model.DraftRound) !void {
    return error.MlxStreamNotBuilt;
}
pub fn laneReceipt(_: *Model, _: []u8) ?[]const u8 {
    return null;
}
