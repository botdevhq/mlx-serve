//! The streaming packs' glue (`stream_glue.zig`) seen from the engine under `-Dunits`, where it compiles in the module
//! archs' unit (`src/modules_unit.zig`, exporting `mlx_serve_stream_api`): the stub's surface, called through one
//! table. Errors cross by name (`sdk/util/err_name.zig`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const err_name = @import("../../../sdk/util/err_name.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;

pub const built = true;

pub const Model = opaque {
    pub const DraftRound = struct {
        tokens: []u32,
        accepted: u32,
        next_token: u32,
    };
};

pub const SamplingParams = struct { temperature: f32 = 1.0, top_p: f32 = 1.0, top_k: u32 = 0, min_p: ?f32 = null, seed: u64 = 0 };

pub const ConstrainedDecision = struct {
    accepted: u32 = 0,
    next: u32 = 0,
};

pub const ConstrainedPrepared = struct {
    top_vals: mlx.mlx_array = .{ .ctx = null },
    top_ids: mlx.mlx_array = .{ .ctx = null },
};

pub const ConstrainedHooks = struct {
    ctx: *anyopaque,
    filter_drafts: *const fn (ctx: *anyopaque, drafts: []const u32, out_len: *u32) bool,
    prepare: *const fn (ctx: *anyopaque, logits: mlx.mlx_array, out: *ConstrainedPrepared) bool,
    decide: *const fn (ctx: *anyopaque, logits: mlx.mlx_array, drafts: []const u32, prepared: *const ConstrainedPrepared, out: *ConstrainedDecision) bool,
    deinit_prepared: *const fn (prepared: *ConstrainedPrepared) void,
};

const Err = ?[]const u8;

pub const Table = struct {
    set_foreign_bytes: *const fn (u64) void,
    load_bytes: *const fn (std.mem.Allocator, std.Io, *const ModelConfig, *u64) Err,
    context_length: *const fn (*const ModelConfig) u32,
    note_max_output: *const fn ([]const u8, u64) void,
    open: *const fn (std.mem.Allocator, std.Io, mlx.mlx_stream, *const ModelConfig, *?*Model) Err,
    close: *const fn (*Model) void,
    max_slots: *const fn (*const Model) u32,
    batches_decode: *const fn (*const Model) bool,
    batches_spec: *const fn (*const Model) bool,
    can_admit: *const fn (*const Model, usize) bool,
    begin: *const fn (*Model, []const u32, u32, u64, *u32, *u64) Err,
    end: *const fn (*Model, u32) void,
    forward: *const fn (*Model, u32, []const u32, mlx.mlx_stream, *mlx.mlx_array) Err,
    step_batch: *const fn (*Model, []const u32, []const u32, mlx.mlx_stream, []mlx.mlx_array) Err,
    position: *const fn (*const Model, u32) u64,
    block_size: *const fn (*const Model) u32,
    lane_name: *const fn (*const Model) []const u8,
    arm: *const fn (*Model, u32, ?SamplingParams) bool,
    round: *const fn (*Model, u32, std.mem.Allocator, u32, u32, *Model.DraftRound) Err,
    round_constrained: *const fn (*Model, u32, std.mem.Allocator, u32, u32, ConstrainedHooks, *Model.DraftRound) Err,
    round_batch: *const fn (*Model, []const u32, []const std.mem.Allocator, []const u32, []const u32, []Model.DraftRound) Err,
    lane_receipt: *const fn (*Model, []u8) ?[]const u8,
};

extern fn mlx_serve_stream_api() callconv(.c) *const anyopaque;

fn api() *const Table {
    return @ptrCast(@alignCast(mlx_serve_stream_api()));
}

pub fn setForeignBytes(n: u64) void {
    api().set_foreign_bytes(n);
}

pub fn loadBytes(gpa: std.mem.Allocator, io: std.Io, config: *const ModelConfig) !u64 {
    var out: u64 = 0;
    try err_name.check(api().load_bytes(gpa, io, config, &out));
    return out;
}

pub fn contextLength(config: *const ModelConfig) u32 {
    return api().context_length(config);
}

pub fn noteMaxOutput(dir: []const u8, value: u64) void {
    api().note_max_output(dir, value);
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, config: *const ModelConfig) !*Model {
    var out: ?*Model = null;
    try err_name.check(api().open(gpa, io, s, config, &out));
    return out.?;
}

pub fn close(m: *Model) void {
    api().close(m);
}

pub fn maxSlots(m: *const Model) u32 {
    return api().max_slots(m);
}

pub fn batchesDecode(m: *const Model) bool {
    return api().batches_decode(m);
}

pub fn batchesSpec(m: *const Model) bool {
    return api().batches_spec(m);
}

pub fn canAdmit(m: *const Model, prompt_tokens: usize) bool {
    return api().can_admit(m, prompt_tokens);
}

pub fn begin(m: *Model, prompt: []const u32, max_tokens: u32, context: u64, slot_id_out: *u32) !u64 {
    var out: u64 = 0;
    try err_name.check(api().begin(m, prompt, max_tokens, context, slot_id_out, &out));
    return out;
}

pub fn end(m: *Model, slot_id: u32) void {
    api().end(m, slot_id);
}

pub fn forward(m: *Model, slot_id: u32, ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
    var out: mlx.mlx_array = .{ .ctx = null };
    try err_name.check(api().forward(m, slot_id, ids, s, &out));
    return out;
}

pub fn stepBatch(m: *Model, slot_ids: []const u32, ids: []const u32, s: mlx.mlx_stream, out_logits: []mlx.mlx_array) !void {
    try err_name.check(api().step_batch(m, slot_ids, ids, s, out_logits));
}

pub fn position(m: *const Model, slot_id: u32) u64 {
    return api().position(m, slot_id);
}

pub fn blockSize(m: *const Model) u32 {
    return api().block_size(m);
}

pub fn laneName(m: *const Model) []const u8 {
    return api().lane_name(m);
}

pub fn arm(m: *Model, slot_id: u32, sampling: ?SamplingParams) bool {
    return api().arm(m, slot_id, sampling);
}

pub fn round(m: *Model, slot_id: u32, gpa: std.mem.Allocator, t1: u32, accepted_cap: u32) !Model.DraftRound {
    var out: Model.DraftRound = undefined;
    try err_name.check(api().round(m, slot_id, gpa, t1, accepted_cap, &out));
    return out;
}

pub fn roundConstrained(m: *Model, slot_id: u32, gpa: std.mem.Allocator, t1: u32, accepted_cap: u32, hooks: ConstrainedHooks) !Model.DraftRound {
    var out: Model.DraftRound = undefined;
    try err_name.check(api().round_constrained(m, slot_id, gpa, t1, accepted_cap, hooks, &out));
    return out;
}

pub fn roundBatch(m: *Model, slot_ids: []const u32, allocs: []const std.mem.Allocator, t1s: []const u32, accepted_caps: []const u32, out_rounds: []Model.DraftRound) !void {
    try err_name.check(api().round_batch(m, slot_ids, allocs, t1s, accepted_caps, out_rounds));
}

pub fn laneReceipt(m: *Model, buf: []u8) ?[]const u8 {
    return api().lane_receipt(m, buf);
}
