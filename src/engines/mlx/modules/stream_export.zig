//! The streaming packs' glue in the module archs' unit (`src/modules_unit.zig`): `stream_glue.zig` behind the table the
//! engine calls (`stream_table.zig`), exported as `mlx_serve_stream_api`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const glue = @import("stream_glue.zig");
const local = @import("../../../sdk/util/io_util.zig").local;
const host = @import("stream_table.zig");

const table: host.Table = .{
    .set_foreign_bytes = glue.setForeignBytes,
    .load_bytes = loadBytes,
    .context_length = glue.contextLength,
    .note_max_output = glue.noteMaxOutput,
    .open = open,
    .close = close,
    .max_slots = maxSlots,
    .batches_decode = batchesDecode,
    .batches_spec = batchesSpec,
    .can_admit = canAdmit,
    .begin = begin,
    .end = end,
    .forward = forward,
    .step_batch = stepBatch,
    .position = position,
    .block_size = blockSize,
    .lane_name = laneName,
    .arm = arm,
    .round = round,
    .round_constrained = roundConstrained,
    .round_batch = roundBatch,
    .lane_receipt = laneReceipt,
};

fn addr() callconv(.c) *const anyopaque {
    return &table;
}

comptime {
    @export(&addr, .{ .name = "mlx_serve_stream_api" });
}

fn of(m: *host.Model) *glue.Model {
    return @ptrCast(@alignCast(m));
}

fn ofConst(m: *const host.Model) *const glue.Model {
    return @ptrCast(@alignCast(m));
}

fn loadBytes(gpa: std.mem.Allocator, io: std.Io, config: *const ModelConfig, out: *u64) ?[]const u8 {
    out.* = glue.loadBytes(gpa, local(io), config) catch |e| return @errorName(e);
    return null;
}

fn open(gpa: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, config: *const ModelConfig, out: *?*host.Model) ?[]const u8 {
    out.* = @ptrCast(glue.open(gpa, local(io), s, config) catch |e| return @errorName(e));
    return null;
}

fn close(m: *host.Model) void {
    glue.close(of(m));
}

fn maxSlots(m: *const host.Model) u32 {
    return glue.maxSlots(ofConst(m));
}

fn batchesDecode(m: *const host.Model) bool {
    return glue.batchesDecode(ofConst(m));
}

fn batchesSpec(m: *const host.Model) bool {
    return glue.batchesSpec(ofConst(m));
}

fn canAdmit(m: *const host.Model, prompt_tokens: usize) bool {
    return glue.canAdmit(ofConst(m), prompt_tokens);
}

fn begin(m: *host.Model, prompt: []const u32, max_tokens: u32, context: u64, slot_id_out: *u32, out: *u64) ?[]const u8 {
    out.* = glue.begin(of(m), prompt, max_tokens, context, slot_id_out) catch |e| return @errorName(e);
    return null;
}

fn end(m: *host.Model, slot_id: u32) void {
    glue.end(of(m), slot_id);
}

fn forward(m: *host.Model, slot_id: u32, ids: []const u32, s: mlx.mlx_stream, out: *mlx.mlx_array) ?[]const u8 {
    out.* = glue.forward(of(m), slot_id, ids, s) catch |e| return @errorName(e);
    return null;
}

fn stepBatch(m: *host.Model, slot_ids: []const u32, ids: []const u32, s: mlx.mlx_stream, out_logits: []mlx.mlx_array) ?[]const u8 {
    glue.stepBatch(of(m), slot_ids, ids, s, out_logits) catch |e| return @errorName(e);
    return null;
}

fn position(m: *const host.Model, slot_id: u32) u64 {
    return glue.position(ofConst(m), slot_id);
}

fn blockSize(m: *const host.Model) u32 {
    return glue.blockSize(ofConst(m));
}

fn laneName(m: *const host.Model) []const u8 {
    return glue.laneName(ofConst(m));
}

fn arm(m: *host.Model, slot_id: u32, sampling: ?host.SamplingParams) bool {
    const sp = sampling orelse return glue.arm(of(m), slot_id, null);
    return glue.arm(of(m), slot_id, .{ .temperature = sp.temperature, .top_p = sp.top_p, .top_k = sp.top_k, .min_p = sp.min_p, .seed = sp.seed });
}

fn round(m: *host.Model, slot_id: u32, gpa: std.mem.Allocator, t1: u32, accepted_cap: u32, out: *host.Model.DraftRound) ?[]const u8 {
    const r = glue.round(of(m), slot_id, gpa, t1, accepted_cap) catch |e| return @errorName(e);
    out.* = .{ .tokens = r.tokens, .accepted = r.accepted, .next_token = r.next_token };
    return null;
}

fn roundConstrained(m: *host.Model, slot_id: u32, gpa: std.mem.Allocator, t1: u32, accepted_cap: u32, hooks: host.ConstrainedHooks, out: *host.Model.DraftRound) ?[]const u8 {
    const Bridge = struct {
        inner: host.ConstrainedHooks,

        fn filterDrafts(raw: *anyopaque, drafts: []const u32, out_len: *u32) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.inner.filter_drafts(self.inner.ctx, drafts, out_len);
        }

        fn prepare(raw: *anyopaque, logits: mlx.mlx_array, p: *glue.ConstrainedPrepared) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var hp: host.ConstrainedPrepared = .{};
            const ok = self.inner.prepare(self.inner.ctx, logits, &hp);
            p.* = .{ .top_vals = hp.top_vals, .top_ids = hp.top_ids };
            return ok;
        }

        fn decide(raw: *anyopaque, logits: mlx.mlx_array, drafts: []const u32, p: *const glue.ConstrainedPrepared, d: *glue.ConstrainedDecision) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const hp: host.ConstrainedPrepared = .{ .top_vals = p.top_vals, .top_ids = p.top_ids };
            var hd: host.ConstrainedDecision = .{};
            const ok = self.inner.decide(self.inner.ctx, logits, drafts, &hp, &hd);
            d.* = .{ .accepted = hd.accepted, .next = hd.next };
            return ok;
        }

        fn deinitPrepared(p: *glue.ConstrainedPrepared) void {
            if (p.top_vals.ctx != null) _ = mlx.mlx_array_free(p.top_vals);
            if (p.top_ids.ctx != null) _ = mlx.mlx_array_free(p.top_ids);
            p.* = .{};
        }
    };
    var bridge: Bridge = .{ .inner = hooks };
    const r = glue.roundConstrained(of(m), slot_id, gpa, t1, accepted_cap, .{
        .ctx = &bridge,
        .filter_drafts = Bridge.filterDrafts,
        .prepare = Bridge.prepare,
        .decide = Bridge.decide,
        .deinit_prepared = Bridge.deinitPrepared,
    }) catch |e| return @errorName(e);
    out.* = .{ .tokens = r.tokens, .accepted = r.accepted, .next_token = r.next_token };
    return null;
}

fn roundBatch(m: *host.Model, slot_ids: []const u32, allocs: []const std.mem.Allocator, t1s: []const u32, accepted_caps: []const u32, out_rounds: []host.Model.DraftRound) ?[]const u8 {
    var raw: [glue.max_slots]glue.Model.DraftRound = undefined;
    glue.roundBatch(of(m), slot_ids, allocs, t1s, accepted_caps, raw[0..slot_ids.len]) catch |e| return @errorName(e);
    for (0..slot_ids.len) |i| {
        out_rounds[i] = .{ .tokens = raw[i].tokens, .accepted = raw[i].accepted, .next_token = raw[i].next_token };
    }
    return null;
}

fn laneReceipt(m: *host.Model, buf: []u8) ?[]const u8 {
    return glue.laneReceipt(of(m), buf);
}
