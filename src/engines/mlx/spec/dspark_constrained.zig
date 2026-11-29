//! Bit-exact greedy constrained speculative decoding for DeepSeek-V4.1 (DSpark) and GLM-5.3 (mlx-stream).
//!
//! Keeps pre-payload reasoning/choice/header phases on `nextConstrained` until `.json_body` starts,
//! then runs grammar-filtered draft truncation + exact top-K/fallback constrained argmax per verify
//! row with exact rollback on the first mismatch or EOS.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const token_mask = @import("../../../sdk/grammar/token_mask.zig");
const mlx_stream = @import("../modules/stream.zig");
const modules = @import("../modules/call.zig");
const Constraint = @import("../grammar/constraint.zig").Constraint;
const greedy_grammar = @import("../grammar/greedy.zig");
const Generator = @import("../generate/generator.zig").Generator;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const mtpSerialOneToken = @import("mtp/serial.zig").mtpSerialOneToken;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const constrainedGreedySpecEligible = @import("verify.zig").constrainedGreedySpecEligible;
const constrainedGreedySpecActive = @import("verify.zig").constrainedGreedySpecActive;

/// Entry point from `nextDspark` whenever `self.sampling.constraint != null`.
/// Enforces the eligibility and phase gates, handles `pending_logits` bootstrap and
/// dead-grammar hand-off, advances the grammar by the committed anchor `t1`, and
/// dispatches the constrained speculative round for GLM-5.3 or DeepSeek-V4.1.
pub fn nextDsparkConstrained(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    if (!constrainedGreedySpecEligible(self.sampling, self.logprobs_n)) return error.SpecDecodeUnsupported;
    const constraint = self.sampling.constraint.?;

    if (self.spec_disabled_runtime or !constrainedGreedySpecActive(self.sampling, self.logprobs_n)) {
        if (self.has_pending_logits) {
            const tok_opt = (try self.nextConstrained(allocator)) orelse return null;
            return try mtpSerialOneToken(allocator, tok_opt);
        }
        return emitSpecExitToConstrained(self, allocator);
    }

    // Bootstrap from `pending_logits` (first token after prefill or right after a
    // `.reasoning`/`.choice`/`.header` -> `.json_body` transition) without spending
    // an extra serial forward.
    if (self.has_pending_logits) {
        if (self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
            self.done = true;
            self.finish_reason = "length";
            return null;
        }
        if (self.step >= self.max_tokens) {
            self.done = true;
            self.finish_reason = "length";
            return null;
        }
        const step_logits = self.pending_logits;
        self.has_pending_logits = false;
        defer _ = mlx.mlx_array_free(step_logits);

        self.sampling.draw +%= 1;
        self.next_token_id = try greedy_grammar.pickConstrainedSingle(
            allocator,
            step_logits,
            constraint,
            self.eos_token_ids,
            self.sampling.suppress_mask,
            self.xfm.s,
        );
        if (constraint.grammar.isDead()) {
            return emitSpecExitToConstrained(self, allocator);
        }
    }

    if (self.step + 1 >= self.max_tokens) {
        return emitSpecExitToConstrained(self, allocator);
    }

    if (try self.checkStop()) return null;

    // `t1` is guaranteed to be emitted as token 0 of this round; advance the grammar
    // before drafting/truncating so every subsequent draft is validated after `t1`.
    const t1 = self.next_token_id;
    if (!try token_mask.advanceToken(constraint.grammar, constraint.token_bytes, t1)) {
        log.warn("[grammar] anchor token {d} was rejected by grammar — disabling further mask enforcement\n", .{t1});
    }

    const cap = capAcceptedForTokenBudget(std.math.maxInt(u32), self.completion_tokens, self.max_tokens);
    if (self.xfm.mlx_stream_ext) |m| {
        return mlxStreamConstrainedRound(self, allocator, m, cap);
    }
    return modules.call("dspark_round", .{ self, allocator });
}

/// Hand off from spec-exit state (`next_token_id` decided but not yet in KV,
/// `has_pending_logits == false`) back to `nextConstrained` when the grammar died.
fn emitSpecExitToConstrained(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    if (try self.checkStop()) return null;
    const tok = self.next_token_id;
    if (self.sampling.constraint) |c| {
        _ = try token_mask.advanceToken(c.grammar, c.token_bytes, tok);
    }
    self.advanceStep(1);
    try self.generated_ids.append(allocator, tok);
    if (self.step < self.max_tokens) {
        const tok_i32: i32 = @intCast(tok);
        const tok_shape = [_]c_int{ 1, 1 };
        const tok_input = mlx.mlx_array_new_data(&tok_i32, &tok_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(tok_input);
        const nl = try self.xfm.forwardWith(&self.ctx, tok_input);
        const arr = [_]mlx.mlx_array{nl};
        const vec = mlx.mlx_vector_array_new_data(&arr, 1);
        _ = mlx.mlx_async_eval(vec);
        _ = mlx.mlx_vector_array_free(vec);
        self.pending_logits = nl;
        self.has_pending_logits = true;
    } else {
        self.done = true;
        self.finish_reason = "length";
    }
    return try mtpSerialOneToken(allocator, tok);
}

/// One grammar-constrained greedy solo speculative round on GLM-5.3 (`mlx-stream`).
fn mlxStreamConstrainedRound(
    self: *Generator,
    allocator: std.mem.Allocator,
    m: *mlx_stream.Model,
    cap: u32,
) !?DrafterStepResult {
    const constraint = self.sampling.constraint.?;
    const HookCtx = struct {
        gen: *Generator,
        alloc: std.mem.Allocator,
        constraint: *Constraint,
        cap: u32,
        topk_rows: usize = 0,
        topk_k: usize = 0,
        err: ?anyerror = null,

        fn filterDrafts(raw: *anyopaque, drafts: []const u32, out_len: *u32) bool {
            const c: *@This() = @ptrCast(@alignCast(raw));
            out_len.* = token_mask.truncateDrafts(
                c.constraint.grammar,
                c.constraint.token_bytes,
                c.gen.eos_token_ids,
                c.gen.consecutive_pad,
                drafts,
                c.cap,
            ) catch |e| {
                c.err = e;
                return false;
            };
            return true;
        }

        fn prepare(raw: *anyopaque, logits: mlx.mlx_array, out: *mlx_stream.ConstrainedPrepared) bool {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const tb = greedy_grammar.prepareTopK(logits, c.gen.sampling.suppress_mask, c.gen.xfm.s) catch |e| {
                c.err = e;
                return false;
            };
            c.topk_rows = tb.rows;
            c.topk_k = tb.k;
            out.* = .{ .top_vals = tb.vals, .top_ids = tb.ids };
            return true;
        }

        fn decide(
            raw: *anyopaque,
            logits: mlx.mlx_array,
            drafts: []const u32,
            prep: *const mlx_stream.ConstrainedPrepared,
            out: *mlx_stream.ConstrainedDecision,
        ) bool {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const topk: greedy_grammar.TopKBatch = .{
                .vals = prep.top_vals,
                .ids = prep.top_ids,
                .rows = c.topk_rows,
                .k = c.topk_k,
            };
            const v = greedy_grammar.acceptConstrainedRows(
                c.alloc,
                logits,
                &topk,
                drafts,
                c.cap,
                c.constraint,
                c.gen.eos_token_ids,
                &c.gen.consecutive_pad,
                c.gen.sampling.suppress_mask,
                c.gen.xfm.s,
            ) catch |e| {
                c.err = e;
                return false;
            };
            out.* = .{ .accepted = v.accepted, .next = v.next_token };
            return true;
        }

        fn deinitPrepared(prep: *mlx_stream.ConstrainedPrepared) void {
            if (prep.top_vals.ctx != null) _ = mlx.mlx_array_free(prep.top_vals);
            if (prep.top_ids.ctx != null) _ = mlx.mlx_array_free(prep.top_ids);
            prep.* = .{};
        }
    };

    var hctx: HookCtx = .{ .gen = self, .alloc = allocator, .constraint = constraint, .cap = cap };
    const r = mlx_stream.roundConstrained(m, self.ctx.plugin_slot, allocator, self.next_token_id, cap, .{
        .ctx = &hctx,
        .filter_drafts = HookCtx.filterDrafts,
        .prepare = HookCtx.prepare,
        .decide = HookCtx.decide,
        .deinit_prepared = HookCtx.deinitPrepared,
    }) catch |e| {
        if (hctx.err) |orig| return orig;
        return e;
    };
    return self.commitDsparkRound(allocator, .{ .tokens = r.tokens, .accepted = r.accepted, .next_token = r.next_token }, mlx_stream.position(m, self.ctx.plugin_slot));
}

/// One grammar-constrained greedy verify+accept+rollback round on a DSpark module (`modules_unit`).
/// Caller has already truncated `draft.ids[1..1+draft.len]` against `constraint.grammar`.
pub fn dsparkConstrainedVerify(
    self: *Generator,
    allocator: std.mem.Allocator,
    comptime mod: type,
    mdl: anytype,
    t1: u32,
    draft: *const mod.DsparkDraft,
    accepted_cap: u32,
) !mod.DsparkRound {
    const constraint = self.sampling.constraint.?;
    const st = &mdl.dec_state.?;
    var pending = try mod.dsparkBeginWith(mdl, allocator, st, t1, draft);
    defer pending.deinit();

    var topk = try greedy_grammar.prepareTopK(pending.vl_g, self.sampling.suppress_mask, mdl.s);
    defer topk.deinit();

    var wait_w = io_util.Stopwatch.init(self.timer.io);
    const ev_arr = [_]mlx.mlx_array{ pending.vl_g, topk.vals, topk.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    mdl.ds_wait_ns += wait_w.read();

    const verdict = try greedy_grammar.acceptConstrainedRows(
        allocator,
        pending.vl_g,
        &topk,
        pending.verify[1 .. pending.b + 1],
        accepted_cap,
        constraint,
        self.eos_token_ids,
        &self.consecutive_pad,
        self.sampling.suppress_mask,
        mdl.s,
    );
    pending.lapVerify(mdl);

    var round = try mod.dsparkFinish(mdl, allocator, st, &pending, verdict.accepted, verdict.next_token);
    round.phases.draft_ns = mdl.ds_draft_ns;
    mod.dsparkObserve(mdl, round.phases);
    return round;
}
