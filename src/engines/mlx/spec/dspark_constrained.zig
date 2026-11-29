//! Bit-exact greedy constrained speculative decoding for DeepSeek-V4.1 (DSpark) and GLM-5.3 (mlx-stream).
//!
//! Keeps `.choice`, `.header`, and `.recovering` protocol steps on `nextConstrained`, while
//! speculating across both unconstrained `.reasoning` spans (stopping cleanly on closer/EOS/pad)
//! and `.json_body` spans via grammar-filtered draft truncation + exact top-K/fallback constrained
//! argmax per verify row with exact rollback on the first mismatch or EOS.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const rp_mod = @import("../../../sdk/grammar/protocol.zig");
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
            var res = try mtpSerialOneToken(allocator, tok_opt);
            if (constraint.proto != null) res.skip_eos_check = true;
            return res;
        }
        return emitSpecExitToConstrained(self, allocator);
    }

    const in_reasoning = constraint.proto != null and constraint.pstate.phase == .reasoning;
    if (in_reasoning) {
        const proto = constraint.proto.?;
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
            self.next_token_id = try greedy_grammar.pickReasoningSingle(
                allocator,
                step_logits,
                constraint,
                proto,
                self.sampling.suppress_mask,
                self.xfm.s,
            );
        }

        if (self.step >= self.max_tokens or self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
            self.done = true;
            self.finish_reason = "length";
            return null;
        }

        const t1 = self.next_token_id;
        for (self.eos_token_ids) |eos_id| {
            if (t1 == eos_id and (proto.closer_atomic == null or t1 != proto.closer_atomic.?)) {
                switch (try self.forceConstraintTransition(allocator)) {
                    .committed => |forced| {
                        log.info("[grammar] reasoning boundary forced after premature EOS\n", .{});
                        var res = try mtpSerialOneToken(allocator, forced);
                        res.skip_eos_check = true;
                        return res;
                    },
                    .activated => unreachable,
                    .refused => {
                        self.done = true;
                        self.finish_reason = "stop";
                        return null;
                    },
                }
            }
        }
        if (t1 == 0 and self.consecutive_pad + 1 >= 3) {
            self.consecutive_pad += 1;
            switch (try self.forceConstraintTransition(allocator)) {
                .committed => |forced| {
                    log.info("[grammar] reasoning boundary forced after terminal padding\n", .{});
                    var res = try mtpSerialOneToken(allocator, forced);
                    res.skip_eos_check = true;
                    return res;
                },
                .activated => unreachable,
                .refused => {
                    self.done = true;
                    self.finish_reason = "stop";
                    return null;
                },
            }
        }

        const token_bytes = if (t1 < constraint.token_bytes.bytes.len) constraint.token_bytes.bytes[t1] else null;
        var trial = constraint.pstate;
        const payload_suffix = rp_mod.observeProtocolToken(proto, &trial, t1, token_bytes);
        if (trial.invalid) return error.InvalidProtocolTransition;
        // Boundary-closing, final-budget, or repetition-loop-triggering anchor token commits
        // serially so `pending_span`, `loop_guard_start`, and `loopGuardTick` fire on the exact
        // same token index as serial decode.
        const loop_hist = self.generated_ids.items[self.loopGuardStart()..];
        const anchor_hits_loop = try greedy_grammar.reasoningPrefixHitsLoop(allocator, self.eos_token_ids, loop_hist, &.{t1});
        if (payload_suffix != null or trial.phase != .reasoning or self.step + 1 >= self.max_tokens or anchor_hits_loop) {
            return emitReasoningSingleToken(self, allocator, constraint, proto, t1);
        }

        constraint.pstate = trial;
        if (t1 == 0) {
            self.consecutive_pad += 1;
        } else {
            self.consecutive_pad = 0;
        }

        const cap = capAcceptedForTokenBudget(std.math.maxInt(u32), self.completion_tokens, self.max_tokens);
        if (self.xfm.mlx_stream_ext) |m| {
            return mlxStreamConstrainedRound(self, allocator, m, cap);
        }
        return modules.call("dspark_round", .{ self, allocator });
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

/// Commit one already-chosen reasoning token serially (matching `nextReasoningStep`),
/// observing the reasoning boundary if completed and seeding `pending_logits` for the next tick.
fn emitReasoningSingleToken(
    self: *Generator,
    allocator: std.mem.Allocator,
    constraint: *Constraint,
    proto: *const rp_mod.Protocol,
    token: u32,
) !?DrafterStepResult {
    if (token == 0) {
        self.consecutive_pad += 1;
    } else {
        self.consecutive_pad = 0;
    }
    const token_bytes = if (token < constraint.token_bytes.bytes.len) constraint.token_bytes.bytes[token] else null;
    const payload_suffix = rp_mod.observeProtocolToken(proto, &constraint.pstate, token, token_bytes);
    if (constraint.pstate.invalid) return error.InvalidProtocolTransition;
    if (payload_suffix) |suffix| {
        for (suffix) |b| {
            const ok = try constraint.grammar.acceptByte(b);
            if (!ok) return error.InvalidProtocolPayload;
        }
        constraint.pstate.phase = .json_body;
        constraint.pending_span = if (token_bytes == null)
            .{ .token_index = @intCast(self.generated_ids.items.len + 1), .byte_offset = 0 }
        else
            .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = rp_mod.payloadByteOffset(token_bytes, suffix) };
        self.loop_guard_start = self.generated_ids.items.len;
        log.info("[grammar] reasoning boundary reached; enforcing final-answer schema\n", .{});
    }

    self.advanceStep(1);
    try self.generated_ids.append(allocator, token);

    if (self.step < self.max_tokens) {
        const tok_i32: i32 = @intCast(token);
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
    var res = try mtpSerialOneToken(allocator, token);
    if (proto.closer_atomic != null and token == proto.closer_atomic.?) {
        res.skip_eos_check = true;
    }
    return res;
}

/// Hand off from spec-exit state (`next_token_id` decided but not yet in KV,
/// `has_pending_logits == false`) back to `nextConstrained` when the grammar died or spec disabled.
fn emitSpecExitToConstrained(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    if (self.sampling.constraint) |c| {
        if (c.proto) |proto| {
            if (c.pstate.phase == .reasoning) {
                if (self.step >= self.max_tokens or self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
                    self.done = true;
                    self.finish_reason = "length";
                    return null;
                }
                const t1 = self.next_token_id;
                for (self.eos_token_ids) |eos_id| {
                    if (t1 == eos_id and (proto.closer_atomic == null or t1 != proto.closer_atomic.?)) {
                        switch (try self.forceConstraintTransition(allocator)) {
                            .committed => |forced| {
                                log.info("[grammar] reasoning boundary forced after premature EOS\n", .{});
                                var res = try mtpSerialOneToken(allocator, forced);
                                res.skip_eos_check = true;
                                return res;
                            },
                            .activated => unreachable,
                            .refused => {
                                self.done = true;
                                self.finish_reason = "stop";
                                return null;
                            },
                        }
                    }
                }
                if (t1 == 0 and self.consecutive_pad + 1 >= 3) {
                    self.consecutive_pad += 1;
                    switch (try self.forceConstraintTransition(allocator)) {
                        .committed => |forced| {
                            log.info("[grammar] reasoning boundary forced after terminal padding\n", .{});
                            var res = try mtpSerialOneToken(allocator, forced);
                            res.skip_eos_check = true;
                            return res;
                        },
                        .activated => unreachable,
                        .refused => {
                            self.done = true;
                            self.finish_reason = "stop";
                            return null;
                        },
                    }
                }
                return emitReasoningSingleToken(self, allocator, c, proto, t1);
            }
        }
    }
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
            if (c.constraint.proto) |proto| {
                if (c.constraint.pstate.phase == .reasoning) {
                    out_len.* = greedy_grammar.truncateReasoningDrafts(
                        proto,
                        &c.constraint.pstate,
                        c.constraint.token_bytes,
                        c.gen.eos_token_ids,
                        c.gen.consecutive_pad,
                        drafts,
                        c.cap,
                    );
                    return true;
                }
            }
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
            const tb = greedy_grammar.prepareArgmax(logits, c.gen.sampling.suppress_mask, c.gen.xfm.s) catch |e| {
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
            const v = if (c.constraint.proto != null and c.constraint.pstate.phase == .reasoning)
                greedy_grammar.acceptReasoningRows(
                    c.alloc,
                    logits,
                    &topk,
                    drafts,
                    c.cap,
                    c.constraint,
                    c.constraint.proto.?,
                    c.gen.eos_token_ids,
                    &c.gen.consecutive_pad,
                    c.gen.generated_ids.items[c.gen.loopGuardStart()..],
                    c.gen.next_token_id,
                    c.gen.sampling.suppress_mask,
                    c.gen.xfm.s,
                ) catch |e| {
                    c.err = e;
                    return false;
                }
            else
                greedy_grammar.acceptConstrainedRows(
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

    var topk = try greedy_grammar.prepareArgmax(pending.vl_g, self.sampling.suppress_mask, mdl.s);
    defer topk.deinit();

    var wait_w = io_util.Stopwatch.init(self.timer.io);
    const ev_arr = [_]mlx.mlx_array{ pending.vl_g, topk.vals, topk.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    mdl.ds_wait_ns += wait_w.read();

    const verdict = if (constraint.proto != null and constraint.pstate.phase == .reasoning)
        try greedy_grammar.acceptReasoningRows(
            allocator,
            pending.vl_g,
            &topk,
            pending.verify[1 .. pending.b + 1],
            accepted_cap,
            constraint,
            constraint.proto.?,
            self.eos_token_ids,
            &self.consecutive_pad,
            self.generated_ids.items[self.loopGuardStart()..],
            t1,
            self.sampling.suppress_mask,
            mdl.s,
        )
    else
        try greedy_grammar.acceptConstrainedRows(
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
