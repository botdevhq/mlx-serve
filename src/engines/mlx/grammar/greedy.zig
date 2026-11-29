//! Bit-exact constrained greedy token selection and speculative verify-row acceptance.
//!
//! Uses `topRanksDescending` (exact `(value desc, token_id asc)` shortlist) to pick the
//! highest-ranked grammar-legal token without walking the full vocabulary mask, and falls
//! back to `token_mask.buildMask` + `applyGrammarMask` + `mlx_argmax_axis` whenever all
//! top-K candidates are disallowed, `-inf`, `NaN`, or the grammar has zero legal tokens.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const rp_mod = @import("../../../sdk/grammar/protocol.zig");
const token_mask = @import("../../../sdk/grammar/token_mask.zig");
const loop_guard = @import("../../../sdk/request/loop_guard.zig");
const isEosId = @import("../../../sdk/request/stops.zig").isEosId;
const Constraint = @import("constraint.zig").Constraint;
const applyGrammarMask = @import("../sampling/sampler.zig").applyGrammarMask;
const applySuppressMask = @import("../sampling/params.zig").applySuppressMask;
const scalarLike = @import("../sampling/params.zig").scalarLike;
const topRanksDescending = @import("../sampling/filters.zig").topRanksDescending;

/// Number of top-ranked logits fetched per verify/decode row before falling back to a full mask.
pub const TOPK: u32 = 64;

/// Lazy or evaluated `[rows, k]` top-K candidate values (`f32`) and token ids (`i32`),
/// ordered strictly by `(value desc, token_id asc)` per row.
pub const TopKBatch = struct {
    vals: mlx.mlx_array = .{ .ctx = null },
    ids: mlx.mlx_array = .{ .ctx = null },
    rows: usize = 0,
    k: usize = 0,

    pub fn deinit(self: *TopKBatch) void {
        if (self.vals.ctx != null) _ = mlx.mlx_array_free(self.vals);
        if (self.ids.ctx != null) _ = mlx.mlx_array_free(self.ids);
        self.* = .{};
    }
};

pub const AcceptVerdict = struct {
    accepted: u32,
    next_token: u32,
};

/// Build lazy `[rows, min(TOPK, V)]` top-K values (`f32`) and ids (`i32`) for 2D `[rows, V]` logits,
/// applying `suppress_mask` first so suppressed ids never outrank legal tokens.
pub fn prepareTopK(logits_2d: mlx.mlx_array, suppress_mask: ?mlx.mlx_array, s: mlx.mlx_stream) !TopKBatch {
    const sh = mlx.getShape(logits_2d);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidLogitsShape;
    const rows: usize = @intCast(sh[0]);
    const vocab: usize = @intCast(sh[1]);
    const k: usize = @min(@as(usize, TOPK), vocab);

    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const eff = if (suppress_mask) |m| blk: {
        const neg_inf = try scalarLike(-std.math.inf(f32), logits_2d, s);
        defer _ = mlx.mlx_array_free(neg_inf);
        suppressed = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_where(&suppressed, m, neg_inf, logits_2d, s));
        break :blk suppressed;
    } else logits_2d;

    var raw_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw_vals);
    var raw_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw_ids);
    try topRanksDescending(&raw_vals, &raw_ids, eff, TOPK, s);

    var vals = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vals);
    if (mlx.mlx_array_dtype(raw_vals) == .float32) {
        try mlx.check(mlx.mlx_array_set(&vals, raw_vals));
    } else {
        try mlx.check(mlx.mlx_astype(&vals, raw_vals, .float32, s));
    }

    var ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_astype(&ids, raw_ids, .int32, s));

    return .{ .vals = vals, .ids = ids, .rows = rows, .k = k };
}

/// Build lazy `[rows, 1]` suppression-aware argmax values (`f32`) and ids (`i32`) for 2D `[rows, V]` logits.
/// Metal `ArgMax` strictly selects the lowest-index `NaN` over every finite/`±inf` value, so a finite
/// `vals[i]` both proves row `i` is NaN-free across the entire vocabulary and skips `prepareTopK`
/// whenever `ids[i]` is already legal (95–99.9% of reasoning and JSON verify rows).
pub fn prepareArgmax(logits_2d: mlx.mlx_array, suppress_mask: ?mlx.mlx_array, s: mlx.mlx_stream) !TopKBatch {
    const sh = mlx.getShape(logits_2d);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidLogitsShape;
    const rows: usize = @intCast(sh[0]);

    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const eff = if (suppress_mask) |m| blk: {
        const neg_inf = try scalarLike(-std.math.inf(f32), logits_2d, s);
        defer _ = mlx.mlx_array_free(neg_inf);
        suppressed = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_where(&suppressed, m, neg_inf, logits_2d, s));
        break :blk suppressed;
    } else logits_2d;

    var raw_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw_ids);
    try mlx.check(mlx.mlx_argmax_axis(&raw_ids, eff, -1, true, s));

    var raw_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw_vals);
    try mlx.check(mlx.mlx_take_along_axis(&raw_vals, eff, raw_ids, -1, s));

    var vals = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vals);
    if (mlx.mlx_array_dtype(raw_vals) == .float32) {
        try mlx.check(mlx.mlx_array_set(&vals, raw_vals));
    } else {
        try mlx.check(mlx.mlx_astype(&vals, raw_vals, .float32, s));
    }

    var ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_astype(&ids, raw_ids, .int32, s));

    return .{ .vals = vals, .ids = ids, .rows = rows, .k = 1 };
}

fn sliceRow2d(logits_2d: mlx.mlx_array, row_idx: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(logits_2d);
    const rows: usize = @intCast(sh[0]);
    const vocab = sh[1];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (rows == 1) {
        try mlx.check(mlx.mlx_array_set(&out, logits_2d));
    } else {
        const r: c_int = @intCast(row_idx);
        try mlx.check(mlx.mlx_slice(&out, logits_2d, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    }
    return out;
}

/// Pick the first grammar-legal token from a single row's top-K candidates already sorted by
/// `(value desc, token_id asc)`. Returns `null` when fallback to the full grammar mask is required
/// (NaN, `-inf` tie with disallowed tokens, or no legal candidate in the top-K).
pub fn pickFromTopKRow(
    vals: []const f32,
    ids: []const i32,
    grammar: *token_mask.Grammar,
    token_bytes: *const token_mask.TokenBytes,
    eos_ids: []const u32,
) std.mem.Allocator.Error!?u32 {
    std.debug.assert(vals.len == ids.len);
    for (vals) |v| {
        if (std.math.isNan(v)) return null;
    }
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);

    for (vals, ids) |v, id| {
        // `-inf` ties with every disallowed/suppressed token (where `mlx_argmax_axis` picks id 0).
        if (v == -std.math.inf(f32)) return null;
        if (id < 0) continue;
        const tok: u32 = @intCast(id);
        if (try token_mask.isTokenAllowedWithSnap(grammar, snap, token_bytes, eos_ids, tok)) {
            return tok;
        }
    }
    return null;
}

/// Exact fallback matching `nextConstrainedToken`: builds the full token mask, enables `eos_ids`
/// when complete, marks the grammar dead if `allowed == 0`, applies grammar + suppress masks,
/// and runs `mlx_argmax_axis` on row `row_idx` of `logits_2d` (`[rows, V]`).
pub fn fallbackArgmaxRow(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    row_idx: usize,
    constraint: *Constraint,
    eos_ids: []const u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    var allowed = (try token_mask.buildMask(constraint.grammar, constraint.token_bytes, constraint.mask_buf)).allowed;
    if (constraint.grammar.isComplete()) {
        for (eos_ids) |eos_id| {
            if (eos_id < constraint.mask_buf.len and !constraint.mask_buf[eos_id]) {
                constraint.mask_buf[eos_id] = true;
                allowed += 1;
            }
        }
    }
    if (allowed == 0) {
        log.warn("[grammar] no token satisfies the schema at this position — disabling further mask enforcement\n", .{});
        constraint.grammar.dead = true;
        @memset(constraint.mask_buf, true);
    }

    const sh = mlx.getShape(logits_2d);
    const rows: usize = @intCast(sh[0]);
    const vocab = sh[1];
    var sliced: mlx.mlx_array = .{ .ctx = null };
    defer if (sliced.ctx != null) {
        _ = mlx.mlx_array_free(sliced);
    };
    const row = if (rows == 1) logits_2d else blk: {
        sliced = mlx.mlx_array_new();
        const r: c_int = @intCast(row_idx);
        try mlx.check(mlx.mlx_slice(&sliced, logits_2d, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        break :blk sliced;
    };

    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try applyGrammarMask(allocator, &masked, row, constraint.mask_buf, s);

    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const eff = if (suppress_mask) |m| blk: {
        suppressed = mlx.mlx_array_new();
        try applySuppressMask(&suppressed, masked, m, s);
        break :blk suppressed;
    } else masked;

    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, eff, -1, false, s));
    try mlx.check(mlx.mlx_array_eval(am));
    var val: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&val, am));
    return @intCast(val);
}

/// Pick the exact constrained greedy token for row `row_idx` of an already-evaluated
/// `(logits_2d, topk)` pair. When `topk` came from `prepareArgmax` (`k == 1`), a finite legal
/// argmax returns immediately with zero `topK` work; a finite illegal argmax proves the row is
/// NaN-free across the whole vocab and runs a single-row `prepareTopK` before `fallbackArgmaxRow`;
/// a `NaN` or `-inf` argmax goes straight to `fallbackArgmaxRow`.
pub fn pickConstrainedRow(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    row_idx: usize,
    topk: *const TopKBatch,
    constraint: *Constraint,
    eos_ids: []const u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    if (topk.vals.ctx != null and topk.ids.ctx != null and row_idx < topk.rows and topk.k > 0) {
        const vdata = mlx.mlx_array_data_float32(topk.vals) orelse return error.MlxArrayDataNull;
        const idata = mlx.mlx_array_data_int32(topk.ids) orelse return error.MlxArrayDataNull;
        const off = row_idx * topk.k;
        if (try pickFromTopKRow(vdata[off .. off + topk.k], idata[off .. off + topk.k], constraint.grammar, constraint.token_bytes, eos_ids)) |tok| {
            return tok;
        }
        // Fast-path miss on a proven NaN-free row (`prepareArgmax`): run `prepareTopK` on just
        // this single row so we still avoid full-vocab `buildMask` unless all top-64 fail.
        if (topk.k == 1 and !std.math.isNan(vdata[off]) and vdata[off] != -std.math.inf(f32)) {
            const row_1 = try sliceRow2d(logits_2d, row_idx, s);
            defer _ = mlx.mlx_array_free(row_1);
            var row_tk = try prepareTopK(row_1, suppress_mask, s);
            defer row_tk.deinit();
            const ev_arr = [_]mlx.mlx_array{ row_tk.vals, row_tk.ids };
            const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const rv = mlx.mlx_array_data_float32(row_tk.vals) orelse return error.MlxArrayDataNull;
            const ri = mlx.mlx_array_data_int32(row_tk.ids) orelse return error.MlxArrayDataNull;
            if (try pickFromTopKRow(rv[0..row_tk.k], ri[0..row_tk.k], constraint.grammar, constraint.token_bytes, eos_ids)) |tok| {
                return tok;
            }
        }
    }
    return fallbackArgmaxRow(allocator, logits_2d, row_idx, constraint, eos_ids, suppress_mask, s);
}

/// Extract the final position of `[1, seq_len, V]` or `[1, V]` logits as 2D `[1, V]`
/// and pick the exact constrained greedy token.
pub fn pickConstrainedSingle(
    allocator: std.mem.Allocator,
    logits: mlx.mlx_array,
    constraint: *Constraint,
    eos_ids: []const u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    const sh = mlx.getShape(logits);
    var row_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_2d);
    if (sh.len == 2) {
        if (sh[0] == 1) {
            try mlx.check(mlx.mlx_array_set(&row_2d, logits));
        } else {
            try mlx.check(mlx.mlx_slice(&row_2d, logits, &[_]c_int{ sh[0] - 1, 0 }, 2, &[_]c_int{ sh[0], sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
        }
    } else if (sh.len == 3) {
        const vocab = sh[2];
        if (sh[1] == 1) {
            try mlx.check(mlx.mlx_reshape(&row_2d, logits, &[_]c_int{ 1, vocab }, 2, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&row_2d, sliced, &[_]c_int{ 1, vocab }, 2, s));
        }
    } else {
        return error.InvalidLogitsShape;
    }

    var topk = try prepareArgmax(row_2d, suppress_mask, s);
    defer topk.deinit();
    const ev_arr = [_]mlx.mlx_array{ row_2d, topk.vals, topk.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    return pickConstrainedRow(allocator, row_2d, 0, &topk, constraint, eos_ids, suppress_mask, s);
}

/// Walk verify rows `0..drafts.len` against an already-evaluated `(logits_2d, topk)` pair:
/// at each row `i`, pick the exact constrained greedy target `t_i`, advance `constraint.grammar`
/// and `consecutive_pad` for every accepted draft, and stop on the first mismatch, EOS, 3rd pad,
/// cap, or dead grammar, leaving `next_token = t_i` unadvanced in `constraint.grammar`.
pub fn acceptConstrainedRows(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    topk: *const TopKBatch,
    drafts: []const u32,
    accepted_cap: u32,
    constraint: *Constraint,
    eos_ids: []const u32,
    consecutive_pad: *u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !AcceptVerdict {
    var accepted: u32 = 0;
    for (0..drafts.len + 1) |i| {
        const target = try pickConstrainedRow(allocator, logits_2d, i, topk, constraint, eos_ids, suppress_mask, s);
        const can_accept = i < drafts.len and
            accepted < accepted_cap and
            target == drafts[i] and
            !isEosId(target, eos_ids) and
            !(target == 0 and consecutive_pad.* + 1 >= 3) and
            !constraint.grammar.isDead();
        if (!can_accept) {
            return .{ .accepted = accepted, .next_token = target };
        }
        if (!try token_mask.advanceToken(constraint.grammar, constraint.token_bytes, target)) {
            log.warn("[grammar] accepted draft token {d} was rejected by grammar — disabling further mask enforcement\n", .{target});
        }
        if (target == 0) {
            consecutive_pad.* += 1;
        } else {
            consecutive_pad.* = 0;
        }
        accepted += 1;
    }
    unreachable;
}

/// Pick the first reasoning-allowed token from a single row's top-K candidates already sorted by
/// `(value desc, token_id asc)`. Returns `null` when fallback to `applyReasoningMask` is required.
pub fn pickFromTopKReasoningRow(
    vals: []const f32,
    ids: []const i32,
    proto: *const rp_mod.Protocol,
    pstate: *const rp_mod.State,
    grammar: *token_mask.Grammar,
    token_bytes: *const token_mask.TokenBytes,
) std.mem.Allocator.Error!?u32 {
    std.debug.assert(vals.len == ids.len);
    for (vals) |v| {
        if (std.math.isNan(v)) return null;
    }
    for (vals, ids) |v, id| {
        if (v == -std.math.inf(f32)) return null;
        if (id < 0) continue;
        const tok: u32 = @intCast(id);
        if (try rp_mod.isReasoningTokenAllowed(proto, pstate, grammar, token_bytes, tok)) {
            return tok;
        }
    }
    return null;
}

/// Exact fallback matching `nextReasoningStep`: builds `applyReasoningMask` and runs `mlx_argmax_axis`
/// on row `row_idx` of `logits_2d` (`[rows, V]`), honoring `suppress_mask`.
pub fn fallbackReasoningArgmaxRow(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    row_idx: usize,
    constraint: *Constraint,
    proto: *const rp_mod.Protocol,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    const invalid_crossers = try rp_mod.applyReasoningMask(proto, &constraint.pstate, constraint.grammar, constraint.token_bytes, constraint.mask_buf);
    const sh = mlx.getShape(logits_2d);
    const rows: usize = @intCast(sh[0]);
    const vocab = sh[1];
    var sliced: mlx.mlx_array = .{ .ctx = null };
    defer if (sliced.ctx != null) {
        _ = mlx.mlx_array_free(sliced);
    };
    const row = if (rows == 1) logits_2d else blk: {
        sliced = mlx.mlx_array_new();
        const r: c_int = @intCast(row_idx);
        try mlx.check(mlx.mlx_slice(&sliced, logits_2d, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        break :blk sliced;
    };

    var masked: mlx.mlx_array = .{ .ctx = null };
    defer if (masked.ctx != null) {
        _ = mlx.mlx_array_free(masked);
    };
    const after_reason = if (invalid_crossers > 0) blk: {
        masked = mlx.mlx_array_new();
        try applyGrammarMask(allocator, &masked, row, constraint.mask_buf, s);
        break :blk masked;
    } else row;

    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const eff = if (suppress_mask) |m| blk: {
        suppressed = mlx.mlx_array_new();
        try applySuppressMask(&suppressed, after_reason, m, s);
        break :blk suppressed;
    } else after_reason;

    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, eff, -1, false, s));
    try mlx.check(mlx.mlx_array_eval(am));
    var val: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&val, am));
    return @intCast(val);
}

/// Pick the exact reasoning-masked greedy token for row `row_idx` of an already-evaluated `(logits_2d, topk)`.
pub fn pickReasoningRow(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    row_idx: usize,
    topk: *const TopKBatch,
    constraint: *Constraint,
    proto: *const rp_mod.Protocol,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    if (topk.vals.ctx != null and topk.ids.ctx != null and row_idx < topk.rows and topk.k > 0) {
        const vdata = mlx.mlx_array_data_float32(topk.vals) orelse return error.MlxArrayDataNull;
        const idata = mlx.mlx_array_data_int32(topk.ids) orelse return error.MlxArrayDataNull;
        const off = row_idx * topk.k;
        if (try pickFromTopKReasoningRow(vdata[off .. off + topk.k], idata[off .. off + topk.k], proto, &constraint.pstate, constraint.grammar, constraint.token_bytes)) |tok| {
            return tok;
        }
        if (topk.k == 1 and !std.math.isNan(vdata[off]) and vdata[off] != -std.math.inf(f32)) {
            const row_1 = try sliceRow2d(logits_2d, row_idx, s);
            defer _ = mlx.mlx_array_free(row_1);
            var row_tk = try prepareTopK(row_1, suppress_mask, s);
            defer row_tk.deinit();
            const ev_arr = [_]mlx.mlx_array{ row_tk.vals, row_tk.ids };
            const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const rv = mlx.mlx_array_data_float32(row_tk.vals) orelse return error.MlxArrayDataNull;
            const ri = mlx.mlx_array_data_int32(row_tk.ids) orelse return error.MlxArrayDataNull;
            if (try pickFromTopKReasoningRow(rv[0..row_tk.k], ri[0..row_tk.k], proto, &constraint.pstate, constraint.grammar, constraint.token_bytes)) |tok| {
                return tok;
            }
        }
    }
    return fallbackReasoningArgmaxRow(allocator, logits_2d, row_idx, constraint, proto, suppress_mask, s);
}

/// Extract the final position of `[1, seq_len, V]` or `[1, V]` logits as 2D `[1, V]`
/// and pick the exact reasoning-masked greedy token.
pub fn pickReasoningSingle(
    allocator: std.mem.Allocator,
    logits: mlx.mlx_array,
    constraint: *Constraint,
    proto: *const rp_mod.Protocol,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    const sh = mlx.getShape(logits);
    var row_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_2d);
    if (sh.len == 2) {
        if (sh[0] == 1) {
            try mlx.check(mlx.mlx_array_set(&row_2d, logits));
        } else {
            try mlx.check(mlx.mlx_slice(&row_2d, logits, &[_]c_int{ sh[0] - 1, 0 }, 2, &[_]c_int{ sh[0], sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
        }
    } else if (sh.len == 3) {
        const vocab = sh[2];
        if (sh[1] == 1) {
            try mlx.check(mlx.mlx_reshape(&row_2d, logits, &[_]c_int{ 1, vocab }, 2, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&row_2d, sliced, &[_]c_int{ 1, vocab }, 2, s));
        }
    } else {
        return error.InvalidLogitsShape;
    }

    var topk = try prepareArgmax(row_2d, suppress_mask, s);
    defer topk.deinit();
    const ev_arr = [_]mlx.mlx_array{ row_2d, topk.vals, topk.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    return pickReasoningRow(allocator, row_2d, 0, &topk, constraint, proto, suppress_mask, s);
}

/// True when appending `extra` to `loop_history` (`generated_ids[loop_guard_start..]`) triggers
/// the serial repetition-loop guard (`eos_ids.len > 0` and `degenerateTail != null`).
pub fn reasoningPrefixHitsLoop(
    allocator: std.mem.Allocator,
    eos_ids: []const u32,
    loop_history: []const u32,
    extra: []const u32,
) std.mem.Allocator.Error!bool {
    if (eos_ids.len == 0) return false;
    const total = loop_history.len + extra.len;
    if (total < loop_guard.degenerate_loop_min_span) return false;
    const buf = try allocator.alloc(u32, total);
    defer allocator.free(buf);
    @memcpy(buf[0..loop_history.len], loop_history);
    @memcpy(buf[loop_history.len..], extra);
    return loop_guard.degenerateTail(buf, 1) != null;
}

/// Truncate `drafts` to the longest prefix of pure interior `.reasoning` tokens:
/// stops before any EOS (including atomic closer), 3rd consecutive pad, protocol error,
/// or closer completion (phase transition / payload suffix).
pub fn truncateReasoningDrafts(
    proto: *const rp_mod.Protocol,
    pstate: *const rp_mod.State,
    token_bytes: *const token_mask.TokenBytes,
    eos_ids: []const u32,
    consecutive_pad: u32,
    drafts: []const u32,
    cap: u32,
) u32 {
    const limit: usize = @min(drafts.len, @as(usize, cap));
    if (limit == 0 or pstate.phase != .reasoning or pstate.recovering) return 0;

    var trial = pstate.*;
    var pad = consecutive_pad;
    var kept: u32 = 0;
    for (drafts[0..limit]) |tok| {
        if (isEosId(tok, eos_ids)) break;
        if (proto.closer_atomic) |aid| if (tok == aid) break;
        if (tok == 0 and pad + 1 >= 3) break;
        const bytes = if (tok < token_bytes.bytes.len) token_bytes.bytes[tok] else null;
        const suffix = rp_mod.observeProtocolToken(proto, &trial, tok, bytes);
        if (trial.invalid or suffix != null or trial.phase != .reasoning) break;
        if (tok == 0) pad += 1 else pad = 0;
        kept += 1;
    }
    return kept;
}

/// Walk verify rows `0..drafts.len` during `.reasoning` against an already-evaluated `(logits_2d, topk)`:
/// accepts pure interior `.reasoning` drafts that match `pickReasoningRow`, advancing `constraint.pstate`
/// and `consecutive_pad`, and stops before any mismatch, EOS, 3rd pad, closer completion, cap, or
/// provisional repetition-loop trigger so `loopGuardTick` fires at the exact same token index as serial.
pub fn acceptReasoningRows(
    allocator: std.mem.Allocator,
    logits_2d: mlx.mlx_array,
    topk: *const TopKBatch,
    drafts: []const u32,
    accepted_cap: u32,
    constraint: *Constraint,
    proto: *const rp_mod.Protocol,
    eos_ids: []const u32,
    consecutive_pad: *u32,
    loop_history: []const u32,
    anchor: u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !AcceptVerdict {
    var prov: []u32 = &.{};
    defer if (prov.len > 0) allocator.free(prov);
    var prov_len: usize = 0;
    var effective_cap = accepted_cap;
    if (eos_ids.len > 0 and loop_history.len + 1 + drafts.len >= loop_guard.degenerate_loop_min_span) {
        prov = try allocator.alloc(u32, loop_history.len + 1 + drafts.len);
        @memcpy(prov[0..loop_history.len], loop_history);
        prov[loop_history.len] = anchor;
        prov_len = loop_history.len + 1;
        if (prov_len >= loop_guard.degenerate_loop_min_span and loop_guard.degenerateTail(prov[0..prov_len], 1) != null) {
            effective_cap = 0;
        }
    }
    var accepted: u32 = 0;
    for (0..drafts.len + 1) |i| {
        const target = try pickReasoningRow(allocator, logits_2d, i, topk, constraint, proto, suppress_mask, s);
        if (i >= drafts.len or accepted >= effective_cap or target != drafts[i]) {
            return .{ .accepted = accepted, .next_token = target };
        }
        if (isEosId(target, eos_ids)) return .{ .accepted = accepted, .next_token = target };
        if (proto.closer_atomic) |aid| if (target == aid) return .{ .accepted = accepted, .next_token = target };
        if (target == 0 and consecutive_pad.* + 1 >= 3) return .{ .accepted = accepted, .next_token = target };
        var trial = constraint.pstate;
        const bytes = if (target < constraint.token_bytes.bytes.len) constraint.token_bytes.bytes[target] else null;
        const suffix = rp_mod.observeProtocolToken(proto, &trial, target, bytes);
        if (trial.invalid or suffix != null or trial.phase != .reasoning) {
            return .{ .accepted = accepted, .next_token = target };
        }
        constraint.pstate = trial;
        if (target == 0) consecutive_pad.* += 1 else consecutive_pad.* = 0;
        accepted += 1;
        if (prov.len > 0) {
            prov[prov_len] = target;
            prov_len += 1;
            if (prov_len >= loop_guard.degenerate_loop_min_span and loop_guard.degenerateTail(prov[0..prov_len], 1) != null) {
                const next_tok = try pickReasoningRow(allocator, logits_2d, i + 1, topk, constraint, proto, suppress_mask, s);
                return .{ .accepted = accepted, .next_token = next_tok };
            }
        }
    }
    unreachable;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;
const SchemaConstraint = @import("constraint.zig").SchemaConstraint;

fn makeTestVocab(gpa: std.mem.Allocator, n_junk: usize) !token_mask.TokenBytes {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    // Tokens 0..7 are clean JSON fragments + EOS ids; tokens 8..8+n_junk are illegal junk ("@" / "Z").
    const fixed = [_]?[]const u8{
        try a.dupe(u8, "{"),
        try a.dupe(u8, "\"ok\":"),
        try a.dupe(u8, "true"),
        try a.dupe(u8, "false"),
        try a.dupe(u8, "}"),
        null, // 5: primary EOS
        null, // 6: extra model EOS
        try a.dupe(u8, ","),
    };
    const total = fixed.len + n_junk;
    const vocab = try a.alloc(?[]const u8, total);
    @memcpy(vocab[0..fixed.len], &fixed);
    for (fixed.len..total) |i| {
        vocab[i] = try a.dupe(u8, "@");
    }
    return token_mask.TokenBytes.init(arena, vocab, 5);
}

fn referenceConstrainedArgmax(
    allocator: std.mem.Allocator,
    logits_row: mlx.mlx_array,
    constraint: *Constraint,
    eos_ids: []const u32,
    suppress_mask: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !u32 {
    return fallbackArgmaxRow(allocator, logits_row, 0, constraint, eos_ids, suppress_mask, s);
}

test "pickConstrainedSingle matches full buildMask + applyGrammarMask + argmax across ties, EOS, fallback, suppress, and dead grammar" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    // 80 junk tokens (> TOPK=64) so we can force all top-64 candidates to be illegal.
    var tb = try makeTestVocab(a, 80);
    defer tb.deinit();
    const eos_ids = [_]u32{ 5, 6 };

    const schema_src =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer parsed.deinit();

    var sc_fast: SchemaConstraint = undefined;
    try sc_fast.initFromValue(a, parsed.value, &tb);
    defer sc_fast.deinit();
    var sc_ref: SchemaConstraint = undefined;
    try sc_ref.initFromValue(a, parsed.value, &tb);
    defer sc_ref.deinit();

    const vocab = tb.bytes.len; // 88
    const padded_vocab = vocab + 8; // 96: 8 out-of-vocab padding rows
    const row_buf = try a.alloc(f32, padded_vocab);
    defer a.free(row_buf);

    // Case 1: rank-0 is illegal junk, rank-5 is legal `{` (id 0).
    @memset(row_buf, -10.0);
    for (8..13) |j| row_buf[j] = 10.0 - @as(f32, @floatFromInt(j - 8)) * 0.1;
    row_buf[0] = 5.0;
    {
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, null, s);
        try testing.expectEqual(@as(u32, 0), got);
        try testing.expectEqual(want, got);
    }

    // Advance both grammars through `{` and `"ok":`.
    try testing.expect(try token_mask.advanceToken(sc_fast.constraint.grammar, &tb, 0));
    try testing.expect(try token_mask.advanceToken(sc_ref.constraint.grammar, &tb, 0));
    try testing.expect(try token_mask.advanceToken(sc_fast.constraint.grammar, &tb, 1));
    try testing.expect(try token_mask.advanceToken(sc_ref.constraint.grammar, &tb, 1));

    // Case 2: exact tie between two legal tokens `true` (2) and `false` (3) -> lowest id (2) wins.
    @memset(row_buf, -10.0);
    row_buf[2] = 4.25;
    row_buf[3] = 4.25;
    row_buf[8] = 9.0; // illegal higher logit
    {
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, null, s);
        try testing.expectEqual(@as(u32, 2), got);
        try testing.expectEqual(want, got);
    }

    // Case 3: suppress_mask blocks `true` (2) -> `false` (3) wins.
    {
        const sm_buf = try a.alloc(bool, padded_vocab);
        defer a.free(sm_buf);
        @memset(sm_buf, false);
        sm_buf[2] = true;
        const sm = mlx.mlx_array_new_data(sm_buf.ptr, &[_]c_int{@intCast(padded_vocab)}, 1, .bool_);
        defer _ = mlx.mlx_array_free(sm);
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, sm, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, sm, s);
        try testing.expectEqual(@as(u32, 3), got);
        try testing.expectEqual(want, got);
    }

    // Case 4: ALL top-64 logits are illegal junk (ids 8..79) -> triggers fallback to `false` (3).
    @memset(row_buf, -10.0);
    for (8..80) |j| row_buf[j] = 5.0;
    row_buf[2] = -5.0;
    row_buf[3] = -4.0;
    {
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, null, s);
        try testing.expectEqual(@as(u32, 3), got);
        try testing.expectEqual(want, got);
    }

    // Case 5: all legal tokens have `-inf` -> matches `mlx_argmax_axis` picking id 0.
    @memset(row_buf, -std.math.inf(f32));
    row_buf[8] = 3.0; // illegal finite
    {
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, null, s);
        try testing.expectEqual(@as(u32, 0), got);
        try testing.expectEqual(want, got);
    }

    // Case 6: complete object -> extra EOS id (6) beats primary EOS (5) and illegal junk.
    try testing.expect(try token_mask.advanceToken(sc_fast.constraint.grammar, &tb, 2));
    try testing.expect(try token_mask.advanceToken(sc_ref.constraint.grammar, &tb, 2));
    try testing.expect(try token_mask.advanceToken(sc_fast.constraint.grammar, &tb, 4));
    try testing.expect(try token_mask.advanceToken(sc_ref.constraint.grammar, &tb, 4));
    @memset(row_buf, -10.0);
    row_buf[8] = 12.0; // illegal junk
    row_buf[5] = 2.0;
    row_buf[6] = 6.0;
    {
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &eos_ids, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &eos_ids, null, s);
        try testing.expectEqual(@as(u32, 6), got);
        try testing.expectEqual(want, got);
    }

    // Case 7: allowed == 0 (no EOS ids given on a complete grammar) -> marks grammar dead and picks
    // highest in-vocab token (never an out-of-vocab padding row >= 88!).
    @memset(row_buf, -10.0);
    row_buf[vocab + 2] = 99.0; // out-of-vocab padding row
    row_buf[12] = 7.5;
    {
        const no_eos = [_]u32{};
        var tb_no_eos = try makeTestVocab(a, 80);
        defer tb_no_eos.deinit();
        tb_no_eos.eos_id = null;
        sc_fast.constraint.token_bytes = &tb_no_eos;
        sc_ref.constraint.token_bytes = &tb_no_eos;
        const lg = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, 1, @intCast(padded_vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const lg2 = mlx.mlx_array_new_data(row_buf.ptr, &[_]c_int{ 1, @intCast(padded_vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg2);
        const got = try pickConstrainedSingle(a, lg, &sc_fast.constraint, &no_eos, null, s);
        const want = try referenceConstrainedArgmax(a, lg2, &sc_ref.constraint, &no_eos, null, s);
        try testing.expectEqual(@as(u32, 12), got);
        try testing.expectEqual(want, got);
        try testing.expect(sc_fast.constraint.grammar.isDead());
        try testing.expect(sc_ref.constraint.grammar.isDead());
    }
}

test "truncateDrafts + acceptConstrainedRows matches serial constrained decoding token-for-token" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    var tb = try makeTestVocab(a, 16);
    defer tb.deinit();
    const eos_ids = [_]u32{ 5, 6 };
    const vocab = tb.bytes.len;

    const schema_src =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer parsed.deinit();

    // Target model prefers [0="{", 1="\"ok\":", 3="false", 4="}", 5=EOS], with higher illegal logits at every step.
    const target_seq = [_]u32{ 0, 1, 3, 4, 5 };
    var logits_table: [target_seq.len][24]f32 = undefined;
    for (target_seq, 0..) |want_tok, pos| {
        @memset(&logits_table[pos], -5.0);
        logits_table[pos][9] = 12.0; // illegal junk always beats legal tokens on raw logits!
        logits_table[pos][want_tok] = 4.0;
        if (pos == 2) logits_table[pos][2] = 3.0; // `true` is legal runner-up below `false`
    }

    // 1. Serial reference rollout.
    var sc_ser: SchemaConstraint = undefined;
    try sc_ser.initFromValue(a, parsed.value, &tb);
    defer sc_ser.deinit();
    var serial_out: std.ArrayList(u32) = .empty;
    defer serial_out.deinit(a);
    for (0..target_seq.len) |pos| {
        const lg = mlx.mlx_array_new_data(&logits_table[pos], &[_]c_int{ 1, @intCast(vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const tok = try referenceConstrainedArgmax(a, lg, &sc_ser.constraint, &eos_ids, null, s);
        if (isEosId(tok, &eos_ids)) break;
        try testing.expect(try token_mask.advanceToken(sc_ser.constraint.grammar, &tb, tok));
        try serial_out.append(a, tok);
    }
    try testing.expectEqualSlices(u32, &.{ 0, 1, 3, 4 }, serial_out.items);
    try testing.expect(sc_ser.constraint.grammar.isComplete());

    // 2. Speculative constrained rollout with imperfect drafts:
    //    Round 1 (from t1=0): drafts [1, 2("true" -> mismatch!), 4, 8(illegal)] -> legal prefix [1, 2, 4]
    //      Row 0 picks 1 (accept!), row 1 picks 3 != 2 (reject -> rollback to 2 tokens [0, 1], next=3).
    //    Round 2 (from t1=3): drafts [4, 5(EOS -> truncated!), 8] -> legal prefix [4]
    //      Row 0 picks 4 (accept!), row 1 picks 5=EOS (bonus -> commit [3, 4], next=5).
    //    Round 3: t1=5 is EOS -> stop!
    var sc_spec: SchemaConstraint = undefined;
    try sc_spec.initFromValue(a, parsed.value, &tb);
    defer sc_spec.deinit();
    var spec_out: std.ArrayList(u32) = .empty;
    defer spec_out.deinit(a);
    var pad: u32 = 0;

    // Bootstrap t1 from pos 0 logits.
    var next_tok: u32 = blk: {
        const lg0 = mlx.mlx_array_new_data(&logits_table[0], &[_]c_int{ 1, 1, @intCast(vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(lg0);
        break :blk try pickConstrainedSingle(a, lg0, &sc_spec.constraint, &eos_ids, null, s);
    };
    const proposed = [_][]const u32{
        &.{ 1, 2, 4, 8 },
        &.{ 4, 5, 8 },
    };
    var round_i: usize = 0;
    while (!isEosId(next_tok, &eos_ids)) : (round_i += 1) {
        const base_pos = spec_out.items.len;
        const t1 = next_tok;
        try testing.expect(try token_mask.advanceToken(sc_spec.constraint.grammar, &tb, t1));
        if (t1 == 0) pad += 1 else pad = 0;

        const raw_drafts = proposed[round_i];
        const legal_n = try token_mask.truncateDrafts(sc_spec.constraint.grammar, &tb, &eos_ids, pad, raw_drafts, 8);
        const legal_drafts = raw_drafts[0..legal_n];
        if (round_i == 0) try testing.expectEqual(@as(u32, 3), legal_n); // truncated before illegal 8
        if (round_i == 1) try testing.expectEqual(@as(u32, 1), legal_n); // truncated before EOS 5

        // Build [legal_n + 1, vocab] verify logits from positions [base_pos + 1 .. base_pos + 1 + legal_n + 1].
        const rows = legal_n + 1;
        const flat = try a.alloc(f32, rows * vocab);
        defer a.free(flat);
        for (0..rows) |r| {
            @memcpy(flat[r * vocab ..][0..vocab], logits_table[base_pos + 1 + r][0..vocab]);
        }
        const vl = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{ @intCast(rows), @intCast(vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(vl);
        var topk = try prepareTopK(vl, null, s);
        defer topk.deinit();
        const ev_arr = [_]mlx.mlx_array{ vl, topk.vals, topk.ids };
        const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const v = try acceptConstrainedRows(a, vl, &topk, legal_drafts, 8, &sc_spec.constraint, &eos_ids, &pad, null, s);
        try spec_out.append(a, t1);
        try spec_out.appendSlice(a, legal_drafts[0..v.accepted]);
        next_tok = v.next_token;
    }

    try testing.expectEqualSlices(u32, serial_out.items, spec_out.items);
    try testing.expectEqual(@as(u32, 5), next_tok);
    try testing.expect(sc_spec.constraint.grammar.isComplete());
}

test "reasoning phase constrained spec matches applyReasoningMask + argmax and stops cleanly at closer/EOS" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    // Custom vocab: 0=pad, 1="think", 2=" more", 3="</think>BAD", 4="</think>{", 5=atomic </think> (null),
    // 6=EOS (null), 7="\"ok\":true}".
    var arena = std.heap.ArenaAllocator.init(a);
    var alloc = arena.allocator();
    const fixed = [_]?[]const u8{
        try alloc.dupe(u8, " "),
        try alloc.dupe(u8, "think"),
        try alloc.dupe(u8, " more"),
        try alloc.dupe(u8, "</think>BAD"),
        try alloc.dupe(u8, "</think>{"),
        null, // 5: atomic </think>
        null, // 6: EOS
        try alloc.dupe(u8, "\"ok\":true}"),
    };
    const vocab_arr = try alloc.alloc(?[]const u8, fixed.len);
    @memcpy(vocab_arr, &fixed);
    var tb = try token_mask.TokenBytes.init(arena, vocab_arr, 6);
    defer tb.deinit();

    const schema_src =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer parsed.deinit();

    var proto: rp_mod.Protocol = .{ .kind = .bare_think, .initial_phase = .reasoning, .closer_atomic = 5 };
    _ = proto.setCloser(rp_mod.BARE_THINK_CLOSER);
    const span_cands = [_]u32{ 3, 4 };
    proto.closer_span_candidates = &span_cands;

    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    sc.deferWithProtocol(&proto);
    try testing.expectEqual(rp_mod.Phase.reasoning, sc.constraint.pstate.phase);

    const eos_ids = [_]u32{6};
    // Truncation stops before closer (4, 5), EOS (6), and 3rd pad (0,0,0).
    try testing.expectEqual(@as(u32, 2), truncateReasoningDrafts(&proto, &sc.constraint.pstate, &tb, &eos_ids, 0, &.{ 1, 2, 5, 1 }, 8));
    try testing.expectEqual(@as(u32, 1), truncateReasoningDrafts(&proto, &sc.constraint.pstate, &tb, &eos_ids, 0, &.{ 1, 4, 7 }, 8));
    try testing.expectEqual(@as(u32, 1), truncateReasoningDrafts(&proto, &sc.constraint.pstate, &tb, &eos_ids, 0, &.{ 1, 6, 2 }, 8));
    try testing.expectEqual(@as(u32, 2), truncateReasoningDrafts(&proto, &sc.constraint.pstate, &tb, &eos_ids, 0, &.{ 0, 0, 0, 1 }, 8));

    // Row 0: token 3 ("</think>BAD") has highest logit (10.0) but invalid JSON suffix -> MUST be masked out;
    //        token 2 (" more", logit 9.0) must win (matches draft[0] = 2).
    // Row 1: token 4 ("</think>{", logit 10.0) is valid crosser -> wins and is returned as next_token (not absorbed in reasoning).
    var flat: [2 * 8]f32 = @splat(0.0);
    flat[0 * 8 + 3] = 10.0;
    flat[0 * 8 + 2] = 9.0;
    flat[1 * 8 + 4] = 10.0;
    flat[1 * 8 + 1] = 8.0;
    const vl = mlx.mlx_array_new_data(&flat, &[_]c_int{ 2, 8 }, 2, .float32);
    defer _ = mlx.mlx_array_free(vl);
    var topk = try prepareTopK(vl, null, s);
    defer topk.deinit();
    const ev_arr = [_]mlx.mlx_array{ vl, topk.vals, topk.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    var pad: u32 = 0;
    const v = try acceptReasoningRows(a, vl, &topk, &.{2}, 8, &sc.constraint, &proto, &eos_ids, &pad, &.{}, 1, null, s);
    try testing.expectEqual(@as(u32, 1), v.accepted);
    try testing.expectEqual(@as(u32, 4), v.next_token);
    // pstate stays in `.reasoning` until the next tick commits `next_token = 4`.
    try testing.expectEqual(rp_mod.Phase.reasoning, sc.constraint.pstate.phase);
}

test "prepareArgmax fast path catches legal NaN outside top-64 and falls back to single-row topK" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    // 80 junk tokens (> TOPK=64) so a legal NaN at token 0 sits outside sorted finite top-64.
    var tb = try makeTestVocab(a, 80);
    defer tb.deinit();
    const schema_src =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer parsed.deinit();

    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();

    const V: usize = 8 + 80;
    // Row 0: token 0 ("{") is NaN, while 70 illegal junk tokens have finite logits 10.0..79.0.
    // Full masked argmax picks NaN token 0; prepareArgmax must also pick token 0 (not miss NaN).
    // Row 1: illegal token 10 has highest finite logit 50.0, legal token 0 ("{") has 20.0 ->
    // prepareArgmax misses argmax, proves row NaN-free, and single-row topK picks token 0.
    var flat = try a.alloc(f32, 2 * V);
    defer a.free(flat);
    @memset(flat, 0.0);
    flat[0 * V + 0] = std.math.nan(f32);
    for (8..8 + 70) |j| flat[0 * V + j] = @floatFromInt(j);
    flat[1 * V + 10] = 50.0;
    flat[1 * V + 0] = 20.0;

    const vl = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{ 2, @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(vl);
    var am = try prepareArgmax(vl, null, s);
    defer am.deinit();
    const ev_arr = [_]mlx.mlx_array{ vl, am.vals, am.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    const eos_ids = [_]u32{5};
    try testing.expectEqual(@as(u32, 0), try pickConstrainedRow(a, vl, 0, &am, &sc.constraint, &eos_ids, null, s));
    try testing.expectEqual(@as(u32, 0), try pickConstrainedRow(a, vl, 1, &am, &sc.constraint, &eos_ids, null, s));
}

test "acceptReasoningRows stops on exact repetition-loop threshold so loopGuardTick matches serial" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    var arena = std.heap.ArenaAllocator.init(a);
    var alloc = arena.allocator();
    const fixed = [_]?[]const u8{
        try alloc.dupe(u8, " "),
        try alloc.dupe(u8, "a"),
        try alloc.dupe(u8, "b"),
        null, // 3: atomic </think>
        null, // 4: EOS
    };
    const vocab_arr = try alloc.alloc(?[]const u8, fixed.len);
    @memcpy(vocab_arr, &fixed);
    var tb = try token_mask.TokenBytes.init(arena, vocab_arr, 4);
    defer tb.deinit();

    const schema_src =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer parsed.deinit();

    var proto: rp_mod.Protocol = .{ .kind = .bare_think, .initial_phase = .reasoning, .closer_atomic = 3 };
    _ = proto.setCloser(rp_mod.BARE_THINK_CLOSER);

    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    sc.deferWithProtocol(&proto);

    // 126 repeats of token 1 already committed + anchor token 1 (127th).
    // Draft [1 (128th -> hits degenerate_loop_min_span=128!), 2 (129th -> would break exact cycle!)].
    var hist: [126]u32 = @splat(1);
    var flat: [3 * 5]f32 = @splat(0.0);
    flat[0 * 5 + 1] = 10.0; // row 0 picks draft[0] = 1 (128th repeat)
    flat[1 * 5 + 2] = 10.0; // row 1 picks draft[1] = 2 (129th token, must NOT be absorbed!)
    flat[2 * 5 + 2] = 10.0;
    const vl = mlx.mlx_array_new_data(&flat, &[_]c_int{ 3, 5 }, 2, .float32);
    defer _ = mlx.mlx_array_free(vl);
    var am = try prepareArgmax(vl, null, s);
    defer am.deinit();
    const ev_arr = [_]mlx.mlx_array{ vl, am.vals, am.ids };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    var pad: u32 = 0;
    const eos_ids = [_]u32{4};
    const v = try acceptReasoningRows(a, vl, &am, &.{ 1, 2 }, 8, &sc.constraint, &proto, &eos_ids, &pad, &hist, 1, null, s);
    // Must stop right after accepting the 128th repeat (accepted=1), NOT absorb token 2!
    try testing.expectEqual(@as(u32, 1), v.accepted);
    try testing.expectEqual(@as(u32, 2), v.next_token);
}
