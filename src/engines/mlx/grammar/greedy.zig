//! Bit-exact constrained greedy token selection and speculative verify-row acceptance.
//!
//! Uses `topRanksDescending` (exact `(value desc, token_id asc)` shortlist) to pick the
//! highest-ranked grammar-legal token without walking the full vocabulary mask, and falls
//! back to `token_mask.buildMask` + `applyGrammarMask` + `mlx_argmax_axis` whenever all
//! top-K candidates are disallowed, `-inf`, `NaN`, or the grammar has zero legal tokens.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const token_mask = @import("../../../sdk/grammar/token_mask.zig");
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
/// `(logits_2d, topk)` pair, falling back to `fallbackArgmaxRow` on a top-K miss.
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

    var topk = try prepareTopK(row_2d, suppress_mask, s);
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
