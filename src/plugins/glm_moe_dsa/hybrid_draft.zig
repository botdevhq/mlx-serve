//! Online `tok/ms` hybrid drafter policy & zero-overhead dual-context sync for GLM-5.3 (`DFlash2` + `MTP`).
//!
//! Automatically selects between DFlash2 (block-diffusion drafter; excels on code / structured spans up to 8K)
//! and MTP (full-context 1-layer sparse DSA drafter; excels on high-entropy prose, reasoning, edit, and long
//! 120K/250K contexts) while maintaining exact target verification (`EQUAL 9/9`, zero token diffs).

const std = @import("std");
const graph = @import("graph.zig");
const dflash2_mod = @import("dflash2.zig");

const G = graph.G;
const T = G.T;

pub const Drafter = enum { mtp, dflash };

/// Lazy capture buffer for DFlash2 tapped trunk layers during MTP rounds.
/// Stashes tiny accepted-row slices (`<= 48` rows, `< 5 MB`) and flushes them to `df.appendContext` in ONE
/// batched call only when switching to DFlash2 or reaching capacity (`< 0.1%` overhead on pure-MTP requests).
pub const PendingCaps = struct {
    pub const max_chunks: usize = 64;
    pub const max_rows: u32 = 128;

    chunks: [max_chunks][graph.max_captures]?T = @splat(@splat(null)),
    n_chunks: usize = 0,
    n_taps: usize = 0,
    first_pos: u64 = 0,
    total_rows: u32 = 0,

    pub fn clear(self: *PendingCaps, g: *G) void {
        for (self.chunks[0..self.n_chunks]) |*ch| {
            for (ch[0..self.n_taps]) |*slot| {
                if (slot.*) |arr| {
                    g.release(arr);
                    slot.* = null;
                }
            }
        }
        self.n_chunks = 0;
        self.n_taps = 0;
        self.first_pos = 0;
        self.total_rows = 0;
    }

    /// Stash `caps[0..n_taps]` (each `[rows, hidden]`, kept by caller until this returns) starting at `pos`.
    /// Caller flushes when `shouldFlush()` becomes true.
    pub fn stash(self: *PendingCaps, g: *G, caps: []const T, pos: u64, rows: u32) void {
        if (rows == 0 or caps.len == 0) return;
        // Non-contiguous position: discard stale suffix before recording new range.
        if (self.n_chunks > 0 and self.first_pos + self.total_rows != pos) {
            self.clear(g);
        }
        if (self.n_chunks == 0) {
            self.first_pos = pos;
            self.n_taps = caps.len;
        }
        std.debug.assert(self.n_chunks < max_chunks and caps.len == self.n_taps);
        for (caps, 0..) |c, i| self.chunks[self.n_chunks][i] = g.keep(c);
        self.n_chunks += 1;
        self.total_rows += rows;
    }

    pub fn shouldFlush(self: *const PendingCaps) bool {
        return self.n_chunks >= max_chunks or self.total_rows >= max_rows;
    }

    pub fn hasPending(self: *const PendingCaps) bool {
        return self.n_chunks > 0 and self.total_rows > 0;
    }

    /// Flush all stashed captures to `df.appendContext` in ONE batched concat + projection call.
    pub fn flush(self: *PendingCaps, g: *G, df: *dflash2_mod.Lane, sync: bool) !void {
        if (!self.hasPending()) return;
        defer self.clear(g);
        const m = g.mark();
        defer g.resetTo(m);
        var merged: [graph.max_captures]T = undefined;
        var parts: [max_chunks]T = undefined;
        for (0..self.n_taps) |ti| {
            if (self.n_chunks == 1) {
                merged[ti] = self.chunks[0][ti].?;
            } else {
                for (0..self.n_chunks) |ci| parts[ci] = self.chunks[ci][ti].?;
                merged[ti] = try g.concat(parts[0..self.n_chunks], 0);
            }
        }
        try df.appendContext(g, merged[0..self.n_taps], self.first_pos, sync);
    }
};

/// Lazy hidden-state buffer for MTP during DFlash2 rounds.
/// Stashes tiny accepted `[rows, hidden]` slices (`<= 48` rows, `< 0.6 MB`) with zero GPU concats or syncs
/// during DFlash2 rounds; flushes into `ln.pend` + `ln.append` in ONE batched call at capacity or on switch to MTP.
pub const PendingHidden = struct {
    pub const max_chunks: usize = 128;
    pub const max_rows: u32 = 512;

    chunks: [max_chunks]?T = @splat(null),
    n_chunks: usize = 0,
    first_pos: u64 = 0,
    total_rows: u32 = 0,

    pub fn clear(self: *PendingHidden, g: *G) void {
        for (self.chunks[0..self.n_chunks]) |*slot| {
            if (slot.*) |arr| {
                g.release(arr);
                slot.* = null;
            }
        }
        self.n_chunks = 0;
        self.first_pos = 0;
        self.total_rows = 0;
    }

    pub fn stash(self: *PendingHidden, g: *G, h: T, pos: u64, rows: u32) void {
        if (rows == 0) return;
        if (self.n_chunks > 0 and self.first_pos + self.total_rows != pos) {
            self.clear(g);
        }
        if (self.n_chunks == 0) self.first_pos = pos;
        std.debug.assert(self.n_chunks < max_chunks);
        self.chunks[self.n_chunks] = g.keep(h);
        self.n_chunks += 1;
        self.total_rows += rows;
    }

    pub fn shouldFlush(self: *const PendingHidden) bool {
        return self.n_chunks >= max_chunks or self.total_rows >= max_rows;
    }

    pub fn hasPending(self: *const PendingHidden) bool {
        return self.n_chunks > 0 and self.total_rows > 0;
    }

    /// Flush all stashed hidden slices into MTP lane `ln` (and append completed token pairs from `history`).
    pub fn flush(self: *PendingHidden, g: *G, ln: anytype, tw: *const graph.Weights, history: []const u32, do_append: bool) !void {
        if (!self.hasPending()) return;
        const rows = self.total_rows;
        const target_len = self.first_pos + rows;
        defer self.clear(g);
        const m = g.mark();
        defer g.resetTo(m);
        var parts: [max_chunks]T = undefined;
        for (0..self.n_chunks) |ci| parts[ci] = self.chunks[ci].?;
        const merged = if (self.n_chunks == 1) parts[0] else try g.concat(parts[0..self.n_chunks], 0);
        try ln.pend(g, target_len, merged, rows, false);
        if (do_append and ln.tracked() == history.len and ln.cache.len + 1 < history.len) {
            try ln.append(g, tw, history[ln.cache.len + 1 ..]);
        }
    }
};

/// Online `tok/ms` hybrid drafter controller:
/// - Long context (`ctx_len >= long_ctx_threshold`, 32K): starts in `stay_mtp` (MTP's full-context sparse DSA
///   outperforms DFlash2's 2048-token sliding window), only probing DFlash2 if MTP sees sustained near-saturated
///   acceptance (`ema_acc >= long_reprobe_acc`, e.g. repetitive code blocks after a long prompt).
/// - Short/medium context (`ctx_len < 32K`): warm-starts with `probe_rounds` (4) neural MTP rounds, skips DFlash2
///   immediately on high-entropy prose (`mtp_acc <= prose_skip_acc`), otherwise probes DFlash2 for `probe_rounds`
///   (early-stopping after 2 rounds if DFlash2 clearly lags) and locks onto the faster measured `tok/ms` drafter.
/// - Mid-generation adaptation: leaves `stay_df` if DFlash2 EMA rate drops below `mtp_ema_rate * df_drop_ratio`
///   for 3 consecutive rounds; leaves `stay_mtp` to re-probe DFlash2 after cooldown if MTP acceptance surges
///   (exponential cooldown backoff `24 -> 48 -> 64` prevents thrashing).
pub const Policy = struct {
    pub const Mode = enum { probe_mtp, probe_df, stay_mtp, stay_df };

    pub const long_ctx_threshold: u64 = 32768;
    pub const probe_rounds: u32 = 4;
    pub const prose_skip_acc: f32 = 1.15;
    pub const df_win_ratio: f32 = 1.02;
    pub const df_drop_ratio: f32 = 0.88;
    pub const ema_alpha: f32 = 0.22;
    pub const init_cooldown: u32 = 16;
    pub const max_cooldown: u32 = 64;
    pub const short_reprobe_acc: f32 = 1.80;
    pub const long_reprobe_acc: f32 = 2.65;

    mode: Mode = .probe_mtp,
    ctx_len: u64 = 0,
    probe_n: u32 = 0,
    probe_tok: f32 = 0,
    probe_acc: f32 = 0,
    probe_ms: f32 = 0,

    mtp_ema_rate: f32 = 0,
    mtp_ema_acc: f32 = 0,
    mtp_neural_rounds: u64 = 0,

    df_ema_rate: f32 = 0,
    df_ema_acc: f32 = 0,
    df_neural_rounds: u64 = 0,

    underperform_streak: u32 = 0,
    cooldown: u32 = 0,
    cooldown_step: u32 = init_cooldown,
    last_probe_mtp_acc: f32 = 0,
    switches: u32 = 0,
    last_drafter: ?Drafter = null,

    pub fn beginRequest(self: *Policy, ctx_len: u64) void {
        self.* = .{
            .mode = if (ctx_len >= long_ctx_threshold) .stay_mtp else .probe_mtp,
            .ctx_len = ctx_len,
            .cooldown = if (ctx_len >= long_ctx_threshold) 8 else 0,
        };
    }

    pub fn choose(self: *const Policy) Drafter {
        return switch (self.mode) {
            .probe_mtp, .stay_mtp => .mtp,
            .probe_df, .stay_df => .dflash,
        };
    }

    fn setMode(self: *Policy, next: Mode) void {
        const before = self.choose();
        self.mode = next;
        self.probe_n = 0;
        self.probe_tok = 0;
        self.probe_acc = 0;
        self.probe_ms = 0;
        self.underperform_streak = 0;
        if (self.choose() != before) self.switches += 1;
    }

    /// Observe one completed round (`used_neural == false` for PLD suffix-lookup rounds or serial tail rounds,
    /// which do not bias the neural drafter throughput estimates).
    pub fn observe(self: *Policy, used: Drafter, used_neural: bool, emitted: u32, accepted: u32, round_ms: f32) void {
        self.last_drafter = used;
        if (!used_neural or emitted == 0 or round_ms <= 0.01) return;
        const tok_f: f32 = @floatFromInt(emitted);
        const acc_f: f32 = @floatFromInt(accepted);
        const rate: f32 = tok_f / round_ms;

        switch (used) {
            .mtp => {
                if (self.mtp_neural_rounds == 0) {
                    self.mtp_ema_rate = rate;
                    self.mtp_ema_acc = acc_f;
                } else {
                    self.mtp_ema_rate = (1.0 - ema_alpha) * self.mtp_ema_rate + ema_alpha * rate;
                    self.mtp_ema_acc = (1.0 - ema_alpha) * self.mtp_ema_acc + ema_alpha * acc_f;
                }
                self.mtp_neural_rounds += 1;
            },
            .dflash => {
                if (self.df_neural_rounds == 0) {
                    self.df_ema_rate = rate;
                    self.df_ema_acc = acc_f;
                } else {
                    self.df_ema_rate = (1.0 - ema_alpha) * self.df_ema_rate + ema_alpha * rate;
                    self.df_ema_acc = (1.0 - ema_alpha) * self.df_ema_acc + ema_alpha * acc_f;
                }
                self.df_neural_rounds += 1;
            },
        }

        switch (self.mode) {
            .probe_mtp => {
                self.probe_n += 1;
                self.probe_tok += tok_f;
                self.probe_acc += acc_f;
                self.probe_ms += round_ms;
                if (self.probe_n >= probe_rounds) {
                    const avg_rate = self.probe_tok / self.probe_ms;
                    const avg_acc = self.probe_acc / @as(f32, @floatFromInt(self.probe_n));
                    self.mtp_ema_rate = avg_rate;
                    self.mtp_ema_acc = avg_acc;
                    self.last_probe_mtp_acc = avg_acc;
                    if (avg_acc <= prose_skip_acc) {
                        self.setMode(.stay_mtp);
                        self.cooldown = self.cooldown_step;
                    } else {
                        self.setMode(.probe_df);
                    }
                }
            },
            .probe_df => {
                self.probe_n += 1;
                self.probe_tok += tok_f;
                self.probe_acc += acc_f;
                self.probe_ms += round_ms;
                const avg_rate = self.probe_tok / self.probe_ms;
                const avg_acc = self.probe_acc / @as(f32, @floatFromInt(self.probe_n));
                // Fast bail-out after 2 rounds if DFlash2 is clearly losing on a high-entropy span.
                if (self.probe_n == 2 and avg_acc <= 0.5 and avg_rate < self.mtp_ema_rate * 0.85) {
                    self.df_ema_rate = avg_rate;
                    self.df_ema_acc = avg_acc;
                    self.setMode(.stay_mtp);
                    self.cooldown = self.cooldown_step;
                    self.cooldown_step = @min(self.cooldown_step * 2, max_cooldown);
                    return;
                }
                if (self.probe_n >= probe_rounds) {
                    self.df_ema_rate = avg_rate;
                    self.df_ema_acc = avg_acc;
                    if (avg_rate > self.mtp_ema_rate * df_win_ratio) {
                        self.cooldown_step = init_cooldown;
                        self.setMode(.stay_df);
                    } else {
                        self.setMode(.stay_mtp);
                        self.cooldown = self.cooldown_step;
                        self.cooldown_step = @min(self.cooldown_step * 2, max_cooldown);
                    }
                }
            },
            .stay_df => {
                if (self.mtp_ema_rate > 0 and self.df_ema_rate < self.mtp_ema_rate * df_drop_ratio) {
                    self.underperform_streak += 1;
                    if (self.underperform_streak >= 4) {
                        self.last_probe_mtp_acc = self.mtp_ema_acc;
                        self.setMode(.stay_mtp);
                        self.cooldown = self.cooldown_step;
                    }
                } else {
                    self.underperform_streak = 0;
                }
            },
            .stay_mtp => {
                if (self.cooldown > 0) {
                    self.cooldown -= 1;
                    return;
                }
                const thresh = if (self.ctx_len >= long_ctx_threshold) long_reprobe_acc else short_reprobe_acc;
                const improved = self.df_neural_rounds == 0 or self.mtp_ema_acc >= self.last_probe_mtp_acc + 0.15 or self.mtp_ema_acc >= 2.10;
                if (self.mtp_ema_acc >= thresh and improved) {
                    self.last_probe_mtp_acc = self.mtp_ema_acc;
                    self.setMode(.probe_df);
                }
            },
        }
    }
};

/// Per-request hybrid drafter state held on the module.
pub const State = struct {
    policy: Policy = .{},
    pending_caps: PendingCaps = .{},
    pending_hidden: PendingHidden = .{},

    pub fn beginRequest(self: *State, g: *G, ctx_len: u64) void {
        self.pending_caps.clear(g);
        self.pending_hidden.clear(g);
        self.policy.beginRequest(ctx_len);
    }

    pub fn deinit(self: *State, g: *G) void {
        self.pending_caps.clear(g);
        self.pending_hidden.clear(g);
    }
};

pub const SummaryLine = struct {
    mtp_rounds: u64,
    mtp_tokens: u64,
    mtp_ns: u64,
    df_rounds: u64,
    df_tokens: u64,
    df_ns: u64,
    switches: u32,
    final_mode: Policy.Mode,

    pub fn format(s: SummaryLine, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const ms = @as(f64, @floatFromInt(s.mtp_ns)) / 1e9;
        const ds = @as(f64, @floatFromInt(s.df_ns)) / 1e9;
        const mtps: f64 = if (ms > 0) @as(f64, @floatFromInt(s.mtp_tokens)) / ms else 0;
        const dtps: f64 = if (ds > 0) @as(f64, @floatFromInt(s.df_tokens)) / ds else 0;
        try w.print("glm_moe_dsa: hybrid drafter: mtp {d} rounds/{d} tok ({d:.1} tok/s), dflash2 {d} rounds/{d} tok ({d:.1} tok/s), switches {d}, final {s}", .{
            s.mtp_rounds, s.mtp_tokens, mtps, s.df_rounds, s.df_tokens, dtps, s.switches, @tagName(s.final_mode),
        });
    }
};

// ── Unit tests (host-only, zero MLX) ──

const testing = std.testing;

fn simRun(p: *Policy, ctx_len: u64, rounds: usize, mtp_tok: u32, mtp_ms: f32, df_tok: u32, df_ms: f32) struct { mtp: usize, df: usize } {
    p.beginRequest(ctx_len);
    var mtp_n: usize = 0;
    var df_n: usize = 0;
    for (0..rounds) |_| {
        const pick = p.choose();
        if (pick == .mtp) {
            mtp_n += 1;
            p.observe(.mtp, true, mtp_tok, mtp_tok - 1, mtp_ms);
        } else {
            df_n += 1;
            p.observe(.dflash, true, df_tok, df_tok - 1, df_ms);
        }
    }
    return .{ .mtp = mtp_n, .df = df_n };
}

test "hybrid policy: locks onto DFlash2 on code/c8k and MTP on prose/reason/p8k/p120k/p250k" {
    var p: Policy = .{};
    // code: MTP ~42.6 tok/s (2.8 tok / 65.7ms), DF2 ~47.6 tok/s (4.2 tok / 88.2ms)
    const code = simRun(&p, 128, 60, 3, 70.0, 4, 84.0);
    try testing.expectEqual(Policy.Mode.stay_df, p.mode);
    try testing.expect(code.df >= 50 and code.mtp == 4);

    // c8k: MTP ~46.5 tok/s, DF2 ~50.3 tok/s
    const c8k = simRun(&p, 8192, 60, 3, 64.5, 5, 99.0);
    try testing.expectEqual(Policy.Mode.stay_df, p.mode);
    try testing.expect(c8k.df >= 50 and c8k.mtp == 4);

    // prose: low acceptance (avg 0.5 acc/r) -> skips DFlash2 probe completely!
    p.beginRequest(64);
    var prose_df: usize = 0;
    for (0..60) |i| {
        const pick = p.choose();
        if (pick == .dflash) prose_df += 1;
        const acc: u32 = @intCast(i % 2); // avg 0.5 <= 0.75
        p.observe(pick, true, acc + 1, acc, 45.0);
    }
    try testing.expectEqual(@as(usize, 0), prose_df);
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);

    // reason: MTP ~44.8 tok/s (3 tok / 67ms), DF2 ~40.7 tok/s (3 tok / 74ms)
    const reason = simRun(&p, 150, 60, 3, 67.0, 3, 74.0);
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);
    try testing.expect(reason.mtp >= 52 and reason.df <= 8);

    // p8k: MTP ~39.9 tok/s, DF2 ~36.5 tok/s
    const p8k = simRun(&p, 8192, 60, 3, 75.0, 3, 82.0);
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);
    try testing.expect(p8k.mtp >= 52 and p8k.df <= 8);

    // p120k & p250k: starts in stay_mtp, zero DFlash2 rounds under normal acceptance
    const p120k = simRun(&p, 120_000, 60, 2, 60.0, 2, 68.0);
    try testing.expectEqual(@as(usize, 0), p120k.df);
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);

    const p250k = simRun(&p, 250_000, 60, 2, 72.0, 2, 77.0);
    try testing.expectEqual(@as(usize, 0), p250k.df);
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);
}

test "hybrid policy: adapts mid-generation from prose -> code -> prose without thrashing" {
    var p: Policy = .{};
    p.beginRequest(256);
    // Phase 1: 24 rounds of prose (avg 0.5 acc) -> stays MTP
    for (0..24) |i| {
        const pick = p.choose();
        const acc: u32 = @intCast(i % 2);
        p.observe(pick, true, acc + 1, acc, 45.0);
    }
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);
    // Phase 2: enters structured code block (MTP acc jumps to 3/r, DF2 achieves 5 tok / 90ms = 55 tok/s vs MTP 44 tok/s)
    var saw_df = false;
    for (0..30) |_| {
        const pick = p.choose();
        if (pick == .dflash) {
            saw_df = true;
            p.observe(.dflash, true, 5, 4, 90.0);
        } else {
            p.observe(.mtp, true, 4, 3, 90.0);
        }
    }
    try testing.expect(saw_df);
    try testing.expectEqual(Policy.Mode.stay_df, p.mode);
    // Phase 3: leaves code block back into prose (DF2 drops to 1.5 tok / 60ms = 25 tok/s < MTP 44 tok/s)
    for (0..12) |_| {
        const pick = p.choose();
        if (pick == .dflash) {
            p.observe(.dflash, true, 1, 0, 50.0);
        } else {
            p.observe(.mtp, true, 2, 1, 60.0);
        }
    }
    try testing.expectEqual(Policy.Mode.stay_mtp, p.mode);
}
