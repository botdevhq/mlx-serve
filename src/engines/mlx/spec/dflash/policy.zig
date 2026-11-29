//! DFlash round policy for a sparse target, where a verify row is NOT free (GLM-5.3-Flash: every
//! extra row routes to more distinct experts). Pure data, no MLX: the generator feeds it each
//! round and reads the next decision back.
//!
//! A round drafts once, then verifies the first R rows (t1 and R - 1 drafts). R maximizes
//! emitted tokens per ms under (a) a per-position acceptance probability calibrated online
//! from the drafter's confidence and (b) the cost of an R-row verify. R = 1 is a plain round.
//! When drafts keep failing to pay for their own forward, drafting is skipped with a probe backoff.
const std = @import("std");

const spec_rounds = @import("../../../../sdk/spec/rounds.zig");

pub const MAX_ROWS = spec_rounds.MAX_ROWS;
pub const MAX_DRAFTS = spec_rounds.MAX_DRAFTS;
pub const Costs = spec_rounds.Costs;
pub const Choice = spec_rounds.Choice;
pub const chooseRows = spec_rounds.chooseRows;
pub const Calibration = spec_rounds.Calibration;
pub const CopyStats = spec_rounds.CopyStats;

/// GLM-5.3-Flash verify ladder on an M5 Ultra at 1k context (ms by rows, linear between).
const LADDER = [_][2]f32{ .{ 1, 17.7 }, .{ 2, 25.5 }, .{ 3, 29.6 }, .{ 4, 33.6 }, .{ 5, 36.8 }, .{ 6, 42.4 }, .{ 7, 44.8 }, .{ 8, 47.9 }, .{ 9, 51.1 }, .{ 12, 60.5 }, .{ 16, 69.1 } };

/// The ladder scaled so one row costs `plain_ms`: a faster or slower machine moves it whole.
pub fn priorCosts(plain_ms: f32) Costs {
    var out: Costs = undefined;
    out[0] = 0;
    const scale = plain_ms / LADDER[0][1];
    for (1..MAX_ROWS + 1) |r| {
        const rows: f32 = @floatFromInt(r);
        var ms: f32 = LADDER[LADDER.len - 1][1];
        for (LADDER[0 .. LADDER.len - 1], LADDER[1..]) |lo, hi| {
            if (rows <= hi[0]) {
                ms = lo[1] + (hi[1] - lo[1]) * (rows - lo[0]) / (hi[0] - lo[0]);
                break;
            }
        }
        out[r] = ms * scale;
    }
    return out;
}

/// A plain round's ms when nothing has been measured yet.
pub const PRIOR_PLAIN_MS: f32 = LADDER[0][1];

/// What a plain round costs, learned from the plain rounds themselves and nothing else: slowly, and by at
/// most a quarter per sample, so a stall or a foreign GPU job cannot pose as the machine's speed. With
/// `seed > 0` the first samples are taken whole, keeping the fastest, since a stall only reads slower.
pub const PlainCost = struct {
    ms: f32 = PRIOR_PLAIN_MS,
    /// Samples still taken whole, the least of them kept: a model the prior was not measured on (`seeded`).
    seed: u8 = 0,
    /// Next seed sample replaces `ms` instead of `@min(ms, sample)`: `seeded` starts at a finite prior for
    /// round-0 sizing, then replaces it on the first measured plain step even on a slower machine.
    replace_prior: bool = false,

    /// DSpark's: finite prior until measured, then learned from the first three plain rounds on this machine.
    pub const seeded: PlainCost = .{ .ms = PRIOR_PLAIN_MS, .seed = 3, .replace_prior = true };

    pub fn sample(self: *PlainCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (self.seed > 0) {
            self.seed -= 1;
            self.ms = if (self.replace_prior) ms else @min(self.ms, ms);
            self.replace_prior = false;
            return;
        }
        const bounded = std.math.clamp(ms, self.ms * 0.8, self.ms * 1.25);
        self.ms += 0.1 * (bounded - self.ms);
    }
};

/// Verify rows (t1 included) for a copy of up to `avail` drafts: each priced at this match's survival
/// against the verify ladder scaled to `plain_ms`.
pub fn copyRowsFor(copy: *const CopyStats, suffix: u32, avail: usize, plain_ms: f32) u32 {
    const costs = priorCosts(plain_ms);
    return spec_rounds.copyChoice(copy, suffix, avail, &costs).rows;
}
/// Whether this round drafts at all. Drafting costs a forward whether or not its rows are kept, so
/// a stretch where it does not pay is skipped with a probe backoff: each probe that loses doubles
/// the plain rounds before the next, a probe that wins clears the debt.
pub const Drafting = struct {
    /// Longest stretch of plain rounds between two probes.
    const MAX_PERIOD: u32 = 32;
    const ALPHA: f32 = 0.3;

    /// Averages over drafted rounds of the plain-round ms their tokens replaced and of the ms they took:
    /// the ratio weighs a round by its time, where a mean of per-round ratios swings on every short miss.
    gain: f32 = 0,
    wall: f32 = 0,
    /// Plain rounds still owed before the next draft.
    owed: u32 = 0,
    /// Plain rounds the next losing round will owe.
    period: u32 = 1,
    /// Rounds skipped, for stats.
    skipped: u64 = 0,
    /// Drafted rounds that followed a skip stretch.
    probes: u64 = 0,
    after_skip: bool = false,

    pub fn shouldDraft(self: *Drafting) bool {
        if (self.owed > 0) {
            self.owed -= 1;
            self.skipped += 1;
            self.after_skip = true;
            return false;
        }
        if (self.after_skip) self.probes += 1;
        self.after_skip = false;
        return true;
    }

    /// A round counts for at most this many times the rounds before it (the first: its own gain).
    const STALL: f32 = 2;

    /// A drafted round: `gain` = the ms of plain rounds its tokens would have cost, `took` = what it took. A stall (a
    /// kernel's first compile, a foreign GPU job) is not what a round costs, as for `PlainCost`.
    pub fn record(self: *Drafting, gain: f32, took: f32) void {
        const wall = @min(took, STALL * if (self.wall > 0) self.wall else gain);
        if (self.wall <= 0) {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (wall - self.wall);
        }
        if (self.gain >= self.wall) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period;
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }
};

/// Rows one DSpark group round verifies in all: the module batches its compiled stretches up to this many.
pub const MAX_GROUP_ROWS: u32 = 16;

pub const GroupCosts = [MAX_GROUP_ROWS + 1]f32;

/// Verify rows for slots sharing one batched verify. `p[k]` is slot k's per-draft acceptance as `chooseRows` reads it,
/// `costs[r]` the verify's ms at `r` rows in all, the slots' `t1` rows included. The most tokens any `r` rows buy are the
/// `r` likeliest drafts (a slot's in order), so the choice is the `r` with the best expected tokens per ms, the fewer
/// rows on a near tie. Writes slot k's drafts to verify to `drafts[k]`; returns the expected tokens.
pub fn chooseGroupRows(p: []const []const f32, costs: *const GroupCosts, drafts: []u32) f32 {
    return chooseGroupRowsLimited(p, costs, drafts, MAX_GROUP_ROWS);
}

pub fn chooseGroupRowsLimited(p: []const []const f32, costs: *const GroupCosts, drafts: []u32, row_limit: usize) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= row_limit and row_limit <= MAX_GROUP_ROWS);
    var alive: [MAX_GROUP_ROWS]f32 = @splat(1);
    var next: [MAX_GROUP_ROWS]u32 = @splat(0);
    var picks: [MAX_GROUP_ROWS]u8 = undefined;
    var tokens: [MAX_GROUP_ROWS + 1]f32 = undefined;
    tokens[n] = @floatFromInt(n);
    var r = n;
    while (r < row_limit) {
        var pick: ?usize = null;
        var gain: f32 = 0;
        for (p, 0..) |pk, k| {
            if (next[k] >= pk.len) continue;
            const g = alive[k] * (if (pk[next[k]] >= 0) @min(pk[next[k]], 1) else 0); // a NaN is no acceptance
            if (g > gain) {
                pick = k;
                gain = g;
            }
        }
        const k = pick orelse break;
        alive[k] = gain;
        next[k] += 1;
        picks[r - n] = @intCast(k);
        r += 1;
        tokens[r] = tokens[r - 1] + gain;
    }
    var best: f32 = 0;
    for (n..r + 1) |rr| best = @max(best, tokens[rr] / costs[rr]);
    var chosen = n;
    for (n..r + 1) |rr| if (tokens[rr] / costs[rr] >= best * (1 - spec_rounds.ROW_TIE)) {
        chosen = rr;
        break;
    };
    @memset(drafts[0..n], 0);
    for (picks[0 .. chosen - n]) |k| drafts[k] += 1;
    return tokens[chosen];
}

/// What a DSpark group round's verify costs: `base + per_state * states + per_row * (rows - states)` ms, one row a slot
/// being the group's plain step. Fitted on an M5 Ultra (`DSV41_GROUP`), scaled by what this machine's rounds took: slowly,
/// and by at most a quarter per sample (`PlainCost`'s rule).
pub const GroupCost = struct {
    const BASE: f32 = 12;
    const PER_STATE: f32 = 4.6;
    const PER_ROW: f32 = 4.4;

    scale: f32 = 1,
    row_scale: f32 = 1,
    seen_plain: bool = false,

    fn basePrior(states: usize) f32 {
        return BASE + PER_STATE * @as(f32, @floatFromInt(states));
    }

    fn prior(states: usize, rows: usize) f32 {
        return basePrior(states) + PER_ROW * @as(f32, @floatFromInt(rows -| states));
    }

    /// Seed the plain-step scale once from a measured 1-row `plain_ms`, before any group plain step runs.
    /// Per-row cost starts at 0.75 * scale (~3.3 ms/row at 16.5 ms plain, ~2.4 ms/row at 12.2 ms plain) and adapts online.
    pub fn seedPlain(self: *GroupCost, plain_ms: f32) void {
        if (self.seen_plain or !std.math.isFinite(plain_ms) or plain_ms <= 0) return;
        self.scale = plain_ms / basePrior(1);
        self.row_scale = self.scale * 0.75;
        self.seen_plain = true;
    }

    pub fn ms(self: *const GroupCost, states: usize, rows: usize) f32 {
        return self.scale * basePrior(states) + self.row_scale * PER_ROW * @as(f32, @floatFromInt(rows -| states));
    }

    /// What one more verify row costs.
    pub fn rowMs(self: *const GroupCost) f32 {
        return self.row_scale * PER_ROW;
    }

    /// The verify's ms by rows for a group of `states` slots (index = rows, below `states` unused).
    pub fn costs(self: *const GroupCost, states: usize) GroupCosts {
        var out: GroupCosts = @splat(0);
        for (states..MAX_GROUP_ROWS + 1) |r| out[r] = self.ms(states, r);
        return out;
    }

    /// A verify of `rows` rows over `states` slots took `took` ms.
    pub fn sample(self: *GroupCost, states: usize, rows: usize, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        // Ignore one-time Metal PSO compilation spikes once the machine's plain step is established.
        if (self.seen_plain and took > self.ms(states, rows) * 2.5) return;
        const extra = rows -| states;
        if (extra == 0) {
            const want = took / basePrior(states);
            self.scale += 0.1 * (std.math.clamp(want, self.scale * 0.8, self.scale * 1.25) - self.scale);
            if (!self.seen_plain) self.row_scale = self.scale;
            self.seen_plain = true;
            return;
        }
        if (!self.seen_plain) {
            const want = took / prior(states, rows);
            self.scale += 0.1 * (std.math.clamp(want, self.scale * 0.8, self.scale * 1.25) - self.scale);
            self.row_scale = self.scale;
            return;
        }
        const base_ms = self.scale * basePrior(states);
        const rem = took - base_ms;
        const raw_rs = if (rem > 0) rem / (PER_ROW * @as(f32, @floatFromInt(extra))) else 0.20 * self.scale;
        const target_rs = std.math.clamp(raw_rs, 0.20 * self.scale, 1.5 * self.scale);
        self.row_scale += 0.15 * (std.math.clamp(target_rs, self.row_scale * 0.8, self.row_scale * 1.25) - self.row_scale);
    }
};

/// Per-draft-position acceptance and the verify widths a request ran, for `[spec-stats]`.
pub const PositionStats = struct {
    reached: [MAX_DRAFTS]u64 = @splat(0),
    accepted: [MAX_DRAFTS]u64 = @splat(0),
    /// Rounds by verify rows; index = rows.
    rows: [MAX_ROWS + 1]u64 = @splat(0),

    /// A round that verified `drafts` drafts and kept `accepted` of them: it reached every position
    /// up to the first rejection and no further.
    pub fn record(self: *PositionStats, drafts: u32, accepted: u32) void {
        const m: usize = @min(drafts, MAX_DRAFTS);
        self.rows[m + 1] += 1;
        for (0..m) |k| {
            if (k > accepted) break;
            self.reached[k] += 1;
            if (k < accepted) self.accepted[k] += 1;
        }
    }

    /// `1.00/0.95/...`: conditional acceptance by draft position, down to the deepest one any round reached.
    pub fn formatAcc(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        for (self.reached, self.accepted, 0..) |reached, kept, k| {
            if (reached == 0) break;
            if (k > 0) w.writeAll("/") catch break;
            w.print("{d:.2}", .{@as(f32, @floatFromInt(kept)) / @as(f32, @floatFromInt(reached))}) catch break;
        }
        return w.buffered();
    }

    /// `1:12,2:3,8:100`: rounds by verify rows.
    pub fn formatRows(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        var first = true;
        for (self.rows, 0..) |n, rows| {
            if (n == 0) continue;
            if (!first) w.writeAll(",") catch break;
            first = false;
            w.print("{d}:{d}", .{ rows, n }) catch break;
        }
        return w.buffered();
    }
};

/// DeepSeek-V4.1-Flash 512 GB M5 Ultra verify cost ladders (ms by verify rows R=1..8):
/// - `DSV41_512_LADDER`: live post-tilefix (243a61d) measured verify ladder.
/// - `DSV41_512_DPF_LADDER`: post `--dec-proj-fast` (5f7938f) verify ladder.
/// Both eliminate GLM-5.3's artificial R=5->6 (+15.2%) cliff for DeepSeek-V4.1.
pub const DSV41_512_LADDER = [8]f32{ 16.36, 20.56, 23.65, 27.40, 30.70, 35.23, 39.33, 42.31 };
pub const DSV41_512_DPF_LADDER = [8]f32{ 16.34, 20.55, 23.54, 27.15, 29.61, 33.91, 37.48, 40.36 };
pub const DSV41_512_DRAFT_RATIO: f32 = 3.31 / 16.36;
pub const DSV41_512_DPF_DRAFT_RATIO: f32 = 3.25 / 16.34;
/// Width-scaled 512 M5 Ultra `stagebw` draft latency model: `draft_ms(B) = 1.85 + 0.29 * B` ms at `plain_ms = 16.34`
/// (`B=3 -> 2.72 ms`, `B=5 -> 3.30 ms`, `B=7 -> 3.88 ms`).
pub const DSV41_512_DRAFT_BASE_MS: f32 = 1.85;
pub const DSV41_512_DRAFT_PER_B_MS: f32 = 0.29;
pub const DSV41_512_DRAFT_PLAIN_REF_MS: f32 = 16.34;

/// Scale M5 Ultra `stagebw` draft latency by actual chosen draft width `B`, normalized to `plain_ms`.
pub fn draftMsForBlock(block: usize, plain_ms: f32) f32 {
    const b: f32 = @floatFromInt(@max(block, 1));
    return (DSV41_512_DRAFT_BASE_MS + DSV41_512_DRAFT_PER_B_MS * b) / DSV41_512_DRAFT_PLAIN_REF_MS * plain_ms;
}

/// DeepSeek-512 verify ladder scaled so one row costs `plain_ms` (extrapolated linearly past R=8).
pub fn dsv41Costs(plain_ms: f32, proj_fast: bool) Costs {
    const base = if (proj_fast) DSV41_512_DPF_LADDER else DSV41_512_LADDER;
    var out: Costs = undefined;
    out[0] = 0;
    const scale = plain_ms / base[0];
    const slope = base[base.len - 1] - base[base.len - 2];
    for (1..MAX_ROWS + 1) |r| {
        const ms = if (r <= base.len) base[r - 1] else base[base.len - 1] + slope * @as(f32, @floatFromInt(r - base.len));
        out[r] = ms * scale;
    }
    return out;
}

/// Bitmask for `MLX_SERVE_DSPARK_GROW_POLICY` (`--dspark-grow-policy` / `--dspark-grow-policy-parts`):
/// bit 0 = `grow` (EMA-gated --dspark-grow: ema >= 2.5 || acc >= 4),
/// bit 1 = `stagebw` (widen stagebw MXFP4 up/down to B=7..8, <= 24 picks, bit-identical to stagefp4),
/// bit 2 = `policy` (Dinkelbach true-round stopping with DeepSeek-512 verify cost ladder).
pub const grow_policy_grow_bit: u8 = 1;
pub const grow_policy_stagebw_bit: u8 = 2;
pub const grow_policy_policy_bit: u8 = 4;
pub const grow_policy_all_bits: u8 = grow_policy_grow_bit | grow_policy_stagebw_bit | grow_policy_policy_bit;

pub fn parseGrowPolicyParts(raw: []const u8) error{InvalidDsparkGrowPolicy}!u8 {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "off") or std.mem.eql(u8, trimmed, "none")) return 0;
    var mask: u8 = 0;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, trimmed, ",+ ");
    while (it.next()) |p| {
        count += 1;
        if (std.mem.eql(u8, p, "1") or std.mem.eql(u8, p, "on") or std.mem.eql(u8, p, "all")) {
            mask |= grow_policy_all_bits;
        } else if (std.mem.eql(u8, p, "grow")) {
            mask |= grow_policy_grow_bit;
        } else if (std.mem.eql(u8, p, "stagebw")) {
            mask |= grow_policy_stagebw_bit;
        } else if (std.mem.eql(u8, p, "policy")) {
            mask |= grow_policy_policy_bit;
        } else {
            return error.InvalidDsparkGrowPolicy;
        }
    }
    return if (count == 0) error.InvalidDsparkGrowPolicy else mask;
}

pub fn growPolicyMaskOf(raw: ?[]const u8) u8 {
    const v = raw orelse return 0;
    return parseGrowPolicyParts(v) catch 0;
}

/// Online renewal-reward (Dinkelbach) throughput tracker in plain-step units (`tok / (round_ms / plain_ms)`):
/// invariant to `plain_ms` shifts, unbiased across early rounds via exponential forgetting (`KEEP = 0.95`),
/// and floored at plain-step rate (`1.0 tok / plain_step`) so extra rows are never bought slower than plain decode.
pub const Dinkelbach = struct {
    pub const KEEP: f32 = 0.95;

    ema_tok: f32 = 0,
    ema_units: f32 = 0,

    /// Current shadow price `lambda` in tok/ms, or null before any stage round has been observed.
    pub fn lambda(self: *const Dinkelbach, plain_ms: f32) ?f32 {
        if (self.ema_units <= 0 or !std.math.isFinite(plain_ms) or plain_ms <= 0) return null;
        const rate_plain = @max(@as(f32, 1.0), self.ema_tok / self.ema_units);
        if (!std.math.isFinite(rate_plain)) return null;
        return rate_plain / plain_ms;
    }

    /// Record a completed stage round emitting `tokens` (= 1 + accepted) at modeled true round cost `round_ms`.
    pub fn observe(self: *Dinkelbach, tokens: u32, round_ms: f32, plain_ms: f32) void {
        if (!std.math.isFinite(round_ms) or round_ms <= 0 or !std.math.isFinite(plain_ms) or plain_ms <= 0) return;
        const units = round_ms / plain_ms;
        if (!std.math.isFinite(units) or units <= 0) return;
        self.ema_tok = self.ema_tok * KEEP + @as(f32, @floatFromInt(tokens));
        self.ema_units = self.ema_units * KEEP + units;
    }
};

/// Dinkelbach true-round stopping over `T(R) = draft_ms + costs[R]` (no artificial `ROW_TIE` cutoff):
/// - Before `lam` is established (round 0, `lam == null`), maximizes true-round rate `E[tok(R)] / (draft_ms + costs[R])`.
/// - Once `lam` (tok/ms) is tracked, maximizes renewal-reward surplus `E[tok(R)] - lam * (draft_ms + costs[R])`.
/// Strict tie margin (`1e-6`) favors fewer verify rows only on exact ties.
pub fn chooseRowsDinkelbach(p: []const f32, costs: *const Costs, draft_ms: f32, lam: ?f32) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= if (pk >= 0) @min(pk, 1) else 0; // a NaN is no acceptance
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    const d_ms: f32 = if (std.math.isFinite(draft_ms) and draft_ms >= 0) draft_ms else 0;
    var best_r: usize = 1;
    if (lam) |l| {
        if (!std.math.isFinite(l) or l <= 0) return .{ .rows = 1, .tokens = 1, .ms = costs[1] };
        var best_val: f32 = -std.math.inf(f32);
        for (1..n + 2) |r| {
            const t = d_ms + costs[r];
            if (!std.math.isFinite(t) or t <= 0) continue;
            const val = tokens[r] - l * t;
            if (val > best_val + 1e-6) {
                best_val = val;
                best_r = r;
            }
        }
    } else {
        var best_rate: f32 = -std.math.inf(f32);
        for (1..n + 2) |r| {
            const t = d_ms + costs[r];
            if (!std.math.isFinite(t) or t <= 0) continue;
            const rate = tokens[r] / t;
            if (rate > best_rate + 1e-6) {
                best_rate = rate;
                best_r = r;
            }
        }
    }
    return .{ .rows = @intCast(best_r), .tokens = tokens[best_r], .ms = costs[best_r] };
}

/// EMA-gated dynamic draft width (`B in {3, 5, 7}`) & `--dspark-grow` trigger:
/// - High-accept regime (`ema_acc >= 2.5 || accepted >= 4`): grow to `grow` (`B = 7`).
/// - Low-accept prose regime (`allow_shrink` and `ema_rows <= 2.6`): shrink to `SHRINK_BLOCK` (`B = 3`, ~2.72 ms draft).
/// - Mid regime (or round 0 before observations): stay at `base` (`B = 5`).
/// Uses exponential forgetting (`KEEP = 0.75`, steady-state alpha = 0.25) so early rounds are unbiased.
pub const GrowGate = struct {
    pub const KEEP: f32 = 0.75;
    pub const EMA_THRESHOLD: f32 = 2.5;
    pub const ACC_THRESHOLD: u32 = 4;
    pub const SHRINK_BLOCK: usize = 3;
    pub const SHRINK_ROWS_THRESHOLD: f32 = 2.6;

    ema_sum: f32 = 0,
    rows_sum: f32 = 0,
    ema_weight: f32 = 0,

    pub fn ema(self: *const GrowGate) f32 {
        return if (self.ema_weight > 0) self.ema_sum / self.ema_weight else 0;
    }

    pub fn emaRows(self: *const GrowGate) f32 {
        return if (self.ema_weight > 0) self.rows_sum / self.ema_weight else 0;
    }

    pub fn chooseBlock(
        ema_rows: f32,
        ema_acc: f32,
        accepted: u32,
        has_obs: bool,
        base: usize,
        grow: usize,
        allow_shrink: bool,
    ) usize {
        if (grow > base and ((has_obs and ema_acc >= EMA_THRESHOLD) or accepted >= ACC_THRESHOLD)) return grow;
        if (allow_shrink and has_obs and base > SHRINK_BLOCK and ema_rows <= SHRINK_ROWS_THRESHOLD) return SHRINK_BLOCK;
        return base;
    }

    /// Pure prediction of whether observing `accepted` would trigger grow (for `--dspark-queue` `next_block`).
    pub fn peekNext(self: *const GrowGate, accepted: u32) bool {
        const next_sum = self.ema_sum * KEEP + @as(f32, @floatFromInt(accepted));
        const next_weight = self.ema_weight * KEEP + 1;
        return (next_sum / next_weight) >= EMA_THRESHOLD or accepted >= ACC_THRESHOLD;
    }

    /// Pure prediction of the next draft block `B in {3, 5, 7}` if this round verifies `verified_rows` and accepts `accepted`.
    pub fn peekNextBlock(
        self: *const GrowGate,
        verified_rows: u32,
        accepted: u32,
        base: usize,
        grow: usize,
        allow_shrink: bool,
    ) usize {
        const next_sum = self.ema_sum * KEEP + @as(f32, @floatFromInt(accepted));
        const next_rows = self.rows_sum * KEEP + @as(f32, @floatFromInt(verified_rows));
        const next_weight = self.ema_weight * KEEP + 1;
        return chooseBlock(next_rows / next_weight, next_sum / next_weight, accepted, true, base, grow, allow_shrink);
    }

    /// Record a stage round's accepted drafts and return whether the next round should draft the grown block.
    pub fn observe(self: *GrowGate, accepted: u32) bool {
        self.ema_sum = self.ema_sum * KEEP + @as(f32, @floatFromInt(accepted));
        self.rows_sum = self.rows_sum * KEEP + @as(f32, @floatFromInt(accepted + 1));
        self.ema_weight = self.ema_weight * KEEP + 1;
        return self.ema() >= EMA_THRESHOLD or accepted >= ACC_THRESHOLD;
    }

    /// Record a stage round's verified rows (`d.len + 1`) and accepted drafts; return the next draft block `B in {3, 5, 7}`.
    pub fn observeRound(
        self: *GrowGate,
        verified_rows: u32,
        accepted: u32,
        base: usize,
        grow: usize,
        allow_shrink: bool,
    ) usize {
        self.ema_sum = self.ema_sum * KEEP + @as(f32, @floatFromInt(accepted));
        self.rows_sum = self.rows_sum * KEEP + @as(f32, @floatFromInt(verified_rows));
        self.ema_weight = self.ema_weight * KEEP + 1;
        return chooseBlock(self.emaRows(), self.ema(), accepted, true, base, grow, allow_shrink);
    }
};


const testing = std.testing;

fn approx(a: f32, b: f32) !void {
    try testing.expectApproxEqAbs(b, a, 0.02);
}

test "priorCosts: scaled to the measured plain step, never cheaper for more rows" {
    const c = priorCosts(17.7);
    try testing.expectApproxEqAbs(@as(f32, 17.7), c[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 25.5), c[2], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 47.9), c[8], 1e-3);
    var r: u32 = 2;
    while (r <= MAX_ROWS) : (r += 1) try testing.expect(c[r] >= c[r - 1]);
    // A faster machine's plain step moves the whole ladder with it.
    const half = priorCosts(8.85);
    try testing.expectApproxEqAbs(c[8] / 2, half[8], 1e-3);
}

test "chooseRows: a plain round when nothing pays, the whole chain when everything does" {
    const costs = priorCosts(17.7);
    const weak = [_]f32{ 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1 };
    try testing.expectEqual(@as(u32, 1), chooseRows(&weak, &costs).rows);
    const sure: [7]f32 = @splat(0.96);
    const c = chooseRows(&sure, &costs);
    try testing.expectEqual(@as(u32, 8), c.rows);
    try approx(c.tokens, 6.96);
    try approx(c.ms, 47.9);
}

test "chooseRows: a fifteen-draft chain is priced through its last row, and a poisoned input still answers" {
    const costs = priorCosts(17.7);
    const sure: [15]f32 = @splat(0.98);
    const c = chooseRows(&sure, &costs);
    try testing.expect(c.rows >= 8 and c.rows <= 16);
    // A NaN probability must not leave the function without a choice.
    const bad: [3]f32 = .{ std.math.nan(f32), 0.9, 0.9 };
    try testing.expect(chooseRows(&bad, &costs).rows >= 1);
}

test "chooseRows: the second row pays for its own +8 ms jump only past 48% acceptance" {
    const costs = priorCosts(17.7);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{0.40}, &costs).rows);
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{0.60}, &costs).rows);
}

test "chooseRows: rows past a poor draft are not bought for the confident draft behind it" {
    const costs = priorCosts(17.7);
    // Draft 1 almost never lands, so draft 2 is only reached 5% of the time.
    const c = chooseRows(&[_]f32{ 0.95, 0.05, 0.99, 0.99 }, &costs);
    try testing.expectEqual(@as(u32, 2), c.rows);
}

test "chooseRows: within 2% of the best rate the cheaper verify wins" {
    var costs: Costs = @splat(20.0);
    costs[1] = 10.0;
    costs[2] = 12.0;
    costs[3] = 12.2;
    // The third row buys 1.5% over two rows: not worth verifying.
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.5, 0.0958 }, &costs).rows);
    // At 15% it is.
    try testing.expectEqual(@as(u32, 3), chooseRows(&[_]f32{ 0.5, 0.5 }, &costs).rows);
}

// A drafted round is judged by `record(gain, wall)`: the plain-round ms its tokens would have cost, against
// the ms it took. Ten against ten is break-even.

test "PlainCost: a stall moves it little, a steady new speed is reached" {
    var c = PlainCost{};
    c.sample(400); // a compile stall, a foreign GPU job
    try testing.expect(c.ms > PRIOR_PLAIN_MS and c.ms < 18.5);
    var faster = PlainCost{};
    for (0..80) |_| faster.sample(14.0);
    try testing.expect(faster.ms < 14.5 and faster.ms >= 14.0);
    var slower = PlainCost{};
    for (0..80) |_| slower.sample(22.0);
    try testing.expect(slower.ms > 21.0 and slower.ms <= 22.0);
}

test "PlainCost: unseeded (DFlash) keeps the prior and walks from it, whatever the first samples read" {
    var c = PlainCost{};
    for (0..3) |_| c.sample(13.0);
    try testing.expect(c.ms > 16.5 and c.ms < PRIOR_PLAIN_MS);
    var slow = PlainCost{};
    for (0..3) |_| slow.sample(120.0);
    try testing.expect(slow.ms < 20.0);
    var ref = PlainCost{};
    var walked: f32 = PRIOR_PLAIN_MS;
    for ([_]f32{ 400, 13.0, 13.5, 14.0 }) |ms| {
        ref.sample(ms);
        walked += 0.1 * (std.math.clamp(ms, walked * 0.8, walked * 1.25) - walked);
        try approx(ref.ms, walked);
    }
}

test "PlainCost.seeded (DSpark): the first samples replace the prior, the fastest of them kept" {
    var c = PlainCost.seeded;
    c.sample(13.0);
    try approx(c.ms, 13.0);
    c.sample(19.0); // a slow tick among the seeds
    c.sample(12.2);
    try approx(c.ms, 12.2);
    c.sample(30.0); // seeded: back to the slow, bounded walk
    try testing.expect(c.ms > 12.2 and c.ms < 12.6);
    var stalled = PlainCost.seeded;
    for ([_]f32{ 400, 13.0, 13.5 }) |ms| stalled.sample(ms);
    try approx(stalled.ms, 13.0);
}

test "PlainCost.seeded (DSpark): a machine far slower than the prior is learned" {
    var c = PlainCost.seeded;
    for (0..80) |_| c.sample(120.0);
    try approx(c.ms, 120.0);
}

test "copyRowsFor: the rows chooseRows picks for a flat survival, t1 alone when the match has failed" {
    const c = CopyStats{};
    const costs = priorCosts(17.7);
    const p: [8]f32 = @splat(c.probability(20));
    try testing.expectEqual(chooseRows(&p, &costs).rows, copyRowsFor(&c, 20, 8, 17.7));
    try testing.expect(copyRowsFor(&c, 20, 8, 17.7) > 1);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&c, 20, 0, 17.7));
    var failing = CopyStats{};
    for (0..40) |_| failing.observe(20, 8, 0);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&failing, 20, 8, 17.7));
    try testing.expectEqual(copyRowsFor(&c, 20, MAX_DRAFTS, 17.7), copyRowsFor(&c, 20, 100, 17.7));
}

test "CopyStats: a strong match starts trusted, and misses teach it otherwise" {
    var c = CopyStats{};
    try testing.expect(c.probability(20) > c.probability(8));
    for (0..12) |_| c.observe(20, 14, 0);
    try testing.expect(c.probability(20) < 0.3);
    try approx(c.probability(8), 0.7); // the other class is untouched
    var d = CopyStats{};
    for (0..12) |_| d.observe(20, 14, 14);
    try testing.expect(d.probability(20) > 0.9);
}

test "Drafting: a losing draft owes plain rounds, doubling to a cap; a winning probe resets" {
    var d = Drafting{};
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses: one plain round owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses again: two owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    var guard: u32 = 0;
    // However long it loses, the wait stops growing at 32 plain rounds.
    while (guard < 12) : (guard += 1) {
        d.record(5, 10);
        var owed: u32 = 0;
        while (!d.shouldDraft()) owed += 1;
        try testing.expect(owed <= 32);
    }
    d.record(5, 10);
    var owed: u32 = 0;
    while (!d.shouldDraft()) owed += 1;
    try testing.expectEqual(@as(u32, 32), owed);
    // A probe that pays clears the debt.
    d.record(60, 10);
    try testing.expect(d.shouldDraft());
    try testing.expect(d.probes > 0 and d.skipped > 0);
}

test "Drafting: a thin win with scattered misses keeps drafting, because the rounds are weighed by their time" {
    var d = Drafting{};
    // 1.6x on average, a quarter of the rounds below break-even: the mean of the ratios would dip under 1.
    const rounds = [_][2]f32{ .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 70, 40 }, .{ 18, 40 }, .{ 120, 45 }, .{ 18, 40 }, .{ 120, 45 }, .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 120, 45 } };
    for (rounds) |r| {
        try testing.expect(d.shouldDraft());
        d.record(r[0], r[1]);
    }
}

test "Drafting: one failed round among winners does not stop drafting" {
    var d = Drafting{};
    for (0..6) |_| {
        try testing.expect(d.shouldDraft());
        d.record(25, 10);
    }
    try testing.expect(d.shouldDraft());
    d.record(6, 10);
    try testing.expect(d.shouldDraft());
}

test "PositionStats: conditional acceptance counts only the positions a round reached" {
    var st = PositionStats{};
    st.record(7, 7); // every position reached and kept
    st.record(7, 2); // 0 and 1 kept, 2 rejected, 3.. never reached
    st.record(0, 0); // a plain round
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("1.00/1.00/0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
    try testing.expectEqualStrings("1:1,8:2", st.formatRows(&buf));
}

test "PositionStats: the widest copied chain records without overflow" {
    var st = PositionStats{};
    st.record(15, 15);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("16:1", st.formatRows(&buf));
}

test "PositionStats: a position no round reached is not listed" {
    var st = PositionStats{};
    st.record(3, 0);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("0.00", st.formatAcc(&buf));
    st.record(5, 5);
    try testing.expectEqualStrings("0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
}

test "chooseGroupRows: rows go to the likeliest drafts across slots, none when the group's rows do not pay" {
    var cost: GroupCost = .{};
    const c2 = cost.costs(2);
    var drafts: [2]u32 = undefined;
    // A sure copy and an unsure stage draft: the sure slot takes the rows.
    const sure: [8]f32 = @splat(0.97);
    const weak = [_]f32{ 0.2, 0.2, 0.2, 0.2, 0.2 };
    _ = chooseGroupRows(&.{ &sure, &weak }, &c2, &drafts);
    try testing.expect(drafts[0] >= 6);
    try testing.expectEqual(@as(u32, 0), drafts[1]);
    // Neither pays: the group's plain step.
    const tokens = chooseGroupRows(&.{ &weak, &weak }, &c2, &drafts);
    try testing.expectEqual([2]u32{ 0, 0 }, drafts);
    try approx(tokens, 2);
    // Two sure slots share the row budget, the total never past it.
    const c4 = cost.costs(4);
    var d4: [4]u32 = undefined;
    _ = chooseGroupRows(&.{ &sure, &sure, &sure, &sure }, &c4, &d4);
    var total: u32 = 4;
    for (d4) |d| total += d;
    try testing.expect(total <= MAX_GROUP_ROWS);
    try testing.expect(@max(d4[0], d4[3]) - @min(d4[0], d4[3]) <= 1);
}

test "chooseGroupRows: a poisoned probability is no acceptance, and the cut stays a prefix of each slot's drafts" {
    var cost: GroupCost = .{};
    const c = cost.costs(1);
    var drafts: [1]u32 = undefined;
    _ = chooseGroupRows(&.{&[_]f32{ 0.99, std.math.nan(f32), 0.99, 0.99 }}, &c, &drafts);
    try testing.expect(drafts[0] <= 1);
}

test "Drafting: a stalled round is not what a round costs" {
    // A round that emits four tokens in the time of two plain steps.
    const gain: f32 = 4 * 17.7;
    var d: Drafting = .{};
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // A kernel's first compile, a foreign GPU job: one round takes five seconds. Nothing is owed for it.
    d.record(gain, 5000);
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // The first round of all stalls: a few plain rounds, then drafting again.
    var cold: Drafting = .{};
    cold.record(gain, 5000);
    var rounds: usize = 0;
    while (cold.skipped < 100 and rounds < 8) {
        if (cold.shouldDraft()) {
            cold.record(gain, 35);
            rounds += 1;
        }
    }
    try testing.expect(cold.skipped < 20);
    try testing.expect(cold.shouldDraft());
}

test "GroupCost: rows and states cost more, and a slower machine's rounds scale the prior within bounds" {
    var cost: GroupCost = .{};
    try testing.expect(cost.ms(2, 4) > cost.ms(2, 2) and cost.ms(3, 3) > cost.ms(2, 2));
    for (0..200) |_| cost.sample(2, 4, 2 * GroupCost.prior(2, 4));
    try testing.expectApproxEqAbs(@as(f32, 2), cost.scale, 0.05);
    cost.sample(2, 4, std.math.nan(f32));
    cost.sample(2, 4, 1e9);
    try testing.expect(cost.scale <= 2.5);

    // Once seeded with the machine's plain step, extra-row rounds adapt rowMs independently and ignore compile spikes.
    var fp4: GroupCost = .{};
    fp4.seedPlain(14.5);
    const base2 = fp4.ms(2, 2);
    for (0..80) |_| fp4.sample(2, 10, base2 + 8 * 2.0);
    const before_spike = fp4.rowMs();
    try testing.expectApproxEqAbs(@as(f32, 2.0), before_spike, 0.15);
    try testing.expectApproxEqAbs(base2, fp4.ms(2, 2), 1e-4);
    fp4.sample(3, 12, 650.0); // cold shader compile spike must not shift rowMs
    try testing.expectEqual(before_spike, fp4.rowMs());
}

test "dsv41Costs: live 512 and dec-proj-fast verify ladders scale monotonically with plain_ms" {
    const cur = dsv41Costs(16.36, false);
    try testing.expectApproxEqAbs(@as(f32, 16.36), cur[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 30.70), cur[5], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 35.23), cur[6], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 39.33), cur[7], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 42.31), cur[8], 1e-3);
    const dpf = dsv41Costs(16.34, true);
    try testing.expectApproxEqAbs(@as(f32, 16.34), dpf[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 40.36), dpf[8], 1e-3);
    // Past R=8 extrapolates linearly by R=7..8 slope, never cheaper for more rows.
    for (2..MAX_ROWS + 1) |r| {
        try testing.expect(cur[r] > cur[r - 1]);
        try testing.expect(dpf[r] > dpf[r - 1]);
    }
    try testing.expectApproxEqAbs(@as(f32, 42.31 + (42.31 - 39.33)), cur[9], 1e-3);
    // Scaling to half plain_ms halves the entire ladder.
    const half = dsv41Costs(8.18, false);
    try testing.expectApproxEqAbs(cur[8] / 2, half[8], 1e-3);
}

test "chooseRowsDinkelbach: replaces GLM R=5->6 cliff and ROW_TIE, tracks online lambda, handles poison" {
    const c512 = dsv41Costs(16.36, false);
    const glm = priorCosts(16.36);
    const d_ms = DSV41_512_DRAFT_RATIO * 16.36;
    // Code-like round where draft #5 is confident (0.82) after 4 good drafts:
    // GLM priorCosts + ROW_TIE=0.02 cuts at R=5 (dropping draft #5); Dinkelbach on 512 ladder keeps R=6.
    const p_cut = [_]f32{ 0.94, 0.94, 0.94, 0.92, 0.82 };
    try testing.expectEqual(@as(u32, 5), chooseRows(&p_cut, &glm).rows);
    const r0 = chooseRowsDinkelbach(&p_cut, &c512, d_ms, null);
    try testing.expectEqual(@as(u32, 6), r0.rows);
    // With online lambda at code rate (~135 tok/s = 0.135 tok/ms):
    // 5th draft marginal survival = 0.94^3*0.92*0.82 = 0.626 > 0.135 * 4.53 = 0.612 -> buys R=6!
    const r_code = chooseRowsDinkelbach(&p_cut, &c512, d_ms, 0.135);
    try testing.expectEqual(@as(u32, 6), r_code.rows);
    // Same round at ultra-fast lambda (0.160 tok/ms): marginal 0.626 < 0.160 * 4.53 = 0.725 -> stops at R=5.
    const r_fast = chooseRowsDinkelbach(&p_cut, &c512, d_ms, 0.160);
    try testing.expectEqual(@as(u32, 5), r_fast.rows);
    // Weak round: buys R=1 (t1 alone) at high lambda, or R=2 if marginal beats plain lambda.
    const weak = [_]f32{ 0.30, 0.20, 0.10, 0.10, 0.10 };
    try testing.expectEqual(@as(u32, 1), chooseRowsDinkelbach(&weak, &c512, d_ms, 0.10).rows);
    // Grown 7-draft confident chain buys all 8 rows.
    const sure7 = [_]f32{ 0.96, 0.96, 0.96, 0.95, 0.94, 0.88, 0.84 };
    try testing.expectEqual(@as(u32, 8), chooseRowsDinkelbach(&sure7, &c512, d_ms, 0.135).rows);
    // NaN probability or infinite costs never crash or produce out-of-range rows.
    const bad = [_]f32{ std.math.nan(f32), 0.95, 0.95 };
    try testing.expectEqual(@as(u32, 1), chooseRowsDinkelbach(&bad, &c512, d_ms, 0.10).rows);
    var inf_c = c512;
    inf_c[7] = std.math.inf(f32);
    inf_c[8] = std.math.inf(f32);
    try testing.expect(chooseRowsDinkelbach(&sure7, &inf_c, d_ms, 0.135).rows <= 6);
}

test "Dinkelbach tracker: unbiased early average, plain-step floor, plain_ms scale-invariance, regime adaptation" {
    var d = Dinkelbach{};
    try testing.expect(d.lambda(16.36) == null);
    // Observe a losing prose round (1 tok in 20 ms vs 16.36 ms plain): floored at plain rate 1 / 16.36.
    d.observe(1, 20.0, 16.36);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 16.36), d.lambda(16.36).?, 1e-5);
    // Shift into code regime (5 tok in 34 ms = 2.406x plain): adapts cleanly and scales inversely with plain_ms.
    for (0..60) |_| d.observe(5, 34.0, 16.36);
    const l1 = d.lambda(16.36).?;
    const l2 = d.lambda(8.18).?;
    try testing.expectApproxEqAbs(@as(f32, 5.0 / 34.0), l1, 0.01);
    try testing.expectApproxEqAbs(l1 * 2.0, l2, 1e-4);
    // Poison inputs ignored.
    d.observe(5, std.math.nan(f32), 16.36);
    d.observe(5, -1.0, 16.36);
    try testing.expectApproxEqAbs(l1, d.lambda(16.36).?, 1e-5);
}

test "GrowGate: triggers on ema >= 2.5 or acc >= 4, stays quiet on prose, peekNext matches observe" {
    var g = GrowGate{};
    // Prose-like rounds (0, 1, 2, 1, 0): never triggers grow.
    for ([_]u32{ 0, 1, 2, 1, 0, 2, 1 }) |acc| {
        const pred = g.peekNext(acc);
        const got = g.observe(acc);
        try testing.expectEqual(pred, got);
        try testing.expect(!got);
    }
    // Single acc == 4 round immediately triggers grow even while ema < 2.5.
    try testing.expect(g.peekNext(4));
    try testing.expect(g.observe(4));
    try testing.expect(g.ema() < 2.5);
    // Sustained 3-accept code rounds pull ema >= 2.5 and stay grown even on an acc == 2 hiccup.
    var g2 = GrowGate{};
    for (0..4) |_| try testing.expect(g2.observe(3));
    try testing.expect(g2.ema() >= 2.5);
    // A single acc == 2 round still keeps ema >= 2.5 -> stays grown!
    try testing.expect(g2.peekNext(2));
    try testing.expect(g2.observe(2));
    // Sustained prose shift (acc == 0, 1) cools ema below 2.5 and stops growing.
    for (0..6) |_| _ = g2.observe(1);
    try testing.expect(!g2.observe(1));
}

test "dspark-grow-policy: dynamic B in {3, 5, 7} and width-scaled draftMsForBlock" {
    try testing.expectApproxEqAbs(@as(f32, 2.72), draftMsForBlock(3, 16.34), 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 3.30), draftMsForBlock(5, 16.34), 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 3.88), draftMsForBlock(7, 16.34), 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 1.36), draftMsForBlock(3, 8.17), 1e-4);

    // Round 0 (no observations) starts at base=5 even with allow_shrink=true.
    try testing.expectEqual(@as(usize, 5), GrowGate.chooseBlock(0, 0, 0, false, 5, 7, true));

    // Low-accept prose (verified_rows=2, acc=1 -> ema_rows=2.0 <= 2.6) shrinks to B=3 when allow_shrink=true,
    // but stays at B=5 when allow_shrink=false (stock behavior preserved!).
    var g = GrowGate{};
    try testing.expectEqual(@as(usize, 5), g.peekNextBlock(2, 1, 5, 7, false));
    try testing.expectEqual(@as(usize, 3), g.peekNextBlock(2, 1, 5, 7, true));
    try testing.expectEqual(@as(usize, 3), g.observeRound(2, 1, 5, 7, true));
    for (0..4) |_| {
        try testing.expectEqual(@as(usize, 3), g.observeRound(2, 0, 5, 7, true));
    }
    try testing.expect(g.emaRows() <= GrowGate.SHRINK_ROWS_THRESHOLD);

    // Transition from prose (B=3) to code (verified_rows=4, acc=3): quickly wakes up to B=5, then B=7!
    var woke_to_5 = false;
    for (0..4) |_| {
        const pred = g.peekNextBlock(4, 3, 5, 7, true);
        const got = g.observeRound(4, 3, 5, 7, true);
        try testing.expectEqual(pred, got);
        if (got == 5) woke_to_5 = true;
    }
    try testing.expect(woke_to_5);
    // Once at B=5, accepting 4 drafts (or pushing ema_acc >= 2.5) immediately promotes to B=7.
    try testing.expectEqual(@as(usize, 7), g.peekNextBlock(5, 4, 5, 7, true));
    try testing.expectEqual(@as(usize, 7), g.observeRound(5, 4, 5, 7, true));
    // Mid regime (verified_rows=3, acc=2) stays at B=5 (neither <= 2.6 rows nor >= 2.5 acc).
    var gmid = GrowGate{};
    for (0..5) |_| {
        try testing.expectEqual(@as(usize, 5), gmid.observeRound(3, 2, 5, 7, true));
    }
}

test "exact-group-verify reserves every anchor and prices only the remaining rows" {
    const high: [7]f32 = @splat(1);
    const low: [7]f32 = @splat(0.02);
    const p = [_][]const f32{ &low, &high, &low, &low };
    const costs: GroupCosts = @splat(1);
    var drafts: [4]u32 = undefined;
    for (2..5) |n| {
        for (n..9) |limit| {
            _ = chooseGroupRowsLimited(p[0..n], &costs, drafts[0..n], limit);
            for (drafts[0..n], 0..) |d, k| try testing.expectEqual(if (k == 1) limit - n else 0, d);
        }
    }
}
