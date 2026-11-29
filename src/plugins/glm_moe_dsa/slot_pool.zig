//! Multi-slot KV and prefix cache pool for fully-resident GLM-5.3 packs: stores per-slot trunk KV, token history,
//! MTP KV/pending state, DFlash2 sliding context KV, hybrid drafter controller state, and sampler bindings so up to
//! `max_slots` (2..8) requests share resident weights with warm prefix reuse across alternating conversations and
//! chunked dynamic KV allocation bounded by `kv_pool_bytes`.

const std = @import("std");
const settings = @import("settings.zig");
const glm = @import("glm_moe_dsa.zig");
const graph = @import("graph.zig");
const cache_mod = @import("cache.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");
const hybrid_draft = @import("hybrid_draft.zig");
const acc = @import("rt/streamed/sdk_ext/acceptance.zig");

const G = graph.G;
const T = G.T;

pub const max_slots: usize = settings.Config.max_slots_limit;
pub const min_kv_cap: u32 = 2048;
pub const init_kv_slack: u32 = 1024;
pub const kv_align: u32 = 1024;
pub const kv_grow_step: u32 = 4096;
pub const kv_grow_margin: u32 = 16;
/// Minimum shared prefix length for a partial match to beat a free slot (avoids evicting a warm conversation
/// over a tiny chat-template header overlap like `<|im_start|>user\n` when empty slots are available).
pub const min_reuse_prefix: usize = 64;

/// Initial chunked KV capacity for a slot needing `needed` positions (bounded by `max_pos`): avoids eagerly
/// allocating `prompt + max_tokens` (e.g. 262K = 27 GiB) per slot while keeping warm turns resize-free.
pub fn kvCapFor(needed: u64, max_pos: u64) u32 {
    const bound = @max(max_pos, 1);
    const target = @max(@as(u64, min_kv_cap), std.mem.alignForward(u64, needed + init_kv_slack, kv_align));
    return @intCast(@min(bound, target));
}

/// Growth capacity for a live decode slot whose current cap is `cur_cap` and needs `needed` positions.
/// Returns `cur_cap` when `needed + kv_grow_margin <= cur_cap` (fast no-op on steady steps).
pub fn kvGrowCap(cur_cap: u32, needed: u64, max_pos: u64) u32 {
    if (needed + kv_grow_margin <= cur_cap) return cur_cap;
    const bound = @max(max_pos, 1);
    const grown = @max(@as(u64, cur_cap) + kv_grow_step, std.mem.alignForward(u64, needed + init_kv_slack, kv_align));
    return @intCast(@min(bound, grown));
}

/// Estimated KV footprint (trunk bf16 + optional f32 indexer keys + optional 1-layer MTP + optional DFlash2)
/// for admission checking before allocating a new slot.
pub fn estimateSlotKvBytes(c: *const glm.Config, cap: u32, index_f32: bool, has_mtp: bool, has_dflash: bool, df_kv_bytes: u64) u64 {
    const page = std.heap.pageSize();
    var bytes = cache_mod.bytesAt(c, cap, page);
    if (index_f32) bytes += cache_mod.f32IndexBytesAt(c, cap, page);
    if (has_mtp) {
        const one = mtp_mod.layerConfig(c);
        bytes += cache_mod.bytesAt(&one, cap, page);
    }
    if (has_dflash) bytes += df_kv_bytes;
    return bytes;
}

/// Pure view of a pool slot for selection/eviction policy (unit-tested on host without MLX).
pub const EntryMeta = struct {
    active: bool = false,
    allocated: bool = false,
    last_used: u64 = 0,
    keep_f32: bool = false,
    kv_bytes: u64 = 0,
    history: []const u32 = &.{},
};

pub const PickResult = struct {
    index: usize,
    matched: usize,
};

/// Select the best pool index for a new request with `prompt_prefix` (`prompt[0..prompt.len -| 1]`):
/// 1. Longest strong prefix match among parked (`!active` and `allocated`) entries: either `matched >= min_reuse_prefix`
///    or a full match of the prompt prefix / parked history (`matched == prompt_prefix.len` or `matched == e.history.len`).
/// 2. Otherwise prefer a free (`!allocated`) entry so warm parked conversations stay resident across unrelated chats.
/// 3. Otherwise reuse the least-recently-used parked entry.
/// Returns `null` when every entry is currently `active`.
pub fn pickSlotIndex(entries: []const EntryMeta, prompt_prefix: []const u32) ?PickResult {
    var best_hit: ?PickResult = null;
    var first_free: ?usize = null;
    var lru_parked: ?usize = null;
    for (entries, 0..) |e, i| {
        if (e.active) continue;
        if (!e.allocated) {
            if (first_free == null) first_free = i;
            continue;
        }
        const m = std.mem.indexOfDiff(u32, e.history, prompt_prefix) orelse @min(e.history.len, prompt_prefix.len);
        const is_strong = m >= min_reuse_prefix or (m > 0 and (m == prompt_prefix.len or m == e.history.len));
        if (is_strong) {
            if (best_hit == null or m > best_hit.?.matched or (m == best_hit.?.matched and e.last_used > entries[best_hit.?.index].last_used)) {
                best_hit = .{ .index = i, .matched = m };
            }
        }
        if (lru_parked == null or e.last_used < entries[lru_parked.?].last_used) {
            lru_parked = i;
        }
    }
    if (best_hit) |h| return h;
    if (first_free) |i| return .{ .index = i, .matched = 0 };
    if (lru_parked) |i| {
        const m = std.mem.indexOfDiff(u32, entries[i].history, prompt_prefix) orelse @min(entries[i].history.len, prompt_prefix.len);
        return .{ .index = i, .matched = m };
    }
    return null;
}

pub const TrimAction = union(enum) {
    drop_f32: usize,
    evict_slot: usize,
};

/// Next memory-reclaim step among parked slots (`!active` and `index != skip_idx`):
/// Pass 1 trims f32 indexer caches (cheap ~10% reclaim, keeps bf16 prefix intact).
/// Pass 2 evicts the least-recently-used parked slot completely.
pub fn pickTrimAction(entries: []const EntryMeta, skip_idx: ?usize) ?TrimAction {
    var f32_idx: ?usize = null;
    var evict_idx: ?usize = null;
    for (entries, 0..) |e, i| {
        if (e.active or !e.allocated) continue;
        if (skip_idx != null and i == skip_idx.?) continue;
        if (e.keep_f32) {
            if (f32_idx == null or e.last_used < entries[f32_idx.?].last_used) f32_idx = i;
        }
        if (e.kv_bytes > 0) {
            if (evict_idx == null or e.last_used < entries[evict_idx.?].last_used) evict_idx = i;
        }
    }
    if (f32_idx) |i| return .{ .drop_f32 = i };
    if (evict_idx) |i| return .{ .evict_slot = i };
    return null;
}

/// Complete per-slot runtime state parked or live in the module's pool.
pub const SlotState = struct {
    slot_id: u32 = 0,
    active: bool = false,
    allocated: bool = false,
    decoding: bool = false,
    draft_armed: bool = false,
    last_used: u64 = 0,
    decode_positions: u64 = 0,

    cache: graph.Cache = undefined,
    history: std.ArrayList(u32) = .empty,

    // Per-slot MTP lane state (swapped into `self.mtp` on `bindSlot`).
    mtp_cache: ?graph.Cache = null,
    mtp_pending: ?T = null,
    mtp_n_pending: u32 = 0,
    mtp_untracked_logged: bool = false,
    mtp_counts: mtp_mod.Counts = .{},

    // Per-slot DFlash2 sliding context KV & policy state (swapped into `self.dflash` on `bindSlot`).
    df_ctx_k: [dflash2_mod.max_layers]?T = @splat(null),
    df_ctx_v: [dflash2_mod.max_layers]?T = @splat(null),
    df_base_pos: u64 = 0,
    df_kv_len: u32 = 0,
    df_counts: mtp_mod.Counts = .{},
    df_policy: dflash2_mod.Policy = .{},

    // Per-slot hybrid drafter policy & lazy capture/hidden queues.
    hybrid: hybrid_draft.State = .{},

    // Per-slot sampler bindings.
    sampler_pending: ?acc.Params = null,
    sampler_active: ?acc.Params = null,

    pub fn initAllocated(gpa: std.mem.Allocator, g: *G, model: *const glm.Config, cap: u32, has_mtp: bool, df_bits: u32) !SlotState {
        var s: SlotState = .{
            .allocated = true,
            .cache = try graph.Cache.init(gpa, model, cap),
            .df_policy = dflash2_mod.Policy.init(df_bits),
        };
        errdefer s.cache.deinit(g);
        if (has_mtp) {
            const cfg1 = mtp_mod.layerConfig(model);
            s.mtp_cache = try graph.Cache.init(gpa, &cfg1, cap);
        }
        return s;
    }

    pub fn allocatedBytes(self: *const SlotState, page: usize, df_cfg: ?*const dflash2_mod.Config) u64 {
        if (!self.allocated) return 0;
        var n: u64 = self.cache.allocatedBytes(page);
        if (self.mtp_cache) |*mc| n += mc.allocatedBytes(page);
        if (df_cfg) |dc| if (self.df_kv_len > 0) {
            const one = cache_mod.bufferBytes(@as(u64, dc.n_kv_heads) * self.df_kv_len * dc.head_dim * 2, page);
            n += @as(u64, dc.n_layers) * 2 * one;
        };
        return n;
    }

    pub fn resetDflashKv(self: *SlotState, g: *G) void {
        for (&self.df_ctx_k, &self.df_ctx_v) |*k, *v| {
            if (k.*) |arr| g.release(arr);
            if (v.*) |arr| g.release(arr);
            k.* = null;
            v.* = null;
        }
        self.df_base_pos = 0;
        self.df_kv_len = 0;
    }

    pub fn evict(self: *SlotState, gpa: std.mem.Allocator, g: *G) void {
        if (!self.allocated) return;
        self.hybrid.deinit(g);
        self.resetDflashKv(g);
        if (self.mtp_pending) |p| g.release(p);
        self.mtp_pending = null;
        self.mtp_n_pending = 0;
        self.mtp_untracked_logged = false;
        self.mtp_counts = .{};
        if (self.mtp_cache) |*mc| {
            mc.deinit(g);
            self.mtp_cache = null;
        }
        self.cache.deinit(g);
        self.history.deinit(gpa);
        self.history = .empty;
        self.slot_id = 0;
        self.active = false;
        self.allocated = false;
        self.decoding = false;
        self.last_used = 0;
        self.decode_positions = 0;
        self.sampler_pending = null;
        self.sampler_active = null;
    }
};

// ── unit tests (host-only, zero MLX) ──

const testing = std.testing;

test "slot pool: kvCapFor and kvGrowCap round cleanly and cap at max_positions" {
    try testing.expectEqual(@as(u32, 2048), kvCapFor(10, 262144));
    try testing.expectEqual(@as(u32, 2048), kvCapFor(1024, 262144));
    try testing.expectEqual(@as(u32, 3072), kvCapFor(1025, 262144));
    try testing.expectEqual(@as(u32, 17408), kvCapFor(16384, 262144));
    try testing.expectEqual(@as(u32, 16384), kvCapFor(20000, 16384));
    // Growth stays no-op while within margin, then steps by 4096.
    try testing.expectEqual(@as(u32, 4096), kvGrowCap(4096, 4080, 262144));
    try testing.expectEqual(@as(u32, 8192), kvGrowCap(4096, 4081, 262144));
    try testing.expectEqual(@as(u32, 6000), kvGrowCap(4096, 4090, 6000));
}

test "slot pool: pickSlotIndex prefers strong parked prefix, then free slot, then LRU parked; never touches active" {
    const p_a = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const p_b = [_]u32{ 10, 20, 30, 40 };
    const p_c = [_]u32{ 1, 2, 3, 99 };
    const p_c_follow = [_]u32{ 1, 2, 3, 99, 100, 101 };
    const p_new = [_]u32{ 77, 88, 99 };

    // Slot 0 active (has p_a), slot 1 parked (has p_b), slot 2 parked (has p_c), slot 3 free.
    const entries = [_]EntryMeta{
        .{ .active = true, .allocated = true, .last_used = 100, .history = &p_a },
        .{ .active = false, .allocated = true, .last_used = 50, .history = &p_b },
        .{ .active = false, .allocated = true, .last_used = 60, .history = &p_c },
        .{ .active = false, .allocated = false, .last_used = 0, .history = &.{} },
    };
    // Short boilerplate overlap (3 tokens < min_reuse_prefix, neither full prompt nor full history) takes free slot 3!
    const boil = pickSlotIndex(&entries, &p_a).?;
    try testing.expectEqual(@as(usize, 3), boil.index);
    try testing.expectEqual(@as(usize, 0), boil.matched);
    // Real follow-up extending all of slot 2's history hits slot 2!
    const hit_c = pickSlotIndex(&entries, &p_c_follow).?;
    try testing.expectEqual(@as(usize, 2), hit_c.index);
    try testing.expectEqual(@as(usize, 4), hit_c.matched);
    // Exact repeat of slot 1 hits slot 1!
    const hit_b = pickSlotIndex(&entries, &p_b).?;
    try testing.expectEqual(@as(usize, 1), hit_b.index);
    try testing.expectEqual(@as(usize, 4), hit_b.matched);
    // Unrelated prompt takes free slot 3 instead of evicting parked slot 1 or 2.
    const miss_free = pickSlotIndex(&entries, &p_new).?;
    try testing.expectEqual(@as(usize, 3), miss_free.index);
    try testing.expectEqual(@as(usize, 0), miss_free.matched);

    // Long partial prefix (>= min_reuse_prefix) beats a free slot!
    var long_hist: [80]u32 = undefined;
    var long_req: [80]u32 = undefined;
    for (0..80) |k| {
        long_hist[k] = @intCast(k + 1);
        long_req[k] = if (k < 64) @intCast(k + 1) else @intCast(k + 500);
    }
    var with_long = entries;
    with_long[1].history = &long_hist;
    const hit_long = pickSlotIndex(&with_long, &long_req).?;
    try testing.expectEqual(@as(usize, 1), hit_long.index);
    try testing.expectEqual(@as(usize, 64), hit_long.matched);

    // When all slots are allocated and unrelated prompt arrives, pick LRU parked (slot 1, last_used=50).
    var full = entries;
    full[3] = .{ .active = false, .allocated = true, .last_used = 70, .history = &p_b };
    const lru = pickSlotIndex(&full, &p_new).?;
    try testing.expectEqual(@as(usize, 1), lru.index);
    try testing.expectEqual(@as(usize, 0), lru.matched);

    // When all slots are active, returns null.
    for (&full) |*e| e.active = true;
    try testing.expectEqual(@as(?PickResult, null), pickSlotIndex(&full, &p_a));
}

test "slot pool: pickTrimAction drops f32 indexer keys on LRU parked slots before evicting any parked slot" {
    const entries = [_]EntryMeta{
        .{ .active = true, .allocated = true, .last_used = 10, .keep_f32 = true, .kv_bytes = 2 << 30 },
        .{ .active = false, .allocated = true, .last_used = 20, .keep_f32 = false, .kv_bytes = 2 << 30 },
        .{ .active = false, .allocated = true, .last_used = 30, .keep_f32 = true, .kv_bytes = 2 << 30 },
        .{ .active = false, .allocated = true, .last_used = 25, .keep_f32 = true, .kv_bytes = 2 << 30 },
    };
    // First trims f32 from LRU parked with keep_f32 (slot 3, last_used=25).
    try testing.expectEqual(@as(?TrimAction, .{ .drop_f32 = 3 }), pickTrimAction(&entries, null));
    // Skipping slot 3 trims slot 2.
    try testing.expectEqual(@as(?TrimAction, .{ .drop_f32 = 2 }), pickTrimAction(&entries, 3));
    // Once no parked slot holds f32, evicts LRU parked slot (slot 1, last_used=20).
    var no_f32 = entries;
    no_f32[2].keep_f32 = false;
    no_f32[3].keep_f32 = false;
    try testing.expectEqual(@as(?TrimAction, .{ .evict_slot = 1 }), pickTrimAction(&no_f32, null));
    // Active slot 0 is never touched even if it is the oldest.
    var all_active = no_f32;
    all_active[1].active = true;
    all_active[2].active = true;
    all_active[3].active = true;
    try testing.expectEqual(@as(?TrimAction, null), pickTrimAction(&all_active, null));
}
