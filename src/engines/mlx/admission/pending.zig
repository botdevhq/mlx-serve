//! Admission of pending requests: the live-memory hold and the single-flight pending tick.

const std = @import("std");
const system = @import("../../../sdk/util/system.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const holdsForMemory = @import("../batching/verdict.zig").holdsForMemory;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const liveDecodingCount = @import("../batching/verdict.zig").liveDecodingCount;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("../scheduler.zig");
const media_encode = @import("../media_encode.zig");

/// Cold bill against live memory; the gated arch runs its own warm pass inside `runPrefill`.
pub fn slotHoldsForMemory(sch: *Scheduler, slot: *Slot) bool {
    const cfg = slot.model.config orelse return false;
    if (cfg.longCtxGated()) return false;
    if (slot.model.transformer == null) return false;
    const numbers_fn = scheduler_mod.prefill_admission_numbers orelse return false;
    // A prefill hosting a nested admission holds memory but is in no list: it is company too.
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null);
    if (live == 0) sch.promise_ledger = .{};
    var bill = numbers_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp);
    var active_now = system.memoryNow().active;
    var fits = admissionFits(bill[0], bill[1], sch.promise_ledger.outstanding(active_now), sch.gen_reserve_bytes, live);
    // Evict any resident lazy media tower before holding a text request behind active streams
    // (inference thread only: no vision encode is executing while pending admission runs).
    if (holdsForMemory(fits, live > 0 or sch.gen_reserve_bytes > 0)) {
        if (media_encode.evictAllVisionTowers(sch, null) > 0) {
            bill = numbers_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp);
            active_now = system.memoryNow().active;
            fits = admissionFits(bill[0], bill[1], sch.promise_ledger.outstanding(active_now), sch.gen_reserve_bytes, live);
        }
    }
    if (!holdsForMemory(fits, live > 0 or sch.gen_reserve_bytes > 0)) {
        if (slot.memory_promised == 0) {
            slot.memory_promised = bill[0];
            sch.promise_ledger.admit(bill[0], active_now);
        }
        return false;
    }
    if (!slot.memory_hold_logged) {
        slot.memory_hold_logged = true;
        log.info("[admission] held: {d} tokens do not fit beside {d} live request(s) and {d} MB of media job; waiting for one to finish\n", .{ slot.full_prompt.len, live, sch.gen_reserve_bytes >> 20 });
    }
    return true;
}

pub fn releasePromise(sch: *Scheduler, slot: *Slot) void {
    sch.promise_ledger.release(slot.memory_promised);
    slot.memory_promised = 0;
}

/// One pending-drain candidate (or live decoding slot), reduced to what
/// admission needs: an opaque model identity + the exclusive-decode bit.
pub const AdmitCand = struct { model: usize, exclusive: bool };

/// FIFO admission for one drain tick. An EXCLUSIVE candidate admits only if
/// no EXCLUSIVE `active` slot (live decoding) holds its model and no earlier
/// admitted exclusive candidate claimed it this tick
/// (a same-tick sibling is not in `decoding` yet — the claim covers the
/// window). Non-exclusive candidates always admit — no head-of-line
/// blocking behind a held exclusive request. Writes admitted candidate
/// indices to `out` (queue order preserved), returns the count. Held
/// candidates stay where they are and retry next tick; no release
/// bookkeeping exists — the busy signal IS presence in `decoding`.
pub fn admitPendingTick(cands: []const AdmitCand, active: []const AdmitCand, out: []usize) usize {
    var n: usize = 0;
    outer: for (cands, 0..) |c, i| {
        if (n >= out.len) break;
        if (c.exclusive) {
            for (active) |a| if (a.exclusive and a.model == c.model) continue :outer;
            for (out[0..n]) |j| {
                if (cands[j].exclusive and cands[j].model == c.model) continue :outer;
            }
        }
        out[n] = i;
        n += 1;
    }
    return n;
}

// ── tests ──

test "admitPendingTick: per-slot exclusivity (qwen4 MTP slot) blocks only its own class" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    // An MTP candidate beside a live PLAIN slot on the same model admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
    // An MTP candidate beside a live MTP slot holds.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // A plain candidate beside a live MTP slot admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
}

test "admitPendingTick: exclusive single-flight FIFO contract" {
    const A: usize = 0xA0;
    const B: usize = 0xB0;
    var out: [16]usize = undefined;

    // Held while a live slot on the same exclusive model is decoding — the
    // dsv4 class: a second admitted slot deinit+rebuilds the module-owned
    // dec_state at cache.step==0 and both requests then interleave on it.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // Admits once no live slot holds the model.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Two exclusive candidates on the SAME model in one tick: only the
    // first admits — the tick-claim covers slots not yet in `decoding`.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = A, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Distinct exclusive models admit independently.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = B, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
        try testing.expectEqual(@as(usize, 1), out[1]);
    }
}

test "admitPendingTick: non-exclusive concurrency and queue order preserved" {
    const A: usize = 0xA0;
    const L: usize = 0x10;
    var out: [16]usize = undefined;

    // Non-exclusive candidates (laguna/hy3: per-slot state) admit freely
    // even beside live slots — their serial-tick interleave is safe.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = L, .exclusive = false }};
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &active, &out));
    }
    // A held exclusive candidate must not head-of-line-block a later
    // candidate on another model (requests for OTHER models keep flowing).
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
        try testing.expectEqual(@as(usize, 1), out[0]);
    }
    // `out` caps the admitted count (mirrors to_prefill's 16), in order.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        var small: [2]usize = undefined;
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &small));
        try testing.expectEqual(@as(usize, 0), small[0]);
        try testing.expectEqual(@as(usize, 1), small[1]);
    }
}

test "slotHoldsForMemory evicts resident lazy vision tower before holding a text request beside active decode" {
    const abi = @import("../../../abi/plugin.zig");
    const model_mod = @import("../../../sdk/config/model.zig");
    const model_registry_mod = @import("../../../host/registry/registry.zig");
    const plugin_driver = @import("../plugin/driver.zig");
    const Transformer = @import("../transformer.zig").Transformer;
    const KVQuantConfig = @import("../transformer.zig").KVQuantConfig;

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;
    const saved_num_fn = scheduler_mod.prefill_admission_numbers;
    defer scheduler_mod.prefill_admission_numbers = saved_num_fn;

    const GiB: u64 = 1 << 30;
    const MockTower = struct {
        resident: u64 = 3 * GiB,
        evicted_count: u32 = 0,
        fn res(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            const f = self.resident;
            self.resident = 0;
            self.evicted_count += 1;
            if (system.memoryOverrides().mlx) |*mm| mm.active -|= f;
            return f;
        }
        fn idle(_: *anyopaque, _: i64, _: u64) callconv(.c) u64 {
            return 0;
        }
        fn billFn(_: *const model_mod.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: bool) [2]u64 {
            const active = system.memoryNow().active;
            const avail = (48 * GiB) -| active;
            // Text request needs 2 GiB + 2 GiB sibling margin = 4 GiB total.
            return .{ 2 * GiB, avail };
        }
    };

    scheduler_mod.prefill_admission_numbers = &MockTower.billFn;

    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &MockTower.res,
        .evict = &MockTower.ev,
        .maybe_evict_idle = &MockTower.idle,
    };
    const tbl: abi.ModelTable = .{
        .name = .of("mock_lazy_text_evict"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = undefined,
        .media_lifecycle = &lc_hooks,
    };

    var reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();

    var tower: MockTower = .{};
    var bound: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&tower) };
    var xfm: Transformer = undefined;
    xfm.plugin = &bound;
    var cfg = std.mem.zeroes(model_mod.ModelConfig);
    const entry = try reg.registerStub("m", "/tmp/mock_pending", 0);
    entry.state = .ready;
    entry.transformer = &xfm;
    entry.config = &cfg;
    entry.bytes_resident = 3 * GiB;
    reg.current_resident_bytes = 3 * GiB;
    defer {
        entry.state = .unloaded;
        entry.transformer = null;
        entry.config = null;
    }

    var active_slot: Slot = undefined;
    active_slot.cancelled = .init(false);
    active_slot.finished = false;
    active_slot.error_code = null;

    var decoding: std.ArrayList(*Slot) = .empty;
    defer decoding.deinit(a);
    try decoding.append(a, &active_slot);

    var sch: Scheduler = undefined;
    sch.io = io;
    sch.registry = reg;
    sch.queue_mu = .init;
    sch.decoding = decoding;
    sch.boundary_outer = null;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    sch.prefix_cache_mem_resolver = null;
    sch.resident_vision_tower_bytes = .init(3 * GiB);

    var candidate: Slot = undefined;
    candidate.model = entry;
    var prompt = [_]u32{ 1, 2, 3 };
    candidate.full_prompt = &prompt;
    candidate.max_tokens = 64;
    candidate.cache.config = KVQuantConfig.dense;
    candidate.enable_mtp = false;
    candidate.memory_promised = 0;
    candidate.memory_hold_logged = false;

    // 48 GiB ceiling, 45 GiB active (only 3 GiB free, which is < 2 GiB need + 2 GiB sibling margin).
    // Evicting the warm 3 GiB lazy tower drops active to 42 GiB (6 GiB free) -> admits immediately!
    system.memoryOverrides().* = .{
        .device_working_set = 48 * GiB,
        .machine_free = .{ .request = 48 * GiB, .idle = 48 * GiB },
        .mlx = .{ .active = 45 * GiB, .pool = 0 },
    };
    try testing.expect(!slotHoldsForMemory(&sch, &candidate));
    try testing.expectEqual(@as(u32, 1), tower.evicted_count);
    try testing.expectEqual(@as(u64, 0), sch.resident_vision_tower_bytes.load(.monotonic));
    try testing.expectEqual(@as(u64, 2 * GiB), candidate.memory_promised);
}
