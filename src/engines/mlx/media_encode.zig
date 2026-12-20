//! Vision and embedding work items, encoded on the inference thread.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const generate_mod = @import("generate.zig");
const model_mod = @import("../../sdk/config/model.zig");
const vision_mod = @import("vision_encoder.zig");
const radio_vision = @import("../../plugins/nemotron_h/radio_vision.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const plugin_media = @import("plugin/media.zig");
const plugin_driver = @import("plugin/driver.zig");
const abi = @import("../../abi/plugin.zig");
const model_registry_mod = @import("../../host/registry/registry.zig");
const memory_ceiling = @import("../../host/registry/memory_ceiling.zig");
const system = @import("../../sdk/util/system.zig");
const Transformer = @import("transformer.zig").Transformer;
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const publishHotCacheResidency = @import("cache/budget.zig").publishHotCacheResidency;
const reviseHotCacheBudgets = @import("cache/budget.zig").reviseHotCacheBudgets;
const liveDecodingCount = @import("batching/verdict.zig").liveDecodingCount;
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const VisionEncoder = vision_mod.VisionEncoder;

const Scheduler = @import("scheduler.zig").Scheduler;

/// Fixed activation/staging overhead for a lazy vision tower forward.
pub const VISION_ACT_BASE_BYTES: u64 = 256 << 20; // 256 MiB
/// Per-patch activation overhead (covers measured Metal peaks: 0.41 GiB @ 4,144 and 1.20 GiB @ 12,100).
pub const VISION_ACT_PER_PATCH_BYTES: u64 = 96 << 10; // 96 KiB / patch
/// Safety margin above estimated activation peak before admitting a lazy vision encode.
pub const VISION_HEADROOM_SAFETY_BYTES: u64 = 512 << 20; // 512 MiB
/// Fallback cold BF16 tower weight footprint when a lifecycle hook does not report exact header bytes.
pub const DEFAULT_COLD_VISION_TOWER_BYTES: u64 = 3_394_219_008; // ~3.16 GiB
/// Fallback patch estimate when a prepared item does not expose a 2-D patch grid.
pub const DEFAULT_VISION_PATCH_ESTIMATE: u64 = 5_336;
/// Idle TTL after last use before evicting a lazy media tower.
pub const VISION_TOWER_IDLE_TTL_NS: u64 = 60 * std.time.ns_per_s;
/// Maximum time a cold-tower encode waits for active text decode streams to reach a quiescent boundary.
pub const VISION_QUIESCENT_WAIT_MS: i64 = 5_000;

/// Activation peak estimate plus safety margin for a vision encode of `patches` ViT patches.
pub fn visionActivationHeadroomBytes(patches: u64) u64 {
    const n = if (patches > 0) patches else DEFAULT_VISION_PATCH_ESTIMATE;
    return VISION_ACT_BASE_BYTES +| (n *| VISION_ACT_PER_PATCH_BYTES) +| VISION_HEADROOM_SAFETY_BYTES;
}

/// Incremental live GPU headroom required before encoding `patches` ViT patches on a lazy tower.
/// When the requesting model's tower is already resident (`tower_cold == false`), its weights are
/// already counted in `active_bytes`, so only activation scratch plus safety margin are added.
pub fn requiredVisionHeadroomBytes(patches: u64, tower_cold: bool, cold_tower_bytes: u64) u64 {
    const tower_add: u64 = if (tower_cold)
        (if (cold_tower_bytes > 0) cold_tower_bytes else DEFAULT_COLD_VISION_TOWER_BYTES)
    else
        0;
    return tower_add +| visionActivationHeadroomBytes(patches);
}

/// Per-frame pixel budget passed to a plugin's media `prepare` hook. Uses the plugin's declared
/// `Parsed.media_max_pixels` when set, falling back to the engine's default budget otherwise.
pub fn pluginPixelBudget(parsed: *const abi.Parsed) u64 {
    const declared = parsed.mediaMaxPixelsOf();
    return if (declared > 0) declared else qwen_vision.ENGINE_MAX_PIXELS;
}

/// Active per-frame pixel budget for `prepare`, honoring a lazy-media plugin's runtime budget
/// override (such as tight-mode auto-downscale) when set.
pub fn mediaPixelBudget(xfm: ?*const Transformer, parsed: *const abi.Parsed) u64 {
    const base = pluginPixelBudget(parsed);
    if (xfm) |t| {
        const active = plugin_driver.mediaPixelBudget(t);
        if (active > 0) return if (parsed.mediaMaxPixelsOf() > 0) @min(active, base) else active;
    }
    return base;
}

/// Live GPU headroom available for a new media allocation, deducting active memory, pending slot
/// promises, and any active media-job reservation.
pub fn liveVisionHeadroom(sch: *Scheduler, cfg: ?*const model_mod.ModelConfig) u64 {
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null);
    if (live == 0) sch.promise_ledger = .{};
    const active = system.memoryNow().active;
    const ceiling = memory_ceiling.currentGpuMemoryCeiling(cfg, active);
    const reserved = sch.promise_ledger.outstanding(active) +| sch.gen_reserve_bytes;
    return ceiling -| (active +| reserved);
}

/// Whether `req` requires loading a currently-cold lazy media tower (at least one cache miss and
/// tower resident bytes == 0). Cache hits and warm towers return false so they run immediately.
pub fn needsColdTowerLoad(req: *const VisionEncodeRequest) bool {
    if (req.plan_only) return false;
    const vision_enc = req.model.vision_encoder orelse return false;
    const pm = vision_enc.plugin_media orelse return false;
    const xfm = req.model.transformer orelse return false;
    if (!plugin_driver.hasMediaLifecycle(xfm)) return false;
    if (plugin_driver.mediaTowerResidentBytes(xfm) > 0) return false;
    for (req.item_keys) |key| {
        if (!vision_enc.emb_cache.contains(key) or pm.run(key) == null) return true;
    }
    return false;
}

/// Total resident bytes held across all ready models' lazy media towers.
pub fn residentVisionTowerBytes(sch: *Scheduler) u64 {
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var total: u64 = 0;
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        const xfm = entry.transformer orelse continue;
        total +|= plugin_driver.mediaTowerResidentBytes(xfm);
    }
    return total;
}

/// Whether any ready model currently holds resident bytes in a lazy media tower.
pub fn hasResidentVisionTower(sch: *Scheduler) bool {
    return residentVisionTowerBytes(sch) > 0;
}

/// Publish current lazy media-tower residency for the connection-thread admission guard.
pub fn publishVisionTowerResidency(sch: *Scheduler) void {
    sch.resident_vision_tower_bytes.store(residentVisionTowerBytes(sch), .monotonic);
}

/// Reconcile registry residency, published tower bytes, and hot-cache budgets after a plugin
/// tower encode call changed `entry`'s resident tower bytes from `prev_bytes`.
fn syncVisionTowerResidencyDelta(sch: *Scheduler, entry: *model_registry_mod.LoadedModel, prev_bytes: u64) void {
    const xfm = entry.transformer orelse return;
    if (!plugin_driver.hasMediaLifecycle(xfm)) return;
    const now_bytes = plugin_driver.mediaTowerResidentBytes(xfm);
    if (now_bytes == prev_bytes) return;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        if (now_bytes > prev_bytes) {
            sch.registry.adjustResidentBytesLocked(entry, now_bytes - prev_bytes, 0);
        } else {
            sch.registry.adjustResidentBytesLocked(entry, 0, prev_bytes - now_bytes);
        }
    }
    publishVisionTowerResidency(sch);
    reviseHotCacheBudgets(sch, now_bytes < prev_bytes);
}

const TowerTarget = struct {
    entry: *model_registry_mod.LoadedModel,
    xfm: *Transformer,
};

const EvictedTower = struct {
    entry: *model_registry_mod.LoadedModel,
    freed: u64,
};

fn evictAllVisionTowersOpt(sch: *Scheduler, except_model: ?*const model_registry_mod.LoadedModel, revise_budgets: bool) u64 {
    var targets: [64]TowerTarget = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry == except_model or entry.state != .ready) continue;
            const xfm = entry.transformer orelse continue;
            if (plugin_driver.mediaTowerResidentBytes(xfm) == 0) continue;
            if (n < targets.len) {
                targets[n] = .{ .entry = entry, .xfm = xfm };
                n += 1;
            }
        }
    }
    var evicted: [64]EvictedTower = undefined;
    var ev_n: usize = 0;
    var freed: u64 = 0;
    for (targets[0..n]) |t| {
        const f = plugin_driver.evictMediaTower(t.xfm);
        if (f > 0) {
            freed += f;
            evicted[ev_n] = .{ .entry = t.entry, .freed = f };
            ev_n += 1;
        }
    }
    if (freed > 0) {
        {
            sch.registry.mutex.lockUncancelable(sch.io);
            defer sch.registry.mutex.unlock(sch.io);
            for (evicted[0..ev_n]) |e| sch.registry.adjustResidentBytesLocked(e.entry, 0, e.freed);
        }
        publishVisionTowerResidency(sch);
        _ = mlx.mlx_clear_cache();
        _ = mlx.applyWiredPolicy();
        if (revise_budgets) reviseHotCacheBudgets(sch, true);
        log.info("[vision] evicted {d} MiB of lazy media tower(s)\n", .{freed >> 20});
    }
    return freed;
}

/// Evicts resident lazy media towers across ready models (optionally preserving `except_model`),
/// updating registry accounting, wired policy, and hot-cache budgets. Inference thread only.
pub fn evictAllVisionTowers(sch: *Scheduler, except_model: ?*const model_registry_mod.LoadedModel) u64 {
    return evictAllVisionTowersOpt(sch, except_model, true);
}

/// Like `evictAllVisionTowers`, leaving hot-cache budget revision to a caller that runs one next.
pub fn evictAllVisionTowersNoRevise(sch: *Scheduler, except_model: ?*const model_registry_mod.LoadedModel) u64 {
    return evictAllVisionTowersOpt(sch, except_model, false);
}

/// Evicts any lazy media tower idle at least `idle_ttl_ns` relative to `now_ns`.
/// Inference thread only; safe to run between decode ticks while no vision encode is active.
pub fn evictIdleVisionTowers(sch: *Scheduler, now_ns: i64, idle_ttl_ns: u64) u64 {
    var targets: [64]TowerTarget = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            const xfm = entry.transformer orelse continue;
            if (plugin_driver.mediaTowerResidentBytes(xfm) == 0) continue;
            if (n < targets.len) {
                targets[n] = .{ .entry = entry, .xfm = xfm };
                n += 1;
            }
        }
    }
    var evicted: [64]EvictedTower = undefined;
    var ev_n: usize = 0;
    var freed: u64 = 0;
    for (targets[0..n]) |t| {
        const f = plugin_driver.maybeEvictIdleMediaTower(t.xfm, now_ns, idle_ttl_ns);
        if (f > 0) {
            freed += f;
            evicted[ev_n] = .{ .entry = t.entry, .freed = f };
            ev_n += 1;
        }
    }
    if (freed > 0) {
        {
            sch.registry.mutex.lockUncancelable(sch.io);
            defer sch.registry.mutex.unlock(sch.io);
            for (evicted[0..ev_n]) |e| sch.registry.adjustResidentBytesLocked(e.entry, 0, e.freed);
        }
        publishVisionTowerResidency(sch);
        _ = mlx.mlx_clear_cache();
        _ = mlx.applyWiredPolicy();
        reviseHotCacheBudgets(sch, true);
        log.info("[vision] idle-TTL evicted {d} MiB of lazy media tower(s)\n", .{freed >> 20});
    }
    return freed;
}

/// Pre-encode headroom gate for an embedding-cache miss on a lazy media-tower plugin.
/// Non-lifecycle plugins bypass this check untouched. Reclaims in safe order:
///   (a) idle/other lazy media towers,
///   (b) unused embedding cache entries,
///   (c) eligible LRU hot_prefix_cache entries (never resetting active KV slots).
/// Re-reads live headroom after each step; fails closed with `error.InsufficientMemory`.
fn admitVisionEncodeMiss(sch: *Scheduler, req: *VisionEncodeRequest, vision_enc: *VisionEncoder, epoch: u64, patches: u64) !void {
    if (vision_enc.plugin_media == null) return;
    const xfm = req.model.transformer orelse return;
    if (!plugin_driver.hasMediaLifecycle(xfm)) return;

    const cfg = req.model.config;
    const own_tower_resident = plugin_driver.mediaTowerResidentBytes(xfm);
    const tower_cold = own_tower_resident == 0;
    const cold_tower_bytes = plugin_driver.mediaTowerWeightBytes(xfm);
    const required = requiredVisionHeadroomBytes(patches, tower_cold, cold_tower_bytes);

    if (liveVisionHeadroom(sch, cfg) >= required) return;
    _ = mlx.mlx_clear_cache();
    if (liveVisionHeadroom(sch, cfg) >= required) return;

    // (a) Reclaim other models' idle resident lazy media towers first (preserving our own warm tower).
    _ = evictAllVisionTowers(sch, if (tower_cold) null else req.model);
    if (liveVisionHeadroom(sch, cfg) >= required) return;

    // (b) Reclaim unused embedding cache entries (current request's touched entries stay protected by `epoch`).
    var emb_freed: u64 = vision_enc.emb_cache.evictUnused(epoch);
    {
        var other_ve: [64]*VisionEncoder = undefined;
        var n_ve: usize = 0;
        {
            sch.registry.mutex.lockUncancelable(sch.io);
            defer sch.registry.mutex.unlock(sch.io);
            var it = sch.registry.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const entry = entry_ptr.*;
                if (entry == req.model or entry.state != .ready) continue;
                const ve = entry.vision_encoder orelse continue;
                if (ve.emb_cache.bytes > 0 and n_ve < other_ve.len) {
                    other_ve[n_ve] = ve;
                    n_ve += 1;
                }
            }
        }
        for (other_ve[0..n_ve]) |ve| {
            emb_freed += ve.emb_cache.bytes;
            ve.emb_cache.clear();
        }
    }
    if (emb_freed > 0) {
        _ = mlx.mlx_clear_cache();
        log.info("[vision] reclaimed {d} MiB of unused embedding cache before encode\n", .{emb_freed >> 20});
    }
    if (liveVisionHeadroom(sch, cfg) >= required) return;

    // (c) Reclaim eligible LRU hot_prefix_cache entries (protecting active/checked-out KV slots).
    const HeadroomProbe = struct {
        sch: *Scheduler,
        cfg: ?*const model_mod.ModelConfig,
        required: u64,
        fn call(raw: ?*anyopaque) bool {
            const p: *const @This() = @ptrCast(@alignCast(raw.?));
            return liveVisionHeadroom(p.sch, p.cfg) >= p.required;
        }
    };
    var probe: HeadroomProbe = .{ .sch = sch, .cfg = cfg, .required = required };
    var caches: [64]*prefix_cache_mod.HotPrefixCache = undefined;
    var n_caches: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        // Other ready models' hot caches first, then the target model's hot cache.
        for ([_]bool{ false, true }) |target_pass| {
            var it = sch.registry.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const entry = entry_ptr.*;
                if ((entry == req.model) != target_pass or entry.state != .ready) continue;
                const hc = entry.prefix_cache orelse continue;
                if (hc.residentBytes() > 0 and n_caches < caches.len) {
                    caches[n_caches] = hc;
                    n_caches += 1;
                }
            }
        }
    }
    var evicted_entries: usize = 0;
    for (caches[0..n_caches]) |hc| {
        const rep = hc.evictLruToAdmit(0, &probe, HeadroomProbe.call, true);
        evicted_entries += rep.entries;
        if (rep.admitted) break;
    }
    if (evicted_entries > 0) {
        publishHotCacheResidency(sch);
        _ = mlx.mlx_clear_cache();
        log.info("[vision] evicted {d} LRU hot-cache entry(s) before encode\n", .{evicted_entries});
    }

    const final_room = liveVisionHeadroom(sch, cfg);
    if (final_room < required) {
        log.warn(
            "[vision] pre-encode admission refused: live headroom {d} MiB < required {d} MiB ({s} tower, {d} patches)\n",
            .{ final_room >> 20, required >> 20, if (tower_cold) "cold" else "warm", patches },
        );
        return error.InsufficientMemory;
    }
}

pub const VisionImagePixels = @import("../../host/gpu_thread/requests.zig").VisionImagePixels;
pub const VisionVideoPixels = @import("../../host/gpu_thread/requests.zig").VisionVideoPixels;
pub const VisionItem = @import("../../host/gpu_thread/requests.zig").VisionItem;
pub const VisionEncodeRequest = @import("../../host/gpu_thread/requests.zig").VisionEncodeRequest;
pub const EmbedRequest = @import("../../host/gpu_thread/requests.zig").EmbedRequest;

/// Phase A4: encode one or more images on the inference thread. Mirrors the
/// existing `processVisionImages` shape but writes the result into a request
/// struct + signals done, so the conn thread (blocked in `encodeVision`)
/// gets the output. On error, sets `req.error_name` and still signals done.
/// Plan 05 Phase D: routes the encode through `req.model.vision_encoder`,
/// not the scheduler's borrowed-view singleton — each LoadedModel has its
/// own vision encoder when applicable.
pub fn runVisionEncode(sch: *Scheduler, req: *VisionEncodeRequest) void {
    const vision_enc = req.model.vision_encoder orelse {
        finishVisionRequest(sch, req, "VisionEncoderNotLoaded");
        return;
    };
    if (req.items.len == 0) {
        finishVisionRequest(sch, req, "EmptyImages");
        return;
    }

    if (req.plan_only) {
        const pm = if (vision_enc.plugin_media) |*p| p else return finishVisionRequest(sch, req, "MediaUnsupported");
        planImageRuns(req, pm) catch |err| {
            return finishVisionRequest(sch, req, @errorName(err));
        };
        return completeVisionRequest(sch, req, .{ .ctx = null });
    }

    var emb_parts = std.ArrayList(mlx.mlx_array).empty;
    defer emb_parts.deinit(req.allocator);
    var cached: usize = 0;
    const epoch = vision_enc.emb_cache.beginRequest();
    for (req.items, req.item_keys, 0..) |item, key, i| {
        var emb: mlx.mlx_array = undefined;
        var hit = vision_enc.emb_cache.get(key);
        // A plugin's cached rows expand only beside the run kept for them.
        if (hit != null and vision_enc.plugin_media != null and vision_enc.plugin_media.?.run(key) == null) {
            _ = mlx.mlx_array_free(hit.?);
            hit = null;
        }
        if (hit) |h| {
            emb = h;
            cached += 1;
        } else if (vision_enc.plugin_media) |*pm| {
            // Prepare on CPU first (applying any tight-mode pixel budget) so invalid or over-cap
            // inputs fail before admission evicts any caches and admission sees exact patch count.
            const budget = mediaPixelBudget(req.model.transformer, pm.parsed);
            var why: []const u8 = "";
            var prep = pm.prepare(pluginInput(item), budget, &why) catch |err| {
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequestWithDetail(sch, req, @errorName(err), item, why);
                return;
            };
            defer prep.deinit();

            admitVisionEncodeMiss(sch, req, vision_enc, epoch, prep.patchCount()) catch |err| {
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequest(sch, req, @errorName(err));
                return;
            };

            const prev_tower_bytes: u64 = if (req.model.transformer) |xfm|
                plugin_driver.mediaTowerResidentBytes(xfm)
            else
                0;
            emb = pm.encodePrepared(&prep, key, req.model.tokenizer, &why) catch |err| {
                syncVisionTowerResidencyDelta(sch, req.model, prev_tower_bytes);
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequestWithDetail(sch, req, @errorName(err), item, why);
                return;
            };
            syncVisionTowerResidencyDelta(sch, req.model, prev_tower_bytes);
            mlx.check(mlx.mlx_array_eval(emb)) catch |err| {
                _ = mlx.mlx_array_free(emb);
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequest(sch, req, @errorName(err));
                return;
            };
            vision_enc.emb_cache.put(vision_enc.allocator, key, emb, vision_mod.EmbeddingCache.CAP_BYTES, epoch);
        } else {
            emb = encodeVisionItem(req, vision_enc, item) catch |err| {
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequest(sch, req, @errorName(err));
                return;
            };
            mlx.check(mlx.mlx_array_eval(emb)) catch |err| {
                _ = mlx.mlx_array_free(emb);
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequest(sch, req, @errorName(err));
                return;
            };
            vision_enc.emb_cache.put(vision_enc.allocator, key, emb, vision_mod.EmbeddingCache.CAP_BYTES, epoch);
        }
        req.item_tokens[i] = @intCast(mlx.getShape(emb)[1]);
        if (vision_enc.plugin_media) |*pm| keepRun(req, pm, key, i) catch |err| {
            _ = mlx.mlx_array_free(emb);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, @errorName(err));
            return;
        };
        emb_parts.append(req.allocator, emb) catch |err| {
            _ = mlx.mlx_array_free(emb);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, @errorName(err));
            return;
        };
    }
    if (cached > 0) log.info("  [vision-cache] {d}/{d} encoder pieces reused\n", .{ cached, req.items.len });
    var combined: mlx.mlx_array = undefined;
    if (emb_parts.items.len == 1) {
        combined = emb_parts.items[0];
        emb_parts.items[0] = mlx.mlx_array_new(); // sentinel so the free below is a no-op
    } else {
        const cat_vec = mlx.mlx_vector_array_new_data(emb_parts.items.ptr, emb_parts.items.len);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        combined = mlx.mlx_array_new();
        if (mlx.mlx_concatenate_axis(&combined, cat_vec, 1, vision_enc.s) != 0 or mlx.mlx_array_eval(combined) != 0) {
            _ = mlx.mlx_array_free(combined);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, "ConcatenateFailed");
            return;
        }
    }
    for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);

    applyRadioVideoEvs(req, vision_enc, &combined) catch |err| {
        _ = mlx.mlx_array_free(combined);
        finishVisionRequest(sch, req, @errorName(err));
        return;
    };

    completeVisionRequest(sch, req, combined);
}

// Media hooks are confined to the inference thread, even when only the layout is needed.
fn planImageRuns(req: *VisionEncodeRequest, pm: *plugin_media.PluginMedia) !void {
    const budget = mediaPixelBudget(req.model.transformer, pm.parsed);
    for (req.items, req.item_tokens, req.item_runs) |item, *rows, *run| {
        var prep = try pm.prepare(pluginInput(item), budget, null);
        defer prep.deinit();
        rows.* = prep.item.rows;
        if (rows.* == 0) return error.MediaUnsupported;
        run.* = try plugin_media.runOf(req.allocator, pm.hooks, pm.parsed, &prep.item, prep.item.rows, req.model.tokenizer);
    }
}

fn completeVisionRequest(sch: *Scheduler, req: *VisionEncodeRequest, combined: mlx.mlx_array) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.result = combined;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Drop RADIO video rows that EVS rejects, and record the keep-mask so the
/// prompt can delete the same `<image>` positions. Runs on the inference
/// thread. The encoder cache keeps the unpruned rows; this replaces `combined`.
fn applyRadioVideoEvs(req: *VisionEncodeRequest, vision_enc: *VisionEncoder, combined: *mlx.mlx_array) !void {
    const rv = if (vision_enc.radio) |*r| r else return;
    var videos: usize = 0;
    for (req.items) |item| videos += @intFromBool(item == .video);
    if (videos == 0) return;

    const rate: f64 = if (req.model.config) |c| c.video_pruning_rate else model_mod.RADIO_VIDEO_PRUNING_RATE_DEFAULT;
    const keeps = try req.allocator.alloc(?[]bool, req.items.len);
    errdefer req.allocator.free(keeps);
    @memset(keeps, null);
    var masks_live = true;
    errdefer if (masks_live) {
        for (keeps) |m| if (m) |s| req.allocator.free(s);
    };

    var any_drop = false;
    var offset: usize = 0;
    var kept_total: usize = 0;
    for (req.items, req.item_tokens, keeps) |item, *ntok, *slot| {
        const full = ntok.*;
        if (item == .video) {
            const g = radio_vision.videoGeometry(item.video.grid_t, item.video.grid_h, item.video.grid_w) orelse return error.InvalidVisionInput;
            const expect: usize = @as(usize, g.groups) * g.spatial;
            if (full != expect) return error.InvalidVisionInput;
            const mask = try rv.videoKeepMask(req.allocator, combined.*, offset, g.groups, g.spatial, rate);
            var kept: usize = 0;
            for (mask) |b| kept += @intFromBool(b);
            if (kept != full) any_drop = true;
            ntok.* = kept;
            slot.* = mask;
            log.info("  RADIO video EVS: {d} frames, {d} tubelets x {d} tokens, kept {d}\n", .{ g.frames, g.groups, g.spatial, kept });
            kept_total += kept;
        } else kept_total += full;
        offset += full;
    }

    if (any_drop) {
        if (kept_total == 0) return error.InvalidVisionInput;
        const indices = try req.allocator.alloc(i32, kept_total);
        defer req.allocator.free(indices);
        var row: i32 = 0;
        var dst: usize = 0;
        for (req.item_tokens, keeps) |ntok, slot| {
            if (slot) |mask| {
                for (mask) |keep| {
                    if (keep) {
                        indices[dst] = row;
                        dst += 1;
                    }
                    row += 1;
                }
            } else {
                var i: usize = 0;
                while (i < ntok) : (i += 1) {
                    indices[dst] = row;
                    dst += 1;
                    row += 1;
                }
            }
        }
        if (dst != kept_total) return error.InvalidVisionInput;
        const ishape = [_]c_int{@intCast(indices.len)};
        const ix = mlx.mlx_array_new_data(indices.ptr, &ishape, 1, .int32);
        defer _ = mlx.mlx_array_free(ix);
        var taken = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_axis(&taken, combined.*, ix, 1, rv.s));
        _ = mlx.mlx_array_free(combined.*);
        combined.* = taken;
    }

    req.item_keep = keeps;
    masks_live = false;
}

/// Formats an actionable refusal detail including image dimensions when available.
fn formatRefusalDetail(alloc: std.mem.Allocator, item: VisionItem, why: []const u8) ?[]u8 {
    if (why.len == 0) return null;
    return switch (item) {
        .image => |img| std.fmt.allocPrint(alloc, "{s} (input {d}x{d})", .{ why, img.width, img.height }) catch null,
        .video => |v| std.fmt.allocPrint(alloc, "{s} (input {d}x{d}x{d})", .{ why, v.grid_t, v.grid_h, v.grid_w }) catch null,
        .audio => alloc.dupe(u8, why) catch null,
    };
}

/// The plugin's decoded input for one piece: RGB8 frames (an image is one) or 16 kHz f32 samples.
fn pluginInput(item: VisionItem) abi.MediaInput {
    return switch (item) {
        .image => |img| blk: {
            // RGB8, then the RGBA8 of an image with transparency (`decodeImageToPixels`, `.plugin_rgb`).
            const n = @as(usize, img.width) * img.height * 3;
            const has_alpha = img.pixels.len == n / 3 * 7;
            break :blk .{ .kind = .image, .rgb = .of(img.pixels[0..if (has_alpha) n else img.pixels.len]), .rgba = if (has_alpha) .of(img.pixels[n..]) else .{}, .width = img.width, .height = img.height, .frames = 1 };
        },
        .video => |v| .{ .kind = .video, .rgb = .of(v.pixels), .width = v.grid_w, .height = v.grid_h, .frames = v.grid_t, .fps = v.fps },
        .audio => |pcm| .{ .kind = .audio, .samples = .of(@as([*]const f32, @ptrCast(@alignCast(pcm.ptr)))[0 .. pcm.len / 4]), .sample_rate = 16000 },
    };
}

/// Copies item `i`'s run into the request (`item_runs`, the caller's to free).
fn keepRun(req: *VisionEncodeRequest, pm: *const plugin_media.PluginMedia, key: u64, i: usize) !void {
    if (i >= req.item_runs.len) return error.MediaPlaceholderMismatch;
    req.item_runs[i] = try req.allocator.dupe(u32, pm.run(key) orelse return error.MediaPlaceholderMismatch);
}

/// `[1, n, hidden]` soft tokens for one item.
fn encodeVisionItem(req: *VisionEncodeRequest, vision_enc: anytype, item: VisionItem) !mlx.mlx_array {
    switch (item) {
        .image => |img| {
            if (img.grid_h > 0) {
                // Patch-grid ViT: pixels hold pixel_values [N, feat]; the tower
                // produces [1, N/merge², out_hidden].
                const n: usize = @as(usize, img.grid_h) * img.grid_w;
                const feat: usize = (img.pixels.len / 4) / n;
                const shape = [_]c_int{ @intCast(n), @intCast(feat) };
                const pixel_arr = mlx.mlx_array_new_data(img.pixels.ptr, &shape, 2, .float32);
                defer _ = mlx.mlx_array_free(pixel_arr);
                return vision_enc.forwardPatches(pixel_arr, img.grid_h, img.grid_w);
            }
            const shape = [_]c_int{ 1, 3, @intCast(img.height), @intCast(img.width) };
            const pixel_arr = mlx.mlx_array_new_data(img.pixels.ptr, &shape, 4, .float32);
            defer _ = mlx.mlx_array_free(pixel_arr);
            return vision_enc.forward(pixel_arr);
        },
        .video => |vid| {
            if (vision_enc.radio != null) {
                // RADIO stores raw CHW frames. grid_h/grid_w are the shared pixel size.
                if (vid.grid_t == 0 or vid.grid_h == 0 or vid.grid_w == 0) return error.InvalidVisionInput;
                const bytes: usize = @as(usize, vid.grid_t) * 3 * vid.grid_h * vid.grid_w * 4;
                if (vid.pixels.len != bytes) return error.InvalidVisionInput;
                const shape = [_]c_int{ @intCast(vid.grid_t), 3, @intCast(vid.grid_h), @intCast(vid.grid_w) };
                const pixel_arr = mlx.mlx_array_new_data(vid.pixels.ptr, &shape, 4, .float32);
                defer _ = mlx.mlx_array_free(pixel_arr);
                return vision_enc.forwardRadioVideo(pixel_arr);
            }
            const n: usize = @as(usize, vid.grid_t) * vid.grid_h * vid.grid_w;
            const feat: usize = (vid.pixels.len / 4) / n;
            const shape = [_]c_int{ @intCast(n), @intCast(feat) };
            const pixel_arr = mlx.mlx_array_new_data(vid.pixels.ptr, &shape, 2, .float32);
            defer _ = mlx.mlx_array_free(pixel_arr);
            return vision_enc.forwardVideoPatches(pixel_arr, vid.grid_t, vid.grid_h, vid.grid_w);
        },
        .audio => |clip| {
            if (vision_enc.qwen_audio) |*qa| return qa.forward(clip);
            const cfg = req.model.config orelse return error.NoConfig;
            const spt: usize = if (cfg.audio_samples_per_token > 0) cfg.audio_samples_per_token else 640;
            const n_frames = (clip.len / 4 + spt - 1) / spt;
            if (n_frames == 0) return error.EmptyAudio;
            const buf = try req.allocator.alloc(f32, n_frames * spt);
            defer req.allocator.free(buf); // mlx_array_new_data copies
            @memset(buf, 0);
            @memcpy(std.mem.sliceAsBytes(buf)[0..clip.len], clip);
            const shape = [_]c_int{ 1, @intCast(n_frames), @intCast(spt) };
            const frames_arr = mlx.mlx_array_new_data(buf.ptr, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(frames_arr);
            return vision_enc.forwardAudio(frames_arr);
        },
    }
}

pub fn failVisionRequest(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8) void {
    finishVisionRequest(sch, req, err_name);
}

fn finishVisionRequest(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8) void {
    finishVisionRequestOpt(sch, req, err_name, null);
}

fn finishVisionRequestWithDetail(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8, item: VisionItem, why: []const u8) void {
    const detail = formatRefusalDetail(req.allocator, item, why);
    finishVisionRequestOpt(sch, req, err_name, detail);
}

fn finishVisionRequestOpt(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8, detail: ?[]u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    if (req.error_detail) |old| req.allocator.free(old);
    req.error_detail = detail;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Service one embedding request on the inference thread. Runs the batched
/// forward pass via `generate.computeEmbeddingsBatch(xfm, ...)`, which resets
/// the global xfm.cache before every sub-batch, and wakes the conn thread.
pub fn runEmbedRequest(sch: *Scheduler, req: *EmbedRequest) void {
    const xfm_ptr = req.model.transformer.?;
    // Held in a local: the request lives on the waiting thread's stack and is gone once `done` is observed.
    const vision = req.vision_embeddings;
    defer if (vision) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const sw = io_util.Stopwatch.init(sch.io);
    const results = generate_mod.computeEmbeddingsBatchWith(req.allocator, xfm_ptr, req.token_seqs, vision) catch |err| {
        finishEmbedRequest(sch, req, @errorName(err));
        return;
    };
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.forward_ns = sw.read();
    req.results = results;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

fn finishEmbedRequest(sch: *Scheduler, req: *EmbedRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

// Bar: a transparent image's RGBA, carried behind its RGB, reaches the plugin as `rgba`; an opaque one as RGB only.
test "pluginInput: an image's RGBA behind its RGB reaches the plugin as rgba" {
    var both: [2 * 3 * 7]u8 = undefined;
    for (&both, 0..) |*b, i| b.* = @intCast(i);
    const in = pluginInput(.{ .image = .{ .pixels = &both, .width = 2, .height = 3 } });
    try std.testing.expectEqualSlices(u8, both[0 .. 2 * 3 * 3], in.rgb.slice());
    try std.testing.expectEqualSlices(u8, both[2 * 3 * 3 ..], in.rgba.slice());
    const plain = pluginInput(.{ .image = .{ .pixels = both[0 .. 2 * 3 * 3], .width = 2, .height = 3 } });
    try std.testing.expectEqual(@as(usize, 2 * 3 * 3), plain.rgb.len);
    try std.testing.expectEqual(@as(usize, 0), plain.rgba.len);
}

test "pluginPixelBudget honours declared Parsed.media_max_pixels and falls back to default" {
    var p: abi.Parsed = .{ .media_max_pixels = 1540 * 1540 };
    try std.testing.expectEqual(@as(u64, 1540 * 1540), pluginPixelBudget(&p));

    const unset: abi.Parsed = .{};
    try std.testing.expectEqual(qwen_vision.ENGINE_MAX_PIXELS, pluginPixelBudget(&unset));

    p.size = @offsetOf(abi.Parsed, "media_max_pixels");
    try std.testing.expectEqual(qwen_vision.ENGINE_MAX_PIXELS, pluginPixelBudget(&p));
}

test "admitVisionEncodeMiss reclaims idle towers and unused emb_cache in order and fails closed with InsufficientMemory" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;

    const MockTower = struct {
        resident: u64 = 0,
        evicted_count: u32 = 0,
        idle_evicted_count: u32 = 0,
        drop_active_on_evict: u64 = 0,
        last_now_ns: i64 = 0,
        last_ttl_ns: u64 = 0,

        fn res(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            return self.resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            const freed = self.resident;
            self.resident = 0;
            self.evicted_count += 1;
            if (self.drop_active_on_evict > 0) {
                if (system.memoryOverrides().mlx) |*mm| {
                    mm.active -|= self.drop_active_on_evict;
                }
            }
            return freed;
        }
        fn idle(m: *anyopaque, now_ns: i64, ttl_ns: u64) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            self.last_now_ns = now_ns;
            self.last_ttl_ns = ttl_ns;
            if (self.resident == 0) return 0;
            const freed = self.resident;
            self.resident = 0;
            self.idle_evicted_count += 1;
            return freed;
        }
    };

    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &MockTower.res,
        .evict = &MockTower.ev,
        .maybe_evict_idle = &MockTower.idle,
    };
    const tbl: abi.ModelTable = .{
        .name = .of("mock_lazy"),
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
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.registry = reg;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    sch.hot_prefix_cache = null;
    sch.metrics = null;
    sch.prefix_cache_mem_resolver = null;
    sch.resident_vision_tower_bytes = .init(0);

    var target_tower: MockTower = .{ .resident = 0 };
    var other_tower: MockTower = .{ .resident = 3 << 30, .drop_active_on_evict = 3 << 30 };

    var b_target: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&target_tower) };
    var b_other: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&other_tower) };
    var xfm_target: Transformer = undefined;
    xfm_target.plugin = &b_target;
    var xfm_other: Transformer = undefined;
    xfm_other.plugin = &b_other;

    const e_target = try reg.registerStub("target", "/tmp/mock_target", 0);
    const e_other = try reg.registerStub("other", "/tmp/mock_other", 0);
    e_target.state = .ready;
    e_target.transformer = &xfm_target;
    e_other.state = .ready;
    e_other.transformer = &xfm_other;
    defer {
        e_target.state = .unloaded;
        e_target.transformer = null;
        e_target.vision_encoder = null;
        e_other.state = .unloaded;
        e_other.transformer = null;
    }

    var parsed: abi.Parsed = .{};
    var ve: VisionEncoder = undefined;
    ve.allocator = a;
    ve.emb_cache = .{};
    defer ve.emb_cache.deinit(a);
    ve.plugin_media = .{ .hooks = undefined, .model = @ptrCast(&target_tower), .parsed = &parsed, .a = a };
    defer ve.plugin_media.?.deinit();
    e_target.vision_encoder = &ve;

    // Seed one stale entry (epoch 1) and one active entry (epoch 2).
    const dummy = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(dummy);
    ve.emb_cache.put(a, 111, dummy, vision_mod.EmbeddingCache.CAP_BYTES, 0);
    const epoch = ve.emb_cache.beginRequest();
    ve.emb_cache.put(a, 222, dummy, vision_mod.EmbeddingCache.CAP_BYTES, epoch);

    var req: VisionEncodeRequest = .{
        .model = e_target,
        .items = &.{},
        .item_keys = &.{},
        .item_tokens = &.{},
        .allocator = a,
    };

    // Case 1: Low headroom (2 GiB < ~4.40 GiB cold at 5,336 patches), reclaiming other idle tower lifts headroom to 5 GiB -> admits without touching emb_cache!
    system.memoryOverrides().* = .{
        .device_working_set = 40 << 30,
        .machine_free = .{ .request = 40 << 30, .idle = 40 << 30 },
        .mlx = .{ .active = 38 << 30, .pool = 0 },
    };
    try admitVisionEncodeMiss(&sch, &req, &ve, epoch, 5_336);
    try testing.expectEqual(@as(u32, 1), other_tower.evicted_count);
    try testing.expect(ve.emb_cache.contains(111));
    try testing.expect(ve.emb_cache.contains(222));

    // Case 2: Still insufficient headroom (2 GiB < ~4.40 GiB) after reclaiming everything -> evicts unused emb_cache (111), preserves active (222), fails closed with InsufficientMemory.
    system.memoryOverrides().* = .{
        .device_working_set = 40 << 30,
        .machine_free = .{ .request = 40 << 30, .idle = 40 << 30 },
        .mlx = .{ .active = 38 << 30, .pool = 0 },
    };
    try testing.expectError(error.InsufficientMemory, admitVisionEncodeMiss(&sch, &req, &ve, epoch, 5_336));
    try testing.expect(!ve.emb_cache.contains(111));
    try testing.expect(ve.emb_cache.contains(222));

    // Case 3: Periodic idle-TTL eviction invokes maybe_evict_idle with exact timestamp and 60s TTL,
    // and updates registry current_resident_bytes + published tower gauge.
    other_tower.resident = 3 << 30;
    e_other.bytes_resident = 3 << 30;
    reg.current_resident_bytes = 3 << 30;
    publishVisionTowerResidency(&sch);
    try testing.expectEqual(@as(u64, 3 << 30), sch.resident_vision_tower_bytes.load(.monotonic));
    try testing.expect(hasResidentVisionTower(&sch));
    const idle_freed = evictIdleVisionTowers(&sch, 90 * std.time.ns_per_s, VISION_TOWER_IDLE_TTL_NS);
    try testing.expectEqual(@as(u64, 3 << 30), idle_freed);
    try testing.expectEqual(@as(u32, 1), other_tower.idle_evicted_count);
    try testing.expectEqual(@as(i64, 90 * std.time.ns_per_s), other_tower.last_now_ns);
    try testing.expectEqual(VISION_TOWER_IDLE_TTL_NS, other_tower.last_ttl_ns);
    try testing.expect(!hasResidentVisionTower(&sch));
    try testing.expectEqual(@as(u64, 0), sch.resident_vision_tower_bytes.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "admitVisionEncodeMiss bypasses non-lifecycle plugin_media models at low headroom with zero evictions" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;

    const OtherTower = struct {
        resident: u64 = 3 << 30,
        evicted_count: u32 = 0,
        fn res(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            self.evicted_count += 1;
            const f = self.resident;
            self.resident = 0;
            return f;
        }
        fn idle(_: *anyopaque, _: i64, _: u64) callconv(.c) u64 {
            return 0;
        }
    };

    const non_lazy_tbl: abi.ModelTable = .{
        .name = .of("mock_resident_vision"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = undefined,
        .weights = undefined,
        .media_lifecycle = null,
    };
    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &OtherTower.res,
        .evict = &OtherTower.ev,
        .maybe_evict_idle = &OtherTower.idle,
    };
    const lazy_tbl: abi.ModelTable = .{
        .name = .of("mock_other_lazy"),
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
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.registry = reg;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    sch.hot_prefix_cache = null;
    sch.metrics = null;
    sch.prefix_cache_mem_resolver = null;
    sch.resident_vision_tower_bytes = .init(0);

    var dummy_model: u8 = 0;
    var other_tower: OtherTower = .{};
    var b_target: plugin_driver.Bound = .{ .table = &non_lazy_tbl, .model = @ptrCast(&dummy_model) };
    var b_other: plugin_driver.Bound = .{ .table = &lazy_tbl, .model = @ptrCast(&other_tower) };
    var xfm_target: Transformer = undefined;
    xfm_target.plugin = &b_target;
    var xfm_other: Transformer = undefined;
    xfm_other.plugin = &b_other;

    const e_target = try reg.registerStub("non_lazy", "/tmp/mock_non_lazy", 0);
    const e_other = try reg.registerStub("other_lazy", "/tmp/mock_other_lazy", 0);
    e_target.state = .ready;
    e_target.transformer = &xfm_target;
    e_other.state = .ready;
    e_other.transformer = &xfm_other;
    defer {
        e_target.state = .unloaded;
        e_target.transformer = null;
        e_target.vision_encoder = null;
        e_other.state = .unloaded;
        e_other.transformer = null;
    }

    var parsed: abi.Parsed = .{};
    var ve: VisionEncoder = undefined;
    ve.allocator = a;
    ve.emb_cache = .{};
    defer ve.emb_cache.deinit(a);
    ve.plugin_media = .{ .hooks = undefined, .model = @ptrCast(&dummy_model), .parsed = &parsed, .a = a };
    defer ve.plugin_media.?.deinit();
    e_target.vision_encoder = &ve;

    const dummy = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(dummy);
    ve.emb_cache.put(a, 111, dummy, vision_mod.EmbeddingCache.CAP_BYTES, 0);
    const epoch = ve.emb_cache.beginRequest();

    var req: VisionEncodeRequest = .{
        .model = e_target,
        .items = &.{},
        .item_keys = &.{},
        .item_tokens = &.{},
        .allocator = a,
    };

    // Only 100 MiB headroom free: non-lifecycle plugin must bypass completely with zero evictions.
    system.memoryOverrides().* = .{
        .device_working_set = 40 << 30,
        .machine_free = .{ .request = 40 << 30, .idle = 40 << 30 },
        .mlx = .{ .active = (40 << 30) - (100 << 20), .pool = 0 },
    };
    try admitVisionEncodeMiss(&sch, &req, &ve, epoch, 12_100);
    try testing.expectEqual(@as(u32, 0), other_tower.evicted_count);
    try testing.expect(ve.emb_cache.contains(111));
}

test "requiredVisionHeadroomBytes scales with patch count and warm Nano 64 GB admits without eviction" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;

    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const nano_tower_bytes: u64 = 3_339_169_792; // ~3.11 GiB

    // 1540x1540 (12,100 patches) activation + safety budget covers real 1.20 GiB Metal peak + 512 MiB margin (~1.86 GiB).
    const warm_1540 = requiredVisionHeadroomBytes(12_100, false, nano_tower_bytes);
    try testing.expect(warm_1540 >= 1_400 * MiB);
    try testing.expect(warm_1540 <= 2_000 * MiB);
    try testing.expectEqual(visionActivationHeadroomBytes(12_100), warm_1540);

    // Cold 1540x1540 adds validated tower bytes on top of activation + safety.
    const cold_1540 = requiredVisionHeadroomBytes(12_100, true, nano_tower_bytes);
    try testing.expectEqual(nano_tower_bytes + warm_1540, cold_1540);

    // Cold tight-mode max (5,336 patches) fits inside Nano 48 GB headroom (~4.67 GiB).
    const cold_tight = requiredVisionHeadroomBytes(5_336, true, nano_tower_bytes);
    try testing.expect(cold_tight < (4_670 * MiB));

    // Monotonic scaling: 4,144 < 5,336 < 6,820 < 12,100 patches.
    try testing.expect(visionActivationHeadroomBytes(4_144) < visionActivationHeadroomBytes(5_336));
    try testing.expect(visionActivationHeadroomBytes(5_336) < visionActivationHeadroomBytes(6_820));
    try testing.expect(visionActivationHeadroomBytes(6_820) < visionActivationHeadroomBytes(12_100));

    // Nano 64 GB warm-tower scenario: 48 GiB ceiling, 43.0 GiB active (38.9 trunk + 3.1 warm tower + 1.0 KV),
    // 5.0 GiB free -> follow-up 1080p and 1540x1540 misses admit cleanly without touching own tower, other towers,
    // unused emb_cache, or hot prefix cache.
    const MockWarm = struct {
        resident: u64 = 0,
        cold_weight_bytes: u64 = nano_tower_bytes,
        evicted_count: u32 = 0,
        drop_active_on_evict: u64 = 0,
        fn res(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            const f = self.resident;
            self.resident = 0;
            self.evicted_count += 1;
            if (self.drop_active_on_evict > 0) {
                if (system.memoryOverrides().mlx) |*mm| mm.active -|= self.drop_active_on_evict;
            }
            return f;
        }
        fn idle(_: *anyopaque, _: i64, _: u64) callconv(.c) u64 {
            return 0;
        }
        fn weightBytes(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).cold_weight_bytes;
        }
    };

    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &MockWarm.res,
        .evict = &MockWarm.ev,
        .maybe_evict_idle = &MockWarm.idle,
        .tower_weight_bytes = &MockWarm.weightBytes,
    };
    const tbl: abi.ModelTable = .{
        .name = .of("mock_nano64"),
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
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.registry = reg;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    sch.hot_prefix_cache = null;
    sch.metrics = null;
    sch.prefix_cache_mem_resolver = null;
    sch.resident_vision_tower_bytes = .init(nano_tower_bytes);

    var nano_tower: MockWarm = .{ .resident = nano_tower_bytes };
    var other_tower: MockWarm = .{ .resident = 2 * GiB, .drop_active_on_evict = 2 * GiB };
    var b_nano: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&nano_tower) };
    var b_other: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&other_tower) };
    var xfm_nano: Transformer = undefined;
    xfm_nano.plugin = &b_nano;
    var xfm_other: Transformer = undefined;
    xfm_other.plugin = &b_other;

    const e_nano = try reg.registerStub("nano64", "/tmp/mock_nano64", 0);
    const e_other = try reg.registerStub("other_model", "/tmp/mock_other_model", 0);
    e_nano.state = .ready;
    e_nano.transformer = &xfm_nano;
    e_other.state = .ready;
    e_other.transformer = &xfm_other;
    defer {
        e_nano.state = .unloaded;
        e_nano.transformer = null;
        e_nano.vision_encoder = null;
        e_other.state = .unloaded;
        e_other.transformer = null;
    }

    var parsed: abi.Parsed = .{};
    var ve: VisionEncoder = undefined;
    ve.allocator = a;
    ve.emb_cache = .{};
    defer ve.emb_cache.deinit(a);
    ve.plugin_media = .{ .hooks = undefined, .model = @ptrCast(&nano_tower), .parsed = &parsed, .a = a };
    defer ve.plugin_media.?.deinit();
    e_nano.vision_encoder = &ve;

    const dummy = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(dummy);
    ve.emb_cache.put(a, 501, dummy, vision_mod.EmbeddingCache.CAP_BYTES, 0);
    const epoch = ve.emb_cache.beginRequest();

    var req: VisionEncodeRequest = .{
        .model = e_nano,
        .items = &.{},
        .item_keys = &.{},
        .item_tokens = &.{},
        .allocator = a,
    };

    // 48 GiB ceiling, 43 GiB active -> 5 GiB free: admits both 1080p (6,820) and 1540x1540 (12,100) cleanly!
    system.memoryOverrides().* = .{
        .device_working_set = 48 * GiB,
        .machine_free = .{ .request = 48 * GiB, .idle = 48 * GiB },
        .mlx = .{ .active = 43 * GiB, .pool = 0 },
    };
    try admitVisionEncodeMiss(&sch, &req, &ve, epoch, 6_820);
    try admitVisionEncodeMiss(&sch, &req, &ve, epoch, 12_100);
    try testing.expectEqual(@as(u32, 0), nano_tower.evicted_count);
    try testing.expectEqual(@as(u32, 0), other_tower.evicted_count);
    try testing.expect(ve.emb_cache.contains(501));

    // Tight warm miss (1.0 GiB free < 1.37 GiB required for 6,820 patches): evicting other model's idle
    // tower lifts headroom to 3.0 GiB and admits while keeping our own warm tower and emb_cache intact.
    system.memoryOverrides().* = .{
        .device_working_set = 48 * GiB,
        .machine_free = .{ .request = 48 * GiB, .idle = 48 * GiB },
        .mlx = .{ .active = 47 * GiB, .pool = 0 },
    };
    try admitVisionEncodeMiss(&sch, &req, &ve, epoch, 6_820);
    try testing.expectEqual(@as(u32, 0), nano_tower.evicted_count);
    try testing.expectEqual(@as(u32, 1), other_tower.evicted_count);
    try testing.expect(ve.emb_cache.contains(501));
}

test "mediaPixelBudget honors tight-mode override and runVisionEncode rejects bad input in prepare before admission" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;

    const TightMock = struct {
        tight: bool = true,
        resident: u64 = 0,
        evicted_count: u32 = 0,
        seen_budget: u64 = 0,

        fn res(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            self.evicted_count += 1;
            const f = self.resident;
            self.resident = 0;
            return f;
        }
        fn idle(_: *anyopaque, _: i64, _: u64) callconv(.c) u64 {
            return 0;
        }
        fn budget(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            return if (self.tight) 5_336 * 14 * 14 else 0;
        }
        fn prepare(_: *const abi.Parsed, in: *const abi.MediaInput, b: u64, _: *abi.MediaItem) callconv(.c) abi.Verdict {
            if (in.width == 0 or in.height == 0) {
                return abi.Verdict.refuse(.unsupported, "image dimensions are invalid; crop or downscale");
            }
            _ = b;
            return abi.Verdict.refuse(.unsupported, "rejected before admission");
        }
        fn tower(_: *anyopaque, _: *const abi.MediaItem, _: *abi.Array) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.failed, "must not reach tower");
        }
    };

    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &TightMock.res,
        .evict = &TightMock.ev,
        .maybe_evict_idle = &TightMock.idle,
        .pixel_budget = &TightMock.budget,
    };
    const m_hooks: abi.MediaHooks = .{
        .tower = &TightMock.tower,
        .prepare = &TightMock.prepare,
    };
    const tbl: abi.ModelTable = .{
        .name = .of("mock_tight"),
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

    var st: TightMock = .{ .tight = true };
    var other: TightMock = .{ .tight = false, .resident = 3 << 30 };
    var b_st: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&st) };
    var b_other: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&other) };
    var xfm_st: Transformer = undefined;
    xfm_st.plugin = &b_st;
    var xfm_other: Transformer = undefined;
    xfm_other.plugin = &b_other;

    var parsed: abi.Parsed = .{ .media_max_pixels = 1540 * 1540 };
    try testing.expectEqual(@as(u64, 5_336 * 14 * 14), mediaPixelBudget(&xfm_st, &parsed));
    st.tight = false;
    try testing.expectEqual(@as(u64, 1540 * 1540), mediaPixelBudget(&xfm_st, &parsed));
    st.tight = true;

    var reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.registry = reg;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    sch.hot_prefix_cache = null;
    sch.metrics = null;
    sch.prefix_cache_mem_resolver = null;
    sch.resident_vision_tower_bytes = .init(3 << 30);

    const e_st = try reg.registerStub("tight_model", "/tmp/mock_tight", 0);
    const e_other = try reg.registerStub("other_model", "/tmp/mock_other", 0);
    e_st.state = .ready;
    e_st.transformer = &xfm_st;
    e_other.state = .ready;
    e_other.transformer = &xfm_other;
    defer {
        e_st.state = .unloaded;
        e_st.transformer = null;
        e_st.vision_encoder = null;
        e_other.state = .unloaded;
        e_other.transformer = null;
    }

    var ve: VisionEncoder = undefined;
    ve.allocator = a;
    ve.emb_cache = .{};
    defer ve.emb_cache.deinit(a);
    ve.plugin_media = .{ .hooks = &m_hooks, .model = @ptrCast(&st), .parsed = &parsed, .a = a };
    defer ve.plugin_media.?.deinit();
    e_st.vision_encoder = &ve;

    const dummy = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(dummy);
    ve.emb_cache.put(a, 777, dummy, vision_mod.EmbeddingCache.CAP_BYTES, 0);

    // Even with zero headroom, an invalid image fails in CPU prepare BEFORE admission touches any tower or cache.
    system.memoryOverrides().* = .{
        .device_working_set = 40 << 30,
        .machine_free = .{ .request = 40 << 30, .idle = 40 << 30 },
        .mlx = .{ .active = 40 << 30, .pool = 0 },
    };
    const items = [_]VisionItem{.{ .image = .{ .pixels = &.{}, .width = 0, .height = 0 } }};
    const keys = [_]u64{999};
    var toks = [_]usize{0};
    var req: VisionEncodeRequest = .{
        .model = e_st,
        .items = &items,
        .item_keys = &keys,
        .item_tokens = &toks,
        .allocator = a,
    };
    runVisionEncode(&sch, &req);
    defer if (req.error_name) |n| a.free(n);
    defer if (req.error_detail) |d| a.free(d);
    try testing.expect(req.done);
    try testing.expectEqualStrings("MediaUnsupported", req.error_name.?);
    try testing.expect(req.error_detail != null);
    try testing.expect(std.mem.indexOf(u8, req.error_detail.?, "0x0") != null);
    // Zero evictions happened!
    try testing.expectEqual(@as(u32, 0), other.evicted_count);
    try testing.expect(ve.emb_cache.contains(777));
}


test "lazy tower load and evict update registry residency, published tower gauge, and hot-cache budget" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const BudgetRevise = @import("cache/budget.zig").BudgetRevise;

    const saved_ovr = system.memoryOverrides().*;
    defer system.memoryOverrides().* = saved_ovr;

    const GiB: u64 = 1 << 30;
    const MockTower = struct {
        resident: u64 = 0,
        fn res(m: *anyopaque) callconv(.c) u64 {
            return @as(*@This(), @ptrCast(@alignCast(m))).resident;
        }
        fn ev(m: *anyopaque) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(m));
            const f = self.resident;
            self.resident = 0;
            if (system.memoryOverrides().mlx) |*mm| mm.active -|= f;
            return f;
        }
        fn idle(_: *anyopaque, _: i64, _: u64) callconv(.c) u64 {
            return 0;
        }
        fn resolver(_: *model_mod.ModelConfig, _: u64, rev: BudgetRevise, idle_out: *u64) u64 {
            idle_out.* = 0;
            const active = system.memoryNow().active -| rev.exclude_bytes;
            return (48 * GiB) -| active;
        }
    };

    const lc_hooks: abi.MediaLifecycleHooks = .{
        .resident_bytes = &MockTower.res,
        .evict = &MockTower.ev,
        .maybe_evict_idle = &MockTower.idle,
    };
    const tbl: abi.ModelTable = .{
        .name = .of("mock_budget_sync"),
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

    var tower: MockTower = .{ .resident = 0 };
    var bound: plugin_driver.Bound = .{ .table = &tbl, .model = @ptrCast(&tower) };
    var xfm: Transformer = undefined;
    xfm.plugin = &bound;
    var cfg = model_mod.ModelConfig{};

    const hc = try a.create(prefix_cache_mod.HotPrefixCache);
    hc.* = prefix_cache_mod.HotPrefixCache.init(a, 4);
    hc.max_kv_bytes = 7 * GiB;

    const entry = try reg.registerStub("m", "/tmp/mock_budget_sync", 0);
    entry.state = .ready;
    entry.transformer = &xfm;
    entry.config = &cfg;
    entry.prefix_cache = hc;
    entry.bytes_resident = 41 * GiB;
    reg.current_resident_bytes = 41 * GiB;
    defer {
        entry.state = .unloaded;
        entry.transformer = null;
        entry.config = null;
    }

    var sch: Scheduler = undefined;
    sch.io = io;
    sch.allocator = a;
    sch.registry = reg;
    sch.current_model = entry;
    sch.hot_prefix_cache = hc;
    sch.prefix_cache_mem_resolver = &MockTower.resolver;
    sch.prefix_cache_mem_bytes = 0;
    sch.metrics = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = .init(0);
    sch.reclaimable_hot_cache_bytes = .init(0);
    sch.resident_live_kv_bytes = .init(0);
    sch.resident_vision_tower_bytes = .init(0);
    sch.hot_cache_parked_bytes = .init(0);
    sch.hot_cache_checked_out_bytes = .init(0);
    sch.hot_cache_evicted_billed_bytes = .init(0);
    sch.hot_cache_evicted_live_bytes = .init(0);
    defer if (sch.hot_cache_digests.len > 0) a.free(sch.hot_cache_digests);

    // Cold tower loads (+3 GiB): active rises 41 -> 44 GiB, registry & tower gauge update,
    // and hot-cache budget immediately shrinks 7 GiB -> 4 GiB so prefixes are not over-retained.
    tower.resident = 3 * GiB;
    system.memoryOverrides().* = .{
        .device_working_set = 48 * GiB,
        .machine_free = .{ .request = 48 * GiB, .idle = 48 * GiB },
        .mlx = .{ .active = 44 * GiB, .pool = 0 },
    };
    syncVisionTowerResidencyDelta(&sch, entry, 0);
    try testing.expectEqual(44 * GiB, entry.bytes_resident);
    try testing.expectEqual(44 * GiB, reg.current_resident_bytes);
    try testing.expectEqual(3 * GiB, sch.resident_vision_tower_bytes.load(.monotonic));
    try testing.expectEqual(4 * GiB, hc.max_kv_bytes);

    // Evicting the tower (-3 GiB) restores active to 41 GiB, updates registry & gauge back to baseline,
    // and raises hot-cache budget back to 7 GiB.
    try testing.expectEqual(3 * GiB, evictAllVisionTowers(&sch, null));
    try testing.expectEqual(41 * GiB, entry.bytes_resident);
    try testing.expectEqual(41 * GiB, reg.current_resident_bytes);
    try testing.expectEqual(@as(u64, 0), sch.resident_vision_tower_bytes.load(.monotonic));
    try testing.expectEqual(7 * GiB, hc.max_kv_bytes);
}

test "liveVisionHeadroom clears stale promise_ledger when no decoding slots are live" {
    const testing = std.testing;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ceil = memory_ceiling.overrides().static_ceiling;
    const saved_free = memory_ceiling.overrides().machine_free;
    const saved_mlx = system.memoryOverrides().mlx;
    defer {
        memory_ceiling.overrides().static_ceiling = saved_ceil;
        memory_ceiling.overrides().machine_free = saved_free;
        system.memoryOverrides().mlx = saved_mlx;
    }

    // Nano 48 GB tight mode under 36 GiB ceiling with 31.32 GiB active (~4.68 GiB free):
    // a stale 1.25 GiB promise left behind after all slots finished must not block a 5,292-patch cold encode.
    memory_ceiling.overrides().static_ceiling = 36 * GiB;
    memory_ceiling.overrides().machine_free = .{ .request = 20 * GiB, .idle = 20 * GiB };
    system.memoryOverrides().mlx = .{ .active = 32_076 * MiB, .pool = 0 };

    var sch: Scheduler = undefined;
    sch.io = std.Io.Threaded.global_single_threaded.io();
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.gen_reserve_bytes = 0;
    sch.promise_ledger = .{};
    sch.promise_ledger.admit(1_258 * MiB, 32_076 * MiB);

    const room = liveVisionHeadroom(&sch, null);
    try testing.expectEqual(@as(u64, 0), sch.promise_ledger.promised);
    try testing.expectEqual(@as(u64, (36 * 1024 - 32_076) * MiB), room);
    const req_5292 = requiredVisionHeadroomBytes(5_292, true, 3_339_169_792);
    try testing.expect(room >= req_5292);
}

test "Anthropic count_tokens plans Mistral5 image rows including breaks without the tower" {
    const t = std.testing;
    const media = @import("../../plugins/nemochonk/media.zig");
    var c: @import("../../plugins/nemochonk/config.zig").Config = .{ .vision = .{ .present = true } };
    var parsed: abi.Parsed = .{ .private = &c };
    parsed.placeholder_ids.image = 10;
    const hooks: abi.MediaHooks = .{ .prepare = &media.prepareHook, .placeholder_rows = &media.placeholderRowsHook, .tower = undefined };
    var pm: plugin_media.PluginMedia = .{ .hooks = &hooks, .parsed = &parsed, .model = undefined, .a = t.allocator };
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.transformer = null;
    lm.tokenizer = null;
    const pixels: [56 * 56 * 3]u8 = @splat(128);
    var rows: [1]usize = undefined;
    var runs = [_][]u32{&.{}};
    var req: VisionEncodeRequest = .{
        .model = &lm,
        .allocator = t.allocator,
        .items = &.{.{ .image = .{ .width = 56, .height = 56, .pixels = &pixels } }},
        .item_keys = &.{1},
        .item_tokens = &rows,
        .item_runs = &runs,
        .plan_only = true,
    };
    try t.expect(!needsColdTowerLoad(&req));
    try planImageRuns(&req, &pm);
    defer t.allocator.free(runs[0]);
    try t.expectEqual(4, rows[0]);
    try t.expectEqualSlices(u32, &.{ 10, 10, 12, 10, 10, 13 }, runs[0]);
}
