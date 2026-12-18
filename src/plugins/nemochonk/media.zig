//! Mistral 5 (NemoChonk) lazy BF16 vision state and `abi.MediaHooks`:
//! zero vision weight allocation at trunk boot, on-demand validated BF16 tower load
//! on the first embedding-cache miss, tight-mode 5,336-patch cap with immediate
//! post-encode eviction (before LLM prefill), normal-mode 12,100-patch cap with
//! 60 s idle TTL eviction, and `prepare` / `tower` / `placeholder_rows` hooks.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const log = @import("../../sdk/util/log.zig");
const crt = @import("../../sdk/util/crt.zig");
const config = @import("config.zig");
const trunk = @import("trunk.zig");
const preprocess = @import("preprocess.zig");
const vision = @import("vision.zig");

pub const VisionConfig = preprocess.VisionConfig;
pub const MAX_PATCHES_TIGHT: u32 = preprocess.MAX_PATCHES_TIGHT;
pub const MAX_PATCHES_NORMAL: u32 = preprocess.MAX_PATCHES_NORMAL;
pub const DEFAULT_IDLE_TTL_NS: i128 = 60 * std.time.ns_per_s;

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

fn monotonicNowNs() i128 {
    return @as(i128, crt.monotonicNs());
}

/// Lazy vision tower residency state attached to `trunk.Model`.
/// Holds zero GPU/weight memory until the first uncached `encode()` call.
pub const State = struct {
    alloc: std.mem.Allocator,
    model_dir: []u8,
    vcfg: VisionConfig,
    hidden_size: u32,
    tower: ?vision.Tower = null,
    last_used_ns: i128 = 0,
    resident_bytes: u64 = 0,

    /// Store owned path + config without loading any vision weights (`resident_bytes = 0`).
    pub fn init(
        alloc: std.mem.Allocator,
        model_dir: []const u8,
        vcfg: VisionConfig,
        hidden_size: u32,
    ) !State {
        const dir_copy = try alloc.dupe(u8, model_dir);
        return .{
            .alloc = alloc,
            .model_dir = dir_copy,
            .vcfg = vcfg,
            .hidden_size = hidden_size,
            .tower = null,
            .last_used_ns = 0,
            .resident_bytes = 0,
        };
    }

    /// Release the loaded tower (if resident), clear MLX allocator cache, and free `model_dir`.
    pub fn deinit(self: *State) void {
        if (self.tower != null) {
            _ = self.evict();
        }
        if (self.model_dir.len > 0) {
            self.alloc.free(self.model_dir);
        }
        self.model_dir = &.{};
        self.resident_bytes = 0;
        self.last_used_ns = 0;
    }

    /// Synchronize GPU, free the loaded tower, clear MLX cache, reset `resident_bytes = 0`,
    /// and return the freed byte count. No-op returning 0 when no tower is resident.
    pub fn evict(self: *State) u64 {
        if (self.tower) |*t| {
            const freed = self.resident_bytes;
            _ = mlx.mlx_synchronize(t.s);
            t.deinit();
            self.tower = null;
            self.resident_bytes = 0;
            _ = mlx.mlx_clear_cache();
            _ = mlx.applyWiredPolicy();
            return freed;
        }
        self.resident_bytes = 0;
        return 0;
    }

    /// Evict the resident tower if at least `idle_ttl_ns` (default 60 s when `<= 0`)
    /// has elapsed since `last_used_ns`. Returns freed bytes, or 0 if kept / absent.
    pub fn maybeEvictIdle(self: *State, now_ns: i128, idle_ttl_ns: i128) u64 {
        if (self.tower == null) return 0;
        const ttl = if (idle_ttl_ns > 0) idle_ttl_ns else DEFAULT_IDLE_TTL_NS;
        if (now_ns < self.last_used_ns) return 0;
        if (now_ns - self.last_used_ns >= ttl) return self.evict();
        return 0;
    }

    /// Currently resident BF16 vision tower bytes (0 when evicted or not yet loaded).
    pub fn residentBytes(self: *const State) u64 {
        return self.resident_bytes;
    }

    /// Encode one prepared image item into `[1, rows, hidden_size]` BF16 soft tokens in `out`.
    /// Enforces `5,336` patch cap in `tight_mode` and `12,100` patch cap in normal mode before
    /// loading weights, lazy-loads the 276 validated BF16 keys on first miss, evaluates output
    /// and checks MLX errors, and immediately evicts the tower in `tight_mode` before returning.
    pub fn encode(
        self: *State,
        item: *const abi.MediaItem,
        tight_mode: bool,
        out: *mlx.mlx_array,
    ) Verdict {
        out.* = .{};
        if (item.kind != .image) {
            return Verdict.refuse(.unsupported, "nemochonk: images only");
        }
        const gh = item.grid[1];
        const gw = item.grid[2];
        const merge = self.vcfg.spatial_merge_size;
        if (gh == 0 or gw == 0 or merge == 0 or gh % merge != 0 or gw % merge != 0) {
            return Verdict.refuse(.unsupported, "nemochonk: invalid vision patch grid");
        }

        const patches: u64 = @as(u64, gh) * gw;
        const max_patches: u64 = if (tight_mode) MAX_PATCHES_TIGHT else MAX_PATCHES_NORMAL;
        if (patches > max_patches) {
            log.warn("nemochonk vision: image grid {d}x{d} ({d} patches) exceeds {s} cap ({d})\n", .{
                gh,
                gw,
                patches,
                if (tight_mode) "tight-mode" else "max",
                max_patches,
            });
            return if (tight_mode)
                Verdict.refuse(.unsupported, "nemochonk: image exceeds tight-mode cap (5336 patches, ~1280x800); crop or downscale")
            else
                Verdict.refuse(.unsupported, "nemochonk: image exceeds max cap (12100 patches, 1540x1540); crop or downscale");
        }

        const pixels: mlx.mlx_array = .{ .ctx = item.pixels.ctx };
        if (pixels.ctx == null) {
            return Verdict.refuse(.failed, "nemochonk: missing prepared image pixels");
        }

        if (self.tower == null) {
            if (self.model_dir.len == 0) {
                return Verdict.refuse(.unsupported, "nemochonk: vision model directory is not configured");
            }
            const loaded = vision.Tower.loadFromDir(
                self.alloc,
                self.model_dir,
                self.vcfg,
                self.hidden_size,
            ) catch |e| {
                log.err("nemochonk vision: lazy BF16 tower load failed ({s})\n", .{@errorName(e)});
                return switch (e) {
                    error.MissingVisionWeights, error.InvalidVisionWeights, error.InvalidVisionConfig => Verdict.refuse(.unsupported, "nemochonk: invalid or missing vision weights"),
                    else => Verdict.named(.failed, @errorName(e)),
                };
            };
            self.resident_bytes = loaded.resident_bytes;
            self.tower = loaded;
        }

        const t = &self.tower.?;
        const rows = t.forward(pixels, gh, gw, tight_mode) catch |e| {
            log.err("nemochonk vision: forward failed ({s})\n", .{@errorName(e)});
            if (tight_mode) _ = self.evict();
            return Verdict.named(.failed, @errorName(e));
        };

        mlx.check(mlx.mlx_array_eval(rows)) catch |e| {
            _ = mlx.mlx_array_free(rows);
            if (tight_mode) _ = self.evict();
            return Verdict.named(.failed, @errorName(e));
        };

        self.last_used_ns = monotonicNowNs();
        if (tight_mode) {
            // Synchronize and release the BF16 tower + MLX buffer pool BEFORE LLM prefill starts.
            const freed = self.evict();
            if (freed > 0) {
                log.info("[nemochonk] vision: tight-mode evicted {d} MiB before prefill\n", .{freed >> 20});
            }
        }

        out.* = rows;
        return .ok;
    }
};

pub const hooks = abi.MediaHooks{
    .tower = &towerHook,
    .prepare = &prepareHook,
    .placeholder_rows = &placeholderRowsHook,
};

pub fn prepareHook(
    p: *const abi.Parsed,
    in: *const abi.MediaInput,
    budget: u64,
    out: *abi.MediaItem,
) callconv(.c) Verdict {
    if (in.kind != .image or in.frames != 1) {
        return Verdict.refuse(.unsupported, "nemochonk: images only");
    }
    const c = config.of(p);
    const vcfg = preprocess.visionConfigOf(c);
    if (!vcfg.present) {
        return Verdict.refuse(.unsupported, "nemochonk: pack has no vision tower");
    }
    if (in.width == 0 or in.height == 0 or in.rgb.len != @as(usize, in.width) * in.height * 3) {
        return Verdict.refuse(.unsupported, "nemochonk: invalid image dimensions or RGB buffer");
    }
    // Honor smaller explicit budgets (such as tight-mode 5,336-patch auto-downscale) while
    // letting Pixtral's native 1540^2 limit govern normal mode (including engine default 1536^2).
    const native_max: u64 = @as(u64, vcfg.image_size) * vcfg.image_size;
    const max_pixels: u64 = if (budget > 0 and budget < native_max and budget != qwen_vision.ENGINE_MAX_PIXELS) budget else 0;
    const px = preprocess.preprocess(gpa, in.rgb.slice(), in.height, in.width, vcfg, max_pixels) catch |e| {
        return switch (e) {
            error.InvalidImageDimensions => Verdict.refuse(.unsupported, "nemochonk: invalid image dimensions; crop or downscale"),
            else => Verdict.named(.failed, @errorName(e)),
        };
    };
    if (px.patches > MAX_PATCHES_NORMAL) {
        gpa.free(px.bytes);
        return Verdict.refuse(.unsupported, "nemochonk: image exceeds max cap (12100 patches, 1540x1540); crop or downscale");
    }
    out.* = .{
        .kind = .image,
        .rows = px.rows,
        .grid = .{ 1, px.grid_h, px.grid_w },
        .bytes = .of(px.bytes),
        .free = &freeBytes,
    };
    return .ok;
}

fn freeBytes(item: *abi.MediaItem) callconv(.c) void {
    const slice = item.bytes.slice();
    if (slice.len > 0) gpa.free(@constCast(slice));
    item.bytes = .{};
}

pub fn towerHook(mp: *anyopaque, item: *const abi.MediaItem, out: *abi.Array) callconv(.c) Verdict {
    const m = trunk.of(mp);
    const st = &(m.vision orelse return Verdict.refuse(.unsupported, "nemochonk: this pack has no vision tower"));
    var rows: mlx.mlx_array = .{};
    const v = st.encode(item, m.tight_vision_mode, &rows);
    if (!v.isOk()) {
        if (rows.ctx != null) _ = mlx.mlx_array_free(rows);
        return v;
    }
    out.* = .{ .ctx = rows.ctx };
    return .ok;
}

pub fn placeholderRowsHook(
    p: *const abi.Parsed,
    item: *const abi.MediaItem,
    _: *const abi.TextTokens,
    out: [*]u32,
    cap: u32,
) callconv(.c) u32 {
    const vcfg = preprocess.visionConfigOf(config.of(p));
    return preprocess.writePlaceholderRows(vcfg, item.grid[1], item.grid[2], item.rows, out, cap);
}

// ── tests ──

const testing = std.testing;

test "pixtral media: State.init allocates zero weights and enforces tight/normal patch caps before loading" {
    const a = testing.allocator;
    const vcfg: VisionConfig = .{ .present = true };
    var st = try State.init(a, "/nonexistent/model", vcfg, 5632);
    defer st.deinit();

    try testing.expect(st.tower == null);
    try testing.expectEqual(@as(u64, 0), st.residentBytes());
    try testing.expectEqual(@as(u64, 0), st.evict());
    try testing.expectEqual(@as(u64, 0), st.maybeEvictIdle(100 * std.time.ns_per_s, DEFAULT_IDLE_TTL_NS));

    // Tight mode rejects 110x110 = 12,100 patches (> 5,336) BEFORE attempting disk load.
    var out: mlx.mlx_array = .{};
    const big_item: abi.MediaItem = .{ .kind = .image, .rows = 3025, .grid = .{ 1, 110, 110 } };
    const v_tight = st.encode(&big_item, true, &out);
    try testing.expectEqual(abi.Verdict.Code.unsupported, v_tight.code);
    try testing.expect(st.tower == null);
    try testing.expectEqual(@as(u64, 0), st.residentBytes());

    // Normal mode rejects 112x112 = 12,544 patches (> 12,100) BEFORE attempting disk load.
    const huge_item: abi.MediaItem = .{ .kind = .image, .rows = 3136, .grid = .{ 1, 112, 112 } };
    const v_norm = st.encode(&huge_item, false, &out);
    try testing.expectEqual(abi.Verdict.Code.unsupported, v_norm.code);
    try testing.expect(st.tower == null);
}

test "pixtral media: prepareHook and placeholderRowsHook round-trip cleanly" {
    var c: config.Config = .{
        .image_token_id = 10,
        .image_break_token_id = 12,
        .image_end_token_id = 13,
    };
    c.vision = .{ .present = true };
    var p: abi.Parsed = .{ .private = &c };

    // 56x28 RGB image -> 2x1 merged tokens -> 4x2 patches -> [10, 10, 13]
    var rgb: [28 * 56 * 3]u8 = @splat(128);
    const in: abi.MediaInput = .{
        .kind = .image,
        .rgb = .of(&rgb),
        .width = 56,
        .height = 28,
        .frames = 1,
    };
    var item: abi.MediaItem = .{};
    defer if (item.free) |f| f(&item);
    try testing.expect(prepareHook(&p, &in, qwen_vision.ENGINE_MAX_PIXELS, &item).isOk());
    try testing.expectEqual(@as(u32, 2), item.rows);
    try testing.expectEqual([3]u32{ 1, 2, 4 }, item.grid);
    try testing.expectEqual(@as(usize, 8 * 588 * 4), item.bytes.len);

    var toks: [16]u32 = undefined;
    const no_tok: abi.TextTokens = .{ .ctx = null, .encode = undefined };
    const n = placeholderRowsHook(&p, &item, &no_tok, &toks, toks.len);
    try testing.expectEqual(@as(u32, 3), n);
    try testing.expectEqualSlices(u32, &.{ 10, 10, 13 }, toks[0..n]);

    // Invalid RGB buffer returns .unsupported (HTTP 400), never .failed (HTTP 500).
    const bad_in: abi.MediaInput = .{ .kind = .image, .rgb = .of(rgb[0..10]), .width = 56, .height = 28, .frames = 1 };
    var bad_item: abi.MediaItem = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, prepareHook(&p, &bad_in, qwen_vision.ENGINE_MAX_PIXELS, &bad_item).code);

    // Tight pixel budget auto-downscales 1920x1080 cleanly into <= 5,336 patches (multiples of 28),
    // while normal budget preserves 1540x868 (6,820 patches).
    const big_rgb = try testing.allocator.alloc(u8, 1920 * 1080 * 3);
    defer testing.allocator.free(big_rgb);
    @memset(big_rgb, 64);
    const in1080: abi.MediaInput = .{ .kind = .image, .rgb = .of(big_rgb), .width = 1920, .height = 1080, .frames = 1 };
    var tight_item: abi.MediaItem = .{};
    defer if (tight_item.free) |f| f(&tight_item);
    try testing.expect(prepareHook(&p, &in1080, preprocess.tightPixelBudget(14), &tight_item).isOk());
    try testing.expectEqual([3]u32{ 1, 54, 98 }, tight_item.grid);
    try testing.expect(@as(u64, tight_item.grid[1]) * tight_item.grid[2] <= MAX_PATCHES_TIGHT);
}

test "pixtral media: State idle TTL eviction and tight-mode immediate eviction with synthetic tower" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const vcfg: VisionConfig = .{
        .present = true,
        .hidden_size = 16,
        .intermediate_size = 32,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .patch_size = 2,
        .image_size = 16,
        .spatial_merge_size = 2,
    };
    const text_dim: u32 = 24;

    var w = @import("../../sdk/weights/resident.zig").Weights.init(a);
    defer w.deinit();
    const mk = struct {
        fn bf16(st_s: mlx.mlx_stream, n: usize, shape: []const c_int, val: f32) !mlx.mlx_array {
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            @memset(buf, val);
            const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var b = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, st_s));
            return b;
        }
    };
    try w.put("vision_encoder.patch_conv.weight", try mk.bf16(s, 16 * 3 * 2 * 2, &.{ 16, 3, 2, 2 }, 0.05));
    try w.put("vision_encoder.ln_pre.weight", try mk.bf16(s, 16, &.{16}, 1.0));
    try w.put("vision_encoder.transformer.layers.0.attention_norm.weight", try mk.bf16(s, 16, &.{16}, 1.0));
    try w.put("vision_encoder.transformer.layers.0.ffn_norm.weight", try mk.bf16(s, 16, &.{16}, 1.0));
    try w.put("vision_encoder.transformer.layers.0.attention.wq.weight", try mk.bf16(s, 16 * 16, &.{ 16, 16 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.attention.wk.weight", try mk.bf16(s, 16 * 16, &.{ 16, 16 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.attention.wv.weight", try mk.bf16(s, 16 * 16, &.{ 16, 16 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.attention.wo.weight", try mk.bf16(s, 16 * 16, &.{ 16, 16 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.feed_forward.w1.weight", try mk.bf16(s, 32 * 16, &.{ 32, 16 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.feed_forward.w2.weight", try mk.bf16(s, 16 * 32, &.{ 16, 32 }, 0.05));
    try w.put("vision_encoder.transformer.layers.0.feed_forward.w3.weight", try mk.bf16(s, 32 * 16, &.{ 32, 16 }, 0.05));
    try w.put("pre_mm_projector_norm.weight", try mk.bf16(s, 16, &.{16}, 1.0));
    try w.put("patch_merger.merging_layer.weight", try mk.bf16(s, 16 * 64, &.{ 16, 64 }, 0.05));
    try w.put("vision_language_adapter.w_in.weight", try mk.bf16(s, text_dim * 16, &.{ text_dim, 16 }, 0.05));
    try w.put("vision_language_adapter.w_out.weight", try mk.bf16(s, text_dim * text_dim, &.{ text_dim, text_dim }, 0.05));

    // 1. Normal mode retains tower until idle TTL expires.
    var st = try State.init(a, "", vcfg, text_dim);
    defer st.deinit();
    st.tower = try vision.Tower.initFromWeights(a, vcfg, text_dim, 1e-5, &w);
    st.resident_bytes = st.tower.?.resident_bytes;
    const expected_bytes = st.residentBytes();
    try testing.expect(expected_bytes > 0);

    var px_data: [4 * 12]f32 = @splat(0.25);
    const px_arr = mlx.mlx_array_new_data(&px_data, &[_]c_int{ 4, 12 }, 2, .float32);
    defer _ = mlx.mlx_array_free(px_arr);
    const item: abi.MediaItem = .{
        .kind = .image,
        .rows = 1,
        .grid = .{ 1, 2, 2 },
        .pixels = .{ .ctx = px_arr.ctx },
    };

    var out_norm: mlx.mlx_array = .{};
    try testing.expect(st.encode(&item, false, &out_norm).isOk());
    defer _ = mlx.mlx_array_free(out_norm);
    try testing.expect(st.tower != null);
    try testing.expectEqual(expected_bytes, st.residentBytes());

    // Not idle long enough -> kept.
    try testing.expectEqual(@as(u64, 0), st.maybeEvictIdle(st.last_used_ns + DEFAULT_IDLE_TTL_NS - 1, DEFAULT_IDLE_TTL_NS));
    try testing.expect(st.tower != null);
    // Reaches idle TTL -> evicted.
    try testing.expectEqual(expected_bytes, st.maybeEvictIdle(st.last_used_ns + DEFAULT_IDLE_TTL_NS, DEFAULT_IDLE_TTL_NS));
    try testing.expect(st.tower == null);
    try testing.expectEqual(@as(u64, 0), st.residentBytes());

    // 2. Tight mode immediately evicts tower before returning.
    st.tower = try vision.Tower.initFromWeights(a, vcfg, text_dim, 1e-5, &w);
    st.resident_bytes = st.tower.?.resident_bytes;
    var out_tight: mlx.mlx_array = .{};
    try testing.expect(st.encode(&item, true, &out_tight).isOk());
    defer _ = mlx.mlx_array_free(out_tight);
    try testing.expect(st.tower == null);
    try testing.expectEqual(@as(u64, 0), st.residentBytes());
}
