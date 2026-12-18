//! Pixtral image preprocessing for Mistral 5 (NemoChonk): aspect-preserving grid sizing with
//! banker's rounding (`roundHalfEven`), float32 `INTER_AREA` downscale/upscale resampling,
//! CLIP normalization, `(C, py, px)` patch packing, and `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`
//! placeholder token expansion. MLX-free (pure CPU).

const std = @import("std");
const config = @import("config.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");

/// OpenAI CLIP / Pixtral RGB normalization statistics (`mistral_common` `DATASET_MEAN` / `DATASET_STD`).
pub const CLIP_MEAN = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
pub const CLIP_STD = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

/// Post-rounding ViT patch caps (`gh * gw`).
/// Normal mode allows up to `1540 x 1540` (`110 x 110 = 12,100` patches, `3,025` merged rows).
/// Tight mode bounds single-image scratch to `1280 x 800` (`92 x 58 = 5,336` patches, `1,334` merged rows).
pub const MAX_PATCHES_NORMAL: u32 = 12_100;
pub const MAX_PATCHES_TIGHT: u32 = 5_336;

pub const VisionConfig = config.VisionConfig;

/// Pixel area budget for tight vision mode (`5,336 * patch_size^2`; `1,045,856` px at patch 14).
pub fn tightPixelBudget(patch_size: u32) u64 {
    const ps: u64 = patch_size;
    return @as(u64, MAX_PATCHES_TIGHT) * ps * ps;
}

/// Read `VisionConfig` from `config.Config`.
pub fn visionConfigOf(c: *const config.Config) VisionConfig {
    return c.vision;
}

/// Planned post-resize pixel canvas, ViT patch grid, and merged token grid for one image.
pub const GridPlan = struct {
    w_tok: u32,
    h_tok: u32,
    new_w: u32,
    new_h: u32,
    gh: u32,
    gw: u32,
    rows: u32,
    patches: u32,
};

/// One preprocessed image: host little-endian `f32` bytes of shape `[gh * gw, 3 * patch * patch]`
/// in row-major patch order with inner `(c, py, px)` layout. Caller owns `bytes`.
pub const Pixels = struct {
    bytes: []u8,
    h: u32,
    w: u32,
    grid_h: u32,
    grid_w: u32,
    rows: u32,
    patches: u32,
};

fn buildPlan(w_tok: u64, h_tok: u64, patch: u64, merge: u64) ?GridPlan {
    if (w_tok == 0 or h_tok == 0) return null;
    const factor = std.math.mul(u64, patch, merge) catch return null;
    const new_w = std.math.mul(u64, w_tok, factor) catch return null;
    const new_h = std.math.mul(u64, h_tok, factor) catch return null;
    const gw = std.math.mul(u64, w_tok, merge) catch return null;
    const gh = std.math.mul(u64, h_tok, merge) catch return null;
    const rows = std.math.mul(u64, w_tok, h_tok) catch return null;
    const patches = std.math.mul(u64, gw, gh) catch return null;
    return .{
        .w_tok = std.math.cast(u32, w_tok) orelse return null,
        .h_tok = std.math.cast(u32, h_tok) orelse return null,
        .new_w = std.math.cast(u32, new_w) orelse return null,
        .new_h = std.math.cast(u32, new_h) orelse return null,
        .gh = std.math.cast(u32, gh) orelse return null,
        .gw = std.math.cast(u32, gw) orelse return null,
        .rows = std.math.cast(u32, rows) orelse return null,
        .patches = std.math.cast(u32, patches) orelse return null,
    };
}

/// Exact port of `mistral_common` `ImageEncoder._image_to_num_tokens`: clamp longest side to
/// `max_image_size` using banker's rounding (`roundHalfEven`), then snap each dimension up to
/// a multiple of `patch * merge`.
pub fn planGrid(src_w: u32, src_h: u32, patch: u32, merge: u32, max_image_size: u32) ?GridPlan {
    if (src_w == 0 or src_h == 0 or patch == 0 or merge == 0 or max_image_size == 0) return null;
    const factor = std.math.mul(u64, patch, merge) catch return null;
    if (max_image_size < factor) return null;

    const fw: f64 = @floatFromInt(src_w);
    const fh: f64 = @floatFromInt(src_h);
    const fmax: f64 = @floatFromInt(max_image_size);
    const ratio = @max(fh / fmax, fw / fmax);

    var w: u64 = src_w;
    var h: u64 = src_h;
    if (ratio > 1.0) {
        w = @max(@as(u64, @intFromFloat(qwen_vision.roundHalfEven(fw / ratio))), 1);
        h = @max(@as(u64, @intFromFloat(qwen_vision.roundHalfEven(fh / ratio))), 1);
    }

    const w_tok = (w - 1) / factor + 1;
    const h_tok = (h - 1) / factor + 1;
    return buildPlan(w_tok, h_tok, patch, merge);
}

/// Like `planGrid`, additionally bounding the post-rounded pixel area `new_w * new_h <= max_pixels`
/// when `max_pixels > 0` while preserving aspect ratio.
pub fn planGridWithBudget(
    src_w: u32,
    src_h: u32,
    patch: u32,
    merge: u32,
    max_image_size: u32,
    max_pixels: u64,
) ?GridPlan {
    const base = planGrid(src_w, src_h, patch, merge, max_image_size) orelse return null;
    if (max_pixels == 0 or @as(u64, base.new_w) * base.new_h <= max_pixels) return base;

    const factor = std.math.mul(u64, patch, merge) catch return null;
    const block_px = std.math.mul(u64, factor, factor) catch return null;
    if (max_pixels < block_px) return null;
    const max_blocks = max_pixels / block_px;

    const fw: f64 = @floatFromInt(src_w);
    const fh: f64 = @floatFromInt(src_h);
    var lo: f64 = 0.0;
    var hi: f64 = 1.0;
    var best_w_tok: u64 = 1;
    var best_h_tok: u64 = 1;
    var found = false;

    for (0..48) |_| {
        const mid = 0.5 * (lo + hi);
        const tw = @max(@as(u64, @intFromFloat(qwen_vision.roundHalfEven(fw * mid))), 1);
        const th = @max(@as(u64, @intFromFloat(qwen_vision.roundHalfEven(fh * mid))), 1);
        const wt = (tw - 1) / factor + 1;
        const ht = (th - 1) / factor + 1;
        if (tw <= max_image_size and th <= max_image_size and wt * ht <= max_blocks) {
            best_w_tok = wt;
            best_h_tok = ht;
            found = true;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (!found) {
        best_w_tok = 1;
        best_h_tok = 1;
    }
    return buildPlan(best_w_tok, best_h_tok, patch, merge);
}

const AreaSpan = struct {
    start: usize,
    offset: usize,
    len: usize,
};

const AreaAxis = struct {
    spans: []AreaSpan,
    weights: []f32,

    fn init(alloc: std.mem.Allocator, src_len: usize, dst_len: usize) !AreaAxis {
        const scale = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
        const spans = try alloc.alloc(AreaSpan, dst_len);
        errdefer alloc.free(spans);
        var weights: std.ArrayList(f32) = .empty;
        errdefer weights.deinit(alloc);

        const src_f: f64 = @floatFromInt(src_len);
        for (0..dst_len) |d| {
            const f0 = @as(f64, @floatFromInt(d)) * scale;
            const f1 = @min(f0 + scale, src_f);
            const s0: usize = @min(@as(usize, @intFromFloat(@floor(f0))), src_len - 1);
            const s1_excl: usize = @max(s0 + 1, @min(@as(usize, @intFromFloat(@ceil(f1))), src_len));
            const off = weights.items.len;
            var sum: f64 = 0.0;
            for (s0..s1_excl) |s| {
                const lo = @max(@as(f64, @floatFromInt(s)), f0);
                const hi = @min(@as(f64, @floatFromInt(s + 1)), f1);
                const ov = @max(hi - lo, 0.0);
                sum += ov;
                try weights.append(alloc, @floatCast(ov));
            }
            const inv_sum: f32 = if (sum > 0.0) @floatCast(1.0 / sum) else 1.0;
            for (weights.items[off..]) |*w| w.* *= inv_sum;
            spans[d] = .{ .start = s0, .offset = off, .len = s1_excl - s0 };
        }
        return .{ .spans = spans, .weights = try weights.toOwnedSlice(alloc) };
    }

    fn deinit(self: *AreaAxis, alloc: std.mem.Allocator) void {
        alloc.free(self.weights);
        alloc.free(self.spans);
    }
};

const ZoomTap = struct {
    s0: usize,
    s1: usize,
    w0: f32,
    w1: f32,
};

fn buildZoomAxis(alloc: std.mem.Allocator, src_len: usize, dst_len: usize) ![]ZoomTap {
    const taps = try alloc.alloc(ZoomTap, dst_len);
    const scale = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
    const inv_scale = @as(f64, @floatFromInt(dst_len)) / @as(f64, @floatFromInt(src_len));
    const last_i: isize = @intCast(src_len - 1);
    for (0..dst_len) |d| {
        var sx_i: isize = @intFromFloat(@floor(@as(f64, @floatFromInt(d)) * scale));
        var fx: f64 = @as(f64, @floatFromInt(d + 1)) - @as(f64, @floatFromInt(sx_i + 1)) * inv_scale;
        fx = if (fx <= 0.0) 0.0 else fx - @floor(fx);
        if (sx_i < 0) {
            sx_i = 0;
            fx = 0.0;
        }
        if (sx_i >= last_i) {
            sx_i = last_i;
            fx = 0.0;
        }
        const s0: usize = @intCast(sx_i);
        const s1: usize = if (s0 + 1 < src_len) s0 + 1 else s0;
        taps[d] = .{
            .s0 = s0,
            .s1 = s1,
            .w0 = @floatCast(1.0 - fx),
            .w1 = @floatCast(fx),
        };
    }
    return taps;
}

/// Exact float32 `cv2.resize(..., interpolation=cv2.INTER_AREA)` over packed RGB8 `[src_h, src_w, 3]`:
/// promotes u8 to f32 in `[0, 255]` before resampling, uses separable box-area averaging when both
/// axes downscale (`dst_w <= src_w and dst_h <= src_h`), and OpenCV's corner-aligned bilinear zoom
/// branch when either axis upscales. Returns caller-owned `[dst_h * dst_w * 3]` f32.
pub fn resizeAreaF32(
    alloc: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    dst_h: u32,
    dst_w: u32,
) ![]f32 {
    if (src_h == 0 or src_w == 0 or dst_h == 0 or dst_w == 0) return error.InvalidImageDimensions;
    const sh: usize = src_h;
    const sw: usize = src_w;
    const dh: usize = dst_h;
    const dw: usize = dst_w;
    if (rgb.len != sh * sw * 3) return error.InvalidImageBuffer;

    const out = try alloc.alloc(f32, dh * dw * 3);
    errdefer alloc.free(out);

    if (dh == sh and dw == sw) {
        for (rgb, out) |v, *o| o.* = @floatFromInt(v);
        return out;
    }

    const tmp = try alloc.alloc(f32, sh * dw * 3);
    defer alloc.free(tmp);

    if (dw <= sw and dh <= sh) {
        var ax = try AreaAxis.init(alloc, sw, dw);
        defer ax.deinit(alloc);
        var ay = try AreaAxis.init(alloc, sh, dh);
        defer ay.deinit(alloc);

        for (0..sh) |y| {
            const src_row = rgb[y * sw * 3 ..][0 .. sw * 3];
            const dst_row = tmp[y * dw * 3 ..][0 .. dw * 3];
            for (0..dw) |dx| {
                const sp = ax.spans[dx];
                const ws = ax.weights[sp.offset .. sp.offset + sp.len];
                var acc = [3]f32{ 0, 0, 0 };
                for (0..sp.len) |k| {
                    const w = ws[k];
                    const base = (sp.start + k) * 3;
                    acc[0] += @as(f32, @floatFromInt(src_row[base + 0])) * w;
                    acc[1] += @as(f32, @floatFromInt(src_row[base + 1])) * w;
                    acc[2] += @as(f32, @floatFromInt(src_row[base + 2])) * w;
                }
                dst_row[dx * 3 + 0] = acc[0];
                dst_row[dx * 3 + 1] = acc[1];
                dst_row[dx * 3 + 2] = acc[2];
            }
        }

        for (0..dh) |dy| {
            const sp = ay.spans[dy];
            const ws = ay.weights[sp.offset .. sp.offset + sp.len];
            const out_row = out[dy * dw * 3 ..][0 .. dw * 3];
            @memset(out_row, 0);
            for (0..sp.len) |k| {
                const w = ws[k];
                const tmp_row = tmp[(sp.start + k) * dw * 3 ..][0 .. dw * 3];
                for (0 .. dw * 3) |i| out_row[i] += tmp_row[i] * w;
            }
        }
        return out;
    }

    const tx = try buildZoomAxis(alloc, sw, dw);
    defer alloc.free(tx);
    const ty = try buildZoomAxis(alloc, sh, dh);
    defer alloc.free(ty);

    for (0..sh) |y| {
        const src_row = rgb[y * sw * 3 ..][0 .. sw * 3];
        const dst_row = tmp[y * dw * 3 ..][0 .. dw * 3];
        for (0..dw) |dx| {
            const t = tx[dx];
            const b0 = t.s0 * 3;
            const b1 = t.s1 * 3;
            inline for (0..3) |c| {
                dst_row[dx * 3 + c] =
                    @as(f32, @floatFromInt(src_row[b0 + c])) * t.w0 +
                    @as(f32, @floatFromInt(src_row[b1 + c])) * t.w1;
            }
        }
    }

    for (0..dh) |dy| {
        const t = ty[dy];
        const row0 = tmp[t.s0 * dw * 3 ..][0 .. dw * 3];
        const row1 = tmp[t.s1 * dw * 3 ..][0 .. dw * 3];
        const out_row = out[dy * dw * 3 ..][0 .. dw * 3];
        for (0 .. dw * 3) |i| {
            out_row[i] = row0[i] * t.w0 + row1[i] * t.w1;
        }
    }
    return out;
}

/// Resize, CLIP-normalize, and pack `rgb` (HWC u8, already alpha-composited onto white)
/// into row-major `[gh * gw, 3 * patch * patch]` f32 patch bytes in `(c, py, px)` order.
/// Pass `max_pixels = 0` to use `vcfg.image_size` directly (exact `mistral_common` sizing).
pub fn preprocess(
    alloc: std.mem.Allocator,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    vcfg: VisionConfig,
    max_pixels: u64,
) !Pixels {
    const plan = planGridWithBudget(
        src_w,
        src_h,
        vcfg.patch_size,
        vcfg.spatial_merge_size,
        vcfg.image_size,
        max_pixels,
    ) orelse return error.InvalidImageDimensions;

    const resized = try resizeAreaF32(alloc, rgb, src_h, src_w, plan.new_h, plan.new_w);
    defer alloc.free(resized);

    const p: usize = vcfg.patch_size;
    const feat: usize = 3 * p * p;
    const n_patches: usize = plan.patches;
    const bytes = try alloc.alloc(u8, n_patches * feat * @sizeOf(f32));
    errdefer alloc.free(bytes);

    const out = @as([*]f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. n_patches * feat];
    const new_w: usize = plan.new_w;
    const inv_255: f32 = 1.0 / 255.0;

    for (0..plan.gh) |r| {
        for (0..plan.gw) |col| {
            const dst = out[(r * plan.gw + col) * feat ..][0..feat];
            for (0..3) |c| {
                const mean = CLIP_MEAN[c];
                const inv_std = 1.0 / CLIP_STD[c];
                for (0..p) |py| {
                    const y = r * p + py;
                    const row_base = (y * new_w + col * p) * 3 + c;
                    const dst_base = (c * p + py) * p;
                    for (0..p) |px| {
                        const v = resized[row_base + px * 3];
                        dst[dst_base + px] = (v * inv_255 - mean) * inv_std;
                    }
                }
            }
        }
    }

    return .{
        .bytes = bytes,
        .h = plan.new_h,
        .w = plan.new_w,
        .grid_h = plan.gh,
        .grid_w = plan.gw,
        .rows = plan.rows,
        .patches = plan.patches,
    };
}

/// Emit `([IMG] * w_tok + [IMG_BREAK]) * (h_tok - 1) + [IMG] * w_tok + [IMG_END]` into `out`.
/// Returns total tokens written, or 0 on invalid grid or insufficient `cap`.
pub fn writePlaceholderRows(
    vcfg: VisionConfig,
    gh: u32,
    gw: u32,
    expected_rows: u32,
    out: [*]u32,
    cap: u32,
) u32 {
    const merge = vcfg.spatial_merge_size;
    if (merge == 0 or gh == 0 or gw == 0 or gh % merge != 0 or gw % merge != 0) return 0;
    if (vcfg.image_token_id == 0) return 0;

    const h_tok = gh / merge;
    const w_tok = gw / merge;
    if (expected_rows != 0 and h_tok * w_tok != expected_rows) return 0;

    const total = @as(u64, h_tok) * (@as(u64, w_tok) + 1);
    if (total > cap) return 0;

    var pos: usize = 0;
    for (0..h_tok) |r| {
        @memset(out[pos .. pos + w_tok], vcfg.image_token_id);
        pos += w_tok;
        out[pos] = if (r + 1 < h_tok) vcfg.image_break_token_id else vcfg.image_end_token_id;
        pos += 1;
    }
    return @intCast(pos);
}

// ── tests ──

const testing = std.testing;

test "pixtral preprocess: planGrid matches mistral_common across reference dimensions" {
    // 1920x1080 -> clamped 1540x866 -> 55x31 tokens -> 1540x868 -> 6,820 patches
    const p1080 = planGrid(1920, 1080, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 55), p1080.w_tok);
    try testing.expectEqual(@as(u32, 31), p1080.h_tok);
    try testing.expectEqual(@as(u32, 1540), p1080.new_w);
    try testing.expectEqual(@as(u32, 868), p1080.new_h);
    try testing.expectEqual(@as(u32, 62), p1080.gh);
    try testing.expectEqual(@as(u32, 110), p1080.gw);
    try testing.expectEqual(@as(u32, 1705), p1080.rows);
    try testing.expectEqual(@as(u32, 6820), p1080.patches);

    // 1540x1540 -> 55x55 tokens -> 12,100 patches (normal cap)
    const pmax = planGrid(1540, 1540, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 55), pmax.w_tok);
    try testing.expectEqual(@as(u32, 55), pmax.h_tok);
    try testing.expectEqual(@as(u32, MAX_PATCHES_NORMAL), pmax.patches);
    try testing.expectEqual(@as(u32, 3025), pmax.rows);

    // 1280x800 -> 46x29 tokens -> 92x58 = 5,336 patches (tight cap)
    const ptight = planGrid(1280, 800, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 46), ptight.w_tok);
    try testing.expectEqual(@as(u32, 29), ptight.h_tok);
    try testing.expectEqual(@as(u32, MAX_PATCHES_TIGHT), ptight.patches);

    // 1024x768 -> 37x28 tokens -> 1036x784 -> 74x56 = 4,144 patches
    const pxga = planGrid(1024, 768, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 37), pxga.w_tok);
    try testing.expectEqual(@as(u32, 28), pxga.h_tok);
    try testing.expectEqual(@as(u32, 1036), pxga.new_w);
    try testing.expectEqual(@as(u32, 784), pxga.new_h);
    try testing.expectEqual(@as(u32, 4144), pxga.patches);

    // 560x392 -> exact 28 multiples: 20x14 tokens -> 40x28 = 1,120 patches
    const pexact = planGrid(560, 392, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 560), pexact.new_w);
    try testing.expectEqual(@as(u32, 392), pexact.new_h);
    try testing.expectEqual(@as(u32, 20), pexact.w_tok);
    try testing.expectEqual(@as(u32, 14), pexact.h_tok);
    try testing.expectEqual(@as(u32, 1120), pexact.patches);

    // 500x300 -> 18x11 tokens -> 504x308 (slight upscale)
    const psmall = planGrid(500, 300, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 18), psmall.w_tok);
    try testing.expectEqual(@as(u32, 11), psmall.h_tok);
    try testing.expectEqual(@as(u32, 504), psmall.new_w);
    try testing.expectEqual(@as(u32, 308), psmall.new_h);

    // Extreme aspect ratio 4000x1 -> short side clamps to 1 -> 55x1 tokens
    const pthin = planGrid(4000, 1, 14, 2, 1540).?;
    try testing.expectEqual(@as(u32, 55), pthin.w_tok);
    try testing.expectEqual(@as(u32, 1), pthin.h_tok);

    // Budget cap reduces 1540x1540, 1920x1080, and 2880x1800 to fit tight pixel budget (<= 5,336 patches, multiples of 28)
    const tight_px = tightPixelBudget(14);
    try testing.expectEqual(@as(u64, 1_045_856), tight_px);

    const pcapped = planGridWithBudget(1540, 1540, 14, 2, 1540, tight_px).?;
    try testing.expect(@as(u64, pcapped.new_w) * pcapped.new_h <= tight_px);
    try testing.expect(pcapped.patches <= MAX_PATCHES_TIGHT);
    try testing.expectEqual(@as(u32, 0), pcapped.new_w % 28);
    try testing.expectEqual(@as(u32, 0), pcapped.new_h % 28);

    // 1920x1080 in tight mode auto-downscales cleanly to 1372x756 (5,292 patches, multiples of 28),
    // while normal mode (budget 0) still plans 1540x868 (6,820 patches).
    const p1080_tight = planGridWithBudget(1920, 1080, 14, 2, 1540, tight_px).?;
    try testing.expectEqual(@as(u32, 1372), p1080_tight.new_w);
    try testing.expectEqual(@as(u32, 756), p1080_tight.new_h);
    try testing.expectEqual(@as(u32, 5_292), p1080_tight.patches);
    try testing.expect(p1080_tight.patches <= MAX_PATCHES_TIGHT);
    try testing.expectEqual(@as(u32, 0), p1080_tight.new_w % 28);
    try testing.expectEqual(@as(u32, 0), p1080_tight.new_h % 28);

    // 2880x1800 Retina screenshot in tight mode auto-downscales cleanly to 1288x812 (5,336 patches, multiples of 28).
    const pretina_tight = planGridWithBudget(2880, 1800, 14, 2, 1540, tight_px).?;
    try testing.expectEqual(@as(u32, 1288), pretina_tight.new_w);
    try testing.expectEqual(@as(u32, 812), pretina_tight.new_h);
    try testing.expect(pretina_tight.patches <= MAX_PATCHES_TIGHT);
    try testing.expectEqual(@as(u32, 0), pretina_tight.new_w % 28);
    try testing.expectEqual(@as(u32, 0), pretina_tight.new_h % 28);

    // Normal mode still preserves exact mistral_common 1920x1080 -> 1540x868 (6,820 patches).
    const p1080_normal = planGridWithBudget(1920, 1080, 14, 2, 1540, 0).?;
    try testing.expectEqual(@as(u32, 1540), p1080_normal.new_w);
    try testing.expectEqual(@as(u32, 868), p1080_normal.new_h);
    try testing.expectEqual(@as(u32, 6_820), p1080_normal.patches);
}

test "pixtral preprocess: resizeAreaF32 exact identity, 2x area average, and upscale preservation" {
    const a = testing.allocator;

    // 4x4 -> 2x2 exact 2x2 block average
    var img4: [4 * 4 * 3]u8 = undefined;
    for (0..4) |y| for (0..4) |x| {
        const val: u8 = @intCast((y / 2) * 100 + (x / 2) * 40 + (y % 2) * 10 + (x % 2) * 4);
        const i = (y * 4 + x) * 3;
        img4[i + 0] = val;
        img4[i + 1] = val + 1;
        img4[i + 2] = val + 2;
    };
    const down = try resizeAreaF32(a, &img4, 4, 4, 2, 2);
    defer a.free(down);
    // Top-left 2x2 values: 0, 4, 10, 14 -> mean = 7.0
    try testing.expectApproxEqAbs(@as(f32, 7.0), down[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 8.0), down[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 9.0), down[2], 1e-5);
    // Bottom-right 2x2 values: 140, 144, 150, 154 -> mean = 147.0
    try testing.expectApproxEqAbs(@as(f32, 147.0), down[3 * 3 + 0], 1e-5);

    // Constant image stays exact under upscale (5x3 -> 7x5)
    var solid: [3 * 5 * 3]u8 = undefined;
    for (0..15) |i| {
        solid[i * 3 + 0] = 73;
        solid[i * 3 + 1] = 142;
        solid[i * 3 + 2] = 219;
    }
    const up = try resizeAreaF32(a, &solid, 3, 5, 5, 7);
    defer a.free(up);
    for (0..35) |i| {
        try testing.expectApproxEqAbs(@as(f32, 73.0), up[i * 3 + 0], 1e-4);
        try testing.expectApproxEqAbs(@as(f32, 142.0), up[i * 3 + 1], 1e-4);
        try testing.expectApproxEqAbs(@as(f32, 219.0), up[i * 3 + 2], 1e-4);
    }
}

test "pixtral preprocess: placeholder rows emit IMG, IMG_BREAK, and trailing IMG_END" {
    const vcfg: VisionConfig = .{};
    var buf: [32]u32 = undefined;
    // gh=4, gw=6 -> h_tok=2, w_tok=3 -> [10,10,10,12, 10,10,10,13]
    const n = writePlaceholderRows(vcfg, 4, 6, 6, &buf, buf.len);
    try testing.expectEqual(@as(u32, 8), n);
    try testing.expectEqualSlices(u32, &.{ 10, 10, 10, 12, 10, 10, 10, 13 }, buf[0..n]);

    // 1x1 token grid -> [10, 13]
    const n1 = writePlaceholderRows(vcfg, 2, 2, 1, &buf, buf.len);
    try testing.expectEqual(@as(u32, 2), n1);
    try testing.expectEqualSlices(u32, &.{ 10, 13 }, buf[0..n1]);

    // Insufficient cap returns 0
    try testing.expectEqual(@as(u32, 0), writePlaceholderRows(vcfg, 4, 6, 6, &buf, 7));
}

test "pixtral preprocess: patch packing uses row-major patches with (C, py, px) layout and CLIP norm" {
    const a = testing.allocator;
    const vcfg: VisionConfig = .{ .patch_size = 2, .spatial_merge_size = 2, .image_size = 16 };
    // 4x4 RGB image -> exact 1x1 merged token -> 2x2 patches, each 3*2*2 = 12 floats
    var rgb: [4 * 4 * 3]u8 = @splat(0);
    // Set pixel (y=1, x=3) which is patch (r=0, col=1), (py=1, px=1) to (255, 128, 0)
    const idx = (1 * 4 + 3) * 3;
    rgb[idx + 0] = 255;
    rgb[idx + 1] = 128;
    rgb[idx + 2] = 0;

    const px = try preprocess(a, &rgb, 4, 4, vcfg, 0);
    defer a.free(px.bytes);
    try testing.expectEqual(@as(u32, 2), px.grid_h);
    try testing.expectEqual(@as(u32, 2), px.grid_w);
    try testing.expectEqual(@as(u32, 1), px.rows);
    try testing.expectEqual(@as(u32, 4), px.patches);

    const vals = @as([*]const f32, @ptrCast(@alignCast(px.bytes.ptr)))[0 .. 4 * 12];
    const patch1 = vals[12..24];
    // (c=0, py=1, px=1) -> index (0*2 + 1)*2 + 1 = 3
    try testing.expectApproxEqAbs((1.0 - CLIP_MEAN[0]) / CLIP_STD[0], patch1[3], 1e-5);
    // (c=1, py=1, px=1) -> index (1*2 + 1)*2 + 1 = 7
    try testing.expectApproxEqAbs((128.0 / 255.0 - CLIP_MEAN[1]) / CLIP_STD[1], patch1[7], 1e-5);
    // (c=2, py=1, px=1) -> index (2*2 + 1)*2 + 1 = 11
    try testing.expectApproxEqAbs((0.0 - CLIP_MEAN[2]) / CLIP_STD[2], patch1[11], 1e-5);
}
