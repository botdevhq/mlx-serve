//! Mistral 5 Pixtral BF16 vision tower (`vision_encoder.*`, `pre_mm_projector_norm.*`,
//! `patch_merger.*`, `vision_language_adapter.*`):
//!
//!   patch_conv (14x14) -> ln_pre (RMSNorm 1e-5) -> 30 transformer blocks
//!   (native Mistral 2D-RoPE in adjacent complex (2k, 2k+1) pairs, bidirectional
//!   memory-efficient SDPA with mask_mode="", SwiGLU FFN) -> pre_mm_projector_norm
//!   -> 2x2 channel-major F.unfold patch_merger -> vision_language_adapter (GELU tanh).
//!
//! Loads strictly the 276 validated BF16 vision keys via `sdk/weights/load.zig` with a
//! `.vision = true` allowlist so non-vision shards are never opened.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const weights_load = @import("../../sdk/weights/load.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const preprocess = @import("preprocess.zig");

pub const VisionConfig = preprocess.VisionConfig;
pub const VisionParams = VisionConfig;

/// Read `VisionConfig` parameters from `config.Config`.
pub fn paramsFromConfig(c: *const config.Config) VisionConfig {
    return preprocess.visionConfigOf(c);
}

const LAYER_PREFIX = "vision_encoder.transformer.layers.";
const LAYER_LEAVES = [_][]const u8{
    "attention_norm.weight",
    "ffn_norm.weight",
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
};

/// Exact allowlist for Mistral 5 Pixtral vision weights (276 keys for the 30-layer tower).
/// Prevents lazy loading from opening trunk shards or admitting stray keys.
pub fn isVisionWeightKey(vcfg: VisionConfig, key: []const u8) bool {
    if (std.mem.eql(u8, key, "vision_encoder.patch_conv.weight")) return true;
    if (std.mem.eql(u8, key, "vision_encoder.ln_pre.weight")) return true;
    if (vcfg.add_pre_mm_projector_layer_norm and std.mem.eql(u8, key, "pre_mm_projector_norm.weight")) return true;
    if (vcfg.spatial_merge_size > 1 and std.mem.eql(u8, key, "patch_merger.merging_layer.weight")) return true;
    if (std.mem.eql(u8, key, "vision_language_adapter.w_in.weight")) return true;
    if (std.mem.eql(u8, key, "vision_language_adapter.w_out.weight")) return true;
    if (vcfg.adapter_bias) {
        if (std.mem.eql(u8, key, "vision_language_adapter.w_in.bias")) return true;
        if (std.mem.eql(u8, key, "vision_language_adapter.w_out.bias")) return true;
    }
    if (!std.mem.startsWith(u8, key, LAYER_PREFIX)) return false;
    const rest = key[LAYER_PREFIX.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx_str = rest[0..dot];
    if (idx_str.len == 0 or (idx_str.len > 1 and idx_str[0] == '0')) return false;
    const idx = std.fmt.parseInt(u32, idx_str, 10) catch return false;
    if (idx >= vcfg.num_hidden_layers) return false;
    const leaf = rest[dot + 1 ..];
    for (LAYER_LEAVES) |allowed| {
        if (std.mem.eql(u8, leaf, allowed)) return true;
    }
    return false;
}

fn keepVisionKey(ctx: *const anyopaque, key: []const u8) bool {
    const vcfg: *const VisionConfig = @ptrCast(@alignCast(ctx));
    return isVisionWeightKey(vcfg.*, key);
}

fn freeIfSet(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

fn retain(src: mlx.mlx_array) mlx.mlx_array {
    var dst = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&dst, src);
    return dst;
}

fn arrayBytes(a: mlx.mlx_array) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

fn optArr(a: mlx.mlx_array) ?mlx.mlx_array {
    return if (a.ctx != null) a else null;
}

const Block = struct {
    attn_norm: mlx.mlx_array = .{},
    ffn_norm: mlx.mlx_array = .{},
    wq: mlx.mlx_array = .{},
    wk: mlx.mlx_array = .{},
    wv: mlx.mlx_array = .{},
    wo: mlx.mlx_array = .{},
    w1: mlx.mlx_array = .{},
    w2: mlx.mlx_array = .{},
    w3: mlx.mlx_array = .{},

    fn deinit(self: *Block) void {
        for ([_]mlx.mlx_array{
            self.attn_norm, self.ffn_norm,
            self.wq,        self.wk,
            self.wv,        self.wo,
            self.w1,        self.w2,
            self.w3,
        }) |a| freeIfSet(a);
        self.* = .{};
    }
};

const RopeTables = struct {
    cos: mlx.mlx_array,
    sin: mlx.mlx_array,

    fn deinit(self: *RopeTables) void {
        freeIfSet(self.cos);
        freeIfSet(self.sin);
        self.* = .{ .cos = .{}, .sin = .{} };
    }
};

pub const Tower = struct {
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    hidden: u32,
    intermediate: u32,
    heads: u32,
    head_dim: u32,
    patch_size: u32,
    merge: u32,
    out_hidden: u32,
    rope_theta: f32,
    rms_norm_eps: f32,
    gelu_tanh: bool,
    resident_bytes: u64,

    /// Flattened `[hidden, 3 * patch_size * patch_size]` BF16 weight (no bias).
    patch_w: mlx.mlx_array = .{},
    ln_pre: mlx.mlx_array = .{},
    blocks: []Block = &.{},
    pre_mm_projector_norm: mlx.mlx_array = .{},
    patch_merger_w: mlx.mlx_array = .{},
    w_in: mlx.mlx_array = .{},
    b_in: mlx.mlx_array = .{},
    w_out: mlx.mlx_array = .{},
    b_out: mlx.mlx_array = .{},

    /// Load ONLY the validated BF16 vision tensors from `model_dir` via `sdk/weights/load.zig`
    /// with `.vision = true` and exact key allowlist.
    pub fn loadFromDir(
        alloc: std.mem.Allocator,
        model_dir: []const u8,
        vcfg: VisionConfig,
        text_hidden_size: u32,
    ) !Tower {
        const io = std.Io.Threaded.global_single_threaded.io();
        var w = try weights_load.loadWeightsOpt(io, alloc, model_dir, .{
            .vision = true,
            .keep_key = .{ .ctx = &vcfg, .keep = &keepVisionKey },
        });
        defer w.deinit();
        return initFromWeights(alloc, vcfg, text_hidden_size, 1e-5, &w);
    }

    /// Construct and materialize a BF16 Pixtral `Tower` from an in-memory `Weights` map.
    /// Retains owned handles to every validated tensor so the caller may immediately free `weights`.
    pub fn initFromWeights(
        alloc: std.mem.Allocator,
        vcfg: VisionConfig,
        text_hidden_size: u32,
        text_rms_norm_eps: f32,
        weights: *const Weights,
    ) !Tower {
        if (vcfg.hidden_size == 0 or vcfg.intermediate_size == 0 or vcfg.num_hidden_layers == 0 or
            vcfg.num_attention_heads == 0 or vcfg.patch_size == 0 or vcfg.spatial_merge_size == 0 or
            text_hidden_size == 0 or !(vcfg.rope_theta > 0.0) or !(text_rms_norm_eps > 0.0))
        {
            return error.InvalidVisionConfig;
        }
        if (vcfg.hidden_size % vcfg.num_attention_heads != 0) return error.InvalidVisionConfig;
        const head_dim = vcfg.hidden_size / vcfg.num_attention_heads;
        if (head_dim < 4 or head_dim % 4 != 0) return error.InvalidVisionConfig;

        const s = mlx.gpuStream();
        const hid: c_int = @intCast(vcfg.hidden_size);
        const inter: c_int = @intCast(vcfg.intermediate_size);
        const ps: c_int = @intCast(vcfg.patch_size);
        const merge: c_int = @intCast(vcfg.spatial_merge_size);
        const out_hid: c_int = @intCast(text_hidden_size);
        const patch_feat: c_int = 3 * ps * ps;

        var self = Tower{
            .alloc = alloc,
            .s = s,
            .hidden = vcfg.hidden_size,
            .intermediate = vcfg.intermediate_size,
            .heads = vcfg.num_attention_heads,
            .head_dim = head_dim,
            .patch_size = vcfg.patch_size,
            .merge = vcfg.spatial_merge_size,
            .out_hidden = text_hidden_size,
            .rope_theta = vcfg.rope_theta,
            .rms_norm_eps = text_rms_norm_eps,
            .gelu_tanh = vcfg.projector_gelu_tanh_approximate,
            .resident_bytes = 0,
        };
        errdefer self.deinit();

        const patch_raw = try requireBf16(weights, "vision_encoder.patch_conv.weight");
        const psh = mlx.getShape(patch_raw);
        if (psh.len == 4 and psh[0] == hid and psh[1] == 3 and psh[2] == ps and psh[3] == ps) {
            var flat = mlx.mlx_array_new();
            errdefer freeIfSet(flat);
            try mlx.check(mlx.mlx_reshape(&flat, patch_raw, &[_]c_int{ hid, patch_feat }, 2, s));
            self.patch_w = flat;
        } else if (psh.len == 2 and psh[0] == hid and psh[1] == patch_feat) {
            self.patch_w = retain(patch_raw);
        } else {
            return error.InvalidVisionWeights;
        }

        self.ln_pre = try requireShape1d(weights, "vision_encoder.ln_pre.weight", hid);

        const blocks = try alloc.alloc(Block, vcfg.num_hidden_layers);
        for (blocks) |*b| b.* = .{};
        self.blocks = blocks;

        var key_buf: [128]u8 = undefined;
        for (self.blocks, 0..) |*b, i| {
            b.attn_norm = try requireShape1dFmt(weights, &key_buf, "{s}{d}.attention_norm.weight", .{ LAYER_PREFIX, i }, hid);
            b.ffn_norm = try requireShape1dFmt(weights, &key_buf, "{s}{d}.ffn_norm.weight", .{ LAYER_PREFIX, i }, hid);
            b.wq = try requireShape2dFmt(weights, &key_buf, "{s}{d}.attention.wq.weight", .{ LAYER_PREFIX, i }, hid, hid);
            b.wk = try requireShape2dFmt(weights, &key_buf, "{s}{d}.attention.wk.weight", .{ LAYER_PREFIX, i }, hid, hid);
            b.wv = try requireShape2dFmt(weights, &key_buf, "{s}{d}.attention.wv.weight", .{ LAYER_PREFIX, i }, hid, hid);
            b.wo = try requireShape2dFmt(weights, &key_buf, "{s}{d}.attention.wo.weight", .{ LAYER_PREFIX, i }, hid, hid);
            b.w1 = try requireShape2dFmt(weights, &key_buf, "{s}{d}.feed_forward.w1.weight", .{ LAYER_PREFIX, i }, inter, hid);
            b.w2 = try requireShape2dFmt(weights, &key_buf, "{s}{d}.feed_forward.w2.weight", .{ LAYER_PREFIX, i }, hid, inter);
            b.w3 = try requireShape2dFmt(weights, &key_buf, "{s}{d}.feed_forward.w3.weight", .{ LAYER_PREFIX, i }, inter, hid);
        }

        if (vcfg.add_pre_mm_projector_layer_norm) {
            self.pre_mm_projector_norm = try requireShape1d(weights, "pre_mm_projector_norm.weight", hid);
        }
        if (vcfg.spatial_merge_size > 1) {
            self.patch_merger_w = try requireShape2d(weights, "patch_merger.merging_layer.weight", hid, hid * merge * merge);
        }
        self.w_in = try requireShape2d(weights, "vision_language_adapter.w_in.weight", out_hid, hid);
        self.w_out = try requireShape2d(weights, "vision_language_adapter.w_out.weight", out_hid, out_hid);
        if (vcfg.adapter_bias) {
            self.b_in = try requireShape1d(weights, "vision_language_adapter.w_in.bias", out_hid);
            self.b_out = try requireShape1d(weights, "vision_language_adapter.w_out.bias", out_hid);
        }

        try self.evalAndMeasureWeights();
        log.info("Vision encoder: Mistral 5 Pixtral BF16 (layers={d}, hidden={d}, heads={d}, patch={d}, merge={d}, out={d}, resident={d} MiB)\n", .{
            vcfg.num_hidden_layers,
            vcfg.hidden_size,
            vcfg.num_attention_heads,
            vcfg.patch_size,
            vcfg.spatial_merge_size,
            text_hidden_size,
            self.resident_bytes / (1024 * 1024),
        });
        return self;
    }

    fn evalAndMeasureWeights(self: *Tower) !void {
        var list: std.ArrayList(mlx.mlx_array) = .empty;
        defer list.deinit(self.alloc);

        const top = [_]mlx.mlx_array{
            self.patch_w,
            self.ln_pre,
            self.pre_mm_projector_norm,
            self.patch_merger_w,
            self.w_in,
            self.b_in,
            self.w_out,
            self.b_out,
        };
        for (top) |a| if (a.ctx != null) try list.append(self.alloc, a);
        for (self.blocks) |b| {
            try list.appendSlice(self.alloc, &.{
                b.attn_norm, b.ffn_norm,
                b.wq,        b.wk,
                b.wv,        b.wo,
                b.w1,        b.w2,
                b.w3,
            });
        }

        const vec = mlx.mlx_vector_array_new_data(list.items.ptr, list.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));

        var total: u64 = 0;
        for (list.items) |a| total += arrayBytes(a);
        self.resident_bytes = total;
    }

    pub fn deinit(self: *Tower) void {
        for (self.blocks) |*b| b.deinit();
        if (self.blocks.len > 0) self.alloc.free(self.blocks);
        self.blocks = &.{};
        for ([_]mlx.mlx_array{
            self.patch_w,
            self.ln_pre,
            self.pre_mm_projector_norm,
            self.patch_merger_w,
            self.w_in,
            self.b_in,
            self.w_out,
            self.b_out,
        }) |a| freeIfSet(a);
        self.patch_w = .{};
        self.ln_pre = .{};
        self.pre_mm_projector_norm = .{};
        self.patch_merger_w = .{};
        self.w_in = .{};
        self.b_in = .{};
        self.w_out = .{};
        self.b_out = .{};
        self.resident_bytes = 0;
    }

    /// Run full Pixtral ViT + pre-projector RMSNorm + 2x2 channel-major patch merger +
    /// vision-language adapter on packed `[gh * gw, 3 * patch * patch]` patches.
    /// Evaluates every layer when `gh * gw > 2048` or `tight_mode` to bound activation memory.
    /// Returns evaluated `[1, (gh / merge) * (gw / merge), out_hidden]` BF16 array (caller owns).
    pub fn forward(
        self: *const Tower,
        patches: mlx.mlx_array,
        gh: u32,
        gw: u32,
        tight_mode: bool,
    ) !mlx.mlx_array {
        if (gh == 0 or gw == 0 or gh % self.merge != 0 or gw % self.merge != 0) {
            return error.InvalidPatchGrid;
        }
        const n_u64 = @as(u64, gh) * gw;
        const feat_u64 = 3 * @as(u64, self.patch_size) * self.patch_size;
        const psh = mlx.getShape(patches);
        if (psh.len != 2 or psh[0] != @as(c_int, @intCast(n_u64)) or psh[1] != @as(c_int, @intCast(feat_u64))) {
            return error.InvalidPatchShape;
        }

        const n: c_int = @intCast(n_u64);
        var rope = try buildRope2dComplex(self.alloc, gh, gw, self.head_dim, self.rope_theta);
        defer rope.deinit();

        var x = blk: {
            var sc = Scope.init(self.alloc, self.s);
            defer sc.deinit();
            const p_bf16 = try sc.astype(patches, .bfloat16);
            const emb = try sc.lin(p_bf16, self.patch_w, null);
            const normed = try sc.rms(emb, self.ln_pre, 1e-5);
            break :blk sc.out(normed);
        };
        defer freeIfSet(x);

        const per_layer_eval = tight_mode or n_u64 > 2048;
        if (per_layer_eval) try mlx.check(mlx.mlx_array_eval(x));

        const eval_stride: usize = if (per_layer_eval) 1 else 4;
        for (self.blocks, 0..) |*b, i| {
            const x1 = blk: {
                var sc = Scope.init(self.alloc, self.s);
                defer sc.deinit();
                const h_attn = try sc.rms(x, b.attn_norm, 1e-5);
                const attn = try self.attention(&sc, h_attn, b, rope.cos, rope.sin, n);
                break :blk sc.out(try sc.add(x, attn));
            };
            freeIfSet(x);
            x = x1;
            if (per_layer_eval) try mlx.check(mlx.mlx_array_eval(x));

            const x2 = blk: {
                var sc = Scope.init(self.alloc, self.s);
                defer sc.deinit();
                const h_ffn = try sc.rms(x, b.ffn_norm, 1e-5);
                const ffn = try self.swiglu(&sc, h_ffn, b);
                break :blk sc.out(try sc.add(x, ffn));
            };
            freeIfSet(x);
            x = x2;

            if ((i + 1) % eval_stride == 0 or i + 1 == self.blocks.len) {
                try mlx.check(mlx.mlx_array_eval(x));
            }
        }

        const out = blk: {
            var sc = Scope.init(self.alloc, self.s);
            defer sc.deinit();
            var h = x;
            if (self.pre_mm_projector_norm.ctx != null) {
                h = try sc.rms(h, self.pre_mm_projector_norm, self.rms_norm_eps);
            }
            if (self.merge > 1) {
                h = try self.patchMerge(&sc, h, gh, gw);
            }
            h = try sc.lin(h, self.w_in, optArr(self.b_in));
            h = if (self.gelu_tanh) try geluTanh(&sc, h) else try sc.geluErf(h);
            h = try sc.lin(h, self.w_out, optArr(self.b_out));

            const n_merged: c_int = @intCast((gh / self.merge) * (gw / self.merge));
            const out3d = try sc.reshape(h, &.{ 1, n_merged, @intCast(self.out_hidden) });
            break :blk sc.out(out3d);
        };
        errdefer freeIfSet(out);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    fn attention(
        self: *const Tower,
        sc: *Scope,
        x: mlx.mlx_array,
        b: *const Block,
        cos: mlx.mlx_array,
        sin: mlx.mlx_array,
        n: c_int,
    ) !mlx.mlx_array {
        const heads: c_int = @intCast(self.heads);
        const hd: c_int = @intCast(self.head_dim);

        const q_lin = try sc.lin(x, b.wq, null);
        const k_lin = try sc.lin(x, b.wk, null);
        const v_lin = try sc.lin(x, b.wv, null);

        const q_nhd = try applyRope2dComplex(sc, try sc.reshape(q_lin, &.{ n, heads, hd }), cos, sin);
        const k_nhd = try applyRope2dComplex(sc, try sc.reshape(k_lin, &.{ n, heads, hd }), cos, sin);
        const v_nhd = try sc.reshape(v_lin, &.{ n, heads, hd });

        const q = try sc.transpose(try sc.reshape(q_nhd, &.{ 1, n, heads, hd }), &.{ 0, 2, 1, 3 });
        const k = try sc.transpose(try sc.reshape(k_nhd, &.{ 1, n, heads, hd }), &.{ 0, 2, 1, 3 });
        const v = try sc.transpose(try sc.reshape(v_nhd, &.{ 1, n, heads, hd }), &.{ 0, 2, 1, 3 });

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        // Bidirectional FlashAttention: mask_mode="" with null mask avoids O(H*N*N) score materialization.
        const ctx = try sc.sdpa(q, k, v, scale);
        const flat = try sc.reshape(try sc.transpose(ctx, &.{ 0, 2, 1, 3 }), &.{ n, @intCast(self.hidden) });
        return sc.lin(flat, b.wo, null);
    }

    fn swiglu(_: *const Tower, sc: *Scope, x: mlx.mlx_array, b: *const Block) !mlx.mlx_array {
        const gate = try sc.lin(x, b.w1, null);
        const up = try sc.lin(x, b.w3, null);
        const act = try sc.mul(try sc.silu(gate), up);
        return sc.lin(act, b.w2, null);
    }

    /// Channel-major `F.unfold` 2D spatial merge:
    /// `[gh * gw, D] -> [h_tok, m, w_tok, m, D] -> transpose(0, 2, 4, 1, 3) -> [h_tok * w_tok, D * m * m]`.
    fn patchMerge(self: *const Tower, sc: *Scope, x: mlx.mlx_array, gh: u32, gw: u32) !mlx.mlx_array {
        const m: c_int = @intCast(self.merge);
        const d: c_int = @intCast(self.hidden);
        const h_tok: c_int = @intCast(gh / self.merge);
        const w_tok: c_int = @intCast(gw / self.merge);

        const grid5 = try sc.reshape(x, &.{ h_tok, m, w_tok, m, d });
        const perm = try sc.transpose(grid5, &.{ 0, 2, 4, 1, 3 });
        const unfolded = try sc.reshape(perm, &.{ h_tok * w_tok, d * m * m });
        return sc.lin(unfolded, self.patch_merger_w, null);
    }
};

/// Native Mistral 2D-RoPE tables (`pixtral.py:precompute_freqs_cis_2d`):
/// `freqs[j] = theta^(-2j / head_dim)`, row angles from `freqs[::2]` (first `head_dim/4` pairs),
/// col angles from `freqs[1::2]` (second `head_dim/4` pairs), returned as FP32 `[N, 1, head_dim/2]`.
pub fn buildRope2dComplex(
    alloc: std.mem.Allocator,
    gh: u32,
    gw: u32,
    head_dim: u32,
    theta: f32,
) !RopeTables {
    const half: usize = head_dim / 2;
    const quarter: usize = head_dim / 4;
    const n: usize = @as(usize, gh) * gw;

    const freqs_h = try alloc.alloc(f32, quarter);
    defer alloc.free(freqs_h);
    const freqs_w = try alloc.alloc(f32, quarter);
    defer alloc.free(freqs_w);

    const theta64: f64 = theta;
    const hd64: f64 = @floatFromInt(head_dim);
    for (0..quarter) |k| {
        const jh: f64 = @floatFromInt(2 * (2 * k));
        const jw: f64 = @floatFromInt(2 * (2 * k + 1));
        freqs_h[k] = @floatCast(1.0 / std.math.pow(f64, theta64, jh / hd64));
        freqs_w[k] = @floatCast(1.0 / std.math.pow(f64, theta64, jw / hd64));
    }

    const cos_buf = try alloc.alloc(f32, n * half);
    defer alloc.free(cos_buf);
    const sin_buf = try alloc.alloc(f32, n * half);
    defer alloc.free(sin_buf);

    for (0..gh) |r| {
        const rf: f32 = @floatFromInt(r);
        for (0..gw) |c| {
            const cf: f32 = @floatFromInt(c);
            const base = (r * gw + c) * half;
            for (0..quarter) |k| {
                const ah = rf * freqs_h[k];
                cos_buf[base + k] = @cos(ah);
                sin_buf[base + k] = @sin(ah);
                const aw = cf * freqs_w[k];
                cos_buf[base + quarter + k] = @cos(aw);
                sin_buf[base + quarter + k] = @sin(aw);
            }
        }
    }

    const shape = [_]c_int{ @intCast(n), 1, @intCast(half) };
    const cos_arr = mlx.mlx_array_new_data(cos_buf.ptr, &shape, 3, .float32);
    errdefer freeIfSet(cos_arr);
    const sin_arr = mlx.mlx_array_new_data(sin_buf.ptr, &shape, 3, .float32);
    return .{ .cos = cos_arr, .sin = sin_arr };
}

/// Apply complex adjacent-pair `(2k, 2k+1)` RoPE in FP32 and cast back to `x`'s dtype.
/// `x`: `[N, heads, head_dim]`, `cos`/`sin`: `[N, 1, head_dim / 2]` FP32.
pub fn applyRope2dComplex(
    sc: *Scope,
    x: mlx.mlx_array,
    cos: mlx.mlx_array,
    sin: mlx.mlx_array,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    const sh = mlx.getShape(x);
    const x32 = try sc.astype(x, .float32);
    const x_re = try sliceStride2(sc, x32, 0);
    const x_im = try sliceStride2(sc, x32, 1);

    const out_re = try sc.sub(try sc.mul(x_re, cos), try sc.mul(x_im, sin));
    const out_im = try sc.add(try sc.mul(x_re, sin), try sc.mul(x_im, cos));
    const stacked = try stackLast(sc, out_re, out_im);
    const flat = try sc.reshape(stacked, &.{ sh[0], sh[1], sh[2] });
    return sc.astype(flat, dt);
}

fn sliceStride2(sc: *Scope, x: mlx.mlx_array, offset: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_slice(
        &o,
        x,
        &[_]c_int{ 0, 0, offset },
        3,
        &[_]c_int{ sh[0], sh[1], sh[2] },
        3,
        &[_]c_int{ 1, 1, 2 },
        3,
        sc.s,
    ), &o);
}

fn stackLast(sc: *Scope, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    const parts = [_]mlx.mlx_array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_stack_axis(&o, vec, -1, sc.s), &o);
}

/// `GELU(approximate="tanh")`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`,
/// preserving `x`'s dtype via `scalarLike` / `mulLike`.
pub fn geluTanh(sc: *Scope, x: mlx.mlx_array) !mlx.mlx_array {
    const sqrt_2_over_pi: f32 = @floatCast(@sqrt(2.0 / std.math.pi));
    const x2 = try sc.mul(x, x);
    const x3 = try sc.mul(x2, x);
    const inner = try sc.mulLike(try sc.add(x, try sc.mulLike(x3, 0.044715)), sqrt_2_over_pi);
    const t = try sc.tanh(inner);
    const one_plus_t = try sc.add(try sc.scalarLike(x, 1.0), t);
    return sc.mul(try sc.mulLike(x, 0.5), one_plus_t);
}

fn requireBf16(weights: *const Weights, key: []const u8) !mlx.mlx_array {
    const a = weights.get(key) orelse {
        log.warn("MISSING PIXTRAL VISION WEIGHT: {s}\n", .{key});
        return error.MissingVisionWeights;
    };
    if (mlx.mlx_array_dtype(a) != .bfloat16) {
        log.warn("INVALID PIXTRAL VISION DTYPE: {s} (expected bfloat16)\n", .{key});
        return error.InvalidVisionWeights;
    }
    return a;
}

fn requireShape1d(weights: *const Weights, key: []const u8, d0: c_int) !mlx.mlx_array {
    const a = try requireBf16(weights, key);
    const sh = mlx.getShape(a);
    if (sh.len != 1 or sh[0] != d0) return error.InvalidVisionWeights;
    return retain(a);
}

fn requireShape2d(weights: *const Weights, key: []const u8, d0: c_int, d1: c_int) !mlx.mlx_array {
    const a = try requireBf16(weights, key);
    const sh = mlx.getShape(a);
    if (sh.len != 2 or sh[0] != d0 or sh[1] != d1) return error.InvalidVisionWeights;
    return retain(a);
}

fn requireShape1dFmt(
    weights: *const Weights,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    d0: c_int,
) !mlx.mlx_array {
    const key = try std.fmt.bufPrint(buf, fmt, args);
    return requireShape1d(weights, key, d0);
}

fn requireShape2dFmt(
    weights: *const Weights,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    d0: c_int,
    d1: c_int,
) !mlx.mlx_array {
    const key = try std.fmt.bufPrint(buf, fmt, args);
    return requireShape2d(weights, key, d0, d1);
}

// ── tests ──

const testing = std.testing;

test "pixtral vision: allowlist accepts exact 276 keys and rejects trunk or stray keys" {
    const vcfg: VisionConfig = .{};
    var count: usize = 0;

    const fixed = [_][]const u8{
        "vision_encoder.patch_conv.weight",
        "vision_encoder.ln_pre.weight",
        "pre_mm_projector_norm.weight",
        "patch_merger.merging_layer.weight",
        "vision_language_adapter.w_in.weight",
        "vision_language_adapter.w_out.weight",
    };
    for (fixed) |k| {
        try testing.expect(isVisionWeightKey(vcfg, k));
        count += 1;
    }

    var buf: [128]u8 = undefined;
    for (0..vcfg.num_hidden_layers) |i| {
        for (LAYER_LEAVES) |leaf| {
            const k = try std.fmt.bufPrint(&buf, "{s}{d}.{s}", .{ LAYER_PREFIX, i, leaf });
            try testing.expect(isVisionWeightKey(vcfg, k));
            count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 276), count);

    // Reject trunk keys, out-of-range layer indices, leading zeros, biases when adapter_bias=false, stray keys.
    try testing.expect(!isVisionWeightKey(vcfg, "tok_embeddings.weight"));
    try testing.expect(!isVisionWeightKey(vcfg, "layers.0.attention.wq.weight"));
    try testing.expect(!isVisionWeightKey(vcfg, "vision_encoder.transformer.layers.30.attention.wq.weight"));
    try testing.expect(!isVisionWeightKey(vcfg, "vision_encoder.transformer.layers.00.attention.wq.weight"));
    try testing.expect(!isVisionWeightKey(vcfg, "vision_language_adapter.w_in.bias"));
    try testing.expect(!isVisionWeightKey(vcfg, "vision_encoder.image_tokens_fake_quantizer.scale"));
}

fn makeBf16Const(s: mlx.mlx_stream, vals: []const f32, shape: []const c_int) !mlx.mlx_array {
    const f32_arr = mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer freeIfSet(f32_arr);
    var out = mlx.mlx_array_new();
    errdefer freeIfSet(out);
    try mlx.check(mlx.mlx_astype(&out, f32_arr, .bfloat16, s));
    return out;
}

test "pixtral vision: synthetic mini-tower forward matches expected shape, dtype, and finite values" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const vcfg: VisionConfig = .{
        .present = true,
        .hidden_size = 16,
        .intermediate_size = 32,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .patch_size = 2,
        .image_size = 16,
        .spatial_merge_size = 2,
        .rope_theta = 10000.0,
        .add_pre_mm_projector_layer_norm = true,
        .adapter_bias = false,
        .projector_gelu_tanh_approximate = true,
    };
    const text_dim: u32 = 24;

    var w = Weights.init(a);
    defer w.deinit();

    // Deterministic non-trivial small weights.
    const fill = struct {
        fn buf(alloc: std.mem.Allocator, len: usize, seed: u32, scale: f32) ![]f32 {
            const out = try alloc.alloc(f32, len);
            var st: u32 = seed;
            for (out) |*v| {
                st = st *% 1664525 +% 1013904223;
                const u: f32 = @as(f32, @floatFromInt(st >> 8)) / @as(f32, 1 << 24);
                v.* = (u * 2.0 - 1.0) * scale;
            }
            return out;
        }
        fn ones(alloc: std.mem.Allocator, len: usize) ![]f32 {
            const out = try alloc.alloc(f32, len);
            @memset(out, 1.0);
            return out;
        }
    };

    {
        const pc = try fill.buf(a, 16 * 3 * 2 * 2, 1, 0.1);
        defer a.free(pc);
        try w.put("vision_encoder.patch_conv.weight", try makeBf16Const(s, pc, &.{ 16, 3, 2, 2 }));
        const ln = try fill.ones(a, 16);
        defer a.free(ln);
        try w.put("vision_encoder.ln_pre.weight", try makeBf16Const(s, ln, &.{16}));
        try w.put("pre_mm_projector_norm.weight", try makeBf16Const(s, ln, &.{16}));
        const pm = try fill.buf(a, 16 * 64, 2, 0.05);
        defer a.free(pm);
        try w.put("patch_merger.merging_layer.weight", try makeBf16Const(s, pm, &.{ 16, 64 }));
        const wi = try fill.buf(a, text_dim * 16, 3, 0.05);
        defer a.free(wi);
        try w.put("vision_language_adapter.w_in.weight", try makeBf16Const(s, wi, &.{ text_dim, 16 }));
        const wo = try fill.buf(a, text_dim * text_dim, 4, 0.05);
        defer a.free(wo);
        try w.put("vision_language_adapter.w_out.weight", try makeBf16Const(s, wo, &.{ text_dim, text_dim }));

        var kbuf: [128]u8 = undefined;
        for (0..vcfg.num_hidden_layers) |i| {
            try w.put(try std.fmt.bufPrint(&kbuf, "{s}{d}.attention_norm.weight", .{ LAYER_PREFIX, i }), try makeBf16Const(s, ln, &.{16}));
            try w.put(try std.fmt.bufPrint(&kbuf, "{s}{d}.ffn_norm.weight", .{ LAYER_PREFIX, i }), try makeBf16Const(s, ln, &.{16}));
            for ([_][]const u8{ "wq", "wk", "wv", "wo" }, 0..) |nm, j| {
                const mat = try fill.buf(a, 16 * 16, @intCast(100 + i * 16 + j), 0.08);
                defer a.free(mat);
                try w.put(try std.fmt.bufPrint(&kbuf, "{s}{d}.attention.{s}.weight", .{ LAYER_PREFIX, i, nm }), try makeBf16Const(s, mat, &.{ 16, 16 }));
            }
            for ([_][]const u8{ "w1", "w3" }, 0..) |nm, j| {
                const mat = try fill.buf(a, 32 * 16, @intCast(200 + i * 16 + j), 0.08);
                defer a.free(mat);
                try w.put(try std.fmt.bufPrint(&kbuf, "{s}{d}.feed_forward.{s}.weight", .{ LAYER_PREFIX, i, nm }), try makeBf16Const(s, mat, &.{ 32, 16 }));
            }
            const w2 = try fill.buf(a, 16 * 32, @intCast(300 + i), 0.08);
            defer a.free(w2);
            try w.put(try std.fmt.bufPrint(&kbuf, "{s}{d}.feed_forward.w2.weight", .{ LAYER_PREFIX, i }), try makeBf16Const(s, w2, &.{ 16, 32 }));
        }
    }

    var tower = try Tower.initFromWeights(a, vcfg, text_dim, 1e-5, &w);
    defer tower.deinit();
    try testing.expect(tower.resident_bytes > 0);

    // 4x6 patches -> 2x3 = 6 merged output rows of width 24.
    const px = try fill.buf(a, 24 * 12, 999, 0.5);
    defer a.free(px);
    const patches = mlx.mlx_array_new_data(px.ptr, &[_]c_int{ 24, 12 }, 2, .float32);
    defer freeIfSet(patches);

    const out = try tower.forward(patches, 4, 6, true);
    defer freeIfSet(out);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out));
    const sh = mlx.getShape(out);
    try testing.expectEqual(@as(usize, 3), sh.len);
    try testing.expectEqual(@as(c_int, 1), sh[0]);
    try testing.expectEqual(@as(c_int, 6), sh[1]);
    try testing.expectEqual(@as(c_int, @intCast(text_dim)), sh[2]);

    var out_f32 = mlx.mlx_array_new();
    defer freeIfSet(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const data = mlx.mlx_array_data_float32(out_f32).?[0 .. 6 * text_dim];
    var sum_sq: f64 = 0.0;
    for (data) |v| {
        try testing.expect(std.math.isFinite(v));
        sum_sq += @as(f64, v) * @as(f64, v);
    }
    try testing.expect(sum_sq > 0.0);
}
