//! GLM-5.3's DFlash2 block-diffusion drafter (`incoai/GLM-5.3-DFlash2`, Apache-2.0): 6 sliding-window bidirectional
//! block layers (`window = 2048`, neox RoPE `traditional = false`, grouped dynamic convolution wrapping attention and
//! SwiGLU MLP, `conv_kernel_size = 2`, `conv_group_size = 16`) over a block of 1 anchor token (`t1`, raw trunk
//! embedding) and `block_size - 1` copies of `mask_token_id`, attending the newest `<= window - 1` committed positions
//! projected from trunk layer taps (`target_layer_ids = [5, 19, 33, 47, 61, 75]`) via `fc` + `hidden_norm`, followed by
//! the trunk's `lm_head` and a rank-256 pairwise-codebook top-16 candidate selector producing up to `block_size - 1`
//! draft tokens in ONE forward pass. Drafts only: the trunk verifies every token row-exact (`rowexact.zig`), so greedy
//! output is bit-for-bit identical to plain serial decoding.

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const sdk = @import("sdk");
const log = sdk.log;
const glm = @import("glm_moe_dsa.zig");
const graph = @import("graph.zig");
const ops = @import("rt/streamed/ops.zig");
const cache_mod = @import("cache.zig");
const mtp_mod = @import("mtp.zig");

const G = graph.G;
const T = G.T;
const Diag = glm.Diag;

pub const config_file = "config.json";
pub const weights_file = "model.safetensors";
pub const max_layers: usize = 16;
pub const max_taps: usize = graph.max_captures;
pub const max_block_size: u32 = 8;
pub const max_top_k: u32 = 32;
/// Rows projected per chunk when encoding prompt captures into the sliding context KV cache.
pub const context_chunk_rows: u32 = 512;

pub const Refusal = error{
    DflashPackMissing,
    DflashConfig,
    DflashTensorMissing,
    DflashTensorDtype,
    DflashTensorShape,
    DflashGeometry,
};

fn refuse(diag: ?*Diag, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (diag) |d| d.set(fmt, args);
    return err;
}

/// Parsed & validated `config.json` of a DFlash2 drafter checkpoint.
pub const Config = struct {
    hidden_size: u32,
    intermediate_size: u32,
    n_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope_traditional: bool,
    sliding_window: u32,
    block_size: u32,
    mask_token_id: u32,
    conv_kernel_size: u32,
    conv_group_size: u32,
    selector_rank: u32,
    selector_top_k: u32,
    softcap: f32 = 0,
    target_layer_ids: [max_taps]u32 = @splat(0),
    n_taps: usize = 0,

    pub fn taps(self: *const Config) []const u32 {
        return self.target_layer_ids[0..self.n_taps];
    }

    pub fn maxCtx(self: *const Config) u32 {
        return if (self.sliding_window > 1) self.sliding_window - 1 else 2047;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8, trunk: *const glm.Config, diag: ?*Diag) !Config {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch
            return refuse(diag, error.DflashConfig, "dflash2 config.json: invalid JSON", .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return refuse(diag, error.DflashConfig, "dflash2 config.json: root is not an object", .{}),
        };
        const dc = switch (root.get("dflash_config") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing dflash_config", .{})) {
            .object => |o| o,
            else => return refuse(diag, error.DflashConfig, "dflash2 config.json: dflash_config is not an object", .{}),
        };
        if (root.get("is_causal")) |v| if (v == .bool and v.bool) {
            return refuse(diag, error.DflashConfig, "dflash2 config.json: is_causal must be false", .{});
        };
        const hidden_size = jsonU32(root, "hidden_size") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing hidden_size", .{});
        const intermediate_size = jsonU32(root, "intermediate_size") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing intermediate_size", .{});
        const n_layers = jsonU32(root, "num_hidden_layers") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing num_hidden_layers", .{});
        const n_heads = jsonU32(root, "num_attention_heads") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing num_attention_heads", .{});
        const n_kv_heads = jsonU32(root, "num_key_value_heads") orelse n_heads;
        const head_dim = jsonU32(root, "head_dim") orelse @divFloor(hidden_size, @max(n_heads, 1));
        const vocab_size = jsonU32(root, "vocab_size") orelse trunk.vocab_size;
        const eps = jsonF32(root, "rms_norm_eps") orelse 1e-5;
        const rope_theta: f32 = blk: {
            if (root.get("rope_parameters")) |rp| if (rp == .object) {
                if (jsonF32(rp.object, "rope_theta")) |th| break :blk th;
            };
            break :blk jsonF32(root, "rope_theta") orelse 1_000_000.0;
        };
        const rope_traditional = if (root.get("rope_traditional")) |v| (v == .bool and v.bool) else false;
        const sliding_window = jsonU32(root, "sliding_window") orelse 2048;
        const block_size = jsonU32(dc, "block_size") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing dflash_config.block_size", .{});
        const mask_token_id = jsonU32(dc, "mask_token_id") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing dflash_config.mask_token_id", .{});
        const conv_kernel_size = jsonU32(dc, "conv_kernel_size") orelse 2;
        const conv_group_size = jsonU32(dc, "conv_group_size") orelse 16;
        const selector_rank = jsonU32(dc, "selector_rank") orelse 256;
        const selector_top_k = jsonU32(dc, "selector_top_k") orelse 16;
        const softcap = jsonF32(dc, "final_logit_softcapping") orelse jsonF32(root, "final_logit_softcapping") orelse 0.0;

        if (hidden_size != trunk.hidden_size)
            return refuse(diag, error.DflashConfig, "dflash2 hidden_size {d} != trunk {d}", .{ hidden_size, trunk.hidden_size });
        if (vocab_size != trunk.vocab_size)
            return refuse(diag, error.DflashConfig, "dflash2 vocab_size {d} != trunk {d}", .{ vocab_size, trunk.vocab_size });
        if (n_layers == 0 or n_layers > max_layers)
            return refuse(diag, error.DflashConfig, "dflash2 num_hidden_layers {d} out of range 1..{d}", .{ n_layers, max_layers });
        if (n_heads == 0 or n_kv_heads == 0 or n_heads % n_kv_heads != 0 or head_dim == 0)
            return refuse(diag, error.DflashConfig, "dflash2 invalid head geometry ({d} q / {d} kv / {d} dim)", .{ n_heads, n_kv_heads, head_dim });
        if (block_size < 2 or block_size > max_block_size)
            return refuse(diag, error.DflashConfig, "dflash2 block_size {d} out of range 2..{d}", .{ block_size, max_block_size });
        if (mask_token_id >= trunk.vocab_size)
            return refuse(diag, error.DflashConfig, "dflash2 mask_token_id {d} >= vocab_size {d}", .{ mask_token_id, trunk.vocab_size });
        if (conv_kernel_size == 0 or conv_kernel_size > 8 or conv_group_size == 0 or hidden_size % conv_group_size != 0)
            return refuse(diag, error.DflashConfig, "dflash2 invalid conv geometry (k={d}, g={d}, H={d})", .{ conv_kernel_size, conv_group_size, hidden_size });
        if (selector_rank == 0 or selector_top_k == 0 or selector_top_k > max_top_k or selector_top_k > trunk.vocab_size)
            return refuse(diag, error.DflashConfig, "dflash2 invalid selector geometry (rank={d}, top_k={d})", .{ selector_rank, selector_top_k });
        if (sliding_window < block_size)
            return refuse(diag, error.DflashConfig, "dflash2 sliding_window {d} < block_size {d}", .{ sliding_window, block_size });

        const ids_val = dc.get("target_layer_ids") orelse return refuse(diag, error.DflashConfig, "dflash2 config.json: missing target_layer_ids", .{});
        const ids_arr = switch (ids_val) {
            .array => |a| a.items,
            else => return refuse(diag, error.DflashConfig, "dflash2 config.json: target_layer_ids is not an array", .{}),
        };
        if (ids_arr.len == 0 or ids_arr.len > max_taps)
            return refuse(diag, error.DflashConfig, "dflash2 target_layer_ids count {d} out of range 1..{d}", .{ ids_arr.len, max_taps });
        var cfg: Config = .{
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .vocab_size = vocab_size,
            .rms_norm_eps = eps,
            .rope_theta = rope_theta,
            .rope_traditional = rope_traditional,
            .sliding_window = sliding_window,
            .block_size = block_size,
            .mask_token_id = mask_token_id,
            .conv_kernel_size = conv_kernel_size,
            .conv_group_size = conv_group_size,
            .selector_rank = selector_rank,
            .selector_top_k = selector_top_k,
            .softcap = softcap,
            .n_taps = ids_arr.len,
        };
        for (ids_arr, 0..) |item, i| {
            if (item != .integer or item.integer < 0 or item.integer >= trunk.n_layers)
                return refuse(diag, error.DflashConfig, "dflash2 target_layer_ids[{d}] out of range 0..{d}", .{ i, trunk.n_layers - 1 });
            const lid: u32 = @intCast(item.integer);
            if (i > 0 and lid <= cfg.target_layer_ids[i - 1])
                return refuse(diag, error.DflashConfig, "dflash2 target_layer_ids must be strictly ascending", .{});
            cfg.target_layer_ids[i] = lid;
        }
        return cfg;
    }

    pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, trunk: *const glm.Config, diag: ?*Diag) !Config {
        const path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, config_file });
        defer gpa.free(path);
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return refuse(diag, error.DflashPackMissing, "{s}: {s}", .{ path, @errorName(err) }),
        };
        defer gpa.free(text);
        return parse(gpa, text, trunk, diag);
    }
};

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return null;
    return @intCast(v.integer);
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    if (!std.math.isFinite(x)) return null;
    return @floatCast(x);
}

/// Host-side memory bill facts for a DFlash2 pack at affine quantization width `bits` (`0` = BF16, `4`, or `8`).
pub const Facts = struct {
    cfg: Config,
    resident_bytes: u64,
    kv_bytes: u64,
    capture_bytes: u64,
};

fn projBufBytes(out_dim: u64, in_dim: u64, bits: u32, page: usize) u64 {
    if (bits > 0 and in_dim % glm.group_size == 0) {
        const w_bytes = out_dim * (in_dim * bits / 8);
        const sb_bytes = out_dim * (in_dim / glm.group_size) * 2;
        return cache_mod.bufferBytes(w_bytes, page) + 2 * cache_mod.bufferBytes(sb_bytes, page);
    }
    return cache_mod.bufferBytes(out_dim * in_dim * 2, page);
}

/// Pure-host validation & resident/KV byte sizing of the DFlash2 pack at `dir` (no MLX, no weight reads).
pub fn facts(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, trunk: *const glm.Config, bits: u32, block_override: ?u32, diag: ?*Diag) !Facts {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = try Config.loadFromDir(a, io, dir, trunk, diag);
    const eff_block = if (block_override) |b| @min(b, cfg.block_size) else cfg.block_size;
    if (eff_block < 2 or eff_block > max_block_size)
        return refuse(diag, error.DflashConfig, "dflash2 effective block_size {d} out of range 2..{d}", .{ eff_block, max_block_size });

    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, weights_file }, 0);
    if (std.c.access(wpath.ptr, std.c.F_OK) != 0)
        return refuse(diag, error.DflashPackMissing, "{s}: missing DFlash2 weights file", .{wpath});
    var ck = glm.Checkpoint.openFile(gpa, wpath, diag) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return refuse(diag, error.DflashPackMissing, "{s}: {s}", .{ wpath, @errorName(e) }),
    };
    defer ck.deinit();

    try checkCheckpoint(&cfg, &ck, diag);

    const page = std.heap.pageSize();
    const h: u64 = cfg.hidden_size;
    const inter: u64 = cfg.intermediate_size;
    const q_dim: u64 = @as(u64, cfg.n_heads) * cfg.head_dim;
    const kv_dim: u64 = @as(u64, cfg.n_kv_heads) * cfg.head_dim;
    const kt: u64 = cfg.conv_kernel_size;
    const groups: u64 = h / cfg.conv_group_size;
    const conv_out: u64 = 2 * kt * groups;
    const rank: u64 = cfg.selector_rank;
    const vocab: u64 = cfg.vocab_size;

    // Exact page-rounded sum of every kept array in `Lane.owned`:
    var res: u64 = 0;
    // Root: fc (quantized if bits > 0), hidden_norm, norm, pred_codebook, succ_codebook, sel_proj, mask_emb, win_mask.
    res += projBufBytes(h, @as(u64, cfg.n_taps) * h, bits, page);
    res += 2 * cache_mod.bufferBytes(h * 2, page); // hidden_norm, norm
    res += 2 * cache_mod.bufferBytes(vocab * rank * 2, page); // pred, succ codebooks
    res += cache_mod.bufferBytes(rank * h * 2, page); // sel_proj (BF16)
    res += cache_mod.bufferBytes(h * 2, page); // mask_emb
    const win_cols: u64 = @as(u64, cfg.maxCtx()) + eff_block;
    res += cache_mod.bufferBytes(@as(u64, eff_block) * win_cols * 2, page); // win_mask
    // Per layer: norms, conv bases/projs (BF16), fused qkv/kv/o/gate_up/down (quantized if bits > 0).
    for (0..cfg.n_layers) |_| {
        res += 2 * cache_mod.bufferBytes(h * 2, page); // in_norm, post_norm
        res += 2 * cache_mod.bufferBytes(@as(u64, cfg.head_dim) * 2, page); // q_norm, k_norm
        res += 2 * cache_mod.bufferBytes(2 * kt * h * 2, page); // attn/mlp base_kernel
        res += 2 * cache_mod.bufferBytes(conv_out * h * 2, page); // attn/mlp kernel_projection (BF16)
        res += projBufBytes(q_dim + 2 * kv_dim, h, bits, page); // fused qkv
        res += projBufBytes(2 * kv_dim, h, bits, page); // fused kv
        res += projBufBytes(h, q_dim, bits, page); // o_proj
        res += projBufBytes(2 * inter, h, bits, page); // fused gate_up
        res += projBufBytes(h, inter, bits, page); // down_proj
    }
    // 2 MiB headroom for allocator page-rounding slack on tiny norms/masks.
    res += 2 << 20;

    // Context KV cache is strictly bounded by `sliding_window - 1` positions across all layers (constant even at 256K!).
    const one_kv = cache_mod.bufferBytes(@as(u64, cfg.n_kv_heads) * cfg.maxCtx() * cfg.head_dim * 2, page);
    const kv_bytes = @as(u64, cfg.n_layers) * 2 * one_kv;
    // Prompt captures held briefly for the last `<= window - 1` rows across `n_taps` layers.
    const cap_bytes = @as(u64, cfg.n_taps) * cache_mod.bufferBytes(@as(u64, cfg.maxCtx()) * h * 2, page);
    return .{ .cfg = cfg, .resident_bytes = res, .kv_bytes = kv_bytes, .capture_bytes = cap_bytes };
}

fn checkTensor(ck: *const glm.Checkpoint, name: []const u8, shape: []const u64, diag: ?*Diag) Refusal!void {
    const t = ck.tensors.get(name) orelse return refuse(diag, error.DflashTensorMissing, "{s}: missing tensor {s}", .{ weights_file, name });
    if (t.dtype != .BF16 and t.dtype != .F16 and t.dtype != .F32)
        return refuse(diag, error.DflashTensorDtype, "{s}: unexpected dtype {t}", .{ name, t.dtype });
    if (t.rank != shape.len or !std.mem.eql(u64, t.shape[0..t.rank], shape))
        return refuse(diag, error.DflashTensorShape, "{s}: shape {any}, want {any}", .{ name, t.shape[0..t.rank], shape });
}

fn checkCheckpoint(cfg: *const Config, ck: *const glm.Checkpoint, diag: ?*Diag) Refusal!void {
    const h: u64 = cfg.hidden_size;
    const inter: u64 = cfg.intermediate_size;
    const q_dim: u64 = @as(u64, cfg.n_heads) * cfg.head_dim;
    const kv_dim: u64 = @as(u64, cfg.n_kv_heads) * cfg.head_dim;
    const kt: u64 = cfg.conv_kernel_size;
    const conv_out: u64 = 2 * kt * (h / cfg.conv_group_size);
    const rank: u64 = cfg.selector_rank;
    const vocab: u64 = cfg.vocab_size;

    try checkTensor(ck, "fc.weight", &.{ h, @as(u64, cfg.n_taps) * h }, diag);
    try checkTensor(ck, "hidden_norm.weight", &.{h}, diag);
    try checkTensor(ck, "norm.weight", &.{h}, diag);
    try checkTensor(ck, "candidate_selector.hidden_projection.weight", &.{ rank, h }, diag);
    try checkTensor(ck, "candidate_selector.predecessor_codebook", &.{ vocab, rank }, diag);
    try checkTensor(ck, "candidate_selector.successor_codebook", &.{ vocab, rank }, diag);

    var nb: [128]u8 = undefined;
    for (0..cfg.n_layers) |i| {
        const S = struct {
            fn f(buf: *[128]u8, idx: usize, rest: []const u8) []const u8 {
                return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ idx, rest }) catch unreachable;
            }
        };
        try checkTensor(ck, S.f(&nb, i, "input_layernorm.weight"), &.{h}, diag);
        try checkTensor(ck, S.f(&nb, i, "post_attention_layernorm.weight"), &.{h}, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.q_norm.weight"), &.{cfg.head_dim}, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.k_norm.weight"), &.{cfg.head_dim}, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.q_proj.weight"), &.{ q_dim, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.k_proj.weight"), &.{ kv_dim, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.v_proj.weight"), &.{ kv_dim, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "self_attn.o_proj.weight"), &.{ h, q_dim }, diag);
        try checkTensor(ck, S.f(&nb, i, "mlp.gate_proj.weight"), &.{ inter, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "mlp.up_proj.weight"), &.{ inter, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "mlp.down_proj.weight"), &.{ h, inter }, diag);
        try checkTensor(ck, S.f(&nb, i, "attention_conv.base_kernel"), &.{ 2, kt, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "attention_conv.kernel_projection.weight"), &.{ conv_out, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "mlp_conv.base_kernel"), &.{ 2, kt, h }, diag);
        try checkTensor(ck, S.f(&nb, i, "mlp_conv.kernel_projection.weight"), &.{ conv_out, h }, diag);
    }
}

// ── Fused Metal kernels (adapted from upstream ddalcu/mlx-serve main inkling2/kernels) ──

const conv_metal_src: [*:0]const u8 =
    \\const uint idx = thread_position_in_grid.x;
    \\const uint B = X_shape[0];
    \\const uint L = X_shape[1];
    \\const uint total = B * L * H;
    \\if (idx >= total) return;
    \\const uint c = idx % H;
    \\const uint bl = idx / H;
    \\const uint l = bl % L;
    \\const uint b = bl / L;
    \\const uint G = H / GS;
    \\const uint g = c / GS;
    \\float acc = 0.0f;
    \\for (uint t = 0; t < KT; ++t) {
    \\    if (l < t) continue;
    \\    const float v = float(X[(size_t(b) * L + (l - t)) * H + c]);
    \\    const float bk = float(T(BASE[(size_t(STAGE) * KT + t) * H + c]));
    \\    const float dk = float(DYN[(((size_t(b) * L + l) * 2u + STAGE) * KT + t) * G + g]);
    \\    acc += bk * v + dk * v;
    \\}
    \\if constexpr (STAGE == 1) {
    \\    acc = float(T(acc)) + float(RES[idx]);
    \\}
    \\OUT[idx] = T(acc);
;

const topk_shard_metal_src: [*:0]const u8 =
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint shard = threadgroup_position_in_grid.x;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint chunk = (V + SHARDS - 1u) / SHARDS;
    \\const uint lo = shard * chunk;
    \\const uint hi = min(uint(V), lo + chunk);
    \\const device T* src = LOGITS + size_t(row) * STRIDE;
    \\float bv[K];
    \\int bi[K];
    \\for (uint k = 0; k < K; ++k) { bv[k] = -INFINITY; bi[k] = int(V); }
    \\for (uint col = lo + tid; col < hi; col += 256u) {
    \\    const float v = float(src[col]);
    \\    if (isnan(v)) continue;
    \\    if (v > bv[K - 1] || (v == bv[K - 1] && int(col) < bi[K - 1])) {
    \\        int pos = int(K) - 1;
    \\        while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && int(col) < bi[pos - 1]))) {
    \\            bv[pos] = bv[pos - 1];
    \\            bi[pos] = bi[pos - 1];
    \\            --pos;
    \\        }
    \\        bv[pos] = v;
    \\        bi[pos] = int(col);
    \\    }
    \\}
    \\threadgroup float sg_v[8];
    \\threadgroup int sg_i[8];
    \\threadgroup uint sg_t[8];
    \\threadgroup uint win_tid;
    \\uint head = 0;
    \\const size_t out_base = (size_t(row) * SHARDS + shard) * K;
    \\for (uint m = 0; m < K; ++m) {
    \\    float cur_v = (head < K) ? bv[head] : -INFINITY;
    \\    int cur_i = (head < K) ? bi[head] : int(V);
    \\    uint cur_t = tid;
    \\    for (uint off = 16u; off > 0u; off >>= 1) {
    \\        const float ov = simd_shuffle_xor(cur_v, off);
    \\        const int oi = simd_shuffle_xor(cur_i, off);
    \\        const uint ot = simd_shuffle_xor(cur_t, off);
    \\        if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
    \\            cur_v = ov;
    \\            cur_i = oi;
    \\            cur_t = ot;
    \\        }
    \\    }
    \\    if (lane == 0u) {
    \\        sg_v[sg] = cur_v;
    \\        sg_i[sg] = cur_i;
    \\        sg_t[sg] = cur_t;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u) {
    \\        float best_v = sg_v[0];
    \\        int best_i = sg_i[0];
    \\        uint best_t = sg_t[0];
    \\        for (uint s = 1u; s < 8u; ++s) {
    \\            if (sg_v[s] > best_v || (sg_v[s] == best_v && sg_i[s] < best_i)) {
    \\                best_v = sg_v[s];
    \\                best_i = sg_i[s];
    \\                best_t = sg_t[s];
    \\            }
    \\        }
    \\        PIDS[out_base + m] = best_i;
    \\        PVALS[out_base + m] = best_v;
    \\        win_tid = best_t;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == win_tid && head < K) ++head;
    \\}
;

const topk_merge_metal_src: [*:0]const u8 =
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\uint head = 0;
    \\const size_t in_base = size_t(row) * SHARDS * K + size_t(lane) * K;
    \\const size_t out_base = size_t(row) * K;
    \\for (uint m = 0; m < K; ++m) {
    \\    float cur_v = (lane < SHARDS && head < K) ? PVALS[in_base + head] : -INFINITY;
    \\    int cur_i = (lane < SHARDS && head < K) ? PIDS[in_base + head] : 0x7FFFFFFF;
    \\    uint cur_l = lane;
    \\    for (uint off = 16u; off > 0u; off >>= 1) {
    \\        const float ov = simd_shuffle_xor(cur_v, off);
    \\        const int oi = simd_shuffle_xor(cur_i, off);
    \\        const uint ol = simd_shuffle_xor(cur_l, off);
    \\        if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
    \\            cur_v = ov;
    \\            cur_i = oi;
    \\            cur_l = ol;
    \\        }
    \\    }
    \\    if (lane == 0u) {
    \\        IDS[out_base + m] = cur_i;
    \\        VALS[out_base + m] = cur_v;
    \\    }
    \\    const uint win = simd_broadcast(cur_l, 0);
    \\    if (lane == win && head < K) ++head;
    \\}
;

const MetalKernels = struct {
    conv: ?mlx.mlx_fast_metal_kernel = null,
    top_shard: ?mlx.mlx_fast_metal_kernel = null,
    top_merge: ?mlx.mlx_fast_metal_kernel = null,

    fn deinit(self: *MetalKernels) void {
        if (self.conv) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        if (self.top_shard) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        if (self.top_merge) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        self.* = .{};
    }

    fn build(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        return k;
    }

    fn getConv(self: *MetalKernels) !mlx.mlx_fast_metal_kernel {
        if (self.conv) |k| return k;
        const k = try build("msv_glm53_dflash_conv", &.{ "X", "DYN", "BASE", "RES" }, &.{"OUT"}, conv_metal_src);
        self.conv = k;
        return k;
    }

    fn getTopShard(self: *MetalKernels) !mlx.mlx_fast_metal_kernel {
        if (self.top_shard) |k| return k;
        const k = try build("msv_glm53_dflash_top_shard", &.{"LOGITS"}, &.{ "PIDS", "PVALS" }, topk_shard_metal_src);
        self.top_shard = k;
        return k;
    }

    fn getTopMerge(self: *MetalKernels) !mlx.mlx_fast_metal_kernel {
        if (self.top_merge) |k| return k;
        const k = try build("msv_glm53_dflash_top_merge", &.{ "PIDS", "PVALS" }, &.{ "IDS", "VALS" }, topk_merge_metal_src);
        self.top_merge = k;
        return k;
    }
};

// ── MLX helpers ──

fn adopt(g: *G, rc: c_int, r: mlx.mlx_array) !T {
    mlx.check(rc) catch |e| {
        _ = mlx.mlx_array_free(r);
        return e;
    };
    return g.adopt(r);
}

fn ropeApply(g: *G, x: T, dims: u32, traditional: bool, base: f32, offset: u32) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_fast_rope(&r, x, @intCast(dims), traditional, mlx.mlx_optional_float.some(base), 1.0, @intCast(offset), .{}, g.s), r);
}

fn sdpaOpt(g: *G, q: T, k: T, v: T, scale: f32, mask: ?T) !T {
    var r = mlx.mlx_array_new();
    const mode: [*:0]const u8 = if (mask != null) "array" else "";
    const m_arr: mlx.mlx_array = mask orelse .{};
    return adopt(g, mlx.mlx_fast_scaled_dot_product_attention(&r, q, k, v, scale, mode, m_arr, .{}, false, g.s), r);
}

fn sliceAxis(g: *G, x: T, axis: usize, lo: c_int, hi: c_int) !T {
    const s = g.shapeOf(x);
    var start: [ops.max_dims]c_int = @splat(0);
    var stop: [ops.max_dims]c_int = undefined;
    const strides: [ops.max_dims]c_int = @splat(1);
    @memcpy(stop[0..s.n], s.slice());
    start[axis] = lo;
    stop[axis] = hi;
    return g.slice(x, start[0..s.n], stop[0..s.n], strides[0..s.n]);
}

/// Fast projection for speculative drafting (NEVER row-exact!).
fn fastProj(g: *G, x: T, q: graph.QLinear) !T {
    if (q.bits == 0) return g.matmul(x, try graph.swapLast(g, q.w));
    return g.quantizedMatmul(x, q.w, q.s, q.b, true, q.bits, glm.group_size, .affine);
}

/// Pure MLX op-chain reference for grouped dynamic causal convolution (`hidden [B, L, H]`, `dyn [B, L, KT, G]`,
/// `base [KT, H]`). Used on CPU streams and as reference oracle in GPU kernel tests.
pub fn groupedConvRef(g: *G, hidden: T, dyn: T, base: T, group: u32) !T {
    const sh = g.shapeOf(hidden);
    const b = sh.dim(0);
    const l = sh.dim(1);
    const h = sh.dim(2);
    const gs: c_int = @intCast(group);
    const groups = @divExact(h, gs);
    const taps: usize = @intCast(g.shapeOf(base).dim(0));
    const dt = g.dtypeOf(hidden);
    const blocks = try g.reshape(hidden, &.{ b, l, groups, gs });
    var out: T = undefined;
    for (0..taps) |t| {
        const at: c_int = @intCast(t);
        const vals = if (t == 0) blocks else try g.concat(&.{
            try g.zeros(&.{ b, at, groups, gs }, dt),
            try sliceAxis(g, blocks, 1, 0, l - at),
        }, 1);
        const bk = try g.astype(try g.reshape(try sliceAxis(g, base, 0, at, at + 1), &.{ 1, 1, groups, gs }), dt);
        const fixed = try g.mul(bk, vals);
        out = if (t == 0) fixed else try g.add(out, fixed);
        const dk = try g.reshape(try sliceAxis(g, dyn, 2, at, at + 1), &.{ b, l, groups, 1 });
        out = try g.add(out, try g.mul(dk, vals));
    }
    return g.reshape(out, &.{ b, l, h });
}

fn readEvaluatedI32(x: T, out: []i32) !void {
    var ok = false;
    try mlx.check(mlx._mlx_array_is_available(&ok, x));
    if (!ok) return error.NotEvaluated;
    if (mlx.mlx_array_size(x) != out.len) return error.HostReadSize;
    std.debug.assert(mlx.mlx_array_dtype(x) == .int32);
    const nd = mlx.mlx_array_ndim(x);
    const data = mlx.mlx_array_data_int32(x) orelse return error.MlxNoData;
    ops.copyStrided(i32, i32, data, mlx.mlx_array_shape(x)[0..nd], mlx.mlx_array_strides(x)[0..nd], out);
}

fn readEvaluatedF32(x: T, out: []f32) !void {
    var ok = false;
    try mlx.check(mlx._mlx_array_is_available(&ok, x));
    if (!ok) return error.NotEvaluated;
    if (mlx.mlx_array_size(x) != out.len) return error.HostReadSize;
    std.debug.assert(mlx.mlx_array_dtype(x) == .float32);
    const nd = mlx.mlx_array_ndim(x);
    const data = mlx.mlx_array_data_float32(x) orelse return error.MlxNoData;
    ops.copyStrided(f32, f32, data, mlx.mlx_array_shape(x)[0..nd], mlx.mlx_array_strides(x)[0..nd], out);
}

// ── Weights & Lane ──

const Conv = struct {
    base: T,
    proj: graph.QLinear,
};

const Layer = struct {
    in_norm: T,
    post_norm: T,
    q_norm: T,
    k_norm: T,
    qkv: graph.QLinear,
    kv: graph.QLinear,
    o: graph.QLinear,
    gate_up: graph.QLinear,
    down: graph.QLinear,
    attn: Conv,
    mlp: Conv,
};

/// Online acceptance probability calibrator over temperature-calibrated selector confidence
/// `conf = softmaxShare((unary + edge) * 0.625, best)` (adapted from upstream `sdk/spec/rounds.zig` `Calibration`).
/// Persists smoothly across requests (`keep = 0.97`) because DFlash2's confidence-to-acceptance curve is a property
/// of the drafter + target pair, avoiding cold-start waste on short requests.
pub const Calibration = struct {
    const bins = 12;
    const per_unit: f32 = 4.0;
    const prior_weight: f32 = 2.0;
    const keep: f32 = 0.97;

    hit: [bins]f32 = @splat(0),
    seen: [bins]f32 = @splat(0),

    fn axis(conf: f32) f32 {
        return -std.math.log10(@max(1.0 - std.math.clamp(conf, 0.0, 1.0), 1e-3));
    }

    fn bin(conf: f32) usize {
        return @min(bins - 1, @as(usize, @intFromFloat(axis(conf) * per_unit)));
    }

    fn prior(conf: f32) f32 {
        return std.math.clamp(conf, 0.0, 1.0);
    }

    pub fn probability(self: *const Calibration, conf: f32) f32 {
        const b = bin(conf);
        return (self.hit[b] + prior_weight * prior(conf)) / (self.seen[b] + prior_weight);
    }

    pub fn observe(self: *Calibration, conf: f32, accepted: bool) void {
        const b = bin(conf);
        self.hit[b] = self.hit[b] * keep + @as(f32, if (accepted) 1.0 else 0.0);
        self.seen[b] = self.seen[b] * keep + 1.0;
    }
};

/// Adaptive verify-width policy for sparse MoE targets where each verify row routes additional distinct experts
/// (GLM-5.3 744B on 512: ~37 ms at R=1, +~10.7 ms per extra verify row). Picks R in `1 .. d + 1` maximizing
/// expected emitted tokens per ms (`chooseRows` from upstream `rounds.zig`), with persisted online confidence
/// calibration and additive long-context KV scan cost (`ctx_add_ms`) so 120K/250K amortizes KV bandwidth across rows.
pub const Policy = struct {
    /// Empirically measured GLM-5.3 744B verify ms on 512 at 8K context (`index = verify rows R = 1..8`).
    pub const prior_verify_ms = [max_block_size + 1]f32{ 0.0, 37.0, 47.8, 58.4, 68.6, 80.0, 91.0, 101.6, 112.2 };
    /// Prefer fewer verify rows only on a near-exact tie (within 0.5% of peak expected tok/ms).
    pub const row_tie: f32 = 0.005;

    calib: Calibration = .{},
    draft_ms: f32 = 5.6,
    ctx_add_ms: f32 = 0.0,
    verify_scale: f32 = 1.0,
    rows_hist: [max_block_size + 1]u64 = @splat(0),
    pos_reached: [max_block_size - 1]u64 = @splat(0),
    pos_accepted: [max_block_size - 1]u64 = @splat(0),

    pub fn init(bits: u32) Policy {
        return .{ .draft_ms = switch (bits) {
            4 => 4.6,
            8 => 5.6,
            else => 9.2,
        } };
    }

    pub fn beginRequest(self: *Policy, ctx_len: u64) void {
        self.rows_hist = @splat(0);
        self.pos_reached = @splat(0);
        self.pos_accepted = @splat(0);
        const extra_k: f32 = @floatFromInt(ctx_len / 1024);
        self.ctx_add_ms = @max(extra_k - 8.0, 0.0) * 0.04;
        self.verify_scale = 1.0;
    }

    pub fn chooseRows(self: *const Policy, conf: []const f32) u32 {
        const n: usize = @min(conf.len, max_block_size - 1);
        var tokens: [max_block_size + 1]f32 = undefined;
        var costs: [max_block_size + 1]f32 = undefined;
        tokens[1] = 1.0;
        costs[1] = self.draft_ms + self.ctx_add_ms + self.verify_scale * prior_verify_ms[1];
        var alive: f32 = 1.0;
        for (conf[0..n], 0..) |c, k| {
            const pk = self.calib.probability(c);
            alive *= std.math.clamp(pk, 0.0, 1.0);
            tokens[k + 2] = tokens[k + 1] + alive;
            costs[k + 2] = self.draft_ms + self.ctx_add_ms + self.verify_scale * prior_verify_ms[k + 2];
        }
        var best: f32 = 0.0;
        for (1..n + 2) |r| best = @max(best, tokens[r] / costs[r]);
        for (1..n + 2) |r| {
            if (tokens[r] / costs[r] >= best * (1.0 - row_tie)) return @intCast(r);
        }
        return 1;
    }

    pub fn observe(self: *Policy, neural: bool, depth: u32, accepted: u32, conf: []const f32, draft_ms_obs: f32, verify_ms_obs: f32) void {
        const r: usize = @min(@as(usize, depth) + 1, max_block_size);
        self.rows_hist[r] += 1;
        const tested: usize = @min(@as(usize, depth), @as(usize, accepted) + 1, max_block_size - 1);
        for (0..tested) |k| {
            self.pos_reached[k] += 1;
            if (k < accepted) self.pos_accepted[k] += 1;
            if (neural and k < conf.len) self.calib.observe(conf[k], k < accepted);
        }
        if (neural and std.math.isFinite(draft_ms_obs) and draft_ms_obs > 0.5 and draft_ms_obs < 100.0) {
            const clamped = std.math.clamp(draft_ms_obs, self.draft_ms * 0.8, self.draft_ms * 1.25);
            self.draft_ms += 0.1 * (clamped - self.draft_ms);
        }
        if (std.math.isFinite(verify_ms_obs) and verify_ms_obs > 5.0 and verify_ms_obs < 1000.0) {
            const adj = @max(verify_ms_obs - self.ctx_add_ms, 5.0);
            const want = adj / prior_verify_ms[r];
            const clamped = std.math.clamp(want, self.verify_scale * 0.8, self.verify_scale * 1.25);
            self.verify_scale += 0.1 * (clamped - self.verify_scale);
        }
    }
};

pub const Line = struct {
    block_size: u32,
    bits: u32,
    mode: []const u8,
    c: mtp_mod.Counts,
    rows_hist: [max_block_size + 1]u64 = @splat(0),
    pos_reached: [max_block_size - 1]u64 = @splat(0),
    pos_accepted: [max_block_size - 1]u64 = @splat(0),

    pub fn format(p: Line, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const rounds: f64 = @floatFromInt(@max(p.c.rounds, 1));
        const rate: f64 = if (p.c.drafted == 0) 0 else 100 * @as(f64, @floatFromInt(p.c.accepted)) / @as(f64, @floatFromInt(p.c.drafted));
        const s = @as(f64, @floatFromInt(p.c.wall_ns)) / 1e9;
        try w.print("glm_moe_dsa: dflash2 block {d} q{d} acceptance {s}: {d} rounds ({d} without drafts), {d} drafted, {d} accepted ({d:.1}%), {d:.2} accepted / {d:.2} tokens per round, {d} tokens in {d:.2} s ({d:.1} tok/s; drafts {d:.2} s, verify {d:.2} s; round peak {d:.0} MB; rows ", .{
            p.block_size,                                       p.bits,                                            p.mode,
            p.c.rounds,                                         p.c.serial,                                        p.c.drafted,
            p.c.accepted,                                       rate,                                              @as(f64, @floatFromInt(p.c.accepted)) / rounds,
            @as(f64, @floatFromInt(p.c.generated)) / rounds,    p.c.generated,                                     s,
            if (s == 0) 0 else @as(f64, @floatFromInt(p.c.generated)) / s,
            @as(f64, @floatFromInt(p.c.draft_ns)) / 1e9,        @as(f64, @floatFromInt(p.c.verify_ns)) / 1e9,
            @as(f64, @floatFromInt(p.c.peak_rise)) / 1e6,
        });
        var first = true;
        for (1..max_block_size + 1) |r| {
            if (p.rows_hist[r] == 0) continue;
            if (!first) try w.writeByte(',');
            first = false;
            try w.print("{d}:{d}", .{ r, p.rows_hist[r] });
        }
        try w.writeAll("; pos ");
        first = true;
        for (0..max_block_size - 1) |k| {
            if (p.pos_reached[k] == 0) break;
            if (!first) try w.writeByte('/');
            first = false;
            try w.print("{d:.2}", .{@as(f64, @floatFromInt(p.pos_accepted[k])) / @as(f64, @floatFromInt(p.pos_reached[k]))});
        }
        try w.writeByte(')');
    }
};

pub const Lane = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    /// Effective block size (`2 .. cfg.block_size`), so `max_drafts = block_size - 1`.
    block_size: u32,
    bits: u32,
    mode: sdk.acceptance.Mode,
    owned: std.ArrayList(T) = .empty,
    layers: []Layer = &.{},
    fc: graph.QLinear = undefined,
    hidden_norm: T = undefined,
    norm: T = undefined,
    pred_codebook: T = undefined,
    succ_codebook: T = undefined,
    sel_proj: graph.QLinear = undefined,
    mask_emb: T = undefined,
    win_mask: T = undefined,
    /// Sliding-window context KV cache: per layer `[1, n_kv_heads, kv_len, head_dim]` BF16, `kv_len <= window - 1`.
    ctx_k: [max_layers]?T = @splat(null),
    ctx_v: [max_layers]?T = @splat(null),
    /// Absolute sequence position of `ctx_k[..][:, :, 0, :]`.
    base_pos: u64 = 0,
    /// Number of valid cached context positions (`0 .. cfg.maxCtx()`).
    kv_len: u32 = 0,
    kernels: MetalKernels = .{},
    counts: mtp_mod.Counts = .{},
    policy: Policy = .{},
    measured_bytes: u64 = 0,

    pub fn maxDrafts(self: *const Lane) u32 {
        return self.block_size - 1;
    }

    pub fn taps(self: *const Lane) []const u32 {
        return self.cfg.taps();
    }

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        g: *G,
        dir: []const u8,
        trunk: *const glm.Config,
        tw: *const graph.Weights,
        block_override: ?u32,
        bits: u32,
        mode: sdk.acceptance.Mode,
        nocache: bool,
        diag: ?*Diag,
    ) !*Lane {
        const f = try facts(gpa, io, dir, trunk, bits, block_override, diag);
        const eff_block = if (block_override) |b| @min(b, f.cfg.block_size) else f.cfg.block_size;

        const wpath = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, weights_file }, 0);
        defer gpa.free(wpath);

        const self = try gpa.create(Lane);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .cfg = f.cfg,
            .block_size = eff_block,
            .bits = bits,
            .mode = mode,
            .policy = Policy.init(bits),
        };
        errdefer self.deinit(g);

        self.layers = try gpa.alloc(Layer, self.cfg.n_layers);

        _ = mlx.mlx_clear_cache();
        var active0: usize = 0;
        _ = mlx.mlx_get_active_memory(&active0);

        {
            var w = sdk.Weights.init(gpa);
            defer w.deinit();
            const cpu = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cpu);
            try sdk.loader.file(gpa, &w, wpath.ptr, cpu, .{ .nocache = nocache });

            const m0 = g.mark();
            defer g.resetTo(m0);

            // Root weights.
            self.fc = try self.takeLinear(g, &w, "fc.weight", bits, diag);
            self.hidden_norm = try self.takeTensor(g, &w, "hidden_norm.weight", diag);
            self.norm = try self.takeTensor(g, &w, "norm.weight", diag);
            self.pred_codebook = try self.takeTensor(g, &w, "candidate_selector.predecessor_codebook", diag);
            self.succ_codebook = try self.takeTensor(g, &w, "candidate_selector.successor_codebook", diag);
            self.sel_proj = try self.takeLinear(g, &w, "candidate_selector.hidden_projection.weight", 0, diag);

            // Precompute mask embedding [1, 1, hidden] in drafter norm dtype.
            {
                const ml = g.mark();
                defer g.resetTo(ml);
                const raw_mask = try graph.embed(g, tw, &.{self.cfg.mask_token_id});
                const m3 = try g.reshape(try g.astype(raw_mask, g.dtypeOf(self.norm)), &.{ 1, 1, @intCast(self.cfg.hidden_size) });
                try g.evalAll(&.{m3});
                self.mask_emb = try self.keepOwned(g, m3);
            }

            // Precompute full sliding-window additive mask [block, maxCtx + block].
            {
                const ml = g.mark();
                defer g.resetTo(ml);
                const wm = try self.buildWindowMask(g, self.cfg.maxCtx(), eff_block);
                try g.evalAll(&.{wm});
                self.win_mask = try self.keepOwned(g, wm);
            }

            // Per-layer weights: quantize & fuse qkv / kv / gate_up, dropping raw BF16 sources immediately per layer.
            var nb: [128]u8 = undefined;
            for (self.layers, 0..) |*L, i| {
                const ml = g.mark();
                defer g.resetTo(ml);
                const S = struct {
                    fn fmt(buf: *[128]u8, idx: usize, rest: []const u8) []const u8 {
                        return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ idx, rest }) catch unreachable;
                    }
                };
                L.in_norm = try self.takeTensor(g, &w, S.fmt(&nb, i, "input_layernorm.weight"), diag);
                L.post_norm = try self.takeTensor(g, &w, S.fmt(&nb, i, "post_attention_layernorm.weight"), diag);
                L.q_norm = try self.takeTensor(g, &w, S.fmt(&nb, i, "self_attn.q_norm.weight"), diag);
                L.k_norm = try self.takeTensor(g, &w, S.fmt(&nb, i, "self_attn.k_norm.weight"), diag);
                L.attn = .{
                    .base = try self.takeTensor(g, &w, S.fmt(&nb, i, "attention_conv.base_kernel"), diag),
                    .proj = try self.takeLinear(g, &w, S.fmt(&nb, i, "attention_conv.kernel_projection.weight"), 0, diag),
                };
                L.mlp = .{
                    .base = try self.takeTensor(g, &w, S.fmt(&nb, i, "mlp_conv.base_kernel"), diag),
                    .proj = try self.takeLinear(g, &w, S.fmt(&nb, i, "mlp_conv.kernel_projection.weight"), 0, diag),
                };

                const q_tmp = try loadQuantTemp(g, &w, S.fmt(&nb, i, "self_attn.q_proj.weight"), bits, diag);
                const k_tmp = try loadQuantTemp(g, &w, S.fmt(&nb, i, "self_attn.k_proj.weight"), bits, diag);
                const v_tmp = try loadQuantTemp(g, &w, S.fmt(&nb, i, "self_attn.v_proj.weight"), bits, diag);
                L.qkv = try self.fuseAndKeep(g, &.{ q_tmp, k_tmp, v_tmp });
                L.kv = try self.fuseAndKeep(g, &.{ k_tmp, v_tmp });
                L.o = try self.takeLinear(g, &w, S.fmt(&nb, i, "self_attn.o_proj.weight"), bits, diag);

                const gate_tmp = try loadQuantTemp(g, &w, S.fmt(&nb, i, "mlp.gate_proj.weight"), bits, diag);
                const up_tmp = try loadQuantTemp(g, &w, S.fmt(&nb, i, "mlp.up_proj.weight"), bits, diag);
                L.gate_up = try self.fuseAndKeep(g, &.{ gate_tmp, up_tmp });
                L.down = try self.takeLinear(g, &w, S.fmt(&nb, i, "mlp.down_proj.weight"), bits, diag);
                g.resetTo(ml);
                g.clearCache();
            }
        }

        _ = mlx.mlx_synchronize(g.s);
        _ = mlx.mlx_clear_cache();
        var active1: usize = 0;
        _ = mlx.mlx_get_active_memory(&active1);
        self.measured_bytes = active1 -| active0;
        self.warmup(g, tw) catch |e| log.warn("glm_moe_dsa: dflash2 warmup skipped ({s})\n", .{@errorName(e)});
        return self;
    }

    /// Pre-compile all DFlash2 Metal pipelines (conv, top16, unmasked + masked SDPA, trim-concat, projections) at
    /// load time so the very first request has zero JIT compile stall. Resets KV and clears cache afterward.
    fn warmup(self: *Lane, g: *G, tw: *const graph.Weights) !void {
        if (!mlx.streamIsGpu(g.s)) return;
        const m0 = g.mark();
        defer {
            self.resetKv(g);
            g.resetTo(m0);
            _ = mlx.mlx_synchronize(g.s);
            g.clearCache();
        }
        const dt = g.dtypeOf(self.norm);
        const h_dim: c_int = @intCast(self.cfg.hidden_size);
        var caps2: [max_taps]T = undefined;
        var caps1: [max_taps]T = undefined;
        const zero_cap2 = try g.zeros(&.{ 2, h_dim }, dt);
        const zero_cap1 = try g.zeros(&.{ 1, h_dim }, dt);
        for (0..self.cfg.n_taps) |ti| {
            caps2[ti] = zero_cap2;
            caps1[ti] = zero_cap1;
        }
        try self.appendContext(g, caps2[0..self.cfg.n_taps], 0, true);

        // 1) Full unmasked draft + lm_head + selector pass (compiles conv, unmasked SDPA, qkv/o/mlp, lm_head, top16).
        var dummy_ids: [max_block_size]u32 = undefined;
        var dummy_conf: [max_block_size]f32 = undefined;
        _ = try self.draft(g, tw, 0, 2, self.maxDrafts(), &dummy_ids, &dummy_conf);

        // 2) Full-window (`kv_len == maxCtx`) trim-concat `appendContext` (rows=1 & 2) + masked `draft` (full & tail).
        const max_ctx = self.cfg.maxCtx();
        const zero_kv = try g.zeros(&.{ 1, @intCast(self.cfg.n_kv_heads), @intCast(max_ctx), @intCast(self.cfg.head_dim) }, dt);
        try g.evalAll(&.{zero_kv});
        self.resetKv(g);
        for (0..self.cfg.n_layers) |i| {
            self.ctx_k[i] = g.keep(zero_kv);
            self.ctx_v[i] = g.keep(zero_kv);
        }
        self.base_pos = 0;
        self.kv_len = max_ctx;
        try self.appendContext(g, caps2[0..self.cfg.n_taps], max_ctx, true);
        try self.appendContext(g, caps1[0..self.cfg.n_taps], max_ctx + 2, true);
        _ = try self.draft(g, tw, 0, max_ctx + 3, self.maxDrafts(), &dummy_ids, &dummy_conf);
        _ = try self.draft(g, tw, 0, max_ctx + 3, 1, &dummy_ids, &dummy_conf);
    }

    pub fn deinit(self: *Lane, g: *G) void {
        self.resetKv(g);
        self.kernels.deinit();
        for (self.owned.items) |a| g.release(a);
        self.owned.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    fn keepOwned(self: *Lane, g: *G, x: T) !T {
        const k = g.keep(x);
        errdefer g.release(k);
        try self.owned.append(self.gpa, k);
        return k;
    }

    fn takeTensor(self: *Lane, g: *G, w: *sdk.Weights, name: []const u8, diag: ?*Diag) !T {
        const raw = try w.need(name, diag, error.DflashTensorMissing, "not in DFlash2 weights");
        try g.evalAll(&.{raw});
        const kept = try self.keepOwned(g, raw);
        w.drop(name);
        return kept;
    }

    fn loadQuantTemp(g: *G, w: *sdk.Weights, name: []const u8, bits: u32, diag: ?*Diag) !graph.QLinear {
        const raw = try w.need(name, diag, error.DflashTensorMissing, "not in DFlash2 weights");
        const sh = g.shapeOf(raw);
        if (bits > 0 and sh.n == 2 and @mod(sh.dim(1), @as(c_int, glm.group_size)) == 0) {
            const parts = try ops.quantizeAffine(g, raw, glm.group_size, bits);
            try g.evalAll(&parts);
            w.drop(name);
            return .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = bits };
        }
        try g.evalAll(&.{raw});
        const kept_in_scope = try g.adopt(g.keep(raw));
        w.drop(name);
        return graph.QLinear.dense(kept_in_scope);
    }

    fn takeLinear(self: *Lane, g: *G, w: *sdk.Weights, name: []const u8, bits: u32, diag: ?*Diag) !graph.QLinear {
        const raw = try w.need(name, diag, error.DflashTensorMissing, "not in DFlash2 weights");
        const sh = g.shapeOf(raw);
        if (bits > 0 and sh.n == 2 and @mod(sh.dim(1), @as(c_int, glm.group_size)) == 0) {
            const parts = try ops.quantizeAffine(g, raw, glm.group_size, bits);
            try g.evalAll(&parts);
            w.drop(name);
            return .{
                .w = try self.keepOwned(g, parts[0]),
                .s = try self.keepOwned(g, parts[1]),
                .b = try self.keepOwned(g, parts[2]),
                .bits = bits,
            };
        }
        try g.evalAll(&.{raw});
        const kept = try self.keepOwned(g, raw);
        w.drop(name);
        return graph.QLinear.dense(kept);
    }

    fn fuseAndKeep(self: *Lane, g: *G, parts: []const graph.QLinear) !graph.QLinear {
        var ws: [3]T = undefined;
        var ss: [3]T = undefined;
        var bs: [3]T = undefined;
        const bits = parts[0].bits;
        for (parts, 0..) |p, i| {
            std.debug.assert(p.bits == bits);
            ws[i] = p.w;
            ss[i] = p.s;
            bs[i] = p.b;
        }
        const cw = try g.concat(ws[0..parts.len], 0);
        if (bits == 0) {
            try g.evalAll(&.{cw});
            return graph.QLinear.dense(try self.keepOwned(g, cw));
        }
        const cs = try g.concat(ss[0..parts.len], 0);
        const cb = try g.concat(bs[0..parts.len], 0);
        try g.evalAll(&.{ cw, cs, cb });
        return .{
            .w = try self.keepOwned(g, cw),
            .s = try self.keepOwned(g, cs),
            .b = try self.keepOwned(g, cb),
            .bits = bits,
        };
    }

    pub fn resetKv(self: *Lane, g: *G) void {
        for (0..self.cfg.n_layers) |i| {
            if (self.ctx_k[i]) |x| g.release(x);
            if (self.ctx_v[i]) |x| g.release(x);
            self.ctx_k[i] = null;
            self.ctx_v[i] = null;
        }
        self.base_pos = 0;
        self.kv_len = 0;
    }

    /// Prefix restore hook: NEVER shrinks the target's kept prefix `n` (guaranteeing 0 greedy diffs vs serial!).
    /// Keeps the overlapping slice of cached sliding context KV if `n` falls within `[base_pos + 1, base_pos + kv_len]`.
    pub fn keepFor(self: *Lane, g: *G, n: u64) void {
        if (self.kv_len == 0 or n <= self.base_pos or n > self.base_pos + self.kv_len) {
            self.resetKv(g);
            self.base_pos = n;
            return;
        }
        const keep: u32 = @intCast(n - self.base_pos);
        if (keep == self.kv_len) return;
        const m = g.mark();
        defer g.resetTo(m);
        var evals: [2 * max_layers]T = undefined;
        var ne: usize = 0;
        for (0..self.cfg.n_layers) |i| {
            const old_k = self.ctx_k[i].?;
            const old_v = self.ctx_v[i].?;
            const idx = g.arange(0, @floatFromInt(keep), 1, .uint32) catch {
                self.resetKv(g);
                self.base_pos = n;
                return;
            };
            const nk = g.keep(g.take(old_k, idx, 2) catch {
                self.resetKv(g);
                self.base_pos = n;
                return;
            });
            const nv = g.keep(g.take(old_v, idx, 2) catch {
                g.release(nk);
                self.resetKv(g);
                self.base_pos = n;
                return;
            });
            g.release(old_k);
            g.release(old_v);
            self.ctx_k[i] = nk;
            self.ctx_v[i] = nv;
            evals[ne] = nk;
            evals[ne + 1] = nv;
            ne += 2;
        }
        g.evalAll(evals[0..ne]) catch {};
        self.kv_len = keep;
    }

    pub fn kvAllocatedBytes(self: *const Lane, page: usize) u64 {
        if (self.kv_len == 0) return 0;
        const one = cache_mod.bufferBytes(@as(u64, self.cfg.n_kv_heads) * self.kv_len * self.cfg.head_dim * 2, page);
        return @as(u64, self.cfg.n_layers) * 2 * one;
    }

    /// Encode captured trunk hidden states `captures[0..n_taps]` (`[rows, hidden]` or `[1, rows, hidden]` BF16) at
    /// absolute positions `[first_pos, first_pos + rows)` and append them to the sliding context KV cache (capped at
    /// `sliding_window - 1`). When `sync` is true (prompt prefill), evaluates all KV buffers before returning; when
    /// false (decode round commit), schedules `asyncEval` so KV update overlaps host/SSE work with zero extra syncs.
    pub fn appendContext(self: *Lane, g: *G, captures: []const T, first_pos: u64, sync: bool) !void {
        std.debug.assert(captures.len == self.cfg.n_taps);
        const s0 = g.shapeOf(captures[0]);
        const total_rows: u32 = @intCast(if (s0.n == 3) s0.dim(1) else s0.dim(0));
        if (total_rows == 0) return;

        // If non-contiguous with existing cache, reset so KV always represents a clean contiguous suffix.
        if (self.kv_len > 0 and self.base_pos + self.kv_len != first_pos) {
            self.resetKv(g);
        }
        if (self.kv_len == 0) self.base_pos = first_pos;

        const max_ctx = self.cfg.maxCtx();
        // If this single append already exceeds `max_ctx`, skip rows that would immediately fall off the window.
        var start_row: u32 = 0;
        if (total_rows > max_ctx) {
            self.resetKv(g);
            start_row = total_rows - max_ctx;
            self.base_pos = first_pos + start_row;
        }

        var row_at = start_row;
        while (row_at < total_rows) {
            const chunk = @min(context_chunk_rows, total_rows - row_at);
            try self.appendContextChunk(g, captures, row_at, chunk, first_pos + row_at);
            row_at += chunk;
            if (sync or row_at < total_rows) {
                try self.evalKv(g, true);
            } else {
                try self.evalKv(g, false);
            }
        }
    }

    fn appendContextChunk(self: *Lane, g: *G, captures: []const T, row_lo: u32, rows: u32, pos: u64) !void {
        const m = g.mark();
        defer g.resetTo(m);
        const dt = g.dtypeOf(self.norm);
        const h: c_int = @intCast(self.cfg.hidden_size);
        const r: c_int = @intCast(rows);
        var parts: [max_taps]T = undefined;
        for (captures, 0..) |cap, ti| {
            const sc = g.shapeOf(cap);
            const full_rows: u32 = @intCast(if (sc.n == 3) sc.dim(1) else sc.dim(0));
            const sl = if (row_lo == 0 and rows == full_rows)
                cap
            else if (sc.n == 3)
                try sliceAxis(g, cap, 1, @intCast(row_lo), @intCast(row_lo + rows))
            else
                try sliceAxis(g, cap, 0, @intCast(row_lo), @intCast(row_lo + rows));
            parts[ti] = try g.astype(try g.reshape(sl, &.{ 1, r, h }), dt);
        }
        const cat = try g.concat(parts[0..captures.len], 2);
        const ctx_h = try graph.rmsNorm(g, try fastProj(g, cat, self.fc), self.hidden_norm, self.cfg.rms_norm_eps);

        const kv_heads: c_int = @intCast(self.cfg.n_kv_heads);
        const hd: c_int = @intCast(self.cfg.head_dim);
        const kv_dim: c_int = kv_heads * hd;
        const max_ctx: u32 = self.cfg.maxCtx();
        const new_total: u32 = self.kv_len + rows;
        const trim: c_int = if (new_total > max_ctx) @intCast(new_total - max_ctx) else 0;
        const final_len: u32 = @min(new_total, max_ctx);

        for (self.layers, 0..) |*L, i| {
            const ml = g.mark();
            defer g.resetTo(ml);
            const kv_out = try fastProj(g, ctx_h, L.kv);
            const k_raw = try sliceAxis(g, kv_out, 2, 0, kv_dim);
            const v_raw = try sliceAxis(g, kv_out, 2, kv_dim, 2 * kv_dim);
            const k_normed = try graph.rmsNorm(g, try g.reshape(k_raw, &.{ 1, r, kv_heads, hd }), L.k_norm, self.cfg.rms_norm_eps);
            const k_t = try g.transposeAxes(k_normed, &.{ 0, 2, 1, 3 });
            var k_new = try ropeApply(g, k_t, self.cfg.head_dim, self.cfg.rope_traditional, self.cfg.rope_theta, @intCast(pos));
            var v_new = try g.transposeAxes(try g.reshape(v_raw, &.{ 1, r, kv_heads, hd }), &.{ 0, 2, 1, 3 });

            if (self.ctx_k[i]) |old_k| {
                const old_v = self.ctx_v[i].?;
                if (trim > 0) {
                    // Slice off oldest rows BEFORE concat so concat produces a fresh contiguous `[1, kv_heads, max_ctx, hd]` buffer!
                    const kept_old_k = try sliceAxis(g, old_k, 2, trim, @intCast(self.kv_len));
                    const kept_old_v = try sliceAxis(g, old_v, 2, trim, @intCast(self.kv_len));
                    k_new = try g.concat(&.{ kept_old_k, k_new }, 2);
                    v_new = try g.concat(&.{ kept_old_v, v_new }, 2);
                } else {
                    k_new = try g.concat(&.{ old_k, k_new }, 2);
                    v_new = try g.concat(&.{ old_v, v_new }, 2);
                }
                g.release(old_k);
                g.release(old_v);
            }
            self.ctx_k[i] = g.keep(k_new);
            self.ctx_v[i] = g.keep(v_new);
        }
        if (trim > 0) self.base_pos += @intCast(trim);
        self.kv_len = final_len;
    }

    fn evalKv(self: *Lane, g: *G, sync: bool) !void {
        if (self.kv_len == 0) return;
        var xs: [2 * max_layers]T = undefined;
        var n: usize = 0;
        for (0..self.cfg.n_layers) |i| {
            if (self.ctx_k[i]) |k| {
                xs[n] = k;
                n += 1;
            }
            if (self.ctx_v[i]) |v| {
                xs[n] = v;
                n += 1;
            }
        }
        if (n == 0) return;
        if (sync) try g.evalAll(xs[0..n]) else try g.asyncEval(xs[0..n]);
    }

    fn buildWindowMask(self: *const Lane, g: *G, n_ctx: u32, bs: u32) !T {
        const total: usize = @as(usize, n_ctx) + bs;
        const bits = try self.gpa.alloc(f32, @as(usize, bs) * total);
        defer self.gpa.free(bits);
        for (0..bs) |j| {
            for (0..total) |i| {
                const is_ctx = i < n_ctx;
                const visible = !is_ctx or (@as(usize, n_ctx) + j - i < self.cfg.sliding_window);
                bits[j * total + i] = if (visible) 0.0 else -std.math.inf(f32);
            }
        }
        const f = try g.hostArray(std.mem.sliceAsBytes(bits), &.{ @intCast(bs), @intCast(total) }, .float32);
        return g.astype(f, g.dtypeOf(self.norm));
    }

    fn dynConv(self: *Lane, g: *G, x: T, dyn: T, base: T, res: T, comptime stage: c_int) !T {
        const dt = g.dtypeOf(x);
        const ks: c_int = @intCast(self.cfg.conv_kernel_size);
        const h: c_int = @intCast(self.cfg.hidden_size);
        const groups: c_int = @intCast(self.cfg.hidden_size / self.cfg.conv_group_size);
        const sh = g.shapeOf(x);
        const b = sh.dim(0);
        const l = sh.dim(1);
        if (mlx.streamIsGpu(g.s) and (dt == .bfloat16 or dt == .float16 or dt == .float32) and g.dtypeOf(dyn) == dt and g.dtypeOf(res) == dt) {
            const kern = try self.kernels.getConv();
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            const out_sh = [_]c_int{ b, l, h };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, 3, dt));
            const total = b * l * h;
            const grid = @divTrunc(total + 63, 64) * 64;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "BT", g.dtypeOf(base)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(self.cfg.conv_group_size)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KT", ks));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STAGE", stage));
            const in_arr = [_]mlx.mlx_array{ x, dyn, base, res };
            const iv = mlx.mlx_vector_array_new_data(&in_arr, in_arr.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
            return g.adopt(out);
        }
        const b_stage = try g.reshape(try sliceAxis(g, base, 0, stage, stage + 1), &.{ ks, h });
        const d_stage = try g.reshape(try sliceAxis(g, dyn, 2, stage, stage + 1), &.{ b, l, ks, groups });
        const y = try groupedConvRef(g, x, d_stage, b_stage, self.cfg.conv_group_size);
        return if (stage == 1) g.add(res, y) else y;
    }

    fn convPrepare(self: *Lane, g: *G, c: *const Conv, x: T) !struct { out: T, dyn: T } {
        const dt = g.dtypeOf(x);
        const sh = g.shapeOf(x);
        const ks: c_int = @intCast(self.cfg.conv_kernel_size);
        const groups: c_int = @intCast(self.cfg.hidden_size / self.cfg.conv_group_size);
        const dyn_raw = try fastProj(g, x, c.proj);
        const dyn = try g.reshape(try g.astype(dyn_raw, dt), &.{ sh.dim(0), sh.dim(1), 2, ks, groups });
        const out = try self.dynConv(g, x, dyn, c.base, x, 0);
        return .{ .out = out, .dyn = dyn };
    }

    /// Run the 6 DFlash2 layers on `noise [1, bs, hidden]` at `anchor_pos`, returning final-normed `[1, bs, hidden]`.
    pub fn blockForward(self: *Lane, g: *G, noise: T, anchor_pos: u32) !T {
        const cfg = &self.cfg;
        const dt = g.dtypeOf(self.norm);
        const bs: u32 = @intCast(g.shapeOf(noise).dim(1));
        const bs_i: c_int = @intCast(bs);
        const n_ctx = self.kv_len;
        const mask: ?T = if (n_ctx + bs > cfg.sliding_window)
            (if (n_ctx == cfg.maxCtx() and bs == self.block_size) self.win_mask else try self.buildWindowMask(g, n_ctx, bs))
        else
            null;
        const q_heads: c_int = @intCast(cfg.n_heads);
        const kv_heads: c_int = @intCast(cfg.n_kv_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const q_dim: c_int = q_heads * hd;
        const kv_dim: c_int = kv_heads * hd;
        const inter: c_int = @intCast(cfg.intermediate_size);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

        var h = try g.astype(noise, dt);
        for (self.layers, 0..) |*L, i| {
            const x = try graph.rmsNorm(g, h, L.in_norm, cfg.rms_norm_eps);
            const prep = try self.convPrepare(g, &L.attn, x);
            const qkv = try fastProj(g, prep.out, L.qkv);
            const q_raw = try sliceAxis(g, qkv, 2, 0, q_dim);
            const kb_raw = try sliceAxis(g, qkv, 2, q_dim, q_dim + kv_dim);
            const vb_raw = try sliceAxis(g, qkv, 2, q_dim + kv_dim, q_dim + 2 * kv_dim);

            const q_n = try graph.rmsNorm(g, try g.reshape(q_raw, &.{ 1, bs_i, q_heads, hd }), L.q_norm, cfg.rms_norm_eps);
            const q = try ropeApply(g, try g.transposeAxes(q_n, &.{ 0, 2, 1, 3 }), cfg.head_dim, cfg.rope_traditional, cfg.rope_theta, anchor_pos);
            const kb_n = try graph.rmsNorm(g, try g.reshape(kb_raw, &.{ 1, bs_i, kv_heads, hd }), L.k_norm, cfg.rms_norm_eps);
            const kb = try ropeApply(g, try g.transposeAxes(kb_n, &.{ 0, 2, 1, 3 }), cfg.head_dim, cfg.rope_traditional, cfg.rope_theta, anchor_pos);
            const vb = try g.transposeAxes(try g.reshape(vb_raw, &.{ 1, bs_i, kv_heads, hd }), &.{ 0, 2, 1, 3 });

            const keys = if (self.ctx_k[i]) |ck| try g.concat(&.{ ck, kb }, 2) else kb;
            const vals = if (self.ctx_v[i]) |cv| try g.concat(&.{ cv, vb }, 2) else vb;
            const attn = try sdpaOpt(g, q, keys, vals, scale, mask);
            const read = try g.reshape(try g.transposeAxes(attn, &.{ 0, 2, 1, 3 }), &.{ 1, bs_i, q_dim });
            const o_out = try fastProj(g, read, L.o);
            const mid = try self.dynConv(g, o_out, prep.dyn, L.attn.base, h, 1);

            const y = try graph.rmsNorm(g, mid, L.post_norm, cfg.rms_norm_eps);
            const prep2 = try self.convPrepare(g, &L.mlp, y);
            const gu = try fastProj(g, prep2.out, L.gate_up);
            const act = try g.mul(try g.silu(try sliceAxis(g, gu, 2, 0, inter)), try sliceAxis(g, gu, 2, inter, 2 * inter));
            const mlp_out = try fastProj(g, act, L.down);
            h = try self.dynConv(g, mlp_out, prep2.dyn, L.mlp.base, mid, 1);
        }
        return graph.rmsNorm(g, h, self.norm, cfg.rms_norm_eps);
    }

    /// Top-K candidates `[r, K]` int32 and raw logits `[r, K]` float32 from `logits [r, >= vocab]`.
    pub fn topCandidates(self: *Lane, g: *G, logits: T, vocab: u32) ![2]T {
        const sh = g.shapeOf(logits);
        const r = sh.dim(0);
        const stride = sh.dim(1);
        const k: c_int = @intCast(self.cfg.selector_top_k);
        const dt = g.dtypeOf(logits);
        if (mlx.streamIsGpu(g.s) and k <= 32 and vocab >= self.cfg.selector_top_k and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
            const shards: c_int = 16;
            const k_shard = try self.kernels.getTopShard();
            const cfg1 = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg1);
            const sh_p = [_]c_int{ r, shards, k };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg1, &sh_p, 3, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg1, &sh_p, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg1, shards * 256, r, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg1, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg1, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "V", @intCast(vocab)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "STRIDE", stride));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "SHARDS", shards));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "K", k));
            const iv1 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{logits}, 1);
            defer _ = mlx.mlx_vector_array_free(iv1);
            var ov1 = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov1);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, k_shard, iv1, cfg1, g.s));
            var pids = mlx.mlx_array_new();
            var pvals = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&pids, ov1, 0));
            try mlx.check(mlx.mlx_vector_array_get(&pvals, ov1, 1));
            const pids_t = try g.adopt(pids);
            const pvals_t = try g.adopt(pvals);

            const k_merge = try self.kernels.getTopMerge();
            const cfg2 = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg2);
            const sh_m = [_]c_int{ r, k };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg2, &sh_m, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg2, &sh_m, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg2, 32, r, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg2, 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "SHARDS", shards));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "K", k));
            const iv2 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ pids_t, pvals_t }, 2);
            defer _ = mlx.mlx_vector_array_free(iv2);
            var ov2 = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov2);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, k_merge, iv2, cfg2, g.s));
            var ids = mlx.mlx_array_new();
            var vals = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&ids, ov2, 0));
            try mlx.check(mlx.mlx_vector_array_get(&vals, ov2, 1));
            return .{ try g.adopt(ids), try g.adopt(vals) };
        }
        const f = try g.astype(logits, .float32);
        const lv = if (stride == @as(c_int, @intCast(vocab))) f else try sliceAxis(g, f, 1, 0, @intCast(vocab));
        const v_i: c_int = @intCast(vocab);
        const cands = try sliceAxis(g, try g.argpartition(lv, v_i - k, 1), 1, v_i - k, v_i);
        return .{ try g.astype(cands, .int32), try g.takeAlongAxis(lv, cands, 1) };
    }

    /// Pairwise greedy candidate selection over `rows [r, hidden]` and `logits [r, vocab]` starting from `t1`:
    /// batches all pairwise edge matmuls in one GPU pass (ZERO sequential loop launches!), evaluates `{cands, unary,
    /// e0, e_rest}` in ONE `evalAll`, and traces the exact greedy path + softmax confidence share in <1 us on host.
    pub fn selectGreedy(self: *Lane, g: *G, t1: u32, rows: T, logits: T, out: []u32, conf_out: ?[]f32) !void {
        const r: usize = @intCast(g.shapeOf(rows).dim(0));
        const k: usize = self.cfg.selector_top_k;
        const rank: c_int = @intCast(self.cfg.selector_rank);
        std.debug.assert(r >= 1 and r <= max_block_size - 1 and out.len >= r);

        const top = try self.topCandidates(g, logits, self.cfg.vocab_size);
        const cands = top[0]; // [r, k] int32
        const unary = top[1]; // [r, k] float32

        const proj = try fastProj(g, rows, self.sel_proj); // [r, rank] bf16
        const succ = try g.take(self.succ_codebook, cands, 0); // [r, k, rank] bf16
        const t1_arr = try g.hostArray(std.mem.sliceAsBytes(&[_]i32{@intCast(t1)}), &.{1}, .int32);
        const p0 = try g.take(self.pred_codebook, t1_arr, 0); // [1, rank] bf16
        const q0 = try g.mul(p0, try sliceAxis(g, proj, 0, 0, 1)); // [1, rank] bf16
        const s0 = try g.reshape(try sliceAxis(g, succ, 0, 0, 1), &.{ @intCast(k), rank });
        const e0 = try g.reshape(try g.matmul(try g.astype(q0, .float32), try g.transpose(try g.astype(s0, .float32))), &.{@intCast(k)});

        var e_rest: ?T = null;
        if (r > 1) {
            const prev_cands = try sliceAxis(g, cands, 0, 0, @intCast(r - 1)); // [r-1, k]
            const p_prev = try g.take(self.pred_codebook, prev_cands, 0); // [r-1, k, rank] bf16
            const pi = try g.expandDims(try sliceAxis(g, proj, 0, 1, @intCast(r)), 1); // [r-1, 1, rank] bf16
            const q_rest = try g.mul(p_prev, pi); // [r-1, k, rank] bf16
            const s_rest = try sliceAxis(g, succ, 0, 1, @intCast(r)); // [r-1, k, rank] bf16
            e_rest = try g.matmul(try g.astype(q_rest, .float32), try graph.swapLast(g, try g.astype(s_rest, .float32))); // [r-1, k, k] f32
        }

        if (e_rest) |er| {
            try g.evalAll(&.{ cands, unary, e0, er });
        } else {
            try g.evalAll(&.{ cands, unary, e0 });
        }

        var cands_host: [(max_block_size - 1) * max_top_k]i32 = undefined;
        var unary_host: [(max_block_size - 1) * max_top_k]f32 = undefined;
        var e0_host: [max_top_k]f32 = undefined;
        var er_host: [(max_block_size - 2) * max_top_k * max_top_k]f32 = undefined;

        try readEvaluatedI32(cands, cands_host[0 .. r * k]);
        try readEvaluatedF32(unary, unary_host[0 .. r * k]);
        try readEvaluatedF32(e0, e0_host[0..k]);
        if (e_rest) |er| try readEvaluatedF32(er, er_host[0 .. (r - 1) * k * k]);

        const cap = self.cfg.softcap;
        var step_scores: [max_top_k]f32 = undefined;
        var prev_idx: usize = 0;
        for (0..r) |step| {
            var best_j: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            var best_id: i32 = std.math.maxInt(i32);
            for (0..k) |j| {
                const edge = if (step == 0) e0_host[j] else er_host[((step - 1) * k + prev_idx) * k + j];
                var sc = unary_host[step * k + j] + edge;
                if (cap > 0) sc = cap * std.math.tanh(sc / cap);
                step_scores[j] = sc;
                const cid = cands_host[step * k + j];
                if (sc > best_s or (sc == best_s and cid < best_id)) {
                    best_s = sc;
                    best_j = j;
                    best_id = cid;
                }
            }
            if (conf_out) |co| {
                // `step_scores = unary + edge` sums two unnormalized logits; scale by 0.625 (T = 1.6) so softmax share
                // reflects true acceptance probability rather than double-counted sharpness (draft tokens unchanged).
                var sum_exp: f32 = 0.0;
                for (step_scores[0..k]) |sc| sum_exp += @exp((sc - best_s) * 0.625);
                co[step] = if (sum_exp > 0.0 and std.math.isFinite(sum_exp)) 1.0 / sum_exp else 0.0;
            }
            prev_idx = best_j;
            out[step] = @intCast(best_id);
        }
    }

    /// Draft `max_d` (`1 .. block_size - 1`) speculative tokens after committed token `t1` at `anchor_pos`
    /// in a SINGLE block forward + LM head + pairwise selector pass, optionally writing per-position softmax
    /// confidence shares into `conf_out`.
    pub fn draft(self: *Lane, g: *G, tw: *const graph.Weights, t1: u32, anchor_pos: u32, max_d: u32, out: []u32, conf_out: ?[]f32) !u32 {
        const d = @min(max_d, self.maxDrafts());
        if (d == 0) return 0;
        std.debug.assert(out.len >= d);
        const m0 = g.mark();
        defer g.resetTo(m0);

        const dt = g.dtypeOf(self.norm);
        const h_dim: c_int = @intCast(self.cfg.hidden_size);
        const anchor = try g.reshape(try g.astype(try graph.embed(g, tw, &.{t1}), dt), &.{ 1, 1, h_dim });
        const masks = try g.broadcastTo(self.mask_emb, &.{ 1, @intCast(d), h_dim });
        const noise = try g.concat(&.{ anchor, masks }, 1); // [1, 1 + d, hidden]

        const blk_hidden = try self.blockForward(g, noise, anchor_pos); // [1, 1 + d, hidden]
        const rows = try g.reshape(try sliceAxis(g, blk_hidden, 1, 1, @intCast(1 + d)), &.{ @intCast(d), h_dim });
        const logits = try fastProj(g, rows, tw.lm_head); // [d, vocab]
        try self.selectGreedy(g, t1, rows, logits, out[0..d], if (conf_out) |co| co[0..d] else null);
        return d;
    }

    pub fn line(self: *const Lane) Line {
        return .{
            .block_size = self.block_size,
            .bits = self.bits,
            .mode = sdk.acceptance.name(self.mode),
            .c = self.counts,
            .rows_hist = self.policy.rows_hist,
            .pos_reached = self.policy.pos_reached,
            .pos_accepted = self.policy.pos_accepted,
        };
    }
};

// ── Unit tests ──

const testing = std.testing;

test "glm dflash2: config parser validates real GLM-5.3-DFlash2 JSON and refuses bad shapes" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const trunk_json = try glm.testConfigJson(testing.allocator, "");
    defer testing.allocator.free(trunk_json);
    var trunk = try glm.Config.parse(testing.allocator, trunk_json, &glm.glm53, null);
    defer trunk.deinit(testing.allocator);

    const valid =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "conv_group_size": 16,
        \\    "conv_kernel_size": 2,
        \\    "mask_token_id": 154856,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "target_layer_ids": [5, 19, 33, 47, 61, 75]
        \\  },
        \\  "head_dim": 128,
        \\  "hidden_size": 6144,
        \\  "intermediate_size": 12288,
        \\  "is_causal": false,
        \\  "num_attention_heads": 64,
        \\  "num_hidden_layers": 6,
        \\  "num_key_value_heads": 8,
        \\  "rms_norm_eps": 1e-05,
        \\  "rope_parameters": { "rope_theta": 1000000, "rope_type": "default" },
        \\  "rope_traditional": false,
        \\  "sliding_window": 2048,
        \\  "vocab_size": 154880
        \\}
    ;
    const cfg = try Config.parse(testing.allocator, valid, &trunk, null);
    try testing.expectEqual(@as(u32, 8), cfg.block_size);
    try testing.expectEqual(@as(u32, 154856), cfg.mask_token_id);
    try testing.expectEqual(@as(u32, 6), cfg.n_layers);
    try testing.expectEqual(@as(f32, 1_000_000.0), cfg.rope_theta);
    try testing.expect(!cfg.rope_traditional);
    try testing.expectEqualSlices(u32, &.{ 5, 19, 33, 47, 61, 75 }, cfg.taps());

    const bad_causal = try std.mem.replaceOwned(u8, testing.allocator, valid, "\"is_causal\": false", "\"is_causal\": true");
    defer testing.allocator.free(bad_causal);
    try testing.expectError(error.DflashConfig, Config.parse(testing.allocator, bad_causal, &trunk, null));

    const bad_order = try std.mem.replaceOwned(u8, testing.allocator, valid, "[5, 19, 33, 47, 61, 75]", "[5, 33, 19, 47, 61, 75]");
    defer testing.allocator.free(bad_order);
    try testing.expectError(error.DflashConfig, Config.parse(testing.allocator, bad_order, &trunk, null));
}

test "glm dflash2: GPU Metal kernels (dynConv stage 0/1 and sharded top16) match exact reference" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try G.init(testing.allocator, s);
    defer g.deinit();

    var ln: Lane = .{
        .gpa = testing.allocator,
        .cfg = .{
            .hidden_size = 64,
            .intermediate_size = 128,
            .n_layers = 1,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 16,
            .vocab_size = 4096,
            .rms_norm_eps = 1e-5,
            .rope_theta = 1e6,
            .rope_traditional = false,
            .sliding_window = 64,
            .block_size = 8,
            .mask_token_id = 1,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 16,
            .selector_top_k = 16,
        },
        .block_size = 8,
        .bits = 0,
        .mode = .exact,
    };
    defer ln.kernels.deinit();

    var prng = std.Random.DefaultPrng.init(0xdf1a52);
    const r = prng.random();
    const x_f = try testing.allocator.alloc(f32, 8 * 64);
    defer testing.allocator.free(x_f);
    const res_f = try testing.allocator.alloc(f32, 8 * 64);
    defer testing.allocator.free(res_f);
    const dyn_f = try testing.allocator.alloc(f32, 8 * 2 * 2 * 4);
    defer testing.allocator.free(dyn_f);
    const base_f = try testing.allocator.alloc(f32, 2 * 2 * 64);
    defer testing.allocator.free(base_f);
    for (x_f) |*v| v.* = (r.float(f32) * 2 - 1);
    for (res_f) |*v| v.* = (r.float(f32) * 2 - 1);
    for (dyn_f) |*v| v.* = (r.float(f32) * 2 - 1) * 0.2;
    for (base_f) |*v| v.* = 0.5 + (r.float(f32) * 2 - 1) * 0.3;

    const x = try g.astype(try g.hostArray(std.mem.sliceAsBytes(x_f), &.{ 1, 8, 64 }, .float32), .bfloat16);
    const res = try g.astype(try g.hostArray(std.mem.sliceAsBytes(res_f), &.{ 1, 8, 64 }, .float32), .bfloat16);
    const dyn = try g.astype(try g.hostArray(std.mem.sliceAsBytes(dyn_f), &.{ 1, 8, 2, 2, 4 }, .float32), .bfloat16);
    const base = try g.astype(try g.hostArray(std.mem.sliceAsBytes(base_f), &.{ 2, 2, 64 }, .float32), .bfloat16);

    const got0 = try ln.dynConv(&g, x, dyn, base, x, 0);
    const ref0 = try groupedConvRef(&g, x, try g.reshape(try sliceAxis(&g, dyn, 2, 0, 1), &.{ 1, 8, 2, 4 }), try g.reshape(try sliceAxis(&g, base, 0, 0, 1), &.{ 2, 64 }), 16);
    const got1 = try ln.dynConv(&g, x, dyn, base, res, 1);
    const ref1 = try g.add(res, try groupedConvRef(&g, x, try g.reshape(try sliceAxis(&g, dyn, 2, 1, 2), &.{ 1, 8, 2, 4 }), try g.reshape(try sliceAxis(&g, base, 0, 1, 2), &.{ 2, 64 }), 16));
    try g.evalAll(&.{ got0, ref0, got1, ref1 });

    var g0: [8 * 64]f32 = undefined;
    var r0: [8 * 64]f32 = undefined;
    var g1: [8 * 64]f32 = undefined;
    var r1: [8 * 64]f32 = undefined;
    _ = try g.hostF32(try g.astype(got0, .float32), &g0);
    _ = try g.hostF32(try g.astype(ref0, .float32), &r0);
    _ = try g.hostF32(try g.astype(got1, .float32), &g1);
    _ = try g.hostF32(try g.astype(ref1, .float32), &r1);
    for (g0, r0) |a_, b_| try testing.expect(@abs(a_ - b_) <= 0.02);
    for (g1, r1) |a_, b_| try testing.expect(@abs(a_ - b_) <= 0.02);

    // Top-16 GPU sharded kernel vs exact CPU sort on 7 x 4096 logits.
    const lg_f = try testing.allocator.alloc(f32, 7 * 4096);
    defer testing.allocator.free(lg_f);
    for (lg_f) |*v| v.* = (r.float(f32) * 2 - 1) * 10;
    const lg = try g.hostArray(std.mem.sliceAsBytes(lg_f), &.{ 7, 4096 }, .float32);
    const top = try ln.topCandidates(&g, lg, 4096);
    try g.evalAll(&.{ top[0], top[1] });
    var ids: [7 * 16]i32 = undefined;
    var vals: [7 * 16]f32 = undefined;
    try readEvaluatedI32(top[0], &ids);
    try readEvaluatedF32(top[1], &vals);
    for (0..7) |row| {
        const row_s = lg_f[row * 4096 ..][0..4096];
        var max_v: f32 = -std.math.inf(f32);
        var max_i: usize = 0;
        for (row_s, 0..) |v, j| if (v > max_v) {
            max_v = v;
            max_i = j;
        };
        try testing.expectEqual(@as(i32, @intCast(max_i)), ids[row * 16]);
        try testing.expectEqual(max_v, vals[row * 16]);
        for (1..16) |m| try testing.expect(vals[row * 16 + m - 1] >= vals[row * 16 + m]);
    }
}

test "glm dflash2: real-weight BF16 golden oracle parity (opt-in GLM53_DFLASH2_DIR + GLM53_DFLASH2_GOLDEN)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("GLM53_DFLASH2_DIR") orelse return error.SkipZigTest);
    const gjson_path = std.mem.span(std.c.getenv("GLM53_DFLASH2_GOLDEN") orelse return error.SkipZigTest);
    const gbin_path = std.mem.span(std.c.getenv("GLM53_DFLASH2_GOLDEN_BIN") orelse return error.SkipZigTest);

    const a = testing.allocator;
    const trunk_json = try glm.testConfigJson(a, "");
    defer a.free(trunk_json);
    var trunk = try glm.Config.parse(a, trunk_json, &glm.glm53, null);
    defer trunk.deinit(a);

    const gtext = try std.Io.Dir.cwd().readFileAlloc(testing.io, gjson_path, a, .limited(1 << 20));
    defer a.free(gtext);
    const gp = try std.json.parseFromSlice(std.json.Value, a, gtext, .{});
    defer gp.deinit();
    const go = gp.value.object;
    const n_ctx: u32 = @intCast(go.get("n_ctx").?.integer);
    const first_pos: u32 = @intCast(go.get("first_pos").?.integer);
    const anchor_pos: u32 = @intCast(go.get("anchor_pos").?.integer);
    const block: u32 = @intCast(go.get("block_size").?.integer);
    const anchor_id: u32 = @intCast(go.get("anchor_id").?.integer);

    const gbin = try std.Io.Dir.cwd().readFileAlloc(testing.io, gbin_path, a, .limited(64 << 20));
    defer a.free(gbin);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();

    // Dummy trunk embed & head (unused by blockForward/selectGreedy oracle test).
    var fake_tw: graph.Weights = undefined;
    const e_w = g.keep(try g.zeros(&.{ @intCast(trunk.vocab_size), @intCast(trunk.hidden_size / 8) }, .uint32));
    defer g.release(e_w);
    const e_s = g.keep(try g.zeros(&.{ @intCast(trunk.vocab_size), @intCast(trunk.hidden_size / 64) }, .bfloat16));
    defer g.release(e_s);
    const e_b = g.keep(try g.zeros(&.{ @intCast(trunk.vocab_size), @intCast(trunk.hidden_size / 64) }, .bfloat16));
    defer g.release(e_b);
    try g.evalAll(&.{ e_w, e_s, e_b });
    fake_tw.embed = .{ .w = e_w, .s = e_s, .b = e_b, .bits = 4 };
    fake_tw.lm_head = fake_tw.embed;
    fake_tw.norm = e_s;
    fake_tw.layers = &.{};

    var diag: Diag = .{};
    const f = facts(a, testing.io, dir, &trunk, 0, block, &diag) catch |e| {
        std.debug.print("GLM53-DFLASH2 facts failed ({s}): {s}\n", .{ @errorName(e), diag.message() });
        return e;
    };
    const ln = Lane.open(a, testing.io, &g, dir, &trunk, &fake_tw, block, 0, .exact, true, &diag) catch |e| {
        std.debug.print("GLM53-DFLASH2 open failed ({s}): {s}\n", .{ @errorName(e), diag.message() });
        return e;
    };
    defer ln.deinit(&g);
    std.debug.print("GLM53-DFLASH2 BF16 open: measured {d} B, billed {d} B (diff {d} B)\n", .{ ln.measured_bytes, f.resident_bytes, @as(i64, @intCast(f.resident_bytes)) - @as(i64, @intCast(ln.measured_bytes)) });
    try testing.expect(ln.measured_bytes <= f.resident_bytes);

    const h: usize = trunk.hidden_size;
    const n_taps = ln.cfg.n_taps;
    const cat_bytes = @as(usize, n_ctx) * n_taps * h * 2;
    const noise_bytes = @as(usize, block) * h * 2;
    const blk_bytes = @as(usize, block) * h * 2;
    try testing.expectEqual(cat_bytes + noise_bytes + blk_bytes, gbin.len);

    // Split cat_ctx [1, n_ctx, n_taps * h] into `n_taps` captures [n_ctx, h] and append to Lane KV.
    const cat_arr = try g.hostArray(gbin[0..cat_bytes], &.{ @intCast(n_ctx), @intCast(n_taps * h) }, .bfloat16);
    var caps: [max_taps]T = undefined;
    for (0..n_taps) |ti| {
        caps[ti] = try sliceAxis(&g, cat_arr, 1, @intCast(ti * h), @intCast((ti + 1) * h));
    }
    try ln.appendContext(&g, caps[0..n_taps], first_pos, true);

    const noise = try g.hostArray(gbin[cat_bytes..][0..noise_bytes], &.{ 1, @intCast(block), @intCast(h) }, .bfloat16);
    const blk_out = try ln.blockForward(&g, noise, anchor_pos);
    try g.evalAll(&.{blk_out});

    const got_f = try a.alloc(f32, block * h);
    defer a.free(got_f);
    _ = try g.hostF32(try g.astype(blk_out, .float32), got_f);

    const ref_arr = try g.hostArray(gbin[cat_bytes + noise_bytes ..][0..blk_bytes], &.{ @intCast(block), @intCast(h) }, .bfloat16);
    const ref_f = try a.alloc(f32, block * h);
    defer a.free(ref_f);
    _ = try g.hostF32(try g.astype(ref_arr, .float32), ref_f);

    var dot: f64 = 0;
    var n1: f64 = 0;
    var n2: f64 = 0;
    var max_abs: f32 = 0;
    for (got_f, ref_f) |x_, y_| {
        dot += @as(f64, x_) * y_;
        n1 += @as(f64, x_) * x_;
        n2 += @as(f64, y_) * y_;
        max_abs = @max(max_abs, @abs(x_ - y_));
    }
    const cos = dot / (@sqrt(n1) * @sqrt(n2));
    std.debug.print("GLM53-DFLASH2 golden parity: cosine={d:.6}, max_abs={d:.5}\n", .{ cos, max_abs });
    // 6-layer GLM-5.3-DFlash2 has large outlier channels (L0 h_rms ~11k, attn logits ~23), so even pure FP32 vs BF16
    // numpy on identical inputs yields cos ~0.928 (rows 1,2,5,6,7 > 0.98); require > 0.88 total & exact selector path.
    try testing.expect(cos > 0.88);

    // Build the golden sparse logits [block - 1, vocab] and check exact greedy selector path!
    const r: usize = block - 1;
    const vocab: usize = trunk.vocab_size;
    const lg_f = try a.alloc(f32, r * vocab);
    defer a.free(lg_f);
    @memset(lg_f, -100.0);
    const active_ids = go.get("active_ids").?.array.items;
    const active_logits = go.get("active_vals").?.array.items;
    for (0..r) |ri| {
        const row_ids = active_ids[ri].array.items;
        const row_vals = active_logits[ri].array.items;
        for (row_ids, row_vals) |id_v, val_v| {
            const tid: usize = @intCast(id_v.integer);
            const fv: f32 = switch (val_v) {
                .float => |fl| @floatCast(fl),
                .integer => |iv| @floatFromInt(iv),
                else => unreachable,
            };
            lg_f[ri * vocab + tid] = fv;
        }
    }
    const lg_t = try g.hostArray(std.mem.sliceAsBytes(lg_f), &.{ @intCast(r), @intCast(vocab) }, .float32);
    const rows_t = try g.reshape(try sliceAxis(&g, ref_arr, 0, 1, @intCast(block)), &.{ @intCast(r), @intCast(h) });
    var got_path: [7]u32 = undefined;
    var got_conf: [7]f32 = undefined;
    try ln.selectGreedy(&g, anchor_id, rows_t, lg_t, got_path[0..r], got_conf[0..r]);
    for (got_conf[0..r]) |c| try testing.expect(c > 0.0 and c <= 1.0);
    const want_path = go.get("path_ids").?.array.items;
    for (want_path, 0..) |wp, idx| {
        try testing.expectEqual(@as(u32, @intCast(wp.integer)), got_path[idx]);
    }
    std.debug.print("GLM53-DFLASH2 golden selector path MATCHED 7/7: {any}\n", .{got_path[0..r]});

    // Also verify load-time affine quant (8-bit and 4-bit) open cleanly under their billed resident sizes.
    inline for (.{ @as(u32, 8), @as(u32, 4) }) |qbits| {
        const fq = try facts(a, testing.io, dir, &trunk, qbits, block, &diag);
        const lq = try Lane.open(a, testing.io, &g, dir, &trunk, &fake_tw, block, qbits, .exact, true, &diag);
        defer lq.deinit(&g);
        std.debug.print("GLM53-DFLASH2 q{d} open: measured {d} B, billed {d} B (diff {d} B)\n", .{ qbits, lq.measured_bytes, fq.resident_bytes, @as(i64, @intCast(fq.resident_bytes)) - @as(i64, @intCast(lq.measured_bytes)) });
        try testing.expect(lq.measured_bytes <= fq.resident_bytes);
    }
}

test "glm dflash2: adaptive Policy chooseRows trims low-confidence tails and expands high-confidence bursts" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var pol = Policy.init(8);
    pol.beginRequest(8192);
    // Low confidence across the whole block -> plain 1-row verify (saves ~75 ms vs M=8!).
    try testing.expectEqual(@as(u32, 1), pol.chooseRows(&.{ 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15 }));
    // High confidence everywhere -> full M=8 verify.
    try testing.expectEqual(@as(u32, 8), pol.chooseRows(&.{ 0.999, 0.999, 0.999, 0.999, 0.999, 0.999, 0.999 }));
    // Confident prefix followed by uncertain token -> trims cleanly right before the cliff!
    const mid = pol.chooseRows(&.{ 0.999, 0.999, 0.999, 0.20, 0.999, 0.999, 0.999 });
    try testing.expectEqual(@as(u32, 4), mid);
    // Online calibration adapts to observations and persists smoothly across requests.
    const p_before = pol.calib.probability(0.75);
    for (0..25) |_| pol.calib.observe(0.75, false);
    try testing.expect(pol.calib.probability(0.75) < p_before - 0.35);
    // Long-context additive KV scan cost (`ctx_add_ms`) amortizes across verify rows at 120K/250K.
    pol.beginRequest(250_000);
    try testing.expect(pol.ctx_add_ms > 9.0);
    try testing.expect(pol.calib.probability(0.75) < p_before - 0.35);
}
