//! NemoChonk (Mistral Large 5) claims and config parse: Nano 95B (MXFP8 spine, score-space router bias,
//! unbounded GDP decay) and Flash 422B (BF16 spine, logit-space router bias, -20.0 GDP decay lower bound).
//! MLX-free (discovery runs it with no device).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const generation = @import("../../sdk/config/generation.zig");

pub const model_types = [_][]const u8{
    "nemochonk",
    "nemochonk_text",
    "mistral_large5",
    "mistral_large5_text",
};

pub const claims = sdk.claimsByType(&model_types);

pub const plugin = sdk.Plugin{
    .name = "nemochonk",
    .kind = .model,
    .claims = &model_types,
};

pub const max_blocks: usize = 128;

pub const FfnKind = enum(u8) { none, dense, moe };
pub const RouterBiasSpace = enum(u8) { score, logit };

pub const BlockSpec = struct {
    /// Sublayer index in `hybrid_layer_pattern` of this block's mixer (`layers.{sublayer_idx}.*`).
    sublayer_idx: u32 = 0,
    /// Sublayer index of this block's FFN: equals `sublayer_idx` for colocated shortcut MoE,
    /// `sublayer_idx + 1` for standalone dense FFN.
    ffn_sublayer_idx: u32 = 0,
    is_linear: bool = false,
    ffn: FfnKind = .none,
    is_sparse: bool = false,
    has_indexer: bool = false,
};

pub const QuantMode = enum(u8) { none, affine, nvfp4, mxfp4, mxfp8 };

pub const VisionConfig = struct {
    present: bool = false,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 30,
    num_attention_heads: u32 = 16,
    patch_size: u32 = 14,
    image_size: u32 = 1540,
    spatial_merge_size: u32 = 2,
    rope_theta: f32 = 10000.0,
    add_pre_mm_projector_layer_norm: bool = true,
    adapter_bias: bool = false,
    projector_gelu_tanh_approximate: bool = true,
    tower_bytes: u64 = 0,
};

pub const Config = struct {
    model_type: []const u8 = "nemochonk",
    weight_prefix: []const u8 = "",
    vocab_size: u32 = 262144,
    hidden_size: u32 = 3072,
    intermediate_size: u32 = 12288,
    num_sublayers: u32 = 0,
    num_blocks: u32 = 0,
    blocks: [max_blocks]BlockSpec = @splat(.{}),
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 256,
    max_position_embeddings: u64 = 1048576,
    rms_norm_eps: f32 = 1e-5,
    tie_word_embeddings: bool = false,
    unemb_logits_in_fp32: bool = true,
    clamp_scale: f32 = 16.0,

    // Wide residual
    num_residual_streams: u32 = 3,
    wide_residual_max_forget: f32 = 0.1,

    // GDP linear attention
    gdp_n_heads: u32 = 24,
    gdp_qk_head_dim: u32 = 128,
    gdp_v_head_dim: u32 = 64,
    gdp_conv_kernel_size: u32 = 4,
    gdp_num_householder: u32 = 3,
    gdp_has_decay_lower_bound: bool = false,
    gdp_decay_lower_bound: f32 = -20.0,

    // DSA sparse MQA
    dsa_topk: u32 = 2048,
    dsa_index_heads: u32 = 4,
    dsa_index_head_dim: u32 = 128,
    dsa_norm_eps: f32 = 1e-6,
    dsa_fp8_indexer: bool = true,
    dsa_fp8_kv_cache: bool = true,
    dsa_fp8_kv_cache_scale_floor: f32 = 0.0,
    dsa_fp8_indexer_q_amax_floor: f32 = 0.0,
    dsa_fp8_indexer_k_amax_floor: f32 = 0.0,

    // Latent shortcut MoE
    has_moe: bool = false,
    num_experts: u32 = 512,
    num_experts_per_tok: u32 = 10,
    moe_latent_size: u32 = 768,
    moe_intermediate_size: u32 = 4096,
    num_shared_experts: u32 = 1,
    routed_scale: f32 = 3.16,
    use_load_balancing_bias: bool = true,
    router_bias_space: RouterBiasSpace = .score,

    // Optional BG4v3 2-tier trellis MoE quantization for main trunk routed experts
    bg4_enabled: bool = false,
    bg4_rot_w1: u32 = 256,
    bg4_rot_w2: u32 = 256,

    // MTP speculative drafter
    has_mtp: bool = false,
    mtp_n_layers: u32 = 1,
    mtp_depth: u32 = 3,
    mtp_is_moe: bool = true,
    mtp_shortcut_moe: bool = false,
    mtp_dsa_topk: u32 = 2048,
    mtp_dsa_index_heads: u32 = 4,
    mtp_dsa_index_head_dim: u32 = 128,
    mtp_dsa_norm_eps: f32 = 1e-6,
    mtp_dsa_fp8_indexer: bool = true,
    mtp_dsa_fp8_kv_cache: bool = false,

    // Vision encoder configuration and placeholder metadata.
    vision: VisionConfig = .{},
    vision_configured: bool = false,
    image_token_id: u32 = 0,
    image_break_token_id: u32 = 0,
    image_end_token_id: u32 = 0,

    // Quantization defaults
    quant_bits: u32 = 0,
    quant_group_size: u32 = 32,
    quant_mode: QuantMode = .none,

    bos_token_id: i64 = 1,
    eos_token_ids: [abi.max_eos]u32 = blk: {
        var a: [abi.max_eos]u32 = @splat(0);
        a[0] = 2;
        break :blk a;
    },
    num_eos_tokens: u32 = 1,

    pub fn attnLayerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.blocks[0..c.num_blocks]) |b| if (!b.is_linear) {
            n += 1;
        };
        return n;
    }

    pub fn gdpLayerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.blocks[0..c.num_blocks]) |b| if (b.is_linear) {
            n += 1;
        };
        return n;
    }

    pub fn gdpConvDim(c: *const Config) u32 {
        const q_dim = c.gdp_n_heads * c.gdp_qk_head_dim;
        const k_dim = q_dim * c.gdp_num_householder;
        const v_dim = c.gdp_n_heads * c.gdp_num_householder * c.gdp_v_head_dim;
        return q_dim + k_dim + v_dim;
    }

    /// Dense bf16 KV + indexer-key bytes per token across all DSA attention blocks.
    pub fn kvBytesPerToken(c: *const Config) u64 {
        var total: u64 = 0;
        for (c.blocks[0..c.num_blocks]) |b| {
            if (b.is_linear) continue;
            const k_dim: u64 = c.head_dim + if (b.has_indexer) c.dsa_index_head_dim else 0;
            const v_dim: u64 = c.head_dim;
            total += @as(u64, c.num_key_value_heads) * (k_dim + v_dim) * 2;
        }
        return total;
    }

    /// Bytes for one full recurrent checkpoint across all GDP blocks (f32 state + bf16 conv state).
    pub fn ssmCheckpointBytes(c: *const Config) u64 {
        const gdp_n: u64 = c.gdpLayerCount();
        if (gdp_n == 0) return 0;
        const ssm_bytes: u64 = @as(u64, c.gdp_n_heads) * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
        const conv_rows: u64 = if (c.gdp_conv_kernel_size > 1) c.gdp_conv_kernel_size - 1 else 0;
        const conv_bytes: u64 = conv_rows * c.gdpConvDim() * 2;
        return gdp_n * (ssm_bytes + conv_bytes);
    }
};

const gpa = std.heap.c_allocator;

const ParseError = error{
    InvalidJson,
    InvalidConfigField,
    Unsupported,
    OutOfMemory,
};

fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn pickField(cfg: std.json.ObjectMap, root: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    return field(cfg, key) orelse field(root, key);
}

fn u32v(v: std.json.Value) ParseError!u32 {
    return switch (v) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfigField,
        else => error.InvalidConfigField,
    };
}

fn u64v(v: std.json.Value) ParseError!u64 {
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidConfigField,
        else => error.InvalidConfigField,
    };
}

fn f32v(v: std.json.Value) ParseError!f32 {
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => return error.InvalidConfigField,
    };
    if (!std.math.isFinite(x)) return error.InvalidConfigField;
    return @floatCast(x);
}

fn boolv(v: std.json.Value) ParseError!bool {
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidConfigField,
    };
}

fn strv(v: std.json.Value) ParseError![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.InvalidConfigField,
    };
}

fn objv(v: std.json.Value) ParseError!std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidConfigField,
    };
}

fn parseHybridPattern(c: *Config, pattern: []const u8) ParseError!void {
    if (pattern.len == 0) return error.InvalidConfigField;
    c.num_sublayers = @intCast(pattern.len);
    var n_blocks: usize = 0;
    for (pattern, 0..) |ch, i| {
        switch (ch) {
            'M', '*' => {
                if (n_blocks >= max_blocks) return error.Unsupported;
                c.blocks[n_blocks] = .{
                    .sublayer_idx = @intCast(i),
                    .ffn_sublayer_idx = @intCast(i),
                    .is_linear = ch == 'M',
                    .ffn = .none,
                    .is_sparse = ch == '*',
                    .has_indexer = ch == '*',
                };
                n_blocks += 1;
            },
            '-', 'E' => {
                if (n_blocks == 0 or c.blocks[n_blocks - 1].ffn != .none) return error.InvalidConfigField;
                c.blocks[n_blocks - 1].ffn = if (ch == 'E') .moe else .dense;
                c.blocks[n_blocks - 1].ffn_sublayer_idx = if (ch == 'E')
                    c.blocks[n_blocks - 1].sublayer_idx
                else
                    @intCast(i);
                if (ch == 'E') c.has_moe = true;
            },
            else => return error.InvalidConfigField,
        }
    }
    if (n_blocks == 0) return error.InvalidConfigField;
    c.num_blocks = @intCast(n_blocks);
}

fn parseExplicitLayerTypes(c: *Config, lts: []const std.json.Value, fts: []const std.json.Value) ParseError!void {
    if (lts.len == 0 or lts.len != fts.len or lts.len > max_blocks) return error.InvalidConfigField;
    c.num_blocks = @intCast(lts.len);
    c.num_sublayers = @intCast(lts.len);
    for (lts, fts, 0..) |ltv, ftv, i| {
        const lt = try strv(ltv);
        const ft = try strv(ftv);
        const is_linear = if (std.mem.eql(u8, lt, "linear_attention"))
            true
        else if (std.mem.eql(u8, lt, "full_attention"))
            false
        else
            return error.Unsupported;
        const ffn: FfnKind = if (std.mem.eql(u8, ft, "none"))
            .none
        else if (std.mem.eql(u8, ft, "dense"))
            .dense
        else if (std.mem.eql(u8, ft, "moe"))
            .moe
        else
            return error.Unsupported;
        if (ffn == .moe) c.has_moe = true;
        c.blocks[i] = .{
            .sublayer_idx = @intCast(i),
            .ffn_sublayer_idx = @intCast(i),
            .is_linear = is_linear,
            .ffn = ffn,
            .is_sparse = !is_linear,
            .has_indexer = !is_linear,
        };
    }
}

fn applySharingCsv(c: *Config, csv: []const u8, pattern: []const u8) ParseError!void {
    var tokens: [512][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        if (tok.len == 0) continue;
        if (count >= tokens.len) return error.Unsupported;
        tokens[count] = tok;
        count += 1;
    }
    if (count == 0) return error.InvalidConfigField;
    for (c.blocks[0..c.num_blocks]) |*b| {
        if (b.is_linear) {
            b.is_sparse = false;
            b.has_indexer = false;
            continue;
        }
        const idx: usize = if (pattern.len > 0) b.sublayer_idx % count else b.sublayer_idx % count;
        const mode = tokens[idx];
        if (std.mem.eql(u8, mode, "full")) {
            b.is_sparse = true;
            b.has_indexer = true;
        } else if (std.mem.eql(u8, mode, "shared")) {
            b.is_sparse = true;
            b.has_indexer = false;
        } else if (std.mem.eql(u8, mode, "off")) {
            b.is_sparse = false;
            b.has_indexer = false;
        } else {
            return error.Unsupported;
        }
    }
}

fn parseEos(c: *Config, v: std.json.Value) ParseError!void {
    switch (v) {
        .integer => {
            c.eos_token_ids[0] = try u32v(v);
            c.num_eos_tokens = 1;
        },
        .array => |arr| {
            var n: u32 = 0;
            for (arr.items) |item| {
                if (n >= abi.max_eos) break;
                c.eos_token_ids[n] = try u32v(item);
                n += 1;
            }
            if (n > 0) c.num_eos_tokens = n;
        },
        else => return error.InvalidConfigField,
    }
}

fn parseDsaObj(
    dsa: std.json.ObjectMap,
    topk: *u32,
    heads: *u32,
    head_dim: *u32,
    norm_eps: *f32,
    fp8_indexer: *bool,
    fp8_kv_cache: *bool,
    kv_scale_floor: ?*f32,
    q_amax_floor: ?*f32,
    k_amax_floor: ?*f32,
) ParseError!void {
    if (field(dsa, "topk")) |v| topk.* = try u32v(v);
    if (field(dsa, "n_heads")) |v| heads.* = try u32v(v);
    if (field(dsa, "head_dim")) |v| head_dim.* = try u32v(v);
    if (field(dsa, "norm_eps")) |v| norm_eps.* = try f32v(v);
    if (field(dsa, "fp8_indexer")) |v| fp8_indexer.* = try boolv(v);
    if (field(dsa, "fp8_kv_cache")) |v| fp8_kv_cache.* = try boolv(v);
    if (field(dsa, "rope_head_dim")) |v| if (try u32v(v) != 0) return error.Unsupported;
    if (field(dsa, "ssmax_scaling")) |v| if (try boolv(v)) return error.Unsupported;
    if (kv_scale_floor) |p| if (field(dsa, "fp8_kv_cache_scale_floor")) |v| {
        p.* = try f32v(v);
    };
    if (q_amax_floor) |p| if (field(dsa, "fp8_indexer_q_amax_floor")) |v| {
        p.* = try f32v(v);
    };
    if (k_amax_floor) |p| if (field(dsa, "fp8_indexer_k_amax_floor")) |v| {
        p.* = try f32v(v);
    };
}

fn parseBody(c: *Config, root: std.json.ObjectMap) ParseError!void {
    const cfg = if (field(root, "text_config")) |tc| try objv(tc) else root;

    if (field(root, "model_type")) |mt| {
        const s = try strv(mt);
        var ok = false;
        for (model_types) |t| if (std.mem.eql(u8, s, t)) {
            ok = true;
            break;
        };
        if (!ok) return error.Unsupported;
        c.model_type = if (std.mem.startsWith(u8, s, "mistral_large5")) "mistral_large5" else "nemochonk";
    } else return error.Unsupported;

    if (pickField(cfg, root, "vocab_size")) |v| c.vocab_size = try u32v(v);
    if (pickField(cfg, root, "hidden_size") orelse pickField(cfg, root, "dim")) |v| c.hidden_size = try u32v(v);
    if (pickField(cfg, root, "intermediate_size") orelse pickField(cfg, root, "hidden_dim")) |v| c.intermediate_size = try u32v(v);
    if (pickField(cfg, root, "num_attention_heads") orelse pickField(cfg, root, "n_heads")) |v| c.num_attention_heads = try u32v(v);
    if (pickField(cfg, root, "num_key_value_heads") orelse pickField(cfg, root, "n_kv_heads")) |v| c.num_key_value_heads = try u32v(v);
    if (pickField(cfg, root, "head_dim")) |v| c.head_dim = try u32v(v);
    if (pickField(cfg, root, "rms_norm_eps") orelse pickField(cfg, root, "norm_eps")) |v| c.rms_norm_eps = try f32v(v);
    if (pickField(cfg, root, "max_position_embeddings") orelse pickField(cfg, root, "max_seq_len")) |v| c.max_position_embeddings = try u64v(v);
    if (pickField(cfg, root, "tie_word_embeddings") orelse pickField(cfg, root, "tied_embeddings")) |v| c.tie_word_embeddings = try boolv(v);
    if (pickField(cfg, root, "unemb_logits_in_fp32")) |v| c.unemb_logits_in_fp32 = try boolv(v);
    if (pickField(cfg, root, "squared_relu_tanh_clamp_scale") orelse pickField(cfg, root, "activation_tanh_clamp_scale")) |v| c.clamp_scale = try f32v(v);
    if (pickField(cfg, root, "bos_token_id")) |v| c.bos_token_id = @intCast(try u32v(v));
    if (pickField(cfg, root, "eos_token_id")) |v| try parseEos(c, v);

    if (pickField(cfg, root, "nope")) |v| {
        if (!std.mem.eql(u8, try strv(v), "nope")) return error.Unsupported;
    }
    if (pickField(cfg, root, "ffn_type")) |v| {
        if (!std.mem.eql(u8, try strv(v), "squared_relu")) return error.Unsupported;
    }
    if (pickField(cfg, root, "softmax_tanh_gating")) |_| return error.Unsupported;

    // Layer pattern (Mistral hybrid_layer_pattern preferred; fallback to explicit layer_types/ffn_layer_types).
    var pattern_str: []const u8 = "";
    if (pickField(cfg, root, "hybrid_layer_pattern")) |pv| {
        pattern_str = try strv(pv);
        try parseHybridPattern(c, pattern_str);
        if (pickField(cfg, root, "n_layers")) |nl| {
            if (try u32v(nl) != c.num_sublayers) return error.InvalidConfigField;
        }
    } else if (pickField(cfg, root, "layer_types")) |ltv| {
        const ftv = pickField(cfg, root, "ffn_layer_types") orelse return error.InvalidConfigField;
        if (ltv != .array or ftv != .array) return error.InvalidConfigField;
        try parseExplicitLayerTypes(c, ltv.array.items, ftv.array.items);
    } else return error.InvalidConfigField;

    // Wide residual
    if (pickField(cfg, root, "residual")) |rv| {
        const res = try objv(rv);
        if (field(res, "wide_residual")) |wrv| {
            const wr = try objv(wrv);
            if (field(wr, "num_residuals")) |v| c.num_residual_streams = try u32v(v);
            if (field(wr, "wide_embedding")) |v| if (try boolv(v)) return error.Unsupported;
            if (field(wr, "retention")) |retv| {
                const ret = try objv(retv);
                if (field(ret, "max_forget")) |v| c.wide_residual_max_forget = try f32v(v);
            }
        }
    } else {
        if (pickField(cfg, root, "num_residual_streams")) |v| c.num_residual_streams = try u32v(v);
        if (pickField(cfg, root, "wide_residual_max_forget")) |v| c.wide_residual_max_forget = try f32v(v);
    }

    // GDP linear attention
    if (pickField(cfg, root, "gdp")) |gv| {
        const g = try objv(gv);
        if (field(g, "n_qk_heads")) |v| c.gdp_n_heads = try u32v(v);
        if (field(g, "n_v_heads")) |v| if (try u32v(v) != c.gdp_n_heads) return error.Unsupported;
        if (field(g, "qk_head_dim")) |v| c.gdp_qk_head_dim = try u32v(v);
        if (field(g, "v_head_dim")) |v| c.gdp_v_head_dim = try u32v(v);
        if (field(g, "conv_kernel_size")) |v| c.gdp_conv_kernel_size = try u32v(v);
        if (field(g, "num_householder")) |v| c.gdp_num_householder = try u32v(v);
        if (field(g, "output_gate")) |v| if (!std.mem.eql(u8, try strv(v), "mamba2")) return error.Unsupported;
        if (field(g, "decay")) |dv| {
            const d = try objv(dv);
            if (field(d, "activation")) |v| if (!std.mem.eql(u8, try strv(v), "softplus")) return error.Unsupported;
            if (field(d, "lower_bound")) |v| {
                c.gdp_has_decay_lower_bound = true;
                c.gdp_decay_lower_bound = try f32v(v);
            }
        } else if (field(g, "decay_lower_bound")) |v| {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = try f32v(v);
        }
    } else {
        if (pickField(cfg, root, "linear_num_key_heads")) |v| c.gdp_n_heads = try u32v(v);
        if (pickField(cfg, root, "linear_num_value_heads")) |v| if (try u32v(v) != c.gdp_n_heads) return error.Unsupported;
        if (pickField(cfg, root, "linear_key_head_dim")) |v| c.gdp_qk_head_dim = try u32v(v);
        if (pickField(cfg, root, "linear_value_head_dim")) |v| c.gdp_v_head_dim = try u32v(v);
        if (pickField(cfg, root, "linear_conv_kernel_dim")) |v| c.gdp_conv_kernel_size = try u32v(v);
        if (pickField(cfg, root, "linear_num_householder")) |v| c.gdp_num_householder = try u32v(v);
        if (pickField(cfg, root, "linear_decay_lower_bound")) |v| {
            c.gdp_has_decay_lower_bound = true;
            c.gdp_decay_lower_bound = try f32v(v);
        }
    }

    // DSA sparse MQA
    if (pickField(cfg, root, "dsa")) |dv| {
        const dsa = try objv(dv);
        try parseDsaObj(
            dsa,
            &c.dsa_topk,
            &c.dsa_index_heads,
            &c.dsa_index_head_dim,
            &c.dsa_norm_eps,
            &c.dsa_fp8_indexer,
            &c.dsa_fp8_kv_cache,
            &c.dsa_fp8_kv_cache_scale_floor,
            &c.dsa_fp8_indexer_q_amax_floor,
            &c.dsa_fp8_indexer_k_amax_floor,
        );
        if (field(dsa, "sharing")) |sv| try applySharingCsv(c, try strv(sv), pattern_str);
    } else {
        if (pickField(cfg, root, "index_topk")) |v| c.dsa_topk = try u32v(v);
        if (pickField(cfg, root, "index_n_heads")) |v| c.dsa_index_heads = try u32v(v);
        if (pickField(cfg, root, "index_head_dim")) |v| c.dsa_index_head_dim = try u32v(v);
        if (pickField(cfg, root, "indexer_norm_eps")) |v| c.dsa_norm_eps = try f32v(v);
        if (pickField(cfg, root, "dsa_fp8_indexer")) |v| c.dsa_fp8_indexer = try boolv(v);
        if (pickField(cfg, root, "dsa_fp8_kv_cache")) |v| c.dsa_fp8_kv_cache = try boolv(v);
        if (pickField(cfg, root, "index_topk_pattern")) |pv| {
            if (pv != .array or pv.array.items.len != c.num_blocks) return error.InvalidConfigField;
            for (pv.array.items, 0..) |item, i| {
                const s = try strv(item);
                if (std.mem.eql(u8, s, "F")) {
                    c.blocks[i].is_sparse = true;
                    c.blocks[i].has_indexer = true;
                } else if (std.mem.eql(u8, s, "S")) {
                    c.blocks[i].is_sparse = true;
                    c.blocks[i].has_indexer = false;
                } else {
                    c.blocks[i].is_sparse = false;
                    c.blocks[i].has_indexer = false;
                }
            }
        }
    }

    // Latent shortcut MoE
    if (pickField(cfg, root, "moe")) |mv| {
        const m = try objv(mv);
        if (field(m, "num_experts")) |v| c.num_experts = try u32v(v);
        if (field(m, "num_experts_per_tok")) |v| c.num_experts_per_tok = try u32v(v);
        if (field(m, "expert_latent_dim")) |v| c.moe_latent_size = try u32v(v);
        if (field(m, "expert_hidden_dim")) |v| c.moe_intermediate_size = try u32v(v);
        if (field(m, "num_shared_experts")) |v| c.num_shared_experts = try u32v(v);
        if (field(m, "routed_scale")) |v| c.routed_scale = try f32v(v);
        if (field(m, "use_load_balancing_bias")) |v| c.use_load_balancing_bias = try boolv(v);
        if (field(m, "shortcut_moe_pos1")) |v| if (!(try boolv(v))) return error.Unsupported;
        if (field(m, "expert_latent_rms_norm")) |v| if (!(try boolv(v))) return error.Unsupported;
        if (field(m, "renorm_strategy")) |v| {
            if (!std.mem.eql(u8, try strv(v), "NORMALIZED_SIGMOID")) return error.Unsupported;
        }
        if (field(m, "router_bias_space")) |v| {
            const s = try strv(v);
            if (std.mem.eql(u8, s, "score")) c.router_bias_space = .score else if (std.mem.eql(u8, s, "logit")) c.router_bias_space = .logit else return error.Unsupported;
        }
    } else if (c.has_moe) {
        if (pickField(cfg, root, "n_routed_experts")) |v| c.num_experts = try u32v(v);
        if (pickField(cfg, root, "num_experts_per_tok")) |v| c.num_experts_per_tok = try u32v(v);
        if (pickField(cfg, root, "moe_latent_size")) |v| c.moe_latent_size = try u32v(v);
        if (pickField(cfg, root, "moe_intermediate_size")) |v| c.moe_intermediate_size = try u32v(v);
        if (pickField(cfg, root, "n_shared_experts")) |v| c.num_shared_experts = try u32v(v);
        if (pickField(cfg, root, "routed_scaling_factor")) |v| c.routed_scale = try f32v(v);
        if (pickField(cfg, root, "use_load_balancing_bias")) |v| c.use_load_balancing_bias = try boolv(v);
        if (pickField(cfg, root, "router_bias_space")) |v| {
            const s = try strv(v);
            if (std.mem.eql(u8, s, "score")) c.router_bias_space = .score else if (std.mem.eql(u8, s, "logit")) c.router_bias_space = .logit else return error.Unsupported;
        }
    }

    // MTP
    if (pickField(cfg, root, "mtp") orelse pickField(cfg, root, "mtp_config")) |mv| {
        const m = try objv(mv);
        c.has_mtp = true;
        c.mtp_dsa_topk = c.dsa_topk;
        c.mtp_dsa_index_heads = c.dsa_index_heads;
        c.mtp_dsa_index_head_dim = c.dsa_index_head_dim;
        c.mtp_dsa_norm_eps = c.dsa_norm_eps;
        c.mtp_dsa_fp8_indexer = c.dsa_fp8_indexer;
        c.mtp_dsa_fp8_kv_cache = false;
        if (field(m, "n_layers")) |v| c.mtp_n_layers = try u32v(v);
        if (field(m, "depth")) |v| c.mtp_depth = try u32v(v);
        if (field(m, "is_moe")) |v| c.mtp_is_moe = try boolv(v);
        if (field(m, "shortcut_moe")) |v| c.mtp_shortcut_moe = try boolv(v);
        if (field(m, "norm_strategy")) |v| {
            if (!std.mem.eql(u8, try strv(v), "megatron")) return error.Unsupported;
        }
        if (field(m, "dsa")) |dv| {
            const md = try objv(dv);
            try parseDsaObj(
                md,
                &c.mtp_dsa_topk,
                &c.mtp_dsa_index_heads,
                &c.mtp_dsa_index_head_dim,
                &c.mtp_dsa_norm_eps,
                &c.mtp_dsa_fp8_indexer,
                &c.mtp_dsa_fp8_kv_cache,
                null,
                null,
                null,
            );
        }
    }

    // Vision encoder config: invalid or unsupported vision options degrade gracefully to text-only.
    if (pickField(cfg, root, "vision_encoder") orelse pickField(cfg, root, "vision_config")) |vv| {
        if (vv == .object) parseVisionObj(c, vv.object);
    }

    // Quantization summary
    if (pickField(cfg, root, "quantization") orelse pickField(cfg, root, "quantization_config")) |qv| {
        const q = try objv(qv);
        if (field(q, "bits")) |v| c.quant_bits = try u32v(v);
        if (field(q, "group_size")) |v| c.quant_group_size = try u32v(v);
        if (field(q, "mode")) |v| {
            const s = try strv(v);
            if (std.mem.eql(u8, s, "mxfp4")) c.quant_mode = .mxfp4 else if (std.mem.eql(u8, s, "mxfp8")) c.quant_mode = .mxfp8 else if (std.mem.eql(u8, s, "nvfp4")) c.quant_mode = .nvfp4 else if (std.mem.eql(u8, s, "affine")) c.quant_mode = .affine else return error.Unsupported;
        }
    }

    // Optional BG4v3 2-tier trellis quantization for main trunk routed experts
    if (pickField(cfg, root, "nemochonk_bg4_v3")) |bv| {
        const b = try objv(bv);
        const ver = field(b, "version") orelse return error.InvalidConfigField;
        if (try u32v(ver) != 1) return error.Unsupported;
        const rw1 = field(b, "rot_w1") orelse return error.InvalidConfigField;
        const rw2 = field(b, "rot_w2") orelse return error.InvalidConfigField;
        const folded = field(b, "scale_folded") orelse return error.InvalidConfigField;
        const meta_idx = field(b, "meta_index") orelse return error.InvalidConfigField;
        if (!(try boolv(folded))) return error.Unsupported;
        if (!std.mem.eql(u8, try strv(meta_idx), "moe_ordinal")) return error.Unsupported;
        c.bg4_enabled = true;
        c.bg4_rot_w1 = try u32v(rw1);
        c.bg4_rot_w2 = try u32v(rw2);
    }

    // Bounds checks
    if (c.vocab_size == 0 or c.vocab_size > (1 << 21)) return error.InvalidConfigField;
    if (c.hidden_size == 0 or c.hidden_size > (1 << 16)) return error.InvalidConfigField;
    if (c.num_attention_heads == 0 or c.num_key_value_heads != 1) return error.Unsupported;
    if (c.head_dim == 0 or c.head_dim > 1024) return error.InvalidConfigField;
    if (!(c.rms_norm_eps > 0.0) or !(c.clamp_scale > 0.0)) return error.InvalidConfigField;
    if (c.num_residual_streams == 0 or c.num_residual_streams > 8) return error.Unsupported;
    if (c.gdpLayerCount() > 0) {
        if (c.gdp_n_heads == 0 or c.gdp_qk_head_dim == 0 or c.gdp_v_head_dim == 0 or
            c.gdp_conv_kernel_size < 2 or c.gdp_conv_kernel_size > 16 or
            c.gdp_num_householder == 0 or c.gdp_num_householder > 8) return error.Unsupported;
    }
    if (c.attnLayerCount() > 0) {
        if (c.dsa_topk == 0 or c.dsa_index_heads == 0 or c.dsa_index_head_dim == 0 or !(c.dsa_norm_eps > 0.0))
            return error.InvalidConfigField;
    }
    if (c.has_moe) {
        if (c.num_experts == 0 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts or
            c.moe_latent_size == 0 or c.moe_intermediate_size == 0) return error.InvalidConfigField;
    }
    if (c.bg4_enabled) {
        if (!c.has_moe) return error.InvalidConfigField;
        const valid_rot = struct {
            fn ok(r: u32) bool {
                return r == 64 or r == 128 or r == 256 or r == 1024;
            }
        }.ok;
        if (!valid_rot(c.bg4_rot_w1) or !valid_rot(c.bg4_rot_w2)) return error.Unsupported;
        if (c.moe_latent_size % 64 != 0 or c.moe_intermediate_size % 64 != 0) return error.Unsupported;
        if (c.moe_latent_size % c.bg4_rot_w1 != 0 or c.moe_intermediate_size % c.bg4_rot_w2 != 0) return error.InvalidConfigField;
    }
    if (c.has_mtp and (c.mtp_n_layers == 0 or c.mtp_n_layers > 4)) return error.Unsupported;

    if (c.vision_configured and !visionBoundsOk(c)) c.vision_configured = false;
}

fn parseVisionObj(c: *Config, vo: std.json.ObjectMap) void {
    var v: VisionConfig = .{};
    if (field(vo, "image_token_id")) |fv| {
        v.image_token_id = u32v(fv) catch return;
        c.image_token_id = v.image_token_id;
    }
    if (field(vo, "image_break_token_id")) |fv| {
        v.image_break_token_id = u32v(fv) catch return;
        c.image_break_token_id = v.image_break_token_id;
    }
    if (field(vo, "image_end_token_id")) |fv| {
        v.image_end_token_id = u32v(fv) catch return;
        c.image_end_token_id = v.image_end_token_id;
    }
    if (field(vo, "hidden_size")) |fv| v.hidden_size = u32v(fv) catch return;
    if (field(vo, "intermediate_size")) |fv| v.intermediate_size = u32v(fv) catch return;
    if (field(vo, "num_hidden_layers")) |fv| v.num_hidden_layers = u32v(fv) catch return;
    if (field(vo, "num_attention_heads")) |fv| v.num_attention_heads = u32v(fv) catch return;
    if (field(vo, "patch_size")) |fv| v.patch_size = u32v(fv) catch return;
    if (field(vo, "spatial_merge_size")) |fv| v.spatial_merge_size = u32v(fv) catch return;
    if (field(vo, "rope_theta")) |fv| v.rope_theta = f32v(fv) catch return;
    if (field(vo, "add_pre_mm_projector_layer_norm")) |fv| v.add_pre_mm_projector_layer_norm = boolv(fv) catch return;
    if (field(vo, "adapter_bias")) |fv| v.adapter_bias = boolv(fv) catch return;
    if (field(vo, "projector_gelu_tanh_approximate")) |fv| v.projector_gelu_tanh_approximate = boolv(fv) catch return;

    var has_img_sz = false;
    if (field(vo, "image_size")) |fv| {
        v.image_size = u32v(fv) catch return;
        has_img_sz = true;
    }
    if (field(vo, "max_image_size")) |fv| {
        const mx = u32v(fv) catch return;
        if (mx == 0) return;
        v.image_size = if (has_img_sz) @min(v.image_size, mx) else mx;
    }
    if (field(vo, "mm_projector_id")) |fv| {
        const s = strv(fv) catch return;
        if (!std.mem.eql(u8, s, "patch_merge")) return;
    }
    if (field(vo, "num_channels")) |fv| {
        if ((u32v(fv) catch return) != 3) return;
    }

    c.vision = v;
    c.vision_configured = true;
}

fn visionBoundsOk(c: *const Config) bool {
    const v = c.vision;
    if (v.adapter_bias) return false;
    if (v.hidden_size == 0 or v.intermediate_size == 0) return false;
    if (v.num_hidden_layers == 0 or v.num_hidden_layers > 128) return false;
    if (v.num_attention_heads == 0 or v.hidden_size % v.num_attention_heads != 0) return false;
    const hd = v.hidden_size / v.num_attention_heads;
    if (hd < 4 or hd % 4 != 0) return false;
    if (v.patch_size == 0 or v.image_size < v.patch_size or v.spatial_merge_size == 0) return false;
    if (!(v.rope_theta > 0.0)) return false;
    if (v.image_token_id == 0 or v.image_token_id >= c.vocab_size) return false;
    if (v.image_break_token_id == 0 or v.image_break_token_id >= c.vocab_size) return false;
    if (v.image_end_token_id == 0 or v.image_end_token_id >= c.vocab_size) return false;
    if (v.image_token_id == v.image_break_token_id or
        v.image_token_id == v.image_end_token_id or
        v.image_break_token_id == v.image_end_token_id) return false;
    return true;
}

const ExpectedVisionTensor = struct {
    ndim: u8,
    shape: [4]u64,

    fn byteLen(self: ExpectedVisionTensor) ?u64 {
        var elems: u64 = 1;
        for (self.shape[0..self.ndim]) |d| {
            const p = @mulWithOverflow(elems, d);
            if (p[1] != 0) return null;
            elems = p[0];
        }
        const b = @mulWithOverflow(elems, 2); // BF16 = 2 bytes per element
        if (b[1] != 0) return null;
        return b[0];
    }
};

const ByteSpan = struct {
    begin: u64,
    end: u64,

    fn lessThan(_: void, a: ByteSpan, b: ByteSpan) bool {
        return a.begin < b.begin or (a.begin == b.begin and a.end < b.end);
    }
};

fn isSafeRelPath(rel: []const u8) bool {
    if (rel.len == 0 or std.fs.path.isAbsolute(rel)) return false;
    if (std.mem.indexOfScalar(u8, rel, 0) != null) return false;
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn buildExpectedVisionTensors(a: std.mem.Allocator, c: *const Config) !std.StringHashMapUnmanaged(ExpectedVisionTensor) {
    const v = c.vision;
    const h: u64 = v.hidden_size;
    const inter: u64 = v.intermediate_size;
    const patch: u64 = v.patch_size;
    const merge: u64 = v.spatial_merge_size;
    const text_h: u64 = c.hidden_size;
    const merged_in: u64 = h * merge * merge;

    var map: std.StringHashMapUnmanaged(ExpectedVisionTensor) = .empty;
    const count: u32 = 5 + v.num_hidden_layers * 9 + @as(u32, if (v.add_pre_mm_projector_layer_norm) 1 else 0);
    try map.ensureTotalCapacity(a, count);

    try map.put(a, "vision_encoder.patch_conv.weight", .{ .ndim = 4, .shape = .{ h, 3, patch, patch } });
    try map.put(a, "vision_encoder.ln_pre.weight", .{ .ndim = 1, .shape = .{ h, 0, 0, 0 } });
    for (0..v.num_hidden_layers) |i| {
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{i}), .{ .ndim = 1, .shape = .{ h, 0, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{i}), .{ .ndim = 1, .shape = .{ h, 0, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{i}), .{ .ndim = 2, .shape = .{ h, h, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{i}), .{ .ndim = 2, .shape = .{ h, h, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{i}), .{ .ndim = 2, .shape = .{ h, h, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{i}), .{ .ndim = 2, .shape = .{ h, h, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{i}), .{ .ndim = 2, .shape = .{ inter, h, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{i}), .{ .ndim = 2, .shape = .{ h, inter, 0, 0 } });
        try map.put(a, try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{i}), .{ .ndim = 2, .shape = .{ inter, h, 0, 0 } });
    }
    if (v.add_pre_mm_projector_layer_norm) {
        try map.put(a, "pre_mm_projector_norm.weight", .{ .ndim = 1, .shape = .{ h, 0, 0, 0 } });
    }
    try map.put(a, "patch_merger.merging_layer.weight", .{ .ndim = 2, .shape = .{ h, merged_in, 0, 0 } });
    try map.put(a, "vision_language_adapter.w_in.weight", .{ .ndim = 2, .shape = .{ text_h, h, 0, 0 } });
    try map.put(a, "vision_language_adapter.w_out.weight", .{ .ndim = 2, .shape = .{ text_h, text_h, 0, 0 } });
    return map;
}

fn validateVisionShardHeader(
    a: std.mem.Allocator,
    dir: *const abi.PackDir,
    shard_name: []const u8,
    expected: *const std.StringHashMapUnmanaged(ExpectedVisionTensor),
    owner_map: ?std.json.ObjectMap,
    seen: *std.StringHashMapUnmanaged(void),
) bool {
    const max_header_bytes: u64 = 16 << 20;
    const file_size = dir.fileBytes(shard_name);
    if (file_size <= 8) return false;
    const cap: usize = @intCast(@min(file_size - 8, max_header_bytes));
    const hbuf = a.alloc(u8, cap) catch return false;
    var hlen: usize = 0;
    if (!dir.safetensors_header(dir.ctx, abi.Str.of(shard_name), hbuf.ptr, hbuf.len, &hlen).isOk()) return false;
    if (hlen == 0 or 8 + @as(u64, hlen) > file_size) return false;
    const data_limit: u64 = file_size - 8 - @as(u64, hlen);

    const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf[0..hlen], .{
        .duplicate_field_behavior = .@"error",
    }) catch return false;
    if (hdr != .object) return false;

    var spans: std.ArrayList(ByteSpan) = .empty;
    var it = hdr.object.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (e.value_ptr.* != .object) return false;
        const obj = e.value_ptr.object;

        const off_v = obj.get("data_offsets") orelse return false;
        if (off_v != .array or off_v.array.items.len != 2) return false;
        const begin = u64v(off_v.array.items[0]) catch return false;
        const end = u64v(off_v.array.items[1]) catch return false;
        if (end < begin or end > data_limit) return false;
        spans.append(a, .{ .begin = begin, .end = end }) catch return false;

        if (expected.get(key)) |exp| {
            if (owner_map) |om| {
                const owner = om.get(key) orelse return false;
                if (owner != .string or !std.mem.eql(u8, owner.string, shard_name)) return false;
            }
            if (seen.contains(key)) return false;
            const dt_v = obj.get("dtype") orelse return false;
            if (dt_v != .string or !std.mem.eql(u8, dt_v.string, "BF16")) return false;
            const sh_v = obj.get("shape") orelse return false;
            if (sh_v != .array or sh_v.array.items.len != exp.ndim) return false;
            for (sh_v.array.items, 0..) |dim_v, d| {
                const dim = u64v(dim_v) catch return false;
                if (dim != exp.shape[d]) return false;
            }
            const want_bytes = exp.byteLen() orelse return false;
            if (end - begin != want_bytes) return false;
            seen.put(a, key, {}) catch return false;
        }
    }

    std.mem.sort(ByteSpan, spans.items, {}, ByteSpan.lessThan);
    for (1..spans.items.len) |i| {
        if (spans.items[i].begin < spans.items[i - 1].end) return false;
    }
    return true;
}

/// Header-only validation of all expected Pixtral vision tensors (zero weight payload reads).
/// Certifies exact BF16 dtype, shapes, unique owners, and non-overlapping in-bounds offsets.
fn validateVisionPack(dir: *const abi.PackDir, c: *const Config, out_tower_bytes: *u64) bool {
    out_tower_bytes.* = 0;
    if (!c.vision_configured) return false;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const expected = buildExpectedVisionTensors(a, c) catch return false;
    var total_bytes: u64 = 0;
    var vit = expected.valueIterator();
    while (vit.next()) |exp| total_bytes +|= exp.byteLen() orelse return false;

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    seen.ensureTotalCapacity(a, expected.count()) catch return false;

    if (dir.has("model.safetensors.index.json")) {
        const max_index_bytes: u64 = 64 << 20;
        const idx_sz = dir.fileBytes("model.safetensors.index.json");
        if (idx_sz == 0 or idx_sz > max_index_bytes) return false;
        const ibuf = a.alloc(u8, @intCast(idx_sz)) catch return false;
        var why: abi.Verdict = .{};
        const raw = dir.readFile("model.safetensors.index.json", ibuf, &why) orelse return false;
        const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{
            .duplicate_field_behavior = .@"error",
        }) catch return false;
        if (idx != .object) return false;
        const wm_v = idx.object.get("weight_map") orelse return false;
        if (wm_v != .object) return false;
        const wm = wm_v.object;

        var shards: std.StringArrayHashMapUnmanaged(void) = .empty;
        var it = expected.keyIterator();
        while (it.next()) |kp| {
            const owner_v = wm.get(kp.*) orelse return false;
            if (owner_v != .string) return false;
            const shard_name = owner_v.string;
            if (!isSafeRelPath(shard_name) or !dir.has(shard_name)) return false;
            shards.put(a, shard_name, {}) catch return false;
        }
        for (shards.keys()) |shard_name| {
            if (!validateVisionShardHeader(a, dir, shard_name, &expected, wm, &seen)) return false;
        }
        if (seen.count() == expected.count()) {
            out_tower_bytes.* = total_bytes;
            return true;
        }
        return false;
    }

    if (dir.has("model.safetensors")) {
        if (!validateVisionShardHeader(a, dir, "model.safetensors", &expected, null, &seen)) return false;
        if (seen.count() == expected.count()) {
            out_tower_bytes.* = total_bytes;
            return true;
        }
        return false;
    }
    return false;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return abi.Verdict.refuse(.unsupported, "nemochonk: layer-split spans are not supported");
    const doc = std.json.parseFromSlice(std.json.Value, gpa, config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "nemochonk: config.json does not parse");
    defer doc.deinit();
    if (doc.value != .object) return abi.Verdict.refuse(.failed, "nemochonk: config.json root is not an object");

    var tmp: Config = .{};
    parseBody(&tmp, doc.value.object) catch |e| return switch (e) {
        error.Unsupported => abi.Verdict.refuse(.unsupported, "nemochonk: unsupported config option"),
        error.OutOfMemory => abi.Verdict.refuse(.failed, "nemochonk: out of memory"),
        else => abi.Verdict.refuse(.failed, "nemochonk: invalid config.json field"),
    };

    tmp.vision.present = validateVisionPack(dir, &tmp, &tmp.vision.tower_bytes);

    var p: abi.Parsed = .{};
    p.caps = .{
        .batches_decode = true,
        .batch_pads_kv = false,
        .prompt_last_row = true,
        .moe = tmp.has_moe,
        .images = tmp.vision.present,
    };
    p.shell = .{
        .vocab_size = tmp.vocab_size,
        .hidden_size = tmp.hidden_size,
        .intermediate_size = tmp.intermediate_size,
        .num_hidden_layers = tmp.num_blocks,
        .num_attention_heads = tmp.num_attention_heads,
        .num_key_value_heads = tmp.num_key_value_heads,
        .head_dim = tmp.head_dim,
        .num_experts_per_tok = if (tmp.has_moe) tmp.num_experts_per_tok else 0,
        .moe_intermediate_size = if (tmp.has_moe) tmp.moe_intermediate_size else 0,
        .max_position_embeddings = tmp.max_position_embeddings,
        .context_cap = tmp.max_position_embeddings,
        .quant = .{
            .bits = @intCast(tmp.quant_bits),
            .group_size = tmp.quant_group_size,
            .mode = switch (tmp.quant_mode) {
                .none => .none,
                .affine => .affine,
                .nvfp4 => .nvfp4,
                .mxfp4 => .mxfp4,
                .mxfp8 => .mxfp8,
            },
        },
        .bos = tmp.bos_token_id,
        .eos = tmp.eos_token_ids,
        .eos_count = tmp.num_eos_tokens,
        .act_dtype = .bf16,
        .state_dtype = .f32,
        .model_type = abi.Str.of(tmp.model_type),
    };
    p.cache = .{
        .layout_namespace = abi.Str.of("nemochonk-v1"),
        .ssm_state = .{
            .entries = tmp.num_blocks,
            .dtype = .f32,
            .checkpoint_bytes = tmp.ssmCheckpointBytes(),
        },
    };
    if (tmp.has_mtp) {
        p.spec = .{
            .mtp_default_depth = @intCast(@min(tmp.mtp_depth, 3)),
            .mtp_layout = .in_checkpoint,
            .head_reads_final_norm = true,
            .policy = .{ .mtp_group_solo = true },
        };
    }
    p.placeholder_ids.image = if (tmp.vision.present) tmp.vision.image_token_id else tmp.image_token_id;
    p.media_max_pixels = if (tmp.vision.present) @as(u64, tmp.vision.image_size) * @as(u64, tmp.vision.image_size) else 0;
    p.weights.prefix = abi.Str.of(tmp.weight_prefix);

    if (!stub) generation.apply(dir, &p.shell);

    const cfg_heap = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "nemochonk: out of memory");
    cfg_heap.* = tmp;
    p.private = cfg_heap;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;

pub fn parseJson(json: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(json), .{}, null, stub, out);
}

test "nemochonk config: Nano 95B and Flash 422B configs parse with exact layer counts and router bias spaces" {
    const nano_json =
        \\{"model_type":"nemochonk","dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,
        \\"n_heads":16,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"nope":"nope","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true,
        \\"sharing":"off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"},
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
        \\"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},
        \\"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":false}},
        \\"quantization":{"bits":4,"group_size":32,"mode":"mxfp4"}}
    ;
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(nano_json, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 40), c.num_blocks);
    try testing.expectEqual(@as(u32, 32), c.gdpLayerCount());
    try testing.expectEqual(@as(u32, 8), c.attnLayerCount());
    try testing.expectEqual(RouterBiasSpace.score, c.router_bias_space);
    try testing.expect(!c.gdp_has_decay_lower_bound);
    try testing.expect(c.has_mtp and c.mtp_shortcut_moe);
    try testing.expectEqual(@as(u64, 8 * (256 + 128 + 256) * 2), c.kvBytesPerToken());

    const flash_json =
        \\{"model_type":"nemochonk","dim":5632,"n_layers":92,"head_dim":256,"hidden_dim":22528,
        \\"n_heads":32,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"nope":"nope","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        \\"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"gdp":{"n_qk_heads":40,"n_v_heads":40,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":-20.0}},
        \\"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":7168,"num_shared_experts":1,"expert_latent_dim":1536,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"logit"},
        \\"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":false}}}
    ;
    var q: abi.Parsed = .{};
    try testing.expect(parseJson(flash_json, true, &q).isOk());
    defer freeParsed(&q);
    const cf = of(&q);
    try testing.expectEqual(@as(u32, 52), cf.num_blocks);
    try testing.expectEqual(@as(u32, 40), cf.gdpLayerCount());
    try testing.expectEqual(@as(u32, 12), cf.attnLayerCount());
    try testing.expectEqual(RouterBiasSpace.logit, cf.router_bias_space);
    try testing.expect(cf.gdp_has_decay_lower_bound and cf.gdp_decay_lower_bound == -20.0);
    try testing.expect(cf.has_mtp and !cf.mtp_shortcut_moe);
}

test "nemochonk config: broken JSON and unsupported options are refused cleanly" {
    var bad: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parseJson("{", true, &bad).code);
    try testing.expect(bad.private == null);
    var bad2: abi.Parsed = .{};
    const multi_kv = "{\"model_type\":\"nemochonk\",\"dim\":128,\"n_layers\":1,\"hybrid_layer_pattern\":\"*\",\"n_heads\":4,\"n_kv_heads\":2,\"head_dim\":32,\"vocab_size\":64}";
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(multi_kv, true, &bad2).code);
    try testing.expect(bad2.private == null);
}

test "nemochonk config: nemochonk_bg4_v3 parses valid schema and refuses invalid metadata" {
    const ok_json =
        \\{"model_type":"nemochonk","dim":128,"n_layers":2,"hybrid_layer_pattern":"ME","n_heads":4,"n_kv_heads":1,"head_dim":32,"vocab_size":64,
        \\"moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":64,"expert_hidden_dim":128,"num_shared_experts":1,"routed_scale":3.16},
        \\"nemochonk_bg4_v3":{"version":1,"rot_w1":64,"rot_w2":128,"scale_folded":true,"meta_index":"moe_ordinal"}}
    ;
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(ok_json, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(c.bg4_enabled);
    try testing.expectEqual(@as(u32, 64), c.bg4_rot_w1);
    try testing.expectEqual(@as(u32, 128), c.bg4_rot_w2);

    const bad_ver =
        \\{"model_type":"nemochonk","dim":128,"n_layers":2,"hybrid_layer_pattern":"ME","n_heads":4,"n_kv_heads":1,"head_dim":32,"vocab_size":64,
        \\"moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":64,"expert_hidden_dim":128},
        \\"nemochonk_bg4_v3":{"version":2,"rot_w1":64,"rot_w2":128,"scale_folded":true,"meta_index":"moe_ordinal"}}
    ;
    var bv: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(bad_ver, true, &bv).code);

    const bad_rot =
        \\{"model_type":"nemochonk","dim":128,"n_layers":2,"hybrid_layer_pattern":"ME","n_heads":4,"n_kv_heads":1,"head_dim":32,"vocab_size":64,
        \\"moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":64,"expert_hidden_dim":128},
        \\"nemochonk_bg4_v3":{"version":1,"rot_w1":96,"rot_w2":128,"scale_folded":true,"meta_index":"moe_ordinal"}}
    ;
    var br: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(bad_rot, true, &br).code);

    const bad_rot_512 =
        \\{"model_type":"nemochonk","dim":5632,"n_layers":2,"hybrid_layer_pattern":"ME","n_heads":32,"n_kv_heads":1,"head_dim":256,"vocab_size":64,
        \\"moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":1536,"expert_hidden_dim":7168},
        \\"nemochonk_bg4_v3":{"version":1,"rot_w1":512,"rot_w2":1024,"scale_folded":true,"meta_index":"moe_ordinal"}}
    ;
    var br512: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson(bad_rot_512, true, &br512).code);
}

const HeaderOnlyFile = struct {
    name: []const u8,
    raw: []const u8 = "",
    st_header: []const u8 = "",
    file_size: u64 = 0,
};

const HeaderOnlyDir = struct {
    files: []const HeaderOnlyFile,

    fn packDir(self: *const HeaderOnlyDir) abi.PackDir {
        return .{
            .ctx = @constCast(self),
            .exists = exists,
            .read = read,
            .safetensors_header = header,
            .list = list,
            .file_bytes = fileBytes,
        };
    }

    fn find(ctx: ?*anyopaque, rel: abi.Str) ?HeaderOnlyFile {
        const self: *const HeaderOnlyDir = @ptrCast(@alignCast(ctx.?));
        for (self.files) |f| if (std.mem.eql(u8, f.name, rel.slice())) return f;
        return null;
    }

    fn exists(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
        return find(ctx, rel) != null;
    }

    fn read(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const f = find(ctx, rel) orelse return abi.Verdict.refuse(.failed, "missing");
        if (f.raw.len > cap) return abi.Verdict.refuse(.too_large, "too large");
        @memcpy(buf[0..f.raw.len], f.raw);
        len.* = f.raw.len;
        return .ok;
    }

    fn header(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const f = find(ctx, rel) orelse return abi.Verdict.refuse(.failed, "missing");
        if (f.st_header.len == 0) return abi.Verdict.refuse(.failed, "not safetensors");
        if (f.st_header.len > cap) return abi.Verdict.refuse(.too_large, "too large");
        @memcpy(buf[0..f.st_header.len], f.st_header);
        len.* = f.st_header.len;
        return .ok;
    }

    fn list(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, len: *usize) callconv(.c) abi.Verdict {
        len.* = 0;
        return .ok;
    }

    fn fileBytes(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        const f = find(ctx, rel) orelse return 0;
        return if (f.file_size > 0) f.file_size else f.raw.len;
    }
};

const MutateMode = enum { none, drop_pre_norm, wrong_dtype, wrong_adapter_dim, oob_offset, overlap_offset, dup_owner };

fn buildSyntheticVisionPack(a: std.mem.Allocator, text_hidden: u32, sharded: bool, mode: MutateMode) !struct {
    cfg_json: []u8,
    files: []HeaderOnlyFile,
    key_count: usize,
} {
    const cfg_json = try std.fmt.allocPrint(a,
        \\{{"model_type":"nemochonk","dim":{d},"n_layers":2,"hybrid_layer_pattern":"M-","n_heads":16,"n_kv_heads":1,"head_dim":256,"vocab_size":262144,
        \\"vision_encoder":{{"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,"intermediate_size":6144,"num_hidden_layers":30,
        \\"num_attention_heads":16,"mm_projector_id":"patch_merge","spatial_merge_size":2,"hidden_size":2048,"num_channels":3,
        \\"image_size":1540,"max_image_size":1540,"patch_size":14,"rope_theta":10000.0,
        \\"add_pre_mm_projector_layer_norm":true,"adapter_bias":false,"projector_gelu_tanh_approximate":true}}}}
    , .{text_hidden});

    var tmp: Config = .{ .hidden_size = text_hidden, .vision_configured = true };
    const expected = try buildExpectedVisionTensors(a, &tmp);

    var hdr1: std.ArrayList(u8) = .empty;
    var hdr2: std.ArrayList(u8) = .empty;
    var idx: std.ArrayList(u8) = .empty;
    try hdr1.append(a, '{');
    try hdr2.append(a, '{');
    try idx.appendSlice(a, "{\"weight_map\":{");

    var off1: u64 = 0;
    var off2: u64 = 0;
    var first1 = true;
    var first2 = true;
    var first_idx = true;
    var key_count: usize = 0;

    var it = expected.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        var exp = e.value_ptr.*;
        if (mode == .drop_pre_norm and std.mem.eql(u8, key, "pre_mm_projector_norm.weight")) continue;
        key_count += 1;

        var dt: []const u8 = "BF16";
        if (mode == .wrong_dtype and std.mem.eql(u8, key, "vision_encoder.ln_pre.weight")) dt = "F16";
        if (mode == .wrong_adapter_dim and std.mem.eql(u8, key, "vision_language_adapter.w_in.weight")) {
            exp.shape[0] = if (text_hidden == 3072) 5632 else 3072;
        }
        const nbytes = exp.byteLen().?;
        const to_second = sharded and (std.mem.startsWith(u8, key, "patch_merger.") or
            std.mem.startsWith(u8, key, "pre_mm_projector_norm.") or
            std.mem.startsWith(u8, key, "vision_language_adapter."));
        const shard_name = if (!sharded) "model.safetensors" else if (to_second) "shard2.safetensors" else "shard1.safetensors";

        if (!first_idx) try idx.append(a, ',');
        first_idx = false;
        try idx.print(a, "\"{s}\":\"{s}\"", .{ key, shard_name });

        const target_hdr = if (to_second) &hdr2 else &hdr1;
        const target_off = if (to_second) &off2 else &off1;
        const target_first = if (to_second) &first2 else &first1;

        const begin = if (mode == .overlap_offset and !target_first.* and std.mem.eql(u8, key, "vision_encoder.ln_pre.weight"))
            target_off.* -| 2
        else
            target_off.*;
        const end = begin + nbytes;
        target_off.* = @max(target_off.*, end);

        if (!target_first.*) try target_hdr.append(a, ',');
        target_first.* = false;
        try target_hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ key, dt });
        for (exp.shape[0..exp.ndim], 0..) |d, di| {
            if (di > 0) try target_hdr.append(a, ',');
            try target_hdr.print(a, "{d}", .{d});
        }
        try target_hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, end });

        if (mode == .dup_owner and sharded and std.mem.eql(u8, key, "pre_mm_projector_norm.weight")) {
            // Put a duplicate copy in shard1 even though weight_map assigns it to shard2.
            const b1 = off1;
            const e1 = b1 + nbytes;
            off1 = e1;
            if (!first1) try hdr1.append(a, ',');
            first1 = false;
            try hdr1.print(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ key, exp.shape[0], b1, e1 });
        }
    }

    try hdr1.append(a, '}');
    try hdr2.append(a, '}');
    try idx.appendSlice(a, "}}");

    const oob_trim: u64 = if (mode == .oob_offset) 2 else 0;
    if (!sharded) {
        const files = try a.dupe(HeaderOnlyFile, &.{
            .{ .name = "config.json", .raw = cfg_json },
            .{ .name = "model.safetensors", .st_header = hdr1.items, .file_size = 8 + hdr1.items.len + off1 -| oob_trim },
        });
        return .{ .cfg_json = cfg_json, .files = files, .key_count = key_count };
    }
    const files = try a.dupe(HeaderOnlyFile, &.{
        .{ .name = "config.json", .raw = cfg_json },
        .{ .name = "model.safetensors.index.json", .raw = idx.items },
        .{ .name = "shard1.safetensors", .st_header = hdr1.items, .file_size = 8 + hdr1.items.len + off1 -| oob_trim },
        .{ .name = "shard2.safetensors", .st_header = hdr2.items, .file_size = 8 + hdr2.items.len + off2 },
    });
    return .{ .cfg_json = cfg_json, .files = files, .key_count = key_count };
}

test "nemochonk config: header-only 276-key vision validation certifies Nano and Flash and degrades gracefully on defects" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Valid 276-key sharded Nano (3072) and Flash (5632), both stub=true and stub=false.
    for ([_]u32{ 3072, 5632 }) |text_h| {
        const pack = try buildSyntheticVisionPack(a, text_h, true, .none);
        try testing.expectEqual(@as(usize, 276), pack.key_count);
        const hdir: HeaderOnlyDir = .{ .files = pack.files };
        const dir = hdir.packDir();
        for ([_]bool{ true, false }) |stub| {
            var p: abi.Parsed = .{};
            try testing.expect(parse(&dir, abi.Str.of(pack.cfg_json), .{}, null, stub, &p).isOk());
            defer freeParsed(&p);
            const c = of(&p);
            try testing.expect(p.caps.images);
            try testing.expect(c.vision.present);
            try testing.expectEqual(@as(u32, 10), p.placeholder_ids.image);
            try testing.expectEqual(@as(u64, 1540 * 1540), p.mediaMaxPixelsOf());
            try testing.expectEqual(@as(u32, 2048), c.vision.hidden_size);
            try testing.expectEqual(@as(u32, 30), c.vision.num_hidden_layers);
            try testing.expect(c.vision.add_pre_mm_projector_layer_norm);
        }
    }

    // Valid single-shard fallback (model.safetensors without index).
    {
        const pack = try buildSyntheticVisionPack(a, 3072, false, .none);
        const hdir: HeaderOnlyDir = .{ .files = pack.files };
        const dir = hdir.packDir();
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(pack.cfg_json), .{}, null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expect(p.caps.images);
    }

    // Stripped text-only pack (config declares vision_encoder, no safetensors vision keys): healthy text, images=false.
    {
        const pack = try buildSyntheticVisionPack(a, 3072, true, .none);
        const stripped_files = [_]HeaderOnlyFile{
            .{ .name = "config.json", .raw = pack.cfg_json },
            .{ .name = "model.safetensors.index.json", .raw = "{\"weight_map\":{\"tok_embeddings.weight\":\"s1.safetensors\"}}" },
        };
        const hdir: HeaderOnlyDir = .{ .files = &stripped_files };
        const dir = hdir.packDir();
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(pack.cfg_json), .{}, null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expect(!p.caps.images);
        try testing.expect(!of(&p).vision.present);
        try testing.expectEqual(@as(u64, 0), p.mediaMaxPixelsOf());
    }

    // Every header defect degrades gracefully to caps.images=false while preserving text parse.
    for ([_]MutateMode{ .drop_pre_norm, .wrong_dtype, .wrong_adapter_dim, .oob_offset, .overlap_offset, .dup_owner }) |mode| {
        const pack = try buildSyntheticVisionPack(a, 3072, true, mode);
        const hdir: HeaderOnlyDir = .{ .files = pack.files };
        const dir = hdir.packDir();
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(pack.cfg_json), .{}, null, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expect(!p.caps.images);
        try testing.expect(!of(&p).vision.present);
    }
}
