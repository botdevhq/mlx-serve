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

    // Vision placeholder metadata (text-first: tower ignored while caps.images = false)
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

    // Vision token placeholders (recorded so the sampler reserves them if needed).
    if (pickField(cfg, root, "vision_encoder") orelse pickField(cfg, root, "vision_config")) |vv| {
        const vo = try objv(vv);
        if (field(vo, "image_token_id")) |v| c.image_token_id = try u32v(v);
        if (field(vo, "image_break_token_id")) |v| c.image_break_token_id = try u32v(v);
        if (field(vo, "image_end_token_id")) |v| c.image_end_token_id = try u32v(v);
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

    var p: abi.Parsed = .{};
    p.caps = .{
        .batches_decode = true,
        .batch_pads_kv = false,
        .prompt_last_row = true,
        .moe = tmp.has_moe,
        .images = false,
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
    p.placeholder_ids.image = tmp.image_token_id;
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
