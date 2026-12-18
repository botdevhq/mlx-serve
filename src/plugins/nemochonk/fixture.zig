//! Tiny synthetic NemoChonk pack for the plugin conformance suite (MLX-free):
//! exercises GDP linear attention, DSA sparse MQA with indexer + FP8 KV/indexer rounding,
//! dense clamped-ReLU^2 FFN, Latent Shortcut MoE with stacked MXFP4 routed experts,
//! MXFP8 spine projections, 3-stream wide residual, and depth-3 MTP head.

const std = @import("std");
const sdk = @import("../../sdk/root.zig");
const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;

const File = sdk.fixture.File;

pub const tiny = struct {
    pub const D: u64 = 128;
    pub const INTER: u64 = 256;
    pub const V: u64 = 1256;
    pub const HEADS: u64 = 4;
    pub const HD: u64 = 32;
    pub const IH: u64 = 2;
    pub const IHD: u64 = 32;
    pub const GDP_H: u64 = 4;
    pub const GDP_DK: u64 = 32;
    pub const GDP_DV: u64 = 16;
    pub const GDP_NH: u64 = 3;
    pub const GDP_K: u64 = 4;
    pub const E: u64 = 8;
    pub const LATENT: u64 = 64;
    pub const MOE_INTER: u64 = 128;
    pub const STREAMS: u64 = 3;
};

pub const tiny_config =
    \\{"model_type":"nemochonk","vocab_size":1256,"dim":128,"hidden_size":128,"hidden_dim":256,
    \\ "n_heads":4,"n_kv_heads":1,"head_dim":32,"norm_eps":1e-5,"n_layers":7,"num_hidden_layers":4,
    \\ "hybrid_layer_pattern":"M-M*EM-","nope":"nope","tied_embeddings":false,"unemb_logits_in_fp32":true,
    \\ "max_position_embeddings":4096,"ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
    \\ "bos_token_id":1,"eos_token_id":2,
    \\ "residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
    \\ "gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
    \\ "dsa":{"n_heads":2,"head_dim":32,"norm_eps":1e-6,"topk":4,"fp8_indexer":true,"fp8_kv_cache":true,"sharing":"off,off,off,full,off,off,off","rope_head_dim":0},
    \\ "moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":64,"expert_hidden_dim":128,"num_shared_experts":1,"shortcut_moe_pos1":true,"expert_latent_rms_norm":true,"renorm_strategy":"NORMALIZED_SIGMOID","routed_scale":3.16,"router_bias_space":"score"},
    \\ "mtp":{"n_layers":1,"depth":3,"target_activation_layers":"-1","is_moe":true,"shortcut_moe":true,"nope":"nope","norm_strategy":"megatron","dsa":{"n_heads":2,"head_dim":32,"norm_eps":1e-6,"topk":4,"fp8_indexer":true,"fp8_kv_cache":false,"sharing":null,"rope_head_dim":0}},
    \\ "quantization":{"bits":4,"group_size":32,"mode":"mxfp4"}}
;

pub const tiny_bg4_config =
    \\{"model_type":"nemochonk","vocab_size":1256,"dim":128,"hidden_size":128,"hidden_dim":256,
    \\ "n_heads":4,"n_kv_heads":1,"head_dim":32,"norm_eps":1e-5,"n_layers":7,"num_hidden_layers":4,
    \\ "hybrid_layer_pattern":"M-M*EM-","nope":"nope","tied_embeddings":false,"unemb_logits_in_fp32":true,
    \\ "max_position_embeddings":4096,"ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
    \\ "bos_token_id":1,"eos_token_id":2,
    \\ "residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
    \\ "gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
    \\ "dsa":{"n_heads":2,"head_dim":32,"norm_eps":1e-6,"topk":4,"fp8_indexer":true,"fp8_kv_cache":true,"sharing":"off,off,off,full,off,off,off","rope_head_dim":0},
    \\ "moe":{"num_experts":8,"num_experts_per_tok":2,"expert_latent_dim":64,"expert_hidden_dim":128,"num_shared_experts":1,"shortcut_moe_pos1":true,"expert_latent_rms_norm":true,"renorm_strategy":"NORMALIZED_SIGMOID","routed_scale":3.16,"router_bias_space":"score"},
    \\ "mtp":{"n_layers":1,"depth":3,"target_activation_layers":"-1","is_moe":true,"shortcut_moe":true,"nope":"nope","norm_strategy":"megatron","dsa":{"n_heads":2,"head_dim":32,"norm_eps":1e-6,"topk":4,"fp8_indexer":true,"fp8_kv_cache":false,"sharing":null,"rope_head_dim":0}},
    \\ "quantization":{"bits":4,"group_size":32,"mode":"mxfp4"},
    \\ "nemochonk_bg4_v3":{"version":1,"rot_w1":64,"rot_w2":128,"scale_folded":true,"meta_index":"moe_ordinal"}}
;

/// Packed MXFP4 weight (`U32 [..., in/8]`) + UE8M0 scales (`U8 [..., in/32]`).
fn mxfp4(t: *Tensors, comptime fmt: []const u8, args: anytype, lead: []const u64, in_dim: u64) !void {
    var wsh: [4]u64 = undefined;
    var ssh: [4]u64 = undefined;
    @memcpy(wsh[0..lead.len], lead);
    @memcpy(ssh[0..lead.len], lead);
    wsh[lead.len] = in_dim / 8;
    ssh[lead.len] = in_dim / 32;
    try t.words(fmt ++ ".weight", args, wsh[0 .. lead.len + 1]);
    var n_sc: usize = 1;
    for (ssh[0 .. lead.len + 1]) |d| n_sc *= @intCast(d);
    const sc = try t.a.alloc(u8, n_sc);
    @memset(sc, 121); // UE8M0 2^-6 keeps expert outputs well-scaled
    try t.put(fmt ++ ".scales", args, .U8, ssh[0 .. lead.len + 1], sc);
}

/// Packed MXFP8 weight (`U32 [out, in/4]`, E4M3FN bytes avoiding NaN 0x7F/0xFF) + UE8M0 scales (`U8 [out, in/32]`).
fn mxfp8(t: *Tensors, comptime fmt: []const u8, args: anytype, out_dim: u64, in_dim: u64) !void {
    const n_words: usize = @intCast(out_dim * (in_dim / 4));
    const wbytes = try t.a.alloc(u8, n_words * 4);
    t.prng.random().bytes(wbytes);
    for (wbytes) |*b| b.* = (b.* & 0xBF); // clear bit 6 so exponent <= 7 (never 0x7F/0xFF NaN)
    try t.put(fmt ++ ".weight", args, .U32, &.{ out_dim, in_dim / 4 }, wbytes);
    const n_sc: usize = @intCast(out_dim * (in_dim / 32));
    const sc = try t.a.alloc(u8, n_sc);
    @memset(sc, 121);
    try t.put(fmt ++ ".scales", args, .U8, &.{ out_dim, in_dim / 32 }, sc);
}

fn wideConn(t: *Tensors, comptime base: []const u8, args: anytype) !void {
    try t.rand(base ++ ".reader.read_logit", args, &.{tiny.STREAMS}, .F32, 0.3);
    try t.rand(base ++ ".writer.write_logit", args, &.{tiny.STREAMS}, .F32, 0.3);
    try t.rand(base ++ ".writer.discount.retention_logit", args, &.{tiny.STREAMS}, .F32, 0.3);
}

fn gdpSublayer(t: *Tensors, s_idx: usize) !void {
    const qd = tiny.GDP_H * tiny.GDP_DK;
    const kd = qd * tiny.GDP_NH;
    const vd = tiny.GDP_H * tiny.GDP_NH * tiny.GDP_DV;
    const gd = tiny.GDP_H * tiny.GDP_DV;
    const sc: f32 = 0.05;
    try wideConn(t, "layers.{d}.attention_connection", .{s_idx});
    try t.fill("layers.{d}.attention_norm.weight", .{s_idx}, &.{tiny.D}, .BF16, 1.0);
    try t.rand("layers.{d}.attention.wq.weight", .{s_idx}, &.{ qd, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.wk.weight", .{s_idx}, &.{ kd, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.wv.weight", .{s_idx}, &.{ vd, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.wo_gate.weight", .{s_idx}, &.{ gd, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.w_decay.weight", .{s_idx}, &.{ tiny.GDP_H, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.w_beta.weight", .{s_idx}, &.{ tiny.GDP_H * tiny.GDP_NH, tiny.D }, .BF16, sc);
    try t.rand("layers.{d}.attention.wo.weight", .{s_idx}, &.{ tiny.D, gd }, .BF16, sc);
    try t.rand("layers.{d}.attention.q_conv1d.weight", .{s_idx}, &.{ qd, tiny.GDP_K }, .BF16, 0.2);
    try t.rand("layers.{d}.attention.k_conv1d.weight", .{s_idx}, &.{ kd, tiny.GDP_K }, .BF16, 0.2);
    try t.rand("layers.{d}.attention.v_conv1d.weight", .{s_idx}, &.{ vd, tiny.GDP_K }, .BF16, 0.2);
    try t.rand("layers.{d}.attention.decay.A_log", .{s_idx}, &.{tiny.GDP_H}, .F32, 0.3);
    try t.rand("layers.{d}.attention.decay.dt_bias", .{s_idx}, &.{tiny.GDP_H}, .F32, 0.3);
    try t.fill("layers.{d}.attention.o_norm.weight", .{s_idx}, &.{gd}, .BF16, 1.0);
}

fn dsaAttn(t: *Tensors, comptime base: []const u8, args: anytype) !void {
    try mxfp8(t, base ++ ".wq", args, tiny.HEADS * tiny.HD, tiny.D);
    try mxfp8(t, base ++ ".wk", args, tiny.HD, tiny.D);
    try mxfp8(t, base ++ ".wv", args, tiny.HD, tiny.D);
    try mxfp8(t, base ++ ".wo", args, tiny.D, tiny.HEADS * tiny.HD);
    try t.fill(base ++ ".indexer.q_input_norm.weight", args, &.{tiny.D}, .BF16, 1.0);
    try t.fill(base ++ ".indexer.q_input_norm.bias", args, &.{tiny.D}, .BF16, 0.0);
    try mxfp8(t, base ++ ".indexer.wq_b", args, tiny.IH * tiny.IHD, tiny.D);
    try t.rand(base ++ ".indexer.wk.weight", args, &.{ tiny.IHD, tiny.D }, .BF16, 0.05);
    try t.fill(base ++ ".indexer.k_norm.weight", args, &.{tiny.IHD}, .BF16, 1.0);
    try t.fill(base ++ ".indexer.k_norm.bias", args, &.{tiny.IHD}, .BF16, 0.0);
    try t.rand(base ++ ".indexer.weights_proj.weight", args, &.{ tiny.IH, tiny.D }, .BF16, 0.05);
}

fn denseFfnSublayer(t: *Tensors, s_idx: usize) !void {
    try wideConn(t, "layers.{d}.ffn_connection", .{s_idx});
    try t.fill("layers.{d}.ffn_norm.weight", .{s_idx}, &.{tiny.D}, .BF16, 1.0);
    try mxfp8(t, "layers.{d}.ffn.ffn.w1", .{s_idx}, tiny.INTER, tiny.D);
    try mxfp8(t, "layers.{d}.ffn.ffn.w2", .{s_idx}, tiny.D, tiny.INTER);
}

fn moeBlock(t: *Tensors, comptime base: []const u8, args: anytype, has_reader: bool, has_shortcut_norm: bool, use_bg4: bool) !void {
    if (has_reader) {
        try t.rand(base ++ ".shortcut_moe_reader.read_logit", args, &.{tiny.STREAMS}, .F32, 0.3);
    }
    if (has_shortcut_norm) {
        try t.fill(base ++ ".shortcut_moe_pre_norm.weight", args, &.{tiny.D}, .BF16, 1.0);
    }
    try t.rand(base ++ ".gate.weight", args, &.{ tiny.E, tiny.D }, .BF16, 0.05);
    try t.rand(base ++ ".router_biases", args, &.{tiny.E}, .F32, 0.05);
    try t.rand(base ++ ".routed_expert_down_proj.weight", args, &.{ tiny.LATENT, tiny.D }, .BF16, 0.05);
    try t.fill(base ++ ".routed_expert_norm.weight", args, &.{tiny.LATENT}, .BF16, 1.0);
    try t.rand(base ++ ".routed_expert_up_proj.weight", args, &.{ tiny.D, tiny.LATENT }, .BF16, 0.05);
    try mxfp8(t, base ++ ".shared_experts.w1", args, tiny.MOE_INTER, tiny.D);
    try mxfp8(t, base ++ ".shared_experts.w2", args, tiny.D, tiny.MOE_INTER);
    if (!use_bg4) {
        try mxfp4(t, base ++ ".experts.w1", args, &.{ tiny.E, tiny.MOE_INTER }, tiny.LATENT);
        try mxfp4(t, base ++ ".experts.w2", args, &.{ tiny.E, tiny.LATENT }, tiny.MOE_INTER);
    } else {
        // 2-tier BG4v3 (6 hi @ 30/30, 2 lo @ 20/20) with reversed permutation map.
        const meta = try t.a.dupe(i32, &[_]i32{ 3001, 0, 0, 6, 2, 30, 30, 20, 20, tiny.LATENT, tiny.MOE_INTER, 1 });
        try t.put(base ++ ".experts.bg4_meta", args, .I32, &.{12}, std.mem.sliceAsBytes(meta));
        const map = try t.a.dupe(i32, &[_]i32{ 7, 6, 5, 4, 3, 2, 1, 0 });
        try t.put(base ++ ".experts.bg4_map", args, .I32, &.{tiny.E}, std.mem.sliceAsBytes(map));
        const s1 = try t.a.alloc(f32, tiny.LATENT);
        for (s1, 0..) |*v, i| v.* = if ((i & 1) == 0) 1.0 else -1.0;
        try t.put(base ++ ".experts.bg4_sign_w1", args, .F32, &.{tiny.LATENT}, std.mem.sliceAsBytes(s1));
        const s2 = try t.a.alloc(f32, tiny.MOE_INTER);
        for (s2, 0..) |*v, i| v.* = if ((i & 1) == 0) -1.0 else 1.0;
        try t.put(base ++ ".experts.bg4_sign_w2", args, .F32, &.{tiny.MOE_INTER}, std.mem.sliceAsBytes(s2));
        try t.words(base ++ ".experts.bg4_hi.w1.stream", args, &.{ 6, tiny.MOE_INTER, (tiny.LATENT * 30) / 320 });
        try t.fill(base ++ ".experts.bg4_hi.w1.scale", args, &.{ 6, tiny.MOE_INTER }, .F16, 0.03);
        try t.words(base ++ ".experts.bg4_hi.w2.stream", args, &.{ 6, tiny.LATENT, (tiny.MOE_INTER * 30) / 320 });
        try t.fill(base ++ ".experts.bg4_hi.w2.scale", args, &.{ 6, tiny.LATENT }, .F16, 0.03);
        try t.words(base ++ ".experts.bg4_lo.w1.stream", args, &.{ 2, tiny.MOE_INTER, (tiny.LATENT * 20) / 320 });
        try t.fill(base ++ ".experts.bg4_lo.w1.scale", args, &.{ 2, tiny.MOE_INTER }, .F16, 0.03);
        try t.words(base ++ ".experts.bg4_lo.w2.stream", args, &.{ 2, tiny.LATENT, (tiny.MOE_INTER * 20) / 320 });
        try t.fill(base ++ ".experts.bg4_lo.w2.scale", args, &.{ 2, tiny.LATENT }, .F16, 0.03);
    }
}

fn buildTinyFiles(a: std.mem.Allocator, seed: u64, use_bg4: bool) ![]const File {
    var t = Tensors.init(a, seed);
    try t.rand("tok_embeddings.weight", .{}, &.{ tiny.V, tiny.D }, .BF16, 0.1);
    try t.fill("norm.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try t.rand("output.weight", .{}, &.{ tiny.V, tiny.D }, .BF16, 0.05);
    try t.rand("wide_residual_readout.read_logit", .{}, &.{tiny.STREAMS}, .F32, 0.3);

    // Pattern "M-M*EM-":
    // Block 0: sublayer 0 GDP + sublayer 1 dense FFN
    try gdpSublayer(&t, 0);
    try denseFfnSublayer(&t, 1);
    // Block 1: sublayer 2 GDP (no FFN)
    try gdpSublayer(&t, 2);
    // Block 2: sublayer 3 DSA + colocated Shortcut MoE (pattern '*E' spans sublayers 3..4)
    try wideConn(&t, "layers.{d}.attention_connection", .{3});
    try t.fill("layers.{d}.attention_norm.weight", .{3}, &.{tiny.D}, .BF16, 1.0);
    try dsaAttn(&t, "layers.{d}.attention", .{3});
    try wideConn(&t, "layers.{d}.ffn_connection", .{3});
    try t.fill("layers.{d}.ffn_norm.weight", .{3}, &.{tiny.D}, .BF16, 1.0);
    try moeBlock(&t, "layers.{d}", .{3}, true, true, use_bg4);
    // Block 3: sublayer 5 GDP + sublayer 6 dense FFN
    try gdpSublayer(&t, 5);
    try denseFfnSublayer(&t, 6);

    // MTP head always retains native MXFP4 experts even when main trunk uses BG4v3.
    try t.fill("mtp_norm_e.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try t.fill("mtp_norm_h.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try t.fill("mtp_norm.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try mxfp8(&t, "mtp_linear", .{}, tiny.D, tiny.D * 2);
    try t.fill("mtp_layers.0.attention_norm.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try t.fill("mtp_layers.0.ffn_norm.weight", .{}, &.{tiny.D}, .BF16, 1.0);
    try dsaAttn(&t, "mtp_layers.0.attention", .{});
    try moeBlock(&t, "mtp_layers.0", .{}, false, true, false);

    const files = try a.alloc(File, 2);
    files[0] = .{ .name = "config.json", .bytes = if (use_bg4) tiny_bg4_config else tiny_config };
    files[1] = .{ .name = "model.safetensors", .bytes = try t.bytes() };
    return files;
}

pub fn tinyFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return buildTinyFiles(a, seed, false);
}

pub fn tinyBg4Files(a: std.mem.Allocator, seed: u64) ![]const File {
    return buildTinyFiles(a, seed, true);
}
