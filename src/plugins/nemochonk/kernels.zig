//! NemoChonk custom Metal kernels with exact MLX CPU/fallback paths:
//! wide residual step, clamped squared ReLU, GDP causal conv1d+SiLU, single-pass Rank-NH Householder GDP
//! recurrence, Mamba2 gated group RMSNorm, FP8 E4M3FN UE8M0 rounding, sparse MQA online-softmax attention,
//! and fused MXFP4 routed expert w1/w2 decode.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const fp4 = @import("../../sdk/quant/fp4.zig");
const moe_fp4 = @import("../../sdk/blocks/moe/moe_fp4.zig");
const prefill_kernels = @import("prefill_kernels.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;

pub const WIDE_RESIDUAL_SOURCE = kernelSource("plugins/nemochonk/kernels/wide_residual_step.metal");
pub const CLAMPED_RELU2_SOURCE = kernelSource("plugins/nemochonk/kernels/clamped_relu2.metal");
pub const GDP_CONV_SILU_SOURCE = kernelSource("plugins/nemochonk/kernels/gdp_conv_silu.metal");
pub const GDP_RECURRENCE_SOURCE = kernelSource("plugins/nemochonk/kernels/gdp_recurrence.metal");
pub const GDP_MAMBA2_NORM_SOURCE = kernelSource("plugins/nemochonk/kernels/gdp_mamba2_norm.metal");
pub const FP8_ROUND_SOURCE = kernelSource("plugins/nemochonk/kernels/fp8_e4m3_round.metal");
pub const SPARSE_MQA_SOURCE = kernelSource("plugins/nemochonk/kernels/sparse_mqa_attn.metal");
pub const MOE_MXFP4_W1_SOURCE = kernelSource("plugins/nemochonk/kernels/moe_mxfp4_w1.metal");
pub const MOE_MXFP4_W2_SOURCE = kernelSource("plugins/nemochonk/kernels/moe_mxfp4_w2.metal");
pub const LM_HEAD_F32_SOURCE = kernelSource("plugins/nemochonk/kernels/lm_head_f32.metal");
pub const DENSE_LINEAR_SOURCE = kernelSource("plugins/nemochonk/kernels/dense_linear_decode.metal");
pub const MOE_MXFP4_HEADER = fp4.SCALE_HEADER ++ moe_fp4.DOT16;

pub const MOE_FP4_ROWS: c_int = 4;
pub const MOE_FP4_SGS: c_int = 2;
pub const MOE_FP4_MAX_ROWS: c_int = 16;

var wide_kernel: ?mlx.mlx_fast_metal_kernel = null;
var relu2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var conv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdp_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mamba2_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fp8_round_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sparse_mqa_kernel: ?mlx.mlx_fast_metal_kernel = null;
var moe_w1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var moe_w2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var lm_head_f32_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dense_linear_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn runKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    inputs: []const Array,
    s: Stream,
    res: []Array,
) !void {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != res.len) return error.MetalKernelBadOutputCount;
    var got: usize = 0;
    errdefer for (res[0..got]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (res, 0..) |*dst, i| {
        dst.* = mlx.mlx_array_new();
        got = i + 1;
        try mlx.check(mlx.mlx_vector_array_get(dst, ov, i));
    }
}

fn ensureContig(a: Array, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

// ── 1. Wide Residual Step ──

pub const WideStepOut = struct {
    streams: Array,
    out1: Array,
    out2: Array = .{ .ctx = null },

    pub fn deinit(self: *WideStepOut) void {
        if (self.streams.ctx != null) _ = mlx.mlx_array_free(self.streams);
        if (self.out1.ctx != null) _ = mlx.mlx_array_free(self.out1);
        if (self.out2.ctx != null) _ = mlx.mlx_array_free(self.out2);
        self.* = .{ .streams = .{ .ctx = null }, .out1 = .{ .ctx = null }, .out2 = .{ .ctx = null } };
    }
};

pub const WideStepArgs = struct {
    streams: Array, // [R, C, D]
    update: ?Array = null, // [R, D]
    extra_update: ?Array = null, // [R, D]
    write_logit: ?Array = null, // [C]
    ret_logit: ?Array = null, // [C]
    max_forget: f32 = 0.1,
    read_logit1: Array, // [C]
    norm_w1: Array, // [D]
    eps1: f32 = 1e-5,
    read_logit2: ?Array = null, // [C]
    norm_w2: ?Array = null, // [D]
    eps2: f32 = 1e-5,
};

pub fn wideResidualStep(s: Stream, a: WideStepArgs) !WideStepOut {
    const sh = mlx.getShape(a.streams);
    if (sh.len != 3) return error.InvalidWideStreamShape;
    const rows = sh[0];
    const c_dim = sh[1];
    const d_dim = sh[2];
    const dt = mlx.mlx_array_dtype(a.streams);
    const has_write = a.update != null;
    const has_extra = has_write and a.extra_update != null;
    const has_read2 = a.read_logit2 != null and a.norm_w2 != null;

    if (mlx.streamIsGpu(s) and rows > 0 and c_dim >= 1 and c_dim <= 8 and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
        if (wide_kernel == null) {
            const ins = [_][*:0]const u8{
                "streams", "update", "extra_update", "write_logit", "ret_logit",
                "read_logit1", "norm_w1", "read_logit2", "norm_w2", "params",
            };
            const outs = [_][*:0]const u8{ "new_streams", "out1", "out2" };
            wide_kernel = try makeKernel("mlxserve_nemochonk_wide_step", &ins, &outs, WIDE_RESIDUAL_SOURCE, "");
        }
        const st_c = try ensureContig(a.streams, s);
        defer _ = mlx.mlx_array_free(st_c);
        const up_c = if (a.update) |u| try ensureContig(u, s) else st_c;
        defer if (a.update != null) {
            _ = mlx.mlx_array_free(up_c);
        };
        const ex_c = if (a.extra_update) |u| try ensureContig(u, s) else st_c;
        defer if (a.extra_update != null) {
            _ = mlx.mlx_array_free(ex_c);
        };

        const pvals = [_]f32{ a.max_forget, a.eps1, a.eps2 };
        const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{3}, 1, .float32);
        defer _ = mlx.mlx_array_free(p_arr);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const st_shape = [_]c_int{ rows, c_dim, d_dim };
        const out_shape = [_]c_int{ rows, d_dim };
        const dummy_shape = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (has_write) &st_shape else &dummy_shape, if (has_write) 3 else 1, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (has_read2) &out_shape else &dummy_shape, if (has_read2) 2 else 1, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "C", c_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WRITE", @intFromBool(has_write)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXTRA", @intFromBool(has_extra)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "READ2", @intFromBool(has_read2)));

        var outs: [3]Array = undefined;
        try runKernel(wide_kernel.?, cfg, &.{
            st_c,
            up_c,
            ex_c,
            a.write_logit orelse a.read_logit1,
            a.ret_logit orelse a.read_logit1,
            a.read_logit1,
            a.norm_w1,
            a.read_logit2 orelse a.read_logit1,
            a.norm_w2 orelse a.norm_w1,
            p_arr,
        }, s, &outs);
        if (!has_write) {
            _ = mlx.mlx_array_free(outs[0]);
            var keep = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&keep, a.streams));
            outs[0] = keep;
        }
        if (!has_read2) {
            _ = mlx.mlx_array_free(outs[2]);
            outs[2] = .{ .ctx = null };
        }
        return .{ .streams = outs[0], .out1 = outs[1], .out2 = outs[2] };
    }
    return wideResidualStepFallback(s, a);
}

fn wideWriteFallback(s: Stream, streams: Array, update: Array, extra: ?Array, write_logit: Array, ret_logit: Array, max_forget: f32) !Array {
    const dt = mlx.mlx_array_dtype(streams);
    var sf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sf);
    try mlx.check(mlx.mlx_astype(&sf, streams, .float32, s));

    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_astype(&uf, update, .float32, s));
    if (extra) |ex| {
        var ef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ef);
        try mlx.check(mlx.mlx_astype(&ef, ex, .float32, s));
        var sum = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&sum, uf, ef, s));
        _ = mlx.mlx_array_free(uf);
        uf = sum;
    }

    // write = 2 * sigmoid(write_logit)
    var wlf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wlf);
    try mlx.check(mlx.mlx_astype(&wlf, write_logit, .float32, s));
    var wsig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsig);
    try mlx.check(mlx.mlx_sigmoid(&wsig, wlf, s));
    const two = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(two);
    var wg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wg);
    try mlx.check(mlx.mlx_multiply(&wg, wsig, two, s));

    // retention = 1 - max_forget * sigmoid(-ret_logit)
    var rlf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rlf);
    try mlx.check(mlx.mlx_astype(&rlf, ret_logit, .float32, s));
    var neg_rl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_rl);
    try mlx.check(mlx.mlx_negative(&neg_rl, rlf, s));
    var rsig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rsig);
    try mlx.check(mlx.mlx_sigmoid(&rsig, neg_rl, s));
    const mf = mlx.mlx_array_new_float(max_forget);
    defer _ = mlx.mlx_array_free(mf);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, rsig, mf, s));
    var ret = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ret);
    try mlx.check(mlx.mlx_subtract(&ret, one, prod, s));

    const c_dim = mlx.getShape(streams)[1];
    var wg3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wg3);
    try mlx.check(mlx.mlx_reshape(&wg3, wg, &[_]c_int{ 1, c_dim, 1 }, 3, s));
    var ret3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ret3);
    try mlx.check(mlx.mlx_reshape(&ret3, ret, &[_]c_int{ 1, c_dim, 1 }, 3, s));
    var upd3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(upd3);
    try mlx.check(mlx.mlx_expand_dims(&upd3, uf, 1, s));

    var t1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t1);
    try mlx.check(mlx.mlx_multiply(&t1, sf, ret3, s));
    var t2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t2);
    try mlx.check(mlx.mlx_multiply(&t2, upd3, wg3, s));
    var summed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(summed);
    try mlx.check(mlx.mlx_add(&summed, t1, t2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, summed, dt, s));
    return out;
}

fn wideReadNormFallback(s: Stream, streams: Array, read_logit: Array, norm_w: Array, eps: f32) !Array {
    const dt = mlx.mlx_array_dtype(streams);
    const c_dim = mlx.getShape(streams)[1];
    var lf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lf);
    try mlx.check(mlx.mlx_astype(&lf, read_logit, .float32, s));
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, lf, s));
    var sig_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig_t);
    try mlx.check(mlx.mlx_astype(&sig_t, sig, dt, s));
    var sig_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig_f);
    try mlx.check(mlx.mlx_astype(&sig_f, sig_t, .float32, s));
    var g3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g3);
    try mlx.check(mlx.mlx_reshape(&g3, sig_f, &[_]c_int{ 1, c_dim, 1 }, 3, s));
    var sf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sf);
    try mlx.check(mlx.mlx_astype(&sf, streams, .float32, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, sf, g3, s));
    var mixed_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mixed_f);
    try mlx.check(mlx.mlx_sum_axis(&mixed_f, prod, 1, false, s));
    var mixed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mixed);
    try mlx.check(mlx.mlx_astype(&mixed, mixed_f, dt, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_rms_norm(&out, mixed, norm_w, eps, s));
    return out;
}

fn wideResidualStepFallback(s: Stream, a: WideStepArgs) !WideStepOut {
    const st = if (a.update) |u|
        try wideWriteFallback(s, a.streams, u, a.extra_update, a.write_logit.?, a.ret_logit.?, a.max_forget)
    else blk: {
        var dup = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dup);
        try mlx.check(mlx.mlx_array_set(&dup, a.streams));
        break :blk dup;
    };
    errdefer _ = mlx.mlx_array_free(st);
    const out1 = try wideReadNormFallback(s, st, a.read_logit1, a.norm_w1, a.eps1);
    errdefer _ = mlx.mlx_array_free(out1);
    const out2 = if (a.read_logit2 != null and a.norm_w2 != null)
        try wideReadNormFallback(s, st, a.read_logit2.?, a.norm_w2.?, a.eps2)
    else
        Array{ .ctx = null };
    return .{ .streams = st, .out1 = out1, .out2 = out2 };
}

// ── 2. Clamped Squared ReLU ──

pub fn clampedRelu2(s: Stream, x: Array, clamp_scale: f32, round_mid: bool) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const n = mlx.mlx_array_size(x);
    if (mlx.streamIsGpu(s) and n > 0 and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
        if (relu2_kernel == null) {
            const ins = [_][*:0]const u8{ "x", "params", "numel" };
            const outs = [_][*:0]const u8{"y"};
            relu2_kernel = try makeKernel("mlxserve_nemochonk_clamped_relu2", &ins, &outs, CLAMPED_RELU2_SOURCE, "");
        }
        const xc = try ensureContig(x, s);
        defer _ = mlx.mlx_array_free(xc);
        const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
        const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
        defer _ = mlx.mlx_array_free(p_arr);
        const n64: i64 = @intCast(n);
        const n_arr = mlx.mlx_array_new_data(&n64, &[_]c_int{1}, 1, .int64);
        defer _ = mlx.mlx_array_free(n_arr);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const sh = mlx.getShape(xc);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
        const blocks: usize = @min((n + 255) / 256, 65535);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, @intCast(blocks), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROUND_MID", @intFromBool(round_mid)));

        var outs: [1]Array = undefined;
        try runKernel(relu2_kernel.?, cfg, &.{ xc, p_arr, n_arr }, s, &outs);
        return outs[0];
    }
    return clampedRelu2Fallback(s, x, clamp_scale, round_mid);
}

fn clampedRelu2Fallback(s: Stream, x: Array, clamp_scale: f32, round_mid: bool) !Array {
    const dt = mlx.mlx_array_dtype(x);
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    const inv = mlx.mlx_array_new_float(1.0 / clamp_scale);
    defer _ = mlx.mlx_array_free(inv);
    const sc = mlx.mlx_array_new_float(clamp_scale);
    defer _ = mlx.mlx_array_free(sc);
    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, xf, inv, s));
    var th = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(th);
    try mlx.check(mlx.mlx_tanh(&th, scaled, s));
    var clamped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clamped);
    try mlx.check(mlx.mlx_multiply(&clamped, th, sc, s));
    if (round_mid and dt != .float32) {
        var mid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid);
        try mlx.check(mlx.mlx_astype(&mid, clamped, dt, s));
        var back = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&back, mid, .float32, s));
        _ = mlx.mlx_array_free(clamped);
        clamped = back;
    }
    var rel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rel);
    try mlx.check(mlx.mlx_maximum(&rel, clamped, zero, s));
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_multiply(&sq, rel, rel, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, sq, dt, s));
    return out;
}

// ── 3. GDP Causal Conv1d + SiLU ──

pub const ConvOut = struct {
    y: Array,
    new_state: Array,
};

pub fn gdpConvSilu(s: Stream, x: Array, conv_state: Array, conv_w: Array) !ConvOut {
    const xsh = mlx.getShape(x); // [B, SEQ, C]
    const wsh = mlx.getShape(conv_w); // [C, K]
    if (xsh.len != 3 or wsh.len != 2) return error.InvalidConvShape;
    const b = xsh[0];
    const seq = xsh[1];
    const c_dim = xsh[2];
    const k_dim = wsh[1];
    const dt = mlx.mlx_array_dtype(x);

    if (mlx.streamIsGpu(s) and b > 0 and seq > 0 and c_dim > 0 and k_dim >= 2 and k_dim <= 8 and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
        if (conv_kernel == null) {
            const ins = [_][*:0]const u8{ "x", "conv_state", "conv_w" };
            const outs = [_][*:0]const u8{ "y", "new_state" };
            conv_kernel = try makeKernel("mlxserve_nemochonk_gdp_conv_silu", &ins, &outs, GDP_CONV_SILU_SOURCE, "");
        }
        const xc = try ensureContig(x, s);
        defer _ = mlx.mlx_array_free(xc);
        const stc = try ensureContig(conv_state, s);
        defer _ = mlx.mlx_array_free(stc);
        const wc = try ensureContig(conv_w, s);
        defer _ = mlx.mlx_array_free(wc);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const y_shape = [_]c_int{ b, seq, c_dim };
        const ns_shape = [_]c_int{ b, k_dim - 1, c_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ns_shape, 3, dt));
        const gx: c_int = @divTrunc(c_dim + 255, 256) * 256;
        const tiles_t: c_int = @divTrunc(seq + 15, 16);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, tiles_t, b));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "C", c_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));

        var outs: [2]Array = undefined;
        try runKernel(conv_kernel.?, cfg, &.{ xc, stc, wc }, s, &outs);
        return .{ .y = outs[0], .new_state = outs[1] };
    }
    return gdpConvSiluFallback(s, x, conv_state, conv_w);
}

fn gdpConvSiluFallback(s: Stream, x: Array, conv_state: Array, conv_w: Array) !ConvOut {
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(conv_w);
    const b = xsh[0];
    const seq = xsh[1];
    const c_dim = xsh[2];
    const k_dim = wsh[1];
    const dt = mlx.mlx_array_dtype(x);

    const cat_in = [_]Array{ conv_state, x };
    const cat_vec = mlx.mlx_vector_array_new_data(&cat_in, 2);
    defer _ = mlx.mlx_vector_array_free(cat_vec);
    var buf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_concatenate_axis(&buf, cat_vec, 1, s));

    // New conv state: last K-1 rows along axis 1.
    const total_len = seq + k_dim - 1;
    var new_state = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(new_state);
    try mlx.check(mlx.mlx_slice(&new_state, buf, &[_]c_int{ 0, total_len - (k_dim - 1), 0 }, 3, &[_]c_int{ b, total_len, c_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    // Depthwise conv1d via mlx_conv1d (groups = C): w needs shape [C, K, 1] in f32.
    var buf_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(buf_f);
    try mlx.check(mlx.mlx_astype(&buf_f, buf, .float32, s));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_astype(&wf, conv_w, .float32, s));
    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, wf, &[_]c_int{ c_dim, k_dim, 1 }, 3, s));
    var conv_y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_y);
    try mlx.check(mlx.mlx_conv1d(&conv_y, buf_f, w3, 1, 0, 1, c_dim, s));

    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, conv_y, s));
    var silu_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu_f);
    try mlx.check(mlx.mlx_multiply(&silu_f, conv_y, sig, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_astype(&y, silu_f, dt, s));
    return .{ .y = y, .new_state = new_state };
}

// ── 4. Single-Pass Rank-NH Householder GDP Recurrence ──

pub const GdpRecOut = struct {
    o: Array, // [B, SEQ, H, DV]
    state: Array, // [B, H, DV, DK] f32
    state_seq: Array = .{ .ctx = null }, // [B, SEQ, H, DV, DK] f32 when capture=true
};

pub const GdpRecArgs = struct {
    q: Array, // [B, SEQ, H, DK]
    k: Array, // [B, SEQ, H, NH, DK]
    v: Array, // [B, SEQ, H, NH, DV]
    decay: Array, // [B, SEQ, H]
    beta_logits: Array, // [B, SEQ, H, NH]
    a_log: Array, // [H]
    dt_bias: Array, // [H]
    state_in: Array, // [B, H, DV, DK] f32
    has_lower_bound: bool = false,
    lower_bound: f32 = -20.0,
    capture: bool = false,
};

fn gdpTileBv(dv: c_int) ?c_int {
    if (dv >= 16 and @rem(dv, 16) == 0) return 16;
    if (dv >= 8 and @rem(dv, 8) == 0) return 8;
    if (dv >= 4 and @rem(dv, 4) == 0) return 4;
    return null;
}

pub fn gdpRecurrence(s: Stream, a: GdpRecArgs) !GdpRecOut {
    const qsh = mlx.getShape(a.q); // [B, SEQ, H, DK]
    const vsh = mlx.getShape(a.v); // [B, SEQ, H, NH, DV]
    if (qsh.len != 4 or vsh.len != 5) return error.InvalidGdpShape;
    const b = qsh[0];
    const seq = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const nh = vsh[3];
    const dv = vsh[4];
    const dt = mlx.mlx_array_dtype(a.q);

    if (!a.capture and seq >= 64) {
        if (try prefill_kernels.gdpWyPrefill(
            s,
            a.q,
            a.k,
            a.v,
            a.decay,
            a.beta_logits,
            a.a_log,
            a.dt_bias,
            a.state_in,
            a.has_lower_bound,
            a.lower_bound,
        )) |wy| {
            return .{ .o = wy.o, .state = wy.state };
        }
    }
    return gdpRecurrenceSequential(s, a, b, seq, h, dk, nh, dv, dt);
}

pub fn gdpRecurrenceSequential(
    s: Stream,
    a: GdpRecArgs,
    b: c_int,
    seq: c_int,
    h: c_int,
    dk: c_int,
    nh: c_int,
    dv: c_int,
    dt: mlx.mlx_dtype,
) !GdpRecOut {
    const bv_opt = gdpTileBv(dv);

    if (mlx.streamIsGpu(s) and b > 0 and seq > 0 and h > 0 and
        dk >= 32 and dk <= 128 and @rem(dk, 32) == 0 and bv_opt != null and
        nh >= 1 and nh <= 8 and (dt == .bfloat16 or dt == .float16 or dt == .float32))
    {
        const bv = bv_opt.?;
        const nv = @divExact(dv, bv);
        if (gdp_kernel == null) {
            const ins = [_][*:0]const u8{
                "q_in", "k_in", "v_in", "decay", "beta_logits", "a_log", "dt_bias", "state_in", "lb_arr",
            };
            const outs = [_][*:0]const u8{ "o_out", "state_out", "state_seq" };
            gdp_kernel = try makeKernel("mlxserve_nemochonk_gdp_rec", &ins, &outs, GDP_RECURRENCE_SOURCE, "");
        }
        const qc = try ensureContig(a.q, s);
        defer _ = mlx.mlx_array_free(qc);
        const kc = try ensureContig(a.k, s);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try ensureContig(a.v, s);
        defer _ = mlx.mlx_array_free(vc);
        const dc = try ensureContig(a.decay, s);
        defer _ = mlx.mlx_array_free(dc);
        const bc = try ensureContig(a.beta_logits, s);
        defer _ = mlx.mlx_array_free(bc);
        const stc = try ensureContig(a.state_in, s);
        defer _ = mlx.mlx_array_free(stc);

        const lb_val = a.lower_bound;
        const lb_arr = mlx.mlx_array_new_data(&lb_val, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(lb_arr);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const o_shape = [_]c_int{ b, seq, h, dv };
        const s_shape = [_]c_int{ b, h, dv, dk };
        const seq_shape = [_]c_int{ b, seq, h, dv, dk };
        const dummy_shape = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &s_shape, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (a.capture) &seq_shape else &dummy_shape, if (a.capture) 5 else 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, nv, b * h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        inline for (.{
            .{ "H", h },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "NH", nh },
            .{ "BV", bv },
            .{ "CAPTURE", @as(c_int, @intFromBool(a.capture)) },
            .{ "HAS_LB", @as(c_int, @intFromBool(a.has_lower_bound)) },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));

        var outs: [3]Array = undefined;
        try runKernel(gdp_kernel.?, cfg, &.{ qc, kc, vc, dc, bc, a.a_log, a.dt_bias, stc, lb_arr }, s, &outs);
        if (!a.capture) {
            _ = mlx.mlx_array_free(outs[2]);
            outs[2] = .{ .ctx = null };
        }
        return .{ .o = outs[0], .state = outs[1], .state_seq = outs[2] };
    }
    return gdpRecurrenceFallback(s, a);
}

fn l2NormF32(s: Stream, x: Array) !Array {
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_multiply(&sq, xf, xf, s));
    var sum_sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_sq);
    try mlx.check(mlx.mlx_sum_axis(&sum_sq, sq, -1, true, s));
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    var sum_eps = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_eps);
    try mlx.check(mlx.mlx_add(&sum_eps, sum_sq, eps, s));
    var inv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv);
    try mlx.check(mlx.mlx_rsqrt(&inv, sum_eps, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, xf, inv, s));
    return out;
}

fn gdpRecurrenceFallback(s: Stream, a: GdpRecArgs) !GdpRecOut {
    const qsh = mlx.getShape(a.q);
    const vsh = mlx.getShape(a.v);
    const b = qsh[0];
    const seq = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const nh = vsh[3];
    const dv = vsh[4];
    const dt = mlx.mlx_array_dtype(a.q);

    // L2 norm q (scaled by dk^-0.5) and k.
    var qn = try l2NormF32(s, a.q);
    defer _ = mlx.mlx_array_free(qn);
    {
        const qsc = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(dk))));
        defer _ = mlx.mlx_array_free(qsc);
        var qs = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&qs, qn, qsc, s));
        _ = mlx.mlx_array_free(qn);
        qn = qs;
    }
    const kn = try l2NormF32(s, a.k);
    defer _ = mlx.mlx_array_free(kn);
    var vf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vf);
    try mlx.check(mlx.mlx_astype(&vf, a.v, .float32, s));

    // Bounded log decay: -exp(A_log) * softplus(decay + dt_bias)
    var dec_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dec_f);
    try mlx.check(mlx.mlx_astype(&dec_f, a.decay, .float32, s));
    var dtb_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dtb_f);
    try mlx.check(mlx.mlx_astype(&dtb_f, a.dt_bias, .float32, s));
    var x_sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_sp);
    try mlx.check(mlx.mlx_add(&x_sp, dec_f, dtb_f, s));
    const thr = mlx.mlx_array_new_float(20.0);
    defer _ = mlx.mlx_array_free(thr);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var le_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(le_mask);
    try mlx.check(mlx.mlx_less_equal(&le_mask, x_sp, thr, s));
    var safe_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_x);
    try mlx.check(mlx.mlx_where(&safe_x, le_mask, x_sp, thr, s));
    var ex = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ex);
    try mlx.check(mlx.mlx_exp(&ex, safe_x, s));
    var ex1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ex1);
    try mlx.check(mlx.mlx_add(&ex1, ex, one, s));
    var lg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_log(&lg, ex1, s));
    var sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp);
    try mlx.check(mlx.mlx_where(&sp, le_mask, lg, x_sp, s));

    var alog_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alog_f);
    try mlx.check(mlx.mlx_astype(&alog_f, a.a_log, .float32, s));
    var aexp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aexp);
    try mlx.check(mlx.mlx_exp(&aexp, alog_f, s));
    var neg_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_a);
    try mlx.check(mlx.mlx_negative(&neg_a, aexp, s));
    var log_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(log_g);
    try mlx.check(mlx.mlx_multiply(&log_g, neg_a, sp, s));
    if (a.has_lower_bound) {
        const lb_a = mlx.mlx_array_new_float(a.lower_bound);
        defer _ = mlx.mlx_array_free(lb_a);
        var cl = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_maximum(&cl, log_g, lb_a, s));
        _ = mlx.mlx_array_free(log_g);
        log_g = cl;
    }
    var g_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_exp);
    try mlx.check(mlx.mlx_exp(&g_exp, log_g, s));

    var beta_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta_f);
    try mlx.check(mlx.mlx_astype(&beta_f, a.beta_logits, .float32, s));
    var beta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta);
    try mlx.check(mlx.mlx_sigmoid(&beta, beta_f, s));

    var state = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(state);
    try mlx.check(mlx.mlx_astype(&state, a.state_in, .float32, s));

    const out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    const seq_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(seq_vec);

    var t: c_int = 0;
    while (t < seq) : (t += 1) {
        // state *= g_exp[:, t, :, None, None]
        var gt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt);
        try mlx.check(mlx.mlx_slice(&gt, g_exp, &[_]c_int{ 0, t, 0 }, 3, &[_]c_int{ b, t + 1, h }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var gt4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt4);
        try mlx.check(mlx.mlx_reshape(&gt4, gt, &[_]c_int{ b, h, 1, 1 }, 4, s));
        var st_dec = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&st_dec, state, gt4, s));
        _ = mlx.mlx_array_free(state);
        state = st_dec;

        var m: c_int = 0;
        while (m < nh) : (m += 1) {
            var km = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(km);
            try mlx.check(mlx.mlx_slice(&km, kn, &[_]c_int{ 0, t, 0, m, 0 }, 5, &[_]c_int{ b, t + 1, h, m + 1, dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var km4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(km4);
            try mlx.check(mlx.mlx_reshape(&km4, km, &[_]c_int{ b, h, 1, dk }, 4, s));

            var vm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vm);
            try mlx.check(mlx.mlx_slice(&vm, vf, &[_]c_int{ 0, t, 0, m, 0 }, 5, &[_]c_int{ b, t + 1, h, m + 1, dv }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var vm3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vm3);
            try mlx.check(mlx.mlx_reshape(&vm3, vm, &[_]c_int{ b, h, dv }, 3, s));

            var bm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bm);
            try mlx.check(mlx.mlx_slice(&bm, beta, &[_]c_int{ 0, t, 0, m }, 4, &[_]c_int{ b, t + 1, h, m + 1 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var bm3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bm3);
            try mlx.check(mlx.mlx_reshape(&bm3, bm, &[_]c_int{ b, h, 1 }, 3, s));

            var sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sk);
            try mlx.check(mlx.mlx_multiply(&sk, state, km4, s));
            var v_pred = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_pred);
            try mlx.check(mlx.mlx_sum_axis(&v_pred, sk, -1, false, s));

            var diff = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(diff);
            try mlx.check(mlx.mlx_subtract(&diff, vm3, v_pred, s));
            var delta = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(delta);
            try mlx.check(mlx.mlx_multiply(&delta, diff, bm3, s));
            var delta4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(delta4);
            try mlx.check(mlx.mlx_reshape(&delta4, delta, &[_]c_int{ b, h, dv, 1 }, 4, s));
            var upd = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(upd);
            try mlx.check(mlx.mlx_multiply(&upd, delta4, km4, s));
            var st_next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&st_next, state, upd, s));
            _ = mlx.mlx_array_free(state);
            state = st_next;
        }

        // Read output: o_t = sum(state * q_t[:, None, :], -1)
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_slice(&qt, qn, &[_]c_int{ 0, t, 0, 0 }, 4, &[_]c_int{ b, t + 1, h, dk }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var qt4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt4);
        try mlx.check(mlx.mlx_reshape(&qt4, qt, &[_]c_int{ b, h, 1, dk }, 4, s));
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, state, qt4, s));
        var ot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ot);
        try mlx.check(mlx.mlx_sum_axis(&ot, sq, -1, false, s));
        var ot4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ot4);
        try mlx.check(mlx.mlx_reshape(&ot4, ot, &[_]c_int{ b, 1, h, dv }, 4, s));
        _ = mlx.mlx_vector_array_append_value(out_vec, ot4);

        if (a.capture) {
            var st5 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(st5);
            try mlx.check(mlx.mlx_reshape(&st5, state, &[_]c_int{ b, 1, h, dv, dk }, 5, s));
            _ = mlx.mlx_vector_array_append_value(seq_vec, st5);
        }
    }

    var o_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o_f);
    try mlx.check(mlx.mlx_concatenate_axis(&o_f, out_vec, 1, s));
    var o_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o_out);
    try mlx.check(mlx.mlx_astype(&o_out, o_f, dt, s));

    var state_seq: Array = .{ .ctx = null };
    if (a.capture) {
        state_seq = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(state_seq);
        try mlx.check(mlx.mlx_concatenate_axis(&state_seq, seq_vec, 1, s));
    }
    return .{ .o = o_out, .state = state, .state_seq = state_seq };
}

// ── 5. Mamba2 Gated Group RMSNorm (`norm_before_gate = False`) ──

pub fn gdpMamba2Norm(s: Stream, x: Array, gate: Array, weight: Array, eps: f32) !Array {
    const sh = mlx.getShape(x); // [R, H, DV]
    if (sh.len != 3) return error.InvalidMamba2NormShape;
    const rows = sh[0];
    const h = sh[1];
    const dv = sh[2];
    const dt = mlx.mlx_array_dtype(x);

    if (mlx.streamIsGpu(s) and rows > 0 and h > 0 and dv > 0 and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
        if (mamba2_norm_kernel == null) {
            const ins = [_][*:0]const u8{ "x", "gate", "weight", "eps_arr" };
            const outs = [_][*:0]const u8{"out"};
            mamba2_norm_kernel = try makeKernel("mlxserve_nemochonk_mamba2_norm", &ins, &outs, GDP_MAMBA2_NORM_SOURCE, "");
        }
        const xc = try ensureContig(x, s);
        defer _ = mlx.mlx_array_free(xc);
        const gc = try ensureContig(gate, s);
        defer _ = mlx.mlx_array_free(gc);
        const eps_arr = mlx.mlx_array_new_data(&eps, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(eps_arr);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ rows, h * dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, h, rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DV", dv));

        var outs: [1]Array = undefined;
        try runKernel(mamba2_norm_kernel.?, cfg, &.{ xc, gc, weight, eps_arr }, s, &outs);
        return outs[0];
    }

    // Exact CPU/fallback: norm(x * silu(gate)) * weight per group [H, DV]
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var gf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gf);
    try mlx.check(mlx.mlx_astype(&gf, gate, .float32, s));
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gf, s));
    var sg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg);
    try mlx.check(mlx.mlx_multiply(&sg, gf, sig, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, xf, sg, s));
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_multiply(&sq, gated, gated, s));
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, sq, -1, true, s));
    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    var m_eps = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m_eps);
    try mlx.check(mlx.mlx_add(&m_eps, mean, eps_a, s));
    var inv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv);
    try mlx.check(mlx.mlx_rsqrt(&inv, m_eps, s));
    var normed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(normed);
    try mlx.check(mlx.mlx_multiply(&normed, gated, inv, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, normed, &[_]c_int{ rows, h * dv }, 2, s));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_astype(&wf, weight, .float32, s));
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, flat, wf, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, scaled, dt, s));
    return out;
}

// ── 6. FP8 E4M3FN UE8M0 Group Rounding ──

pub fn fp8RoundGroup(s: Stream, x: Array, group: c_int, amax_floor: f32) !Array {
    const sh = mlx.getShape(x);
    if (sh.len == 0 or @rem(sh[sh.len - 1], group) != 0) return error.InvalidFp8GroupShape;
    const total = mlx.mlx_array_size(x);
    const n_groups: c_int = @intCast(total / @as(usize, @intCast(group)));
    const dt = mlx.mlx_array_dtype(x);

    if (mlx.streamIsGpu(s) and n_groups > 0 and (dt == .bfloat16 or dt == .float16 or dt == .float32)) {
        if (fp8_round_kernel == null) {
            const ins = [_][*:0]const u8{ "x", "floor_arr" };
            const outs = [_][*:0]const u8{"y"};
            fp8_round_kernel = try makeKernel("mlxserve_nemochonk_fp8_round", &ins, &outs, FP8_ROUND_SOURCE, "");
        }
        const xc = try ensureContig(x, s);
        defer _ = mlx.mlx_array_free(xc);
        const fl_arr = mlx.mlx_array_new_data(&amax_floor, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(fl_arr);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, n_groups, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", group));

        var outs: [1]Array = undefined;
        try runKernel(fp8_round_kernel.?, cfg, &.{ xc, fl_arr }, s, &outs);
        return outs[0];
    }
    return fp8RoundFallback(s, x, group, amax_floor);
}

fn fp8E4m3RoundScalar(v: f32) f32 {
    if (std.math.isNan(v)) return v;
    const clamped = std.math.clamp(v, -448.0, 448.0);
    const a = @abs(clamped);
    var qa: f32 = 0.0;
    if (a >= 0.015625) {
        var u: u32 = @bitCast(a);
        const rb: u32 = (u >> 20) & 1;
        u = (u + 0x7FFFF + rb) & 0xFFF00000;
        qa = @bitCast(u);
    } else if (a > 0.0) {
        // Round half to even on exact midpoints in subnormal range.
        const scaled = a * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        const q = if (frac > 0.5) fl + 1.0 else if (frac < 0.5) fl else if (@mod(fl, 2.0) != 0.0) fl + 1.0 else fl;
        qa = q * (1.0 / 512.0);
    }
    return if (clamped < 0.0) -qa else qa;
}

fn fp8RoundFallback(s: Stream, x: Array, group: c_int, amax_floor: f32) !Array {
    const dt = mlx.mlx_array_dtype(x);
    const sh = mlx.getShape(x);
    const total = mlx.mlx_array_size(x);
    const g: usize = @intCast(group);
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, xf, false, s));
    try mlx.check(mlx.mlx_array_eval(xc));
    const src = (mlx.mlx_array_data_float32(xc) orelse return error.NoData)[0..total];
    const buf = try std.heap.c_allocator.alloc(f32, total);
    defer std.heap.c_allocator.free(buf);
    var off: usize = 0;
    while (off < total) : (off += g) {
        var amax: f32 = amax_floor;
        for (src[off .. off + g]) |v| {
            const av = @abs(v);
            if (std.math.isNan(v) or av > amax) amax = av;
        }
        const s0: f32 = amax / 448.0;
        const sb: u32 = (@as(u32, @bitCast(s0)) +% 0x7FFFFF) & 0x7F800000;
        const sc: f32 = @bitCast(sb);
        const inv: f32 = if (sc == 0.0) 0.0 else 1.0 / sc;
        for (src[off .. off + g], buf[off .. off + g]) |v, *dst| {
            dst.* = fp8E4m3RoundScalar(v * inv) * sc;
        }
    }
    const f_arr = mlx.mlx_array_new_data(buf.ptr, sh.ptr, @intCast(sh.len), .float32);
    defer _ = mlx.mlx_array_free(f_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f_arr, dt, s));
    return out;
}

// ── 7. Sparse MQA Attention over Top-K Indices ──

pub fn sparseMqaAttn(
    s: Stream,
    q: Array, // [S, H, HD]
    k_cache: Array, // [T, K_STRIDE]
    v_cache: Array, // [T, HD]
    indices: Array, // [S, TOPK] int32
    scale: f32,
) !Array {
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(k_cache);
    const ish = mlx.getShape(indices);
    if (qsh.len != 3 or ksh.len != 2 or ish.len != 2) return error.InvalidSparseMqaShape;
    const seq = qsh[0];
    const h = qsh[1];
    const hd = qsh[2];
    const k_stride = ksh[1];
    const topk = ish[1];
    const dt = mlx.mlx_array_dtype(q);

    if (mlx.streamIsGpu(s) and seq > 0 and h > 0 and hd >= 32 and hd <= 256 and @rem(hd, 32) == 0 and
        (dt == .bfloat16 or dt == .float16 or dt == .float32))
    {
        if (try prefill_kernels.sparseMqaSplitAttn(s, q, k_cache, v_cache, indices, scale)) |sp_out| {
            return sp_out;
        }
        if (try prefill_kernels.sparseMqaNaxAttn(s, q, k_cache, v_cache, indices, scale)) |nax_out| {
            return nax_out;
        }
        if (sparse_mqa_kernel == null) {
            const ins = [_][*:0]const u8{ "q", "k_cache", "v_cache", "indices", "scale_arr" };
            const outs = [_][*:0]const u8{"out"};
            sparse_mqa_kernel = try makeKernel("mlxserve_nemochonk_sparse_mqa", &ins, &outs, SPARSE_MQA_SOURCE, "");
        }
        const qc = try ensureContig(q, s);
        defer _ = mlx.mlx_array_free(qc);
        const kc = try ensureContig(k_cache, s);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try ensureContig(v_cache, s);
        defer _ = mlx.mlx_array_free(vc);
        const ic = try ensureContig(indices, s);
        defer _ = mlx.mlx_array_free(ic);
        const sc_arr = mlx.mlx_array_new_data(&scale, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc_arr);

        const nsg: c_int = if (h >= 24) 16 else if (h >= 8) 8 else 4;
        const h_per_sg: c_int = @divTrunc(h + nsg - 1, nsg);
        const bk: c_int = if (dt == .float32) 4 else 8;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, qsh.ptr, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nsg * 32, 1, seq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        inline for (.{
            .{ "H", h },
            .{ "HD", hd },
            .{ "K_STRIDE", k_stride },
            .{ "TOPK", topk },
            .{ "NSG", nsg },
            .{ "H_PER_SG", h_per_sg },
            .{ "BK", bk },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));

        var outs: [1]Array = undefined;
        try runKernel(sparse_mqa_kernel.?, cfg, &.{ qc, kc, vc, ic, sc_arr }, s, &outs);
        return outs[0];
    }

    // CPU/fallback: gather K_sel [S, TOPK, HD], V_sel [S, TOPK, HD] and run softmax attention.
    var k_only = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_only);
    try mlx.check(mlx.mlx_slice(&k_only, k_cache, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ksh[0], hd }, 2, &[_]c_int{ 1, 1 }, 2, s));

    const zero_i = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero_i);
    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_greater_equal(&valid, indices, zero_i, s));
    var safe_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_idx);
    try mlx.check(mlx.mlx_maximum(&safe_idx, indices, zero_i, s));

    var k_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_sel);
    try mlx.check(mlx.mlx_take_axis(&k_sel, k_only, safe_idx, 0, s)); // [S, TOPK, HD]
    var v_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_sel);
    try mlx.check(mlx.mlx_take_axis(&v_sel, v_cache, safe_idx, 0, s)); // [S, TOPK, HD]

    var qf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qf);
    try mlx.check(mlx.mlx_astype(&qf, q, .float32, s));
    var kf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kf);
    try mlx.check(mlx.mlx_astype(&kf, k_sel, .float32, s));
    var vf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vf);
    try mlx.check(mlx.mlx_astype(&vf, v_sel, .float32, s));

    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_swapaxes(&kt, kf, -1, -2, s)); // [S, HD, TOPK]
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_matmul(&scores, qf, kt, s)); // [S, H, TOPK]
    const sc_a = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(sc_a);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, scores, sc_a, s));

    var valid3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid3);
    try mlx.check(mlx.mlx_reshape(&valid3, valid, &[_]c_int{ seq, 1, topk }, 3, s));
    const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, valid3, scaled, neg_inf, s));

    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, masked, -1, true, s));
    var out_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f);
    try mlx.check(mlx.mlx_matmul(&out_f, probs, vf, s)); // [S, H, HD]
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, out_f, dt, s));
    return out;
}

// ── 8. Fused MXFP4 Non-Gated Routed MoE Decode (1..16 rows) ──

pub fn moeMxfp4Decode(
    s: Stream,
    x: Array, // [R, latent]
    w1_q: Array, // [E, inter, latent/8] u32
    w1_s: Array, // [E, inter, latent/32] u8
    w2_q: Array, // [E, latent, inter/8] u32
    w2_s: Array, // [E, latent, inter/32] u8
    inds: Array, // [R, TOPK] u32
    scores: Array, // [R, TOPK] f32 or T
    clamp_scale: f32,
) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(w1_q) != .uint32 or mlx.mlx_array_dtype(w1_s) != .uint8 or
        mlx.mlx_array_dtype(w2_q) != .uint32 or mlx.mlx_array_dtype(w2_s) != .uint8) return null;
    const xsh = mlx.getShape(x);
    const w1sh = mlx.getShape(w1_q);
    const w2sh = mlx.getShape(w2_q);
    const ish = mlx.getShape(inds);
    if (xsh.len != 2 or w1sh.len != 3 or w2sh.len != 3 or ish.len != 2) return null;
    const rows = xsh[0];
    const latent = xsh[1];
    const inter = w1sh[1];
    const topk = ish[1];
    if (rows < 1 or rows > MOE_FP4_MAX_ROWS or topk < 1 or ish[0] != rows) return null;
    if (w1sh[2] * 8 != latent or w2sh[1] != latent or w2sh[2] * 8 != inter) return null;
    if (@rem(latent, 32) != 0 or @rem(inter, 32) != 0 or
        @rem(inter, MOE_FP4_ROWS * MOE_FP4_SGS) != 0 or @rem(latent, MOE_FP4_ROWS * MOE_FP4_SGS) != 0) return null;

    if (moe_w1_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "w1_q", "w1_scales", "inds", "params" };
        const outs = [_][*:0]const u8{"y"};
        moe_w1_kernel = try makeKernel("mlxserve_nemochonk_moe_mxfp4_w1", &ins, &outs, MOE_MXFP4_W1_SOURCE, MOE_MXFP4_HEADER);
    }
    if (moe_w2_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "w2_q", "w2_scales", "inds", "scores" };
        const outs = [_][*:0]const u8{"y"};
        moe_w2_kernel = try makeKernel("mlxserve_nemochonk_moe_mxfp4_w2", &ins, &outs, MOE_MXFP4_W2_SOURCE, MOE_MXFP4_HEADER);
    }

    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    var ind_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ind_u);
    try mlx.check(mlx.mlx_astype(&ind_u, inds, .uint32, s));
    const indc = try ensureContig(ind_u, s);
    defer _ = mlx.mlx_array_free(indc);
    var sc_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_f);
    try mlx.check(mlx.mlx_astype(&sc_f, scores, .float32, s));
    const scc = try ensureContig(sc_f, s);
    defer _ = mlx.mlx_array_free(scc);

    const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);

    // Dispatch 1: w1 + clamped_relu2 -> act [R * TOPK, inter]
    const c1 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c1);
    const act_shape = [_]c_int{ rows * topk, inter };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &act_shape, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c1, 32, @divExact(inter, MOE_FP4_ROWS), rows * topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c1, 32, MOE_FP4_SGS, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "T", dt));
    inline for (.{
        .{ "ROWS", MOE_FP4_ROWS },
        .{ "N", inter },
        .{ "K", latent },
        .{ "TOPK", topk },
        .{ "GS", @as(c_int, 32) },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c1, kv[0], kv[1]));
    var o1: [1]Array = undefined;
    try runKernel(moe_w1_kernel.?, c1, &.{ xc, w1_q, w1_s, indc, p_arr }, s, &o1);
    defer _ = mlx.mlx_array_free(o1[0]);

    // Dispatch 2: w2 + split-expert score-weighted reduce -> y [R, latent]
    const e_sgs: c_int = @min(topk, 5);
    const w2_rows: c_int = if (rows <= 2 and @rem(latent, 2) == 0) 2 else MOE_FP4_ROWS;
    const c2 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c2);
    const y_shape = [_]c_int{ rows, latent };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &y_shape, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c2, 32, @divExact(latent, w2_rows) * e_sgs, rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c2, 32, e_sgs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c2, "T", dt));
    inline for (.{
        .{ "ROWS", w2_rows },
        .{ "H", latent },
        .{ "I", inter },
        .{ "TOPK", topk },
        .{ "GS", @as(c_int, 32) },
        .{ "E_SGS", e_sgs },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c2, kv[0], kv[1]));
    var o2: [1]Array = undefined;
    try runKernel(moe_w2_kernel.?, c2, &.{ o1[0], w2_q, w2_s, indc, scc }, s, &o2);
    return o2[0];
}

// ── 9. Exact BF16/F16/F32 weight -> F32 logits LM head (`unemb_logits_in_fp32`) ──

pub fn matvecRowTile(rows: c_int) c_int {
    if (rows <= 1) return 1;
    if (rows <= 2) return 2;
    if (rows <= 4) return 4;
    return 8;
}

pub fn matvecTile(rows: c_int, out_dim: c_int, is_lm_head: bool) struct { sn: c_int, tm: c_int } {
    if (is_lm_head and out_dim >= 16384) {
        return if (rows == 2) .{ .sn = 8, .tm = 2 } else .{ .sn = 16, .tm = 2 };
    }
    return .{ .sn = 32, .tm = 1 };
}

pub fn lmHeadF32(s: Stream, x: Array, w: Array) !Array {
    // x: [B, S, D] or [R, D]; w: [V, D]. Returns [..., V] in float32.
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(w);
    if (xsh.len < 2 or wsh.len != 2) return error.InvalidLmHeadShape;
    const d = wsh[1];
    const v = wsh[0];
    if (xsh[xsh.len - 1] != d) return error.InvalidLmHeadShape;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |dim| rows *= dim;
    const xdt = mlx.mlx_array_dtype(x);
    const wdt = mlx.mlx_array_dtype(w);

    if (mlx.streamIsGpu(s) and rows > 0 and rows <= 16 and v > 0 and d > 0 and
        (wdt == .bfloat16 or wdt == .float16 or wdt == .float32) and
        (xdt == wdt or wdt == .float32 or xdt != .float32))
    {
        if (lm_head_f32_kernel == null) {
            const ins = [_][*:0]const u8{ "x", "w" };
            const outs = [_][*:0]const u8{"out"};
            lm_head_f32_kernel = try makeKernel("mlxserve_nemochonk_lm_head_f32", &ins, &outs, LM_HEAD_F32_SOURCE, "");
        }
        var x_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_cast);
        if (xdt != wdt) {
            try mlx.check(mlx.mlx_astype(&x_cast, x, wdt, s));
        } else {
            _ = mlx.mlx_array_set(&x_cast, x);
        }
        const xc = try ensureContig(x_cast, s);
        defer _ = mlx.mlx_array_free(xc);
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, d }, 2, s));
        const wc = try ensureContig(w, s);
        defer _ = mlx.mlx_array_free(wc);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        var out_sh: [4]c_int = undefined;
        for (xsh[0 .. xsh.len - 1], 0..) |dim, i| out_sh[i] = dim;
        out_sh[xsh.len - 1] = v;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, xsh.len, .float32));
        const rt: c_int = matvecRowTile(rows);
        const gz: c_int = @divTrunc(rows + rt - 1, rt);
        const tile = matvecTile(rows, v, true);
        const rows_per_tg: c_int = 4 * @divExact(@as(c_int, 32), tile.sn) * tile.tm;
        const n_tg: c_int = @divTrunc(v + rows_per_tg - 1, rows_per_tg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tg * 128, 1, gz));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", wdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RT", rt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SN", tile.sn));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TM", tile.tm));

        var outs: [1]Array = undefined;
        try runKernel(lm_head_f32_kernel.?, cfg, &.{ x2, wc }, s, &outs);
        return outs[0];
    }

    // CPU fallback or wide prefill: chunk along vocab if huge so temp F32 weight stays bounded.
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    const chunk_v: c_int = 4096;
    if (v <= chunk_v) {
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        try mlx.check(mlx.mlx_astype(&wf, w, .float32, s));
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, wf, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_matmul(&out, xf, wt, s));
        return out;
    }
    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    var v0: c_int = 0;
    while (v0 < v) : (v0 += chunk_v) {
        const v1 = @min(v, v0 + chunk_v);
        var wsl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsl);
        try mlx.check(mlx.mlx_slice(&wsl, w, &[_]c_int{ v0, 0 }, 2, &[_]c_int{ v1, d }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        try mlx.check(mlx.mlx_astype(&wf, wsl, .float32, s));
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, wf, s));
        var p = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p);
        try mlx.check(mlx.mlx_matmul(&p, xf, wt, s));
        _ = mlx.mlx_vector_array_append_value(parts, p);
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, parts, -1, s));
    return out;
}

// ── 10. Vectorized Multi-Row Dense Linear Decode (1..16 rows) ──

pub fn denseLinearDecode(s: Stream, x: Array, w_nk: Array) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(w_nk);
    if (xsh.len < 2 or xsh.len > 4 or wsh.len != 2) return null;
    const n = wsh[0];
    const k = wsh[1];
    if (n <= 0 or k <= 0 or xsh[xsh.len - 1] != k) return null;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |dim| rows *= dim;
    if (rows < 1 or rows > 16) return null;
    // True-serial benchmarks on both M4 Pro and M5 Ultra show stock mlx_matmul wins for R=2..12
    // (MTP verify and batched decode c=2..8); keep bit-exact 32-lane FP32 matvec at R=1 and R=13..16.
    if (rows >= 2 and rows <= 12) return null;
    const wdt = mlx.mlx_array_dtype(w_nk);
    if (wdt != .bfloat16 and wdt != .float16 and wdt != .float32) return null;
    if (mlx.mlx_array_dtype(x) != wdt) return null;

    if (dense_linear_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "w" };
        const outs = [_][*:0]const u8{"out"};
        dense_linear_kernel = try makeKernel("mlxserve_nemochonk_dense_linear", &ins, &outs, DENSE_LINEAR_SOURCE, "");
    }
    const xc = try ensureContig(x, s);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));
    const wc = try ensureContig(w_nk, s);
    defer _ = mlx.mlx_array_free(wc);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    var out_sh: [4]c_int = undefined;
    for (xsh[0 .. xsh.len - 1], 0..) |dim, i| out_sh[i] = dim;
    out_sh[xsh.len - 1] = n;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, xsh.len, wdt));
    const rt: c_int = matvecRowTile(rows);
    const gz: c_int = @divTrunc(rows + rt - 1, rt);
    const tile = matvecTile(rows, n, false);
    const rows_per_tg: c_int = 4 * @divExact(@as(c_int, 32), tile.sn) * tile.tm;
    const n_tg: c_int = @divTrunc(n + rows_per_tg - 1, rows_per_tg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tg * 128, 1, gz));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", wdt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RT", rt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SN", tile.sn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TM", tile.tm));

    var outs: [1]Array = undefined;
    try runKernel(dense_linear_kernel.?, cfg, &.{ x2, wc }, s, &outs);
    return outs[0];
}
