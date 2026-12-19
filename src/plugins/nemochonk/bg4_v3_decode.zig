//! NemoChonk BG4v3 fused and zero-sync GPU-grouped decode kernels (R = 1..32).
//! Universal M1-M5+ safe (TG <= 256, TG mem <= 8 KiB, zero <metal_tensor> / NAX).
//! Reads each shared expert's weights once across tokens in MTP verify (R=2..4) and batched decode (c=4/c=8).

const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const bg4_v3 = @import("bg4_v3.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Layer = bg4_v3.Layer;

pub const BG4_DECODE_PREP_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_decode_prep.metal");
pub const BG4_W1_GROUPED_RHT256_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_w1_grouped_rht256.metal");
pub const BG4_W2_GROUPED_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_w2_grouped.metal");
pub const BG4_DECODE_REDUCE_SOURCE = kernelSource("plugins/nemochonk/kernels/bg4_decode_reduce.metal");

var decode_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var w1_grouped_rht256_kernel: ?mlx.mlx_fast_metal_kernel = null;
var w2_grouped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var decode_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;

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

pub const PrepOut = struct { x_rot: Array, groups: Array };

pub fn launchDecodePrep(
    s: Stream,
    layer: *const Layer,
    latent: Array,
    inds_u32: Array,
    rows: c_int,
    topk: c_int,
    bm: c_int,
) !PrepOut {
    if (decode_prep_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "signs", "bg4_map", "inds" };
        const outs = [_][*:0]const u8{ "x_rot", "groups" };
        decode_prep_kernel = try makeKernel("mlxserve_nemochonk_bg4_decode_prep", &ins, &outs, BG4_DECODE_PREP_SOURCE, "");
    }
    const xc = try ensureContig(latent, s);
    defer _ = mlx.mlx_array_free(xc);
    const dt = mlx.mlx_array_dtype(xc);
    const l_dim: c_int = @intCast(layer.latent_dim);
    const pairs = rows * topk;
    var inds_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_flat);
    try mlx.check(mlx.mlx_reshape(&inds_flat, inds_u32, &[_]c_int{pairs}, 1, s));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, rows + 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, l_dim }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{pairs * (bm + 2)}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", l_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROT", @intCast(layer.rot_w1)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", @intCast(layer.num_experts)));

    var out: [2]Array = undefined;
    try runKernel(decode_prep_kernel.?, cfg, &.{ xc, layer.sign_w1, layer.map, inds_flat }, s, &out);
    return .{ .x_rot = out[0], .groups = out[1] };
}

pub fn launchW1GroupedRht256(
    s: Stream,
    layer: *const Layer,
    x_rot: Array,
    inds_u32: Array,
    groups_opt: ?Array,
    rows: c_int,
    topk: c_int,
    bm: c_int,
    clamp_scale: f32,
) !Array {
    if (w1_grouped_rht256_kernel == null) {
        const ins = [_][*:0]const u8{
            "x_rot",  "hi_s", "hi_sc",  "lo_s",     "lo_sc",
            "bg4_map", "inds", "groups", "signs_w2", "params",
        };
        const outs = [_][*:0]const u8{"act_rot"};
        w1_grouped_rht256_kernel = try makeKernel(
            "mlxserve_nemochonk_bg4_w1_grouped_rht256",
            &ins,
            &outs,
            BG4_W1_GROUPED_RHT256_SOURCE,
            bg4_v3.ksc6Header(bg4_v3.BG4_HEADER_SOURCE),
        );
    }
    const dt = mlx.mlx_array_dtype(x_rot);
    const n: c_int = @intCast(layer.inter_dim);
    const k: c_int = @intCast(layer.latent_dim);
    const pairs = rows * topk;
    const use_groups = groups_opt != null;
    const grp_arg = groups_opt orelse inds_u32;
    const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);

    const n_blks: c_int = @divExact(n, 256);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_blks * 256, pairs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_HI", layer.w1.hi.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_LO", layer.w1.lo.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", @intCast(layer.num_experts)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_HI", @intCast(layer.n_hi)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_LO", @intCast(layer.n_lo)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USE_GROUPS", @intFromBool(use_groups)));

    var out: [1]Array = undefined;
    try runKernel(w1_grouped_rht256_kernel.?, cfg, &.{
        x_rot,              layer.w1.hi.stream, layer.w1.hi.scale,
        layer.w1.lo.stream, layer.w1.lo.scale,  layer.map,
        inds_u32,           grp_arg,            layer.sign_w2,
        p_arr,
    }, s, &out);
    return out[0];
}

pub fn launchW2Grouped(
    s: Stream,
    layer: *const Layer,
    act_rot: Array,
    groups: Array,
    pairs: c_int,
    bm: c_int,
) !Array {
    if (w2_grouped_kernel == null) {
        const ins = [_][*:0]const u8{ "act_rot", "hi_s", "hi_sc", "lo_s", "lo_sc", "groups" };
        const outs = [_][*:0]const u8{"y"};
        w2_grouped_kernel = try makeKernel("mlxserve_nemochonk_bg4_w2_grouped", &ins, &outs, BG4_W2_GROUPED_SOURCE, bg4_v3.ksc6Header(bg4_v3.BG4_HEADER_SOURCE));
    }
    const dt = mlx.mlx_array_dtype(act_rot);
    const n: c_int = @intCast(layer.latent_dim);
    const k: c_int = @intCast(layer.inter_dim);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(n + 7, 8) * 128, pairs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_HI", layer.w2.hi.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATE_LO", layer.w2.lo.rate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_HI", @intCast(layer.n_hi)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_LO", @intCast(layer.n_lo)));

    var out: [1]Array = undefined;
    try runKernel(w2_grouped_kernel.?, cfg, &.{
        act_rot,            layer.w2.hi.stream, layer.w2.hi.scale,
        layer.w2.lo.stream, layer.w2.lo.scale,  groups,
    }, s, &out);
    return out[0];
}

pub fn launchDecodeReduce(
    s: Stream,
    y_pairs: Array,
    weights_f32: Array,
    rows: c_int,
    topk: c_int,
    l_dim: c_int,
) !Array {
    if (decode_reduce_kernel == null) {
        const ins = [_][*:0]const u8{ "y_pairs", "scores" };
        const outs = [_][*:0]const u8{"out"};
        decode_reduce_kernel = try makeKernel("mlxserve_nemochonk_bg4_decode_reduce", &ins, &outs, BG4_DECODE_REDUCE_SOURCE, "");
    }
    const dt = mlx.mlx_array_dtype(y_pairs);
    const l4 = @divExact(l_dim, 4);
    const tg_x: c_int = @divTrunc(l4 + 127, 128) * 128;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg_x, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, l_dim }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "L", l_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));

    var out: [1]Array = undefined;
    try runKernel(decode_reduce_kernel.?, cfg, &.{ y_pairs, weights_f32 }, s, &out);
    return out[0];
}

pub fn canUseFusedW1Rht256(layer: *const Layer) bool {
    return layer.rot_w2 == 256 and layer.latent_dim % 128 == 0 and layer.inter_dim % 256 == 0;
}

pub fn canUseGroupedDecode(layer: *const Layer, rows: c_int, topk: c_int) bool {
    if (rows < 3 or rows > 32) return false;
    if (rows * topk > 384) return false;
    if (!canUseFusedW1Rht256(layer)) return false;
    if (layer.rot_w1 != 256 and layer.rot_w1 != 1024) return false;
    return layer.latent_dim % 4 == 0;
}

pub fn forwardGroupedDecode(
    s: Stream,
    layer: *const Layer,
    latent: Array,
    inds_u32: Array,
    weights_f32: Array,
    rows: c_int,
    topk: c_int,
    clamp_scale: f32,
) !Array {
    const bm: c_int = 4;
    const pairs = rows * topk;
    const prep = try launchDecodePrep(s, layer, latent, inds_u32, rows, topk, bm);
    defer _ = mlx.mlx_array_free(prep.x_rot);
    defer _ = mlx.mlx_array_free(prep.groups);
    const act_rot = try launchW1GroupedRht256(s, layer, prep.x_rot, inds_u32, prep.groups, rows, topk, bm, clamp_scale);
    defer _ = mlx.mlx_array_free(act_rot);
    const y_pairs = try launchW2Grouped(s, layer, act_rot, prep.groups, pairs, bm);
    defer _ = mlx.mlx_array_free(y_pairs);
    return launchDecodeReduce(s, y_pairs, weights_f32, rows, topk, @intCast(layer.latent_dim));
}
