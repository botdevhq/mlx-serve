//! Native MLX Metal kernel dispatch for FITQ 1.0 (t2..t6 packed, plain8, int8row, RHT, and mixed-width MoE).
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const spec = @import("spec.zig");
const CodeType = spec.CodeType;

pub const Error = error{
    BadShape,
    BadCode,
    UnsupportedBlock,
    MetalKernelCompileFailed,
    MetalKernelBadOutputCount,
};

pub const MATVEC_MAX_ROWS: c_int = 8;

const common_h: [:0]const u8 = @embedFile("metal/fitq_common.h");
const nax_header_h: [:0]const u8 = common_h ++ @embedFile("metal/fitq_nax_header.h");
const matmat_nax_src: [:0]const u8 = @embedFile("metal/fitq_matmat_nax.metal");
const matmat_plain8_nax_src: [:0]const u8 = @embedFile("metal/fitq_matmat_plain8_nax.metal");
const decode_ring_src: [:0]const u8 = @embedFile("metal/fitq_decode_ring.metal");
const rht_src: [:0]const u8 = @embedFile("metal/fitq_rht.metal");
const rht_in_sum_src: [:0]const u8 = @embedFile("metal/fitq_rht_in_sum.metal");
const dequant_packed_src: [:0]const u8 = @embedFile("metal/fitq_dequant.metal");
const dequant_plain8_src: [:0]const u8 = @embedFile("metal/fitq_dequant_plain8.metal");
const matvec_packed_src: [:0]const u8 = @embedFile("metal/fitq_matvec.metal");
const matvec_plain8_src: [:0]const u8 = @embedFile("metal/fitq_matvec_plain8.metal");
const splitk_reduce_src: [:0]const u8 = @embedFile("metal/fitq_splitk_reduce.metal");
const moe_gather_src: [:0]const u8 = @embedFile("metal/fitq_moe_gather.metal");
const moe_rht_src: [:0]const u8 = @embedFile("metal/fitq_moe_rht_in.metal");
const moe_rht_in_sum_src: [:0]const u8 = @embedFile("metal/fitq_moe_rht_in_sum.metal");
const moe_build_tiles_src: [:0]const u8 = @embedFile("metal/fitq_moe_build_tiles.metal");
const moe_gather_batched_src: [:0]const u8 = @embedFile("metal/fitq_moe_gather_batched.metal");
const moe_nax_src: [:0]const u8 = @embedFile("metal/fitq_moe_nax.metal");
const moe_rht128_swiglu_rht256_src: [:0]const u8 = @embedFile("metal/fitq_moe_rht128_swiglu_rht256.metal");
const moe_rht128_combine_src: [:0]const u8 = @embedFile("metal/fitq_moe_rht128_combine.metal");
const clamped_swiglu_src: [:0]const u8 = @embedFile("metal/fitq_clamped_swiglu.metal");

const Const = struct { [*:0]const u8, c_int };
const DtypeArg = struct { [*:0]const u8, mlx.mlx_dtype };

fn cachedKernelHeader(
    comptime name: [:0]const u8,
    comptime ins: []const [*:0]const u8,
    comptime outs: []const [*:0]const u8,
    comptime src: [:0]const u8,
    comptime header: [:0]const u8,
) Error!mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        const tag = name;
        var k: ?mlx.mlx_fast_metal_kernel = null;
    };
    _ = Cache.tag;
    if (Cache.k) |existing| return existing;
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    Cache.k = k;
    return k;
}

fn cachedKernelMulti(
    comptime name: [:0]const u8,
    comptime ins: []const [*:0]const u8,
    comptime outs: []const [*:0]const u8,
    comptime src: [:0]const u8,
) Error!mlx.mlx_fast_metal_kernel {
    return cachedKernelHeader(name, ins, outs, src, common_h);
}


fn cachedKernel(
    comptime name: [:0]const u8,
    comptime ins: []const [*:0]const u8,
    comptime src: [:0]const u8,
) Error!mlx.mlx_fast_metal_kernel {
    return cachedKernelMulti(name, ins, &.{"out"}, src);
}

fn runKernel(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out_shape: []const c_int,
    out_dtype: mlx.mlx_dtype,
    grid: [3]c_int,
    group: [3]c_int,
    consts: []const Const,
    dtypes: []const DtypeArg,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    for (consts) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    for (dtypes) |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, d[0], d[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group[0], group[1], group[2]));

    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

const Pair = struct { a: mlx.mlx_array, b: mlx.mlx_array };

fn runKernel2(
    k: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    out0_shape: []const c_int,
    out0_dtype: mlx.mlx_dtype,
    out1_shape: []const c_int,
    out1_dtype: mlx.mlx_dtype,
    grid: [3]c_int,
    group: [3]c_int,
    consts: []const Const,
    dtypes: []const DtypeArg,
    s: mlx.mlx_stream,
) !Pair {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out0_shape.ptr, out0_shape.len, out0_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out1_shape.ptr, out1_shape.len, out1_dtype));
    for (consts) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    for (dtypes) |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, d[0], d[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group[0], group[1], group[2]));

    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 2) return error.MetalKernelBadOutputCount;
    var out0 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out0);
    var out1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out1);
    try mlx.check(mlx.mlx_vector_array_get(&out0, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out1, out_vec, 1));
    return .{ .a = out0, .b = out1 };
}

fn dummyU32() mlx.mlx_array {
    const zero = [_]u32{0};
    const sh = [_]c_int{1};
    return mlx.mlx_array_new_data(@ptrCast(&zero), &sh, 1, .uint32);
}

pub fn makeUnitArray(unit: f32) mlx.mlx_array {
    const vals = [_]f32{unit};
    const sh = [_]c_int{1};
    return mlx.mlx_array_new_data(@ptrCast(&vals), &sh, 1, .float32);
}

fn ctgTrPerTg(ct: CodeType) c_int {
    return switch (ct) {
        .t2p5, .t3p5 => 1,
        .t2, .t3, .t4, .t5, .t6 => 4,
    };
}

/// Decode a single FITQ ring of `nvals` u8 values on GPU (for spec vector conformance).
pub fn decodeRingGpu(words: mlx.mlx_array, nvals: usize, ct: CodeType, s: mlx.mlx_stream) !mlx.mlx_array {
    const k = try cachedKernel("fitq_decode_ring", &.{"words"}, decode_ring_src);
    const ns: c_int = @intCast(nvals / 4);
    const nw: c_int = @intCast(ct.ringWords(nvals));
    const tg: c_int = @min(ns, 64);
    const gx: c_int = @divFloor(ns + tg - 1, tg) * tg;
    const out_sh = [_]c_int{@intCast(nvals)};
    return runKernel(
        k,
        &.{words},
        &out_sh,
        .uint8,
        .{ gx, 1, 1 },
        .{ tg, 1, 1 },
        &.{ .{ "CODE_ID", @intCast(@intFromEnum(ct)) }, .{ "NVALS", @intCast(nvals) }, .{ "NW", nw } },
        &.{},
        s,
    );
}

/// Normalized Walsh-Hadamard transform with sign bitmask.
/// mode=0: had(x * signs) / sqrt(block)   (input RHT)
/// mode=1: had(x) / sqrt(block) * signs   (output RHT)
pub fn rht(x: mlx.mlx_array, signs: mlx.mlx_array, block: usize, mode: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (block <= 1) {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, x));
        return out;
    }
    if (block > 4096 or (block & (block - 1)) != 0) return error.UnsupportedBlock;
    const xs = mlx.getShape(x);
    if (xs.len == 0) return error.BadShape;
    const D = xs[xs.len - 1];
    if (@mod(D, @as(c_int, @intCast(block))) != 0) return error.BadShape;
    const M: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(D))));
    const dt = mlx.mlx_array_dtype(x);

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M, D }, 2, s));

    const k = try cachedKernel("fitq_rht", &.{ "x", "signs" }, rht_src);
    const nblk: c_int = @divExact(D, @as(c_int, @intCast(block)));
    const tg: c_int = if (block == 128 or block == 256)
        128
    else if (block == 1024)
        256
    else
        @intCast(@min(@as(usize, 256), @max(@as(usize, 32), block / 2)));
    const gx: c_int = if (block == 128)
        @divFloor(nblk + 3, 4) * 128
    else if (block == 256)
        @divFloor(nblk + 1, 2) * 128
    else
        nblk * tg;
    const out_sh2 = [_]c_int{ M, D };
    const y2 = try runKernel(
        k,
        &.{ x2, signs },
        &out_sh2,
        dt,
        .{ gx, M, 1 },
        .{ tg, 1, 1 },
        &.{ .{ "D", D }, .{ "BLOCK", @intCast(block) }, .{ "MODE", mode }, .{ "TG_SIZE", tg } },
        &.{.{ "T", dt }},
        s,
    );
    if (xs.len == 2) return y2;
    defer _ = mlx.mlx_array_free(y2);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2, xs.ptr, xs.len, s));
    return out;
}

pub fn rhtIn(x: mlx.mlx_array, signs_in: mlx.mlx_array, rot_in: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return rht(x, signs_in, rot_in, 0, s);
}

pub fn rhtOut(x: mlx.mlx_array, signs_out: mlx.mlx_array, rot_out: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return rht(x, signs_out, rot_out, 1, s);
}

/// Input RHT returning (x_rot_f32 [M, D], blk_sums_f32 [M, nblk]) in ONE launch!
/// When rot_in <= 1, casts x2 -> f32 and computes 1-element row sum [M, 1].
pub const PrepX = struct { x_f32: mlx.mlx_array, blk_sums: mlx.mlx_array, nblk: c_int };

pub fn prepXRotAndSum(x2: mlx.mlx_array, signs_in: ?mlx.mlx_array, rot_in: usize, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !PrepX {
    const xs = mlx.getShape(x2);
    const M = xs[0];
    const D = xs[1];
    const dt = mlx.mlx_array_dtype(x2);
    if (rot_in <= 1) {
        var x_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x_out);
        if (dt == out_dt) {
            try mlx.check(mlx.mlx_array_set(&x_out, x2));
        } else {
            try mlx.check(mlx.mlx_astype(&x_out, x2, out_dt, s));
        }
        var x_s32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_s32);
        if (out_dt == .float32) {
            try mlx.check(mlx.mlx_array_set(&x_s32, x_out));
        } else {
            try mlx.check(mlx.mlx_astype(&x_s32, x_out, .float32, s));
        }
        var bsum = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bsum);
        try mlx.check(mlx.mlx_sum_axis(&bsum, x_s32, 1, true, s));
        return .{ .x_f32 = x_out, .blk_sums = bsum, .nblk = 1 };
    }
    if (rot_in > 4096 or (rot_in & (rot_in - 1)) != 0) return error.UnsupportedBlock;
    if (@mod(D, @as(c_int, @intCast(rot_in))) != 0) return error.BadShape;
    const si = signs_in orelse return error.BadShape;

    const k = try cachedKernelMulti("fitq_rht_in_sum", &.{ "x", "signs" }, &.{ "out", "blk_sums" }, rht_in_sum_src);
    const nblk: c_int = @divExact(D, @as(c_int, @intCast(rot_in)));
    const tg: c_int = if (rot_in == 128 or rot_in == 256)
        128
    else if (rot_in == 1024)
        256
    else
        @intCast(@min(@as(usize, 256), @max(@as(usize, 32), rot_in / 2)));
    const gx: c_int = if (rot_in == 128)
        @divFloor(nblk + 3, 4) * 128
    else if (rot_in == 256)
        @divFloor(nblk + 1, 2) * 128
    else
        nblk * tg;
    const out_sh = [_]c_int{ M, D };
    const sum_sh = [_]c_int{ M, nblk };
    const p = try runKernel2(
        k,
        &.{ x2, si },
        &out_sh,
        out_dt,
        &sum_sh,
        .float32,
        .{ gx, M, 1 },
        .{ tg, 1, 1 },
        &.{ .{ "D", D }, .{ "BLOCK", @intCast(rot_in) }, .{ "TG_SIZE", tg } },
        &.{ .{ "T", dt }, .{ "OUT_T", out_dt } },
        s,
    );
    return .{ .x_f32 = p.a, .blk_sums = p.b, .nblk = nblk };
}

pub fn prepXRotF32AndSum(x2: mlx.mlx_array, signs_in: ?mlx.mlx_array, rot_in: usize, s: mlx.mlx_stream) !PrepX {
    return prepXRotAndSum(x2, signs_in, rot_in, .float32, s);
}

fn envIntOr(name: [*:0]const u8, def: c_int) c_int {
    if (std.c.getenv(name)) |v| {
        const sl = std.mem.span(v);
        if (std.fmt.parseInt(c_int, sl, 10)) |n| return n else |_| {}
    }
    return def;
}

pub fn naxEnabled() bool {
    return device.naxAvailable() and std.c.getenv("FITQ_DISABLE_NAX") == null;
}

/// Per-expert input RHT returning (x_rot_f32 [N_OUT, D], blk_sums_f32 [N_OUT, nblk]) in ONE launch!
pub fn prepMoeXRotAndSum(x2: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, rot_in: usize, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !PrepX {
    if (rot_in <= 1) return prepXRotAndSum(x2, null, 1, out_dt, s);
    if (rot_in > 4096 or (rot_in & (rot_in - 1)) != 0) return error.UnsupportedBlock;
    const xs = mlx.getShape(x2);
    const n_out = xs[0];
    const D = xs[1];
    if (@mod(D, @as(c_int, @intCast(rot_in))) != 0) return error.BadShape;
    const dt = mlx.mlx_array_dtype(x2);

    const k = try cachedKernelMulti("fitq_moe_rht_in_sum", &.{ "x", "signs", "rhs_idx" }, &.{ "out", "blk_sums" }, moe_rht_in_sum_src);
    const nblk: c_int = @divExact(D, @as(c_int, @intCast(rot_in)));
    const tg: c_int = if (rot_in == 128 or rot_in == 256)
        128
    else
        @intCast(@min(@as(usize, 256), @max(@as(usize, 32), rot_in / 2)));
    const gx: c_int = if (rot_in == 128)
        @divFloor(nblk + 3, 4) * 128
    else if (rot_in == 256)
        @divFloor(nblk + 1, 2) * 128
    else
        nblk * tg;
    const out_sh = [_]c_int{ n_out, D };
    const sum_sh = [_]c_int{ n_out, nblk };
    const p = try runKernel2(
        k,
        &.{ x2, signs_per_expert, rhs_idx },
        &out_sh,
        out_dt,
        &sum_sh,
        .float32,
        .{ gx, n_out, 1 },
        .{ tg, 1, 1 },
        &.{ .{ "D", D }, .{ "BLOCK", @intCast(rot_in) }, .{ "TG_SIZE", tg } },
        &.{ .{ "T", dt }, .{ "OUT_T", out_dt } },
        s,
    );
    return .{ .x_f32 = p.a, .blk_sums = p.b, .nblk = nblk };
}

pub fn prepMoeXRotF32AndSum(x2: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, rot_in: usize, s: mlx.mlx_stream) !PrepX {
    return prepMoeXRotAndSum(x2, signs_per_expert, rhs_idx, rot_in, .float32, s);
}

/// Per-expert RHT (`signs_per_expert` shape `[E, D/32]`, `rhs_idx` shape `[N_OUT]`).
pub fn moeRhtSliced(x: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, sign_stride: c_int, sign_off: c_int, block: usize, mode: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (block <= 1) {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, x));
        return out;
    }
    if (block > 4096 or (block & (block - 1)) != 0) return error.UnsupportedBlock;
    const xs = mlx.getShape(x);
    if (xs.len != 2) return error.BadShape;
    const n_out = xs[0];
    const D = xs[1];
    if (@mod(D, @as(c_int, @intCast(block))) != 0) return error.BadShape;
    const dt = mlx.mlx_array_dtype(x);

    const k = try cachedKernel("fitq_moe_rht", &.{ "x", "signs", "rhs_idx" }, moe_rht_src);
    const nblk: c_int = @divExact(D, @as(c_int, @intCast(block)));
    const tg: c_int = if (block == 128 or block == 256)
        128
    else
        @intCast(@min(@as(usize, 256), @max(@as(usize, 32), block / 2)));
    const gx: c_int = if (block == 128)
        @divFloor(nblk + 3, 4) * 128
    else if (block == 256)
        @divFloor(nblk + 1, 2) * 128
    else
        nblk * tg;
    const out_sh = [_]c_int{ n_out, D };
    return runKernel(
        k,
        &.{ x, signs_per_expert, rhs_idx },
        &out_sh,
        dt,
        .{ gx, n_out, 1 },
        .{ tg, 1, 1 },
        &.{ .{ "D", D }, .{ "SIGN_STRIDE", sign_stride }, .{ "SIGN_OFF", sign_off }, .{ "BLOCK", @intCast(block) }, .{ "MODE", mode }, .{ "TG_SIZE", tg } },
        &.{.{ "T", dt }},
        s,
    );
}

pub fn moeRht(x: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, block: usize, mode: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const D = mlx.getShape(x)[1];
    return moeRhtSliced(x, signs_per_expert, rhs_idx, @divExact(D, 32), 0, block, mode, s);
}

pub fn moeRhtIn(x: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, rot_in: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return moeRht(x, signs_per_expert, rhs_idx, rot_in, 0, s);
}

pub fn moeRhtOut(x: mlx.mlx_array, signs_per_expert: mlx.mlx_array, rhs_idx: mlx.mlx_array, rot_out: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return moeRht(x, signs_per_expert, rhs_idx, rot_out, 1, s);
}

/// GPU dequantize packed FITQ [N, K] -> rotated T[N, K] (zero-barrier direct-L1!).
pub fn dequantPacked(
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    unit_arr: mlx.mlx_array,
    ct: CodeType,
    N: c_int,
    K: c_int,
    dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (@mod(N, 16) != 0 or @mod(K, 16) != 0) return error.BadShape;
    const k = try cachedKernel("fitq_dequant_packed", &.{ "streams", "s_row", "unit_arr" }, dequant_packed_src);
    const nt: c_int = @divExact(N, 16);
    const kt: c_int = @divExact(K, 16);
    const n_tg_x: c_int = @divFloor(kt + 7, 8);
    const out_sh = [_]c_int{ N, K };
    return runKernel(
        k,
        &.{ streams, s_row, unit_arr },
        &out_sh,
        dtype,
        .{ n_tg_x * 128, nt, 1 },
        .{ 128, 1, 1 },
        &.{ .{ "CODE_ID", @intCast(@intFromEnum(ct)) }, .{ "N", N }, .{ "K", K } },
        &.{.{ "T", dtype }},
        s,
    );
}

/// GPU dequantize plain8 [N, K] -> rotated T[N, K].
pub fn dequantPlain8(
    u8_w: mlx.mlx_array,
    s_row: mlx.mlx_array,
    N: c_int,
    K: c_int,
    dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (@mod(K, 4) != 0) return error.BadShape;
    const k = try cachedKernel("fitq_dequant_plain8", &.{ "u8_w", "s_row" }, dequant_plain8_src);
    const out_sh = [_]c_int{ N, K };
    const k4 = @divExact(K, 4);
    const tg_x: c_int = @min(k4, 64);
    const gx = @divFloor(k4 + tg_x - 1, tg_x) * tg_x;
    return runKernel(
        k,
        &.{ u8_w, s_row },
        &out_sh,
        dtype,
        .{ gx, N, 1 },
        .{ tg_x, 1, 1 },
        &.{ .{ "N", N }, .{ "K", K } },
        &.{.{ "T", dtype }},
        s,
    );
}

pub fn pickSplitKGrouped(N: c_int, K: c_int, ct: CodeType, m: c_int, groups: c_int) c_int {
    const nt = @divExact(N, 16);
    const kt = @divExact(K, 16);
    const tr_per_tg = ctgTrPerTg(ct);
    const n_tgs = @divFloor(nt + tr_per_tg - 1, tr_per_tg) * groups;
    // Keep >= 256-320 TGs in flight for 80-core M5 Ultra (unstarves wkv=8, wq_a=20, shared.w1/w3=36, shared.w2/wo_b=80, wo_a=128!)
    if (m > 8 or n_tgs >= 320 or kt < 64) return 1;
    if (n_tgs <= 40 and kt >= 128) return 8;
    if (n_tgs <= 128 and kt >= 128) return 4;
    if (n_tgs <= 256 and kt >= 64) return 2;
    return 1;
}

pub fn pickSplitKNax(ol: c_int, K: c_int, M: c_int, gy: c_int, groups: c_int) c_int {
    if (M > 48) return 1;
    const n_tgs = @divExact(ol, 64) * gy * groups;
    const n_k128 = @divExact(K, 128);
    if (n_tgs >= 256 or n_k128 < 4) return 1;
    if (n_tgs <= 40 and n_k128 >= 16) return if (M <= 8) 8 else 4;
    if (n_tgs <= 96 and n_k128 >= 8) return if (M <= 8) 4 else 2;
    if (n_tgs <= 192 and n_k128 >= 4) return 2;
    return 1;
}

pub fn pickSplitKPlain8Mv(ol: c_int, K: c_int, M: c_int, groups: c_int) c_int {
    const k16 = @divExact(K, 16);
    const n_tgs = @divFloor(ol + 15, 16) * groups;
    if (M > 8 or n_tgs >= 256 or k16 < 64) return 1;
    if (n_tgs <= 40 and k16 >= 128) return 8;
    if (n_tgs <= 128 and k16 >= 128) return 4;
    if (n_tgs <= 224 and k16 >= 64) return 2;
    return 1;
}

fn runSplitKReduce(
    raw_out: mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    M: c_int,
    N_tot: c_int,
    split_k: c_int,
    rot_out: usize,
    dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const os_arr = out_signs orelse dummyU32();
    defer if (out_signs == null) {
        _ = mlx.mlx_array_free(os_arr);
    };
    const kred = try cachedKernel("fitq_splitk_reduce", &.{ "partials", "out_signs" }, splitk_reduce_src);
    const tg_r: c_int = if (rot_out == 128) 128 else if (rot_out > 1) @intCast(@max(rot_out, 64)) else 128;
    const gx_r: c_int = if (rot_out == 128)
        @divFloor(@divExact(N_tot, 128) + 3, 4) * 128
    else blk: {
        const blk_out: c_int = if (rot_out > 1) @intCast(rot_out) else tg_r;
        break :blk @divFloor(N_tot + blk_out - 1, blk_out) * tg_r;
    };
    const out_sh = [_]c_int{ M, N_tot };
    return runKernel(
        kred,
        &.{ raw_out, os_arr },
        &out_sh,
        dt,
        .{ gx_r, M, 1 },
        .{ tg_r, 1, 1 },
        &.{
            .{ "N", N_tot },
            .{ "M", M },
            .{ "SPLIT_K", split_k },
            .{ "ROT_OUT", @intCast(rot_out) },
            .{ "TG_SIZE", tg_r },
        },
        &.{.{ "T", dt }},
        s,
    );
}

pub fn pickSplitK(N: c_int, K: c_int, ct: CodeType, m: c_int) c_int {
    return pickSplitKGrouped(N, K, ct, m, 1);
}

/// Dense packed FITQ linear: y = x @ W^T where W = diag(out_signs) H_out W~ H_in diag(sign_in).
pub fn linearPacked(
    x: mlx.mlx_array,
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    unit_arr: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    ct: CodeType,
    N: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
    split_k_override: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs[xs.len - 1] != K) return error.BadShape;
    const M: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(K))));
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M, 1, K }, 3, s));
    const y3 = try linearPackedGrouped(x2, streams, s_row, unit_arr, sign_in, out_signs, ct, N, K, 1, rot_in, rot_out, split_k_override, s);
    defer _ = mlx.mlx_array_free(y3);

    var out_shape: [8]c_int = undefined;
    if (xs.len > out_shape.len) return error.BadShape;
    @memcpy(out_shape[0 .. xs.len - 1], xs[0 .. xs.len - 1]);
    out_shape[xs.len - 1] = N;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y3, &out_shape, xs.len, s));
    return out;
}

/// Batched grouped packed FITQ linear: `x` is `[L, groups, K]` -> returns `[L, groups, ol]` (single-launch!).
pub fn linearPackedGrouped(
    x: mlx.mlx_array,
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    unit_arr: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    ct: CodeType,
    ol: c_int,
    K: c_int,
    groups: c_int,
    rot_in: usize,
    rot_out: usize,
    split_k_override: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len != 3 or xs[1] != groups or xs[2] != K) return error.BadShape;
    const M: c_int = xs[0];
    const dt = mlx.mlx_array_dtype(x);
    const N_tot: c_int = ol * groups;

    const nax_ok = naxEnabled() and dt == .bfloat16 and @mod(ol, 64) == 0 and @mod(K, 128) == 0;
    const mv_max: c_int = if (nax_ok and split_k_override == 0) envIntOr("FITQ_NAX_DENSE_MAX_MV", 1) else MATVEC_MAX_ROWS;

    var y_flat = mlx.mlx_array_new(); // [M, N_tot]
    errdefer _ = mlx.mlx_array_free(y_flat);

    if (M <= mv_max) {
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M * groups, K }, 2, s));

        const pre = try prepXRotF32AndSum(x2, sign_in, rot_in, s);
        defer _ = mlx.mlx_array_free(pre.x_f32);
        defer _ = mlx.mlx_array_free(pre.blk_sums);

        const nt = @divExact(ol, 16);
        const tr_per_tg = ctgTrPerTg(ct);
        const split_k: c_int = if (split_k_override > 0) split_k_override else pickSplitKGrouped(ol, K, ct, M, groups);
        const fuse_rht: c_int = 0; // Benchmarked on M5U: 256 th/TG halved occupancy vs 128 th/TG (0.061ms vs 0.039ms on wq_b)
        const n_tgs: c_int = if (fuse_rht != 0) @divExact(ol, 128) else @divFloor(nt + tr_per_tg - 1, tr_per_tg);
        const tg_th: c_int = if (fuse_rht != 0) 256 else 128;

        var os_mv = mlx.mlx_array_new();
        var own_os_mv = false;
        defer if (own_os_mv) { _ = mlx.mlx_array_free(os_mv); };
        if (fuse_rht != 0) {
            os_mv = out_signs.?;
        } else {
            os_mv = dummyU32();
            own_os_mv = true;
        }

        const kmv = try cachedKernel(
            "fitq_matvec_packed_ctg_f32x",
            &.{ "x", "blk_sums", "streams", "s_row", "unit_arr", "out_signs" },
            matvec_packed_src,
        );
        const out_dt: mlx.mlx_dtype = if (split_k > 1) .float32 else dt;
        const out_sh_mv: [3]c_int = if (split_k > 1) .{ split_k, M, N_tot } else .{ M, N_tot, 1 };
        const out_ndim: usize = if (split_k > 1) 3 else 2;
        const raw_out = try runKernel(
            kmv,
            &.{ pre.x_f32, pre.blk_sums, streams, s_row, unit_arr, os_mv },
            out_sh_mv[0..out_ndim],
            out_dt,
            .{ n_tgs * tg_th, split_k, groups },
            .{ tg_th, 1, 1 },
            &.{
                .{ "CODE_ID", @intCast(@intFromEnum(ct)) },
                .{ "N", ol },
                .{ "K", K },
                .{ "M", M },
                .{ "SPLIT_K", split_k },
                .{ "NBLK", pre.nblk },
                .{ "GROUPS", groups },
                .{ "FUSE_RHT", fuse_rht },
            },
            &.{.{ "OUT_T", out_dt }},
            s,
        );
        if (split_k == 1) {
            if (rot_out > 1 and fuse_rht == 0) {
                defer _ = mlx.mlx_array_free(raw_out);
                y_flat = try rhtOut(raw_out, out_signs orelse return error.BadShape, rot_out, s);
            } else {
                y_flat = raw_out;
            }
        } else {
            defer _ = mlx.mlx_array_free(raw_out);
            const os_arr = out_signs orelse dummyU32();
            defer if (out_signs == null) {
                _ = mlx.mlx_array_free(os_arr);
            };
            const kred = try cachedKernel("fitq_splitk_reduce", &.{ "partials", "out_signs" }, splitk_reduce_src);
            const tg_r: c_int = if (rot_out == 128) 128 else if (rot_out > 1) @intCast(@max(rot_out, 64)) else 128;
            const gx_r: c_int = if (rot_out == 128)
                @divFloor(@divExact(N_tot, 128) + 3, 4) * 128
            else blk: {
                const blk_out: c_int = if (rot_out > 1) @intCast(rot_out) else tg_r;
                break :blk @divFloor(N_tot + blk_out - 1, blk_out) * tg_r;
            };
            const out_sh = [_]c_int{ M, N_tot };
            y_flat = try runKernel(
                kred,
                &.{ raw_out, os_arr },
                &out_sh,
                dt,
                .{ gx_r, M, 1 },
                .{ tg_r, 1, 1 },
                &.{
                    .{ "N", N_tot },
                    .{ "M", M },
                    .{ "SPLIT_K", split_k },
                    .{ "ROT_OUT", @intCast(rot_out) },
                    .{ "TG_SIZE", tg_r },
                },
                &.{.{ "T", dt }},
                s,
            );
        }
    } else if (nax_ok) {
        // Apple M5 / G17+ Metal 4 INT8 NAX fused matmul (M >= 5, single launch across all GROUPS!)
        var x_gm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_gm);
        if (groups > 1) {
            var xt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xt);
            try mlx.check(mlx.mlx_transpose_axes(&xt, x, &[_]c_int{ 1, 0, 2 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&x_gm, xt, &[_]c_int{ groups * M, K }, 2, s));
        } else {
            try mlx.check(mlx.mlx_reshape(&x_gm, x, &[_]c_int{ M, K }, 2, s));
        }
        const pre = try prepXRotAndSum(x_gm, sign_in, rot_in, .bfloat16, s);
        defer _ = mlx.mlx_array_free(pre.x_f32);
        defer _ = mlx.mlx_array_free(pre.blk_sums);

        const bm_tile: c_int = if (M <= 8) envIntOr("FITQ_NAX_BM_SMALL", 16) else if (M <= 48) 16 else 64;
        const bm_parts: c_int = if (M >= 96) 2 else 1;
        const bm: c_int = bm_tile * bm_parts;
        const gx: c_int = @divExact(ol, 64) * 128;
        const gy: c_int = @divFloor(M + bm - 1, bm);
        const split_k: c_int = pickSplitKNax(ol, K, M, gy, groups);
        const out_dt: mlx.mlx_dtype = if (split_k > 1) .float32 else .bfloat16;
        const out_sh_nax: [3]c_int = if (split_k > 1) .{ split_k, M, N_tot } else .{ M, N_tot, 1 };
        const out_ndim: usize = if (split_k > 1) 3 else 2;
        const knax = try cachedKernelHeader(
            "fitq_matmat_nax_sk",
            &.{ "x", "blk_sums", "streams", "s_row", "unit_arr" },
            &.{"out"},
            matmat_nax_src,
            nax_header_h,
        );
        const raw_out = try runKernel(
            knax,
            &.{ pre.x_f32, pre.blk_sums, streams, s_row, unit_arr },
            out_sh_nax[0..out_ndim],
            out_dt,
            .{ gx, gy, groups * split_k },
            .{ 128, 1, 1 },
            &.{
                .{ "CODE_ID", @intCast(@intFromEnum(ct)) },
                .{ "N", ol },
                .{ "K", K },
                .{ "M", M },
                .{ "NBLK", pre.nblk },
                .{ "BM_TILE", bm_tile },
                .{ "BM_PARTS", bm_parts },
                .{ "GROUPS", groups },
                .{ "SPLIT_K", split_k },
            },
            &.{.{ "OUT_T", out_dt }},
            s,
        );
        if (split_k > 1) {
            defer _ = mlx.mlx_array_free(raw_out);
            y_flat = try runSplitKReduce(raw_out, out_signs, M, N_tot, split_k, rot_out, dt, s);
        } else if (rot_out > 1) {
            defer _ = mlx.mlx_array_free(raw_out);
            y_flat = try rhtOut(raw_out, out_signs orelse return error.BadShape, rot_out, s);
        } else {
            y_flat = raw_out;
        }
    } else {
        // Non-NAX Prefill path (M > 8): input RHT -> zero-barrier dequant -> batched MLX Steel GEMM -> RHT out
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M * groups, K }, 2, s));
        var x_rot = mlx.mlx_array_new();
        var own_xrot = false;
        defer if (own_xrot) {
            _ = mlx.mlx_array_free(x_rot);
        };
        if (rot_in > 1) {
            x_rot = try rhtIn(x2, sign_in orelse return error.BadShape, rot_in, s);
            own_xrot = true;
        } else {
            x_rot = x2;
        }
        const w_rot = try dequantPacked(streams, s_row, unit_arr, ct, N_tot, K, dt, s);
        defer _ = mlx.mlx_array_free(w_rot);
        var y_rot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_rot);
        if (groups > 1) {
            var xr3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr3);
            try mlx.check(mlx.mlx_reshape(&xr3, x_rot, &[_]c_int{ M, groups, K }, 3, s));
            var x_gmk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_gmk);
            try mlx.check(mlx.mlx_transpose_axes(&x_gmk, xr3, &[_]c_int{ 1, 0, 2 }, 3, s));
            var w_gok = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_gok);
            try mlx.check(mlx.mlx_reshape(&w_gok, w_rot, &[_]c_int{ groups, ol, K }, 3, s));
            var w_gko = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_gko);
            try mlx.check(mlx.mlx_transpose_axes(&w_gko, w_gok, &[_]c_int{ 0, 2, 1 }, 3, s));
            var y_gmo = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_gmo);
            try mlx.check(mlx.mlx_matmul(&y_gmo, x_gmk, w_gko, s));
            var y_mgo = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_mgo);
            try mlx.check(mlx.mlx_transpose_axes(&y_mgo, y_gmo, &[_]c_int{ 1, 0, 2 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&y_rot, y_mgo, &[_]c_int{ M, N_tot }, 2, s));
        } else {
            var w_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_t);
            try mlx.check(mlx.mlx_transpose(&w_t, w_rot, s));
            try mlx.check(mlx.mlx_matmul(&y_rot, x_rot, w_t, s));
        }
        if (rot_out > 1) {
            y_flat = try rhtOut(y_rot, out_signs orelse return error.BadShape, rot_out, s);
        } else {
            try mlx.check(mlx.mlx_array_set(&y_flat, y_rot));
        }
    }

    defer _ = mlx.mlx_array_free(y_flat);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y_flat, &[_]c_int{ M, groups, ol }, 3, s));
    return out;
}

/// Dense plain8 FITQ linear: y = x @ W^T.
pub fn linearPlain8(
    x: mlx.mlx_array,
    u8_w: mlx.mlx_array,
    s_row: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    N: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs[xs.len - 1] != K) return error.BadShape;
    const M: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(K))));
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M, 1, K }, 3, s));
    const y3 = try linearPlain8Grouped(x2, u8_w, s_row, sign_in, out_signs, N, K, 1, rot_in, rot_out, s);
    defer _ = mlx.mlx_array_free(y3);

    var out_shape: [8]c_int = undefined;
    if (xs.len > out_shape.len) return error.BadShape;
    @memcpy(out_shape[0 .. xs.len - 1], xs[0 .. xs.len - 1]);
    out_shape[xs.len - 1] = N;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y3, &out_shape, xs.len, s));
    return out;
}

/// Batched grouped plain8 FITQ linear: `x` is `[L, groups, K]` -> returns `[L, groups, ol]` (single-launch!).
pub fn linearPlain8Grouped(
    x: mlx.mlx_array,
    u8_w: mlx.mlx_array,
    s_row: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    ol: c_int,
    K: c_int,
    groups: c_int,
    rot_in: usize,
    rot_out: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len != 3 or xs[1] != groups or xs[2] != K) return error.BadShape;
    const M: c_int = xs[0];
    const dt = mlx.mlx_array_dtype(x);
    const N_tot: c_int = ol * groups;

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ M * groups, K }, 2, s));

    var x_rot = mlx.mlx_array_new();
    var own_xrot = false;
    defer if (own_xrot) {
        _ = mlx.mlx_array_free(x_rot);
    };
    if (rot_in > 1) {
        x_rot = try rhtIn(x2, sign_in orelse return error.BadShape, rot_in, s);
        own_xrot = true;
    } else {
        x_rot = x2;
    }

    var y_flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_flat);

    const p8_nax_ok = naxEnabled() and dt == .bfloat16 and @mod(ol, 64) == 0 and @mod(K, 128) == 0;
    const p8_mv_max: c_int = if (p8_nax_ok) envIntOr("FITQ_NAX_P8_MAX_MV", 1) else MATVEC_MAX_ROWS;
    if (M <= p8_mv_max and @mod(K, 16) == 0) {
        const sg_count: c_int = 4;
        const blk_rows: c_int = sg_count * 4;
        const n_tgs = @divFloor(ol + blk_rows - 1, blk_rows);
        const split_k: c_int = pickSplitKPlain8Mv(ol, K, M, groups);
        const out_dt: mlx.mlx_dtype = if (split_k > 1) .float32 else dt;
        const out_sh_mv: [3]c_int = if (split_k > 1) .{ split_k, M, N_tot } else .{ M, N_tot, 1 };
        const out_ndim: usize = if (split_k > 1) 3 else 2;
        const kmv = try cachedKernel("fitq_matvec_plain8_v16_sk", &.{ "x", "u8_w", "s_row" }, matvec_plain8_src);
        const raw = try runKernel(
            kmv,
            &.{ x_rot, u8_w, s_row },
            out_sh_mv[0..out_ndim],
            out_dt,
            .{ n_tgs * sg_count * 32, split_k, groups },
            .{ sg_count * 32, 1, 1 },
            &.{ .{ "N", ol }, .{ "K", K }, .{ "M", M }, .{ "SG_COUNT", sg_count }, .{ "GROUPS", groups }, .{ "SPLIT_K", split_k } },
            &.{ .{ "T", dt }, .{ "OUT_T", out_dt } },
            s,
        );
        if (split_k > 1) {
            defer _ = mlx.mlx_array_free(raw);
            y_flat = try runSplitKReduce(raw, out_signs, M, N_tot, split_k, rot_out, dt, s);
        } else if (rot_out > 1) {
            defer _ = mlx.mlx_array_free(raw);
            y_flat = try rhtOut(raw, out_signs orelse return error.BadShape, rot_out, s);
        } else {
            y_flat = raw;
        }
    } else if (p8_nax_ok) {
        // Apple M5 / G17+ Metal 4 INT8 NAX plain8 matmul (M >= 5, zero dequant buffer!)
        var x_gm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_gm);
        if (groups > 1) {
            var xr3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr3);
            try mlx.check(mlx.mlx_reshape(&xr3, x_rot, &[_]c_int{ M, groups, K }, 3, s));
            var xt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xt);
            try mlx.check(mlx.mlx_transpose_axes(&xt, xr3, &[_]c_int{ 1, 0, 2 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&x_gm, xt, &[_]c_int{ groups * M, K }, 2, s));
        } else {
            try mlx.check(mlx.mlx_reshape(&x_gm, x_rot, &[_]c_int{ M, K }, 2, s));
        }
        const bm_tile: c_int = if (M <= 8) envIntOr("FITQ_NAX_BM_SMALL", 16) else if (M <= 48) 16 else 64;
        const bm_parts: c_int = if (M >= 96) 2 else 1;
        const bm: c_int = bm_tile * bm_parts;
        const gx: c_int = @divExact(ol, 64) * 128;
        const gy: c_int = @divFloor(M + bm - 1, bm);
        const split_k: c_int = pickSplitKNax(ol, K, M, gy, groups);
        const out_dt: mlx.mlx_dtype = if (split_k > 1) .float32 else .bfloat16;
        const out_sh_nax: [3]c_int = if (split_k > 1) .{ split_k, M, N_tot } else .{ M, N_tot, 1 };
        const out_ndim: usize = if (split_k > 1) 3 else 2;
        const knax = try cachedKernelHeader(
            "fitq_matmat_plain8_nax_sk",
            &.{ "x", "u8_w", "s_row" },
            &.{"out"},
            matmat_plain8_nax_src,
            nax_header_h,
        );
        const raw_out = try runKernel(
            knax,
            &.{ x_gm, u8_w, s_row },
            out_sh_nax[0..out_ndim],
            out_dt,
            .{ gx, gy, groups * split_k },
            .{ 128, 1, 1 },
            &.{
                .{ "N", ol },
                .{ "K", K },
                .{ "M", M },
                .{ "BM_TILE", bm_tile },
                .{ "BM_PARTS", bm_parts },
                .{ "GROUPS", groups },
                .{ "SPLIT_K", split_k },
            },
            &.{.{ "OUT_T", out_dt }},
            s,
        );
        if (split_k > 1) {
            defer _ = mlx.mlx_array_free(raw_out);
            y_flat = try runSplitKReduce(raw_out, out_signs, M, N_tot, split_k, rot_out, dt, s);
        } else if (rot_out > 1) {
            defer _ = mlx.mlx_array_free(raw_out);
            y_flat = try rhtOut(raw_out, out_signs orelse return error.BadShape, rot_out, s);
        } else {
            y_flat = raw_out;
        }
    } else {
        const w_rot = try dequantPlain8(u8_w, s_row, N_tot, K, dt, s);
        defer _ = mlx.mlx_array_free(w_rot);
        var y_rot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_rot);
        if (groups > 1) {
            var xr3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr3);
            try mlx.check(mlx.mlx_reshape(&xr3, x_rot, &[_]c_int{ M, groups, K }, 3, s));
            var x_gmk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_gmk);
            try mlx.check(mlx.mlx_transpose_axes(&x_gmk, xr3, &[_]c_int{ 1, 0, 2 }, 3, s));
            var w_gok = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_gok);
            try mlx.check(mlx.mlx_reshape(&w_gok, w_rot, &[_]c_int{ groups, ol, K }, 3, s));
            var w_gko = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_gko);
            try mlx.check(mlx.mlx_transpose_axes(&w_gko, w_gok, &[_]c_int{ 0, 2, 1 }, 3, s));
            var y_gmo = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_gmo);
            try mlx.check(mlx.mlx_matmul(&y_gmo, x_gmk, w_gko, s));
            var y_mgo = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_mgo);
            try mlx.check(mlx.mlx_transpose_axes(&y_mgo, y_gmo, &[_]c_int{ 1, 0, 2 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&y_rot, y_mgo, &[_]c_int{ M, N_tot }, 2, s));
        } else {
            var w_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_t);
            try mlx.check(mlx.mlx_transpose(&w_t, w_rot, s));
            try mlx.check(mlx.mlx_matmul(&y_rot, x_rot, w_t, s));
        }
        if (rot_out > 1) {
            y_flat = try rhtOut(y_rot, out_signs orelse return error.BadShape, rot_out, s);
        } else {
            try mlx.check(mlx.mlx_array_set(&y_flat, y_rot));
        }
    }

    defer _ = mlx.mlx_array_free(y_flat);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y_flat, &[_]c_int{ M, groups, ol }, 3, s));
    return out;
}

/// Mixed-width FITQ MoE gather matvec (handles heterogeneous code_id across experts in ONE launch!).
pub fn gatherMoePacked(
    x: mlx.mlx_array,
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    out_signs: mlx.mlx_array,
    exp_meta: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    sign_in_shared: ?mlx.mlx_array,
    sign_in_per_expert: ?mlx.mlx_array,
    N: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gatherMoePackedSliced(x, streams, s_row, out_signs, exp_meta, rhs_idx, sign_in_shared, sign_in_per_expert, N, N, 0, K, rot_in, rot_out, false, s);
}

pub fn gatherMoePackedSliced(
    x: mlx.mlx_array,
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    out_signs: mlx.mlx_array,
    exp_meta: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    sign_in_shared: ?mlx.mlx_array,
    sign_in_per_expert: ?mlx.mlx_array,
    N: c_int,
    N_full: c_int,
    row_off: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
    sorted: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len < 2 or xs[xs.len - 1] != K) return error.BadShape;
    const x_rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(K))));
    const n_out: c_int = @intCast(mlx.mlx_array_size(rhs_idx));
    if (@mod(n_out, x_rows) != 0) return error.BadShape;
    const xdiv: c_int = @divExact(n_out, x_rows);
    const dt = mlx.mlx_array_dtype(x);

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ x_rows, K }, 2, s));

    var ids_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_u32);
    var ids_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_flat);
    try mlx.check(mlx.mlx_reshape(&ids_flat, rhs_idx, &[_]c_int{n_out}, 1, s));
    try mlx.check(mlx.mlx_astype(&ids_u32, ids_flat, .uint32, s));

    const E: c_int = mlx.getShape(exp_meta)[0];
    const use_nax_moe = useNaxMoe(sorted, n_out, E, xdiv, dt, N, K);
    const pre_dt: mlx.mlx_dtype = if (use_nax_moe) .bfloat16 else .float32;

    var x_f32 = mlx.mlx_array_new();
    var blk_sums = mlx.mlx_array_new();
    var nblk: c_int = 1;
    defer _ = mlx.mlx_array_free(x_f32);
    defer _ = mlx.mlx_array_free(blk_sums);
    var eff_xdiv = xdiv;

    if (rot_in > 1) {
        if (sign_in_shared) |si| {
            const pre = try prepXRotAndSum(x2, si, rot_in, pre_dt, s);
            x_f32 = pre.x_f32;
            blk_sums = pre.blk_sums;
            nblk = pre.nblk;
        } else if (sign_in_per_expert) |sipe| {
            if (xdiv != 1) return error.BadShape;
            const pre = try prepMoeXRotAndSum(x2, sipe, ids_u32, rot_in, pre_dt, s);
            x_f32 = pre.x_f32;
            blk_sums = pre.blk_sums;
            nblk = pre.nblk;
            eff_xdiv = 1;
        } else {
            return error.BadShape;
        }
    } else {
        const pre = try prepXRotAndSum(x2, null, 1, pre_dt, s);
        x_f32 = pre.x_f32;
        blk_sums = pre.blk_sums;
        nblk = pre.nblk;
    }

    const out_sh = [_]c_int{ n_out, N };
    var raw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(raw);

    if (use_nax_moe) {
        // Keep tile_m=64 so active experts read weights ONCE per 64 tokens (memory-bound on NAX!)
        const tile_m: c_int = if (n_out <= 96) envIntOr("FITQ_NAX_MOE_BM", 16) else 64;
        const max_tiles: c_int = @min(n_out, E + @divFloor(n_out + tile_m - 1, tile_m));
        const kbuild = try cachedKernel("fitq_moe_build_tiles", &.{"rhs_idx"}, moe_build_tiles_src);
        const td_sh = [_]c_int{ max_tiles, 3 };
        const tile_desc = try runKernel(
            kbuild,
            &.{ids_u32},
            &td_sh,
            .uint32,
            .{ 256, 1, 1 },
            .{ 256, 1, 1 },
            &.{ .{ "E", E }, .{ "N_OUT", n_out }, .{ "TILE_M", tile_m }, .{ "MAX_TILES", max_tiles } },
            &.{},
            s,
        );
        defer _ = mlx.mlx_array_free(tile_desc);

        const knax = try cachedKernelHeader(
            "fitq_moe_nax",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "tile_desc" },
            &.{"out"},
            moe_nax_src,
            nax_header_h,
        );
        raw = try runKernel(
            knax,
            &.{ x_f32, blk_sums, streams, s_row, exp_meta, tile_desc },
            &out_sh,
            .bfloat16,
            .{ @divExact(N, 64) * 128, max_tiles, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "NBLK", nblk },
                .{ "MAX_TILES", max_tiles },
                .{ "BM_TILE", tile_m },
            },
            &.{},
            s,
        );
    } else if (sorted and n_out >= 192 and E <= 1024) {
        // 32x32x64 simdgroup_float8x8 sorted MoE prefill (up to 32x fewer weight reads on Metal 3.2!)
        const tile_m: c_int = 32;
        const max_tiles: c_int = @min(n_out, E + @divFloor(n_out + tile_m - 1, tile_m));
        const kbuild = try cachedKernel("fitq_moe_build_tiles", &.{"rhs_idx"}, moe_build_tiles_src);
        const td_sh = [_]c_int{ max_tiles, 3 };
        const tile_desc = try runKernel(
            kbuild,
            &.{ids_u32},
            &td_sh,
            .uint32,
            .{ 256, 1, 1 },
            .{ 256, 1, 1 },
            &.{ .{ "E", E }, .{ "N_OUT", n_out }, .{ "TILE_M", tile_m }, .{ "MAX_TILES", max_tiles } },
            &.{},
            s,
        );
        defer _ = mlx.mlx_array_free(tile_desc);

        const nt32 = @divFloor(@divExact(N, 16) + 1, 2);
        const kbmoe = try cachedKernel(
            "fitq_moe_gather_batched_f32x",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "tile_desc" },
            moe_gather_batched_src,
        );
        raw = try runKernel(
            kbmoe,
            &.{ x_f32, blk_sums, streams, s_row, exp_meta, tile_desc },
            &out_sh,
            dt,
            .{ nt32 * 128, max_tiles, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "XDIV", eff_xdiv },
                .{ "NBLK", nblk },
                .{ "MAX_TILES", max_tiles },
            },
            &.{.{ "T", dt }},
            s,
        );
    } else {
        const dummy_lhs = dummyU32();
        defer _ = mlx.mlx_array_free(dummy_lhs);
        const kmoe = try cachedKernel(
            "fitq_moe_gather_ctg_f32x",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "rhs_idx", "lhs_idx" },
            moe_gather_src,
        );
        raw = try runKernel(
            kmoe,
            &.{ x_f32, blk_sums, streams, s_row, exp_meta, ids_u32, dummy_lhs },
            &out_sh,
            dt,
            .{ @divExact(N, 16) * 128, n_out, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "XDIV", eff_xdiv },
                .{ "NBLK", nblk },
                .{ "USE_LHS", 0 },
            },
            &.{.{ "T", dt }},
            s,
        );
    }
    if (rot_out > 1) {
        defer _ = mlx.mlx_array_free(raw);
        return moeRhtSliced(raw, out_signs, ids_u32, @divExact(N_full, 32), @divExact(row_off, 32), rot_out, 1, s);
    }
    return raw;
}


/// 0-barrier fused FP32 clampedSwiGLU(g, u, lim) -> T[same shape as g] (replaces 7 eager MLX launches!).
pub fn clampedSwiglu(g: mlx.mlx_array, u: mlx.mlx_array, limit: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const n_tot: c_int = @intCast(mlx.mlx_array_size(g));
    const dt = mlx.mlx_array_dtype(g);
    const lim_v = [_]f32{limit};
    const lim_sh = [_]c_int{1};
    const lim_arr = mlx.mlx_array_new_data(@ptrCast(&lim_v), &lim_sh, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_arr);

    var gf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gf);
    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_reshape(&gf, g, &[_]c_int{n_tot}, 1, s));
    try mlx.check(mlx.mlx_reshape(&uf, u, &[_]c_int{n_tot}, 1, s));

    const k = try cachedKernel("fitq_clamped_swiglu", &.{ "g", "u", "lim" }, clamped_swiglu_src);
    const tg: c_int = 256;
    const gx: c_int = @divFloor(n_tot + tg - 1, tg) * tg;
    const out1_sh = [_]c_int{n_tot};
    const out1 = try runKernel(
        k,
        &.{ gf, uf, lim_arr },
        &out1_sh,
        dt,
        .{ gx, 1, 1 },
        .{ tg, 1, 1 },
        &.{.{ "N_TOT", n_tot }},
        &.{.{ "T", dt }},
        s,
    );
    defer _ = mlx.mlx_array_free(out1);
    const gs = mlx.getShape(g);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, out1, gs.ptr, gs.len, s));
    return out;
}

/// Fused FITQ MoE gate_up rot_out(128) + clampedSwiGLU*wts + down rot_in(256) + blk_sums in ONE launch!
pub fn moeRht128SwigluRht256(
    raw_gu: mlx.mlx_array,
    gu_out_signs: mlx.mlx_array,
    dn_in_signs: mlx.mlx_array,
    rhs_idx_u32: mlx.mlx_array,
    wts: mlx.mlx_array,
    lim: mlx.mlx_array,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !PrepX {
    if (@mod(inter, 256) != 0) return error.BadShape;
    const n_out: c_int = @intCast(mlx.mlx_array_size(rhs_idx_u32));
    const nblk: c_int = @divExact(inter, 256);
    const dt = mlx.mlx_array_dtype(raw_gu);
    const wdt = mlx.mlx_array_dtype(wts);
    const k = try cachedKernelMulti(
        "fitq_moe_rht128_swiglu_rht256",
        &.{ "raw_gu", "gu_out_signs", "dn_in_signs", "rhs_idx", "wts", "lim" },
        &.{ "out", "blk_sums" },
        moe_rht128_swiglu_rht256_src,
    );
    var gu2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu2);
    try mlx.check(mlx.mlx_reshape(&gu2, raw_gu, &[_]c_int{ n_out, inter * 2 }, 2, s));
    var w1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1);
    try mlx.check(mlx.mlx_reshape(&w1, wts, &[_]c_int{n_out}, 1, s));
    const gx: c_int = nblk * 64;
    const out_sh = [_]c_int{ n_out, inter };
    const bs_sh = [_]c_int{ n_out, nblk };
    const pair = try runKernel2(
        k,
        &.{ gu2, gu_out_signs, dn_in_signs, rhs_idx_u32, w1, lim },
        &out_sh,
        out_dt,
        &bs_sh,
        .float32,
        .{ gx, n_out, 1 },
        .{ 64, 1, 1 },
        &.{.{ "INTER", inter }},
        &.{ .{ "T", dt }, .{ "WT_T", wdt }, .{ "OUT_T", out_dt } },
        s,
    );
    return .{ .x_f32 = pair.a, .blk_sums = pair.b, .nblk = nblk };
}

/// Zero-barrier fused FITQ MoE down rot_out(128) + top-K expert combine + shared add in ONE launch!
pub fn moeRht128Combine(
    raw_dn: mlx.mlx_array,
    dn_out_signs: mlx.mlx_array,
    rhs_idx_u32: mlx.mlx_array,
    inv_opt: ?mlx.mlx_array,
    sh: mlx.mlx_array,
    L: c_int,
    K_topk: c_int,
    D: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (@mod(D, 128) != 0) return error.BadShape;
    const dt = mlx.mlx_array_dtype(raw_dn);
    const nblk: c_int = @divExact(D, 128);
    const gx: c_int = nblk * 32;
    var sh_dt = mlx.mlx_array_new();
    var own_sh = false;
    defer if (own_sh) { _ = mlx.mlx_array_free(sh_dt); };
    if (mlx.mlx_array_dtype(sh) != dt) {
        try mlx.check(mlx.mlx_astype(&sh_dt, sh, dt, s));
        own_sh = true;
    } else {
        sh_dt = sh;
    }
    var sh2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh2);
    try mlx.check(mlx.mlx_reshape(&sh2, sh_dt, &[_]c_int{ L, D }, 2, s));

    var inv_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv_u32);
    const use_inv: c_int = if (inv_opt) |iv| blk: {
        var iv_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iv_flat);
        try mlx.check(mlx.mlx_reshape(&iv_flat, iv, &[_]c_int{ L * K_topk }, 1, s));
        try mlx.check(mlx.mlx_astype(&inv_u32, iv_flat, .uint32, s));
        break :blk 1;
    } else blk: {
        inv_u32 = dummyU32();
        break :blk 0;
    };

    const k = try cachedKernel(
        "fitq_moe_rht128_combine",
        &.{ "raw_dn", "dn_out_signs", "rhs_idx", "inv", "sh" },
        moe_rht128_combine_src,
    );
    const out_sh = [_]c_int{ L, D };
    return runKernel(
        k,
        &.{ raw_dn, dn_out_signs, rhs_idx_u32, inv_u32, sh2 },
        &out_sh,
        dt,
        .{ gx, L, 1 },
        .{ 32, 1, 1 },
        &.{ .{ "D", D }, .{ "K", K_topk }, .{ "USE_INV", use_inv } },
        &.{.{ "T", dt }},
        s,
    );
}

fn naxMoeMinOut() c_int {
    const State = struct {
        var inited: bool = false;
        var val: c_int = 289;
    };
    if (!State.inited) {
        State.inited = true;
        if (std.c.getenv("FITQ_NAX_MOE_MIN")) |p| {
            const sl = std.mem.span(p);
            if (std.fmt.parseInt(c_int, sl, 10)) |v| {
                if (v >= 1) State.val = v;
            } else |_| {}
        }
    }
    return State.val;
}

pub fn useNaxMoe(sorted: bool, n_out: c_int, E: c_int, xdiv: c_int, dt: mlx.mlx_dtype, N: c_int, K: c_int) bool {
    return sorted and n_out >= naxMoeMinOut() and E <= 1024 and xdiv == 1 and naxEnabled() and dt == .bfloat16 and @mod(N, 64) == 0 and @mod(K, 128) == 0;
}

/// Run the raw MoE gather kernel (NAX sorted, batched, or decode ctg) on ALREADY-ROTATED (x_rot, blk_sums) with NO trailing rot_out!
pub fn gatherMoeRawFromPrepped(
    x_rot: mlx.mlx_array,
    blk_sums: mlx.mlx_array,
    nblk: c_int,
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    exp_meta: mlx.mlx_array,
    ids_u32: mlx.mlx_array,
    lhs_u32_opt: ?mlx.mlx_array,
    N: c_int,
    N_full: c_int,
    row_off: c_int,
    K: c_int,
    eff_xdiv: c_int,
    dt: mlx.mlx_dtype,
    sorted: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const n_out: c_int = @intCast(mlx.mlx_array_size(ids_u32));
    const E: c_int = mlx.getShape(exp_meta)[0];
    const out_sh = [_]c_int{ n_out, N };
    if (useNaxMoe(sorted, n_out, E, eff_xdiv, dt, N, K) and mlx.mlx_array_dtype(x_rot) == .bfloat16) {
        const tile_m: c_int = if (n_out <= 96) envIntOr("FITQ_NAX_MOE_BM", 16) else 64;
        const max_tiles: c_int = @min(n_out, E + @divFloor(n_out + tile_m - 1, tile_m));
        const kbuild = try cachedKernel("fitq_moe_build_tiles", &.{"rhs_idx"}, moe_build_tiles_src);
        const td_sh = [_]c_int{ max_tiles, 3 };
        const tile_desc = try runKernel(
            kbuild,
            &.{ids_u32},
            &td_sh,
            .uint32,
            .{ 256, 1, 1 },
            .{ 256, 1, 1 },
            &.{ .{ "E", E }, .{ "N_OUT", n_out }, .{ "TILE_M", tile_m }, .{ "MAX_TILES", max_tiles } },
            &.{},
            s,
        );
        defer _ = mlx.mlx_array_free(tile_desc);

        const knax = try cachedKernelHeader(
            "fitq_moe_nax",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "tile_desc" },
            &.{"out"},
            moe_nax_src,
            nax_header_h,
        );
        return runKernel(
            knax,
            &.{ x_rot, blk_sums, streams, s_row, exp_meta, tile_desc },
            &out_sh,
            .bfloat16,
            .{ @divExact(N, 64) * 128, max_tiles, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "NBLK", nblk },
                .{ "MAX_TILES", max_tiles },
                .{ "BM_TILE", tile_m },
            },
            &.{},
            s,
        );
    } else if (sorted and n_out >= 192 and E <= 1024 and mlx.mlx_array_dtype(x_rot) == .float32) {
        const tile_m: c_int = 32;
        const max_tiles: c_int = @min(n_out, E + @divFloor(n_out + tile_m - 1, tile_m));
        const kbuild = try cachedKernel("fitq_moe_build_tiles", &.{"rhs_idx"}, moe_build_tiles_src);
        const td_sh = [_]c_int{ max_tiles, 3 };
        const tile_desc = try runKernel(
            kbuild,
            &.{ids_u32},
            &td_sh,
            .uint32,
            .{ 256, 1, 1 },
            .{ 256, 1, 1 },
            &.{ .{ "E", E }, .{ "N_OUT", n_out }, .{ "TILE_M", tile_m }, .{ "MAX_TILES", max_tiles } },
            &.{},
            s,
        );
        defer _ = mlx.mlx_array_free(tile_desc);

        const nt32 = @divFloor(@divExact(N, 16) + 1, 2);
        const kbmoe = try cachedKernel(
            "fitq_moe_gather_batched_f32x",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "tile_desc" },
            moe_gather_batched_src,
        );
        return runKernel(
            kbmoe,
            &.{ x_rot, blk_sums, streams, s_row, exp_meta, tile_desc },
            &out_sh,
            dt,
            .{ nt32 * 128, max_tiles, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "XDIV", eff_xdiv },
                .{ "NBLK", nblk },
                .{ "MAX_TILES", max_tiles },
            },
            &.{.{ "T", dt }},
            s,
        );
    } else {
        var lhs_arr = mlx.mlx_array_new();
        var own_lhs = false;
        defer if (own_lhs) { _ = mlx.mlx_array_free(lhs_arr); };
        const use_lhs: c_int = if (lhs_u32_opt) |la| blk: {
            lhs_arr = la;
            break :blk 1;
        } else blk: {
            lhs_arr = dummyU32();
            own_lhs = true;
            break :blk 0;
        };
        const kmoe = try cachedKernel(
            "fitq_moe_gather_ctg_f32x",
            &.{ "x", "blk_sums", "streams", "s_row", "exp_meta", "rhs_idx", "lhs_idx" },
            moe_gather_src,
        );
        return runKernel(
            kmoe,
            &.{ x_rot, blk_sums, streams, s_row, exp_meta, ids_u32, lhs_arr },
            &out_sh,
            dt,
            .{ @divExact(N, 16) * 128, n_out, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ "N", N },
                .{ "N_FULL", N_full },
                .{ "ROW_OFF", row_off },
                .{ "K", K },
                .{ "N_OUT", n_out },
                .{ "XDIV", eff_xdiv },
                .{ "NBLK", nblk },
                .{ "USE_LHS", use_lhs },
            },
            &.{.{ "T", dt }},
            s,
        );
    }
}
