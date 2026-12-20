//! Affine logits with a float store. The row dimension is tiled on the GPU.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const source = @import("../../../mlx/kernels.zig").source;
const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;

pub const simd = source("kernels/qmm/logits_simd.metal");
pub const q8 = source("kernels/qmm/logits_q8.metal");
pub const nax = source("kernels/qmm/logits_nax.metal");
pub const header = source("kernels/common/mpp_tensor_ops.metal");
pub const inputs = [_][*:0]const u8{ "X", "W", "SC", "BI" };
pub const nax_inputs = inputs ++ [_][*:0]const u8{"XS"};
pub const outputs = [_][*:0]const u8{"Y"};
pub const Path = enum { simd, q8, nax };
pub const Tile = struct { m: c_int, n: c_int, groups: c_int };

pub fn tile(path: Path, rows: c_int) Tile {
    return switch (path) {
        .simd => .{ .m = if (rows <= 8) 8 else 16, .n = 8, .groups = 1 },
        .q8 => .{ .m = if (rows <= 8) 8 else 16, .n = 16, .groups = if (rows <= 8) 8 else 4 },
        .nax => .{ .m = if (rows <= 16) 16 else if (rows <= 32) 32 else 64, .n = 32, .groups = if (rows <= 32) 1 else 2 },
    };
}

var kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);

fn kernel(path: Path) !mlx.mlx_fast_metal_kernel {
    const slot = &kernels[@backingInt(path)];
    if (slot.*) |cached| return cached;
    const names: []const [*:0]const u8 = if (path == .nax) &nax_inputs else &inputs;
    const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = switch (path) {
        .nax => mlx.mlx_fast_metal_kernel_new("msv_logits_nax", ins, outs, nax, header, true, false),
        .q8 => mlx.mlx_fast_metal_kernel_new("msv_logits_q8", ins, outs, q8, "", true, false),
        .simd => mlx.mlx_fast_metal_kernel_new("msv_logits_simd", ins, outs, simd, "", true, false),
    };
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// NAX consumes exact code bytes. Share the bias term's input sums across the vocabulary.
pub fn groupSums(x: Array, rows: c_int, k: c_int, gs: c_int, s: Stream) !Array {
    var groups = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(groups);
    try mlx.check(mlx.mlx_reshape(&groups, x, &.{ rows, @divExact(k, gs), gs }, 3, s));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, groups, .float32, s));
    var sums = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sums);
    try mlx.check(mlx.mlx_sum_axis(&sums, wide, 2, false, s));
    return sums;
}

pub fn project(x: Array, w: Array, sc: Array, bi: Array, bits: u32, group_size: u32, s: Stream) !?Array {
    if (!mlx.streamIsGpu(s) or sc.ctx == null or bi.ctx == null) return null;
    if (bits < 2 or bits > 8 or bits == 7) return null;
    if (group_size != 32 and group_size != 64 and group_size != 128) return null;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .bfloat16 or
        mlx.mlx_array_dtype(bi) != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len == 0 or xs.len > 8 or ws.len != 2) return null;
    const k = xs[xs.len - 1];
    const n = ws[0];
    const gs: c_int = @intCast(group_size);
    if (k <= 0 or n <= 0 or @rem(k, gs) != 0 or @rem(n, 8) != 0 or
        @as(i64, ws[1]) * 32 != @as(i64, k) * bits) return null;
    const tables = [_]c_int{ n, @divExact(k, gs) };
    if (!std.mem.eql(c_int, mlx.getShape(sc), &tables) or !std.mem.eql(c_int, mlx.getShape(bi), &tables)) return null;
    const rows = std.math.cast(c_int, mlx.mlx_array_size(x) / @as(usize, @intCast(k))) orelse return null;
    if (rows <= 0) return null;
    if (rows <= 2) {
        if (try @import("rowqmv.zig").qmvF32(x, w, sc, bi, bits, group_size, s)) |y| return y;
    }
    var path: Path = .simd;
    if (bits == 8 and gs == 64 and @rem(n, 16) == 0) {
        path = if (rows > 8 and @rem(n, 32) == 0 and @import("../../../mlx/device.zig").naxAvailable()) .nax else .q8;
    }
    return try launch(path, x, w, sc, bi, @intCast(bits), gs, rows, k, n, s);
}

pub fn launch(path: Path, x: Array, w: Array, sc: Array, bi: Array, bits: c_int, gs: c_int, rows: c_int, k: c_int, n: c_int, s: Stream) !Array {
    const t = tile(path, rows);
    const threads = t.groups * 32;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, n }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(n, t.n) * threads, @divTrunc(rows - 1, t.m) + 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", bits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", t.m));
    if (path != .simd) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SG", t.groups));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ rows, k }, 2, s));
    const sums = if (path == .nax) try groupSums(flat, rows, k, gs, s) else mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sums);
    const ins = mlx.mlx_vector_array_new_data(&.{ flat, w, sc, bi, sums }, if (path == .nax) 5 else 4);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try kernel(path), ins, cfg, s));
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    const xs = mlx.getShape(x);
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..xs.len], xs);
    shape[xs.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, &shape, xs.len, s));
    return out;
}
