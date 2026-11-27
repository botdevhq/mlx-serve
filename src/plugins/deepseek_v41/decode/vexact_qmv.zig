//! Single-pass multi-row exact QMV/GEMV kernels for `--verify-exact ...,fused`.
//!
//! Computes `R` rows (`1..decode.max_rows`) in one Metal launch, reading weights (and scales/biases) once across all
//! `R` rows while executing each row's exact 1-row MLX arithmetic:
//! - Affine 8-bit (`group_size` in {32, 64, 128}, `K % 256 == 0`): exact `affine_qmv_fast` (`qmv_fast_impl`).
//! - MXFP8 8-bit (`group_size == 32`, `K % 256 == 0`): exact `fp_qmv_fast` (`fp_qmv_fast_impl` + `fp8_e4m3`/`fp8_e8m0`).
//! - Dense (`N >= 4`, `K > 64`, `K < 16 * N`): exact `GEMVKernel` (`BN=1, SM=1, SN=32, TM=4, TN=4`, `simd_shuffle_down`).
//! Returns `null` outside those exact MLX 1-row dispatch domains so callers fall back cleanly to per-row splitting.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const AFFINE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/vexact_qmv_affine.metal");
pub const MXFP8_HEADER = kernelSource("plugins/deepseek_v41/kernels/vexact_qmv_mxfp8_header.metal");
pub const MXFP8_SOURCE = kernelSource("plugins/deepseek_v41/kernels/vexact_qmv_mxfp8.metal");
pub const DENSE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/vexact_gemv_dense.metal");

var affine_kern: ?mlx.mlx_fast_metal_kernel = null;
var mxfp8_kern: ?mlx.mlx_fast_metal_kernel = null;
var dense_kern: ?mlx.mlx_fast_metal_kernel = null;

fn getAffineKernel() !mlx.mlx_fast_metal_kernel {
    if (affine_kern) |k| return k;
    const k = try dsv41.buildKernel("dsv41_vexact_qmv_affine", &.{ "w", "scales", "biases", "x" }, &.{"y"}, AFFINE_SOURCE, "");
    affine_kern = k;
    return k;
}

fn getMxfp8Kernel() !mlx.mlx_fast_metal_kernel {
    if (mxfp8_kern) |k| return k;
    const k = try dsv41.buildKernel("dsv41_vexact_qmv_mxfp8", &.{ "w", "scales", "x" }, &.{"y"}, MXFP8_SOURCE, MXFP8_HEADER);
    mxfp8_kern = k;
    return k;
}

fn getDenseKernel() !mlx.mlx_fast_metal_kernel {
    if (dense_kern) |k| return k;
    const k = try dsv41.buildKernel("dsv41_vexact_gemv_dense", &.{ "w", "x" }, &.{"y"}, DENSE_SOURCE, "");
    dense_kern = k;
    return k;
}

fn supportedDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Single-pass multi-row exact linear `x @ l^T`, bit-identical to `R` 1-row calls to `l.apply`.
/// Returns `null` when the stream, dtype, format, or shape falls outside the exact 1-row MLX kernels.
pub fn apply(sc: *Scope, l: *const dsv41.Lin, x: A) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!supportedDtype(dt)) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len == 0 or xsh.len > 8) return null;
    const K = xsh[xsh.len - 1];
    if (K <= 0) return null;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;
    const max_r: c_int = @intCast(@max(decode.max_rows, decode.exactBatchRowsCap()));
    if (rows < 1 or rows > max_r) return null;

    const wsh = mlx.getShape(l.w);
    if (wsh.len != 2) return null;
    const N = wsh[0];
    if (N <= 0) return null;

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0..xsh.len], xsh);
    out_shape[xsh.len - 1] = N;

    // 1. Dense weight: exact 1-row MLX GEMVKernel (BN=1, SM=1, SN=32, TM=4, TN=4).
    if (l.s.ctx == null) {
        if (mlx.mlx_array_dtype(l.w) != dt or wsh[1] != K) return null;
        if (N < 4 or K <= 64 or @as(i64, K) >= 16 * @as(i64, N)) return null;
        const kern = try getDenseKernel();
        const nsg: c_int = 2;
        const block_m: c_int = nsg * 4;
        const num_tgs: c_int = @divTrunc(N + block_m - 1, block_m);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, xsh.len, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{ .{ "R", rows }, .{ "K", K }, .{ "N", N }, .{ "NSG", nsg } }) |t| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
        }
        const ins = [_]A{ l.w, x };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, sc.s));
        var o = mlx.mlx_array_new();
        return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }

    // 2. Affine 8-bit quantized weight: exact 1-row MLX affine_qmv_fast (K % 256 == 0).
    if (l.qp.mode == .affine and l.qp.bits == 8 and l.b.ctx != null) {
        const gs: c_int = @intCast(l.qp.group_size);
        if (gs != 32 and gs != 64 and gs != 128) return null;
        if (K < 256 or @mod(K, 256) != 0) return null;
        const ssh = mlx.getShape(l.s);
        const bsh = mlx.getShape(l.b);
        if (ssh.len != 2 or bsh.len != 2) return null;
        if (mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != dt or mlx.mlx_array_dtype(l.b) != dt) return null;
        if (wsh[1] * 4 != K or ssh[0] != N or ssh[1] * gs != K or bsh[0] != N or bsh[1] * gs != K) return null;
        const kern = try getAffineKernel();
        const nsg: c_int = 2;
        const nr: c_int = if (rows > 8) 2 else 4;
        const nt: c_int = nsg * nr;
        const num_tgs: c_int = @divTrunc(N + nt - 1, nt);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, xsh.len, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{ .{ "R", rows }, .{ "GS", gs }, .{ "K", K }, .{ "N", N }, .{ "NSG", nsg }, .{ "NR", nr } }) |t| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
        }
        const ins = [_]A{ l.w, l.s, l.b, x };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, sc.s));
        var o = mlx.mlx_array_new();
        return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }

    // 3. MXFP8 8-bit quantized weight: exact 1-row MLX fp_qmv_fast (group_size == 32, K % 256 == 0).
    if (l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32 and l.b.ctx == null) {
        if (K < 256 or @mod(K, 256) != 0) return null;
        const ssh = mlx.getShape(l.s);
        if (ssh.len != 2) return null;
        if (mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return null;
        if (wsh[1] * 4 != K or ssh[0] != N or ssh[1] * 32 != K) return null;
        const kern = try getMxfp8Kernel();
        const nsg: c_int = 2;
        const nr: c_int = if (rows > 8) 2 else 4;
        const nt: c_int = nsg * nr;
        const num_tgs: c_int = @divTrunc(N + nt - 1, nt);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, xsh.len, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{ .{ "R", rows }, .{ "GS", @as(c_int, 32) }, .{ "K", K }, .{ "N", N }, .{ "NSG", nsg }, .{ "NR", nr } }) |t| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
        }
        const ins = [_]A{ l.w, l.s, x };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, sc.s));
        var o = mlx.mlx_array_new();
        return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }

    return null;
}

// ── tests ──────────────────────────────────────────────────────────────────

const testing = std.testing;

fn rawBytes(gpa: std.mem.Allocator, x: A) ![]u8 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, x, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(c));
    const nbytes = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    const out = try gpa.alloc(u8, nbytes);
    const src: [*]const u8 = switch (mlx.mlx_array_dtype(c)) {
        .float32 => @ptrCast(mlx.mlx_array_data_float32(c).?),
        .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(c).?),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(c).?),
        else => return error.UnsupportedDtype,
    };
    @memcpy(out, src[0..nbytes]);
    return out;
}

fn rawRow(gpa: std.mem.Allocator, x: A, r: usize) ![]u8 {
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const row = try sc.slice(x, 0, @intCast(r), @intCast(r + 1));
    return rawBytes(gpa, row);
}

fn makeRandX(sc: *Scope, gpa: std.mem.Allocator, rows: usize, K: usize, dt: mlx.mlx_dtype, seed: u64) !A {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const buf = try gpa.alloc(f32, rows * K);
    defer gpa.free(buf);
    for (buf) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    const f = try sc.keep(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(rows), @intCast(K) }, 2, .float32));
    return if (dt == .float32) f else sc.astype(f, dt);
}

fn makeRandDenseLin(sc: *Scope, gpa: std.mem.Allocator, N: usize, K: usize, dt: mlx.mlx_dtype, seed: u64) !dsv41.Lin {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const buf = try gpa.alloc(f32, N * K);
    defer gpa.free(buf);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(K)));
    for (buf) |*v| v.* = rnd.floatNorm(f32) * scale;
    const f = try sc.keep(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(N), @intCast(K) }, 2, .float32));
    const w = if (dt == .float32) f else try sc.astype(f, dt);
    try mlx.check(mlx.mlx_array_eval(w));
    return .{ .w = w };
}

fn makeRandAffineLin(sc: *Scope, gpa: std.mem.Allocator, N: usize, K: usize, gs: u32, dt: mlx.mlx_dtype, seed: u64) !dsv41.Lin {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const wbuf = try gpa.alloc(u32, N * (K / 4));
    defer gpa.free(wbuf);
    for (wbuf) |*v| v.* = rnd.int(u32);
    const ng = K / gs;
    const sbuf = try gpa.alloc(f32, N * ng);
    defer gpa.free(sbuf);
    const bbuf = try gpa.alloc(f32, N * ng);
    defer gpa.free(bbuf);
    for (sbuf, bbuf) |*sv, *bv| {
        sv.* = (rnd.float(f32) * 0.02) + 1e-4;
        bv.* = (rnd.float(f32) - 0.5) * 0.2;
    }
    const w = try sc.keep(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ @intCast(N), @intCast(K / 4) }, 2, .uint32));
    const sf = try sc.keep(mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{ @intCast(N), @intCast(ng) }, 2, .float32));
    const bf = try sc.keep(mlx.mlx_array_new_data(bbuf.ptr, &[_]c_int{ @intCast(N), @intCast(ng) }, 2, .float32));
    const s = if (dt == .float32) sf else try sc.astype(sf, dt);
    const b = if (dt == .float32) bf else try sc.astype(bf, dt);
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(s));
    try mlx.check(mlx.mlx_array_eval(b));
    return .{ .w = w, .s = s, .b = b, .qp = .{ .bits = 8, .group_size = gs, .mode = .affine } };
}

fn makeRandMxfp8Lin(sc: *Scope, gpa: std.mem.Allocator, N: usize, K: usize, seed: u64) !dsv41.Lin {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const wbuf = try gpa.alloc(u32, N * (K / 4));
    defer gpa.free(wbuf);
    for (wbuf) |*v| {
        // Avoid e4m3 NaN bytes (0x7F / 0xFF) in random synthetic weights; NaN is tested explicitly in the edge-case test.
        var b: [4]u8 = undefined;
        for (&b) |*byte| {
            var x = rnd.int(u8);
            if ((x & 0x7F) == 0x7F) x ^= 1;
            byte.* = x;
        }
        v.* = std.mem.readInt(u32, &b, .little);
    }
    const ng = K / 32;
    const sbuf = try gpa.alloc(u8, N * ng);
    defer gpa.free(sbuf);
    for (sbuf) |*sv| sv.* = 118 + rnd.uintLessThan(u8, 16);
    const w = try sc.keep(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ @intCast(N), @intCast(K / 4) }, 2, .uint32));
    const s = try sc.keep(mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{ @intCast(N), @intCast(ng) }, 2, .uint8));
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(s));
    return .{ .w = w, .s = s, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
}

fn checkExactK1to6(gpa: std.mem.Allocator, sc: *Scope, label: []const u8, lin: *const dsv41.Lin, x_all: A) !void {
    const RMAX = 6;
    var ref: [RMAX][]u8 = undefined;
    for (0..RMAX) |r| {
        const y1 = try lin.apply(sc, try sc.slice(x_all, 0, @intCast(r), @intCast(r + 1)));
        ref[r] = try rawRow(gpa, y1, 0);
    }
    defer for (&ref) |b| gpa.free(b);

    var stock_diffs: usize = 0;
    var fused_diffs: usize = 0;
    for (1..RMAX + 1) |k| {
        const xk = try sc.slice(x_all, 0, 0, @intCast(k));
        const yf = (try apply(sc, lin, xk)) orelse return error.KernelDeclined;
        for (0..k) |r| {
            const got = try rawRow(gpa, yf, r);
            defer gpa.free(got);
            if (!std.mem.eql(u8, got, ref[r])) fused_diffs += 1;
        }
        if (k >= 2) {
            const ys = try lin.apply(sc, xk);
            for (0..k) |r| {
                const got = try rawRow(gpa, ys, r);
                defer gpa.free(got);
                if (!std.mem.eql(u8, got, ref[r])) stock_diffs += 1;
            }
        }
    }
    std.debug.print("[vexact-fused] {s}: k=1..6 fused={d}/21 rows differ (stock k=2..6={d}/20)\n", .{ label, fused_diffs, stock_diffs });
    try testing.expectEqual(@as(usize, 0), fused_diffs);
}

test "dsv41 verify exact fused: real shapes k=1..6 bit-identical to 1-row steps (head8, head bf16, engram mxfp8 and bf16)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;

    // 1. LM head8: [129280, 5120] affine 8-bit g64, bf16
    {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try makeRandX(&sc, gpa, 6, 5120, .bfloat16, 101);
        const lin = try makeRandAffineLin(&sc, gpa, 129280, 5120, 64, .bfloat16, 102);
        try checkExactK1to6(gpa, &sc, "head8 [129280,5120] affine8 g64 bf16", &lin, x);
    }
    // 2. LM head bf16: [129280, 5120] dense bf16
    {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try makeRandX(&sc, gpa, 6, 5120, .bfloat16, 103);
        const lin = try makeRandDenseLin(&sc, gpa, 129280, 5120, .bfloat16, 104);
        try checkExactK1to6(gpa, &sc, "head [129280,5120] dense bf16", &lin, x);
    }
    // 3. Engram wkv mxfp8: [25600, 1280] and [25600, 6144] mxfp8 g32, bf16
    for ([_]usize{ 1280, 6144 }) |K| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try makeRandX(&sc, gpa, 6, K, .bfloat16, 200 + K);
        const lin = try makeRandMxfp8Lin(&sc, gpa, 25600, K, 300 + K);
        var buf: [64]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&buf, "engram wkv [25600,{d}] mxfp8 g32 bf16", .{K});
        try checkExactK1to6(gpa, &sc, lbl, &lin, x);
    }
    // 4. Engram wkv bf16: [25600, 1280] and [25600, 6144] dense bf16
    for ([_]usize{ 1280, 6144 }) |K| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try makeRandX(&sc, gpa, 6, K, .bfloat16, 400 + K);
        const lin = try makeRandDenseLin(&sc, gpa, 25600, K, .bfloat16, 500 + K);
        var buf: [64]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&buf, "engram wkv [25600,{d}] dense bf16", .{K});
        try checkExactK1to6(gpa, &sc, lbl, &lin, x);
    }
}

test "dsv41 verify exact fused: edge cases k=1..6 bit-identical (partial N, tail K, subnormals, -0.0, all e4m3/e8m0 codes, fp16/f32, g32/g128, fallbacks)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();

    // A. Partial output rows N % 16 != 0 and N < 8 (affine & mxfp8) and N % 4 != 0 (dense)
    for ([_]usize{ 1, 7, 13, 259 }) |N| {
        const x = try makeRandX(&sc, gpa, 6, 512, .bfloat16, 1000 + N);
        const la = try makeRandAffineLin(&sc, gpa, N, 512, 64, .bfloat16, 1100 + N);
        const lm = try makeRandMxfp8Lin(&sc, gpa, N, 512, 1200 + N);
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&b1, "edge affine partial N={d}", .{N}), &la, x);
        try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&b2, "edge mxfp8 partial N={d}", .{N}), &lm, x);
    }
    for ([_]usize{ 4, 5, 19, 259 }) |N| {
        for ([_]usize{ 65, 130, 300 }) |K| {
            if (K >= 16 * N) continue;
            const x = try makeRandX(&sc, gpa, 6, K, .bfloat16, 2000 + N * 17 + K);
            const ld = try makeRandDenseLin(&sc, gpa, N, K, .bfloat16, 2100 + N * 17 + K);
            var buf: [64]u8 = undefined;
            try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&buf, "edge dense N={d} K={d}", .{ N, K }), &ld, x);
        }
    }

    // B. Other affine group sizes (32, 128) and dtypes (float16, float32)
    for ([_]u32{ 32, 128 }) |gs| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
            const x = try makeRandX(&sc, gpa, 6, 512, dt, 3000 + gs + @as(u64, @intCast(@intFromEnum(dt))));
            const la = try makeRandAffineLin(&sc, gpa, 261, 512, gs, dt, 3100 + gs + @as(u64, @intCast(@intFromEnum(dt))));
            var buf: [64]u8 = undefined;
            try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&buf, "edge affine gs={d} dt={s}", .{ gs, @tagName(dt) }), &la, x);
        }
    }
    for ([_]mlx.mlx_dtype{ .float16, .float32 }) |dt| {
        const x = try makeRandX(&sc, gpa, 6, 512, dt, 3200 + @as(u64, @intCast(@intFromEnum(dt))));
        const lm = try makeRandMxfp8Lin(&sc, gpa, 261, 512, 3300 + @as(u64, @intCast(@intFromEnum(dt))));
        const ld = try makeRandDenseLin(&sc, gpa, 261, 300, dt, 3400 + @as(u64, @intCast(@intFromEnum(dt))));
        const xd = try makeRandX(&sc, gpa, 6, 300, dt, 3500 + @as(u64, @intCast(@intFromEnum(dt))));
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&b1, "edge mxfp8 dt={s}", .{@tagName(dt)}), &lm, x);
        try checkExactK1to6(gpa, &sc, try std.fmt.bufPrint(&b2, "edge dense dt={s}", .{@tagName(dt)}), &ld, xd);
    }

    // C. Adversarial MXFP8: EVERY finite fp8_e4m3 byte (0x00..0xFE incl. subnormals 0x01..0x07, -0.0 0x80, ±448),
    //    extreme e8m0 scales (0x00 subnormal 2^-127, 0x01, 0x7F, 0xFE), and adversarial x (-0.0, subnormals, cancellations).
    {
        const N: usize = 32;
        const K: usize = 512;
        var wbytes: [N * K]u8 = undefined;
        for (0..N) |row| {
            for (0..K) |col| {
                var code: u8 = @intCast((row * 13 + col) & 0xFF);
                if ((code & 0x7F) == 0x7F) code ^= 1; // keep finite here; NaN tested below
                wbytes[row * K + col] = code;
            }
        }
        var sbytes: [N * (K / 32)]u8 = undefined;
        const extreme_scales = [_]u8{ 0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0xFD, 0xFE };
        for (0..sbytes.len) |i| sbytes[i] = extreme_scales[i % extreme_scales.len];
        var xvals: [6 * K]f32 = undefined;
        const adv_x = [_]f32{ 0.0, -0.0, 1.0, -1.0, 1e-38, -1e-38, 1e3, -1e3, 0.125, -0.125, 65504.0, -65504.0 };
        for (0..6) |r| {
            for (0..K) |col| {
                xvals[r * K + col] = adv_x[(r * 7 + col) % adv_x.len];
            }
        }
        const w = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&wbytes), &[_]c_int{ N, K / 4 }, 2, .uint32));
        const s = try sc.keep(mlx.mlx_array_new_data(&sbytes, &[_]c_int{ N, K / 32 }, 2, .uint8));
        const xf = try sc.keep(mlx.mlx_array_new_data(&xvals, &[_]c_int{ 6, K }, 2, .float32));
        const xb = try sc.astype(xf, .bfloat16);
        const lin: dsv41.Lin = .{ .w = w, .s = s, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        try checkExactK1to6(gpa, &sc, "edge mxfp8 all-e4m3 + extreme-e8m0 + adv-x", &lin, xb);

        // NaN codes (e4m3 0x7F/0xFF and e8m0 0xFF): verify NaN bit-class matches 1-row step
        wbytes[0] = 0x7F;
        sbytes[1] = 0xFF;
        const wn = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&wbytes), &[_]c_int{ N, K / 4 }, 2, .uint32));
        const sn = try sc.keep(mlx.mlx_array_new_data(&sbytes, &[_]c_int{ N, K / 32 }, 2, .uint8));
        const linn: dsv41.Lin = .{ .w = wn, .s = sn, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        try checkExactK1to6(gpa, &sc, "edge mxfp8 NaN codes 0x7F/0xFF", &linn, xb);
    }

    // D. Adversarial Affine 8-bit: w bytes 0x00..0xFF, negative/zero/large scales & biases, cancelling x & -0.0
    {
        const N: usize = 33;
        const K: usize = 512;
        const gs: usize = 64;
        var wbytes: [N * K]u8 = undefined;
        for (0..wbytes.len) |i| wbytes[i] = @intCast(i & 0xFF);
        var svals: [N * (K / gs)]f32 = undefined;
        var bvals: [N * (K / gs)]f32 = undefined;
        const adv_s = [_]f32{ 0.0, -0.0, 1e-6, -1e-6, 0.05, -0.05, 1.0, -1.0 };
        const adv_b = [_]f32{ 0.0, -0.0, -12.5, 12.5, 1e-4, -1e-4, 0.5, -0.5 };
        for (0..svals.len) |i| {
            svals[i] = adv_s[i % adv_s.len];
            bvals[i] = adv_b[(i * 3) % adv_b.len];
        }
        var xvals: [6 * K]f32 = undefined;
        const adv_x = [_]f32{ 0.0, -0.0, 3.25, -3.25, 1e-30, -1e-30, 128.0, -128.0 };
        for (0..6) |r| for (0..K) |col| {
            xvals[r * K + col] = adv_x[(r * 5 + col) % adv_x.len];
        };
        const w = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&wbytes), &[_]c_int{ N, K / 4 }, 2, .uint32));
        const sf = try sc.keep(mlx.mlx_array_new_data(&svals, &[_]c_int{ N, K / gs }, 2, .float32));
        const bf = try sc.keep(mlx.mlx_array_new_data(&bvals, &[_]c_int{ N, K / gs }, 2, .float32));
        const xf = try sc.keep(mlx.mlx_array_new_data(&xvals, &[_]c_int{ 6, K }, 2, .float32));
        const lin: dsv41.Lin = .{ .w = w, .s = try sc.astype(sf, .bfloat16), .b = try sc.astype(bf, .bfloat16), .qp = .{ .bits = 8, .group_size = gs, .mode = .affine } };
        try checkExactK1to6(gpa, &sc, "edge affine8 adv w/s/b/x", &lin, try sc.astype(xf, .bfloat16));
    }

    // E. Fallback guards: unsupported shapes/formats return null cleanly
    {
        const x128 = try makeRandX(&sc, gpa, 2, 128, .bfloat16, 9001);
        const l128 = try makeRandAffineLin(&sc, gpa, 32, 128, 64, .bfloat16, 9002);
        try testing.expect((try apply(&sc, &l128, x128)) == null);

        const x384 = try makeRandX(&sc, gpa, 2, 384, .bfloat16, 9003);
        const l384 = try makeRandMxfp8Lin(&sc, gpa, 32, 384, 9004);
        try testing.expect((try apply(&sc, &l384, x384)) == null);

        const x9 = try makeRandX(&sc, gpa, 9, 256, .bfloat16, 9005);
        const l9 = try makeRandAffineLin(&sc, gpa, 32, 256, 64, .bfloat16, 9006);
        try testing.expect((try apply(&sc, &l9, x9)) == null);

        const xd3 = try makeRandX(&sc, gpa, 2, 128, .bfloat16, 9007);
        const ld3 = try makeRandDenseLin(&sc, gpa, 3, 128, .bfloat16, 9008);
        try testing.expect((try apply(&sc, &ld3, xd3)) == null);

        const xd64 = try makeRandX(&sc, gpa, 2, 64, .bfloat16, 9009);
        const ld64 = try makeRandDenseLin(&sc, gpa, 32, 64, .bfloat16, 9010);
        try testing.expect((try apply(&sc, &ld64, xd64)) == null);
    }
}

fn benchLinearUs(gpa: std.mem.Allocator, lin: *const dsv41.Lin, x: A, mode: enum { stock, split, fused }) !f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    const rows: usize = @intCast(mlx.getShape(x)[0]);
    const reps = 7;
    const warm = 3;
    var times: [reps]f64 = undefined;
    for (0..warm + reps) |rep| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const t0 = iou.nowUsMonotonic(io);
        const out = switch (mode) {
            .stock => try lin.apply(&sc, x),
            .split => blk: {
                var parts: [decode.max_rows]A = undefined;
                for (0..rows) |r| parts[r] = try lin.apply(&sc, try sc.slice(x, 0, @intCast(r), @intCast(r + 1)));
                break :blk try sc.concat(parts[0..rows], 0);
            },
            .fused => (try apply(&sc, lin, x)) orelse return error.KernelDeclined,
        };
        try mlx.check(mlx.mlx_array_eval(out));
        const us: f64 = @floatFromInt(iou.nowUsMonotonic(io) - t0);
        if (rep >= warm) times[rep - warm] = us;
    }
    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    return times[reps / 2];
}

test "dsv41 verify exact fused ubench: head8, engram mxfp8 and bf16 (k=1..6, stock vs split vs fused)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;

    const Case = struct { name: []const u8, kind: enum { affine8, mxfp8, dense }, N: usize, K: usize, bytes: f64 };
    const cases = [_]Case{
        .{ .name = "head8 [129280,5120]", .kind = .affine8, .N = 129280, .K = 5120, .bytes = 129280.0 * (5120.0 + 4.0 * 5120.0 / 64.0) },
        .{ .name = "engram [25600,6144] mxfp8", .kind = .mxfp8, .N = 25600, .K = 6144, .bytes = 25600.0 * (6144.0 + 6144.0 / 32.0) },
        .{ .name = "engram [25600,1280] mxfp8", .kind = .mxfp8, .N = 25600, .K = 1280, .bytes = 25600.0 * (1280.0 + 1280.0 / 32.0) },
        .{ .name = "engram [25600,6144] bf16", .kind = .dense, .N = 25600, .K = 6144, .bytes = 25600.0 * 6144.0 * 2.0 },
    };
    for (cases, 0..) |cs, ci_| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const lin = switch (cs.kind) {
            .affine8 => try makeRandAffineLin(&sc, gpa, cs.N, cs.K, 64, .bfloat16, 700 + ci_),
            .mxfp8 => try makeRandMxfp8Lin(&sc, gpa, cs.N, cs.K, 700 + ci_),
            .dense => try makeRandDenseLin(&sc, gpa, cs.N, cs.K, .bfloat16, 700 + ci_),
        };
        const x_all = try makeRandX(&sc, gpa, 6, cs.K, .bfloat16, 800 + ci_);
        for (1..7) |k| {
            const xk = try sc.slice(x_all, 0, 0, @intCast(k));
            try mlx.check(mlx.mlx_array_eval(xk));
            const u_stock = try benchLinearUs(gpa, &lin, xk, .stock);
            const u_split = try benchLinearUs(gpa, &lin, xk, .split);
            const u_fused = try benchLinearUs(gpa, &lin, xk, .fused);
            std.debug.print("[vexact-ubench] {s} k={d}: stock={d:.0} us, split={d:.0} us, fused={d:.0} us ({d:.0} GB/s, speedup vs split {d:.2}x)\n", .{
                cs.name, k, u_stock, u_split, u_fused, cs.bytes / u_fused / 1e3, u_split / u_fused,
            });
        }
    }
}

test "dsv41 exact-batch max=16 vexact_qmv matches 1-row bit-identically at R=12 and R=16" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const t_eb = env.override(.MLX_SERVE_DSV41_EXACT_BATCH, "1");
    defer t_eb.restore();
    const t_ebm = env.override(.MLX_SERVE_DSV41_EXACT_BATCH_MAX, "16");
    defer t_ebm.restore();
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const affine = try makeRandAffineLin(&sc, gpa, 512, 512, 64, .bfloat16, 901);
    const mxfp8 = try makeRandMxfp8Lin(&sc, gpa, 512, 512, 902);
    const dense = try makeRandDenseLin(&sc, gpa, 512, 512, .bfloat16, 903);
    for ([_]usize{ 12, 16 }) |R| {
        const x = try makeRandX(&sc, gpa, R, 512, .bfloat16, 910 + R);
        for ([_]*const dsv41.Lin{ &affine, &mxfp8, &dense }) |lin| {
            const got = (try apply(&sc, lin, x)) orelse return error.KernelDeclined;
            var parts: [16]A = undefined;
            for (0..R) |r| parts[r] = try lin.apply(&sc, try sc.slice(x, 0, @intCast(r), @intCast(r + 1)));
            const want = try sc.concat(parts[0..R], 0);
            try mlx.check(mlx.mlx_array_eval(got));
            try mlx.check(mlx.mlx_array_eval(want));
            const gb = mlx.mlx_array_data_bfloat16(got).?[0 .. R * 512];
            const wb = mlx.mlx_array_data_bfloat16(want).?[0 .. R * 512];
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wb), std.mem.sliceAsBytes(gb));
        }
    }
}
