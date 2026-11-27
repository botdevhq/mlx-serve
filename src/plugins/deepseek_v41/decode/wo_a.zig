//! k6 `wo_a` (`~/plans/dsv41-decode-kernels-spec.md`): the attention's split partials merged (the sink in the
//! denominator, the inverse rope on each head's tail) and run through the grouped wo_a in one dispatch.
//!
//! A threadgroup owns a tile of one wo_a group's outputs and ONE of the group's heads: it merges that head's splits
//! into threadgroup memory, streams its rows' 512 mxfp8 weights against every row's head and publishes the partial
//! sums; the last of a tile's heads to arrive adds them in head order, so the bytes never depend on arrival order,
//! and writes `oa`. The merged heads stay f32 into the sums where today's chain rounds them to bf16 first.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mxfp8_qmv = @import("../../../sdk/blocks/qmm/mxfp8_qmv.zig");
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const contract = @import("../contract.zig");
const dsv41 = @import("../deepseek_v41.zig");
const proj = @import("attn_proj.zig");
const decode = @import("decode.zig");
const fixture = @import("fixture.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a.metal");
pub const FAST_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_fast.metal");
pub const MERGE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_merge.metal");
pub const PROJ_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_proj.metal");
/// The e4m3 pair decode the SDK's mxfp8 GEMV uses, a word's four values, and the matrix units' tile op.
pub const HEADER = mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_header.metal") ++ kernelSource("plugins/deepseek_v41/kernels/dec_nax_header.metal");
pub const FAST_HEADER = mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_header.metal");
pub const INS = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "periods", "w", "scales", "counter" };
pub const OUTS = [_][*:0]const u8{ "out", "parts" };
pub const MERGE_INS = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "periods" };
pub const MERGE_OUTS = [_][*:0]const u8{"merged"};
pub const PROJ_INS = [_][*:0]const u8{ "merged", "w", "scales" };
pub const PROJ_OUTS = [_][*:0]const u8{"out"};

pub const ProjGeom = struct { nsg: c_int, nr: c_int, c: c_int, use_tg: c_int = 1, mb: c_int = 4 };

/// Dispatch counters for tests (confirming 2-stage merge+proj engaged when enabled and stayed idle when off).
pub var attn_out_woa_calls: u64 = 0;
pub var dec_proj_woa58_calls: u64 = 0;

var merge_kernel_cache: ?mlx.mlx_fast_metal_kernel = null;
var proj_kernel_cache: ?mlx.mlx_fast_metal_kernel = null;

pub fn buildMerge() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_wo_a_merge", &MERGE_INS, &MERGE_OUTS, MERGE_SOURCE, "");
}

pub fn buildProj() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_wo_a_proj", &PROJ_INS, &PROJ_OUTS, PROJ_SOURCE, FAST_HEADER);
}

fn mergeKernel() !mlx.mlx_fast_metal_kernel {
    if (merge_kernel_cache) |k| return k;
    const k = try buildMerge();
    merge_kernel_cache = k;
    return k;
}

fn projKernel() !mlx.mlx_fast_metal_kernel {
    if (proj_kernel_cache) |k| return k;
    const k = try buildProj();
    proj_kernel_cache = k;
    return k;
}

pub fn defaultProjGeom(rows: c_int) ProjGeom {
    // R=1..4: zero TG memory / zero barriers (512 TGs = 6.4 TGs/core on 80-core M5 Ultra, C=4).
    // R=5..8: 8 KiB TG-staged MB=4 chunks (512 TGs, <=57 live regs, eliminates odd-R=7 cliff).
    return if (rows <= 4)
        .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 0, .mb = 4 }
    else
        .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 4 };
}

pub fn defaultProjGeom58(rows: c_int) ProjGeom {
    // --dec-proj-fast woa58 (R=5..8): single-pass TG-staged C=2 (NSG=8, NR=4, MB=R, M5 Ultra tuned):
    // 256 TGs (3.2/core on 80-core M5 Ultra), 256 thr/TG, <=16 KiB TG mem, 1 pass / 8 barriers total,
    // zero odd-R=7 branches. Native M5 Ultra [bench-woa58]: beats c2_tg4x4 at R=5/6/7/8
    // (68.6/73.8/81.0/86.0 vs 71.7/77.5/81.6/88.2 us, up to -5.0% at R=6) and s8r8 by -0.18..-0.31 ms/40L (-20..-32 MiB).
    return .{ .nsg = 8, .nr = 4, .c = 2, .use_tg = 1, .mb = rows };
}

pub const FastMode = enum(u8) { off = 0, s8r8 = 1, s4r16 = 2, s4r8 = 3 };

pub fn fastMode() FastMode {
    const v = @import("../../../env.zig").span(.MLX_SERVE_DSV41_WOA_FAST) orelse return .off;
    if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "on") or std.mem.eql(u8, v, "s8r8")) return .s8r8;
    if (std.mem.eql(u8, v, "2") or std.mem.eql(u8, v, "s4r16")) return .s4r16;
    if (std.mem.eql(u8, v, "3") or std.mem.eql(u8, v, "s4r8")) return .s4r8;
    return .off;
}

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_wo_a", &INS, &OUTS, SOURCE, HEADER);
}

pub fn buildFast() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_wo_a_fast", &INS, &OUTS, FAST_SOURCE, FAST_HEADER);
}

/// The head's width: 32 lanes of 16 channels.
const HD = 512;
/// Words of the arrival counter (a word per tile of every group); it counts modulo the heads of a group, so the
/// same zeroed array serves every dispatch.
pub const counter_words = 1024;

/// The arrival counter, zeroed once (by the model, beside its kernels).
pub fn newCounter() A {
    return mlx.mlx_array_new_data(&std.mem.zeroes([counter_words]u32), &[_]c_int{counter_words}, 1, .uint32);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Simdgroups of a threadgroup and the weight rows each streams: a threadgroup owns NSG * NR outputs. The matrix units
/// take 32 rows a simdgroup, from `nax_rows` activation rows on (below, the vector units' one pass over the weights is
/// the cheaper); they exist on M5 and newer.
const NSG = 8;
const NR = 8;
const NAX_NSG = 4;
const NAX_NR = 32;
const nax_rows = 4;

fn useNax(rows: c_int) bool {
    // `--verify-exact woa`: the vector units at every row count, as the 1-row step runs
    return rows >= nax_rows and device.naxAvailable() and !@import("../vexact.zig").on(.woa, @intCast(rows));
}

/// One dispatch from the shapes: the grid, the threadgroup, the outputs and the template ints; null where the kernel
/// declines (rows past a verify block, a head that is not 512 wide, tiles that do not cut the outputs).
pub const Plan = struct {
    grid: [3]c_int,
    tg: [3]c_int,
    out: [2]c_int,
    parts: [3]c_int,
    ints: [11]Int,

    pub const Int = struct { name: [*:0]const u8, v: c_int };
};

pub fn planGeom(rows: c_int, heads: c_int, splits: c_int, dim: c_int, groups: c_int, out_rank: c_int, rd: usize, nax: bool, nsg: c_int, nr: c_int) ?Plan {
    const nt = nsg * nr;
    if (rows < 1 or rows > decode.rowsCap() or splits < 1 or splits > 8 or dim != HD or groups < 1 or @mod(heads, groups) != 0) return null;
    if (out_rank < nt or @mod(out_rank, nt) != 0 or groups * @divExact(out_rank, nt) > counter_words) return null;
    const tg = nsg * 32;
    return .{
        .grid = .{ @divExact(out_rank, nt) * tg, heads, 1 },
        .tg = .{ tg, 1, 1 },
        .out = .{ rows, groups * out_rank },
        .parts = .{ @divExact(heads, groups), rows, groups * out_rank },
        .ints = .{
            .{ .name = "R", .v = rows },      .{ .name = "S", .v = splits },
            .{ .name = "H", .v = heads },     .{ .name = "D", .v = dim },
            .{ .name = "RD", .v = ci(rd) },   .{ .name = "HPG", .v = @divExact(heads, groups) },
            .{ .name = "OL", .v = out_rank }, .{ .name = "OW", .v = groups * out_rank },
            .{ .name = "NSG", .v = nsg },     .{ .name = "NR", .v = nr },
            .{ .name = "NAX", .v = @intFromBool(nax) },
        },
    };
}

pub fn planFast(rows: c_int, heads: c_int, splits: c_int, dim: c_int, groups: c_int, out_rank: c_int, rd: usize, mode: FastMode) ?Plan {
    const geom: [2]c_int = switch (mode) {
        .off => return null,
        .s8r8 => .{ 8, 8 },
        .s4r16 => .{ 4, 16 },
        .s4r8 => .{ 4, 8 },
    };
    return planGeom(rows, heads, splits, dim, groups, out_rank, rd, false, geom[0], geom[1]);
}

pub fn plan(rows: c_int, heads: c_int, splits: c_int, dim: c_int, groups: c_int, out_rank: c_int, rd: usize, nax: bool) ?Plan {
    const nsg: c_int = if (nax) NAX_NSG else NSG;
    const nr: c_int = if (nax) NAX_NR else NR;
    const nt = nsg * nr;
    if (rows < 1 or rows > decode.rowsCap() or splits < 1 or splits > 8 or dim != HD or groups < 1 or @mod(heads, groups) != 0) return null;
    if (out_rank < nt or @mod(out_rank, nt) != 0 or groups * @divExact(out_rank, nt) > counter_words) return null;
    const tg = nsg * 32;
    return .{
        .grid = .{ @divExact(out_rank, nt) * tg, heads, 1 },
        .tg = .{ tg, 1, 1 },
        .out = .{ rows, groups * out_rank },
        .parts = .{ @divExact(heads, groups), rows, groups * out_rank },
        .ints = .{
            .{ .name = "R", .v = rows },      .{ .name = "S", .v = splits },
            .{ .name = "H", .v = heads },     .{ .name = "D", .v = dim },
            .{ .name = "RD", .v = ci(rd) },   .{ .name = "HPG", .v = @divExact(heads, groups) },
            .{ .name = "OL", .v = out_rank }, .{ .name = "OW", .v = groups * out_rank },
            .{ .name = "NSG", .v = nsg },     .{ .name = "NR", .v = nr },
            .{ .name = "NAX", .v = @intFromBool(nax) },
        },
    };
}

/// `oa` [R, groups * o_lora] in `act` from the split partials (`pacc` [R, H, S, D] f32, `pm` and `pl` [R, H, S]),
/// the sink [H], `meta` (int32, [0] the first row's position), the inverse rope periods and wo_a's mxfp8 words
/// `w` [groups, o_lora, K / 4] and scales [groups, o_lora, K / 32]; `extra` is an input the kernel never reads (a
/// chain's dependency). Null where the shapes or formats are not the kernel's.
pub fn launchWithPlan(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, p: Plan, odt: mlx.mlx_dtype, ins: [8]A, counter: A, extra: ?A) !?A {
    const ps = mlx.getShape(ins[0]);
    const ws = mlx.getShape(ins[6]);
    if (mlx.mlx_array_size(ins[3]) != ps[1] or mlx.mlx_array_size(ins[5]) != @divExact(@as(usize, @intCast(p.ints[4].v)), 2) or ws[2] * 4 != p.ints[5].v * ps[3]) return null;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.out, 2, odt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.parts, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, p.grid[0], p.grid[1], p.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, p.tg[0], p.tg[1], p.tg[2]));
    for (p.ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", odt));
    var all: [10]A = undefined;
    @memcpy(all[0..8], &ins);
    all[8] = counter;
    if (extra) |e| all[9] = e;
    const iv = mlx.mlx_vector_array_new_data(&all, if (extra != null) 10 else 9);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn launchFast(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, rd: usize, odt: mlx.mlx_dtype, ins: [8]A, counter: A, extra: ?A, mode: FastMode) !?A {
    const ps = mlx.getShape(ins[0]);
    const ws = mlx.getShape(ins[6]);
    if (ps.len != 4 or ws.len != 3) return null;
    const dts = [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .int32, .float32, .uint32, .uint8 };
    for (ins, dts) |x, dt| if (mlx.mlx_array_dtype(x) != dt) return null;
    const p = planFast(ps[0], ps[1], ps[2], ps[3], ws[0], ws[1], rd, mode) orelse return null;
    return launchWithPlan(sc, kern, p, odt, ins, counter, extra);
}

pub fn launch(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, rd: usize, odt: mlx.mlx_dtype, ins: [8]A, counter: A, extra: ?A) !?A {
    const ps = mlx.getShape(ins[0]);
    const ws = mlx.getShape(ins[6]);
    if (ps.len != 4 or ws.len != 3) return null;
    const dts = [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .int32, .float32, .uint32, .uint8 };
    for (ins, dts) |x, dt| if (mlx.mlx_array_dtype(x) != dt) return null;
    const p = plan(ps[0], ps[1], ps[2], ps[3], ws[0], ws[1], rd, useNax(ps[0])) orelse return null;
    if (mlx.mlx_array_size(ins[3]) != ps[1] or mlx.mlx_array_size(ins[5]) != rd / 2 or ws[2] * 4 != p.ints[5].v * ps[3]) return null;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.out, 2, odt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.parts, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, p.grid[0], p.grid[1], p.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, p.tg[0], p.tg[1], p.tg[2]));
    for (p.ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", odt));
    var all: [10]A = undefined;
    @memcpy(all[0..8], &ins);
    all[8] = counter;
    if (extra) |e| all[9] = e;
    const iv = mlx.mlx_vector_array_new_data(&all, if (extra != null) 10 else 9);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn launchMergeProjWith(
    sc: *Scope,
    kmerge: mlx.mlx_fast_metal_kernel,
    kproj: mlx.mlx_fast_metal_kernel,
    rd: usize,
    odt: mlx.mlx_dtype,
    ins: [8]A,
    geom: ProjGeom,
    extra: ?A,
) !?A {
    const ps = mlx.getShape(ins[0]);
    const ws = mlx.getShape(ins[6]);
    if (ps.len != 4 or ws.len != 3) return null;
    const dts = [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .int32, .float32, .uint32, .uint8 };
    for (ins, dts) |x, dt| if (mlx.mlx_array_dtype(x) != dt) return null;
    const rows = ps[0];
    const heads = ps[1];
    const splits = ps[2];
    const dim = ps[3];
    const groups = ws[0];
    const out_rank = ws[1];
    const nt = geom.nsg * geom.nr;
    if (rows < 1 or rows > decode.rowsCap() or splits < 1 or splits > 8 or dim != HD or groups < 1 or @mod(heads, groups) != 0) return null;
    if (rd > HD or (rd % 2) != 0) return null;
    if (geom.nsg < 1 or geom.nr < 1 or (geom.c != 1 and geom.c != 2 and geom.c != 4) or @mod(geom.nr, geom.c) != 0) return null;
    if (rows * geom.c > 32) return null;
    if (out_rank < nt or @mod(out_rank, nt) != 0) return null;
    const hpg = @divExact(heads, groups);
    if (mlx.mlx_array_size(ins[3]) != heads or mlx.mlx_array_size(ins[5]) != rd / 2 or ws[2] * 4 != hpg * dim) return null;

    // Stage 1: merge split partials + sink + inverse RoPE ONCE into [H, R, D] float32 (1.0 MiB at R=8).
    const ntiles: c_int = 2;
    const d4 = @divExact(dim, 4);
    const q_per_tg = @divExact(d4, ntiles);
    const mc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(mc);
    const mshape = [_]c_int{ heads, rows, dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &mshape, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, d4, heads, rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, q_per_tg, 1, 1));
    for ([_]Plan.Int{
        .{ .name = "R", .v = rows },
        .{ .name = "S", .v = splits },
        .{ .name = "H", .v = heads },
        .{ .name = "D", .v = dim },
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "NTILES", .v = ntiles },
    }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, t.name, t.v));
    var m_in: [7]A = undefined;
    @memcpy(m_in[0..6], ins[0..6]);
    if (extra) |e| m_in[6] = e;
    const miv = mlx.mlx_vector_array_new_data(&m_in, if (extra != null) 7 else 6);
    defer _ = mlx.mlx_vector_array_free(miv);
    var mov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(mov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mov, kmerge, miv, mc, sc.s));
    var merged = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&merged, mov, 0));
    // Free handle as soon as Stage 2 captures it in the graph so transient memory stays 1.0 MiB across all 40 layers.
    defer _ = mlx.mlx_array_free(merged);

    // Stage 2: contiguous grouped mxfp8 projection across all HPG heads in exact order (0 TG mem, 0 atomics).
    const pc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(pc);
    const oshape = [_]c_int{ rows, groups * out_rank };
    const tg = geom.nsg * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pc, &oshape, 2, odt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(pc, @divExact(out_rank, nt) * tg, groups, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(pc, tg, 1, 1));
    for ([_]Plan.Int{
        .{ .name = "R", .v = rows },
        .{ .name = "HPG", .v = hpg },
        .{ .name = "D", .v = dim },
        .{ .name = "OL", .v = out_rank },
        .{ .name = "OW", .v = groups * out_rank },
        .{ .name = "NSG", .v = geom.nsg },
        .{ .name = "NR", .v = geom.nr },
        .{ .name = "C", .v = geom.c },
        .{ .name = "USE_TG", .v = geom.use_tg },
        .{ .name = "MB", .v = geom.mb },
    }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pc, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(pc, "OT", odt));
    const p_in = [_]A{ merged, ins[6], ins[7] };
    const piv = mlx.mlx_vector_array_new_data(&p_in, 3);
    defer _ = mlx.mlx_vector_array_free(piv);
    var pov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&pov, kproj, piv, pc, sc.s));
    var out = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&out, pov, 0), &out);
}

pub fn launchMergeProj(sc: *Scope, rd: usize, odt: mlx.mlx_dtype, ins: [8]A, extra: ?A) !?A {
    const ps = mlx.getShape(ins[0]);
    if (ps.len != 4 or ps[0] < 1 or ps[0] > 4) return null;
    const km = try mergeKernel();
    const kp = try projKernel();
    return launchMergeProjWith(sc, km, kp, rd, odt, ins, defaultProjGeom(ps[0]), extra);
}

pub fn launchMergeProj58(sc: *Scope, rd: usize, odt: mlx.mlx_dtype, ins: [8]A, extra: ?A) !?A {
    const ps = mlx.getShape(ins[0]);
    if (ps.len != 4 or ps[0] < 5 or ps[0] > decode.rowsCap()) return null;
    const km = try mergeKernel();
    const kp = try projKernel();
    return launchMergeProjWith(sc, km, kp, rd, odt, ins, defaultProjGeom58(ps[0]), extra);
}

/// The layer's `attnOutRoped` input from the splits: `oa` [R, 8192] in the model's activation dtype, what wo_b reads.
/// Null (the old path runs) off the GPU, where wo_a is not the release's 8-bit mxfp8 of group 32, or past the rows,
/// splits or head width `plan` declines.
pub fn apply(sc: *Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, kern: mlx.mlx_fast_metal_kernel, counter: A, inv: A, meta: A, pacc: A, pm: A, pl: A) !?A {
    const wo = &ly.wo_a;
    if (!mlx.streamIsGpu(sc.s) or wo.s.ctx == null or wo.qp.mode != .mxfp8 or wo.qp.bits != 8 or wo.qp.group_size != 32) return null;
    const ins = .{ pacc, pm, pl, ly.sink, meta, inv, wo.w, wo.s };
    const ps = mlx.getShape(pacc);
    if (ps.len == 4 and !useNax(ps[0])) {
        if (ps[0] >= 5 and proj.decProjFastWoa58()) {
            if (try launchMergeProj58(sc, m.cfg.dsv4_rope_head_dim, m.act, ins, null)) |out| {
                dec_proj_woa58_calls += 1;
                return out;
            }
        }
        if (proj.attnOutFastWoa()) {
            if (try launchMergeProj(sc, m.cfg.dsv4_rope_head_dim, m.act, ins, null)) |out| {
                attn_out_woa_calls += 1;
                return out;
            }
        }
        const fm = fastMode();
        if (fm != .off) if (m.dec.wo_a_fast) |kf| {
            if (try launchFast(sc, kf, m.cfg.dsv4_rope_head_dim, m.act, ins, counter, null, fm)) |out| return out;
        };
    }
    return launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, counter, null);
}

// ── the kernel contract ──

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;

const inf = kit.inf;
const nan = kit.nan;
const RD = 64;
const HPG = 8;
const OL = 1024;
const act: mlx.mlx_dtype = .bfloat16;

/// An e4m3 byte's value (sign, 4 exponent bits at bias 7, 3 mantissa bits; subnormal at exponent 0).
fn e4m3(b: u8) f64 {
    const s: f64 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    return s * if (e == 0) m * 0x1p-9 else (1 + m / 8) * std.math.ldexp(@as(f64, 1), e - 7);
}

/// The e4m3 byte of the integer `c` (|c| <= 15, exact).
fn e4m3Of(c: i32) u8 {
    if (c == 0) return 0;
    const a: u32 = @abs(c);
    const e: u5 = @intCast(31 - @clz(a));
    const m = ((a << 3) >> e) & 7;
    return @intCast((if (c < 0) @as(u32, 0x80) else 0) | ((@as(u32, e) + 7) << 3) | m);
}

fn depthWoA(s: Shape) usize {
    return s.k + 16;
}

const WoA = struct {
    pub const Params = struct { s: usize = 4, groups: usize = 2, p0: usize = 3001, nax: bool = false };
    const slot = struct {
        const pacc = 0;
        const pm = 1;
        const pl = 2;
        const sink = 3;
        const periods = 5;
        const w = 6;
        const scales = 7;
    };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.k != HPG * HD) return null;
        const pl = plan(ci(s.rows), ci(p.groups * HPG), ci(p.s), HD, ci(p.groups), ci(s.n), RD, p.nax) orelse return null;
        var g = metal.Geometry{ .grid = pl.grid, .tg = pl.tg, .unread = 0b10 };
        g.out(&pl.out, act);
        g.out(&pl.parts, .float32);
        for (pl.ints) |t| g.int(t.name, t.v);
        g.dtype("OT", act);
        return g;
    }

    pub fn count(p: Params, s: Shape) usize {
        return s.rows * p.groups * s.n;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const G = k.p.groups;
        const S = k.p.s;
        const H = G * HPG;
        const pacc = try k.add(.float32, &.{ R, H, S, HD });
        const pm = try k.add(.float32, &.{ R, H, S });
        const pl = try k.add(.float32, &.{ R, H, S });
        const sink = try k.add(.float32, &.{ 1, H, 1 });
        const meta = try k.add(.int32, &.{6});
        const periods = try k.add(.float32, &.{RD / 2});
        const w = try k.add(.uint32, &.{ G, N, HPG * HD / 4 });
        const scales = try k.add(.uint8, &.{ G, N, HPG * HD / 32 });
        _ = try k.add(.uint32, &.{counter_words});
        @memcpy(meta, &[_]f64{ @floatFromInt(k.p.p0), @floatFromInt(R), HD, 128, 144, 0 });
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, pm, -2, 4);
                kit.uniform(rng, pl, 1, 20);
                kit.uniform(rng, sink, -3, 3);
                for (periods, 0..) |*v, i| v.* = -std.math.pow(f64, 10000, @as(f64, @floatFromInt(i)) / 32);
                for (pm, pl, 0..) |*m, *l, j| {
                    // An empty split (no rows of its own) every so often, as the split kernel writes it.
                    const empty = j % 13 == 5;
                    if (empty) {
                        m.* = -inf;
                        l.* = 0;
                    }
                    for (pacc[j * HD ..][0..HD]) |*v| v.* = if (empty) 0 else (rng.float(f64) * 2 - 1) * 2 * l.*;
                }
                for (w) |*word| {
                    var bytes: [4]u8 = undefined;
                    for (&bytes) |*b| {
                        b.* = rng.int(u8);
                        while (b.* & 0x7f == 0x7f) b.* = rng.int(u8);
                    }
                    word.* = @floatFromInt(std.mem.readInt(u32, &bytes, .little));
                }
                for (scales) |*v| v.* = @floatFromInt(118 + rng.uintLessThan(u8, 11));
                if (f == .nonfinite) {
                    // A NaN, +Inf, -Inf and both in one head, in rows 0-3, at channels the rope leaves alone.
                    const at = [_][4]usize{ .{ 0, 0, 0, 170 }, .{ 1, 1, 0, 256 }, .{ 2, HPG + 1, 0, 300 }, .{ 3, 2, 0, 20 }, .{ 3, 2, 1, 400 } };
                    const put = [_]f64{ nan, inf, -inf, inf, -inf };
                    for (at, put) |q, v| if (q[0] < R) {
                        pacc[((q[0] * H + q[1]) * S + q[2]) * HD + q[3]] = v;
                    };
                }
            },
            .stress => {
                // Splits that merge to x exactly: the sink far below, every max 0 and sum 1, split 0 holding S * x,
                // the angles zero (periods 2^100); x the mirrored integers of every head, the weights e4m3 integers
                // at scale 1.
                @memset(sink, -1e30);
                @memset(pm, 0);
                @memset(pl, 1);
                @memset(periods, 0x1p100);
                const K = HPG * HD;
                const x = try k.scratch().alloc(f64, K);
                defer k.scratch().free(x);
                const wi = try k.scratch().alloc(f64, G * N * K);
                defer k.scratch().free(wi);
                try contract.stressDot(rng, x, wi, G * N, K, 64, 15, k.scratch());
                @memset(pacc, 0);
                for (0..R) |m| for (0..H) |h| {
                    const dst = pacc[((m * H + h) * S) * HD ..][0..HD];
                    for (dst, x[(h % HPG) * HD ..][0..HD]) |*d, xv| d.* = xv * @as(f64, @floatFromInt(S));
                };
                for (w, 0..) |*word, i| {
                    var bytes: [4]u8 = undefined;
                    for (&bytes, 0..) |*b, j| b.* = e4m3Of(@intFromFloat(wi[i * 4 + j]));
                    word.* = @floatFromInt(std.mem.readInt(u32, &bytes, .little));
                }
                @memset(scales, 127);
            },
        }
    }

    /// float64 over the inputs: each head merged with the sink, its tail unrotated, then every output's dot with its
    /// dequantized weight row; `mag` the terms' magnitude.
    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const G = k.p.groups;
        const S = k.p.s;
        const H = G * HPG;
        const K = HPG * HD;
        const a = k.scratch();
        const x = try a.alloc(f64, R * K);
        defer a.free(x);
        const wrow = try a.alloc(f64, K);
        defer a.free(wrow);
        const t = try a.alloc(f64, K);
        defer a.free(t);
        const pacc = k.in(slot.pacc);
        for (0..G) |g| {
            for (0..R) |m| for (0..HPG) |hh| {
                const h = g * HPG + hh;
                const base = (m * H + h) * S;
                var mx = k.in(slot.sink)[h];
                for (0..S) |j| mx = kit.maxN(mx, k.in(slot.pm)[base + j]);
                var total = @exp(k.in(slot.sink)[h] - mx);
                var wj: [8]f64 = undefined;
                for (0..S) |j| {
                    const l = k.in(slot.pl)[base + j];
                    wj[j] = if (l > 0) @exp(k.in(slot.pm)[base + j] - mx) else 0;
                    total += l * wj[j];
                }
                const o = x[m * K + hh * HD ..][0..HD];
                for (o, 0..) |*v, d| {
                    var s: f64 = 0;
                    for (0..S) |j| s += pacc[(base + j) * HD + d] * wj[j];
                    v.* = s / total;
                }
                for (0..RD / 2) |q| {
                    const th = spec.roundTo(.f32, @as(f64, @floatFromInt(k.p.p0 + m)) * spec.roundTo(.f32, 1 / k.in(slot.periods)[q]));
                    const x1 = o[HD - RD + 2 * q];
                    const x2 = o[HD - RD + 2 * q + 1];
                    o[HD - RD + 2 * q] = x1 * @cos(th) - x2 * @sin(th);
                    o[HD - RD + 2 * q + 1] = x1 * @sin(th) + x2 * @cos(th);
                }
                // The matrix units take the head as the chain hands it to wo_a: in bf16.
                if (k.p.nax) for (o) |*v| {
                    v.* = spec.roundTo(.bf16, v.*);
                };
            };
            for (0..N) |n| {
                const row = g * N + n;
                const words = k.in(slot.w)[row * K / 4 ..][0 .. K / 4];
                for (words, 0..) |word, i| {
                    var bytes: [4]u8 = undefined;
                    std.mem.writeInt(u32, &bytes, @intFromFloat(word), .little);
                    for (bytes, 0..) |b, j| {
                        const idx = i * 4 + j;
                        const e: i32 = @intFromFloat(k.in(slot.scales)[row * K / 32 + idx / 32]);
                        wrow[idx] = e4m3(b) * std.math.ldexp(@as(f64, 1), e - 127);
                    }
                }
                for (0..R) |m| {
                    var mg: f64 = 0;
                    for (t, wrow, x[m * K ..][0..K]) |*term, wv, xv| {
                        term.* = xv * wv;
                        mg += @abs(term.*);
                    }
                    out[(m * G + g) * N + n] = sum.of(t);
                    mag[(m * G + g) * N + n] = mg;
                }
            }
        }
    }
};

/// Served at 256 of a group's 1024 outputs and two groups: the float64 reference would run for seconds otherwise; the
/// reduction (a group's 8 heads of 512) stays the release's.
const served = [_]Shape{
    .{ .rows = 1, .n = 256, .k = HPG * HD },
    .{ .rows = 2, .n = 256, .k = HPG * HD },
    .{ .rows = 3, .n = 256, .k = HPG * HD },
};
const served_nax = [_]Shape{
    .{ .rows = nax_rows, .n = 256, .k = HPG * HD },
    .{ .rows = decode.max_rows, .n = 256, .k = HPG * HD },
};

/// `tg_bytes`: the merged heads of six rows (a row is 512 f32), their split weights and the arrival flag. `m1`, `m2`: the
/// least M1/M2 pipeline thread limit over the instantiations (576 at one and two rows, 512 above), so 256 threads always fit.
const decl: metal.Launch = .{
    .name = "dsv41_dec_wo_a",
    .inputs = &INS,
    .outputs = &OUTS,
    .source = SOURCE,
    .header = HEADER,
    .tg_bytes = 4 * (4 * HD / 4 * decode.max_rows + decode.max_rows * 9 + 1),
    .m1 = 512,
    .m2 = 512,
};

/// The same text on the matrix units: the merged heads as bf16 rows padded 8 apart.
const decl_nax: metal.Launch = .{
    .name = "dsv41_dec_wo_a",
    .inputs = &INS,
    .outputs = &OUTS,
    .source = SOURCE,
    .header = HEADER,
    .tg_bytes = 4 * (decode.max_rows * (HD + 8) / 2 + decode.max_rows * 9 + 1),
    .offline = false,
    .min_gen = 17,
};

pub fn register(set: *kc.Set) !void {
    try kit.add(set, WoA, &decl, .{}, .{
        .name = "dsv41 dec wo_a (split merge, inverse rope, grouped mxfp8)",
        .accum = .f32,
        .depth = depthWoA,
        .ops = 8,
        .out = .bf16,
        .in_place = true,
        .tiles = .{ .{}, .{ .size = NR * NSG, .step = NR * NSG, .min = NR * NSG }, .{} },
        .served = &served,
    });
    try kit.add(set, WoA, &decl_nax, .{ .nax = true }, .{
        .name = "dsv41 dec wo_a (matrix units)",
        .accum = .f32,
        .depth = depthWoA,
        .ops = 8,
        .out = .bf16,
        .in_place = true,
        .tiles = .{ .{}, .{ .size = NAX_NR * NAX_NSG, .step = NAX_NR * NAX_NSG, .min = NAX_NR * NAX_NSG }, .{} },
        .served = &served_nax,
        .nax = true,
    });
}

// ── tests ──

const testing = std.testing;
const none: A = .{ .ctx = null };

/// Today's merge (`attn_merge`) of the partials into roped heads [R, H, D].
fn chainMerge(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, rd: usize, ins: [6]A, extra: ?A) !A {
    const ps = mlx.getShape(ins[0]);
    const mc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(mc);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &[_]c_int{ ps[0], ps[1], ps[3] }, 3, act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, ps[3], ps[1], ps[0]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, ps[3], 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "D", ps[3]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "S", ps[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "OT", act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "RD", ci(rd)));
    var all: [7]A = undefined;
    @memcpy(all[0..6], &ins);
    if (extra) |e| all[6] = e;
    const mv = mlx.mlx_vector_array_new_data(&all, if (extra != null) 7 else 6);
    defer _ = mlx.mlx_vector_array_free(mv);
    var mo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(mo);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mo, kern, mv, mc, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, mo, 0), &o);
}

/// `attnOutRoped`'s grouped wo_a on roped heads `r` [R, H, D]: [R, groups * o_lora].
fn chainWoA(sc: *Scope, r: A, w: A, s: A) !A {
    const L = mlx.getShape(r)[0];
    const og = mlx.getShape(w)[0];
    const ob = try sc.transpose(try sc.reshape(r, &.{ L, og, -1 }), &.{ 1, 0, 2 });
    var ro = mlx.mlx_array_new();
    const oa = try sc.res(mlx.mlx_quantized_matmul(&ro, ob, w, s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), &ro);
    return sc.astype(try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ L, -1 }), act);
}

const Parts = struct { pacc: []f32, pm: []f32, pl: []f32 };

/// Split partials with the structure the split kernel writes: each split's max `pm`, its weights' sum `pl` (>= 1),
/// its output `pacc` = the weighted rows (so about `pl` times a row); some splits empty (max -inf, sum 0).
fn makeParts(a: std.mem.Allocator, seed: u64, R: usize, H: usize, S: usize, D: usize) !Parts {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const pm = try a.alloc(f32, R * H * S);
    const pl = try a.alloc(f32, R * H * S);
    const pacc = try a.alloc(f32, R * H * S * D);
    for (pm, pl, 0..) |*m, *l, j| {
        m.* = -2 + 6 * rnd.float(f32);
        l.* = 1 + 19 * rnd.float(f32);
        const empty = j % 13 == 5;
        if (empty) {
            m.* = -std.math.inf(f32);
            l.* = 0;
        }
        for (pacc[j * D ..][0..D]) |*v| v.* = if (empty) 0 else rnd.floatNorm(f32) * l.*;
    }
    return .{ .pacc = pacc, .pm = pm, .pl = pl };
}

fn upload(data: []const f32, shape: []const c_int) A {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
}

/// The float64 truth: merge of the partials with the sink, the inverse rope, then wo_a over the dequantized `wd`
/// [groups, o_lora, K] (f32 values, exact for the release's fp8), no rounding anywhere: [R, groups * o_lora].
fn truth(a: std.mem.Allocator, parts: Parts, sink: []const f32, periods: []const f32, wd: []const f32, p0: usize, R: usize, S: usize) ![]f32 {
    const H = 64;
    const G = 8;
    const K = H / G * HD;
    const x = try a.alloc(f64, R * H * HD);
    defer a.free(x);
    for (0..R) |m| for (0..H) |h| {
        const base = (m * H + h) * S;
        var mx: f64 = sink[h];
        for (0..S) |j| mx = @max(mx, parts.pm[base + j]);
        var total = @exp(@as(f64, sink[h]) - mx);
        var wj: [8]f64 = undefined;
        for (0..S) |j| {
            wj[j] = if (parts.pl[base + j] > 0) @exp(@as(f64, parts.pm[base + j]) - mx) else 0;
            total += @as(f64, parts.pl[base + j]) * wj[j];
        }
        const o = x[(m * H + h) * HD ..][0..HD];
        for (o, 0..) |*v, d| {
            var s: f64 = 0;
            for (0..S) |j| s += @as(f64, parts.pacc[(base + j) * HD + d]) * wj[j];
            v.* = s / total;
        }
        for (0..RD / 2) |p| {
            const th = @as(f64, @floatFromInt(p0 + m)) / @as(f64, periods[p]);
            const x1 = o[HD - RD + 2 * p];
            const x2 = o[HD - RD + 2 * p + 1];
            o[HD - RD + 2 * p] = x1 * @cos(th) - x2 * @sin(th);
            o[HD - RD + 2 * p + 1] = x1 * @sin(th) + x2 * @cos(th);
        }
    };
    const out = try a.alloc(f32, R * G * OL);
    for (0..R) |m| for (0..G) |g| for (0..OL) |n| {
        const wr = wd[(g * OL + n) * K ..][0..K];
        const xr = x[m * H * HD + g * K ..][0..K];
        var s: f64 = 0;
        for (wr, xr) |wv, xv| s += @as(f64, wv) * xv;
        out[m * G * OL + g * OL + n] = @floatCast(s);
    };
    return out;
}

test "dsv41 dec wo_a: 1 to 6 rows are no further from the float64 truth than today's merge + wo_a chain" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .ctx = 0 });
    defer fx.deinit();
    const li = 20;
    const ly = fx.layer(li);
    const rd = fx.m.cfg.dsv4_rope_head_dim;
    const inv = dsv41.ropeFor(fx.m, li).inv;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const counter = try sc.keep(newCounter());

    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(&deq, ly.wo_a.w, ly.wo_a.s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .float32, .has_value = true }, mlx.gpuStream()));
    const wd = try dsv41.hostF32(deq);
    defer gpa.free(wd);
    const sink = try dsv41.hostF32(ly.sink);
    defer gpa.free(sink);
    const periods = try dsv41.hostF32(inv);
    defer gpa.free(periods);

    const p0: usize = 3001;
    for ([_][2]usize{ .{ 1, 4 }, .{ 2, 4 }, .{ 3, 2 }, .{ 4, 4 }, .{ 5, 8 }, .{ 6, 4 }, .{ 1, 8 }, .{ 6, 1 } }) |rs| {
        const R, const S = rs;
        const parts = try makeParts(gpa, 100 + R, R, 64, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), 64, ci(S), HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), 64, ci(S) }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), 64, ci(S) }));
        const meta = try sc.ints(&.{ @intCast(p0), @intCast(R), 512, 128, 144, 0 }, &.{6});

        const heads = try chainMerge(&sc, fx.m.attn_merge_kernel, rd, .{ pacc, pm, pl, ly.sink, meta, inv }, null);
        const want = try chainWoA(&sc, heads, ly.wo_a.w, ly.wo_a.s);
        const t = try truth(gpa, parts, sink, periods, wd, p0, R, S);
        defer gpa.free(t);
        const w32 = try dsv41.hostF32(want);
        defer gpa.free(w32);
        const got = (try apply(&sc, fx.m, ly, kern, counter, inv, meta, pacc, pm, pl)) orelse return error.Declined;
        try testing.expectEqual(@as(c_int, ci(8 * OL)), mlx.getShape(got)[1]);
        const g32 = try dsv41.hostF32(got);
        defer gpa.free(g32);
        // The counter has moved on: the same inputs give the same bytes.
        const again = (try apply(&sc, fx.m, ly, kern, counter, inv, meta, pacc, pm, pl)) orelse return error.Declined;
        const a32 = try dsv41.hostF32(again);
        defer gpa.free(a32);
        try testing.expectEqualSlices(f32, g32, a32);
        std.debug.print("[dec] wo_a R={d} S={d}: new-chain {e:.2} (rel rms)\n", .{ R, S, decode.relRms(g32, w32) });
        try decode.expectNoWorse("wo_a", g32, w32, t);
    }
}

test "dsv41 dec wo_a: shapes the kernel was not built for are declined" {
    try testing.expect(plan(6, 64, 8, 512, 8, 1024, RD, false) != null);
    try testing.expect(plan(6, 64, 8, 512, 8, 1024, RD, true) != null);
    try testing.expect(plan(6, 64, 8, 512, 8, 1000 + 24, RD, true) != null);
    try testing.expect(plan(6, 64, 8, 512, 8, 96, RD, true) == null);
    try testing.expect(plan(decode.max_rows + 1, 64, 4, 512, 8, 1024, RD, false) == null);
    try testing.expect(plan(0, 64, 4, 512, 8, 1024, RD, false) == null);
    try testing.expect(plan(1, 64, 9, 512, 8, 1024, RD, false) == null);
    try testing.expect(plan(1, 64, 4, 256, 8, 1024, RD, false) == null);
    try testing.expect(plan(1, 60, 4, 512, 8, 1024, RD, false) == null);
    try testing.expect(plan(1, 64, 4, 512, 8, 1000, RD, false) == null);
}

test "dsv41 dec wo_a: the declared launches are the wrapper's, byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    for ([_]bool{ false, true }) |nax| {
        if (nax and !device.naxAvailable()) continue;
        const c = try a.create(kit.Case(WoA));
        defer {
            c.deinit();
            a.destroy(c);
        }
        c.* = .init(a, if (nax) &decl_nax else &decl, .{ .nax = nax });
        try testing.expect(try c.prepare(.{ .rows = if (nax) 6 else 3, .n = 128, .k = HPG * HD }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        const got = (try launch(&sc, kern, RD, act, c.args[0..8].*, c.args[8], null)) orelse return error.Declined;
        try testing.expectEqualSlices(u8, mine, try c.rig.bytesOf(&.{got}));
    }
}

// ── ubench ──

const Copy = struct { w: A, s: A };

/// `n` distinct device copies of random wo_a weights (e4m3 words, e8m0 scales near 1).
fn randomCopies(gpa: std.mem.Allocator, n: usize, G: usize, KW: usize) ![]Copy {
    const wbuf = try gpa.alloc(u32, G * OL * KW);
    defer gpa.free(wbuf);
    const sbuf = try gpa.alloc(u8, G * OL * KW / 8);
    defer gpa.free(sbuf);
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for (wbuf) |*v| v.* = rnd.int(u32);
    for (sbuf) |*v| v.* = 118 + rnd.uintLessThan(u8, 18);
    const out = try gpa.alloc(Copy, n);
    for (out) |*c| c.* = .{
        .w = mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ ci(G), ci(OL), ci(KW) }, 3, .uint32),
        .s = mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{ ci(G), ci(OL), ci(KW / 8) }, 3, .uint8),
    };
    return out;
}

const Bench = struct {
    sc: *Scope,
    kern: mlx.mlx_fast_metal_kernel,
    merge: mlx.mlx_fast_metal_kernel,
    counter: A,
    old: bool,
    copies: []const Copy,
    common: [6]A,
    seed: A,
    prev: A = undefined,

    pub fn step(self: *Bench, i: usize) !A {
        const c = self.copies[i % self.copies.len];
        const dep = if (i == 0) self.seed else self.prev;
        self.prev = if (self.old) blk: {
            const heads = try chainMerge(self.sc, self.merge, RD, self.common, dep);
            break :blk try chainWoA(self.sc, heads, c.w, c.s);
        } else (try launch(self.sc, self.kern, RD, act, .{ self.common[0], self.common[1], self.common[2], self.common[3], self.common[4], self.common[5], c.w, c.s }, self.counter, dep)) orelse return error.Declined;
        return self.prev;
    }
};

/// Microseconds a step takes with its graph already built, median of 7: the GPU's time without the host's graph
/// building that `decode.chainUs` includes.
fn evalUs(ctx: anytype, n: usize) !f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    var times: [7]f64 = undefined;
    for (0..2 + times.len) |rep| {
        var last: A = .{ .ctx = null };
        for (0..n) |i| last = try ctx.step(i);
        const t0 = iou.nowUsMonotonic(io);
        try mlx.check(mlx.mlx_array_eval(last));
        const us = @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / @as(f64, @floatFromInt(n));
        if (rep >= 2) times[rep - 2] = us;
    }
    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    return times[times.len / 2];
}

test "dsv41 dec wo_a: ubench" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const G = 8;
    const H = 64;
    const KW = 1024;
    const S = 4;
    const bytes: f64 = @floatFromInt(G * OL * KW * 4 + G * OL * KW / 8);
    const copies = try randomCopies(gpa, 64, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const kern = try dsv41.buildKernel("dsv41_dec_wo_a_dep", &(INS ++ [_][*:0]const u8{"dep"}), &OUTS, SOURCE, HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const merge = try dsv41.buildKernel("dsv41_attn_merge_dep", &(dsv41.ATTN_MERGE_INS ++ [_][*:0]const u8{"dep"}), &.{"out"}, dsv41.ATTN_MERGE_SOURCE, dsv41.UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(merge);
    const counter = try sc.keep(newCounter());

    var prng = std.Random.DefaultPrng.init(9);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));
    const seed = try sc.keep(upload(&sink, &.{H}));

    for ([_]usize{ 1, 2, 4, decode.max_rows }) |R| {
        const parts = try makeParts(gpa, 5, R, H, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, S, HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, S }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, S }));
        const meta = try sc.ints(&.{ 3001, @intCast(R), 512, 128, 144, 0 }, &.{6});
        var b: Bench = .{ .sc = &sc, .kern = kern, .merge = merge, .counter = counter, .old = true, .copies = copies, .common = .{ pacc, pm, pl, sinka, meta, per }, .seed = seed };
        const old_us = try decode.chainUs(&b, copies.len);
        const old_eval = try evalUs(&b, copies.len);
        b.old = false;
        decode.report("wo_a", R, try decode.chainUs(&b, copies.len), bytes, old_us);
        std.debug.print("[dec-ubench] wo_a R={d}: eval-only {d:.1} us, replaced chain {d:.1} us\n", .{ R, try evalUs(&b, copies.len), old_eval });
    }
}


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

test "woa-fast: bit-identical to dec_wo_a (NAX=0) at R=1..6 across all fast modes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const kfast = try buildFast();
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const counter = try sc.keep(newCounter());
    const G = 2;
    const H = G * HPG;
    const KW = HPG * HD / 4;
    const S = 4;
    const copies = try randomCopies(gpa, 1, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var prng = std.Random.DefaultPrng.init(42);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));

    for ([_]usize{ 1, 2, 3, 4, 5, decode.max_rows }) |R| {
        const parts = try makeParts(gpa, 100 + R, R, H, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, S, HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, S }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, S }));
        const meta = try sc.ints(&.{ 3001, @intCast(R), 512, 128, 144, 0 }, &.{6});
        const ins: [8]A = .{ pacc, pm, pl, sinka, meta, per, copies[0].w, copies[0].s };
        const p_ref = plan(ci(R), H, S, HD, G, OL, RD, false) orelse return error.Declined;
        const ref = (try launchWithPlan(&sc, kern, p_ref, act, ins, counter, null)) orelse return error.Declined;
        try mlx.check(mlx.mlx_array_eval(ref));
        const ref_bytes = try rawBytes(gpa, ref);
        defer gpa.free(ref_bytes);

        for ([_]FastMode{ .s8r8, .s4r16, .s4r8 }) |fm| {
            const got = (try launchFast(&sc, kfast, RD, act, ins, counter, null, fm)) orelse return error.Declined;
            try mlx.check(mlx.mlx_array_eval(got));
            const got_bytes = try rawBytes(gpa, got);
            defer gpa.free(got_bytes);
            try testing.expectEqualSlices(u8, ref_bytes, got_bytes);
        }
    }
}

test "woa-fast: ubench stock NAX=0 vs fast modes vs NAX=1" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const G = 8;
    const H = 64;
    const KW = 1024;
    const S = 4;
    const bytes: f64 = @floatFromInt(G * OL * KW * 4 + G * OL * KW / 8);
    const copies = try randomCopies(gpa, 64, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const kstock = try dsv41.buildKernel("dsv41_dec_wo_a_dep", &(INS ++ [_][*:0]const u8{"dep"}), &OUTS, SOURCE, HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kstock);
    const kfast = try dsv41.buildKernel("dsv41_dec_wo_a_fast_dep", &(INS ++ [_][*:0]const u8{"dep"}), &OUTS, FAST_SOURCE, FAST_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    const counter = try sc.keep(newCounter());

    var prng = std.Random.DefaultPrng.init(9);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));
    const seed = try sc.keep(upload(&sink, &.{H}));

    const FastBench = struct {
        sc: *Scope,
        kern: mlx.mlx_fast_metal_kernel,
        p: Plan,
        counter: A,
        copies: []const Copy,
        common: [6]A,
        seed: A,
        prev: A = undefined,
        pub fn step(self: *@This(), i: usize) !A {
            const c = self.copies[i % self.copies.len];
            const dep = if (i == 0) self.seed else self.prev;
            self.prev = (try launchWithPlan(self.sc, self.kern, self.p, act, .{ self.common[0], self.common[1], self.common[2], self.common[3], self.common[4], self.common[5], c.w, c.s }, self.counter, dep)) orelse return error.Declined;
            return self.prev;
        }
    };

    for ([_]usize{ 1, 2, 3, 4, 5, decode.max_rows }) |R| {
        const parts = try makeParts(gpa, 5, R, H, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, S, HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, S }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, S }));
        const meta = try sc.ints(&.{ 3001, @intCast(R), 512, 128, 144, 0 }, &.{6});
        const common: [6]A = .{ pacc, pm, pl, sinka, meta, per };
        var b0: FastBench = .{ .sc = &sc, .kern = kstock, .p = plan(ci(R), H, S, HD, G, OL, RD, false).?, .counter = counter, .copies = copies, .common = common, .seed = seed };
        const stock_us = try evalUs(&b0, copies.len);
        var b1: FastBench = .{ .sc = &sc, .kern = kfast, .p = planFast(ci(R), H, S, HD, G, OL, RD, .s8r8).?, .counter = counter, .copies = copies, .common = common, .seed = seed };
        const f1_us = try evalUs(&b1, copies.len);
        var b2: FastBench = .{ .sc = &sc, .kern = kfast, .p = planFast(ci(R), H, S, HD, G, OL, RD, .s4r16).?, .counter = counter, .copies = copies, .common = common, .seed = seed };
        const f2_us = try evalUs(&b2, copies.len);
        var b3: FastBench = .{ .sc = &sc, .kern = kfast, .p = planFast(ci(R), H, S, HD, G, OL, RD, .s4r8).?, .counter = counter, .copies = copies, .common = common, .seed = seed };
        const f3_us = try evalUs(&b3, copies.len);
        var nax_us: f64 = 0;
        if (R >= nax_rows and device.naxAvailable()) {
            var bn: FastBench = .{ .sc = &sc, .kern = kstock, .p = plan(ci(R), H, S, HD, G, OL, RD, true).?, .counter = counter, .copies = copies, .common = common, .seed = seed };
            nax_us = try evalUs(&bn, copies.len);
        }
        std.debug.print("[woa-fast-ubench] R={d} (40L ms): stock_vec={d:.2}ms ({d:.1}us/L) s8r8={d:.2}ms s4r16={d:.2}ms s4r8={d:.2}ms nax={d:.2}ms (BW floor {d:.2}ms)\n", .{
            R, stock_us * 40 / 1e3, stock_us, f1_us * 40 / 1e3, f2_us * 40 / 1e3, f3_us * 40 / 1e3, nax_us * 40 / 1e3, bytes / decode.stream_bytes_per_us * 40 / 1e3,
        });
    }
}

test "dsv41 dec-attn-out-fast: wo_a 2-stage is bit-identical to dec_wo_a (NAX=0) and dec_wo_a_fast across R=1..8, S=1,4,8, bf16/f32, empty splits, nonfinite, and all proj geometries" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const kstock = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kstock);
    const kfast = try buildFast();
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    const kmerge = try buildMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(kmerge);
    const kproj = try buildProj();
    defer _ = mlx.mlx_fast_metal_kernel_free(kproj);
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const counter = try sc.keep(newCounter());
    const G = 2;
    const H = G * HPG;
    const KW = HPG * HD / 4;
    const copies = try randomCopies(gpa, 1, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var prng = std.Random.DefaultPrng.init(314159);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));

    const geoms = [_]ProjGeom{
        .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 4 },
        .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 1, .mb = 4 },
        .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 8 },
        .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 1, .mb = 8 },
        .{ .nsg = 4, .nr = 8, .c = 4, .use_tg = 1, .mb = 4 },
        .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 0, .mb = 4 },
    };

    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |R| {
        for ([_]usize{ 1, 4, 8 }) |S| {
            const parts = try makeParts(gpa, 700 + R * 17 + S, R, H, S, HD);
            defer gpa.free(parts.pacc);
            defer gpa.free(parts.pm);
            defer gpa.free(parts.pl);
            // Plant nonfinite values on R=4, S=4 to confirm identical NaN/Inf propagation.
            if (R == 4 and S == 4) {
                parts.pacc[0] = std.math.nan(f32);
                parts.pacc[(1 * H + 1) * S * HD + 170] = std.math.inf(f32);
                parts.pacc[(2 * H + 9) * S * HD + 300] = -std.math.inf(f32);
            }
            const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, ci(S), HD }));
            const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, ci(S) }));
            const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, ci(S) }));
            const meta = try sc.ints(&.{ 3001 + @as(i32, @intCast(S * 7)), @intCast(R), 512, 128, 144, 0 }, &.{6});
            const ins: [8]A = .{ pacc, pm, pl, sinka, meta, per, copies[0].w, copies[0].s };

            for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |odt| {
                if (odt == .float32 and S != 8) continue;
                const p_ref = plan(ci(R), H, ci(S), HD, G, OL, RD, false) orelse return error.Declined;
                const ref_stock = (try launchWithPlan(&sc, kstock, p_ref, odt, ins, counter, null)) orelse return error.Declined;
                const ref_fast = (try launchFast(&sc, kfast, RD, odt, ins, counter, null, .s8r8)) orelse return error.Declined;
                const b_stock = try rawBytes(gpa, ref_stock);
                defer gpa.free(b_stock);
                const b_fast = try rawBytes(gpa, ref_fast);
                defer gpa.free(b_fast);
                try testing.expectEqualSlices(u8, b_stock, b_fast);

                for (geoms) |gm| {
                    const got = (try launchMergeProjWith(&sc, kmerge, kproj, RD, odt, ins, gm, null)) orelse return error.Declined;
                    const b_got = try rawBytes(gpa, got);
                    defer gpa.free(b_got);
                    try testing.expectEqualSlices(u8, b_stock, b_got);
                }
            }
        }
    }
    // Verify launchMergeProj R <= 4 gate (R=5..8 decline to s8r8) and 1-row independence across R=1..4 & R=8.
    const R8: usize = 8;
    const S8: usize = 8;
    const parts8 = try makeParts(gpa, 9001, R8, H, S8, HD);
    defer gpa.free(parts8.pacc);
    defer gpa.free(parts8.pm);
    defer gpa.free(parts8.pl);
    const pacc8 = try sc.keep(upload(parts8.pacc, &.{ ci(R8), H, ci(S8), HD }));
    const pm8 = try sc.keep(upload(parts8.pm, &.{ ci(R8), H, ci(S8) }));
    const pl8 = try sc.keep(upload(parts8.pl, &.{ ci(R8), H, ci(S8) }));
    const meta8 = try sc.ints(&.{ 4096, ci(R8), 512, 128, 144, 0 }, &.{6});
    try testing.expect((try launchMergeProj(&sc, RD, act, .{ pacc8, pm8, pl8, sinka, meta8, per, copies[0].w, copies[0].s }, null)) == null);
    for ([_]usize{ 5, 6, 7 }) |r_hi| {
        const mh = try sc.ints(&.{ 4096, ci(r_hi), 512, 128, 144, 0 }, &.{6});
        try testing.expect((try launchMergeProj(&sc, RD, act, .{
            try sc.slice(pacc8, 0, 0, r_hi),
            try sc.slice(pm8, 0, 0, r_hi),
            try sc.slice(pl8, 0, 0, r_hi),
            sinka,
            mh,
            per,
            copies[0].w,
            copies[0].s,
        }, null)) == null);
    }
    const meta4 = try sc.ints(&.{ 4096, 4, 512, 128, 144, 0 }, &.{6});
    const got4 = (try launchMergeProj(&sc, RD, act, .{
        try sc.slice(pacc8, 0, 0, 4),
        try sc.slice(pm8, 0, 0, 4),
        try sc.slice(pl8, 0, 0, 4),
        sinka,
        meta4,
        per,
        copies[0].w,
        copies[0].s,
    }, null)) orelse return error.Declined;
    const b4 = try rawBytes(gpa, got4);
    defer gpa.free(b4);
    const got8 = (try launchMergeProjWith(&sc, kmerge, kproj, RD, act, .{ pacc8, pm8, pl8, sinka, meta8, per, copies[0].w, copies[0].s }, defaultProjGeom(ci(R8)), null)) orelse return error.Declined;
    const b8 = try rawBytes(gpa, got8);
    defer gpa.free(b8);
    const row_bytes = G * OL * 2;
    for (0..R8) |r| {
        const mr = try sc.ints(&.{ @intCast(4096 + r), 1, 512, 128, 144, 0 }, &.{6});
        const got1 = (try launchMergeProj(&sc, RD, act, .{
            try sc.slice(pacc8, 0, r, r + 1),
            try sc.slice(pm8, 0, r, r + 1),
            try sc.slice(pl8, 0, r, r + 1),
            sinka,
            mr,
            per,
            copies[0].w,
            copies[0].s,
        }, null)) orelse return error.Declined;
        const b1 = try rawBytes(gpa, got1);
        defer gpa.free(b1);
        try testing.expectEqualSlices(u8, b1, b8[r * row_bytes ..][0..row_bytes]);
        if (r < 4) try testing.expectEqualSlices(u8, b1, b4[r * row_bytes ..][0..row_bytes]);
    }
}

test "dsv41 dec-attn-out-fast: wo_a release-shape paired microbench and geometry sweep (DSV41_BENCH_ATTN_OUT=1)" {
    const env = @import("../../../env.zig");
    if (std.c.getenv("DSV41_BENCH_ATTN_OUT") == null or !mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    _ = env;
    const gpa = testing.allocator;
    const G = 8;
    const H = 64;
    const KW = 1024;
    const S = 8;
    const bytes: f64 = @floatFromInt(G * OL * KW * 4 + G * OL * KW / 8); // 34.603 MB/layer
    const copies = try randomCopies(gpa, 16, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const kfast = try dsv41.buildKernel("dsv41_dec_wo_a_fast_dep_ao", &(INS ++ [_][*:0]const u8{"dep"}), &OUTS, FAST_SOURCE, FAST_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    const kmerge = try dsv41.buildKernel("dsv41_dec_wo_a_merge_dep_ao", &(MERGE_INS ++ [_][*:0]const u8{"dep"}), &MERGE_OUTS, MERGE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kmerge);
    const kproj = try buildProj();
    defer _ = mlx.mlx_fast_metal_kernel_free(kproj);
    const counter = try sc.keep(newCounter());

    var prng = std.Random.DefaultPrng.init(271828);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));
    const seed = try sc.keep(upload(&sink, &.{H}));

    const Geoms = [_]struct { label: []const u8, g: ProjGeom }{
        .{ .label = "tg4x4m4", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 4 } },
        .{ .label = "tg4x4m2", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 2 } },
        .{ .label = "tg8x4m2", .g = .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 1, .mb = 2 } },
        .{ .label = "nt4x4m4", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 0, .mb = 4 } },
        .{ .label = "nt8x4m4", .g = .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 0, .mb = 4 } },
        .{ .label = "nt4x4m2", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 0, .mb = 2 } },
    };

    const Arm = struct {
        sc: *Scope,
        kfast: mlx.mlx_fast_metal_kernel,
        kmerge: mlx.mlx_fast_metal_kernel,
        kproj: mlx.mlx_fast_metal_kernel,
        p_fast: Plan,
        counter: A,
        copies: []const Copy,
        common: [6]A,
        seed: A,
        geom: ?ProjGeom,
        prev: A = undefined,
        pub fn step(self: *@This(), i: usize) !A {
            const c = self.copies[i % self.copies.len];
            const dep = if (i == 0) self.seed else self.prev;
            const ins: [8]A = .{ self.common[0], self.common[1], self.common[2], self.common[3], self.common[4], self.common[5], c.w, c.s };
            self.prev = if (self.geom) |gm|
                (try launchMergeProjWith(self.sc, self.kmerge, self.kproj, RD, act, ins, gm, dep)) orelse return error.Declined
            else
                (try launchWithPlan(self.sc, self.kfast, self.p_fast, act, ins, self.counter, dep)) orelse return error.Declined;
            return self.prev;
        }
    };

    std.debug.print("\n[bench-woa] release shape G=8 H=64 OL=1024 D=512 S=8 (34.60 MB/L, 16 copies = 554 MB DRAM)\n", .{});
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    for (1..9) |R| {
        const parts = try makeParts(gpa, 500 + R, R, H, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, ci(S), HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, ci(S) }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, ci(S) }));
        const meta = try sc.ints(&.{ 3001, ci(R), 512, 128, 144, 0 }, &.{6});
        const common: [6]A = .{ pacc, pm, pl, sinka, meta, per };
        const p_fast = planFast(ci(R), H, ci(S), HD, G, OL, RD, .s8r8).?;

        // Bit-identity check at full release shape before timing.
        const ins0: [8]A = .{ pacc, pm, pl, sinka, meta, per, copies[0].w, copies[0].s };
        const ref_out = (try launchWithPlan(&sc, kfast, p_fast, act, ins0, counter, seed)) orelse return error.Declined;
        const ref_b = try rawBytes(gpa, ref_out);
        defer gpa.free(ref_b);
        const def_out = (try launchMergeProjWith(&sc, kmerge, kproj, RD, act, ins0, defaultProjGeom(ci(R)), seed)) orelse return error.Declined;
        const def_b = try rawBytes(gpa, def_out);
        defer gpa.free(def_b);
        try testing.expectEqualSlices(u8, ref_b, def_b);

        // Paired interleaved A/B/B/A for baseline vs defaultProjGeom, plus sweep of all geometries.
        const n_steps: usize = 32;
        const n_trials: usize = 7;
        var base_t: [n_trials]f64 = undefined;
        var def_t: [n_trials]f64 = undefined;
        var a_base: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = null };
        var a_def: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = defaultProjGeom(ci(R)) };
        // Warmup both
        for (0..2) |_| {
            var l0: A = .{ .ctx = null };
            for (0..n_steps) |i| l0 = try a_base.step(i);
            try mlx.check(mlx.mlx_array_eval(l0));
            var l1: A = .{ .ctx = null };
            for (0..n_steps) |i| l1 = try a_def.step(i);
            try mlx.check(mlx.mlx_array_eval(l1));
        }
        var peak_base: usize = 0;
        var peak_def: usize = 0;
        for (0..n_trials) |tr| {
            const first_def = (tr % 2) == 1;
            inline for (.{ 0, 1 }) |half| {
                const run_def = (half == 0) == first_def;
                var sc_tr = Scope.init(gpa, mlx.gpuStream());
                defer sc_tr.deinit();
                var arm_tr: Arm = .{ .sc = &sc_tr, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = if (run_def) defaultProjGeom(ci(R)) else null };
                if (tr == 0) _ = mlx.mlx_reset_peak_memory();
                var last: A = .{ .ctx = null };
                for (0..n_steps) |i| last = try arm_tr.step(i);
                const t0 = iou.nowUsMonotonic(io);
                try mlx.check(mlx.mlx_array_eval(last));
                const us = @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / @as(f64, @floatFromInt(n_steps));
                if (run_def) {
                    def_t[tr] = us;
                    if (tr == 0) _ = mlx.mlx_get_peak_memory(&peak_def);
                } else {
                    base_t[tr] = us;
                    if (tr == 0) _ = mlx.mlx_get_peak_memory(&peak_base);
                }
            }
        }
        std.mem.sort(f64, &base_t, {}, std.sort.asc(f64));
        std.mem.sort(f64, &def_t, {}, std.sort.asc(f64));
        const b_us = base_t[n_trials / 2];
        const d_us = def_t[n_trials / 2];

        var sweep_us: [Geoms.len]f64 = undefined;
        for (Geoms, 0..) |gm, gi| {
            var ag: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = gm.g };
            sweep_us[gi] = try evalUs(&ag, n_steps);
        }
        const dp_mib = (@as(f64, @floatFromInt(peak_def)) - @as(f64, @floatFromInt(peak_base))) / (1024.0 * 1024.0);
        std.debug.print("[bench-woa] R={d}: base(s8r8)={d:.1}us ({d:.0}GB/s) def={d:.1}us ({d:.0}GB/s, {d:.2}x, 40L {d:.2}ms, dPeak={d:.1}MiB) | tg4x4m4={d:.1} tg4x4m2={d:.1} tg8x4m2={d:.1} nt4x4m4={d:.1} nt8x4m4={d:.1} nt4x4m2={d:.1} (diffs=0)\n", .{
            R,
            b_us,
            bytes / b_us / 1e3,
            d_us,
            bytes / d_us / 1e3,
            b_us / d_us,
            (d_us - b_us) * 40.0 / 1e3,
            dp_mib,
            sweep_us[0],
            sweep_us[1],
            sweep_us[2],
            sweep_us[3],
            sweep_us[4],
            sweep_us[5],
        });
    }
}

test "dsv41 dec-proj-fast: wo_a woa58 C=1/2 single-pass is bit-identical to dec_wo_a (NAX=0) and s8r8 across R=1..8, S=1,4,8, bf16/f32, nonfinite, and 1-row independence" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const kstock = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kstock);
    const kfast = try buildFast();
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    const kmerge = try buildMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(kmerge);
    const kproj = try buildProj();
    defer _ = mlx.mlx_fast_metal_kernel_free(kproj);
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const counter = try sc.keep(newCounter());
    const G = 2;
    const H = G * HPG;
    const KW = HPG * HD / 4;
    const copies = try randomCopies(gpa, 1, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var prng = std.Random.DefaultPrng.init(2718281);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));

    const geoms = [_]ProjGeom{
        .{ .nsg = 8, .nr = 2, .c = 2, .use_tg = 0, .mb = 8 },
        .{ .nsg = 4, .nr = 2, .c = 2, .use_tg = 0, .mb = 8 },
        .{ .nsg = 8, .nr = 4, .c = 2, .use_tg = 0, .mb = 8 },
        .{ .nsg = 4, .nr = 4, .c = 2, .use_tg = 0, .mb = 8 },
        .{ .nsg = 8, .nr = 2, .c = 2, .use_tg = 1, .mb = 8 },
        .{ .nsg = 8, .nr = 1, .c = 1, .use_tg = 0, .mb = 8 },
    };

    for ([_]usize{ 1, 4, 5, 6, 7, 8 }) |R| {
        for ([_]usize{ 1, 4, 8 }) |S| {
            const parts = try makeParts(gpa, 910 + R * 23 + S, R, H, S, HD);
            defer gpa.free(parts.pacc);
            defer gpa.free(parts.pm);
            defer gpa.free(parts.pl);
            if (R == 7 and S == 4) {
                parts.pacc[0] = std.math.nan(f32);
                parts.pacc[(2 * H + 3) * S * HD + 170] = std.math.inf(f32);
                parts.pacc[(5 * H + 9) * S * HD + 300] = -std.math.inf(f32);
            }
            const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, ci(S), HD }));
            const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, ci(S) }));
            const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, ci(S) }));
            const meta = try sc.ints(&.{ 3001 + @as(i32, @intCast(S * 11)), @intCast(R), 512, 128, 144, 0 }, &.{6});
            const ins: [8]A = .{ pacc, pm, pl, sinka, meta, per, copies[0].w, copies[0].s };

            for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |odt| {
                if (odt == .float32 and S != 8) continue;
                const p_ref = plan(ci(R), H, ci(S), HD, G, OL, RD, false) orelse return error.Declined;
                const ref_stock = (try launchWithPlan(&sc, kstock, p_ref, odt, ins, counter, null)) orelse return error.Declined;
                const b_stock = try rawBytes(gpa, ref_stock);
                defer gpa.free(b_stock);

                for (geoms) |gm| {
                    const got = (try launchMergeProjWith(&sc, kmerge, kproj, RD, odt, ins, gm, null)) orelse return error.Declined;
                    const b_got = try rawBytes(gpa, got);
                    defer gpa.free(b_got);
                    try testing.expectEqualSlices(u8, b_stock, b_got);
                }
                if (R >= 5) {
                    const got58 = (try launchMergeProj58(&sc, RD, odt, ins, null)) orelse return error.Declined;
                    const b_58 = try rawBytes(gpa, got58);
                    defer gpa.free(b_58);
                    try testing.expectEqualSlices(u8, b_stock, b_58);
                } else {
                    try testing.expect((try launchMergeProj58(&sc, RD, odt, ins, null)) == null);
                }
            }
        }
    }
    // 1-row independence at R=8 using launchMergeProj58 vs R=1 launchMergeProj.
    const R8: usize = 8;
    const S8: usize = 8;
    const parts8 = try makeParts(gpa, 9201, R8, H, S8, HD);
    defer gpa.free(parts8.pacc);
    defer gpa.free(parts8.pm);
    defer gpa.free(parts8.pl);
    const pacc8 = try sc.keep(upload(parts8.pacc, &.{ ci(R8), H, ci(S8), HD }));
    const pm8 = try sc.keep(upload(parts8.pm, &.{ ci(R8), H, ci(S8) }));
    const pl8 = try sc.keep(upload(parts8.pl, &.{ ci(R8), H, ci(S8) }));
    const meta8 = try sc.ints(&.{ 4096, ci(R8), 512, 128, 144, 0 }, &.{6});
    const got8 = (try launchMergeProj58(&sc, RD, act, .{ pacc8, pm8, pl8, sinka, meta8, per, copies[0].w, copies[0].s }, null)) orelse return error.Declined;
    const b8 = try rawBytes(gpa, got8);
    defer gpa.free(b8);
    const row_bytes = G * OL * 2;
    for (0..R8) |r| {
        const mr = try sc.ints(&.{ @intCast(4096 + r), 1, 512, 128, 144, 0 }, &.{6});
        const got1 = (try launchMergeProj(&sc, RD, act, .{
            try sc.slice(pacc8, 0, r, r + 1),
            try sc.slice(pm8, 0, r, r + 1),
            try sc.slice(pl8, 0, r, r + 1),
            sinka,
            mr,
            per,
            copies[0].w,
            copies[0].s,
        }, null)) orelse return error.Declined;
        const b1 = try rawBytes(gpa, got1);
        defer gpa.free(b1);
        try testing.expectEqualSlices(u8, b1, b8[r * row_bytes ..][0..row_bytes]);
    }
}

test "dsv41 dec-proj-fast: wo_a woa58 release-shape paired microbench and C=1/2 sweep (DSV41_BENCH_DEC_PROJ=1)" {
    if (std.c.getenv("DSV41_BENCH_DEC_PROJ") == null or !mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const G = 8;
    const H = 64;
    const KW = 1024;
    const S = 8;
    const bytes: f64 = @floatFromInt(G * OL * KW * 4 + G * OL * KW / 8); // 34.603 MB/layer
    const copies = try randomCopies(gpa, 16, G, KW);
    defer {
        for (copies) |c| {
            _ = mlx.mlx_array_free(c.w);
            _ = mlx.mlx_array_free(c.s);
        }
        gpa.free(copies);
    }
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const kfast = try dsv41.buildKernel("dsv41_dec_wo_a_fast_dep_pf", &(INS ++ [_][*:0]const u8{"dep"}), &OUTS, FAST_SOURCE, FAST_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kfast);
    const kmerge = try dsv41.buildKernel("dsv41_dec_wo_a_merge_dep_pf", &(MERGE_INS ++ [_][*:0]const u8{"dep"}), &MERGE_OUTS, MERGE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kmerge);
    const kproj = try buildProj();
    defer _ = mlx.mlx_fast_metal_kernel_free(kproj);
    const counter = try sc.keep(newCounter());

    var prng = std.Random.DefaultPrng.init(314159);
    var sink: [H]f32 = undefined;
    for (&sink) |*v| v.* = prng.random().floatNorm(f32);
    var periods: [RD / 2]f32 = undefined;
    for (&periods, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const sinka = try sc.keep(upload(&sink, &.{ 1, H, 1 }));
    const per = try sc.keep(upload(&periods, &.{RD / 2}));
    const seed = try sc.keep(upload(&sink, &.{H}));

    const Geoms = [_]struct { label: []const u8, g: ProjGeom }{
        .{ .label = "c2_tg8x2", .g = .{ .nsg = 8, .nr = 2, .c = 2, .use_tg = 1, .mb = 8 } },
        .{ .label = "c2_tg8x4", .g = .{ .nsg = 8, .nr = 4, .c = 2, .use_tg = 1, .mb = 8 } },
        .{ .label = "c2_tg4x4", .g = .{ .nsg = 4, .nr = 4, .c = 2, .use_tg = 1, .mb = 8 } },
        .{ .label = "c4_tg4x4m8", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 8 } },
        .{ .label = "c4_tg8x4m8", .g = .{ .nsg = 8, .nr = 4, .c = 4, .use_tg = 1, .mb = 8 } },
        .{ .label = "c4_tg4x8m8", .g = .{ .nsg = 4, .nr = 8, .c = 4, .use_tg = 1, .mb = 8 } },
        .{ .label = "c4_tg4x4m4", .g = .{ .nsg = 4, .nr = 4, .c = 4, .use_tg = 1, .mb = 4 } },
    };

    const Arm = struct {
        sc: *Scope,
        kfast: mlx.mlx_fast_metal_kernel,
        kmerge: mlx.mlx_fast_metal_kernel,
        kproj: mlx.mlx_fast_metal_kernel,
        p_fast: Plan,
        counter: A,
        copies: []const Copy,
        common: [6]A,
        seed: A,
        geom: ?ProjGeom,
        prev: A = undefined,
        pub fn step(self: *@This(), i: usize) !A {
            const c = self.copies[i % self.copies.len];
            const dep = if (i == 0) self.seed else self.prev;
            const ins: [8]A = .{ self.common[0], self.common[1], self.common[2], self.common[3], self.common[4], self.common[5], c.w, c.s };
            self.prev = if (self.geom) |gm|
                (try launchMergeProjWith(self.sc, self.kmerge, self.kproj, RD, act, ins, gm, dep)) orelse return error.Declined
            else
                (try launchWithPlan(self.sc, self.kfast, self.p_fast, act, ins, self.counter, dep)) orelse return error.Declined;
            return self.prev;
        }
    };

    std.debug.print("\n[bench-woa58] release shape G=8 H=64 OL=1024 D=512 S=8 (34.60 MB/L, 16 copies = 554 MB DRAM)\n", .{});
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    for (5..9) |R| {
        const parts = try makeParts(gpa, 600 + R, R, H, S, HD);
        defer gpa.free(parts.pacc);
        defer gpa.free(parts.pm);
        defer gpa.free(parts.pl);
        const pacc = try sc.keep(upload(parts.pacc, &.{ ci(R), H, ci(S), HD }));
        const pm = try sc.keep(upload(parts.pm, &.{ ci(R), H, ci(S) }));
        const pl = try sc.keep(upload(parts.pl, &.{ ci(R), H, ci(S) }));
        const meta = try sc.ints(&.{ 3001, ci(R), 512, 128, 144, 0 }, &.{6});
        const common: [6]A = .{ pacc, pm, pl, sinka, meta, per };
        const p_fast = planFast(ci(R), H, ci(S), HD, G, OL, RD, .s8r8).?;

        const ins0: [8]A = .{ pacc, pm, pl, sinka, meta, per, copies[0].w, copies[0].s };
        const ref_out = (try launchWithPlan(&sc, kfast, p_fast, act, ins0, counter, seed)) orelse return error.Declined;
        const ref_b = try rawBytes(gpa, ref_out);
        defer gpa.free(ref_b);
        const def_out = (try launchMergeProjWith(&sc, kmerge, kproj, RD, act, ins0, defaultProjGeom58(ci(R)), seed)) orelse return error.Declined;
        const def_b = try rawBytes(gpa, def_out);
        defer gpa.free(def_b);
        try testing.expectEqualSlices(u8, ref_b, def_b);

        const n_steps: usize = 32;
        const n_trials: usize = 7;
        var base_t: [n_trials]f64 = undefined;
        var def_t: [n_trials]f64 = undefined;
        var a_base: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = null };
        var a_def: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = defaultProjGeom58(ci(R)) };
        for (0..2) |_| {
            var l0: A = .{ .ctx = null };
            for (0..n_steps) |i| l0 = try a_base.step(i);
            try mlx.check(mlx.mlx_array_eval(l0));
            var l1: A = .{ .ctx = null };
            for (0..n_steps) |i| l1 = try a_def.step(i);
            try mlx.check(mlx.mlx_array_eval(l1));
        }
        var peak_base: usize = 0;
        var peak_def: usize = 0;
        for (0..n_trials) |tr| {
            const first_def = (tr % 2) == 1;
            inline for (.{ 0, 1 }) |half| {
                const run_def = (half == 0) == first_def;
                var sc_tr = Scope.init(gpa, mlx.gpuStream());
                defer sc_tr.deinit();
                var arm_tr: Arm = .{ .sc = &sc_tr, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = if (run_def) defaultProjGeom58(ci(R)) else null };
                if (tr == 0) _ = mlx.mlx_reset_peak_memory();
                var last: A = .{ .ctx = null };
                for (0..n_steps) |i| last = try arm_tr.step(i);
                const t0 = iou.nowUsMonotonic(io);
                try mlx.check(mlx.mlx_array_eval(last));
                const us = @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / @as(f64, @floatFromInt(n_steps));
                if (run_def) {
                    def_t[tr] = us;
                    if (tr == 0) _ = mlx.mlx_get_peak_memory(&peak_def);
                } else {
                    base_t[tr] = us;
                    if (tr == 0) _ = mlx.mlx_get_peak_memory(&peak_base);
                }
            }
        }
        std.mem.sort(f64, &base_t, {}, std.sort.asc(f64));
        std.mem.sort(f64, &def_t, {}, std.sort.asc(f64));
        const b_us = base_t[n_trials / 2];
        const d_us = def_t[n_trials / 2];

        var sweep_us: [Geoms.len]f64 = undefined;
        for (Geoms, 0..) |gm, gi| {
            var ag: Arm = .{ .sc = &sc, .kfast = kfast, .kmerge = kmerge, .kproj = kproj, .p_fast = p_fast, .counter = counter, .copies = copies, .common = common, .seed = seed, .geom = gm.g };
            sweep_us[gi] = try evalUs(&ag, n_steps);
        }
        const dp_mib = (@as(f64, @floatFromInt(peak_def)) - @as(f64, @floatFromInt(peak_base))) / (1024.0 * 1024.0);
        std.debug.print("[bench-woa58] R={d}: s8r8={d:.1}us ({d:.0}GB/s) def={d:.1}us ({d:.0}GB/s, {d:.2}x, 40L {d:.2}ms, dPeak={d:.1}MiB) | c2_tg8x2={d:.1} c2_tg8x4={d:.1} c2_tg4x4={d:.1} c4_tg4x4m8={d:.1} c4_tg8x4m8={d:.1} c4_tg4x8m8={d:.1} c4_tg4x4m4={d:.1} (diffs=0)\n", .{
            R,
            b_us,
            bytes / b_us / 1e3,
            d_us,
            bytes / d_us / 1e3,
            b_us / d_us,
            (d_us - b_us) * 40.0 / 1e3,
            dp_mib,
            sweep_us[0],
            sweep_us[1],
            sweep_us[2],
            sweep_us[3],
            sweep_us[4],
            sweep_us[5],
            sweep_us[6],
        });
    }
}
