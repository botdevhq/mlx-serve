//! DeepSeek-V4.1 decode, the FFN's entry in two launches. Launch 1: wo_b over the attention output, then each output
//! column's hc expand and collapse. Launch 2: the FFN's 24 hc mixes with their Sinkhorn split, the rms-normed collapse
//! and the router with its top K. Rows 1..6, every weight read once whatever the rows.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mxfp8_qmv = @import("../../../sdk/blocks/qmm/mxfp8_qmv.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const dsv41 = @import("../deepseek_v41.zig");
const contract = @import("../contract.zig");
const proj = @import("attn_proj.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const act: mlx.mlx_dtype = .bfloat16;
const hc: usize = 4;
const mixes = (2 + hc) * hc;

const A_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_in.metal");
const B_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_in_post.metal");
/// `--fusion ffnpost3`: launch 2 as a stage (h2 once a row group), a main launch (mixes and scores) and a one-threadgroup
/// tail (the slices' reduction, the Sinkhorn split, the top K): launch 2's code in launch 2's order, without its
/// threadgroup copy of h2 in every router threadgroup and without the device fence and counter of its last-threadgroup tail.
const S_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_stage.metal");
const M_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_main.metal");
const T_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_tail.metal");
/// `--fusion routers6`: launch 2 with its router threadgroups making h2 as they read it (no threadgroup copy), one row
/// group for every row count.
const R6_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_r6.metal");
const R6_HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_r6_header.metal");
/// `--fusion ffnr1`: launch 2 with a shorter critical path at 1-2 rows (hv and the norm weight loaded once, the tails'
/// constants before the fence, the top K on every simdgroup), the same bits.
const R1_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_post_r1.metal");
const S_INS = [_][*:0]const u8{ "hv", "w", "eps" };
const M_INS = [_][*:0]const u8{ "x1", "fn", "h2", "gate_w" };
const M_OUTS = [_][*:0]const u8{ "parts", "logits" };
const T_INS = [_][*:0]const u8{ "parts", "logits", "scale", "base", "bias", "scal", "eps" };
const T_OUTS = [_][*:0]const u8{ "pre", "post", "comb", "idx", "wts" };
const HEADER = mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_ffn_in_header.metal");

const A_INS = [_][*:0]const u8{ "oa", "w_q", "scales", "x", "spre", "spost", "scomb" };
/// `ctr`, `parts` and `scores` are launch 2's scratch: launch 1 zeroes the counters and writes neither of the others.
const A_OUTS = [_][*:0]const u8{ "x1", "hv", "ctr", "parts", "logits" };
const B_INS = [_][*:0]const u8{ "x1", "hv", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "ctr", "parts", "logits" };
const B_OUTS = [_][*:0]const u8{ "h2", "pre", "post", "comb", "idx", "wts" };

pub const Kernels = struct {
    a: mlx.mlx_fast_metal_kernel,
    b: mlx.mlx_fast_metal_kernel,
    /// `--fusion ffnpost3`'s three.
    s: mlx.mlx_fast_metal_kernel,
    m: mlx.mlx_fast_metal_kernel,
    t: mlx.mlx_fast_metal_kernel,
    /// `--fusion routers6`'s launch 2.
    r6: mlx.mlx_fast_metal_kernel,
    /// `--fusion ffnr1`'s launch 2.
    r1: mlx.mlx_fast_metal_kernel,
    router_fast: mlx.mlx_fast_metal_kernel,
};

/// Every launch's kernel, built once (a pipeline compiles at its first dispatch).
pub fn build() !Kernels {
    const a = try dsv41.buildKernel("dsv41_dec_ffn_in", &A_INS, &A_OUTS, A_SOURCE, HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(a);
    const b = try dsv41.buildKernel("dsv41_dec_ffn_in_post", &B_INS, &B_OUTS, B_SOURCE, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(b);
    const s_ = try dsv41.buildKernel("dsv41_dec_ffn_post_stage", &S_INS, &.{"h2"}, S_SOURCE, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(s_);
    const m_ = try dsv41.buildKernel("dsv41_dec_ffn_post_main", &M_INS, &M_OUTS, M_SOURCE, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(m_);
    const t_ = try dsv41.buildKernel("dsv41_dec_ffn_post_tail", &T_INS, &T_OUTS, T_SOURCE, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(t_);
    const r6 = try dsv41.buildKernel("dsv41_dec_ffn_post_r6", &B_INS, &B_OUTS, R6_SOURCE, R6_HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(r6);
    const r1 = try dsv41.buildKernel("dsv41_dec_ffn_post_r1", &B_INS, &B_OUTS, R1_SOURCE, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(r1);
    const router_fast = try dsv41.buildKernel("dsv41_dec_ffn_in_post_router_fast", &B_INS, &B_OUTS, kernelSource("plugins/deepseek_v41/kernels/dec_router_fast.metal"), "");
    return .{ .a = a, .b = b, .s = s_, .m = m_, .t = t_, .r6 = r6, .r1 = r1, .router_fast = router_fast };
}

pub fn free(k: Kernels) void {
    for ([_]mlx.mlx_fast_metal_kernel{ k.a, k.b, k.s, k.m, k.t, k.r6, k.r1, k.router_fast }) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── launch geometry ──

/// Launch 1: simdgroups a threadgroup, K steps loaded ahead, and the output columns a simdgroup: two once the rows' x
/// reads outweigh the weights.
const a_nsg: usize = 8;
const a_unroll: usize = 2;
fn aCols(rows: usize) usize {
    return if (rows > 4) 2 else 1;
}
/// Launch 2: columns a mix slice, experts a router threadgroup (two simdgroups an expert), threads a threadgroup.
const slice_cols: usize = 128;
const experts_tg: usize = 4;
const b_threads: usize = 256;

/// What a call is for: `rows` stream rows through a `d`-wide layer with wo_b `[d, k]` and `e` routed experts.
pub const Dims = struct {
    rows: usize,
    d: usize = 5120,
    k: usize = 8192,
    e: usize = 384,
    top_k: usize = 6,
    iters: usize = 20,
    norm: bool = true,
};

pub const TArg = struct { name: [*:0]const u8, v: usize };

fn servesA(p: Dims) bool {
    return p.rows >= 1 and p.rows <= decode.exactBatchRowsCap() and p.d % (a_nsg * aCols(p.rows)) == 0 and p.d >= slice_cols and p.k % (512 * a_unroll) == 0;
}

/// Floats of threadgroup memory launch 2 uses: a router threadgroup's h2 rows, the slices' partials with the reduced
/// mixes, or the scores with their biased values.
fn bWords(p: Dims) usize {
    return @max(@max(rowsTg(p) * (p.d / 2 + 16), p.rows * (mixes + 1)), 2 * p.rows * p.e);
}

fn servesB(p: Dims) bool {
    if (p.rows < 1 or p.rows > decode.exactBatchRowsCap() or p.d % 512 != 0 or p.d > 6144) return false;
    if (p.top_k < 1 or p.top_k > 32 or p.e < p.top_k) return false;
    return useFastRouter(p) or 4 * bWords(p) + 16 <= 32 * 1024;
}

/// Whether the launches take `p` (rows 1..6, D a multiple of 512 up to 6144, K a multiple of 1024); otherwise the caller
/// keeps today's chain.
pub fn serves(p: Dims) bool {
    return servesA(p) and servesB(p);
}

fn slices(p: Dims) usize {
    return p.d / slice_cols;
}

fn routerGroups(p: Dims) usize {
    return (p.e + experts_tg - 1) / experts_tg;
}

/// Rows a router threadgroup takes: it reads its experts' gate rows once for all of them.
fn rowsTg(p: Dims) usize {
    return @min(p.rows, 3);
}

fn routerTgs(p: Dims) usize {
    return routerGroups(p) * ((p.rows + rowsTg(p) - 1) / rowsTg(p));
}

/// Floats of mix partials launch 2's threadgroups hand to its last one: a slice's 24 dots and its sum of squares.
fn partsLen(p: Dims) usize {
    return p.rows * slices(p) * (mixes + 1);
}

const ATile = struct { nsg: usize, cols: usize, stream: bool, slim: u8 = 0 };

/// Dispatch counter for tests (confirming register-slim wo_b engaged when enabled and stayed idle when off).
pub var attn_out_wob_calls: u64 = 0;

pub fn aTileSlim(p: Dims) ?ATile {
    if (p.rows < 1 or p.rows > decode.exactBatchRowsCap()) return null;
    // Exact outer-i register-slim path (STREAM=2):
    //   R=1..8: 8x2 (320 TGs = 4.0 TGs/core on 80-core M5 Ultra; beats m5w at R=1..4 and eliminates R=6..7 cliff).
    //   R=9..16: 8x1 (640 TGs = 8.0 TGs/core, caps live accumulators at R floats instead of 2*R).
    const tile: ATile = .{ .nsg = 8, .cols = if (p.rows > decode.max_rows) 1 else 2, .stream = false, .slim = 2 };
    return if (p.d % (tile.nsg * tile.cols) == 0) tile else null;
}

fn aTile(p: Dims, mode: proj.Mode) ATile {
    const stock: ATile = .{ .nsg = a_nsg, .cols = aCols(p.rows), .stream = false };
    const tile: ATile = switch (proj.forRows(mode, p.rows)) {
        .off => return stock,
        .g2 => .{ .nsg = 8, .cols = 1, .stream = true },
        .g4 => .{ .nsg = 4, .cols = 4, .stream = true },
        .g8 => .{ .nsg = 8, .cols = if (p.rows <= 3) 1 else 4, .stream = true },
        .m5_wide => .{ .nsg = 8, .cols = 4, .stream = true },
        .m5 => if (p.rows >= 2 and p.rows <= 5) .{ .nsg = 8, .cols = 1, .stream = true } else return stock,
    };
    return if (p.d % (tile.nsg * tile.cols) == 0) tile else stock;
}

fn gridB(p: Dims) usize {
    return (slices(p) + routerTgs(p)) * b_threads;
}

fn aTargs(p: Dims, tile: ATile) [8]TArg {
    const stream_mode: usize = if (tile.slim != 0) tile.slim else @intFromBool(tile.stream);
    return .{
        .{ .name = "R", .v = p.rows }, .{ .name = "NSG", .v = tile.nsg }, .{ .name = "NR", .v = tile.cols }, .{ .name = "U", .v = a_unroll },
        .{ .name = "K", .v = p.k }, .{ .name = "D", .v = p.d }, .{ .name = "HC", .v = hc }, .{ .name = "STREAM", .v = stream_mode },
    };
}

fn bTargs(p: Dims) [10]TArg {
    return groupArgs(p, routerGroups(p), rowsTg(p));
}

fn groupArgs(p: Dims, groups: usize, rows: usize) [10]TArg {
    return .{
        .{ .name = "R", .v = p.rows },                  .{ .name = "D", .v = p.d },         .{ .name = "E", .v = p.e },       .{ .name = "TOPK", .v = p.top_k },
        .{ .name = "HC", .v = hc },                     .{ .name = "ITERS", .v = p.iters }, .{ .name = "P", .v = slices(p) }, .{ .name = "G", .v = groups },
        .{ .name = "NORM", .v = @intFromBool(p.norm) }, .{ .name = "RG", .v = rows },
    };
}

pub const Weights = struct {
    /// wo_b: e4m3 words `[D, K/4]` u32 and e8m0 scales `[D, K/32]` u8.
    wo_w: A,
    wo_s: A,
    /// The FFN's hc mixes: f32 `[24, 4 D]`, `[24]`, `[24]`.
    fn_w: A,
    fn_scale: A,
    fn_base: A,
    norm_w: A,
    /// bf16 `[E, D]` and f32 `[1, E]`.
    gate_w: A,
    gate_bias: A,
};

pub const Out = struct { x1: A, h2: A, sf: dsv41.Split, idx: A, wts: A };
pub const AOut = struct { x1: A, hv: A, ctr: A, parts: A, logits: A };
pub const BOut = struct { h2: A, sf: dsv41.Split, idx: A, wts: A };

const OutSpec = struct { shape: []const c_int, dt: mlx.mlx_dtype };

fn run(comptime n: usize, sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, outs: [n]OutSpec, grid: usize, tg: usize, targs: []const TArg) ![n]A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", act));
    for (targs) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, ci(t.v)));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var res: [n]A = undefined;
    for (&res, 0..) |*r, i| {
        r.* = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(r, ov, i)) catch |e| {
            _ = mlx.mlx_array_free(r.*);
            return e;
        };
        sc.items.append(sc.a, r.*) catch |e| {
            _ = mlx.mlx_array_free(r.*);
            return e;
        };
    }
    return res;
}

pub fn launchAWithTile(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, oa: A, x: A, sa: *const dsv41.Split, tile: ATile) !AOut {
    const a = try run(5, sc, ks.a, &.{ oa, w.wo_w, w.wo_s, x, sa.pre, sa.post, sa.comb }, .{
        .{ .shape = &.{ ci(p.rows), hc, ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{16}, .dt = .uint32 },
        .{ .shape = &.{ci(partsLen(p))}, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.e) }, .dt = .float32 },
    }, p.d / tile.cols * 32, tile.nsg * 32, &aTargs(p, tile));
    return .{ .x1 = a[0], .hv = a[1], .ctr = a[2], .parts = a[3], .logits = a[4] };
}

/// Launch 1 for `p.rows` rows: wo_b over `oa` `[R, K]`, then each output column's hc expand with `x` `[R, 4, D]` and `sa`
/// (the attention's split), and the collapse; it also zeroes launch 2's counters and sizes its scratch.
pub fn launchA(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, oa: A, x: A, sa: *const dsv41.Split) !AOut {
    const tile: ATile = if (proj.attnOutFastWob() or p.rows > decode.max_rows) blk: {
        if (aTileSlim(p)) |t| {
            if (proj.attnOutFastWob()) attn_out_wob_calls += 1;
            break :blk t;
        }
        break :blk aTile(p, proj.mode());
    } else aTile(p, proj.mode());
    return launchAWithTile(sc, ks, p, w, oa, x, sa, tile);
}

/// Launch 2: the FFN's 24 hc mixes and their split, the rms-normed collapse `h2`, the router's scores and each row's top K.
/// `eps` is `[rms eps, hc eps]`, `scal` the routed scale.
pub fn launchB(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    const b = try run(6, sc, ks.b, &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
    }, gridB(p), b_threads, &bTargs(p));
    return .{ .h2 = b[0], .sf = .{ .pre = b[1], .post = b[2], .comb = b[3] }, .idx = b[4], .wts = b[5] };
}

/// Launch 2 with `--fusion routers6`: the same outputs, bit for bit (test "routers6"); one router row group (RG = rows).
pub fn launchBr6(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    return launchRowGroup(sc, ks.r6, p, w, a, eps, scal, routerGroups(p));
}

/// Both kernels cover all rows in each router group. The fast one takes eight experts per group.
fn launchRowGroup(sc: *dsv41.Scope, kernel: mlx.mlx_fast_metal_kernel, p: Dims, w: Weights, a: AOut, eps: A, scal: A, groups: usize) !BOut {
    const targs = groupArgs(p, groups, p.rows);
    const b = try run(6, sc, kernel, &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
    }, (slices(p) + groups) * b_threads, b_threads, &targs);
    return .{ .h2 = b[0], .sf = .{ .pre = b[1], .post = b[2], .comb = b[3] }, .idx = b[4], .wts = b[5] };
}

/// The release gate has 384 experts, eight complete expert rows per group.
fn fastRouterGroups(p: Dims) usize {
    return (p.e + 7) / 8;
}

fn useFastRouter(p: Dims) bool {
    if (p.rows == 0 or p.rows > decode.exactBatchRowsCap() or p.d != 5120 or p.e != 384 or p.top_k != 6) return false;
    if (p.rows > decode.max_rows) return true;
    const mode = @import("../../../env.zig").span(.MLX_SERVE_DSV41_ROUTER_FAST) orelse return false;
    return std.mem.eql(u8, mode, "2") or (p.rows <= 6 and std.mem.eql(u8, mode, "1"));
}

/// ffnr1's parts (template V): 1 hv and the norm weight loaded once, 2 the tails' constants before the fence, 4 the top K
/// on every simdgroup. The mini (M4 Pro, GPU time): at 1 row the top K alone is best (hv once costs there), at 2 all three.
fn r1Parts(rows: usize) usize {
    return if (rows == 1) 4 else 7;
}
/// `--fusion ffnfast` (V & 8): ffnr1's parts plus rounding-level math (not bit-identical; test "ffnfast"); V & 16 adds
/// the router's sums in independent chains (ubench arm only).
const fast_bit: usize = 8;
const chains_bit: usize = 16;
fn r1Targs(p: Dims, v: usize) [11]TArg {
    var t: [11]TArg = undefined;
    for (bTargs(p), 0..) |x, k| t[k] = x;
    t[10] = .{ .name = "V", .v = v };
    return t;
}

/// Launch 2 with `--fusion ffnr1`: the same outputs, bit for bit (test "ffnr1"), launch 2's geometry.
pub fn launchBr1(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    return launchBr1v(sc, ks, p, w, a, eps, scal, r1Parts(p.rows));
}

/// Launch 2 with `--fusion ffnfast`: close to launch 2, not bit-identical.
pub fn launchBfast(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    return launchBr1v(sc, ks, p, w, a, eps, scal, r1Parts(p.rows) | fast_bit);
}

fn launchBr1v(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A, v: usize) !BOut {
    const b = try run(6, sc, ks.r1, &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
    }, gridB(p), b_threads, &r1Targs(p, v));
    return .{ .h2 = b[0], .sf = .{ .pre = b[1], .post = b[2], .comb = b[3] }, .idx = b[4], .wts = b[5] };
}

/// Launch 2 as three (`--fusion ffnpost3`): the same outputs, bit for bit (test "launch 2 split").
pub fn launchB3(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    const targs = bTargs(p);
    const rg = rowsTg(p);
    const h2 = (try run(1, sc, ks.s, &.{ a.hv, w.norm_w, eps }, .{.{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act }}, (p.rows + rg - 1) / rg * b_threads, b_threads, &targs))[0];
    const mo = try run(2, sc, ks.m, &.{ a.x1, w.fn_w, h2, w.gate_w }, .{
        .{ .shape = &.{ci(partsLen(p))}, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.e) }, .dt = .float32 },
    }, gridB(p), b_threads, &targs);
    const t = try run(5, sc, ks.t, &.{ mo[0], mo[1], w.fn_scale, w.fn_base, w.gate_bias, scal, eps }, .{
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
    }, b_threads, b_threads, &targs);
    return .{ .h2 = h2, .sf = .{ .pre = t[0], .post = t[1], .comb = t[2] }, .idx = t[3], .wts = t[4] };
}

/// Whether `part` is named in `--fusion` (not implied by "all").
pub fn fusionListed(comptime part: []const u8) bool {
    const v = @import("../../../env.zig").span(.MLX_SERVE_DSV41_FUSION) orelse return false;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |q| if (std.mem.eql(u8, q, part)) return true;
    return false;
}

/// wo_b, the hc expand, the FFN norm and mixes, the router and its top K; null where `serves` says no.
pub fn launch(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, oa: A, x: A, sa: *const dsv41.Split, eps: A, scal: A) !?Out {
    if (!serves(p)) return null;
    const a = try launchA(sc, ks, p, w, oa, x, sa);
    const b = try launchPost(sc, ks, p, w, a, eps, scal);
    return .{ .x1 = a.x1, .h2 = b.h2, .sf = b.sf, .idx = b.idx, .wts = b.wts };
}

fn launchPost(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    const fz = @import("hybrid_fused.zig");
    // routers6 from 3 rows (the mini: 0.80x / 0.89x at 1 / 2 rows, 1.07-1.26x at 3-6), routers6all at every row count (R <= max_rows)
    const r6 = p.rows <= decode.max_rows and (fz.fusionPart("routers6all") or (fz.fusionPart("routers6") and p.rows >= 3));
    // ffnr1 at 1-2 rows (the plain step and 2-row verify), before routers6all
    const r1 = fz.fusionPart("ffnr1") and p.rows <= 2;
    // ffnfast (rounding-level) at 1-2 rows, before ffnr1; not part of "all" (which is bit-identical parts)
    const fast = p.rows <= 2 and fusionListed("ffnfast");
    return if (fast)
        try launchBfast(sc, ks, p, w, a, eps, scal)
    else if (useFastRouter(p))
        try launchRowGroup(sc, ks.router_fast, p, w, a, eps, scal, fastRouterGroups(p))
    else if (r1)
        try launchBr1(sc, ks, p, w, a, eps, scal)
    else if (r6)
        try launchBr6(sc, ks, p, w, a, eps, scal)
    else if (fz.fusionPart("ffnpost3"))
        try launchB3(sc, ks, p, w, a, eps, scal)
    else
        try launchB(sc, ks, p, w, a, eps, scal);
}

// ── the kernel contract ──

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;
const Iv = contract.Iv;
const u = 0x1p-24;
const eps_rms = 1e-20;
const eps_hc = 1e-6;
const router_scale = 1.5;

fn bf(v: f64) f64 {
    return spec.roundTo(.bf16, v);
}

/// An e4m3 byte's value (the OCP fn variant); the kernel reads S.1111.111, MLX's NaN, as 480, so fills never draw it.
fn e4m3(b: u8) f64 {
    const sign: f64 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    return sign * if (e == 0) m / 8 * 0x1p-6 else (1 + m / 8) * std.math.pow(f64, 2, @floatFromInt(e - 7));
}

/// The e4m3 byte of the integer `c` in 0..16 (exact there).
fn intByte(c: u8) u8 {
    var b: u8 = 0;
    while (e4m3(b) != @as(f64, @floatFromInt(c))) b += 1;
    return b;
}

fn outAt(k: anytype, e: spec.Elem, off: usize, i: usize) f64 {
    return spec.read(e, k.rig.outputBytes()[off..], i);
}

fn perD(s: Shape) usize {
    return s.rows * s.n;
}
fn perHc(s: Shape) usize {
    return s.rows * hc;
}
fn perComb(s: Shape) usize {
    return s.rows * hc * hc;
}
fn perPick(s: Shape) usize {
    return s.rows * 6;
}
/// Rounding depth of wo_b's sums: K steps of 512 a lane and 16 products a step, then the simdgroup's tree.
fn depthA(s: Shape) usize {
    return s.k / 512 + 32;
}
/// The mixes' dot over the stream (4 D terms).
fn depthB(s: Shape) usize {
    return hc * s.n;
}

/// wo_b over the attention output, then each column's expand and collapse. Shape: rows, D columns, K.
const FfnA = struct {
    pub const Params = struct {};

    fn dims(s: Shape) Dims {
        return .{ .rows = s.rows, .d = s.n, .k = s.k };
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        const p = dims(s);
        if (!servesA(p)) return null;
        // The counters, partials and scores are launch 2's scratch (launch 1 writes only the counters).
        var g = metal.Geometry{ .grid = .{ ci(p.d / aCols(p.rows) * 32), 1, 1 }, .tg = .{ ci(a_nsg * 32), 1, 1 }, .unread = 0b11100 };
        g.out(&.{ ci(p.rows), hc, ci(p.d) }, act);
        g.out(&.{ ci(p.rows), ci(p.d) }, act);
        g.out(&.{16}, .uint32);
        g.out(&.{ci(partsLen(p))}, .float32);
        g.out(&.{ ci(p.rows), ci(p.e) }, .float32);
        for (aTargs(p, aTile(p, .off))) |t| g.int(t.name, t.v);
        g.dtype("T", act);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const R = k.shape.rows;
        const D = k.shape.n;
        const K = k.shape.k;
        const oa = try k.add(act, &.{ R, K });
        const words = try k.add(.uint32, &.{ D, K / 4 });
        const exps = try k.add(.uint8, &.{ D, K / 32 });
        const x = try k.add(act, &.{ R, hc, D });
        const pre = try k.add(.float32, &.{ R, hc });
        const post = try k.add(.float32, &.{ R, hc });
        const comb = try k.add(.float32, &.{ R, hc, hc });
        kit.uniform(rng, oa, -1, 1);
        kit.uniform(rng, x, -3, 3);
        kit.uniform(rng, pre, 0, 1);
        kit.uniform(rng, post, 0, 2);
        kit.uniform(rng, comb, 0, 0.5);
        for (exps) |*e| e.* = @floatFromInt(rng.intRangeAtMost(u8, 117, 121));
        for (words) |*wd| {
            var b: [4]u8 = undefined;
            rng.bytes(&b);
            for (&b) |*q| if (q.* & 0x7f == 0x7f) {
                q.* -= 1;
            };
            wd.* = @floatFromInt(std.mem.readInt(u32, &b, .little));
        }
        switch (f) {
            .random => {},
            .nonfinite => {
                kit.plantRows(oa, R, K);
                kit.plantRows(x, R, hc * D);
            },
            .stress => {
                // Mirrored integer rows (`stressDot`) against integer weights under unit scales: wo_b's sums are exact in
                // fp32 in any order and its total a small integer. The stream is 0 and post 1, comb 0, pre 1/4, so
                // every x1 stream and hv is that total.
                const wf = try k.scratch().alloc(f64, D * K);
                defer k.scratch().free(wf);
                try contract.stressDot(rng, oa[0..K], wf, D, K, 64, 7, k.scratch());
                for (1..R) |r| @memcpy(oa[r * K ..][0..K], oa[0..K]);
                var table: [8]u8 = undefined;
                for (&table, 0..) |*t, c| t.* = intByte(@intCast(c));
                for (words, 0..) |*wd, i| {
                    var b: [4]u8 = undefined;
                    for (&b, 0..) |*q, j| {
                        const c = wf[4 * i + j];
                        q.* = table[@intFromFloat(@abs(c))] | @as(u8, if (c < 0) 0x80 else 0);
                    }
                    wd.* = @floatFromInt(std.mem.readInt(u32, &b, .little));
                }
                @memset(exps, 127);
                @memset(x, 0);
                @memset(post, 1);
                @memset(comb, 0);
                @memset(pre, 0.25);
            },
        }
    }

    /// x1 then hv.
    pub fn count(_: Params, s: Shape) usize {
        return (hc + 1) * s.rows * s.n;
    }

    /// Row `r`'s wo_b column `n` as f64: the products `oa . w` into `t` (K of them), their magnitude returned.
    fn dot(k: anytype, r: usize, n: usize, t: []f64) f64 {
        const K = k.shape.k;
        var mg: f64 = 0;
        for (0..K / 32) |g| {
            const sc = std.math.pow(f64, 2, k.in(2)[n * (K / 32) + g] - 127);
            for (0..32) |q| {
                const i = g * 32 + q;
                const wd: u32 = @intFromFloat(k.in(1)[n * (K / 4) + i / 4]);
                const b: u8 = @truncate(wd >> @intCast(8 * (i % 4)));
                t[i] = k.in(0)[r * K + i] * e4m3(b) * sc;
                mg += @abs(t[i]);
            }
        }
        return mg;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const D = k.shape.n;
        const t = try k.scratch().alloc(f64, k.shape.k);
        defer k.scratch().free(t);
        for (0..R) |r| for (0..D) |n| {
            _ = dot(k, r, n, t);
            const yb = bf(sum.of(t));
            var th: [hc]f64 = undefined;
            for (0..hc) |i| {
                var terms: [hc + 1]f64 = undefined;
                terms[0] = k.in(5)[r * hc + i] * yb;
                for (0..hc) |j| terms[j + 1] = k.in(6)[r * hc * hc + j * hc + i] * k.in(3)[(r * hc + j) * D + n];
                const x1 = bf(sum.of(&terms));
                out[(r * hc + i) * D + n] = x1;
                th[i] = k.in(4)[r * hc + i] * x1;
            }
            out[R * hc * D + r * D + n] = bf(sum.of(&th));
        };
        for (mag, out) |*m, w| m.* = @abs(w);
    }

    /// x1 within the intervals of y's f32 sums and the roundings after them; hv judged on the x1 the kernel wrote.
    pub fn check(k: anytype, at: spec.Gate) !?[]const u8 {
        const R = k.shape.rows;
        const D = k.shape.n;
        const point = at == .nonfinite;
        const t = try k.scratch().alloc(f64, k.shape.k);
        defer k.scratch().free(t);
        for (0..R) |r| for (0..D) |n| {
            const mg = dot(k, r, n, t);
            var y: f64 = 0;
            for (t) |v| y += v;
            const yiv = if (point) Iv.pt(bf(y)) else Iv.of(y, spec.gamma(@floatFromInt(depthA(k.shape)), u) * mg + 0x1p-140).round(act);
            var h: f64 = 0;
            var hm: f64 = 0;
            for (0..hc) |i| {
                var a: f64 = 0;
                var am: f64 = 0;
                for (0..hc) |j| {
                    const term = k.in(6)[r * hc * hc + j * hc + i] * k.in(3)[(r * hc + j) * D + n];
                    a += term;
                    am += @abs(term);
                }
                const post = k.in(5)[r * hc + i];
                const iv = if (point)
                    Iv.pt(bf(post * yiv.lo + a))
                else
                    Iv.pt(post).mul(yiv).add(Iv.of(a, spec.gamma(2 * hc, u) * am)).widen(u, 0x1p-140).round(act);
                const g = outAt(k, .bf16, 0, (r * hc + i) * D + n);
                const ok = if (point) spec.classOf(g) == spec.classOf(iv.lo) else iv.has(g);
                if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} stream {d} column {d}: x1 is {e} outside [{e}, {e}]", .{ r, i, n, g, iv.lo, iv.hi }) catch "x1";
                const pre = k.in(4)[r * hc + i];
                h += pre * g;
                hm += @abs(pre * g);
            }
            const hiv = if (point) Iv.pt(bf(h)) else Iv.of(h, spec.gamma(2 * hc, u) * hm + 0x1p-140).round(act);
            const g = outAt(k, .bf16, 2 * hc * R * D, r * D + n);
            const ok = if (point) spec.classOf(g) == spec.classOf(hiv.lo) else hiv.has(g);
            if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} column {d}: hv is {e} outside [{e}, {e}]", .{ r, n, g, hiv.lo, hiv.hi }) catch "hv";
        };
        return null;
    }
};

/// The hc split of 24 mixes `z`, in float64: sigmoid pre and post, a Sinkhorn-normalized comb (`out` = pre | post | comb).
fn refSplit(z: []const f64, eps: f64, iters: usize, out: []f64) void {
    for (0..hc) |i| {
        out[i] = 1 / (1 + @exp(-z[i])) + eps;
        out[hc + i] = 2 / (1 + @exp(-z[hc + i]));
    }
    const m = out[2 * hc ..][0 .. hc * hc];
    for (0..hc) |a| {
        var mx = z[2 * hc + a * hc];
        for (1..hc) |b| mx = kit.maxN(mx, z[2 * hc + a * hc + b]);
        var sum: f64 = 0;
        for (0..hc) |b| {
            m[a * hc + b] = @exp(z[2 * hc + a * hc + b] - mx);
            sum += m[a * hc + b];
        }
        for (0..hc) |b| m[a * hc + b] = m[a * hc + b] / sum + eps;
    }
    for (0..2 * iters - 1) |t| {
        var sums: [hc]f64 = undefined;
        for (0..hc) |q| {
            var sum: f64 = 0;
            for (0..hc) |kk| sum += if (t % 2 == 1) m[q * hc + kk] else m[kk * hc + q];
            sums[q] = sum;
        }
        for (0..hc) |a| for (0..hc) |b| {
            m[a * hc + b] /= (sums[if (t % 2 == 1) a else b] + eps);
        };
    }
}

/// fp32 roundings after the mixes' sums: five operations a normalization step, then the exps and divisions around them.
const split_ops: f64 = 5 * (2 * 20 - 1) + 25;

fn softplusSqrt(z: f64) f64 {
    if (std.math.isNan(z)) return kit.nan;
    return @sqrt(@max(z, 0) + std.math.log1p(@exp(-@abs(z))));
}

/// Rounding depth along a mix's dot: a lane's 16 products a slice, the simdgroup's tree, then the slices'.
const mix_depth: f64 = 64;

/// One row's 24 mixes of the flattened stream `v` in float64, and each one's allowance over the kernel's depth: the dot's
/// gamma on its terms, the rms's half on the product, the f32 tail.
fn mixZ(v: []const f64, fnw: []const f64, scale: []const f64, base: []const f64, eps: f64, z: *[mixes]f64, allow: *[mixes]f64) void {
    const N = v.len;
    var ss: f64 = 0;
    for (v) |x| ss += x * x;
    const r = 1 / @sqrt(ss / @as(f64, @floatFromInt(N)) + eps);
    const g = spec.gamma(mix_depth, u);
    for (z, allow, 0..) |*o, *al, m| {
        var d: f64 = 0;
        var mg: f64 = 0;
        for (v, 0..) |x, i| {
            d += x * fnw[m * N + i];
            mg += @abs(x * fnw[m * N + i]);
        }
        const y = d * r * scale[m];
        o.* = y + base[m];
        al.* = g * mg * @abs(r * scale[m]) + (g / 2 + 6 * u) * @abs(y) + 2 * u * @abs(o.*) + 0x1p-140;
    }
}

/// The key the router picks by: a NaN score is the lowest, so it is picked last, lowest index first.
fn pickKey(v: f64) f64 {
    return if (std.math.isNan(v)) -3.4e38 else v;
}

/// The FFN's mixes and split, the rms-normed collapse and the router. Shape: rows, D, E.
const FfnB = struct {
    pub const Params = struct {};

    fn dims(s: Shape) Dims {
        return .{ .rows = s.rows, .d = s.n, .e = s.k };
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        const p = dims(s);
        if (!servesB(p)) return null;
        var g = metal.Geometry{ .grid = .{ ci(gridB(p)), 1, 1 }, .tg = .{ ci(b_threads), 1, 1 } };
        g.out(&.{ ci(p.rows), ci(p.d) }, act);
        g.out(&.{ ci(p.rows), hc }, .float32);
        g.out(&.{ ci(p.rows), hc }, .float32);
        g.out(&.{ ci(p.rows), hc, hc }, .float32);
        g.out(&.{ ci(p.rows), ci(p.top_k) }, .uint32);
        g.out(&.{ ci(p.rows), ci(p.top_k) }, .float32);
        for (bTargs(p)) |t| g.int(t.name, t.v);
        g.dtype("T", act);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = dims(k.shape);
        const R = p.rows;
        const D = p.d;
        const E = p.e;
        const N = hc * D;
        const x1 = try k.add(act, &.{ R, hc, D });
        const hv = try k.add(act, &.{ R, D });
        const fnw = try k.add(.float32, &.{ mixes, N });
        const scale = try k.add(.float32, &.{mixes});
        const base = try k.add(.float32, &.{mixes});
        const w = try k.add(act, &.{D});
        const gw = try k.add(act, &.{ E, D });
        const bias = try k.add(.float32, &.{ 1, E });
        const scal = try k.add(.float32, &.{1});
        const eps = try k.add(.float32, &.{2});
        _ = try k.add(.uint32, &.{16});
        _ = try k.add(.float32, &.{partsLen(p)});
        _ = try k.add(.float32, &.{ R, E });
        kit.uniform(rng, x1, -3, 3);
        kit.uniform(rng, hv, -3, 3);
        kit.uniform(rng, fnw, -0.02, 0.02);
        kit.uniform(rng, scale, 0.5, 1.5);
        kit.uniform(rng, base, -0.5, 0.5);
        kit.uniform(rng, w, 0.5, 1.5);
        kit.uniform(rng, gw, -0.05, 0.05);
        kit.uniform(rng, bias, -0.5, 0.5);
        scal[0] = router_scale;
        eps[0] = eps_rms;
        eps[1] = eps_hc;
        switch (f) {
            .random => {},
            .nonfinite => {
                kit.plantRows(x1, R, N);
                kit.plantRows(hv, R, D);
            },
            .stress => {
                // The stream +-32 on every row, hc_mix's mirrored weights (a mix's terms are +32 (2^10 + a) on the first
                // half against -32 (2^10 + b) on the second, so its total is 32 (a - b) and z = a - b with the exact
                // rsqrt of eps 0); hv 32 with unit rms so h2 is the norm weight, which carries gate-dot's mirrored
                // integers against the experts' mirrored rows. Partial sums are multiples of 32 below 2^29: exact in fp32.
                eps[0] = 0;
                @memset(scale, 1);
                @memset(base, 0);
                @memset(bias, 0);
                for (x1[0..N]) |*v| v.* = if (rng.boolean()) 32 else -32;
                for (1..R) |r| @memcpy(x1[r * N ..][0..N], x1[0..N]);
                const h = N / 2;
                for (0..mixes) |m| {
                    const a = rng.uintLessThan(usize, 4);
                    const b = rng.uintLessThan(usize, 4);
                    for (0..h) |i| {
                        fnw[m * N + i] = (0x1p10 + @as(f64, if (i < a) 1 else 0)) * x1[i] / 32;
                        fnw[m * N + h + i] = -(0x1p10 + @as(f64, if (i < b) 1 else 0)) * x1[h + i] / 32;
                    }
                }
                @memset(hv, 32);
                try contract.stressDot(rng, w, gw, E, D, 64, 7, k.scratch());
            },
        }
    }

    /// h2, pre, post, comb, then the picks and their weights.
    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (s.n + 2 * hc + hc * hc + 2 * 6);
    }

    /// The router's picks by the stated rule (the biased scores, a NaN lowest, ties to the lower index) and its weights.
    fn pick(key: []const f64, score: []const f64, idx: []usize, wts: []f64) void {
        var taken: [1024]bool = @splat(false);
        for (idx) |*pk| {
            var best: usize = 0;
            var bv = -std.math.inf(f64);
            for (key, 0..) |v, e| if (!taken[e] and v > bv) {
                bv = v;
                best = e;
            };
            pk.* = best;
            taken[best] = true;
        }
        var total: f64 = 0;
        for (idx) |e| total += score[e];
        for (idx, wts) |e, *w| w.* = score[e] / (total + 1e-20) * spec.roundTo(.f32, router_scale);
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const p = dims(k.shape);
        const R = p.rows;
        const D = p.d;
        const E = p.e;
        const N = hc * D;
        const a = k.scratch();
        const t = try a.alloc(f64, N);
        defer a.free(t);
        const h2 = try a.alloc(f64, D);
        defer a.free(h2);
        const key = try a.alloc(f64, E);
        defer a.free(key);
        const score = try a.alloc(f64, E);
        defer a.free(score);
        const eps0 = spec.roundTo(.f32, k.in(9)[0]);
        const eps1 = spec.roundTo(.f32, k.in(9)[1]);
        const o_pre = R * D;
        const o_post = o_pre + R * hc;
        const o_comb = o_post + R * hc;
        const o_idx = o_comb + R * hc * hc;
        const o_wts = o_idx + R * p.top_k;
        for (0..R) |r| {
            const hv = k.in(1)[r * D ..][0..D];
            for (t[0..D], hv) |*q, v| q.* = v * v;
            const inv = 1 / @sqrt(sum.of(t[0..D]) / @as(f64, @floatFromInt(D)) + eps0);
            for (h2, hv, k.in(5), 0..) |*o, v, wd, d| {
                o.* = bf(wd * bf(v * inv));
                out[r * D + d] = o.*;
            }
            const x = k.in(0)[r * N ..][0..N];
            for (t, x) |*q, v| q.* = v * v;
            const rs = 1 / @sqrt(sum.of(t) / @as(f64, @floatFromInt(N)) + eps0);
            var z: [mixes]f64 = undefined;
            for (0..mixes) |m| {
                for (t, x, 0..) |*q, v, i| q.* = v * k.in(2)[m * N + i];
                z[m] = sum.of(t) * rs * k.in(3)[m] + k.in(4)[m];
            }
            var sp: [mixes]f64 = undefined;
            refSplit(&z, eps1, p.iters, &sp);
            @memcpy(out[o_pre + r * hc ..][0..hc], sp[0..hc]);
            @memcpy(out[o_post + r * hc ..][0..hc], sp[hc .. 2 * hc]);
            @memcpy(out[o_comb + r * hc * hc ..][0 .. hc * hc], sp[2 * hc ..]);
            for (0..E) |e| {
                for (t[0..D], h2, 0..) |*q, v, d| q.* = v * k.in(6)[e * D + d];
                score[e] = softplusSqrt(sum.of(t[0..D]));
                key[e] = pickKey(score[e] + k.in(7)[e]);
            }
            var idx: [32]usize = undefined;
            var wts: [32]f64 = undefined;
            pick(key, score, idx[0..p.top_k], wts[0..p.top_k]);
            for (idx[0..p.top_k], wts[0..p.top_k], 0..) |e, w, q| {
                out[o_idx + r * p.top_k + q] = @floatFromInt(e);
                out[o_wts + r * p.top_k + q] = w;
            }
        }
        for (mag, out) |*m, w| m.* = @abs(w);
    }

    /// h2 within its roundings' intervals; the split within the mixes' propagated allowance; the picks the best of the
    /// scores of the h2 the kernel wrote, up to those scores' own error, the weights by their sums.
    pub fn check(k: anytype, at: spec.Gate) !?[]const u8 {
        const p = dims(k.shape);
        const R = p.rows;
        const D = p.d;
        const E = p.e;
        const N = hc * D;
        const point = at == .nonfinite;
        const a = k.scratch();
        const iv = try a.alloc(Iv, D);
        defer a.free(iv);
        const zeros = try a.alloc(f64, D);
        defer a.free(zeros);
        @memset(zeros, 0);
        const h2 = try a.alloc(f64, D);
        defer a.free(h2);
        const key = try a.alloc(f64, E);
        defer a.free(key);
        const score = try a.alloc(f64, E);
        defer a.free(score);
        const tol = try a.alloc(f64, E);
        defer a.free(tol);
        const eps0 = spec.roundTo(.f32, k.in(9)[0]);
        const eps1 = spec.roundTo(.f32, k.in(9)[1]);
        const o_pre = 2 * R * D;
        const o_post = o_pre + 4 * R * hc;
        const o_comb = o_post + 4 * R * hc;
        const o_idx = o_comb + 4 * R * hc * hc;
        const o_wts = o_idx + 4 * R * p.top_k;
        for (0..R) |r| {
            contract.collapseNorm(k.in(1)[r * D ..][0..D], zeros, k.in(5), eps0, point, iv);
            for (iv, h2, 0..) |q, *o, d| {
                o.* = outAt(k, .bf16, 0, r * D + d);
                const ok = if (point) spec.classOf(o.*) == spec.classOf(q.lo) else q.has(o.*);
                if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} h2 {d} is {e} outside [{e}, {e}]", .{ r, d, o.*, q.lo, q.hi }) catch "h2";
            }
            var z: [mixes]f64 = undefined;
            var allow: [mixes]f64 = undefined;
            mixZ(k.in(0)[r * N ..][0..N], k.in(2), k.in(3), k.in(4), eps0, &z, &allow);
            var want: [mixes]f64 = undefined;
            refSplit(&z, eps1, p.iters, &want);
            var slack: [mixes]f64 = undefined;
            for (&slack, want) |*s, v| s.* = split_ops * u * @abs(v) + 0x1p-140;
            if (!point) for (0..mixes) |m| {
                // First order: each mix's own allowance moved through the split.
                const step = @max(allow[m], 1e-9);
                var zz = z;
                zz[m] += step;
                var alt: [mixes]f64 = undefined;
                refSplit(&zz, eps1, p.iters, &alt);
                for (&slack, alt, want) |*s, v, w| s.* += 2 * @abs(v - w) * allow[m] / step;
            };
            for (want, slack, 0..) |w, s, o| {
                const g = if (o < hc) outAt(k, .f32, o_pre, r * hc + o) else if (o < 2 * hc) outAt(k, .f32, o_post, r * hc + o - hc) else outAt(k, .f32, o_comb, r * hc * hc + o - 2 * hc);
                const ok = if (point) spec.classOf(g) == spec.classOf(w) else @abs(g - w) <= s;
                if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} split output {d} is {e} where float64 gives {e}", .{ r, o, g, w }) catch "split";
            }
            // The router: logits from the h2 the kernel wrote; a score's error is the dot's, carried by the score's slope (<= 0.6).
            for (0..E) |e| {
                var acc: f64 = 0;
                var mg: f64 = 0;
                for (h2, 0..) |v, d| {
                    const term = v * k.in(6)[e * D + d];
                    acc += term;
                    mg += @abs(term);
                }
                score[e] = softplusSqrt(acc);
                key[e] = pickKey(score[e] + k.in(7)[e]);
                tol[e] = 0.6 * spec.gamma(@floatFromInt(D / 32 + 8), u) * mg + 16 * u * (@abs(score[e]) + 1);
            }
            var taken: [1024]bool = @splat(false);
            var picked: [32]usize = undefined;
            for (0..p.top_k) |q| {
                const g: usize = @intCast(std.mem.readInt(u32, k.rig.outputBytes()[o_idx + 4 * (r * p.top_k + q) ..][0..4], .little));
                if (g >= E or taken[g]) return std.fmt.bufPrint(&k.msg, "row {d} pick {d} is {d}: out of range or repeated", .{ r, q, g }) catch "pick";
                var best: usize = E;
                for (0..E) |e| if (!taken[e] and (best == E or key[e] > key[best])) {
                    best = e;
                };
                if (key[best] <= -3.3e38) {
                    // Only NaN scores are left: the lowest index first.
                    var lowest: usize = 0;
                    while (taken[lowest]) lowest += 1;
                    if (g != lowest) return std.fmt.bufPrint(&k.msg, "row {d} pick {d} is {d}: NaN scores go by index, {d} was next", .{ r, q, g, lowest }) catch "pick";
                } else if (!(key[g] >= key[best] - tol[g] - tol[best]))
                    return std.fmt.bufPrint(&k.msg, "row {d} pick {d} is expert {d} at {e}; {d} at {e} was left", .{ r, q, g, key[g], best, key[best] }) catch "pick";
                taken[g] = true;
                picked[q] = g;
            }
            var total: f64 = 0;
            for (picked[0..p.top_k]) |e| total += score[e];
            const div = if (p.norm) total + 1e-20 else 1;
            for (picked[0..p.top_k], 0..) |e, q| {
                const w = score[e] / div * spec.roundTo(.f32, router_scale);
                const g = outAt(k, .f32, o_wts, r * p.top_k + q);
                const ok = if (std.math.isFinite(w)) @abs(g - w) <= 4 * (tol[e] / @max(score[e], 0.5) + 32 * u) * @abs(w) + 0x1p-140 else spec.classOf(g) == spec.classOf(w);
                if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} weight {d} is {e} where float64 gives {e}", .{ r, q, g, w }) catch "weight";
            }
        }
        return null;
    }
};

// A launch of one of the two kernels as the contract builds it: threadgroup bytes at the widest instantiation, M1/M2
// thread limits from `kernel contract offline`.
const launch_a = metal.Launch{
    .name = "dsv41_dec_ffn_in",
    .inputs = &A_INS,
    .outputs = &A_OUTS,
    .source = A_SOURCE,
    .header = HEADER,
    .tg_bytes = 4 * decode.max_rows * a_nsg * 2,
    .m1 = 512,
    .m2 = 512,
};
const launch_b = metal.Launch{
    .name = "dsv41_dec_ffn_in_post",
    .inputs = &B_INS,
    .outputs = &B_OUTS,
    .source = B_SOURCE,
    .tg_bytes = 4 * 7728 + 4,
    .m1 = 704,
    .m2 = 704,
};

const nan_rule: spec.Nan = .{ .stated = "classes as float64 gives them; every output within the intervals of its roundings, the picks by the stated rule (a NaN score is picked last, lowest index first)" };

pub fn register(set: *kc.Set) !void {
    try kit.add(set, FfnA, &launch_a, .{}, .{
        .name = "dsv41 dec ffn_in A (wo_b, expand, collapse)",
        .accum = .f32,
        .depth = depthA,
        .mids = 1,
        .out = .bf16,
        .nan = nan_rule,
        .tiles = .{ .{ .size = 3 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 1, .n = 256, .k = 8192 }, .{ .rows = 6, .n = 256, .k = 8192 }, .{ .rows = 1, .n = 5120, .k = 8192 } },
    });
    try kit.add(set, FfnB, &launch_b, .{}, .{
        .name = "dsv41 dec ffn_in B (mixes, split, norm, router)",
        .accum = .f32,
        .depth = depthB,
        .ops = split_ops,
        .mids = 1,
        .out = .bf16,
        .outs = &.{
            .{ .elem = .bf16, .count = perD },
            .{ .elem = .f32, .count = perHc },
            .{ .elem = .f32, .count = perHc },
            .{ .elem = .f32, .count = perComb },
            .{ .elem = .u32, .count = perPick },
            .{ .elem = .f32, .count = perPick },
        },
        .in_place = true,
        .nan = nan_rule,
        .tiles = .{ .{ .size = 3 }, .{}, .{ .size = 16, .step = 8, .min = 8 } },
        .served = &.{ .{ .rows = 1, .n = 5120, .k = 384 }, .{ .rows = 6, .n = 5120, .k = 384 } },
    });
}

// ── tests ──

const Fixture = @import("fixture.zig").Fixture;

pub fn weightsOf(ly: *const dsv41.Layer) Weights {
    return .{ .wo_w = ly.wo_b.w, .wo_s = ly.wo_b.s, .fn_w = ly.hc_ffn.fn_w, .fn_scale = ly.hc_ffn.scale, .fn_base = ly.hc_ffn.base, .norm_w = ly.ffn_norm, .gate_w = ly.gate_w, .gate_bias = ly.gate_bias };
}

/// `ly` with `w` in the places today's chain reads them.
fn layerWith(ly: *const dsv41.Layer, w: Weights) dsv41.Layer {
    var l = ly.*;
    l.wo_b.w = w.wo_w;
    l.wo_b.s = w.wo_s;
    l.hc_ffn = .{ .fn_w = w.fn_w, .scale = w.fn_scale, .base = w.fn_base };
    l.ffn_norm = w.norm_w;
    l.gate_w = w.gate_w;
    l.gate_bias = w.gate_bias;
    return l;
}

/// Float64 truth of the launch pair from the f32 views of its inputs: no intermediate rounding anywhere.
const Truth = struct {
    gpa: std.mem.Allocator,
    e: usize,
    x1: []f32,
    h2: []f32,
    sf_pre: []f32,
    sf_post: []f32,
    sf_comb: []f32,
    /// Per row: the router's scores (sqrt-softplus of the logit) and their biased values.
    score: []f64,
    biased: []f64,

    fn deinit(t: *Truth) void {
        inline for (.{ t.x1, t.h2, t.sf_pre, t.sf_post, t.sf_comb }) |a| t.gpa.free(a);
        t.gpa.free(t.score);
        t.gpa.free(t.biased);
    }

    /// Row `r`'s top-k expert ids by biased score (ties to the lower id).
    fn picks(t: *const Truth, r: usize, out: []usize) void {
        var taken: [1024]bool = @splat(false);
        for (out) |*o| {
            var best: usize = 0;
            var bv = -std.math.inf(f64);
            for (0..t.e) |ex| if (!taken[ex] and t.biased[r * t.e + ex] > bv) {
                bv = t.biased[r * t.e + ex];
                best = ex;
            };
            o.* = best;
            taken[best] = true;
        }
    }

    /// The routed weights of row `r` for the experts `ids`, as the router normalizes and scales them.
    fn weights(t: *const Truth, r: usize, ids: []const usize, scal: f64, norm: bool, out: []f32) void {
        var sum: f64 = 0;
        for (ids) |ex| sum += t.score[r * t.e + ex];
        const div = if (norm) sum + 1e-20 else 1.0;
        for (ids, out) |ex, *o| o.* = @floatCast(t.score[r * t.e + ex] / div * scal);
    }
};

const HostIn = struct {
    p: Dims,
    /// wo_b dequantized `[D, K]`, the activations, the stream, the attention's split.
    wo: []const f32,
    oa: []const f32,
    x: []const f32,
    pre: []const f32,
    post: []const f32,
    comb: []const f32,
    fnw: []const f32,
    scale: []const f32,
    base: []const f32,
    norm_w: []const f32,
    gate_w: []const f32,
    bias: []const f32,
    eps0: f64,
    eps1: f64,
};

fn truthOf(gpa: std.mem.Allocator, h: HostIn) !Truth {
    const R = h.p.rows;
    const D = h.p.d;
    const N = hc * D;
    const t = Truth{
        .gpa = gpa,
        .e = h.p.e,
        .x1 = try gpa.alloc(f32, R * N),
        .h2 = try gpa.alloc(f32, R * D),
        .sf_pre = try gpa.alloc(f32, R * hc),
        .sf_post = try gpa.alloc(f32, R * hc),
        .sf_comb = try gpa.alloc(f32, R * hc * hc),
        .score = try gpa.alloc(f64, R * h.p.e),
        .biased = try gpa.alloc(f64, R * h.p.e),
    };
    const y = try gpa.alloc(f64, D);
    defer gpa.free(y);
    const x1 = try gpa.alloc(f64, N);
    defer gpa.free(x1);
    const hv = try gpa.alloc(f64, D);
    defer gpa.free(hv);
    const h2 = try gpa.alloc(f64, D);
    defer gpa.free(h2);
    for (0..R) |r| {
        for (0..D) |n| {
            var acc: f64 = 0;
            for (0..h.p.k) |k| acc += @as(f64, h.wo[n * h.p.k + k]) * h.oa[r * h.p.k + k];
            y[n] = acc;
        }
        for (0..hc) |i| for (0..D) |d| {
            var acc: f64 = @as(f64, h.post[r * hc + i]) * y[d];
            for (0..hc) |j| acc += @as(f64, h.comb[r * hc * hc + j * hc + i]) * h.x[(r * hc + j) * D + d];
            x1[i * D + d] = acc;
            t.x1[r * N + i * D + d] = @floatCast(acc);
        };
        var ss: f64 = 0;
        for (0..D) |d| {
            var acc: f64 = 0;
            for (0..hc) |j| acc += @as(f64, h.pre[r * hc + j]) * x1[j * D + d];
            hv[d] = acc;
            ss += acc * acc;
        }
        const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(D)) + h.eps0);
        for (0..D) |d| {
            h2[d] = @as(f64, h.norm_w[d]) * hv[d] * inv;
            t.h2[r * D + d] = @floatCast(h2[d]);
        }
        var sq: f64 = 0;
        for (x1) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / @as(f64, @floatFromInt(N)) + h.eps0);
        var z: [mixes]f64 = undefined;
        for (0..mixes) |m| {
            var acc: f64 = 0;
            for (x1, 0..) |v, i| acc += v * h.fnw[m * N + i];
            z[m] = acc * rs * h.scale[m] + h.base[m];
        }
        var sp: [mixes]f64 = undefined;
        refSplit(&z, h.eps1, h.p.iters, &sp);
        for (sp[0..hc], t.sf_pre[r * hc ..][0..hc]) |v, *o| o.* = @floatCast(v);
        for (sp[hc .. 2 * hc], t.sf_post[r * hc ..][0..hc]) |v, *o| o.* = @floatCast(v);
        for (sp[2 * hc ..], t.sf_comb[r * hc * hc ..][0 .. hc * hc]) |v, *o| o.* = @floatCast(v);
        for (0..h.p.e) |ex| {
            var acc: f64 = 0;
            for (0..D) |d| acc += h2[d] * h.gate_w[ex * D + d];
            const s = softplusSqrt(acc);
            t.score[r * h.p.e + ex] = s;
            t.biased[r * h.p.e + ex] = s + h.bias[ex];
        }
    }
    return t;
}

/// One layer's launch pair against today's `wo_b`, `hcExpandPreNorm` and `route` on the same inputs, `ly` holding `w`.
fn equivalence(gpa: std.mem.Allocator, fx: *Fixture, ks: Kernels, ly: *const dsv41.Layer, w: Weights, rows: usize) !void {
    const m = fx.m;
    const s = mlx.gpuStream();
    var sc = dsv41.Scope.init(gpa, s);
    defer sc.deinit();
    const D = m.cfg.hidden_size;
    const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
    defer _ = mlx.mlx_array_free(oa);
    const x = try fx.stream(rows);
    defer _ = mlx.mlx_array_free(x);
    const cpre = try fx.cpre(rows);
    defer _ = mlx.mlx_array_free(cpre);
    const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
    // Today's chain.
    const y = try ly.wo_b.apply(&sc, oa);
    const pf = try dsv41.hcExpandPreNorm(&sc, m, x, y, &sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    const rt = try dsv41.route(&sc, m, ly, pf.h, none);
    // The launch pair.
    const eps = try dsv41.hcEps(&sc, m);
    const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
    try sc.items.append(sc.a, scal);
    const p: Dims = .{ .rows = rows, .d = D, .e = @intCast(mlx.getShape(ly.gate_w)[0]), .top_k = ly.top_k, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = m.cfg.moe_route_norm and ly.top_k > 1 };
    const out = (try launch(&sc, ks, p, w, oa, x, &sa, eps, scal)) orelse return error.Declined;
    try dsv41.evalAll(&.{ pf.x1, pf.h, pf.sp.pre, pf.sp.post, pf.sp.comb, rt.idx, rt.wts, out.x1, out.h2, out.sf.pre, out.sf.post, out.sf.comb, out.idx, out.wts });
    // Float64 truth over the dequantized wo_b.
    var wd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wd);
    try mlx.check(mlx.mlx_dequantize(&wd, w.wo_w, w.wo_s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .float32, .has_value = true }, s));
    var hosts: [12][]f32 = undefined;
    const srcs = [_]A{ wd, oa, x, sa.pre, sa.post, sa.comb, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias };
    for (srcs, &hosts) |a, *hs| hs.* = try dsv41.hostF32(a);
    defer for (hosts) |hs| std.testing.allocator.free(hs);
    var truth = try truthOf(gpa, .{
        .p = p,
        .wo = hosts[0],
        .oa = hosts[1],
        .x = hosts[2],
        .pre = hosts[3],
        .post = hosts[4],
        .comb = hosts[5],
        .fnw = hosts[6],
        .scale = hosts[7],
        .base = hosts[8],
        .norm_w = hosts[9],
        .gate_w = hosts[10],
        .bias = hosts[11],
        .eps0 = m.cfg.rms_norm_eps,
        .eps1 = m.cfg.dsv4_hc_eps,
    });
    defer truth.deinit();
    const names = [_][]const u8{ "x1", "h2", "sf.pre", "sf.post", "sf.comb" };
    const chain_a = [_]A{ pf.x1, pf.h, pf.sp.pre, pf.sp.post, pf.sp.comb };
    const new_a = [_]A{ out.x1, out.h2, out.sf.pre, out.sf.post, out.sf.comb };
    const truth_a = [_][]const f32{ truth.x1, truth.h2, truth.sf_pre, truth.sf_post, truth.sf_comb };
    for (names, chain_a, new_a, truth_a) |name, ca, na, tv| {
        const ch = try dsv41.hostF32(ca);
        defer std.testing.allocator.free(ch);
        const nw = try dsv41.hostF32(na);
        defer std.testing.allocator.free(nw);
        var label: [64]u8 = undefined;
        try decode.expectNoWorse(try std.fmt.bufPrint(&label, "ffn_in R={d} E={d} {s}", .{ rows, p.e, name }), nw, ch, tv);
    }
    // Routes: equal to the chain's except at true near-ties of the biased scores.
    const chain_idx = try dsv41.hostF32(rt.idx);
    defer std.testing.allocator.free(chain_idx);
    const new_idx = try dsv41.hostF32(out.idx);
    defer std.testing.allocator.free(new_idx);
    const chain_wts = try dsv41.hostF32(rt.wts);
    defer std.testing.allocator.free(chain_wts);
    const new_wts = try dsv41.hostF32(out.wts);
    defer std.testing.allocator.free(new_wts);
    const K = p.top_k;
    var differ: usize = 0;
    const truth_wts = try gpa.alloc(f32, rows * K);
    defer gpa.free(truth_wts);
    var ids: [16]usize = undefined;
    for (0..rows) |r| {
        if (!std.mem.eql(f32, chain_idx[r * K ..][0..K], new_idx[r * K ..][0..K])) differ += 1;
        for (new_idx[r * K ..][0..K], ids[0..K]) |v, *o| o.* = @intFromFloat(v);
        truth.weights(r, ids[0..K], m.cfg.router_scaling_factor, p.norm, truth_wts[r * K ..][0..K]);
    }
    std.debug.print("[dec] ffn_in R={d} E={d}: {d} of {d} rows pick differently from the chain\n", .{ rows, p.e, differ, rows });
    if (differ == 0) try decode.expectNoWorse("ffn_in wts", new_wts, chain_wts, truth_wts);
    try std.testing.expect(differ <= 1);
}

test "dsv41 dec ffn_in: R = 1, 2, 4, 6 on layers 20..25 match today's wo_b, expand, norm, mixes and router, no further from float64" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    for ([_]usize{ 21, 23 }) |li| for ([_]usize{ 1, 2, 4, 6 }) |rows| {
        const ly = fx.layer(li);
        try equivalence(gpa, fx, ks, ly, weightsOf(ly), rows);
    };
}

fn quant(w: A) ![2]A {
    defer _ = mlx.mlx_array_free(w);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, mlx.gpuStream()));
    var out: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    for (&out, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
    try dsv41.evalAll(&out);
    return out;
}

fn normal(seed: u64, shape: []const c_int, dt: mlx.mlx_dtype, mean: f32, std_: f32) !A {
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    try mlx.check(mlx.mlx_random_key(&k, seed));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, mean, std_, k, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// The release's shapes over random weights: wo_b `[5120, 8192]` as mxfp8, E = 384 experts.
fn randomWeights(seed: u64) !Weights {
    const q = try quant(try normal(seed, &.{ 5120, 8192 }, act, 0, 0.008));
    return .{
        .wo_w = q[0],
        .wo_s = q[1],
        .fn_w = try normal(seed + 1, &.{ mixes, hc * 5120 }, .float32, 0, 0.01),
        .fn_scale = try normal(seed + 2, &.{mixes}, .float32, 0.5, 0.1),
        .fn_base = try normal(seed + 3, &.{mixes}, .float32, 0, 0.5),
        .norm_w = try normal(seed + 4, &.{5120}, act, 1, 0.1),
        .gate_w = try normal(seed + 5, &.{ 384, 5120 }, act, 0, 0.014),
        .gate_bias = try normal(seed + 6, &.{ 1, 384 }, .float32, 0, 0.05),
    };
}

fn freeWeights(w: Weights) void {
    for ([_]A{ w.wo_w, w.wo_s, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias }) |a| _ = mlx.mlx_array_free(a);
}

test "dsv41 dec ffn_in: R = 1 and 6 at the release's 384 experts match today's chain, no further from float64" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const w = try randomWeights(77);
    defer freeWeights(w);
    const ly = layerWith(fx.layer(21), w);
    for ([_]usize{ 1, 6 }) |rows| try equivalence(gpa, fx, ks, &ly, w, rows);
}

/// `a` and `b` hold the same bytes.
fn sameBytes(rig: *metal.Rig, a: A, b: A) !bool {
    const first = try rig.a.dupe(u8, try rig.bytesOf(&.{a}));
    defer rig.a.free(first);
    return std.mem.eql(u8, first, try rig.bytesOf(&.{b}));
}

test "dsv41 dec ffn_in: the contract's launches write the shipped wrapper's bytes" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ks = try build();
    defer free(ks);
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var ca = kit.Case(FfnA).init(gpa, &launch_a, .{});
    defer ca.deinit();
    try std.testing.expect(try ca.prepare(.{ .rows = 3, .n = 256, .k = 8192 }, .random, 7));
    try ca.run();
    const pa: Dims = .{ .rows = 3, .d = 256 };
    const sa: dsv41.Split = .{ .pre = ca.args[4], .post = ca.args[5], .comb = ca.args[6] };
    const wa: Weights = .{ .wo_w = ca.args[1], .wo_s = ca.args[2], .fn_w = none, .fn_scale = none, .fn_base = none, .norm_w = none, .gate_w = none, .gate_bias = none };
    const a = try launchA(&sc, ks, pa, wa, ca.args[0], ca.args[3], &sa);
    try std.testing.expect(try sameBytes(&ca.rig, a.x1, ca.rig.output(0)));
    try std.testing.expect(try sameBytes(&ca.rig, a.hv, ca.rig.output(1)));
    var cb = kit.Case(FfnB).init(gpa, &launch_b, .{});
    defer cb.deinit();
    try std.testing.expect(try cb.prepare(.{ .rows = 3, .n = 5120, .k = 384 }, .random, 9));
    try cb.run();
    const pb: Dims = .{ .rows = 3 };
    const wb: Weights = .{ .wo_w = none, .wo_s = none, .fn_w = cb.args[2], .fn_scale = cb.args[3], .fn_base = cb.args[4], .norm_w = cb.args[5], .gate_w = cb.args[6], .gate_bias = cb.args[7] };
    const ab: AOut = .{ .x1 = cb.args[0], .hv = cb.args[1], .ctr = cb.args[10], .parts = cb.args[11], .logits = cb.args[12] };
    const b = try launchB(&sc, ks, pb, wb, ab, cb.args[9], cb.args[8]);
    const got = [_]A{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts };
    for (got, 0..) |g, i| try std.testing.expect(try sameBytes(&cb.rig, g, cb.rig.output(i)));
}

// ── ubench ──

const Timing = struct { total: f64, build: f64 };

/// Today's chain or the launch pair, one step a layer's worth of weights from `sets`.
const Bench = struct {
    gpa: std.mem.Allocator,
    rows: usize,
    m: *dsv41.Dsv41Model,
    ks: Kernels,
    sets: []const Weights,
    layers: []const dsv41.Layer,
    x0: A,
    sa0: dsv41.Split,
    eps: A,
    scal: A,
    mode: enum { new, chain, launch_1 },
    prev: A = undefined,
    sa: dsv41.Split = undefined,
    sc: ?dsv41.Scope = null,
    /// Outputs nothing downstream reads, evaluated with the chain's last.
    extra: std.ArrayList(A) = .empty,

    fn deinit(b: *Bench) void {
        if (b.sc) |*sc| sc.deinit();
        b.extra.deinit(b.gpa);
    }

    /// The previous stream, read as the next step's attention output `[R, 8192]`.
    fn attnOut(b: *Bench, sc: *dsv41.Scope) !A {
        const s = sc.s;
        var flat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat, b.prev, &[_]c_int{-1}, 1, s));
        try sc.items.append(sc.a, flat);
        var part = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&part, flat, &[_]c_int{0}, 1, &[_]c_int{ci(b.rows * 8192)}, 1, &[_]c_int{1}, 1, s));
        try sc.items.append(sc.a, part);
        var oa = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&oa, part, &[_]c_int{ ci(b.rows), 8192 }, 2, s));
        try sc.items.append(sc.a, oa);
        return oa;
    }

    fn step(b: *Bench, i: usize) !A {
        if (i == 0) {
            if (b.sc) |*sc| sc.deinit();
            b.sc = dsv41.Scope.init(b.gpa, mlx.gpuStream());
            b.extra.clearRetainingCapacity();
            b.prev = b.x0;
            b.sa = b.sa0;
        }
        const sc = &b.sc.?;
        const oa = try b.attnOut(sc);
        const set = b.sets[i % b.sets.len];
        const p: Dims = .{ .rows = b.rows };
        switch (b.mode) {
            .launch_1 => {
                const a = try launchA(sc, b.ks, p, set, oa, b.prev, &b.sa0);
                b.prev = a.x1;
                return a.x1;
            },
            .new => {
                const out = (try launch(sc, b.ks, p, set, oa, b.prev, &b.sa, b.eps, b.scal)).?;
                try b.extra.appendSlice(b.gpa, &.{ out.idx, out.wts });
                b.prev = out.x1;
                b.sa = out.sf;
                return out.sf.comb;
            },
            .chain => {
                const ly = &b.layers[i % b.layers.len];
                const y = try ly.wo_b.apply(sc, oa);
                const pf = try dsv41.hcExpandPreNorm(sc, b.m, b.prev, y, &b.sa, b.sa.pre, &ly.hc_ffn, ly.ffn_norm);
                const rt = try dsv41.route(sc, b.m, ly, pf.h, none);
                try b.extra.appendSlice(b.gpa, &.{ rt.idx, rt.wts });
                b.prev = pf.x1;
                b.sa = pf.sp;
                return pf.sp.comb;
            },
        }
    }

    /// Microseconds a step of a dependent chain of `n` takes, the graph build apart (medians of 7 after 2 warm-ups, as `decode.chainUs`).
    fn us(b: *Bench, n: usize) !Timing {
        const io = std.Io.Threaded.global_single_threaded.io();
        const iou = @import("../../../sdk/util/io_util.zig");
        var total: [7]f64 = undefined;
        var built: [7]f64 = undefined;
        for (0..2 + total.len) |rep| {
            const t0 = iou.nowUsMonotonic(io);
            var last: A = .{ .ctx = null };
            for (0..n) |i| last = try b.step(i);
            const t1 = iou.nowUsMonotonic(io);
            try b.extra.append(b.gpa, last);
            const vec = mlx.mlx_vector_array_new_data(b.extra.items.ptr, b.extra.items.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_eval(vec));
            const t2 = iou.nowUsMonotonic(io);
            if (rep >= 2) {
                total[rep - 2] = @as(f64, @floatFromInt(t2 - t0)) / @as(f64, @floatFromInt(n));
                built[rep - 2] = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(n));
            }
        }
        std.mem.sort(f64, &total, {}, std.sort.asc(f64));
        std.mem.sort(f64, &built, {}, std.sort.asc(f64));
        return .{ .total = total[total.len / 2], .build = built[built.len / 2] };
    }
};

test "dsv41 dec ffn_in: ubench, R = 1 and 6 against today's chain over 2.3 GB of distinct weights" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!decode.ubenchOn()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const nsets = 48;
    var sets: [nsets]Weights = undefined;
    var layers: [nsets]dsv41.Layer = undefined;
    for (&sets, &layers, 0..) |*w, *l, i| {
        w.* = try randomWeights(1000 + 10 * i);
        l.* = layerWith(fx.layer(21), w.*);
    }
    defer for (sets) |w| freeWeights(w);
    const s = mlx.gpuStream();
    var sc = dsv41.Scope.init(gpa, s);
    defer sc.deinit();
    const eps = try dsv41.hcEps(&sc, fx.m);
    const scal = mlx.mlx_array_new_data(&[_]f32{fx.m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
    try sc.items.append(sc.a, scal);
    for ([_]usize{ 1, 6 }) |rows| {
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa0 = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &fx.layer(21).hc_attn, fx.layer(21).attn_norm)).sp;
        var us: [3]Timing = undefined;
        for (&us, [_]@TypeOf(@as(Bench, undefined).mode){ .new, .chain, .launch_1 }) |*t, mode| {
            var b = Bench{ .gpa = gpa, .rows = rows, .m = fx.m, .ks = ks, .sets = &sets, .layers = &layers, .x0 = x, .sa0 = sa0, .eps = eps, .scal = scal, .mode = mode };
            defer b.deinit();
            t.* = try b.us(nsets);
        }
        decode.report("ffn_in", rows, us[0].total, 49.2e6, us[1].total);
        std.debug.print("[dec-ubench] ffn_in R={d}: graph build {d:.1} us (chain {d:.1}); launch 1 alone {d:.1} us\n", .{ rows, us[0].build, us[1].build, us[2].total });
    }
}

test "dsv41 dec ffn_in: launch 2 split (`--fusion ffnpost3`: stage, main, tail) gives launch 2's bits, every output, R = 1..6 at the release's shapes" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const w = try randomWeights(91);
    defer freeWeights(w);
    const ly = layerWith(fx.layer(21), w);
    for ([_]bool{ false, true }) |release| for (1..7) |rows| {
        const m = fx.m;
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const lw = if (release) &ly else fx.layer(23);
        const ww = if (release) w else weightsOf(lw);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &lw.hc_attn, lw.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = m.cfg.hidden_size, .e = @intCast(mlx.getShape(lw.gate_w)[0]), .top_k = lw.top_k, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = m.cfg.moe_route_norm and lw.top_k > 1 };
        if (!serves(p)) return error.Declined;
        const a = try launchA(&sc, ks, p, ww, oa, x, &sa);
        const b = try launchB(&sc, ks, p, ww, a, eps, scal);
        try dsv41.evalAll(&.{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts });
        const b3 = try launchB3(&sc, ks, p, ww, a, eps, scal);
        const pairs = [_][2]A{ .{ b.h2, b3.h2 }, .{ b.sf.pre, b3.sf.pre }, .{ b.sf.post, b3.sf.post }, .{ b.sf.comb, b3.sf.comb }, .{ b.idx, b3.idx }, .{ b.wts, b3.wts } };
        for (pairs, 0..) |pr, i| {
            var c0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c0);
            var c1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c1);
            const as_u: mlx.mlx_dtype = if (mlx.mlx_array_dtype(pr[0]) == .bfloat16) .uint16 else .uint32;
            try mlx.check(mlx.mlx_view(&c0, pr[0], as_u, mlx.gpuStream()));
            try mlx.check(mlx.mlx_view(&c1, pr[1], as_u, mlx.gpuStream()));
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, c0, c1, false, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(eq));
            var ok: bool = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
            if (!ok) std.debug.print("[dec] ffn_in split: output {d} differs (rows {d}, release {})\n", .{ i, rows, release });
            try std.testing.expect(ok);
        }
        std.debug.print("[dec] ffn_in launch 2 split == launch 2: rows {d}, {s}: all 6 outputs bit-identical\n", .{ rows, if (release) "release weights (384 experts)" else "fixture layer 23" });
    };
}

test "dsv41 dec ffn_in: launch 2 split ubench, R = 1 and 6: today's launch 2 vs stage + main + tail vs the byte floor (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    // distinct copies of the bytes launch 2 reads (gate_w, the mixes' fn), so a cycle of calls reads memory the system
    // cache does not hold
    const n_copies = 24;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(500 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    for ([_]usize{ 1, 6 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const a = try launchA(&sc, ks, p, ws[0], oa, x, &sa);
        try dsv41.evalAll(&.{ a.x1, a.hv });
        // the calls chained (x1 + 0 x the previous call's weights): one evaluation, each call after the last (they share
        // launch 2's scratch), three tiny ops between calls in both arms; best of 4 cycles over the distinct copies
        var us: [2]f64 = undefined;
        for (0..2) |arm| {
            var best: f64 = std.math.inf(f64);
            for (0..5) |rep_| {
                var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
                defer s2.deinit();
                var prev: A = none;
                for (ws) |w| {
                    var ai = a;
                    if (prev.ctx != null) ai.x1 = try s2.add(a.x1, try s2.astype(try s2.mul(try s2.sum(try s2.sum(prev, -1, false), 0, false), try s2.f(0)), act));
                    const b = if (arm == 0) try launchB(&s2, ks, p, w, ai, eps, scal) else try launchB3(&s2, ks, p, w, ai, eps, scal);
                    prev = b.wts;
                }
                const t0 = std.Io.Timestamp.now(std.testing.io, .boot);
                try dsv41.evalAll(&.{prev});
                const dt = @as(f64, @floatFromInt(t0.untilNow(std.testing.io, .boot).nanoseconds)) / 1e3 / n_copies;
                if (rep_ > 0) best = @min(best, dt);
            }
            us[arm] = best;
        }
        // the split's three launches alone, each chained to its own previous call the same way
        var part_us: [3]f64 = undefined;
        {
            const targs = bTargs(p);
            const rg = rowsTg(p);
            var s1 = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer s1.deinit();
            const b0 = try launchB3(&s1, ks, p, ws[0], a, eps, scal);
            const mo0 = try run(2, &s1, ks.m, &.{ a.x1, ws[0].fn_w, b0.h2, ws[0].gate_w }, .{ .{ .shape = &.{ci(partsLen(p))}, .dt = .float32 }, .{ .shape = &.{ ci(p.rows), ci(p.e) }, .dt = .float32 } }, gridB(p), b_threads, &targs);
            try dsv41.evalAll(&.{ b0.wts, mo0[0], mo0[1] });
            for (0..3) |which| {
                var best: f64 = std.math.inf(f64);
                for (0..5) |rep_| {
                    var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
                    defer s2.deinit();
                    var prev: A = none;
                    for (ws) |w| {
                        const z = if (prev.ctx != null) try s2.mul(try s2.sum(try s2.sum(try s2.astype(try s2.reshape(prev, &.{ ci(p.rows), -1 }), .float32), -1, false), 0, false), try s2.f(0)) else try s2.f(0);
                        prev = switch (which) {
                            0 => (try run(1, &s2, ks.s, &.{ try s2.add(a.hv, try s2.astype(z, act)), w.norm_w, eps }, .{.{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act }}, (p.rows + rg - 1) / rg * b_threads, b_threads, &targs))[0],
                            1 => (try run(2, &s2, ks.m, &.{ try s2.add(a.x1, try s2.astype(z, act)), w.fn_w, b0.h2, w.gate_w }, .{ .{ .shape = &.{ci(partsLen(p))}, .dt = .float32 }, .{ .shape = &.{ ci(p.rows), ci(p.e) }, .dt = .float32 } }, gridB(p), b_threads, &targs))[1],
                            else => (try run(5, &s2, ks.t, &.{ try s2.add(mo0[0], z), mo0[1], w.fn_scale, w.fn_base, w.gate_bias, scal, eps }, .{ .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 }, .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 }, .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 }, .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 }, .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 } }, b_threads, b_threads, &targs))[4],
                        };
                    }
                    const t0 = std.Io.Timestamp.now(std.testing.io, .boot);
                    try dsv41.evalAll(&.{prev});
                    const dt = @as(f64, @floatFromInt(t0.untilNow(std.testing.io, .boot).nanoseconds)) / 1e3 / n_copies;
                    if (rep_ > 0) best = @min(best, dt);
                }
                part_us[which] = best;
            }
        }
        std.debug.print("[dec] ffn_in launch 2 split parts R {d}: stage {d:.1} us, main {d:.1} us, tail {d:.1} us (each chained alone, incl. ~3 small ops a call)\n", .{ rows, part_us[0], part_us[1], part_us[2] });
        const bytes: f64 = 384.0 * 5120 * 2 + 24.0 * 4 * 5120 * 4 + 5120 * 2 * 2;
        std.debug.print("[dec] ffn_in launch 2 ubench R {d}: today {d:.1} us, split {d:.1} us (today / split {d:.2}x), 24 chained calls; bytes {d:.2} MB: floor {d:.1} us on the M4 Pro (245 GB/s), {d:.1} us on the M5 Ultra\n", .{ rows, us[0], us[1], us[0] / us[1], bytes / 1e6, bytes / 0.245e6, bytes / decode.stream_bytes_per_us });
    }
}

/// Timing-only ablations of launch 2 (the ubench below): ABLATE 1 stops every threadgroup before the device fence and
/// the last-threadgroup tail, 2 runs the router threadgroups alone, 3 the mix threadgroups alone. Wrong outputs.
const ABL_SOURCE = blk: {
    @setEvalBranchQuota(1_000_000);
    const fence = "atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);\nthreadgroup_barrier(metal::mem_flags::mem_device);";
    const split = "if (is_mix) {\n  const int d";
    const src: []const u8 = B_SOURCE;
    const i = std.mem.indexOf(u8, src, fence).?;
    const j = std.mem.indexOf(u8, src, split).?;
    break :blk src[0..j] ++ "if (ABLATE == 2 && is_mix) return;\nif (ABLATE == 3 && !is_mix) return;\n" ++ src[j..i] ++ "if (ABLATE >= 1) return;\n" ++ src[i..] ++ "\x00";
};

test "dsv41 dec ffn_in: launch 2 ablation ubench, R = 1 and 6: where today's launch 2 spends its time (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const kab = try dsv41.buildKernel("dsv41_dec_ffn_in_post_ablate", &B_INS, &B_OUTS, @ptrCast(ABL_SOURCE.ptr), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kab);
    const n_copies = 24;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(700 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    for ([_]usize{ 1, 6 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const a = try launchA(&sc, ks, p, ws[0], oa, x, &sa);
        try dsv41.evalAll(&.{ a.x1, a.hv });
        var us: [5]f64 = undefined;
        // arm 0: today's kernel; 1-3: the ablations; 4: the chain's three small ops alone (the overhead in every arm)
        for (0..5) |arm| {
            var best: f64 = std.math.inf(f64);
            for (0..5) |rep_| {
                var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
                defer s2.deinit();
                var prev: A = none;
                for (ws) |w| {
                    var ai = a;
                    if (prev.ctx != null) ai.x1 = try s2.add(a.x1, try s2.astype(try s2.mul(try s2.sum(try s2.sum(prev, -1, false), 0, false), try s2.f(0)), act));
                    if (arm == 4) {
                        prev = try s2.reshape(try s2.astype(try s2.slice(try s2.reshape(ai.x1, &.{-1}), 0, 0, rows * p.top_k), .float32), &.{ ci(rows), ci(p.top_k) });
                        continue;
                    }
                    const kern = if (arm == 0) ks.b else kab;
                    var targs: [11]TArg = undefined;
                    const bt = bTargs(p);
                    for (bt, 0..) |t, k| targs[k] = t;
                    targs[10] = .{ .name = "ABLATE", .v = arm };
                    const b = try run(6, &s2, kern, &.{ ai.x1, ai.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, ai.ctr, ai.parts, ai.logits }, .{
                        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
                        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
                        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
                        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
                        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
                        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
                    }, gridB(p), b_threads, if (arm == 0) targs[0..10] else targs[0..11]);
                    prev = b[5];
                }
                const t0 = std.Io.Timestamp.now(std.testing.io, .boot);
                try dsv41.evalAll(&.{prev});
                const dt = @as(f64, @floatFromInt(t0.untilNow(std.testing.io, .boot).nanoseconds)) / 1e3 / n_copies;
                if (rep_ > 0) best = @min(best, dt);
            }
            us[arm] = best;
        }
        std.debug.print("[dec] ffn_in launch 2 ablation R {d}: today {d:.1} us; without the fence and tail {d:.1}; routers alone (to the tail) {d:.1}; mixes alone {d:.1}; the chain's small ops alone {d:.1} us\n", .{ rows, us[0], us[1], us[2], us[3], us[4] });
    }
}

/// Launch 2's six outputs against `b3`'s, byte for byte.
fn expectSameOut(b: BOut, b3: BOut) !bool {
    const pairs = [_][2]A{ .{ b.h2, b3.h2 }, .{ b.sf.pre, b3.sf.pre }, .{ b.sf.post, b3.sf.post }, .{ b.sf.comb, b3.sf.comb }, .{ b.idx, b3.idx }, .{ b.wts, b3.wts } };
    for (pairs) |pr| {
        var c0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c0);
        var c1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c1);
        const as_u: mlx.mlx_dtype = if (mlx.mlx_array_dtype(pr[0]) == .bfloat16) .uint16 else .uint32;
        try mlx.check(mlx.mlx_view(&c0, pr[0], as_u, mlx.gpuStream()));
        try mlx.check(mlx.mlx_view(&c1, pr[1], as_u, mlx.gpuStream()));
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, c0, c1, false, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(eq));
        var ok: bool = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
        if (!ok) return false;
    }
    return true;
}

test "dsv41 dec ffn_in: launch 2 with routers6 (`--fusion routers6`: h2 made where read, one row group) gives launch 2's bits, every output, R = 1..6" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const w = try randomWeights(97);
    defer freeWeights(w);
    const ly = layerWith(fx.layer(21), w);
    for ([_]bool{ false, true }) |release| for (1..7) |rows| {
        const m = fx.m;
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const lw = if (release) &ly else fx.layer(23);
        const ww = if (release) w else weightsOf(lw);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &lw.hc_attn, lw.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = m.cfg.hidden_size, .e = @intCast(mlx.getShape(lw.gate_w)[0]), .top_k = lw.top_k, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = m.cfg.moe_route_norm and lw.top_k > 1 };
        if (!serves(p)) return error.Declined;
        const a = try launchA(&sc, ks, p, ww, oa, x, &sa);
        const b = try launchB(&sc, ks, p, ww, a, eps, scal);
        try dsv41.evalAll(&.{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts });
        // launch 2 again on fresh scratch, then the variant: each on a launch 1 of its own (the counters restart)
        const a2 = try launchA(&sc, ks, p, ww, oa, x, &sa);
        const b6 = try launchBr6(&sc, ks, p, ww, a2, eps, scal);
        const ok = try expectSameOut(b, b6);
        std.debug.print("[dec] ffn_in launch 2 routers6 == launch 2: rows {d}, {s}: {s}\n", .{ rows, if (release) "release weights (384 experts)" else "fixture layer 23", if (ok) "all 6 outputs bit-identical" else "DIFFER" });
        try std.testing.expect(ok);
    };
}

test "dsv41 dec ffn_in: launch 2 GPU-time ubench (profile builds: the call's own command buffers), today vs routers6 vs split, R = 1..6, plus a 1-element op's cost (DSV41_DEC_UBENCH)" {
    const census = @import("../census.zig");
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn() or !census.enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const n_copies = 12;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(900 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    var tag: u64 = 1000;
    // a lone 1-element add: what a command buffer with one tiny dispatch costs on the GPU
    var tiny: [n_copies]f64 = undefined;
    {
        var seg: census.Segment = .{ .tag = 0, .kind = "tiny", .rows = 1, .rep = 0 };
        for (&tiny) |*t| {
            var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer s2.deinit();
            const one = try s2.f(1);
            tag += 1;
            seg.tag = tag;
            try census.begin(mlx.gpuStream(), &seg);
            try dsv41.evalAll(&.{try s2.add(one, one)});
            census.end(&seg);
            t.* = census.gpuSpanUs(tag) orelse -1;
        }
        std.mem.sort(f64, &tiny, {}, std.sort.asc(f64));
    }
    for (1..7) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        var med: [3]f64 = undefined;
        for (0..3) |arm| {
            var ts: [3 * n_copies]f64 = undefined;
            var n: usize = 0;
            for (0..4) |rep_| for (ws) |w| {
                var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
                defer s2.deinit();
                // launch 1 first, evaluated outside the timed buffers
                const a = try launchA(&s2, ks, p, w, oa, x, &sa);
                try dsv41.evalAll(&.{ a.x1, a.hv, a.ctr });
                tag += 1;
                var seg: census.Segment = .{ .tag = tag, .kind = "b", .rows = rows, .rep = rep_ };
                try census.begin(mlx.gpuStream(), &seg);
                const b = switch (arm) {
                    0 => try launchB(&s2, ks, p, w, a, eps, scal),
                    1 => try launchBr6(&s2, ks, p, w, a, eps, scal),
                    else => try launchB3(&s2, ks, p, w, a, eps, scal),
                };
                try dsv41.evalAll(&.{ b.h2, b.wts, b.sf.comb });
                census.end(&seg);
                if (rep_ > 0) {
                    ts[n] = census.gpuSpanUs(tag) orelse -1;
                    n += 1;
                }
            };
            std.mem.sort(f64, ts[0..n], {}, std.sort.asc(f64));
            med[arm] = ts[n / 2];
        }
        const bytes: f64 = 384.0 * 5120 * 2 + 24.0 * 4 * 5120 * 4 + 5120 * 2 * 2;
        std.debug.print("[dec] ffn_in launch 2 GPU time R {d}: today {d:.1} us, routers6 {d:.1} us ({d:.2}x), split {d:.1} us ({d:.2}x); a lone tiny op's buffer {d:.1} us; byte floor {d:.1} us here at 245 GB/s, {d:.1} us on the M5 Ultra\n", .{ rows, med[0], med[1], med[0] / med[1], med[2], med[0] / med[2], tiny[n_copies / 2], bytes / 0.245e6, bytes / decode.stream_bytes_per_us });
    }
}

/// Timing-only per-phase ablations of launch 2 (the GPU-time ablation below), as bits of ABL. Wrong outputs.
/// 1: every threadgroup stops before the device fence (no counter, no tail); 2: the mix threadgroups stop at once;
/// 4: the router threadgroups stop at once; 8: no rms pass over hv in the router threadgroups; 16: no h2 pass (the dot
/// reads whatever the threadgroup copy holds); 32: every threadgroup stops at once (the launch alone); 64: the fence
/// and the counter, but no last-threadgroup work; 128: the router tail loads the scores but takes no top K; 256: the
/// mix tail reduces the slices but runs no Sinkhorn split.
const ABL2_SOURCE = ablated(B_SOURCE);
/// ffnr1 / ffnfast with the same ablation bits (ffnr1's parallel top K has no bit 128).
const ABL2_R1_SOURCE = ablated(R1_SOURCE);

fn ablated(comptime src: []const u8) []const u8 {
    @setEvalBranchQuota(1_000_000);
    const anchors = [_][]const u8{
        "if (is_mix) {\n  const int d",
        "  for (int j = 0; j < 3; ++j) {\n    const int q = tid + 256 * j;\n    if (q < NCH) for",
        "  for (int j = 0; j < 3; ++j) {\n    const int q = tid + 256 * j;\n    if (q < NCH) {",
        "atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);\nthreadgroup_barrier(metal::mem_flags::mem_device);",
        "if (!last) return;",
        "  if (sg == 0 && lane < 4 * R) {",
        "  if (sg < R) {",
    };
    const adds = [_][]const u8{
        "if ((ABL & 32) != 0) return;\nif ((ABL & 2) != 0 && is_mix) return;\nif ((ABL & 4) != 0 && !is_mix) return;\n",
        "  if ((ABL & 8) == 0)\n",
        "  if ((ABL & 16) == 0)\n",
        "if ((ABL & 1) != 0) return;\n",
        "if ((ABL & 64) != 0) return;\n",
        "  if ((ABL & 256) == 0)\n",
        "  if ((ABL & 128) == 0)\n",
    };
    var out: []const u8 = "";
    var at: usize = 0;
    for (anchors, adds) |an, ad| {
        const i = at + std.mem.indexOf(u8, src[at..], an).?;
        out = out ++ src[at..i] ++ ad;
        at = i;
    }
    return out ++ src[at..] ++ "\x00";
}

/// Median GPU time (us, the call's own command buffers on the census timeline) of `kern` as launch 2 over `ws`, 3 reps
/// after a warm one; launch 1 runs untimed before each call.
fn gpuMedB(gpa: std.mem.Allocator, ks: Kernels, kern: mlx.mlx_fast_metal_kernel, p: Dims, ws: []const Weights, oa: A, x: A, sa: *const dsv41.Split, eps: A, scal: A, grid: usize, targs: []const TArg, tag: *u64) !f64 {
    const census = @import("../census.zig");
    var ts: [64]f64 = undefined;
    var n: usize = 0;
    for (0..4) |rep_| for (ws) |w| {
        var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer s2.deinit();
        const a = try launchA(&s2, ks, p, w, oa, x, sa);
        try dsv41.evalAll(&.{ a.x1, a.hv, a.ctr });
        tag.* += 1;
        var seg: census.Segment = .{ .tag = tag.*, .kind = "b", .rows = p.rows, .rep = rep_ };
        try census.begin(mlx.gpuStream(), &seg);
        const b = try run(6, &s2, kern, &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
            .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
            .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
            .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
            .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
            .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
            .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
        }, grid, b_threads, targs);
        try dsv41.evalAll(&.{ b[0], b[5], b[3] });
        census.end(&seg);
        if (rep_ > 0 and n < ts.len) {
            ts[n] = census.gpuSpanUs(tag.*) orelse -1;
            n += 1;
        }
    };
    std.mem.sort(f64, ts[0..n], {}, std.sort.asc(f64));
    return ts[n / 2];
}

test "dsv41 dec ffn_in: launch 2 GPU-time per-phase ablation (profile builds), R = 1..6: launch alone, routers / mixes with and without tails, rms, h2, top K, Sinkhorn (DSV41_DEC_UBENCH)" {
    const census = @import("../census.zig");
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn() or !census.enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const kab = try dsv41.buildKernel("dsv41_dec_ffn_in_post_abl2", &B_INS, &B_OUTS, @ptrCast(ABL2_SOURCE.ptr), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kab);
    const n_copies = 12;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(1300 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    var tag: u64 = 50_000;
    const arms = [_]struct { abl: usize, name: []const u8 }{
        .{ .abl = 0, .name = "today" },
        .{ .abl = 32, .name = "launch alone (all return)" },
        .{ .abl = 1, .name = "no fence/tail" },
        .{ .abl = 64, .name = "fence+counter, no tail work" },
        .{ .abl = 128, .name = "no top K" },
        .{ .abl = 256, .name = "no Sinkhorn" },
        .{ .abl = 2, .name = "routers alone" },
        .{ .abl = 2 | 1, .name = "routers alone, no fence/tail" },
        .{ .abl = 2 | 128, .name = "routers alone, no top K" },
        .{ .abl = 2 | 1 | 8, .name = "routers, no tail, no rms" },
        .{ .abl = 2 | 1 | 16, .name = "routers, no tail, no h2" },
        .{ .abl = 2 | 1 | 8 | 16, .name = "routers, no tail, gate dot only" },
        .{ .abl = 4, .name = "mixes alone" },
        .{ .abl = 4 | 1, .name = "mixes alone, no fence/tail" },
        .{ .abl = 4 | 256, .name = "mixes alone, no Sinkhorn" },
    };
    for (1..7) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        for (arms) |arm| {
            var targs: [11]TArg = undefined;
            for (bTargs(p), 0..) |t, k| targs[k] = t;
            targs[10] = .{ .name = "ABL", .v = arm.abl };
            const us = if (arm.abl == 0)
                try gpuMedB(gpa, ks, ks.b, p, &ws, oa, x, &sa, eps, scal, gridB(p), targs[0..10], &tag)
            else
                try gpuMedB(gpa, ks, kab, p, &ws, oa, x, &sa, eps, scal, gridB(p), &targs, &tag);
            std.debug.print("[dec] ffn_in launch 2 GPU ablation R {d}: {s}: {d:.1} us\n", .{ rows, arm.name, us });
        }
    }
}

test "dsv41 dec ffn_in: launch 2 with ffnr1 (`--fusion ffnr1`: hv once, tail constants early, top K on every simdgroup) gives launch 2's bits, every output, R = 1..6" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    for ([_]u64{ 97, 1201 }) |seed| {
        const w = try randomWeights(seed);
        defer freeWeights(w);
        const ly = layerWith(fx.layer(21), w);
        for ([_]bool{ false, true }) |release| for (1..7) |rows| {
            if (!release and seed != 97) continue;
            const m = fx.m;
            var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer sc.deinit();
            const lw = if (release) &ly else fx.layer(23);
            const ww = if (release) w else weightsOf(lw);
            const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
            defer _ = mlx.mlx_array_free(oa);
            const x = try fx.stream(rows);
            defer _ = mlx.mlx_array_free(x);
            const cpre = try fx.cpre(rows);
            defer _ = mlx.mlx_array_free(cpre);
            const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &lw.hc_attn, lw.attn_norm)).sp;
            const eps = try dsv41.hcEps(&sc, m);
            const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
            try sc.items.append(sc.a, scal);
            const p: Dims = .{ .rows = rows, .d = m.cfg.hidden_size, .e = @intCast(mlx.getShape(lw.gate_w)[0]), .top_k = lw.top_k, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = m.cfg.moe_route_norm and lw.top_k > 1 };
            if (!serves(p)) return error.Declined;
            const a = try launchA(&sc, ks, p, ww, oa, x, &sa);
            const b = try launchB(&sc, ks, p, ww, a, eps, scal);
            try dsv41.evalAll(&.{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts });
            // the variant on a launch 1 of its own (the counters restart)
            const a2 = try launchA(&sc, ks, p, ww, oa, x, &sa);
            const b1 = try launchBr1(&sc, ks, p, ww, a2, eps, scal);
            const ok = try expectSameOut(b, b1);
            std.debug.print("[dec] ffn_in launch 2 ffnr1 == launch 2: rows {d}, {s} (seed {d}): {s}\n", .{ rows, if (release) "release weights (384 experts)" else "fixture layer 23", seed, if (ok) "all 6 outputs bit-identical" else "DIFFER" });
            try std.testing.expect(ok);
        };
    }
}

test "dsv41 dec ffn_in: ffnr1's top K on ties: equal biased scores pick the lowest expert first, as launch 2" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    var w = try randomWeights(4242);
    defer freeWeights(w);
    // gate rows repeated in blocks of 7 experts that straddle the chunks: experts in a block score the same; a bias of
    // equal values over blocks makes ties across chunks and lanes; some bias values -0.0 vs 0.0
    {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var gidx: [384]i32 = undefined;
        for (&gidx, 0..) |*g, i| g.* = @intCast((i / 7) * 7 % 384);
        const gi = mlx.mlx_array_new_data(&gidx, &[_]c_int{384}, 1, .int32);
        try sc.items.append(sc.a, gi);
        var tk = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_take_axis(&tk, w.gate_w, gi, 0, mlx.gpuStream()));
        try dsv41.evalAll(&.{tk});
        _ = mlx.mlx_array_free(w.gate_w);
        w.gate_w = tk;
        var bias: [384]f32 = undefined;
        for (&bias, 0..) |*b, i| b.* = if (i % 3 == 0) -0.0 else if (i % 3 == 1) 0.0 else 0.25;
        const bb = mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32);
        _ = mlx.mlx_array_free(w.gate_bias);
        w.gate_bias = bb;
    }
    const m = fx.m;
    for (1..7) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), w);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const a = try launchA(&sc, ks, p, w, oa, x, &sa);
        const b = try launchB(&sc, ks, p, w, a, eps, scal);
        try dsv41.evalAll(&.{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts });
        const a2 = try launchA(&sc, ks, p, w, oa, x, &sa);
        const b1 = try launchBr1(&sc, ks, p, w, a2, eps, scal);
        const ok = try expectSameOut(b, b1);
        // the picks must hold ties (a block's experts score alike): count distinct weights among a row's picks
        try mlx.check(mlx.mlx_array_eval(b.wts));
        var host: [36]f32 = undefined;
        @memcpy(host[0 .. rows * 6], (mlx.mlx_array_data_float32(b.wts) orelse return error.NoData)[0 .. rows * 6]);
        var ties: usize = 0;
        for (0..rows) |r| for (0..5) |t| {
            if (host[r * 6 + t] == host[r * 6 + t + 1]) ties += 1;
        };
        std.debug.print("[dec] ffn_in ffnr1 ties: rows {d}: {d} tied neighbouring picks; {s}\n", .{ rows, ties, if (ok) "all 6 outputs bit-identical" else "DIFFER" });
        try std.testing.expect(ok);
        try std.testing.expect(ties > 0);
    }
}

/// Median GPU times (us) of several launch-2 kernels, interleaved call by call over `ws` (4 rounds, the first warm).
fn gpuMedArms(gpa: std.mem.Allocator, ks: Kernels, comptime n: usize, kerns: [n]mlx.mlx_fast_metal_kernel, grids: [n]usize, targs: [n][]const TArg, p: Dims, ws: []const Weights, oa: A, x: A, sa: *const dsv41.Split, eps: A, scal: A, tag: *u64) ![n]f64 {
    const census = @import("../census.zig");
    var ts: [n][64]f64 = undefined;
    var cnt: usize = 0;
    for (0..4) |rep_| for (ws, 0..) |w, wi| {
        for (0..n) |order| {
            const arm = if (n == 2) (order + wi + rep_) % n else order;
            var s2 = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer s2.deinit();
            const a = try launchA(&s2, ks, p, w, oa, x, sa);
            try dsv41.evalAll(&.{ a.x1, a.hv, a.ctr });
            tag.* += 1;
            var seg: census.Segment = .{ .tag = tag.*, .kind = "b", .rows = p.rows, .rep = rep_ };
            try census.begin(mlx.gpuStream(), &seg);
            const b = try run(6, &s2, kerns[arm], &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
                .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
                .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
                .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
                .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
                .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
                .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
            }, grids[arm], b_threads, targs[arm]);
            try dsv41.evalAll(&.{ b[0], b[5], b[3] });
            census.end(&seg);
            if (rep_ > 0 and cnt < 64) ts[arm][cnt] = census.gpuSpanUs(tag.*) orelse return error.MissingGpuTimestamp;
        }
        if (rep_ > 0 and cnt < 64) cnt += 1;
    };
    var med: [n]f64 = undefined;
    for (0..n) |arm| {
        std.mem.sort(f64, ts[arm][0..cnt], {}, std.sort.asc(f64));
        med[arm] = ts[arm][cnt / 2];
    }
    return med;
}

test "dsv41 dec ffn_in: launch 2 GPU-time ubench (profile builds), today vs ffnr1 vs routers6 vs ffnfast, R = 1..6, calls interleaved (DSV41_DEC_UBENCH)" {
    const census = @import("../census.zig");
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn() or !census.enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const n_copies = 12;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(1700 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    var tag: u64 = 200_000;
    for (1..7) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const bt = bTargs(p);
        var t6 = bTargs(p);
        for (&t6) |*t| if (std.mem.eql(u8, std.mem.span(t.name), "RG")) {
            t.v = p.rows;
        };
        const v0 = r1Targs(p, 0);
        const v4 = r1Targs(p, 4);
        const v5 = r1Targs(p, 5);
        const v6 = r1Targs(p, 6);
        const v7 = r1Targs(p, 7);
        const g = gridB(p);
        const vr = r1Targs(p, r1Parts(rows));
        const vf = r1Targs(p, r1Parts(rows) | fast_bit);
        const vc = r1Targs(p, r1Parts(rows) | fast_bit | chains_bit);
        const med = try gpuMedArms(gpa, ks, 10, .{ ks.b, ks.r1, ks.r6, ks.r1, ks.r1, ks.r1, ks.r1, ks.r1, ks.r1, ks.r1 }, .{ g, g, (slices(p) + routerGroups(p)) * b_threads, g, g, g, g, g, g, g }, .{ &bt, &vr, &t6, &v0, &v4, &v5, &v6, &v7, &vf, &vc }, p, &ws, oa, x, &sa, eps, scal, &tag);
        std.debug.print("[dec] ffn_in launch 2 GPU time (interleaved) R {d}: today {d:.1} us, ffnr1 {d:.1} us ({d:.2}x), routers6 {d:.1} us ({d:.2}x), ffnfast {d:.1} us ({d:.2}x), ffnfast+chains {d:.1} us; ffnr1 parts (V): 0 {d:.1}, 4 {d:.1}, 5 {d:.1}, 6 {d:.1}, 7 {d:.1} us\n", .{ rows, med[0], med[1], med[0] / med[1], med[2], med[0] / med[2], med[8], med[0] / med[8], med[9], med[3], med[4], med[5], med[6], med[7] });
    }
}

/// `x` as f32 on the host (any float dtype).
fn hostF32(gpa: std.mem.Allocator, x: A) ![]f32 {
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_astype(&y, x, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(y));
    const n = mlx.mlx_array_size(y);
    return gpa.dupe(f32, (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..n]);
}

fn hostU32(gpa: std.mem.Allocator, x: A) ![]u32 {
    try mlx.check(mlx.mlx_array_eval(x));
    return gpa.dupe(u32, (mlx.mlx_array_data_uint32(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)]);
}

test "dsv41 dec ffn_in: ffnfast (`--fusion ffnfast`, rounding-level) stays close to launch 2: max abs / rel diff of h2, pre, post, comb, wts and how often the top-K picks differ, R = 1..6" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const names = [_][]const u8{ "h2", "pre", "post", "comb", "wts" };
    // totals over every case: max abs, max rel (|d| / max(|ref|, 1e-6)), rows with any different pick, picks not in
    // launch 2's set, rows compared
    var tot_abs: [5]f64 = @splat(0);
    var tot_rel: [5]f64 = @splat(0);
    var rows_diff: usize = 0;
    var order_diff: usize = 0;
    var picks_out: usize = 0;
    var rows_all: usize = 0;
    const seeds = [_]u64{ 97, 1201, 3301, 4409, 5507, 6619, 7723, 8831 };
    for ([_]bool{ false, true }) |release| for (seeds, 0..) |seed, si| {
        if (!release and si >= 2) continue;
        const w = try randomWeights(seed);
        defer freeWeights(w);
        const ly = layerWith(fx.layer(21), w);
        for (1..7) |rows| {
            const m = fx.m;
            var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer sc.deinit();
            const lw = if (release) &ly else fx.layer(23);
            const ww = if (release) w else weightsOf(lw);
            const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
            defer _ = mlx.mlx_array_free(oa);
            const x = try fx.stream(rows);
            defer _ = mlx.mlx_array_free(x);
            const cpre = try fx.cpre(rows);
            defer _ = mlx.mlx_array_free(cpre);
            const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &lw.hc_attn, lw.attn_norm)).sp;
            const eps = try dsv41.hcEps(&sc, m);
            const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
            try sc.items.append(sc.a, scal);
            const p: Dims = .{ .rows = rows, .d = m.cfg.hidden_size, .e = @intCast(mlx.getShape(lw.gate_w)[0]), .top_k = lw.top_k, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = m.cfg.moe_route_norm and lw.top_k > 1 };
            if (!serves(p)) return error.Declined;
            const a = try launchA(&sc, ks, p, ww, oa, x, &sa);
            const b = try launchB(&sc, ks, p, ww, a, eps, scal);
            try dsv41.evalAll(&.{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.idx, b.wts });
            const a2 = try launchA(&sc, ks, p, ww, oa, x, &sa);
            const bq = try launchBfast(&sc, ks, p, ww, a2, eps, scal);
            try dsv41.evalAll(&.{ bq.h2, bq.sf.pre, bq.sf.post, bq.sf.comb, bq.idx, bq.wts });
            const ia = try hostU32(gpa, b.idx);
            defer gpa.free(ia);
            const ib = try hostU32(gpa, bq.idx);
            defer gpa.free(ib);
            const k = p.top_k;
            // rows whose picks are the same in the same order: their wts compare
            var same_row: [8]bool = @splat(false);
            for (0..rows) |r| {
                rows_all += 1;
                same_row[r] = std.mem.eql(u32, ia[r * k ..][0..k], ib[r * k ..][0..k]);
                if (!same_row[r]) {
                    rows_diff += 1;
                    var outside: usize = 0;
                    for (ib[r * k ..][0..k]) |e| {
                        if (std.mem.indexOfScalar(u32, ia[r * k ..][0..k], e) == null) outside += 1;
                    }
                    if (outside == 0) order_diff += 1;
                    picks_out += outside;
                }
            }
            const pa = [_]A{ b.h2, b.sf.pre, b.sf.post, b.sf.comb, b.wts };
            const pb = [_]A{ bq.h2, bq.sf.pre, bq.sf.post, bq.sf.comb, bq.wts };
            for (0..5) |o| {
                const va = try hostF32(gpa, pa[o]);
                defer gpa.free(va);
                const vb = try hostF32(gpa, pb[o]);
                defer gpa.free(vb);
                const per = va.len / rows;
                for (va, vb, 0..) |ua, v, i| {
                    if (o == 4 and !same_row[i / per]) continue;
                    const d = @abs(@as(f64, ua) - v);
                    tot_abs[o] = @max(tot_abs[o], d);
                    tot_rel[o] = @max(tot_rel[o], d / @max(@abs(@as(f64, ua)), 1e-6));
                }
            }
        }
    };
    for (names, 0..) |nm, o| std.debug.print("[dec] ffn_in ffnfast vs launch 2: {s}: max abs {e:.3}, max rel {e:.3}\n", .{ nm, tot_abs[o], tot_rel[o] });
    std.debug.print("[dec] ffn_in ffnfast vs launch 2: top-{d} picks differ in {d} of {d} rows ({d} only in order), {d} picks outside launch 2's set\n", .{ 6, rows_diff, rows_all, order_diff, picks_out });
    // loose guards (rounding-level): bf16 h2 within a couple of ulps, the split and weights within 1e-3 relative
    try std.testing.expect(tot_rel[0] < 0.02);
    for (1..5) |o| try std.testing.expect(tot_rel[o] < 1e-3);
    try std.testing.expect(rows_diff * 10 <= rows_all);
}

test "dsv41 dec ffn_in: GPU-time halves of today / ffnr1 / ffnfast, R = 1..6: routers alone, mixes alone, mixes without the Sinkhorn split (DSV41_DEC_UBENCH)" {
    const census = @import("../census.zig");
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn() or !census.enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const kab = try dsv41.buildKernel("dsv41_dec_ffn_in_post_abl2", &B_INS, &B_OUTS, @ptrCast(ABL2_SOURCE.ptr), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kab);
    const kab1 = try dsv41.buildKernel("dsv41_dec_ffn_post_r1_abl2", &B_INS, &B_OUTS, @ptrCast(ABL2_R1_SOURCE.ptr), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kab1);
    const n_copies = 12;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(2300 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    var tag: u64 = 400_000;
    for (1..7) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const g = gridB(p);
        // [kernel today / ffnr1 / ffnfast][routers alone, mixes alone, mixes without Sinkhorn]
        var tg: [9][12]TArg = undefined;
        const abls = [_]usize{ 2, 4, 4 | 256 };
        for (0..3) |kk| for (abls, 0..) |ab, j| {
            const t = &tg[kk * 3 + j];
            for (bTargs(p), 0..) |b_, q| t[q] = b_;
            t[10] = .{ .name = "ABL", .v = ab };
            t[11] = .{ .name = "V", .v = if (kk == 1) r1Parts(rows) else r1Parts(rows) | fast_bit };
        };
        const tsl = [9][]const TArg{ tg[0][0..11], tg[1][0..11], tg[2][0..11], &tg[3], &tg[4], &tg[5], &tg[6], &tg[7], &tg[8] };
        const med = try gpuMedArms(gpa, ks, 9, .{ kab, kab, kab, kab1, kab1, kab1, kab1, kab1, kab1 }, @splat(g), tsl, p, &ws, oa, x, &sa, eps, scal, &tag);
        std.debug.print("[dec] ffn_in halves R {d} (us): routers alone today {d:.1} / ffnr1 {d:.1} / ffnfast {d:.1}; mixes alone {d:.1} / {d:.1} / {d:.1}; mixes without Sinkhorn {d:.1} / {d:.1} / {d:.1}\n", .{ rows, med[0], med[3], med[6], med[1], med[4], med[7], med[2], med[5], med[8] });
    }
}

test "attn-proj-fast: wo_b matches the served expanded stream, collapse and counters at R=1..8 (wide verify)" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const env = @import("../../../env.zig");
    const stock = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, null);
    defer stock.restore();
    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ly = fx.layer(21);
    const ks = try build();
    defer free(ks);
    var rig = metal.Rig.init(gpa);
    defer rig.deinit();
    for (1..9) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const oa = try sc.keep(try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1));
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const p: Dims = .{ .rows = rows };
        if (rows <= 6) try std.testing.expectEqual(aTile(p, .m5), aTile(p, .m5_wide)) else {
            try std.testing.expect(!aTile(p, .m5).stream);
            try std.testing.expect(aTile(p, .m5_wide).stream);
        }
        const ref = try launchA(&sc, ks, p, weightsOf(ly), oa, x, &sa);
        for ([_][*:0]const u8{ "1", "2", "3", "4", "5" }) |mode| {
            const old = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, mode);
            defer old.restore();
            const got = try launchA(&sc, ks, p, weightsOf(ly), oa, x, &sa);
            for ([_]A{ got.x1, got.hv, got.ctr }, [_]A{ ref.x1, ref.hv, ref.ctr }) |g, w|
                try std.testing.expect(try sameBytes(&rig, g, w));
        }
    }
}

test "attn-proj-fast: wo_b isolated ubench" {
    try benchWoB(1, 6, &.{ "off", "1", "2", "3" });
}

test "wide verify attn-proj-fast: wo_b isolated ubench" {
    try benchWoB(7, 8, &.{ "4", "5" });
}

fn benchWoB(first: usize, last: usize, modes: []const [*:0]const u8) !void {
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    var sets: [16]Weights = undefined;
    var count: usize = 0;
    defer for (sets[0..count]) |w| freeWeights(w);
    for (&sets, 0..) |*w, i| {
        w.* = try randomWeights(1000 + 10 * i);
        count += 1;
    }
    for (first..last + 1) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const ly = fx.layer(21);
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        for (0..modes.len) |i| {
            const mode = modes[(i + rows - 1) % modes.len];
            const old = @import("../../../env.zig").override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, mode);
            defer old.restore();
            var b: Bench = .{ .gpa = gpa, .rows = rows, .m = fx.m, .ks = ks, .sets = &sets, .layers = &.{}, .x0 = x, .sa0 = sa, .eps = none, .scal = none, .mode = .launch_1 };
            defer b.deinit();
            const t = try b.us(sets.len);
            std.debug.print("[attn-proj] wob R={d} mode={s} us/L={d:.2} build={d:.2}\n", .{ rows, mode, t.total, t.build });
        }
    }
}

test "dsv41 router-fast: served vs fast GPU time, R=1..8 (wide verify, DSV41_DEC_UBENCH, profile build)" {
    const census = @import("../census.zig");
    if (!mlx.metalKernelsAvailable() or !decode.ubenchOn() or !census.enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const n_copies = 12;
    var ws: [n_copies]Weights = undefined;
    for (&ws, 0..) |*w, i| w.* = try randomWeights(1700 + 10 * i);
    defer for (ws) |w| freeWeights(w);
    const m = fx.m;
    var tag: u64 = 600_000;
    for (1..9) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), ws[0]);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32);
        try sc.items.append(sc.a, scal);
        const p: Dims = .{ .rows = rows, .d = 5120, .e = 384, .top_k = 6, .iters = m.cfg.dsv4_hc_sinkhorn_iters, .norm = true };
        const base_groups = routerGroups(p);
        const groups = fastRouterGroups(p);
        const ref_args = if (rows >= 3) groupArgs(p, base_groups, p.rows) else bTargs(p);
        const fast_args = groupArgs(p, groups, p.rows);
        const med = try gpuMedArms(gpa, ks, 2, .{ if (rows >= 3) ks.r6 else ks.b, ks.router_fast }, .{
            (slices(p) + base_groups) * b_threads, (slices(p) + groups) * b_threads,
        }, .{ &ref_args, &fast_args }, p, &ws, oa, x, &sa, eps, scal, &tag);
        std.debug.print("[router-fast] R={d} served {d:.2} us, candidate {d:.2} us (36 GPU samples per arm)\n", .{ rows, med[0], med[1] });
    }
}

test "dsv41 router-fast: served bits at R=1..8, including exact ties and a one-ulp cutoff (wide verify)" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const fusion = env.override(.MLX_SERVE_DSV41_FUSION, "routers6");
    defer fusion.restore();
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 8 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    const original = try randomWeights(9101);
    defer freeWeights(original);
    const m = fx.m;
    for (1..9) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const ly = layerWith(fx.layer(21), original);
        const oa = try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1);
        defer _ = mlx.mlx_array_free(oa);
        const x = try fx.stream(rows);
        defer _ = mlx.mlx_array_free(x);
        const cpre = try fx.cpre(rows);
        defer _ = mlx.mlx_array_free(cpre);
        const sa = (try dsv41.hcStage(&sc, m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, m);
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
        const p: Dims = .{ .rows = rows };
        {
            const wide = env.override(.MLX_SERVE_DSV41_ROUTER_FAST, "2");
            defer wide.restore();
            try std.testing.expect(useFastRouter(p));
        }
        for (0..4) |fixture| {
            var w = original;
            if (fixture != 0) {
                // Zero logits give one common score in [0.5, 1). Adding 2^-24
                // moves precisely one f32 step. The boosted ids cross stripes.
                w.gate_w = try sc.zeros(&.{ 384, 5120 }, act);
                var bias: [384]f32 = @splat(0);
                if (fixture == 2) {
                    for ([_]usize{ 31, 63, 127, 256, 382 }) |id| bias[id] = 0x1p-23;
                    bias[383] = 0x1p-24;
                } else if (fixture == 3) {
                    @memset(&bias, std.math.nan(f32));
                    bias[79] = 0;
                    bias[127] = 0;
                }
                w.gate_bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32));
            }
            const installed_proj = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, "4");
            defer installed_proj.restore();
            const off = env.override(.MLX_SERVE_DSV41_ROUTER_FAST, if (rows > 6) "1" else null);
            defer off.restore();
            try std.testing.expect(!useFastRouter(p));
            const a = try launchA(&sc, ks, p, w, oa, x, &sa);
            const ref = try launchPost(&sc, ks, p, w, a, eps, scal);
            try dsv41.evalAll(&.{ ref.h2, ref.sf.pre, ref.sf.post, ref.sf.comb, ref.idx, ref.wts });
            const scores = try hostF32(gpa, a.logits);
            defer gpa.free(scores);
            if (fixture != 0) try std.testing.expect(scores[0] > 0.5 and scores[0] < 1);

            const wide_proj = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, "5");
            defer wide_proj.restore();
            const on = env.override(.MLX_SERVE_DSV41_ROUTER_FAST, if (rows > 6) "2" else "1");
            defer on.restore();
            try std.testing.expect(useFastRouter(p));
            const a2 = try launchA(&sc, ks, p, w, oa, x, &sa);
            const got = try launchPost(&sc, ks, p, w, a2, eps, scal);
            try std.testing.expect(try expectSameOut(ref, got));
            const fast_scores = try hostF32(gpa, a2.logits);
            defer gpa.free(fast_scores);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(scores), std.mem.sliceAsBytes(fast_scores));
            if (fixture != 0) {
                const ids = try hostU32(gpa, got.idx);
                defer gpa.free(ids);
                const expected: [6]u32 = switch (fixture) {
                    1 => .{ 0, 1, 2, 3, 4, 5 },
                    2 => .{ 31, 63, 127, 256, 382, 383 },
                    else => .{ 79, 127, 0, 1, 2, 3 },
                };
                for (0..rows) |r| try std.testing.expectEqualSlices(u32, &expected, ids[r * 6 ..][0..6]);
            }
        }
    }
}

test "ffn_in R=7,8: serves release shape and matches 1-row outputs byte for byte (plain and routers6)" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const env = @import("../../../env.zig");
    const old_rf = env.override(.MLX_SERVE_DSV41_ROUTER_FAST, null);
    defer old_rf.restore();
    const old_apf = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, null);
    defer old_apf.restore();
    // Verify release shape (D=5120, K=8192, E=384) fits TG memory at R=7 and R=8
    try std.testing.expect(serves(.{ .rows = 7, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));
    try std.testing.expect(serves(.{ .rows = 8, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));
    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ly = fx.layer(21);
    const ks = try build();
    defer free(ks);
    var rig = metal.Rig.init(gpa);
    defer rig.deinit();
    var sc_w = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc_w.deinit();
    var w = weightsOf(ly);
    // Use release-width E=384 gate weights to exercise full T2=2*R*E and T1=R*PL on GPU
    const gate_w = try sc_w.keep(try fx.normal(&.{ 384, 5120 }, act, 0, 0.05));
    const gate_bias = try sc_w.keep(try fx.normal(&.{ 1, 384 }, .float32, 0, 0.1));
    w.gate_w = gate_w;
    w.gate_bias = gate_bias;
    for ([_]usize{ 7, 8 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const oa = try sc.keep(try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1));
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, fx.m);
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{fx.m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
        const p: Dims = .{ .rows = rows, .e = 384, .top_k = 6 };
        try std.testing.expect(serves(p));
        // Build 1-row reference for each row
        var ref_x1: [8]A = undefined;
        var ref_h2: [8]A = undefined;
        var ref_pre: [8]A = undefined;
        var ref_post: [8]A = undefined;
        var ref_comb: [8]A = undefined;
        var ref_idx: [8]A = undefined;
        var ref_wts: [8]A = undefined;
        const old_f0 = env.override(.MLX_SERVE_DSV41_FUSION, "off");
        defer old_f0.restore();
        for (0..rows) |r| {
            const p1: Dims = .{ .rows = 1, .e = 384, .top_k = 6 };
            const sr: dsv41.Split = .{
                .pre = try sc.slice(sa.pre, 0, r, r + 1),
                .post = try sc.slice(sa.post, 0, r, r + 1),
                .comb = try sc.slice(sa.comb, 0, r, r + 1),
            };
            const o1 = (try launch(&sc, ks, p1, w, try sc.slice(oa, 0, r, r + 1), try sc.slice(x, 0, r, r + 1), &sr, eps, scal)).?;
            ref_x1[r] = o1.x1;
            ref_h2[r] = o1.h2;
            ref_pre[r] = o1.sf.pre;
            ref_post[r] = o1.sf.post;
            ref_comb[r] = o1.sf.comb;
            ref_idx[r] = o1.idx;
            ref_wts[r] = o1.wts;
        }
        const want = [7]A{
            try sc.concat(ref_x1[0..rows], 0),
            try sc.concat(ref_h2[0..rows], 0),
            try sc.concat(ref_pre[0..rows], 0),
            try sc.concat(ref_post[0..rows], 0),
            try sc.concat(ref_comb[0..rows], 0),
            try sc.concat(ref_idx[0..rows], 0),
            try sc.concat(ref_wts[0..rows], 0),
        };
        for ([_][*:0]const u8{ "off", "routers6" }) |fus| {
            const old_f = env.override(.MLX_SERVE_DSV41_FUSION, fus);
            defer old_f.restore();
            const got = (try launch(&sc, ks, p, w, oa, x, &sa, eps, scal)).?;
            const arrs = [7]A{ got.x1, got.h2, got.sf.pre, got.sf.post, got.sf.comb, got.idx, got.wts };
            for (arrs, want) |g, wr| try std.testing.expect(try sameBytes(&rig, g, wr));
        }
        std.debug.print("[ffn_in-r8] R={d} D=5120 E=384 plain+routers6: 7/7 outputs bit-identical to 1-row ref\n", .{rows});
    }
}

test "dsv41 dec-attn-out-fast: wo_b register-slim matches stock, m5_wide, and 1-row ref bit-identically across R=1..8 and all slim tiles" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const env = @import("../../../env.zig");
    const ov_apf = env.override(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, null);
    defer ov_apf.restore();
    const ov_aof = env.override(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, null);
    defer ov_aof.restore();
    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ly = fx.layer(21);
    const ks = try build();
    defer free(ks);
    const w = try randomWeights(2701);
    defer freeWeights(w);
    var rig = metal.Rig.init(gpa);
    defer rig.deinit();

    const slim_tiles = [_]ATile{
        .{ .nsg = 8, .cols = 1, .stream = false, .slim = 2 },
        .{ .nsg = 4, .cols = 2, .stream = false, .slim = 2 },
        .{ .nsg = 8, .cols = 2, .stream = false, .slim = 2 },
        .{ .nsg = 4, .cols = 4, .stream = false, .slim = 2 },
        .{ .nsg = 8, .cols = 4, .stream = false, .slim = 2 },
    };

    for (1..9) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const oa = try sc.keep(try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1));
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, fx.m);
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{fx.m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
        const p: Dims = .{ .rows = rows };
        const def_tile = aTileSlim(p).?;
        try std.testing.expectEqual(@as(usize, 8), def_tile.nsg);
        try std.testing.expectEqual(@as(usize, 2), def_tile.cols);
        try std.testing.expectEqual(@as(u8, 2), def_tile.slim);

        // Reference: stock (OFF) and m5_wide (mode 5)
        env.unset(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST);
        env.unset(.MLX_SERVE_DSV41_ATTN_PROJ_FAST);
        const c0 = attn_out_wob_calls;
        const ref_stock = try launchA(&sc, ks, p, w, oa, x, &sa);
        try std.testing.expectEqual(c0, attn_out_wob_calls);
        const ref_post = try launchPost(&sc, ks, p, w, ref_stock, eps, scal);

        // All slim tile candidates match stock Launch A bit-identically.
        for (slim_tiles) |tile| {
            const got = try launchAWithTile(&sc, ks, p, w, oa, x, &sa, tile);
            for ([_]A{ got.x1, got.hv, got.ctr }, [_]A{ ref_stock.x1, ref_stock.hv, ref_stock.ctr }) |g, ref|
                try std.testing.expect(try sameBytes(&rig, g, ref));
        }

        // Enabled via env MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST="wob" overrides even mode 5 and matches full Launch A+B.
        env.set(.MLX_SERVE_DSV41_ATTN_PROJ_FAST, "5");
        env.set(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, "wob");
        const c1 = attn_out_wob_calls;
        const got_a = try launchA(&sc, ks, p, w, oa, x, &sa);
        try std.testing.expectEqual(c1 + 1, attn_out_wob_calls);
        const got_post = try launchPost(&sc, ks, p, w, got_a, eps, scal);
        for ([_]A{ got_a.x1, got_a.hv, got_a.ctr }, [_]A{ ref_stock.x1, ref_stock.hv, ref_stock.ctr }) |g, ref|
            try std.testing.expect(try sameBytes(&rig, g, ref));
        try std.testing.expect(try expectSameOut(ref_post, got_post));
    }
}

test "dsv41 dec-attn-out-fast: wo_b release-shape paired microbench and tile sweep (DSV41_BENCH_ATTN_OUT=1)" {
    if (std.c.getenv("DSV41_BENCH_ATTN_OUT") == null or !mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ks = try build();
    defer free(ks);
    var sets: [16]Weights = undefined;
    var count: usize = 0;
    defer for (sets[0..count]) |w| freeWeights(w);
    for (&sets, 0..) |*w, i| {
        w.* = try randomWeights(3000 + 10 * i);
        count += 1;
    }
    const bytes: f64 = @floatFromInt(5120 * 8192 + 5120 * (8192 / 32)); // 43.25376 MB/layer
    const Tiles = [_]struct { label: []const u8, tile: ATile }{
        .{ .label = "s2_4x2", .tile = .{ .nsg = 4, .cols = 2, .stream = false, .slim = 2 } },
        .{ .label = "s2_8x2", .tile = .{ .nsg = 8, .cols = 2, .stream = false, .slim = 2 } },
        .{ .label = "s2_4x4", .tile = .{ .nsg = 4, .cols = 4, .stream = false, .slim = 2 } },
        .{ .label = "s2_8x4", .tile = .{ .nsg = 8, .cols = 4, .stream = false, .slim = 2 } },
    };

    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    var rig = metal.Rig.init(gpa);
    defer rig.deinit();

    std.debug.print("\n[bench-wob] release shape D=5120 K=8192 HC=4 (43.25 MB/L, 16 copies = 692 MB DRAM)\n", .{});
    for (1..9) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const oa = try sc.keep(try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1));
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const ly = fx.layer(21);
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const p: Dims = .{ .rows = rows };
        const base_tile = aTile(p, .m5_wide);
        const def_tile = aTileSlim(p).?;

        // Exact check at release shape before timing.
        const r_base = try launchAWithTile(&sc, ks, p, sets[0], oa, x, &sa, base_tile);
        const r_def = try launchAWithTile(&sc, ks, p, sets[0], oa, x, &sa, def_tile);
        for ([_]A{ r_def.x1, r_def.hv, r_def.ctr }, [_]A{ r_base.x1, r_base.hv, r_base.ctr }) |g, ref|
            try std.testing.expect(try sameBytes(&rig, g, ref));

        const runChain = struct {
            fn go(gpa_: std.mem.Allocator, ks_: Kernels, p_: Dims, sets_: []const Weights, oa_: A, x_: A, sa_: *const dsv41.Split, tile_: ATile, n_steps: usize) !f64 {
                var sc_ = dsv41.Scope.init(gpa_, mlx.gpuStream());
                defer sc_.deinit();
                var last: A = x_;
                var i: usize = 0;
                while (i < n_steps) : (i += 1) {
                    const out = try launchAWithTile(&sc_, ks_, p_, sets_[i % sets_.len], oa_, last, sa_, tile_);
                    last = out.x1;
                }
                const io_ = std.Io.Threaded.global_single_threaded.io();
                const t0 = iou.nowUsMonotonic(io_);
                try mlx.check(mlx.mlx_array_eval(last));
                return @as(f64, @floatFromInt(iou.nowUsMonotonic(io_) - t0)) / @as(f64, @floatFromInt(n_steps));
            }
        }.go;

        const n_steps: usize = 32;
        const n_trials: usize = 7;
        // Warmup
        for (0..2) |_| {
            _ = try runChain(gpa, ks, p, &sets, oa, x, &sa, base_tile, n_steps);
            _ = try runChain(gpa, ks, p, &sets, oa, x, &sa, def_tile, n_steps);
        }
        var base_t: [n_trials]f64 = undefined;
        var def_t: [n_trials]f64 = undefined;
        var peak_base: usize = 0;
        var peak_def: usize = 0;
        for (0..n_trials) |tr| {
            const first_def = (tr % 2) == 1;
            inline for (.{ 0, 1 }) |half| {
                const run_def = (half == 0) == first_def;
                if (tr == 0) _ = mlx.mlx_reset_peak_memory();
                const us = try runChain(gpa, ks, p, &sets, oa, x, &sa, if (run_def) def_tile else base_tile, n_steps);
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

        var sw: [Tiles.len]f64 = undefined;
        for (Tiles, 0..) |cand, ci_idx| {
            _ = try runChain(gpa, ks, p, &sets, oa, x, &sa, cand.tile, n_steps);
            var ts: [5]f64 = undefined;
            for (&ts) |*v| v.* = try runChain(gpa, ks, p, &sets, oa, x, &sa, cand.tile, n_steps);
            std.mem.sort(f64, &ts, {}, std.sort.asc(f64));
            sw[ci_idx] = ts[2];
        }
        const dp_mib = (@as(f64, @floatFromInt(peak_def)) - @as(f64, @floatFromInt(peak_base))) / (1024.0 * 1024.0);
        std.debug.print("[bench-wob] R={d}: base(m5w)={d:.1}us ({d:.0}GB/s) def={d:.1}us ({d:.0}GB/s, {d:.2}x, 40L {d:.2}ms, dPeak={d:.1}MiB) | s2_4x2={d:.1} s2_8x2={d:.1} s2_4x4={d:.1} s2_8x4={d:.1} (diffs=0)\n", .{
            rows,
            b_us,
            bytes / b_us / 1e3,
            d_us,
            bytes / d_us / 1e3,
            b_us / d_us,
            (d_us - b_us) * 40.0 / 1e3,
            dp_mib,
            sw[0],
            sw[1],
            sw[2],
            sw[3],
        });
    }
    _ = io;
}

test "dsv41 exact-batch max=16 ffn_in + router_fast release shape R=12,16 matches 1-row bit-identically" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const env = @import("../../../env.zig");
    const t_eb = env.override(.MLX_SERVE_DSV41_EXACT_BATCH, "1");
    defer t_eb.restore();
    const t_ebm = env.override(.MLX_SERVE_DSV41_EXACT_BATCH_MAX, "16");
    defer t_ebm.restore();
    const t_aof = env.override(.MLX_SERVE_DSV41_DEC_ATTN_OUT_FAST, "1");
    defer t_aof.restore();
    const t_rf = env.override(.MLX_SERVE_DSV41_ROUTER_FAST, "2");
    defer t_rf.restore();
    const t_fus = env.override(.MLX_SERVE_DSV41_FUSION, "commitlate,routers6,engramcast,onehotc,stagefp4,stagebw");
    defer t_fus.restore();

    try std.testing.expect(serves(.{ .rows = 12, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));
    try std.testing.expect(serves(.{ .rows = 16, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));
    try std.testing.expect(useFastRouter(.{ .rows = 12, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));
    try std.testing.expect(useFastRouter(.{ .rows = 16, .d = 5120, .k = 8192, .e = 384, .top_k = 6 }));

    const fx = try Fixture.init(gpa, .{ .lo = 21, .hi = 22, .ctx = 0, .experts = 2 });
    defer fx.deinit();
    const ly = fx.layer(21);
    const ks = try build();
    defer free(ks);
    var rig = metal.Rig.init(gpa);
    defer rig.deinit();
    var sc_w = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc_w.deinit();
    var w = weightsOf(ly);
    const gate_w = try sc_w.keep(try fx.normal(&.{ 384, 5120 }, act, 0, 0.05));
    const gate_bias = try sc_w.keep(try fx.normal(&.{ 1, 384 }, .float32, 0, 0.1));
    w.gate_w = gate_w;
    w.gate_bias = gate_bias;

    for ([_]usize{ 12, 16 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const oa = try sc.keep(try fx.normal(&.{ ci(rows), 8192 }, act, 0, 1));
        const x = try sc.keep(try fx.stream(rows));
        const cpre = try sc.keep(try fx.cpre(rows));
        const sa = (try dsv41.hcStage(&sc, fx.m, x, null, cpre, &ly.hc_attn, ly.attn_norm)).sp;
        const eps = try dsv41.hcEps(&sc, fx.m);
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{fx.m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
        const p: Dims = .{ .rows = rows, .d = 5120, .k = 8192, .e = 384, .top_k = 6 };
        var ref_x1: [16]A = undefined;
        var ref_h2: [16]A = undefined;
        var ref_pre: [16]A = undefined;
        var ref_post: [16]A = undefined;
        var ref_comb: [16]A = undefined;
        var ref_idx: [16]A = undefined;
        var ref_wts: [16]A = undefined;
        for (0..rows) |r| {
            const p1: Dims = .{ .rows = 1, .d = 5120, .k = 8192, .e = 384, .top_k = 6 };
            const sr: dsv41.Split = .{
                .pre = try sc.slice(sa.pre, 0, r, r + 1),
                .post = try sc.slice(sa.post, 0, r, r + 1),
                .comb = try sc.slice(sa.comb, 0, r, r + 1),
            };
            const o1 = (try launch(&sc, ks, p1, w, try sc.slice(oa, 0, r, r + 1), try sc.slice(x, 0, r, r + 1), &sr, eps, scal)).?;
            ref_x1[r] = o1.x1;
            ref_h2[r] = o1.h2;
            ref_pre[r] = o1.sf.pre;
            ref_post[r] = o1.sf.post;
            ref_comb[r] = o1.sf.comb;
            ref_idx[r] = o1.idx;
            ref_wts[r] = o1.wts;
        }
        const want = [7]A{
            try sc.concat(ref_x1[0..rows], 0),
            try sc.concat(ref_h2[0..rows], 0),
            try sc.concat(ref_pre[0..rows], 0),
            try sc.concat(ref_post[0..rows], 0),
            try sc.concat(ref_comb[0..rows], 0),
            try sc.concat(ref_idx[0..rows], 0),
            try sc.concat(ref_wts[0..rows], 0),
        };
        const got = (try launch(&sc, ks, p, w, oa, x, &sa, eps, scal)).?;
        const arrs = [7]A{ got.x1, got.h2, got.sf.pre, got.sf.post, got.sf.comb, got.idx, got.wts };
        for (arrs, want) |g, wr| try std.testing.expect(try sameBytes(&rig, g, wr));
        std.debug.print("[ebatch16-ffn_in] R={d} D=5120 E=384 router_fast+slim: 7/7 outputs bit-identical to 1-row ref\n", .{rows});
    }
}
