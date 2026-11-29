//! The decode MoE of a hybrid layer (`deepseek_v41.zig` `Hybrid`: every routed expert resident in a hot mxfp4 bank or
//! a cold ggml bank) for R = 1..6 rows in two launches, as `moe_fp4.zig` does for a single mxfp4 bank: gate/up with
//! the clamped SwiGLU and the shared expert's, then the down projections, the combine in routed order and the hc expand.
//! Each pick runs its own bank's dot (`bank_of[e]`, row `row_of[e]`), so a token's picks across the banks share one
//! launch and no bank reads a row it does not need (the v1 slot chain gathers every pick in every bank). A hot pick's
//! sums are `moe_fp4`'s, a cold gate/up pick's are `dsv41_moe_gu_gguf`'s, bit for bit (`dec_hyb_*.metal`).
//! Serves: hot mxfp4 group 32 (gate and up apart, as the hybrid loads them), one or two cold ggml banks (each with gate
//! and up of one type; two banks of two types read through `gguf_kernels.pluginKernel2`), mxfp8 shared expert, bf16
//! rows, hidden a multiple of 1024. Anything else (an affine cold bank): null (the v1 chain).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const moe_fp4 = @import("moe_fp4.zig");
const gguf_kernels = @import("../../../sdk/quant/gguf/kernels.zig");

const A = mlx.mlx_array;
const Bank = dsv41.Bank;
const GgmlType = gguf_kernels.GgmlType;

pub const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_hyb_up.metal");
pub const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_hyb_down.metal");
pub const HEADER = moe_fp4.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_hyb_header.metal");
pub const HOT_HEADER = "#define DEC_HYB_HOT_ONLY 1\n" ++ HEADER;
pub const UP_INS = [_][*:0]const u8{ "x", "wg", "sg", "wu", "su", "cg", "cu", "cg2", "cu2", "sw", "sscales", "inds", "bank", "rowof", "wts", "lim" };
pub const DOWN_INS = [_][*:0]const u8{ "x", "wd", "sd", "cd", "cd2", "sw", "sscales", "inds", "bank", "rowof", "res", "post", "comb" };
pub const UP_HOT_INS = [_][*:0]const u8{ "x", "wg", "sg", "wu", "su", "sw", "sscales", "inds", "rowof", "wts", "lim" };
pub const DOWN_HOT_INS = [_][*:0]const u8{ "x", "wd", "sd", "sw", "sscales", "inds", "rowof", "res", "post", "comb" };

/// Threads a threadgroup of the gate/up launch: eight simdgroups, so the cold type's staged grid serves eight picks.
pub const up_threads = 256;
/// Threads a threadgroup of the hot-only dedup gate/up launch: two simdgroups (no cold grid staging or barrier).
pub const up_hot_threads = 64;

/// Bitmask for `MLX_SERVE_DSV41_DEC_HYB_DEDUP` (`--dec-hyb-dedup` / `--dec-hyb-dedup-parts`):
/// bit 0 = `up` (64-bit ballot cross-row hot-expert dedup), bit 1 = `down` (64-bit ballot hot dedup + R-row MXFP8 shared-down).
pub const dedup_up_bit: u8 = 1;
pub const dedup_down_bit: u8 = 2;
pub const dedup_all_bits: u8 = dedup_up_bit | dedup_down_bit;

pub fn parseDedup(raw: []const u8) error{InvalidDecHybDedup}!u8 {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "off") or std.mem.eql(u8, trimmed, "none")) return 0;
    var mask: u8 = 0;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, trimmed, ",+ ");
    while (it.next()) |p| {
        count += 1;
        if (std.mem.eql(u8, p, "1") or std.mem.eql(u8, p, "on") or std.mem.eql(u8, p, "all")) {
            mask |= dedup_all_bits;
        } else if (std.mem.eql(u8, p, "up")) {
            mask |= dedup_up_bit;
        } else if (std.mem.eql(u8, p, "down")) {
            mask |= dedup_down_bit;
        } else {
            return error.InvalidDecHybDedup;
        }
    }
    return if (count == 0) error.InvalidDecHybDedup else mask;
}

/// Live read of `MLX_SERVE_DSV41_DEC_HYB_DEDUP` (never latched so `X-MLX-Override` toggles and restores cleanly).
pub fn dedupMask() u8 {
    const v = @import("../../../env.zig").span(.MLX_SERVE_DSV41_DEC_HYB_DEDUP) orelse return 0;
    return parseDedup(v) catch 0;
}

/// Dedup engages strictly for R = 2..exactBatchRowsCap() (up to 16) with R * topk <= 128 (R = 1 untouched).
pub fn dedupUp(R: usize, topk: usize) bool {
    return R >= 2 and R <= decode.exactBatchRowsCap() and R * topk <= 128 and (dedupMask() & dedup_up_bit) != 0;
}

pub fn dedupDown(R: usize, topk: usize) bool {
    return R >= 2 and R <= decode.exactBatchRowsCap() and R * topk <= 128 and (dedupMask() & dedup_down_bit) != 0;
}

/// Simdgroups per threadgroup for dedup `dec_hyb_down` (R = 2..8): 1 MXFP8 shared-down SG + routed SGs.
/// Sized so routed SG count (`NSG - 1`) cleanly divides typical unique counts (`~4*R`) and 0%-overlap picks
/// (`6*R`) while capping at 16 SGs (512 threads) to keep 2 concurrent TGs/core on Apple GPUs.
pub fn dedupDownSgs(R: usize, topk: usize) usize {
    const picks = R * topk;
    const routed: usize = switch (R) {
        2 => 6,
        3 => 9,
        else => 2 * R,
    };
    return @min(16, @max(@max(R, 2), @min(routed + 1, picks + 1)));
}

var hot_up_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hot_down_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Dispatch counters for tests (confirming dedup engaged at R=2..8 and stayed idle at R=1 / off).
pub var dedup_up_calls: u64 = 0;
pub var dedup_down_calls: u64 = 0;

fn hotUpKernel() !mlx.mlx_fast_metal_kernel {
    if (hot_up_kernel) |k| return k;
    const k = try dsv41.buildKernel("dsv41_dec_hyb_up_hot", &UP_HOT_INS, &.{"out"}, UP_SOURCE, HOT_HEADER);
    hot_up_kernel = k;
    return k;
}

fn hotDownKernel() !mlx.mlx_fast_metal_kernel {
    if (hot_down_kernel) |k| return k;
    const k = try dsv41.buildKernel("dsv41_dec_hyb_down_hot", &DOWN_HOT_INS, &.{"out"}, DOWN_SOURCE, HOT_HEADER);
    hot_down_kernel = k;
    return k;
}

/// `--dec-bw` (`MLX_SERVE_DSV41_DEC_BW`): the decode kernels laid out for bandwidth after ddalcu/mlx-serve upstream reference (the
/// hybrid down's row-adjacent grid, the hot picks' word decode and shared activation decode, `wq_b` at four threadgroups
/// a core, `in_proj` staged from two rows). The same sums in the same order: bit-identical outputs.
pub fn decBw() bool {
    return decBwPart("moe");
}

/// One part of `--dec-bw` (`MLX_SERVE_DSV41_DEC_BW`): `1` or `all` = every part; else a comma list of `moe` (the
/// hybrid up/down kernels), `wqb` (wq_b's grid), `inproj` (in_proj's 2-row launch), to isolate one on real weights.
pub fn decBwPart(comptime part: []const u8) bool {
    const v = @import("../../../env.zig").span(.MLX_SERVE_DSV41_DEC_BW) orelse return false;
    if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "all")) return true;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |p| if (std.mem.eql(u8, p, part)) return true;
    return false;
}

/// `MLX_SERVE_DSV41_FUSION` (`--fusion PARTS`, default off): the fusion track's switches, a comma list of parts (`all`
/// for every one). Separate from `--dec-bw`, whose `1` turns on every part it knows.
pub fn fusionPart(comptime part: []const u8) bool {
    const v = @import("../../../env.zig").span(.MLX_SERVE_DSV41_FUSION) orelse return false;
    if (std.mem.eql(u8, v, "all")) return true;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |p| if (std.mem.eql(u8, p, part)) return true;
    return false;
}

/// The type a layer with no cold bank builds against (its cold branch is never taken).
const no_cold: GgmlType = .iq2_xxs;

/// One hybrid layer as the launches bind it: one-expert views of each bank's projections (the kernels address the
/// experts from the buffer pointer), the per-expert bank and row tables, the shared expert, the swiglu clamp.
pub const Banks = struct {
    hot: ?[3]Bank,
    /// When true, `hot[0]` and `hot[1]` alias one fused `[E, 2*F, K/8]` gate+up MXFP4 bank.
    hot_gu_fused: bool = false,
    cold: ?[3]Bank,
    /// A second cold bank (bank 2), of another ggml type than the first.
    cold2: ?[3]Bank = null,
    bank_of: A,
    row_of: A,
    shared_gu: dsv41.Lin,
    shared_dn: dsv41.Lin,
    lim: A,
    /// Bound in place of a missing bank's arrays (never read): 16 elements, as MLX binds an input of fewer than 8 in
    /// the constant address space, which the bank decoders do not take.
    dummy_u8: A,
    dummy_u32: A,
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dims(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

fn ggmlOf(b: Bank) ?GgmlType {
    if (b.qp.mode != .gguf) return null;
    const info = gguf_kernels.infoOf(b.w, b.s) orelse return null;
    if (info.tiled != null) return null;
    return switch (info.ty) {
        .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .mxfp4 => info.ty,
        else => null,
    };
}

fn isMx4(b: Bank, out: usize, in: usize) bool {
    return b.qp.mode == .mxfp4 and b.qp.bits == 4 and b.qp.group_size == 32 and b.b.ctx == null and b.s.ctx != null and
        mlx.mlx_array_dtype(b.w) == .uint32 and mlx.mlx_array_dtype(b.s) == .uint8 and mlx.getShape(b.w).len == 3 and
        dims(b.w, 1) == out and dims(b.w, 2) == in / 8 and dims(b.s, 1) == out and dims(b.s, 2) == in / 32;
}

fn isMx8(l: dsv41.Lin, out: usize, in: usize) bool {
    return l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32 and l.s.ctx != null and mlx.getShape(l.w).len == 2 and
        mlx.mlx_array_dtype(l.w) == .uint32 and mlx.mlx_array_dtype(l.s) == .uint8 and dims(l.w, 0) == out and dims(l.w, 1) == in / 4 and
        dims(l.s, 0) == out and dims(l.s, 1) == in / 32;
}

fn isCold(b: Bank, ty: GgmlType, out: usize, in: usize) bool {
    return mlx.mlx_array_dtype(b.w) == .uint8 and mlx.getShape(b.w).len == 3 and dims(b.w, 1) == out and
        dims(b.w, 2) == gguf_kernels.rowBytes(ty, in) and in % ty.blockElems() == 0;
}

/// `hcExpand(x1, y, sp)` for y = the routed experts of `idx` (`[R, k]` u32, weights `wts` f32) over `h` (`[R, K]`
/// bf16) plus the shared expert, as `[R, hc, N]`; null where the layer or the call is not one the kernels serve.
pub fn decodeMoe(sc: *dsv41.Scope, b: *const Banks, h: A, idx: A, wts: A, x1: A, sp: *const dsv41.Split) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    if (b.hot == null and b.cold == null) return null;
    if (mlx.getShape(h).len != 2 or mlx.getShape(idx).len != 2 or mlx.getShape(x1).len != 3) return null;
    const R = dims(h, 0);
    const K = dims(h, 1);
    const topk = dims(idx, 1);
    if (R < 1 or R > decode.exactBatchRowsCap() or topk < 1 or topk > 16 or K == 0 or K % 1024 != 0) return null;
    if (dims(idx, 0) != R or !std.mem.eql(c_int, mlx.getShape(idx), mlx.getShape(wts))) return null;
    if (mlx.mlx_array_dtype(h) != .bfloat16 or mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const n2 = dims(b.shared_gu.w, 0);
    if (n2 % 2 != 0) return null;
    const F = n2 / 2; // expert intermediate
    const hc = dims(x1, 1);
    if (dims(x1, 0) != R or dims(x1, 2) != K or hc < 1 or hc > 32) return null;
    if (!isMx8(b.shared_gu, n2, K) or !isMx8(b.shared_dn, K, F)) return null;
    if (F % 32 != 0) return null;
    const nc = moe_fp4.downCols(F, K, hc) orelse return null;
    if (sp.post.ctx == null or sp.comb.ctx == null or mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32 or
        mlx.mlx_array_size(sp.post) != R * hc or mlx.mlx_array_size(sp.comb) != R * hc * hc) return null;
    const hot_gu_out = if (b.hot_gu_fused) 2 * F else F;
    if (b.hot) |hb| if (!isMx4(hb[0], hot_gu_out, K) or !isMx4(hb[1], hot_gu_out, K) or !isMx4(hb[2], K, F)) return null;
    var ty: [2][2]GgmlType = .{ .{ no_cold, no_cold }, .{ no_cold, no_cold } }; // [bank][gate/up, down]
    for ([_]?[3]Bank{ b.cold, b.cold2 }, 0..) |maybe, k| if (maybe) |cb| {
        const gu = ggmlOf(cb[0]) orelse return null;
        const dn = ggmlOf(cb[2]) orelse return null;
        if ((ggmlOf(cb[1]) orelse return null) != gu) return null;
        if (!isCold(cb[0], gu, F, K) or !isCold(cb[1], gu, F, K) or !isCold(cb[2], dn, K, F)) return null;
        ty[k] = .{ gu, dn };
    };
    if (b.cold2 != null and b.cold == null) return null;
    // Without a second bank its branch reads the first bank's type (never taken).
    if (b.cold2 == null) ty[1] = ty[0];
    const uidx = try sc.astype(idx, .uint32);
    const act = try runUp(sc, b, ty[0][0], ty[1][0], R, K, F, topk, h, uidx, wts);
    return try runDown(sc, b, ty[0][1], ty[1][1], R, F, K, topk, hc, nc, act, uidx, x1, sp);
}

/// The gate/up launch (`[R, k + 1, F]`): slot j < k the SwiGLU of row r's j-th pick times its weight, slot k the
/// shared expert's.
pub fn runUp(sc: *dsv41.Scope, b: *const Banks, ty: GgmlType, ty2: GgmlType, R: usize, K: usize, F: usize, topk: usize, h: A, idx: A, wts: A) !A {
    const dedup = dedupUp(R, topk);
    if (dedup) dedup_up_calls += 1;
    const hot_only = dedup and b.hot != null and b.cold == null and b.cold2 == null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(R), ci(topk + 1), ci(F) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * F * (topk * R + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, if (hot_only) up_hot_threads else up_threads, 1, 1));
    if (hot_only) {
        const kern = try hotUpKernel();
        inline for (.{ .{ "K", K }, .{ "R", R }, .{ "N", F }, .{ "TOPK", topk }, .{ "BW", @intFromBool(decBw()) }, .{ "DEDUP", 1 }, .{ "GU_FUSED", @intFromBool(b.hot_gu_fused) } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        const hot = b.hot.?;
        const ins = [_]A{ h, hot[0].w, hot[0].s, hot[1].w, hot[1].s, b.shared_gu.w, b.shared_gu.s, idx, b.row_of, wts, b.lim };
        return apply(sc, kern, cfg, &ins);
    }
    const kern = try gguf_kernels.pluginKernel2("dsv41_dec_hyb_up", &UP_INS, UP_SOURCE, HEADER, ty, ty2);
    for (gguf_kernels.layoutConsts(ty, ci(K), ci(gguf_kernels.rowBytes(ty, K)))) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    for (gguf_kernels.layoutConsts2(ty2, ci(gguf_kernels.rowBytes(ty2, K)), ci(K))) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    inline for (.{ .{ "R", R }, .{ "N", F }, .{ "TOPK", topk }, .{ "BW", @intFromBool(decBw()) }, .{ "DEDUP", @intFromBool(dedup) }, .{ "GU_FUSED", @intFromBool(b.hot_gu_fused) } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const hot = b.hot orelse [3]Bank{ .{ .w = b.dummy_u32, .s = b.dummy_u8 }, .{ .w = b.dummy_u32, .s = b.dummy_u8 }, .{ .w = b.dummy_u32, .s = b.dummy_u8 } };
    const cg = if (b.cold) |cb| cb[0].w else b.dummy_u8;
    const cu = if (b.cold) |cb| cb[1].w else b.dummy_u8;
    const cg2 = if (b.cold2) |cb| cb[0].w else b.dummy_u8;
    const cu2 = if (b.cold2) |cb| cb[1].w else b.dummy_u8;
    const ins = [_]A{ h, hot[0].w, hot[0].s, hot[1].w, hot[1].s, cg, cu, cg2, cu2, b.shared_gu.w, b.shared_gu.s, idx, b.bank_of, b.row_of, wts, b.lim };
    return apply(sc, kern, cfg, &ins);
}

/// The down launch (`[R, hc, N]`): the picks' down rows and the shared expert's over `act` (what `runUp` makes),
/// summed in routed order, then the hc expand of `x1` with `sp`.
pub fn runDown(sc: *dsv41.Scope, b: *const Banks, ty: GgmlType, ty2: GgmlType, R: usize, F: usize, N: usize, topk: usize, hc: usize, nc: usize, act: A, idx: A, x1: A, sp: *const dsv41.Split) !A {
    const dedup = dedupDown(R, topk);
    if (dedup) dedup_down_calls += 1;
    const hot_only = dedup and b.hot != null and b.cold == null and b.cold2 == null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .bfloat16));
    const nsg = if (dedup) dedupDownSgs(R, topk) else topk + 1;
    const tg = 32 * nsg;
    const bw = decBw();
    if (dedup) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg), 1, 1));
    } else if (bw) {
        // `--dec-bw`: one grid row, the R rows of a column group adjacent (dec_hyb_down.metal).
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg * R), 1, 1));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg), ci(R), 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    if (hot_only) {
        const kern = try hotDownKernel();
        inline for (.{ .{ "K", F }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc }, .{ "R", R }, .{ "BW", @intFromBool(bw) }, .{ "DEDUP", 1 }, .{ "NSG", nsg } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        const wd = b.hot.?[2];
        const ins = [_]A{ act, wd.w, wd.s, b.shared_dn.w, b.shared_dn.s, idx, b.row_of, x1, sp.post, sp.comb };
        return apply(sc, kern, cfg, &ins);
    }
    const kern = try gguf_kernels.pluginKernel2("dsv41_dec_hyb_down", &DOWN_INS, DOWN_SOURCE, HEADER, ty, ty2);
    for (gguf_kernels.layoutConsts(ty, ci(F), ci(gguf_kernels.rowBytes(ty, F)))) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    for (gguf_kernels.layoutConsts2(ty2, ci(gguf_kernels.rowBytes(ty2, F)), ci(F))) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    inline for (.{ .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc }, .{ "R", R }, .{ "BW", @intFromBool(bw) }, .{ "DEDUP", @intFromBool(dedup) }, .{ "NSG", nsg } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const wd = if (b.hot) |hb| hb[2] else Bank{ .w = b.dummy_u32, .s = b.dummy_u8 };
    const cd = if (b.cold) |cb| cb[2].w else b.dummy_u8;
    const cd2 = if (b.cold2) |cb| cb[2].w else b.dummy_u8;
    const ins = [_]A{ act, wd.w, wd.s, cd, cd2, b.shared_dn.w, b.shared_dn.s, idx, b.bank_of, b.row_of, x1, sp.post, sp.comb };
    return apply(sc, kern, cfg, &ins);
}

fn apply(sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const A) !A {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
