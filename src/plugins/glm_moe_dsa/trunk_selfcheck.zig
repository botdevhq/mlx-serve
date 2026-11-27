//! The self-check of GLM-5.3's trunk kernel registry (`trunk_kernels`), as `sdk_ext.kernels.KernelSet` runs it and the
//! module at its construction (`runRoutes`): `compile`, the kernel builds, binds and completes one launch over zeros at
//! an instantiation (the construction's: the model's; `runSubset`: every one the manifest registers), as the routes
//! launch it (`trunk_kernels.topkLaunch`, `combineLaunch`, `decUpLaunch`, `decDownLaunch`, `selectLaunch`, `headSumLaunch`). No numeric probe: the numerics are the device tests'
//! (topk.zig against argpartition's ids and order, experts.zig and graph.zig against the op chain's bits).

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const log = @import("sdk").log;
const xk = @import("trunk_kernels.zig");
const kset = @import("rt/streamed/sdk_ext/kernel_set.zig");

const Allocator = std.mem.Allocator;
const Kernel = xk.Kernel;
const Check = xk.Check;

const scaffold = kset.Checks(Kernel, Check);
pub const Result = scaffold.Result;
pub const Report = scaffold.Report;
pub const Depth = kset.CheckDepth;
const Scope = kset.Scope;

/// The checks of `want`'s entries at `depth`, per kernel.
pub fn plan(reg: *const xk.Registry, want: std.EnumSet(Kernel), depth: Depth) std.EnumArray(Kernel, std.EnumSet(Check)) {
    return scaffold.plan(&reg.entries, want, depth);
}

/// A route's kernel and the instantiation it launches.
pub const Route = struct { kernel: Kernel, at: xk.Instance };

/// The plan over `subset` at `depth` on the bound kernels: each kernel at every instantiation the manifest registers,
/// one result per launch.
pub fn runSubset(a: Allocator, reg: *const xk.Registry, bound: *const xk.Bound, subset: []const Kernel, depth: Depth, report: *Report) !void {
    var want: std.EnumSet(Kernel) = .empty;
    for (subset) |k| want.insert(k);
    const checks = plan(reg, want, depth);
    for (&reg.entries) |*e| {
        if (!want.contains(e.kernel) or !checks.get(e.kernel).contains(.compile)) continue;
        for (e.instances) |inst| try checkOne(a, bound, e.kernel, inst, report);
    }
}

/// The construction's acceptance: each route's kernel at its instantiation (registered, else refused by name), one
/// launch over zeros, judged.
pub fn runRoutes(a: Allocator, reg: *const xk.Registry, bound: *const xk.Bound, routes: []const Route, report: *Report, diag: ?*xk.Diag) !void {
    for (routes) |r| {
        _ = try reg.instance(r.kernel, r.at, diag);
        try checkOne(a, bound, r.kernel, r.at, report);
    }
    try judge(report, diag);
}

/// The verdict over a finished plan: refused (error.SelfCheckFailed, `diag` naming the first failure) unless every
/// result passed and the plan ran.
pub fn judge(report: *const Report, diag: ?*xk.Diag) error{SelfCheckFailed}!void {
    return scaffold.judge(report, "glm trunk kernels", diag);
}

/// One `compile` result of `k` at `inst`: a raised launch is recorded with its error and the latched MLX message.
fn checkOne(a: Allocator, bound: *const xk.Bound, k: Kernel, inst: xk.Instance, report: *Report) !void {
    launchZeros(a, bound, k, inst) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        var buf: [512]u8 = undefined;
        const m = mlx.takeError(&buf) orelse "";
        log.err("[glm trunk selfcheck] {t} at K {d}, H {d}, N {d}: {s} {s}\n", .{ k, inst.k, inst.hidden, inst.inter, @errorName(e), m });
        return report.appendRaised(a, k, .compile, e, m);
    };
    try report.results.append(a, .{ .kernel = k, .check = .compile, .words = 1, .ok = true });
}

/// One launch of `k` at `inst` over zeros, evaluated: the top-k over one row (or `rows` rows) of k + 1 zeros, the combine
/// over one token's k routed rows of zeros (every slot of the parts the first part, as the route binds them).
fn launchZeros(a: Allocator, bound: *const xk.Bound, k: Kernel, inst: xk.Instance) !void {
    var sc: Scope = .{ .a = a };
    defer sc.deinit();
    var inputs: [xk.max_inputs]mlx.mlx_array = undefined;
    var n_in: usize = 0;
    var cfg: xk.LaunchConfig = undefined;
    switch (xk.familyOf(k)) {
        .topk => {
            const n = inst.k + 1;
            const zeros = try a.alloc(f32, n);
            defer a.free(zeros);
            @memset(zeros, 0);
            var params: [8]i32 = @splat(0);
            if (k == .glm_moe_dsa_topk) {
                inputs[0] = try sc.host(std.mem.sliceAsBytes(zeros), &.{ 1, 1, @intCast(n) }, .float32);
                params[0] = @intCast(n);
                n_in = 1;
                cfg = xk.topkLaunch(1, inst.k, false);
            } else {
                const rows: usize = @backingInt(k);
                const row = try sc.host(std.mem.sliceAsBytes(zeros), &.{ 1, 1, 1, @intCast(n) }, .float32);
                for (inputs[0..rows], params[0..rows]) |*in, *p| {
                    in.* = row;
                    p.* = @intCast(n);
                }
                n_in = rows;
                cfg = xk.topkLaunch(@intCast(rows), inst.k, true);
            }
            inputs[n_in] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            n_in += 1;
        },
        .combine => {
            const rows = try a.alloc(u16, @as(usize, inst.k) * inst.hidden);
            defer a.free(rows);
            @memset(rows, 0);
            const part = try sc.host(std.mem.sliceAsBytes(rows), &.{ @intCast(inst.k), @intCast(inst.hidden) }, .bfloat16);
            for (inputs[0..xk.max_combine_parts]) |*p| p.* = part;
            const loc = try a.alloc(u32, inst.k);
            defer a.free(loc);
            for (loc, 0..) |*l, j| l.* = @intCast(j);
            const w = try a.alloc(f32, inst.k);
            defer a.free(w);
            @memset(w, 1);
            inputs[xk.max_combine_parts] = try sc.host(std.mem.sliceAsBytes(loc), &.{@intCast(inst.k)}, .uint32);
            inputs[xk.max_combine_parts + 1] = try sc.host(std.mem.sliceAsBytes(w), &.{ 1, @intCast(inst.k) }, .float32);
            n_in = xk.max_inputs;
            cfg = xk.combineLaunch(1, inst.k, inst.hidden, .bfloat16);
        },
        .fused => {
            if (k == .glm_moe_dsa_moe_prep) {
                const m: u32 = inst.k * 2;
                const ord = try a.alloc(u32, m);
                defer a.free(ord);
                for (ord, 0..) |*v, i| v.* = @intCast(i);
                const pv = [8]i32{ @intCast(m), 0, 0, 0, 0, 0, 0, 0 };
                inputs[0] = try sc.host(std.mem.sliceAsBytes(ord), &.{@intCast(m)}, .uint32);
                inputs[1] = inputs[0];
                inputs[2] = try sc.host(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
                n_in = 3;
                cfg = xk.moePrepLaunch(m, inst.k, inst.hidden, inst.inter, .bfloat16);
            } else if (k == .glm_moe_dsa_prefill_combine) {
                const rows_n: usize = 2;
                const m = rows_n * inst.k;
                const zeros = try a.alloc(u32, m * inst.hidden);
                defer a.free(zeros);
                @memset(zeros, 0);
                const inv = try a.alloc(u32, m);
                defer a.free(inv);
                for (inv, 0..) |*v, i| v.* = @intCast(i);
                const bytes = std.mem.sliceAsBytes(zeros);
                inputs[0] = try sc.host(bytes[0 .. m * inst.hidden * 2], &.{ @intCast(m), @intCast(inst.hidden) }, .bfloat16);
                inputs[1] = try sc.host(std.mem.sliceAsBytes(inv), &.{@intCast(m)}, .uint32);
                inputs[2] = try sc.host(bytes[0 .. m * 4], &.{ @intCast(rows_n), @intCast(inst.k) }, .float32);
                inputs[3] = try sc.host(bytes[0 .. rows_n * inst.hidden * 2], &.{ @intCast(rows_n), @intCast(inst.hidden) }, .bfloat16);
                inputs[4] = inputs[3];
                n_in = 5;
                cfg = xk.prefillCombineLaunch(@intCast(rows_n), inst.k, inst.hidden, inst.inter, .bfloat16);
            } else if (k == .glm_moe_dsa_dec_comb) {
                const rows_n: usize = 2;
                const zeros = try a.alloc(u32, rows_n * (inst.k + 1) * inst.hidden);
                defer a.free(zeros);
                @memset(zeros, 0);
                const bytes = std.mem.sliceAsBytes(zeros);
                const pv = [8]i32{ @intCast(rows_n), 1, 0, 0, 0, 0, 0, 0 };
                inputs[0] = try sc.host(bytes[0 .. rows_n * (inst.k + 1) * inst.hidden * 2], &.{ @intCast(rows_n * (inst.k + 1)), @intCast(inst.hidden) }, .bfloat16);
                inputs[1] = try sc.host(bytes[0 .. rows_n * inst.k * 4], &.{ @intCast(rows_n), @intCast(inst.k) }, .float32);
                inputs[2] = try sc.host(bytes[0 .. rows_n * inst.hidden * 2], &.{ @intCast(rows_n), @intCast(inst.hidden) }, .bfloat16);
                inputs[3] = try sc.host(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
                n_in = 4;
                cfg = xk.decCombLaunch(@intCast(rows_n), inst.k, inst.hidden, inst.inter, .bfloat16);
            } else {
                // A one-row bank and the shared expert, all zeros; every routed id maps to bank row 0.
                const up = k == .glm_moe_dsa_dec_up or k == .glm_moe_dsa_dec_up_em or k == .glm_moe_dsa_dec_up_mr or k == .glm_moe_dsa_mtp_up;
                const mr = k == .glm_moe_dsa_dec_up_mr or k == .glm_moe_dsa_dec_down_mr;
                const mtp_only = k == .glm_moe_dsa_mtp_up or k == .glm_moe_dsa_mtp_down;
                const has_wts = !up and k != .glm_moe_dsa_dec_down_mr;
                const rows_n: usize = if (mr) 2 else 1;
                const in: usize = if (up) inst.hidden else inst.inter;
                const out: usize = if (up) inst.inter else inst.hidden;
                const zeros = try a.alloc(u32, @max(out * in / 8, rows_n * (inst.k + 1) * in));
                defer a.free(zeros);
                @memset(zeros, 0);
                const bytes = std.mem.sliceAsBytes(zeros);
                const o: c_int = @intCast(out);
                const w = try sc.host(bytes[0 .. out * (in / 8) * 4], &.{ 1, o, @intCast(in / 8) }, .uint32);
                const sb = try sc.host(bytes[0 .. out * (in / 64) * 2], &.{ 1, o, @intCast(in / 64) }, .bfloat16);
                const sw = try sc.host(bytes[0 .. out * (in / 8) * 4], &.{ o, @intCast(in / 8) }, .uint32);
                const ssb = try sc.host(bytes[0 .. out * (in / 64) * 2], &.{ o, @intCast(in / 64) }, .bfloat16);
                const kk: c_int = @intCast(inst.k);
                const rn: c_int = @intCast(rows_n);
                const x_rows: usize = if (up) rows_n else if (mtp_only) inst.k else rows_n * (inst.k + 1);
                inputs[0] = try sc.host(bytes[0 .. x_rows * in * 2], &.{ @intCast(x_rows), @intCast(in) }, .bfloat16);
                inputs[1] = try sc.host(bytes[0 .. rows_n * inst.k * 4], &.{ rn, kk }, .int32);
                if (mtp_only) {
                    n_in = 2;
                    if (has_wts) {
                        inputs[2] = try sc.host(bytes[0 .. inst.k * 4], &.{ 1, kk }, .float32);
                        n_in = 3;
                    }
                    const projections: usize = if (up) 2 else 1;
                    for (0..projections) |_| {
                        inputs[n_in..][0..3].* = .{ w, sb, sb };
                        n_in += 3;
                    }
                } else {
                    inputs[2] = try sc.host(bytes[0 .. inst.k * 4], &.{kk}, .uint32);
                    n_in = 3;
                    if (has_wts) {
                        inputs[3] = try sc.host(bytes[0 .. rows_n * inst.k * 4], &.{ rn, kk }, .float32);
                        n_in = 4;
                    }
                    const projections: usize = if (up) 2 else 1;
                    for (0..projections) |_| {
                        inputs[n_in..][0..3].* = .{ w, sb, sb };
                        n_in += 3;
                    }
                    for (0..projections) |_| {
                        inputs[n_in..][0..3].* = .{ sw, ssb, ssb };
                        n_in += 3;
                    }
                    if (mr) {
                        const pv = [8]i32{ @intCast(rows_n), 0, 0, 0, 0, 0, 0, 0 };
                        inputs[n_in] = try sc.host(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
                        n_in += 1;
                    }
                }
                cfg = switch (k) {
                    .glm_moe_dsa_dec_up => xk.decUpLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_dec_up_em => xk.decUpEmLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_dec_down_em => xk.decDownEmLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_dec_up_mr => xk.decUpMrLaunch(@intCast(rows_n), inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_dec_down_mr => xk.decDownMrLaunch(@intCast(rows_n), inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_mtp_up => xk.mtpUpLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                    .glm_moe_dsa_mtp_down => xk.mtpDownLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                    else => xk.decDownLaunch(inst.k, inst.hidden, inst.inter, .bfloat16),
                };
            }
        },
        .select => {
            // A row of k + 1 zeros (order key 0x80000000) at the last level: each launch's input as the launch before
            // it leaves it. One block: every score under the prefix, k of them still to take.
            const n = inst.k + 1;
            const geo = xk.SelectGeometry.of(n);
            const key: u32 = 0x80000000;
            const params = geo.params(xk.select_levels - 1);
            const zeros = try a.alloc(f32, n);
            defer a.free(zeros);
            @memset(zeros, 0);
            const row = try sc.host(std.mem.sliceAsBytes(zeros), &.{ 1, 1, 1, @intCast(n) }, .float32);
            const pa = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            var counts: [xk.select_block_counts + xk.select_state_words]u32 = @splat(0);
            counts[0] = n;
            counts[xk.select_block_counts] = key;
            counts[xk.select_block_counts + 1] = inst.k;
            const ca = try sc.host(std.mem.sliceAsBytes(&counts), &.{@intCast(counts.len)}, .uint32);
            switch (k) {
                .glm_moe_dsa_sel_part => {
                    inputs[0..3].* = .{ row, ca, pa };
                    n_in = 3;
                },
                .glm_moe_dsa_sel_plan => {
                    inputs[0..2].* = .{ ca, pa };
                    n_in = 2;
                },
                .glm_moe_dsa_sel_take => {
                    // The plan of one block: slot 0, k of its scores at the threshold kept, the threshold key.
                    const slots = [2 + xk.select_state_words]u32{ 0, inst.k, key, 0, 0, 0, 0, 0, 0, 0 };
                    inputs[0..3].* = .{ row, try sc.host(std.mem.sliceAsBytes(&slots), &.{@intCast(slots.len)}, .uint32), pa };
                    n_in = 3;
                },
                .glm_moe_dsa_sel_rank => {
                    const kept = try a.alloc(u64, inst.k);
                    defer a.free(kept);
                    for (kept, 1..) |*x, i| x.* = (@as(u64, key) << 32) | i;
                    inputs[0] = try sc.host(std.mem.sliceAsBytes(kept), &.{@intCast(inst.k)}, .uint64);
                    n_in = 1;
                },
                else => unreachable,
            }
            cfg = xk.selectLaunch(k, geo, inst.k);
        },
        .score => {
            const n: u32 = 9;
            const rows_n: u32 = if (k == .glm_moe_dsa_idx_sum_mr) 2 else 1;
            const zeros = try a.alloc(f32, inst.k * rows_n * n);
            defer a.free(zeros);
            @memset(zeros, 0);
            const params = [8]i32{ @intCast(n), @intCast(rows_n), @intCast(n - rows_n), 0, 0, 0, 0, 0 };
            inputs[0] = try sc.host(std.mem.sliceAsBytes(zeros), &.{ 1, @intCast(inst.k), @intCast(rows_n), @intCast(n) }, .float32);
            inputs[1] = try sc.host(std.mem.sliceAsBytes(zeros[0 .. rows_n * inst.k]), &.{ @intCast(rows_n), @intCast(inst.k) }, .float32);
            inputs[2] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            n_in = 3;
            cfg = if (k == .glm_moe_dsa_idx_sum_mr) xk.headSumMrLaunch(inst.k, rows_n, n) else xk.headSumLaunch(inst.k, n);
        },
        .verify => {
            const h: u32 = 512;
            const n: u32 = 16;
            const zeros = try a.alloc(u32, @max(n * h / 8, inst.k * h));
            defer a.free(zeros);
            @memset(zeros, 0);
            const bytes = std.mem.sliceAsBytes(zeros);
            const x = try sc.host(bytes[0 .. inst.k * h * 2], &.{ @intCast(inst.k), @intCast(h) }, .bfloat16);
            const w = try sc.host(bytes[0 .. n * (h / 8) * 4], &.{ @intCast(n), @intCast(h / 8) }, .uint32);
            const sb = try sc.host(bytes[0 .. n * (h / 64) * 2], &.{ @intCast(n), @intCast(h / 64) }, .bfloat16);
            if (k == .glm_moe_dsa_vqmv_in) {
                const w8 = try sc.host(bytes[0 .. 8 * (h / 8) * 4], &.{ 8, @intCast(h / 8) }, .uint32);
                const sb8 = try sc.host(bytes[0 .. 8 * (h / 64) * 2], &.{ 8, @intCast(h / 64) }, .bfloat16);
                const params = [8]i32{ @intCast(h), 8, 8, 8, 8, 8, 1, 0 };
                inputs[0] = x;
                inputs[1..4].* = .{ w8, sb8, sb8 };
                inputs[4..7].* = .{ w, sb, sb };
                inputs[7..10].* = .{ w8, sb8, sb8 };
                inputs[10..13].* = .{ w8, sb8, sb8 };
                inputs[13] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
                n_in = 14;
                cfg = xk.vqmvInLaunch(inst.k, 8, 8, 8, 8, 8, true, .bfloat16);
            } else if (k == .glm_moe_dsa_vqmv_qb) {
                const params = [8]i32{ @intCast(h), 1, 8, 8, 1, 8, 1, 0 };
                const w8 = try sc.host(bytes[0 .. 8 * (h / 8) * 4], &.{ 8, @intCast(h / 8) }, .uint32);
                const sb8 = try sc.host(bytes[0 .. 8 * (h / 64) * 2], &.{ 8, @intCast(h / 64) }, .bfloat16);
                inputs[0] = x;
                inputs[1..4].* = .{ w, sb, sb };
                inputs[4..7].* = .{ w8, sb8, sb8 };
                inputs[7] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
                n_in = 8;
                cfg = xk.vqmvQbLaunch(inst.k, 1, 8, 8, 1, 8, true, .bfloat16);
            } else {
                const res = try sc.host(bytes[0 .. inst.k * n * 2], &.{ @intCast(inst.k), @intCast(n) }, .bfloat16);
                const params = [8]i32{ @intCast(h), @intCast(n), 1, 0, 0, 0, 0, 0 };
                inputs[0..6].* = .{ x, res, w, sb, sb, try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32) };
                n_in = 6;
                cfg = xk.vqmvLaunch(inst.k, n, .bfloat16);
            }
        },
        .verify3d => {
            const h: u32 = 192;
            const n: u32 = 8;
            const b: u32 = 2;
            const zeros = try a.alloc(u32, b * n * h / 8);
            defer a.free(zeros);
            @memset(zeros, 0);
            const bytes = std.mem.sliceAsBytes(zeros);
            const rows = try a.alloc(u16, inst.k * b * h);
            defer a.free(rows);
            @memset(rows, 0);
            const params = [8]i32{ @intCast(h), @intCast(n), @intCast(b), 0, 1, 0, 0, 0 };
            inputs[0] = try sc.host(std.mem.sliceAsBytes(rows), &.{ 1, @intCast(b), @intCast(inst.k), @intCast(h) }, .bfloat16);
            inputs[1] = try sc.host(bytes, &.{ @intCast(b), @intCast(n), @intCast(h / 8) }, .uint32);
            inputs[2] = try sc.host(bytes[0 .. b * n * (h / 64) * 2], &.{ @intCast(b), @intCast(n), @intCast(h / 64) }, .bfloat16);
            inputs[3] = inputs[2];
            inputs[4] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            n_in = 5;
            cfg = xk.vqmv3dLaunch(inst.k, b, n, true, .bfloat16);
        },
        .attn => {
            const heads = inst.k;
            const d_lat = inst.hidden;
            const d_pe = inst.inter;
            const nk: u32 = 64;
            const z16 = try a.alloc(u16, heads * @max(d_lat, nk));
            defer a.free(z16);
            @memset(z16, 0);
            const z32 = try a.alloc(i32, nk);
            defer a.free(z32);
            @memset(z32, 0);
            const kv = try sc.host(std.mem.sliceAsBytes(z16[0 .. nk * d_lat]), &.{ 1, 1, @intCast(nk), @intCast(d_lat) }, .bfloat16);
            const idx = try sc.host(std.mem.sliceAsBytes(z32), &.{ 1, @intCast(nk) }, .int32);
            if (k == .glm_moe_dsa_attn_pv_nax) {
                const probs = try sc.host(std.mem.sliceAsBytes(z16[0 .. heads * nk]), &.{ 1, @intCast(heads), @intCast(nk) }, .bfloat16);
                const params = [8]i32{ 1, @intCast(nk), @intCast(nk), 0, 0, 0, 0, 0 };
                inputs[0..4].* = .{ probs, kv, idx, try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32) };
                n_in = 4;
                cfg = xk.attnPvNaxLaunch(1, heads, d_lat, d_pe, .bfloat16);
            } else {
                const q_lat = try sc.host(std.mem.sliceAsBytes(z16[0 .. heads * d_lat]), &.{ 1, @intCast(heads), @intCast(d_lat) }, .bfloat16);
                const q_pe = try sc.host(std.mem.sliceAsBytes(z16[0 .. heads * d_pe]), &.{ 1, @intCast(heads), 1, @intCast(d_pe) }, .bfloat16);
                const pe = try sc.host(std.mem.sliceAsBytes(z16[0 .. nk * d_pe]), &.{ 1, 1, @intCast(nk), @intCast(d_pe) }, .bfloat16);
                const sc_bits: i32 = @bitCast(@as(f32, 0.0625));
                if (k == .glm_moe_dsa_attn_qk_nax) {
                    const params = [8]i32{ 1, @intCast(nk), sc_bits, @intCast(nk), 0, 0, 0, 0 };
                    inputs[0..6].* = .{ q_lat, q_pe, kv, pe, idx, try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32) };
                    n_in = 6;
                    cfg = xk.attnQkNaxLaunch(1, heads, d_lat, d_pe, nk, .bfloat16);
                } else {
                    const params = [8]i32{ 1, 0, @intCast(nk), 0, sc_bits, @intCast(nk), 0, 0 };
                    inputs[0..6].* = .{ q_lat, q_pe, kv, pe, idx, try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32) };
                    n_in = 6;
                    cfg = xk.sdpaIdxLaunch(1, heads, d_lat, d_pe, .bfloat16);
                }
            }
        },
        .idx_score => {
            const heads = inst.k;
            const nkeys: u32 = 32;
            const z16 = try a.alloc(u16, @max(heads, nkeys) * 128);
            defer a.free(z16);
            @memset(z16, 0);
            const zf = try a.alloc(f32, heads);
            defer a.free(zf);
            @memset(zf, 0);
            const params = [8]i32{ 1, @intCast(nkeys - 1), @intCast(nkeys), 0, 0, 0, 0, 0 };
            inputs[0] = try sc.host(std.mem.sliceAsBytes(z16[0 .. heads * 128]), &.{ 1, @intCast(heads), 1, 128 }, .bfloat16);
            inputs[1] = try sc.host(std.mem.sliceAsBytes(zf), &.{ 1, @intCast(heads) }, .float32);
            inputs[2] = try sc.host(std.mem.sliceAsBytes(z16[0 .. nkeys * 128]), &.{ 1, 1, @intCast(nkeys), 128 }, .bfloat16);
            inputs[3] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
            n_in = 4;
            cfg = xk.idxScoreLaunch(1, heads, nkeys, .bfloat16);
        },
        .router => {
            // The logits of a zero row over a zero weight, or the choice over zero logits and bias (every key tied).
            const e = inst.inter;
            const zeros = try a.alloc(u16, @as(usize, inst.hidden) * @max(e, 2));
            defer a.free(zeros);
            @memset(zeros, 0);
            const fz = try a.alloc(f32, e);
            defer a.free(fz);
            @memset(fz, 0);
            if (k == .glm_moe_dsa_rt_gemv) {
                inputs[0] = try sc.host(std.mem.sliceAsBytes(zeros[0..inst.hidden]), &.{ 1, @intCast(inst.hidden) }, .bfloat16);
                inputs[1] = try sc.host(std.mem.sliceAsBytes(zeros[0 .. @as(usize, inst.hidden) * e]), &.{ @intCast(e), @intCast(inst.hidden) }, .bfloat16);
                n_in = 2;
                cfg = xk.routerGemvLaunch(inst.k, inst.hidden, e, .bfloat16);
            } else if (k == .glm_moe_dsa_rt_gemv_mr) {
                const params = [8]i32{ 2, 0, 0, 0, 0, 0, 0, 0 };
                inputs[0] = try sc.host(std.mem.sliceAsBytes(zeros[0 .. 2 * inst.hidden]), &.{ 2, @intCast(inst.hidden) }, .bfloat16);
                inputs[1] = try sc.host(std.mem.sliceAsBytes(zeros[0 .. @as(usize, inst.hidden) * e]), &.{ @intCast(e), @intCast(inst.hidden) }, .bfloat16);
                inputs[2] = try sc.host(std.mem.sliceAsBytes(&params), &.{8}, .int32);
                n_in = 3;
                cfg = xk.routerGemvMrLaunch(2, inst.k, inst.hidden, e, .bfloat16);
            } else {
                const one = [1]f32{1};
                inputs[0] = try sc.host(std.mem.sliceAsBytes(fz), &.{ 1, @intCast(e) }, .float32);
                inputs[1] = try sc.host(std.mem.sliceAsBytes(fz), &.{@intCast(e)}, .float32);
                inputs[2] = try sc.host(std.mem.sliceAsBytes(&one), &.{1}, .float32);
                n_in = 3;
                cfg = xk.routerPickLaunch(inst.k, inst.hidden, e, .bfloat16);
            }
        },
    }
    var outs: [xk.max_outputs]mlx.mlx_array = undefined;
    try bound.apply(k, inputs[0..n_in], &cfg, outs[0..cfg.n_out]);
    for (outs[0..cfg.n_out]) |o| _ = try sc.keep(o);
    for (outs[0..cfg.n_out]) |o| try mlx.check(mlx.mlx_array_eval(o));
}

const testing = std.testing;

test "glm trunk selfcheck: the stub device's plan gives one compile result per kernel; a scripted failure refuses by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const KS = kset.KernelSet(xk);
    var diag: xk.Diag = .{};
    const set = try KS.Set.init(testing.allocator, .{ .device = .{ .stub = .{} } }, &diag);
    defer set.deinit();
    var report: Report = .{};
    defer report.deinit(testing.allocator);
    try set.selfCheck(testing.allocator, &xk.topk_kernels, .compile, &report, &diag);
    try testing.expectEqual(xk.topk_kernels.len, report.results.items.len);
    for (report.results.items) |r| try testing.expect(r.ok and r.check == .compile);
    const bad = try KS.Set.init(testing.allocator, .{ .device = .{ .stub = .{ .fail = .{ .kernel = .glm_moe_dsa_combine, .check = .compile } } } }, &diag);
    defer bad.deinit();
    var r2: Report = .{};
    defer r2.deinit(testing.allocator);
    try testing.expectError(error.SelfCheckFailed, bad.selfCheck(testing.allocator, &.{.glm_moe_dsa_combine}, .compile, &r2, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "glm_moe_dsa_combine") != null);
}

test "glm trunk selfcheck: every kernel builds and completes a launch at every registered instantiation on the GPU" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const set = try xk.openForTest(a, s);
    defer set.deinit();
    var report: Report = .{};
    defer report.deinit(a);
    const has_nax = blk: {
        var r_probe: Report = .{};
        defer r_probe.deinit(a);
        try checkOne(a, &set.bound, .glm_moe_dsa_idx_score, .{ .k = 32 }, &r_probe);
        break :blk r_probe.results.items.len == 1 and r_probe.results.items[0].ok;
    };
    var subset: [xk.n_kernels]Kernel = undefined;
    var n_sub: usize = 0;
    for (std.enums.values(Kernel)) |k| {
        if (!has_nax and xk.isNaxKernel(k)) continue;
        subset[n_sub] = k;
        n_sub += 1;
    }
    try runSubset(a, &set.reg, &set.bound, subset[0..n_sub], .full, &report);
    try judge(&report, null);
    var want_results: usize = (xk.topk_kernels.len + xk.select_kernels.len) * xk.topk_instances.len + xk.combine_instances.len + (xk.fused_kernels.len + xk.fused_em_kernels.len + xk.fused_mr_kernels.len + xk.mtp_fused_kernels.len + xk.prefill_moe_kernels.len) * xk.fused_instances.len + 2 * xk.score_instances.len + xk.router_kernels.len * xk.router_instances.len + 3 * xk.verify_instances.len + xk.verify3d_instances.len + xk.attn_kernels.len * xk.attn_instances.len;
    if (has_nax) want_results += xk.score_instances.len + xk.attn_nax_kernels.len * xk.attn_instances.len;
    try testing.expectEqual(want_results, report.results.items.len);
    var diag: xk.Diag = .{};
    var r2: Report = .{};
    defer r2.deinit(a);
    try testing.expectError(error.InstanceNotRegistered, runRoutes(a, &set.reg, &set.bound, &.{.{ .kernel = .glm_moe_dsa_topk, .at = .{ .k = 1024 } }}, &r2, &diag));
}
